"""Run the repository's GigaAM, Qwen3 and Qwen3-TTS cascade on a Modal GPU."""

from __future__ import annotations

import hashlib
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import modal

from bench.modal_shared import MODEL_CACHE_PATH, app

ROOT = Path(__file__).resolve().parents[2]
GIGAAM_COMMIT = "e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"
LLAMA_COMMIT = "483cab3dd913fffcce1ce86edeb3617a7672936f"
QWEN_GGUF_REPOSITORY = "Qwen/Qwen3-4B-GGUF"
QWEN_GGUF_REVISION = "a9a60d009fa7ff9606305047c2bf77ac25dbec49"
QWEN_GGUF_FILE = "Qwen3-4B-Q4_K_M.gguf"
QWEN_GGUF_BYTES = 2_497_280_256
QWEN_GGUF_SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
MODEL_VOLUME = modal.Volume.from_name("dotcascade-cascade-model-cache", create_if_missing=True)
ALLOWED_TOKEN_SOURCES = frozenset({
    "src/common/qwen2-tokenizer.cpp",
    "src/common/qwen2-tokenizer.h",
    "src/families/fastconformer/detokenizer.cpp",
    "src/families/fastconformer/detokenizer.h",
    "src/families/haru/detokenizer.cpp",
    "src/families/haru/detokenizer.h",
    "src/families/irodori-tts/tokenizer.cpp",
    "src/families/irodori-tts/tokenizer.h",
    "src/families/nemotron-transcribe/ctc-tokenizer.cpp",
    "src/families/nemotron-transcribe/ctc-tokenizer.h",
    "src/families/nemotron-transcribe/tokenizer.cpp",
    "src/families/nemotron-transcribe/tokenizer.h",
    "src/families/qwen3-asr/tokenizer.cpp",
    "src/families/qwen3-asr/tokenizer.h",
    "checks/common/tokenizer-check.cpp",
})


def _ignore(path: Path) -> bool:
    parts = {part.casefold() for part in path.parts}
    if parts.intersection({".git", ".venv", "out", "models", "node_modules", "__pycache__", "build", "build-vulkan"}):
        return True
    if "persona" in parts:
        return True
    if any(word in part for word in ("secret", "credential", "password", "private") for part in parts):
        return True
    relative = path.as_posix().casefold()
    if any("token" in part for part in parts) and not any(
        relative == source or relative.endswith("/" + source)
        for source in ALLOWED_TOKEN_SOURCES
    ):
        return True
    if path.name.casefold().startswith(".env"):
        return True
    if path.suffix.casefold() in {".pem", ".key", ".p12", ".pfx", ".gguf", ".wav", ".flac", ".mp3", ".ckpt", ".pt", ".pth", ".safetensors"}:
        return True
    return False


IMAGE = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "cmake", "git", "curl", "libcurl4-openssl-dev", "pkg-config")
    .add_local_dir(str(ROOT), "/opt/dotcascade", ignore=_ignore, copy=True)
    .run_commands(
        "cmake -S /opt/dotcascade -B /opt/dotcascade/build-modal-cuda "
        "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 "
        "-DGGML_CUDA=ON -DGGML_VULKAN=OFF -DGGML_METAL=OFF "
        "-DGGML_OPENMP=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF && "
        "cmake --build /opt/dotcascade/build-modal-cuda --target speech-cli --parallel 4"
    )
    .run_commands(
        f"git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp && "
        f"cd /opt/llama.cpp && git checkout {LLAMA_COMMIT} && "
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build-modal-cuda "
        "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 "
        "-DGGML_CUDA=ON -DGGML_VULKAN=OFF -DGGML_METAL=OFF "
        "-DGGML_OPENMP=OFF -DLLAMA_CURL=OFF && "
        "cmake --build /opt/llama.cpp/build-modal-cuda --target llama-server --parallel 4"
    )
    .run_commands(
        "python -m pip install --index-url https://download.pytorch.org/whl/cpu "
        "torch==2.10.0 torchaudio==2.10.0"
    )
    .pip_install(
        f"gigaam @ git+https://github.com/salute-developers/GigaAM.git@{GIGAAM_COMMIT}",
        "hydra-core==1.3.7",
        "omegaconf==2.3.1",
        "sentencepiece==0.2.1",
        "tqdm==4.70.1",
        "numpy==2.5.1",
        "soundfile==0.14.0",
        "huggingface_hub==1.31.0",
        "requests==2.32.5",
    )
)


def _memory_watch(stop: threading.Event, peak: list[int]) -> None:
    while not stop.is_set():
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip().splitlines()
            if output:
                peak[0] = max(peak[0], int(output[0]) * 1024 * 1024)
        except Exception:
            pass
        stop.wait(1.0)


def _wait_health(url: str, process: subprocess.Popen, timeout: float, log: Path) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = log.read_text(encoding="utf-8", errors="replace")[-6_000:] if log.is_file() else ""
            raise RuntimeError(f"Server exited with code {process.returncode}: {tail}")
        try:
            with urlopen(url, timeout=3) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, OSError):
            pass
        time.sleep(2)
    tail = log.read_text(encoding="utf-8", errors="replace")[-6_000:] if log.is_file() else ""
    raise TimeoutError(f"Server was not ready at {url}: {tail}")


def _stop(process: subprocess.Popen | None, handle) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    if handle is not None:
        handle.close()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@app.function(
    name="cascade-gigaam-rnnt-qwen4b-qwen-voice",
    image=IMAGE,
    volumes={MODEL_CACHE_PATH: MODEL_VOLUME},
    gpu="T4",
    cpu=8,
    memory=65536,
    timeout=21_600,
)
def run_remote(turns: list[dict], character_card: dict, system_text: str):
    """Use the CPU article's ASR, context, prompt and voice with CUDA speech engines."""
    function_started = time.perf_counter()
    os.environ["HF_HOME"] = f"{MODEL_CACHE_PATH}/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DOTCASCADE_ASR_DEVICE"] = "cpu"
    os.environ["DOTCASCADE_SPEECH_BASE"] = "http://127.0.0.1:8091"
    MODEL_VOLUME.reload()

    import sys

    app_path = "/opt/dotcascade/app"
    if app_path not in sys.path:
        sys.path.insert(0, app_path)
    from huggingface_hub import hf_hub_download

    cache = Path(MODEL_CACHE_PATH) / "cascade"
    cache.mkdir(parents=True, exist_ok=True)
    qwen_path = Path(hf_hub_download(
        QWEN_GGUF_REPOSITORY,
        QWEN_GGUF_FILE,
        revision=QWEN_GGUF_REVISION,
        local_dir=cache,
        cache_dir=f"{MODEL_CACHE_PATH}/huggingface",
    ))
    if qwen_path.stat().st_size != QWEN_GGUF_BYTES or _sha256_file(qwen_path) != QWEN_GGUF_SHA256:
        raise RuntimeError("Pinned Qwen3-4B GGUF did not pass its size and SHA-256 checks")

    speech = Path("/opt/dotcascade/build-modal-cuda/bin/speech")
    llama = Path("/opt/llama.cpp/build-modal-cuda/bin/llama-server")
    if not speech.is_file() or not llama.is_file():
        raise RuntimeError("The CUDA build did not produce both speech and llama-server")
    models = Path(MODEL_CACHE_PATH) / "models"
    models.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["SPEECH_MODEL_DIR"] = str(models)
    pull = subprocess.run(
        [str(speech), "pull", "qwen3-tts-1.7b:q6_k"],
        cwd="/opt/dotcascade",
        env=env,
        capture_output=True,
        text=True,
        timeout=7_200,
    )
    if pull.returncode != 0:
        raise RuntimeError(f"speech pull failed: {(pull.stdout + pull.stderr)[-6_000:]}")
    MODEL_VOLUME.commit()

    import gigaam_asr
    from asr_catalog import resolve_asr

    gigaam_asr.DOWNLOAD_ROOT = cache / "gigaam"
    asr_choice = resolve_asr("gigaam:v4_rnnt")
    asr_started = time.perf_counter()
    gigaam_asr.preload(asr_choice)
    asr_load_seconds = time.perf_counter() - asr_started
    MODEL_VOLUME.commit()

    llama_log = Path("/tmp/llama-server.log")
    speech_log = Path("/tmp/speech-server.log")
    llama_handle = llama_log.open("w", encoding="utf-8")
    speech_handle = speech_log.open("w", encoding="utf-8")
    llama_argv = [
        str(llama), "-m", str(qwen_path),
        "--host", "127.0.0.1", "--port", "8092",
        "-ngl", "99", "-c", "2048", "--parallel", "1",
        "-t", "8", "--reasoning", "off",
    ]
    speech_argv = [
        str(speech), "serve", "qwen3-tts-1.7b:q6_k",
        "--device", "gpu", "--no-warmup",
        "--host", "127.0.0.1", "--port", "8091",
    ]
    llama_process = None
    speech_process = None
    stop_memory = threading.Event()
    peak_memory = [0]
    memory_thread = threading.Thread(target=_memory_watch, args=(stop_memory, peak_memory), daemon=True)
    try:
        startup_started = time.perf_counter()
        llama_process = subprocess.Popen(llama_argv, stdout=llama_handle, stderr=subprocess.STDOUT, env=env)
        _wait_health("http://127.0.0.1:8092/health", llama_process, 900, llama_log)
        speech_process = subprocess.Popen(speech_argv, stdout=speech_handle, stderr=subprocess.STDOUT, env=env)
        _wait_health("http://127.0.0.1:8091/health", speech_process, 900, speech_log)
        MODEL_VOLUME.commit()
        memory_thread.start()
        yield {
            "kind": "metrics",
            "gpu_name": subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                check=True, capture_output=True, text=True,
            ).stdout.strip().splitlines()[0],
            "llama_commit": LLAMA_COMMIT,
            "gigaam_commit": GIGAAM_COMMIT,
            "gigaam_model": asr_choice["model"],
            "gigaam_load_seconds": asr_load_seconds,
            "text_model_repository": QWEN_GGUF_REPOSITORY,
            "text_model_revision": QWEN_GGUF_REVISION,
            "text_model_sha256": QWEN_GGUF_SHA256,
            "voice_model": "qwen3-tts-1.7b:q6_k",
            "voice": "uncle_fu",
            "server_start_seconds": time.perf_counter() - startup_started,
        }

        from dialogue import Dialogue
        from llm_client import answer
        from speech_client import synthesize
        from text_agent import Route

        dialogue = Dialogue(system_text, character_card["name"], character_card["facts"], character_card["gift"])
        route = Route("local", "http://127.0.0.1:8092/v1", "qwen3-4b", "")
        for index, item in enumerate(turns, start=1):
            started = time.perf_counter()
            asr_started = time.perf_counter()
            try:
                user_text = gigaam_asr.transcribe_wav(item["audio"], asr_choice).strip()
                asr_seconds = time.perf_counter() - asr_started
                if not user_text:
                    raise RuntimeError("GigaAM returned an empty transcript")
                dialogue.add_user(user_text)
                llm_started = time.perf_counter()
                try:
                    answer_text = answer(dialogue.messages(), route=route)
                except Exception:
                    dialogue.pop_last()
                    raise
                llm_seconds = time.perf_counter() - llm_started
                tts_started = time.perf_counter()
                audio = synthesize(answer_text, "qwen:uncle_fu")
                tts_seconds = time.perf_counter() - tts_started
                dialogue.add_assistant(answer_text)
                import wave
                import io

                with wave.open(io.BytesIO(audio), "rb") as wav:
                    output_seconds = wav.getnframes() / wav.getframerate()
                yield {
                    "id": item["id"],
                    "status": "ok",
                    "audio": audio,
                    "user_text": user_text,
                    "answer_text": answer_text,
                    "asr_seconds": asr_seconds,
                    "llm_seconds": llm_seconds,
                    "tts_seconds": tts_seconds,
                    "input_seconds": float(item.get("input_seconds") or 0.0),
                    "output_seconds": output_seconds,
                    "seconds": time.perf_counter() - started,
                    "batch_index": index,
                }
            except Exception as exc:
                yield {
                    "id": item["id"],
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "seconds": time.perf_counter() - started,
                    "batch_index": index,
                }
        yield {
            "kind": "metrics_update",
            "gpu_peak_memory_used_bytes": peak_memory[0],
            "remote_function_seconds": time.perf_counter() - function_started,
            "llama_server_log_tail": llama_log.read_text(encoding="utf-8", errors="replace")[-3_000:],
            "speech_server_log_tail": speech_log.read_text(encoding="utf-8", errors="replace")[-3_000:],
        }
    finally:
        stop_memory.set()
        if memory_thread.ident is not None:
            memory_thread.join(timeout=3)
        _stop(speech_process, speech_handle)
        _stop(llama_process, llama_handle)

"""Run the official Haru-122B NVFP4 duplex implementation on Modal."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import time
from pathlib import Path

import modal

from bench.modal_shared import MODEL_CACHE_PATH, app

HARU_COMMIT = "69442f20726c72d72c43e8ed09328dfe2aec1772"
HARU_REPOSITORY = "higurashi-ai/Haru-122B-A10B-Preview-NVFP4"
HARU_REVISION = "f3a93aa31f8619e6978a17a4826302dae448c252"
MODEL_VOLUME = modal.Volume.from_name("dotcascade-haru-122b-cache", create_if_missing=True)
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "vllm==0.32.0",
        "vllm-omni==0.32.0",
        "transformers==5.18.0",
        "numpy==2.3.2",
        "scipy==1.17.1",
        "soundfile==0.13.1",
        "sphn==0.2.1",
        "aiohttp==3.14.5",
        "websockets==15.0.1",
        "huggingface_hub==1.31.0",
    )
    .run_commands(
        f"git clone https://github.com/higurashi-ai/Haru.git /opt/haru && "
        f"cd /opt/haru && git checkout {HARU_COMMIT} && "
        "python -m pip install --no-deps -e haru -e haru_vllm && "
        "python -c 'import haru, haru_vllm, vllm, vllm_omni; "
        "assert vllm.__version__ == \"0.32.0\"; "
        "assert vllm_omni.__version__ == \"0.32.0\"'"
    )
)

RATE = 24_000
FRAME = 3_200
FRAME_SECONDS = FRAME / RATE
REPLY_LIMIT = 20.0
WAIT_LIMIT = 8.0
QUIET_LIMIT = 1.2
SPEECH_RMS = 500 / 32768.0


def _read_event(event: object) -> dict:
    if isinstance(event, bytes):
        event = event.decode("utf-8", errors="replace")
    value = json.loads(str(event))
    if not isinstance(value, dict):
        raise RuntimeError("Haru sent a non-object Realtime event")
    if value.get("type") == "error":
        detail = value.get("error") or value
        raise RuntimeError(f"Haru Realtime error: {detail}")
    return value


async def _next_audio_frame(ws, text_parts: list[str]) -> bytes:
    while True:
        event = _read_event(await asyncio.wait_for(ws.recv(), timeout=30.0))
        event_type = event.get("type")
        if event_type == "response.output_audio_transcript.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                text_parts.append(delta)
            continue
        if event_type == "response.output_audio.delta":
            delta = event.get("delta")
            if not isinstance(delta, str):
                raise RuntimeError("Haru emitted an audio delta without base64 audio")
            return base64.b64decode(delta, validate=True)
        if event_type in {"session.closed", "session.expired"}:
            raise RuntimeError(f"Haru session ended before an audio frame: {event}")


async def _append_frame(ws, samples, text_parts: list[str]) -> bytes:
    import numpy as np

    chunk = np.asarray(samples, dtype="<f4").reshape(-1)
    if chunk.size != FRAME:
        raise ValueError(f"Haru frame must have {FRAME} samples")
    await ws.send(json.dumps({
        "type": "input_audio_buffer.append",
        "audio": base64.b64encode(chunk.tobytes()).decode("ascii"),
        "input_audio_format": "pcm_f32le",
        "sample_rate_hz": RATE,
        "duration_ms": 1000 * FRAME // RATE,
    }))
    return await _next_audio_frame(ws, text_parts)


async def _run_session(turns: list[dict], character: dict) -> tuple[list[dict], dict]:
    import numpy as np
    import soundfile as sf
    import torch
    import websockets
    from haru.prompt import card_templates, render_card

    if not torch.cuda.is_available():
        raise RuntimeError("Modal did not provide a usable CUDA GPU")
    instructions = render_card(character, card_templates()["templates"]["ru"])
    connection = websockets.connect(
        "ws://127.0.0.1:8000/v1/realtime?duplex=1",
        max_size=None,
        open_timeout=120,
        ping_interval=20,
        ping_timeout=60,
    )
    outputs: list[dict] = []
    async with connection as ws:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "model": HARU_REPOSITORY,
                "modalities": ["audio", "text"],
                "instructions": instructions,
                "input_audio_format": "pcm_f32le",
                "output_audio_format": "pcm16",
                "turn_detection": None,
                "temperature": 0.7,
                "extra_body": {
                    "guidance_scale": 1.5,
                    "top_k": 25,
                    "top_p": 1.0,
                    "eop_bias": 0.0,
                    "speak_first": False,
                    "dry": True,
                    "seed": 20261205,
                },
            },
        }))
        while True:
            event = _read_event(await asyncio.wait_for(ws.recv(), timeout=180.0))
            if event.get("type") == "session.created":
                break

        blank = np.zeros(FRAME, dtype=np.float32)
        bootstrap_text: list[str] = []
        await _append_frame(ws, blank, bootstrap_text)
        torch.cuda.reset_peak_memory_stats()
        frame_times: list[float] = []

        for item in turns:
            turn_started = time.perf_counter()
            audio, sample_rate = sf.read(io.BytesIO(item["audio"]), dtype="float32", always_2d=False)
            if getattr(audio, "ndim", 1) != 1:
                raise ValueError(f"Turn {item['id']} is not mono")
            if sample_rate != RATE:
                raise ValueError(f"Turn {item['id']} has {sample_rate} Hz audio, expected {RATE} Hz")
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            text_parts: list[str] = []
            output_frames: list[bytes] = []
            for start in range(0, audio.size, FRAME):
                chunk = audio[start : start + FRAME]
                if chunk.size < FRAME:
                    chunk = np.pad(chunk, (0, FRAME - chunk.size))
                frame_started = time.perf_counter()
                output_frames.append(await _append_frame(ws, chunk, text_parts))
                frame_times.append(time.perf_counter() - frame_started)

            spoken = False
            quiet = 0
            wait_frames = 0
            reply_frames = 0
            hit_cap = False
            max_reply_frames = max(1, int(REPLY_LIMIT / FRAME_SECONDS))
            max_wait_frames = max(1, int(WAIT_LIMIT / FRAME_SECONDS))
            max_quiet_frames = max(1, int(QUIET_LIMIT / FRAME_SECONDS))
            for tail_index in range(max_reply_frames):
                frame_started = time.perf_counter()
                frame = await _append_frame(ws, blank, text_parts)
                frame_times.append(time.perf_counter() - frame_started)
                output_frames.append(frame)
                reply_frames += 1
                pcm = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
                if rms >= SPEECH_RMS:
                    spoken = True
                    quiet = 0
                elif spoken:
                    quiet += 1
                    if quiet >= max_quiet_frames:
                        break
                else:
                    wait_frames += 1
                    if wait_frames >= max_wait_frames:
                        break
            else:
                hit_cap = spoken

            pcm_bytes = b"".join(output_frames)
            pcm = np.frombuffer(pcm_bytes, dtype="<i2").copy()
            if pcm.size == 0:
                raise RuntimeError(f"Haru returned no audio for {item['id']}")
            wav_buffer = io.BytesIO()
            sf.write(wav_buffer, pcm, RATE, format="WAV", subtype="PCM_16")
            outputs.append({
                "id": item["id"],
                "status": "ok",
                "audio": wav_buffer.getvalue(),
                "answer_text": " ".join("".join(text_parts).split()),
                "input_seconds": float(audio.size / RATE),
                "output_seconds": float(pcm.size / RATE),
                "seconds": time.perf_counter() - turn_started,
                "hit_reply_cap": hit_cap,
                "reply_frames": reply_frames,
            })

    torch.cuda.synchronize()
    frame_times.sort()
    def quantile(q: float):
        if not frame_times:
            return None
        return frame_times[min(len(frame_times) - 1, round(q * (len(frame_times) - 1)))]

    return outputs, {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "frame_p50_seconds": quantile(0.50),
        "frame_p90_seconds": quantile(0.90),
        "frame_p99_seconds": quantile(0.99),
    }


@app.function(
    name="haru-122b-nvfp4",
    image=IMAGE,
    volumes={MODEL_CACHE_PATH: MODEL_VOLUME},
    gpu="RTX-PRO-6000",
    cpu=16,
    memory=65536,
    timeout=21_600,
)
def run_remote(turns: list[dict], character_card: dict):
    """Load pinned NVFP4 weights and stream one full conversation over Realtime."""
    function_started = time.perf_counter()
    os.environ["HF_HOME"] = f"{MODEL_CACHE_PATH}/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    MODEL_VOLUME.reload()
    from huggingface_hub import snapshot_download

    model_dir = Path(snapshot_download(
        HARU_REPOSITORY,
        revision=HARU_REVISION,
        cache_dir=f"{MODEL_CACHE_PATH}/huggingface",
    ))
    deploy = subprocess.run(
        ["python", "-m", "haru_vllm.deploy", "haru_122b_nvfp4"],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout.strip()
    log_path = Path("/tmp/haru-vllm.log")
    log_handle = log_path.open("w", encoding="utf-8")
    env = os.environ.copy()
    env["HARU_CODEC_BACKEND"] = "triton"
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    bootstrap = Path("/tmp/haru-python-bootstrap")
    bootstrap.mkdir(parents=True, exist_ok=True)
    (bootstrap / "sitecustomize.py").write_text(
        "import sys\n"
        "def _clean(paths):\n"
        "    return [entry for entry in paths if '/cv2' not in entry.replace('\\\\', '/').casefold()]\n"
        "sys.path[:] = _clean(sys.path)\n"
        "import multiprocessing.spawn\n"
        "_prepare = multiprocessing.spawn.get_preparation_data\n"
        "def _clean_preparation(name):\n"
        "    data = _prepare(name)\n"
        "    data['sys_path'] = _clean(data['sys_path'])\n"
        "    return data\n"
        "multiprocessing.spawn.get_preparation_data = _clean_preparation\n"
        "_prepare_child = multiprocessing.spawn.prepare\n"
        "def _clean_child(data):\n"
        "    _prepare_child(data)\n"
        "    sys.path[:] = _clean(sys.path)\n"
        "multiprocessing.spawn.prepare = _clean_child\n",
        encoding="utf-8",
    )
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(bootstrap) if not pythonpath else os.pathsep.join((str(bootstrap), pythonpath))
    command = [
        "vllm", "serve", str(model_dir), "--omni",
        "--deploy-config", deploy,
        "--max-model-len", "8192",
        "--host", "127.0.0.1", "--port", "8000",
    ]
    started = time.perf_counter()
    server = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT, env=env)
    try:
        import urllib.request

        deadline = time.monotonic() + 5_400
        ready = False
        while time.monotonic() < deadline:
            if server.poll() is not None:
                server_log = log_path.read_text(encoding="utf-8", errors="replace")
                lines = server_log.splitlines()
                focused = []
                markers = ("Traceback", "ERROR", "Error", "Exception", "RuntimeError", "OutOfMemory", "Killed", "SIG")
                for index, line in enumerate(lines):
                    if any(marker in line for marker in markers):
                        focused.extend(lines[max(0, index - 3):min(len(lines), index + 10)])
                detail_lines = []
                seen = set()
                for line in (*lines[:12], *focused[-120:], *lines[-24:]):
                    if line not in seen:
                        seen.add(line)
                        detail_lines.append(line)
                detail = "\n".join(detail_lines)
                raise RuntimeError(f"Haru vLLM exited with code {server.returncode}: {detail}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as response:
                    ready = response.status == 200
            except Exception:
                pass
            if ready:
                break
            time.sleep(2)
        if not ready:
            raise TimeoutError(f"Haru vLLM did not become ready: {log_path.read_text(encoding='utf-8', errors='replace')[-6000:]}")
        MODEL_VOLUME.commit()
        yield {
            "kind": "metrics",
            "model_load_seconds": time.perf_counter() - started,
            "gpu_name": subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                check=True, capture_output=True, text=True,
            ).stdout.strip().splitlines()[0],
            "model_repository": HARU_REPOSITORY,
            "model_revision": HARU_REVISION,
            "runtime_commit": HARU_COMMIT,
            "server_log_tail": log_path.read_text(encoding="utf-8", errors="replace")[-4000:],
        }
        character = {
            "name": "Дед Мороз",
            "persona": character_card["persona"],
            "gender": "male",
            "other_name": character_card["name"],
            "relationship": "Добрый волшебный друг ребёнка",
            "situation": "Тёплый новогодний звонок с ребёнком.",
        }
        outputs, metrics = asyncio.run(_run_session(turns, character))
        for output in outputs:
            yield output
        yield {"kind": "metrics_update", **metrics, "remote_function_seconds": time.perf_counter() - function_started}
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=15)
        log_handle.close()

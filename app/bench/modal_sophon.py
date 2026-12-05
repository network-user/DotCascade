"""Run pinned Sophon-Realtime-4B-Flash through its official chat endpoint."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import modal

from bench.modal_shared import MODEL_CACHE_PATH, app

CODE_COMMIT = "2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6"
MODEL_REPOSITORY = "adventists-ai/Sophon-Realtime-4B-Flash"
MODEL_REVISION = "052cb79374c1e91450a223f43f33da030a06f9e4"
MODEL_VOLUME = modal.Volume.from_name("dotcascade-sophon-cache", create_if_missing=True)
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "curl")
    .pip_install("scipy==1.17.1", "requests==2.32.5", "soundfile==0.13.1")
    .run_commands(
        f"git clone https://github.com/adventists-ai/sophon-realtime.git /opt/sophon && "
        f"cd /opt/sophon && git checkout {CODE_COMMIT} && "
        "cd flash && bash install.sh"
    )
    .pip_install("huggingface_hub==1.31.0")
)


def _nvidia_memory(stop: threading.Event, peak: list[int]) -> None:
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


@app.function(
    name="sophon-realtime-4b-flash",
    image=IMAGE,
    volumes={MODEL_CACHE_PATH: MODEL_VOLUME},
    gpu="L4",
    cpu=8,
    memory=65536,
    timeout=21_600,
)
def run_remote(turns: list[dict], character_card: dict):
    """Start the official local server and stream one audio reply per input WAV."""
    function_started = time.perf_counter()
    os.environ["HF_HOME"] = f"{MODEL_CACHE_PATH}/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    MODEL_VOLUME.reload()

    import numpy as np
    import requests
    import soundfile as sf
    from huggingface_hub import snapshot_download

    model_dir = Path(snapshot_download(
        MODEL_REPOSITORY,
        revision=MODEL_REVISION,
        local_dir=f"{MODEL_CACHE_PATH}/sophon-model",
        cache_dir=f"{MODEL_CACHE_PATH}/huggingface",
    ))
    flash_dir = Path("/opt/sophon/flash")
    log_path = flash_dir / "logs" / "server_8000.log"
    env = os.environ.copy()
    env.update({
        "GPU": "0",
        "PORT": "8000",
        "MODEL_DIR": str(model_dir),
        "FLASHINFER_WORKSPACE_BASE": f"{MODEL_CACHE_PATH}/flashinfer",
        "SOPHON_WARMUP": "0",
        "VLLM_LOGGING_LEVEL": "DEBUG",
        "SOPHON_MODEL": str(model_dir),
        "PYTHONUNBUFFERED": "1",
    })
    MODEL_VOLUME.commit()
    load_started = time.perf_counter()
    startup = subprocess.run(
        ["bash", "start.sh"],
        cwd=flash_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=3_600,
    )
    if startup.returncode != 0:
        detail = startup.stdout[-6_000:]
        if log_path.is_file():
            server_log = log_path.read_text(encoding="utf-8", errors="replace")
            log_lines = server_log.splitlines()
            markers = (
                "traceback", " error", "exception", "runtimeerror", "outofmemory",
                "killed", "assertion", "failed", "could not", "cannot",
            )
            focused: list[str] = []
            for index, line in enumerate(log_lines):
                lowered = line.casefold()
                if any(marker in lowered for marker in markers):
                    focused.extend(log_lines[max(0, index - 3):min(len(log_lines), index + 10)])
            detail += "\nServer log error context:\n" + "\n".join(dict.fromkeys(focused[-120:]))
            detail += "\nServer log tail:\n" + server_log[-8_000:]
        raise RuntimeError(f"Sophon start.sh exited {startup.returncode}: {detail}")
    ready_seconds = time.perf_counter() - load_started
    memory_peak = [0]
    memory_stop = threading.Event()
    memory_thread = threading.Thread(target=_nvidia_memory, args=(memory_stop, memory_peak), daemon=True)
    memory_thread.start()
    try:
        response = requests.get("http://127.0.0.1:8000/v1/models", timeout=30)
        response.raise_for_status()
        models = response.json().get("data") or []
        if not models or not isinstance(models[0].get("id"), str):
            raise RuntimeError("Sophon /v1/models returned no model id")
        model_id = models[0]["id"]
        prompt_config = json.loads((flash_dir / "config" / "system_prompt.json").read_text(encoding="utf-8"))
        system_prompt = str(prompt_config.get("en") or "") + "\n\n" + (
            f"Говори по-русски как Дед Мороз, тёпло и коротко, одним или двумя предложениями. "
            f"Звонок с {character_card['name']}. Знаешь только: {character_card['facts']}. "
            f"Подарок: {character_card['gift']}; другой не обещай. "
            "Отвечай на последние слова, не повторяй прошлую фразу и попрощайся на прощание. "
            "Не спрашивай адрес, не зови в гости и не проси открыть дверь."
        )
        MODEL_VOLUME.commit()
        yield {
            "kind": "metrics",
            "model_load_seconds": ready_seconds,
            "gpu_name": subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                check=True, capture_output=True, text=True,
            ).stdout.strip().splitlines()[0],
            "torch_version": str(__import__("torch").__version__),
            "model_repository": MODEL_REPOSITORY,
            "model_revision": MODEL_REVISION,
            "runtime_commit": CODE_COMMIT,
            "server_start_log": startup.stdout[-2_000:],
        }

        for index, item in enumerate(turns, start=1):
            started = time.perf_counter()
            first_audio = None
            audio_parts: list[object] = []
            text_parts: list[str] = []
            try:
                payload = {
                    "model": model_id,
                    "stream": True,
                    "modalities": ["text", "audio"],
                    "language": "ru",
                    "max_tokens": 300,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "voice": "chelsie",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": [
                            {"type": "text", "text": "<|audio|>"},
                            {"type": "input_audio", "input_audio": {
                                "data": base64.b64encode(item["audio"]).decode("ascii"),
                                "format": "wav",
                            }},
                        ]},
                    ],
                }
                with requests.post(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    json=payload,
                    stream=True,
                    timeout=(30, 900),
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if isinstance(line, bytes):
                            line = line.decode("utf-8", errors="replace")
                        if not line or not line.startswith("data:"):
                            continue
                        content = line[5:].strip()
                        if content == "[DONE]":
                            break
                        event = json.loads(content)
                        for choice in event.get("choices", []):
                            delta = (choice.get("delta") or {}).get("content")
                            if not isinstance(delta, str) or not delta:
                                continue
                            if event.get("modality") == "audio":
                                chunk, sample_rate = sf.read(
                                    io.BytesIO(base64.b64decode(delta)),
                                    dtype="float32",
                                    always_2d=False,
                                )
                                if sample_rate != 24_000:
                                    import scipy.signal
                                    from math import gcd
                                    common = gcd(int(sample_rate), 24_000)
                                    chunk = scipy.signal.resample_poly(
                                        np.asarray(chunk, dtype=np.float32),
                                        24_000 // common,
                                        int(sample_rate) // common,
                                    )
                                audio_parts.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
                                if first_audio is None:
                                    first_audio = time.perf_counter() - started
                            else:
                                text_parts.append(delta)
                if not audio_parts:
                    raise RuntimeError("Sophon returned text but no audio chunks")
                waveform = np.concatenate(audio_parts)
                if waveform.size == 0 or float(np.max(np.abs(waveform))) < 1e-5:
                    raise RuntimeError("Sophon audio is empty or silent")
                buffer = io.BytesIO()
                sf.write(buffer, waveform, 24_000, format="WAV", subtype="PCM_16")
                yield {
                    "id": item["id"],
                    "status": "ok",
                    "audio": buffer.getvalue(),
                    "answer_text": "".join(text_parts).strip(),
                    "input_seconds": float(item.get("input_seconds") or 0.0),
                    "output_seconds": float(waveform.size / 24_000),
                    "seconds": time.perf_counter() - started,
                    "time_to_first_audio_seconds": first_audio,
                    "batch_index": index,
                }
            except Exception as exc:
                yield {
                    "id": item["id"],
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "seconds": time.perf_counter() - started,
                    "time_to_first_audio_seconds": first_audio,
                    "batch_index": index,
                }
        yield {
            "kind": "metrics_update",
            "gpu_peak_memory_used_bytes": memory_peak[0],
            "remote_function_seconds": time.perf_counter() - function_started,
        }
    finally:
        memory_stop.set()
        memory_thread.join(timeout=3)
        subprocess.run(
            ["bash", "stop.sh"],
            cwd=flash_dir,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        MODEL_VOLUME.commit()

# Run the pinned official Haru-4B PyTorch implementation on a Modal GPU.
# Usage: uv run --project app/bench/modal modal run app/bench/modal_haru.py --turns out/bench/sources/kseniya/01.wav

from __future__ import annotations

import hashlib
import io
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

if modal.is_local():
    HARU_PROJECT = Path(__file__).resolve().parents[2] / "reference" / "haru"
else:
    HARU_PROJECT = Path("/.uv")
MODEL_VOLUME = modal.Volume.from_name(
    "dotcascade-haru-model-cache", create_if_missing=True, version=2,
)
MODEL_CACHE = "/model-cache"
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_sync(uv_project_dir=str(HARU_PROJECT), frozen=True)
)
app = modal.App("dotcascade-haru-benchmark")

RATE = 24_000
FRAME = 3_200
FRAME_SECONDS = FRAME / RATE
REPLY_SECONDS = 20.0
WAIT_SECONDS = 8.0
QUIET_SECONDS = 1.2
SPEECH_RMS = 500 / 32768.0
def _sha256(data: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(data)
    return digest.hexdigest()


def _check_pinned_file(path: Path, size: int, sha256: str) -> None:
    if path.stat().st_size != size:
        raise RuntimeError(f"Pinned file has the wrong size: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"Pinned file has the wrong SHA-256: {path.name}")


def _frames(audio):
    import numpy as np

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        samples = np.zeros(FRAME, dtype=np.float32)
    for start in range(0, samples.size, FRAME):
        chunk = samples[start : start + FRAME]
        if chunk.size < FRAME:
            chunk = np.pad(chunk, (0, FRAME - chunk.size))
        yield chunk


def _speaks(frame) -> bool:
    import numpy as np

    return any(character.isalnum() for character in frame.text) or float(
        np.sqrt(np.mean(np.asarray(frame.audio, dtype=np.float32) ** 2))
    ) >= SPEECH_RMS


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    import numpy as np

    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


@app.function(
    image=IMAGE,
    volumes={MODEL_CACHE: MODEL_VOLUME},
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=21_600,
)
def run_remote(
    turns: list[dict],
    character: dict,
    checkpoint: dict,
    voice_reference: bytes | None,
) -> dict:
    """Run one Haru session for all turns and return audio and timing records."""
    os.environ["HF_HOME"] = f"{MODEL_CACHE}/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from haru.audio import decode_audio, prepare_reference
    from haru.models.haru import HaruModel
    from haru.prompt import card_templates, render_card
    from haru.session import DuplexConfig, DuplexSession

    if not torch.cuda.is_available():
        raise RuntimeError("Modal did not provide a usable CUDA GPU")

    MODEL_VOLUME.reload()
    model_dir = Path(
        snapshot_download(
            checkpoint["repository"],
            revision=checkpoint["revision"],
            allow_patterns=list(checkpoint["files"]),
            cache_dir=f"{MODEL_CACHE}/huggingface",
        )
    )
    stamp = model_dir / ".pins-checked"
    if not stamp.is_file() or stamp.read_text(encoding="utf-8").strip() != checkpoint["revision"]:
        for name, (size, sha256) in checkpoint["files"].items():
            _check_pinned_file(model_dir / name, size, sha256)
        stamp.write_text(checkpoint["revision"] + "\n", encoding="utf-8")
        MODEL_VOLUME.commit()

    load_started = time.perf_counter()
    model = HaruModel.from_pretrained(str(model_dir), device="cuda")
    model_load_seconds = time.perf_counter() - load_started
    torch.cuda.reset_peak_memory_stats()

    system_prompt = render_card(character, card_templates()["templates"]["ru"])
    reference = None
    if voice_reference is not None:
        reference = prepare_reference(decode_audio(voice_reference))
        if reference.size < 3 * RATE:
            raise ValueError("The trimmed voice reference is shorter than 3 seconds")
    session = DuplexSession(
        model,
        system_prompt=system_prompt,
        reference=reference,
        config=DuplexConfig(speak_first=False),
    )

    first_frame_utc = datetime.now(timezone.utc).isoformat()
    first_frame_started = time.perf_counter()
    frame = session.start()
    first_frame_seconds = time.perf_counter() - first_frame_started
    step_seconds: list[float] = []
    outputs = []
    reply_limit = max(1, int(REPLY_SECONDS / FRAME_SECONDS))
    wait_limit = max(1, int(WAIT_SECONDS / FRAME_SECONDS))
    quiet_limit = max(1, int(QUIET_SECONDS / FRAME_SECONDS))

    for index, item in enumerate(turns):
        started_utc = first_frame_utc if index == 0 else datetime.now(timezone.utc).isoformat()
        started = first_frame_started if index == 0 else time.perf_counter()
        input_audio = decode_audio(item["audio"])
        during = [frame] if index == 0 else []
        for chunk in _frames(input_audio):
            frame = session.step(chunk)
            during.append(frame)
            step_seconds.append(float(frame.seconds))

        tail = []
        spoken = False
        quiet = 0
        hit_cap = False
        silence = np.zeros(FRAME, dtype=np.float32)
        for tail_index in range(reply_limit):
            frame = session.step(silence)
            tail.append(frame)
            step_seconds.append(float(frame.seconds))
            if _speaks(frame):
                spoken = True
                quiet = 0
            elif spoken:
                quiet += 1
                if quiet >= quiet_limit:
                    break
            elif tail_index + 1 >= wait_limit:
                break
        else:
            hit_cap = spoken

        audio_frames = during + tail
        audio = np.concatenate([np.asarray(part.audio, dtype=np.float32) for part in audio_frames])
        text = " ".join("".join(part.text for part in audio_frames).split())
        wav_buffer = io.BytesIO()
        sf.write(wav_buffer, audio, RATE, format="WAV", subtype="PCM_16")
        outputs.append(
            {
                "id": item["id"],
                "status": "ok",
                "audio": wav_buffer.getvalue(),
                "answer_text": text,
                "input_seconds": float(input_audio.size / RATE),
                "output_seconds": float(audio.size / RATE),
                "seconds": time.perf_counter() - started,
                "started_utc": started_utc,
                "hit_reply_cap": hit_cap,
            }
        )

    torch.cuda.synchronize()
    return {
        "turns": outputs,
        "model_load_seconds": model_load_seconds,
        "first_frame_seconds": first_frame_seconds,
        "frame_p50_seconds": _quantile(step_seconds, 0.50),
        "frame_p90_seconds": _quantile(step_seconds, 0.90),
        "frame_p99_seconds": _quantile(step_seconds, 0.99),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "torch_version": str(torch.__version__),
    }


@app.local_entrypoint()
def main(
    turns: str,
    card: str = "app/bench/demo-card.json",
    out: str = "out/bench/modal-haru",
    voice_reference: str = "",
    gpu: str = "L4",
) -> None:
    """Run pinned Haru on a Modal GPU and save the result files locally."""
    app_dir = Path(__file__).resolve().parents[1]
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    if str(HARU_PROJECT) not in sys.path:
        sys.path.insert(0, str(HARU_PROJECT))
    from bench.modal_client import execute
    from model_pin import MODEL as checkpoint

    execute(
        run_remote=run_remote,
        turns=turns,
        card=card,
        out=out,
        voice_reference=voice_reference,
        gpu=gpu,
        checkpoint=checkpoint,
    )

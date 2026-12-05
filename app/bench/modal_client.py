"""Run the pinned Haru session on Modal and save its artifacts locally."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

GPU_CHOICES = frozenset({
    "L4", "L40S", "A10", "A100", "A100-40GB", "A100-80GB", "H100", "H200",
})
_SENSITIVE_WORDS = ("secret", "token", "credential", "password", "private")


def _sensitive_path(path: Path) -> bool:
    for part in path.parts:
        name = part.casefold()
        if name == ".env" or name.startswith(".env."):
            return True
        if name.endswith((".pem", ".key", ".p12", ".pfx")):
            return True
        if any(word in name for word in _SENSITIVE_WORDS):
            return True
    return False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wav_info(path: Path, *, minimum_seconds: float = 0.0) -> dict[str, Any]:
    try:
        with wave.open(str(path), "rb") as audio:
            params = audio.getparams()
            seconds = audio.getnframes() / audio.getframerate()
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"Cannot read WAV file {path}: {exc}") from exc
    if params.framerate <= 0:
        raise ValueError(f"{path} has an invalid sample rate")
    if params.nchannels != 1 or params.sampwidth != 2 or params.comptype != "NONE":
        raise ValueError(f"{path} must be mono PCM16 WAV")
    if seconds < minimum_seconds:
        raise ValueError(f"{path} is shorter than {minimum_seconds:g} seconds")
    return {
        "sample_rate_hz": params.framerate,
        "channels": params.nchannels,
        "bits_per_sample": params.sampwidth * 8,
        "seconds": seconds,
        "bytes": path.stat().st_size,
    }


def _turn_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".wav":
            raise ValueError("Modal Haru inputs must be WAV files")
        paths = [path]
    elif path.is_dir():
        paths = sorted(path.glob("*.wav"), key=lambda item: item.name.casefold())
    else:
        raise ValueError(f"Input path does not exist: {path}")
    if not paths:
        raise ValueError(f"No WAV files found in {path}")
    for source in paths:
        if _sensitive_path(source):
            raise ValueError("An input path contains a name reserved for secrets or credentials")
    return paths


def _inputs(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    turns: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in _turn_files(path):
        info = _wav_info(source)
        turn_id = source.stem
        if turn_id in seen:
            raise ValueError(f"Duplicate turn name: {turn_id}")
        seen.add(turn_id)
        reference_path = source.with_suffix(".txt")
        reference_text = reference_path.read_text(encoding="utf-8").strip() if reference_path.is_file() else ""
        audio = source.read_bytes()
        turns.append({"id": turn_id, "audio": audio, "reference_text": reference_text})
        manifest.append(
            {
                "id": turn_id,
                "source_path": str(source.resolve()),
                "source_sha256": _sha256(audio),
                "reference_text": reference_text,
                **info,
            }
        )
    return turns, manifest


def _safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "turn"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _save_results(
    output: Path,
    result: dict[str, Any],
    *,
    run_id: str,
    gpu_requested: str,
    checkpoint: dict[str, Any],
    input_manifest: list[dict[str, Any]],
    card_bytes: bytes,
    voice_reference: Path | None,
) -> None:
    metrics = {key: value for key, value in result.items() if key != "turns"}
    rows: list[dict[str, Any]] = []
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    returned = result.get("turns")
    if not isinstance(returned, list):
        raise RuntimeError("Modal returned no turn results")
    for item in returned:
        turn_id = str(item.get("id") or "turn")
        audio_bytes = item.get("audio")
        audio_relative = ""
        output_sha256 = ""
        output_bytes = 0
        if isinstance(audio_bytes, bytes):
            name = _safe_filename(turn_id) + ".wav"
            audio_path = audio_dir / name
            audio_path.write_bytes(audio_bytes)
            audio_relative = str(Path("audio") / name)
            output_sha256 = _sha256(audio_bytes)
            output_bytes = len(audio_bytes)
        input_info = next((entry for entry in input_manifest if entry["id"] == turn_id), {})
        elapsed = float(item.get("seconds") or 0.0)
        input_seconds = float(item.get("input_seconds") or input_info.get("seconds") or 0.0)
        rows.append(
            {
                "run_id": run_id,
                "turn": turn_id,
                "status": str(item.get("status") or ("ok" if audio_relative else "error")),
                "reference_text": input_info.get("reference_text", ""),
                "answer_text": str(item.get("answer_text") or ""),
                "input_seconds": input_seconds,
                "output_seconds": float(item.get("output_seconds") or 0.0),
                "seconds": elapsed,
                "rtfx": input_seconds / elapsed if elapsed > 0 else None,
                "started_utc": str(item.get("started_utc") or ""),
                "hit_reply_cap": bool(item.get("hit_reply_cap", False)),
                "input_sha256": input_info.get("source_sha256", ""),
                "output_sha256": output_sha256,
                "output_bytes": output_bytes,
                "audio": audio_relative,
            }
        )

    _write_json(output / "input_manifest.json", input_manifest)
    _write_json(output / "metrics.json", metrics)
    with (output / "results.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    columns = list(rows[0]) if rows else []
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    successful = sum(row["status"] == "ok" for row in rows)
    duration = sum(float(row["output_seconds"] or 0.0) for row in rows)
    summary = [
        "# Haru GPU run",
        "",
        f"- Run: `{run_id}`",
        f"- Model: `{checkpoint['repository']}` at `{checkpoint['revision']}`",
        f"- Requested GPU: `{gpu_requested}`",
        f"- Actual GPU: `{metrics.get('gpu_name', 'unknown')}`",
        f"- PyTorch: `{metrics.get('torch_version', 'unknown')}`",
        f"- Turns: {successful}/{len(rows)} completed",
        f"- Model load: {float(metrics.get('model_load_seconds') or 0.0):.2f} s",
        f"- First frame: {float(metrics.get('first_frame_seconds') or 0.0):.3f} s",
        f"- Frame latency p50/p90/p99: {metrics.get('frame_p50_seconds')} / {metrics.get('frame_p90_seconds')} / {metrics.get('frame_p99_seconds')} s",
        f"- Generated audio: {duration:.2f} s",
        f"- Peak GPU memory reserved: {metrics.get('gpu_peak_reserved_bytes', 'unknown')} bytes",
        "",
        "The report records timing and generated audio. It does not score speech quality.",
    ]
    (output / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

    transcript = ["# Haru transcript", ""]
    for row in rows:
        transcript.extend(
            [
                f"## Turn {row['turn']}",
                "",
                "Reference:",
                "",
                row["reference_text"] or "(none supplied)",
                "",
                "Haru:",
                "",
                row["answer_text"] or "(no text returned)",
                "",
                f"Audio: `{row['audio'] or '(none)'}`",
                "",
            ]
        )
    (output / "transcript.md").write_text("\n".join(transcript), encoding="utf-8")

    run = {
        "run_id": run_id,
        "created_utc": _utc_now(),
        "state": "ok" if successful == len(rows) else "error",
        "model": checkpoint,
        "gpu_requested": gpu_requested,
        "gpu_name": metrics.get("gpu_name"),
        "model_volume": "dotcascade-haru-model-cache",
        "model_load_seconds": metrics.get("model_load_seconds"),
        "first_frame_seconds": metrics.get("first_frame_seconds"),
        "torch_version": metrics.get("torch_version"),
        "card_sha256": _sha256(card_bytes),
        "voice_reference": str(voice_reference.resolve()) if voice_reference else None,
        "turns": len(rows),
        "completed_turns": successful,
    }
    _write_json(output / "run.json", run)


def execute(
    *,
    run_remote,
    turns: str,
    card: str,
    out: str,
    voice_reference: str,
    gpu: str,
    checkpoint: dict[str, Any],
) -> Path:
    """Validate the requested WAVs, invoke Modal once, and save its results."""
    if gpu not in GPU_CHOICES:
        raise ValueError(f"Unsupported Modal GPU {gpu!r}; choose from {', '.join(sorted(GPU_CHOICES))}")
    turns_path = Path(turns).expanduser().resolve()
    card_path = Path(card).expanduser().resolve()
    if _sensitive_path(card_path):
        raise ValueError("A card path contains a name reserved for secrets or credentials")
    card_bytes = card_path.read_bytes()
    character = json.loads(card_bytes.decode("utf-8"))
    if not isinstance(character, dict):
        raise ValueError("The character card must contain a JSON object")
    turn_payload, input_manifest = _inputs(turns_path)
    voice_path = Path(voice_reference).expanduser().resolve() if voice_reference else None
    voice_bytes = None
    if voice_path is not None:
        if _sensitive_path(voice_path):
            raise ValueError("A voice-reference path contains a name reserved for secrets or credentials")
        _wav_info(voice_path, minimum_seconds=3.0)
        voice_bytes = voice_path.read_bytes()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output = Path(out).expanduser().resolve() / run_id
    output.mkdir(parents=True, exist_ok=False)
    call_timeout = 3600 if len(turn_payload) == 1 else 21_600
    input_bytes = sum(len(item["audio"]) for item in turn_payload)
    if voice_bytes is not None:
        input_bytes += len(voice_bytes)
    print(f"Uploading {len(turn_payload)} WAV turn(s), {input_bytes} audio bytes, and the character card to Modal.")
    for item in input_manifest:
        print(f"Input: {item['source_path']} ({item['bytes']} bytes)")
    print(f"Character card: {card_path} ({len(card_bytes)} bytes)")
    if voice_path is not None:
        print(f"Voice reference: {voice_path} ({voice_path.stat().st_size} bytes)")
    print("Modal compute is billable; CPU and memory are charged alongside the GPU.")
    print("Function inputs and outputs are retained for up to 7 days; the Haru model Volume persists until deleted.")
    print(f"Requested GPU: {gpu}; local artifacts will be saved under {output}.")
    _write_json(
        output / "run.json",
        {
            "run_id": run_id,
            "created_utc": _utc_now(),
            "state": "running",
            "model": checkpoint,
            "gpu_requested": gpu,
            "turns": len(turn_payload),
            "input_bytes": input_bytes,
            "data_handling": {
                "audio_and_card_uploaded_to_modal": True,
                "modal_function_payload_retention": "up to 7 days",
                "model_cache_volume_persists_until_deleted": True,
            },
        },
    )
    try:
        result = run_remote.with_options(gpu=gpu, timeout=call_timeout).remote(
            turn_payload,
            character,
            checkpoint,
            voice_bytes,
        )
        if not isinstance(result, dict):
            raise RuntimeError("Modal returned an invalid Haru result")
        _save_results(
            output,
            result,
            run_id=run_id,
            gpu_requested=gpu,
            checkpoint=checkpoint,
            input_manifest=input_manifest,
            card_bytes=card_bytes,
            voice_reference=voice_path,
        )
    except Exception as exc:
        failure = {
            "run_id": run_id,
            "created_utc": _utc_now(),
            "state": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "model": checkpoint,
            "gpu_requested": gpu,
            "turns": len(turn_payload),
        }
        _write_json(output / "failure.json", failure)
        raise RuntimeError(f"Modal Haru run failed; local artifacts are in {output}") from exc
    print(f"Haru results saved to {output}")
    return output

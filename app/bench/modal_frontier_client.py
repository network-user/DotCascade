"""Run Modal benchmark cells and durably save each turn beside CPU results."""

from __future__ import annotations

import array
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import subprocess
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from bench.characters import call_persona
from bench.modal_client import _inputs, _safe_filename, _sensitive_path, _sha256, _utc_now, _write_json

MODEL_CELLS = (
    {
        "id": "haru-122b-nvfp4",
        "title": "Haru-122B-A10B-Preview NVFP4",
        "gpu": "RTX-PRO-6000",
        "gpu_rate_usd_per_hour": 3.39,
        "hardware_note": "Blackwell, 96 GiB; NVFP4 checkpoint is about 80 GB",
        "model": "higurashi-ai/Haru-122B-A10B-Preview-NVFP4",
    },
    {
        "id": "qwen3-omni-30b-a3b",
        "title": "Qwen3-Omni-30B-A3B-Instruct",
        "gpu": "RTX-PRO-6000",
        "gpu_rate_usd_per_hour": 3.39,
        "hardware_note": "Blackwell, 96 GiB; 80 GiB GPU budget with host offload available",
        "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    },
    {
        "id": "sophon-realtime-4b-flash",
        "title": "Sophon-Realtime-4B-Flash",
        "gpu": "L4",
        "gpu_rate_usd_per_hour": 0.74,
        "hardware_note": "24 GiB; official estimate is about 21 GiB for Flash-4B",
        "model": "adventists-ai/Sophon-Realtime-4B-Flash",
    },
    {
        "id": "cascade-gigaam-rnnt-qwen4b-qwen-voice",
        "title": "GigaAM v4 RNN-T + Qwen3-4B Q4 + Qwen3-TTS 1.7B Q6 uncle_fu",
        "gpu": "T4",
        "gpu_rate_usd_per_hour": 0.54,
        "hardware_note": "16 GiB; GigaAM RNN-T runs on CPU as in the repository GPU profile",
        "model": "GigaAM v4 RNN-T / Qwen3-4B Q4_K_M / Qwen3-TTS 1.7B Q6_K",
    },
)


def _validate_card(path: Path) -> tuple[dict[str, str], bytes]:
    if _sensitive_path(path):
        raise ValueError("The character card path is reserved for secrets or credentials")
    raw = path.read_bytes()
    card = json.loads(raw.decode("utf-8"))
    if not isinstance(card, dict):
        raise ValueError("The character card must contain a JSON object")
    result: dict[str, str] = {}
    for key in ("name", "facts", "gift"):
        value = card.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"The character card has no non-empty {key}")
        result[key] = value.strip()
    return result, raw


def _audio_info(data: bytes) -> dict[str, Any]:
    try:
        with wave.open(__import__("io").BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            frames = wav.getnframes()
            samples = wav.readframes(frames)
    except (wave.Error, EOFError, OSError) as exc:
        return {"valid": False, "error": f"Invalid WAV: {exc}"}
    if channels != 1 or width != 2 or rate != 24_000 or frames < 1:
        return {
            "valid": False,
            "error": f"Expected non-empty mono PCM16 at 24000 Hz; got {channels} channel(s), {width * 8} bit, {rate} Hz",
        }
    pcm = array.array("h")
    pcm.frombytes(samples)
    if sys.byteorder != "little":
        pcm.byteswap()
    stride = max(1, len(pcm) // 50_000)
    sampled = pcm[::stride]
    peak = max((abs(value) for value in sampled), default=0)
    rms = math.sqrt(sum(value * value for value in sampled) / max(1, len(sampled))) / 32768
    seconds = frames / rate
    return {
        "valid": True,
        "channels": channels,
        "bits_per_sample": width * 8,
        "sample_rate_hz": rate,
        "seconds": seconds,
        "frames": frames,
        "peak": peak,
        "rms": rms,
        "audible": peak >= 100 and rms >= 0.001,
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _speech_executable(requested: str) -> Path:
    candidates: list[Path] = []
    if requested.strip():
        candidates.append(Path(requested).expanduser())
    configured = os.environ.get("DOTCASCADE_SPEECH_EXE", "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    for name in ("speech.exe", "speech"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    candidates.append(Path.home() / "AppData" / "Local" / "Programs" / "speech.cpp" / "current" / "speech.exe")
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        "Cannot find the local speech executable; pass --asr-executable or set DOTCASCADE_SPEECH_EXE"
    )


def _preflight_asr(executable: Path) -> None:
    result = subprocess.run(
        [str(executable), "models"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Local speech models preflight failed: {result.stderr[-2_000:]}")
    available = any(
        parts[0] == "qwen3-asr-0.6b" and parts[4] == "yes"
        for line in result.stdout.splitlines()
        if len(parts := line.split()) >= 5
    )
    if not available:
        raise RuntimeError(
            "Qwen3-ASR 0.6B is not fetched locally; run `speech pull qwen3-asr-0.6b` before the benchmark"
        )


def _validate_audio_speech(executable: Path, audio_path: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            [
                str(executable), "asr", "qwen3-asr-0.6b", "--format", "json",
                "--language", "ru", "--device", "cpu", str(audio_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-2_000:]
        return {"status": "error", "error": f"speech asr exited {result.returncode}: {detail}"}
    for line in result.stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("text"), str):
            return {"status": "ok", "text": value["text"].strip(), "stop": value.get("stop")}
    return {"status": "error", "error": "speech asr returned no JSON transcription"}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _cell_summary(path: Path, spec: dict, rows: list[dict], metrics: dict, wall_seconds: float) -> None:
    completed = sum(row["status"] == "ok" for row in rows)
    degraded = sum(row["status"] == "degraded" for row in rows)
    outputs = sum(float(row.get("output_seconds") or 0) for row in rows)
    remote_seconds = metrics.get("remote_function_seconds")
    if not isinstance(remote_seconds, (int, float)):
        remote_seconds = None
    estimate_seconds = remote_seconds if remote_seconds is not None else wall_seconds
    cost = estimate_seconds * float(spec["gpu_rate_usd_per_hour"]) / 3600 if estimate_seconds is not None else None
    summary = [
        f"# {spec['title']}",
        "",
        f"- Requested Modal GPU: `{spec['gpu']}`",
        f"- Reference GPU rate from the user's list: ${spec['gpu_rate_usd_per_hour']:.2f}/h",
        f"- Hardware selection: {spec['hardware_note']}",
        f"- Actual GPU: `{metrics.get('gpu_name', 'not reported')}`",
        f"- Model: `{spec['model']}`",
        f"- Turns with usable audio: {completed}/{len(rows)}",
        f"- Turns with low-level audio: {degraded}",
        f"- Generated audio: {outputs:.2f} s",
        f"- Model load/server ready: {metrics.get('model_load_seconds', 'not reported')} s",
        f"- Remote function time: {remote_seconds if remote_seconds is not None else 'not reported'} s",
        f"- GPU-only cost estimate from the supplied rate: {('$%.4f' % cost) if cost is not None else 'not available'}",
        "- CPU and memory charges are separate. The cost estimate uses the supplied GPU rate, not a provider invoice.",
        "- The estimate uses measured function runtime and excludes image-build or application-load time; check Modal Usage for the billed total.",
        "- Audio status checks only the WAV format and signal level; transcript accuracy is reviewed separately.",
        f"- Independent local ASR: {sum(row.get('audio_asr_status') == 'ok' for row in rows)}/{sum(bool(row.get('audio')) for row in rows)} WAV files transcribed.",
        "- Per-file ASR text and errors are in `audio_validation.json`; ASR is a transcript cross-check, not a subjective audio rating.",
        "",
    ]
    (path / "summary.md").write_text("\n".join(summary), encoding="utf-8")

    transcript = [f"# {spec['title']} transcript", ""]
    for row in rows:
        transcript.extend([
            f"## Turn {row['turn']}",
            "",
            "Reference:",
            "",
            row.get("reference_text") or "(none supplied)",
            "",
        ])
        if row.get("user_text"):
            transcript.extend(["ASR input:", "", row["user_text"], ""])
        if row.get("audio_asr_status") == "ok":
            transcript.extend(["Independent local ASR of generated audio:", "", row.get("audio_asr_text") or "(no words recognized)", ""])
        elif row.get("audio_asr_error"):
            transcript.extend(["Independent local ASR:", "", f"(error: {row['audio_asr_error']})", ""])
        transcript.extend([
            "Model output:",
            "",
            row.get("answer_text") or "(no transcript returned)",
            "",
            f"Audio: `{row.get('audio') or '(none)'}`",
            "",
        ])
    (path / "transcript.md").write_text("\n".join(transcript), encoding="utf-8")


def _run_cell(
    *,
    output_root: Path,
    run_id: str,
    spec: dict,
    remote_function,
    turns: list[dict],
    input_manifest: list[dict],
    character: dict[str, str],
    card_sha256: str,
    system_text: str,
    asr_executable: Path,
) -> dict[str, Any]:
    cell_dir = output_root / "modal" / spec["id"]
    audio_dir = cell_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    result_path = cell_dir / "results.jsonl"
    input_by_id = {entry["id"]: entry for entry in input_manifest}
    persona = call_persona(character, "ded-moroz")
    remote_character = {**character, "persona": persona}
    remote_turns = [
        {
            "id": item["id"],
            "audio": item["audio"],
            "reference_text": item["reference_text"],
            "input_seconds": input_by_id[item["id"]]["seconds"],
        }
        for item in turns
    ]
    metrics: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    emitted: set[str] = set()
    started = time.perf_counter()
    _write_json(
        cell_dir / "run.json",
        {
            "run_id": run_id,
            "cell": spec,
            "state": "running",
            "created_utc": _utc_now(),
            "turns": len(turns),
            "card_sha256": card_sha256,
            "data_handling": {
                "audio_and_card_uploaded_to_modal": True,
                "function_payload_retention": "up to 7 days",
                "model_cache_volume_persists_until_deleted": True,
            },
        },
    )
    try:
        if spec["id"].startswith("cascade-"):
            stream = remote_function.remote_gen(remote_turns, remote_character, system_text)
        else:
            stream = remote_function.remote_gen(remote_turns, remote_character)
        for event in stream:
            if not isinstance(event, dict):
                continue
            kind = event.get("kind")
            if kind in {"metrics", "metrics_update"}:
                metrics.update({key: value for key, value in event.items() if key != "kind"})
                _write_json(cell_dir / "metrics.json", metrics)
                continue
            turn_id = str(event.get("id") or "")
            if not turn_id:
                continue
            emitted.add(turn_id)
            input_row = input_by_id.get(turn_id, {})
            audio_bytes = event.get("audio")
            audio_relative = ""
            output_hash = ""
            output_bytes = 0
            output_info: dict[str, Any] = {}
            status = str(event.get("status") or "error")
            error = str(event.get("error") or "")
            if isinstance(audio_bytes, bytes):
                filename = _safe_filename(turn_id) + ".wav"
                destination = audio_dir / filename
                destination.write_bytes(audio_bytes)
                output_hash = _sha256(audio_bytes)
                output_bytes = len(audio_bytes)
                audio_relative = str(Path("audio") / filename)
                output_info = _audio_info(audio_bytes)
                if not output_info.get("valid"):
                    status = "error"
                    error = str(output_info.get("error") or "Generated audio failed validation")
                elif not output_info.get("audible") and status == "ok":
                    status = "degraded"
                    error = "The WAV is valid but the signal level is unusually low"
            elif status == "ok":
                status = "error"
                error = "The model returned no audio bytes"
            row = {
                "run_id": run_id,
                "cell": spec["id"],
                "model": spec["model"],
                "gpu": spec["gpu"],
                "turn": turn_id,
                "status": status,
                "reference_text": input_row.get("reference_text", ""),
                "user_text": str(event.get("user_text") or ""),
                "answer_text": str(event.get("answer_text") or ""),
                "input_seconds": event.get("input_seconds") or input_row.get("seconds"),
                "output_seconds": output_info.get("seconds") or event.get("output_seconds"),
                "seconds": event.get("seconds"),
                "asr_seconds": event.get("asr_seconds"),
                "llm_seconds": event.get("llm_seconds"),
                "tts_seconds": event.get("tts_seconds"),
                "time_to_first_audio_seconds": event.get("time_to_first_audio_seconds"),
                "hit_reply_cap": event.get("hit_reply_cap", False),
                "input_path": input_row.get("source_path", ""),
                "input_sha256": input_row.get("source_sha256", ""),
                "output_sha256": output_hash,
                "output_bytes": output_bytes,
                "audio_rms": output_info.get("rms"),
                "audio_peak": output_info.get("peak"),
                "audio": audio_relative,
                "error": error,
                "batch_index": event.get("batch_index"),
            }
            rows.append(row)
            _append_jsonl(result_path, row)
            print(f"{spec['id']}: {turn_id} {status}, audio={row['output_seconds']}s")
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        (cell_dir / "remote-error.txt").write_text(failure + "\n", encoding="utf-8")

    wall_seconds = time.perf_counter() - started
    for item in turns:
        turn_id = item["id"]
        if turn_id in emitted:
            continue
        input_row = input_by_id.get(turn_id, {})
        row = {
            "run_id": run_id,
            "cell": spec["id"],
            "model": spec["model"],
            "gpu": spec["gpu"],
            "turn": turn_id,
            "status": "error",
            "reference_text": input_row.get("reference_text", ""),
            "input_seconds": input_row.get("seconds"),
            "input_path": input_row.get("source_path", ""),
            "input_sha256": input_row.get("source_sha256", ""),
            "audio": "",
            "error": "No result returned by Modal" if not (cell_dir / "remote-error.txt").is_file() else (cell_dir / "remote-error.txt").read_text(encoding="utf-8").strip(),
        }
        rows.append(row)
        _append_jsonl(result_path, row)
    audio_audits: list[dict[str, Any]] = []
    for row in rows:
        if not row.get("audio"):
            continue
        audio_path = cell_dir / row["audio"]
        audit = _validate_audio_speech(asr_executable, audio_path)
        row["audio_asr_status"] = (
            "ok" if audit["status"] == "ok" and audit.get("text") else
            "empty" if audit["status"] == "ok" else
            "error"
        )
        row["audio_asr_text"] = audit.get("text", "")
        row["audio_asr_error"] = audit.get("error", "")
        audio_audits.append({"turn": row["turn"], "audio": row["audio"], **audit})
        print(f"{spec['id']}: ASR {row['turn']} {audit['status']}: {audit.get('text') or audit.get('error', '')}")
    _write_json(cell_dir / "audio_validation.json", {
        "executable": str(asr_executable),
        "model": "qwen3-asr-0.6b",
        "language": "ru",
        "device": "cpu",
        "results": audio_audits,
    })
    _write_jsonl(result_path, rows)
    _write_csv(cell_dir / "results.csv", rows)
    _write_json(cell_dir / "metrics.json", metrics)
    success = sum(row["status"] == "ok" for row in rows)
    degraded = sum(row["status"] == "degraded" for row in rows)
    audio_rows = [row for row in rows if row.get("audio")]
    audio_asr_failures = sum(row.get("audio_asr_status") != "ok" for row in audio_rows)
    state = (
        "ok" if success == len(turns) and audio_asr_failures == 0 else
        "degraded" if success + degraded == len(turns) else
        "error"
    )
    _write_json(
        cell_dir / "run.json",
        {
            "run_id": run_id,
            "cell": spec,
            "state": state,
            "created_utc": _utc_now(),
            "turns": len(turns),
            "completed_turns": success,
            "degraded_turns": degraded,
            "audio_asr_failures": audio_asr_failures,
            "card_sha256": card_sha256,
            "gpu_requested": spec["gpu"],
            "gpu_name": metrics.get("gpu_name"),
            "model_volume_persists_until_deleted": True,
            "function_payload_retention": "up to 7 days",
            "remote_function_seconds": metrics.get("remote_function_seconds"),
            "local_call_wall_seconds": wall_seconds,
        },
    )
    _cell_summary(cell_dir, spec, rows, metrics, wall_seconds)
    return {
        "cell": spec["id"],
        "state": state,
        "turns": len(rows),
        "completed_turns": success,
        "degraded_turns": degraded,
        "audio_asr_failures": audio_asr_failures,
        "gpu_name": metrics.get("gpu_name"),
        "gpu_seconds": metrics.get("remote_function_seconds"),
        "wall_seconds": wall_seconds,
        "summary": str(cell_dir / "summary.md"),
        "transcript": str(cell_dir / "transcript.md"),
    }


def execute(
    *,
    models: str,
    turns_path: str,
    card_path: str,
    out_root: str,
    remote_functions: dict[str, Callable],
    system_path: str,
    asr_executable: str = "",
) -> Path:
    requested = {part.strip() for part in models.split(",") if part.strip()}
    selected = [
        spec for spec in MODEL_CELLS
        if models == "all" or spec["id"] in requested
    ]
    if not selected:
        valid = ", ".join(spec["id"] for spec in MODEL_CELLS)
        raise ValueError(f"Unknown model cell {models!r}; choose all or one of: {valid}")
    source_path = Path(turns_path).expanduser().resolve()
    turns, manifest = _inputs(source_path)
    if any(entry["sample_rate_hz"] != 24_000 for entry in manifest):
        raise ValueError("The prepared CPU comparison inputs must be mono PCM16 WAV at 24000 Hz")
    card_file = Path(card_path).expanduser().resolve()
    character, card_bytes = _validate_card(card_file)
    system_file = Path(system_path).expanduser().resolve()
    system_text = system_file.read_text(encoding="utf-8")
    speech_executable = _speech_executable(asr_executable)
    _preflight_asr(speech_executable)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output_root = Path(out_root).expanduser().resolve() / run_id
    output_root.mkdir(parents=True, exist_ok=False)
    _write_json(output_root / "input_manifest.json", manifest)
    card_sha256 = hashlib.sha256(card_bytes).hexdigest()
    audio_bytes = sum(item["bytes"] for item in manifest)
    print(f"Run: {run_id}")
    print(f"Uploading {len(turns)} WAV turns ({audio_bytes} audio bytes) and one character card ({len(card_bytes)} bytes) to Modal.")
    for item in manifest:
        print(f"Input: {item['source_path']} ({item['bytes']} bytes)")
    print(f"Character card: {card_file} ({len(card_bytes)} bytes)")
    print("Modal GPU, CPU and memory are billable. Model Volumes persist until deleted; function payloads are retained up to 7 days.")
    print("GPU-only estimates in the reports use the hourly rates from the user's list; Modal CPU and RAM charges are separate.")
    print(f"Results will be written under {output_root}.")

    statuses = []
    run_metadata = {
        "run_id": run_id,
        "created_utc": _utc_now(),
        "state": "running",
        "source": str(source_path),
        "card_path": str(card_file),
        "card_sha256": card_sha256,
        "turns": len(turns),
        "cells": [spec["id"] for spec in selected],
        "gpu_rates_source": "user-supplied rate list",
        "audio_validation": {
            "executable": str(speech_executable),
            "model": "qwen3-asr-0.6b",
            "language": "ru",
            "device": "cpu",
        },
        "data_handling": {
            "audio_and_card_uploaded_to_modal": True,
            "function_payload_retention": "up to 7 days",
            "model_volumes_persist_until_deleted": True,
        },
    }
    _write_json(output_root / "run.json", run_metadata)
    for spec in selected:
        result = _run_cell(
            output_root=output_root,
            run_id=run_id,
            spec=spec,
            remote_function=remote_functions[spec["id"]],
            turns=turns,
            input_manifest=manifest,
            character=character,
            card_sha256=card_sha256,
            system_text=system_text,
            asr_executable=speech_executable,
        )
        statuses.append(result)
        run_metadata["cell_results"] = statuses
        _write_json(output_root / "run.json", run_metadata)

    summary = [
        "# Modal frontier speech benchmark",
        "",
        f"- Run: `{run_id}`",
        f"- Inputs: {len(turns)} prepared Kseniya turns, shared across every cell",
        f"- Card: `{card_file.name}` (SHA-256 `{card_sha256}`)",
        "- Audio files are validated locally for mono PCM16, 24 kHz, duration and signal level.",
        "- Independent local Qwen3-ASR transcriptions are recorded in each cell's `audio_validation.json`.",
        "- A cell is marked `degraded` when an audio file cannot be independently transcribed or ASR returns no words.",
        "- Cost estimates exclude CPU, memory, image-build and application-load charges; Modal Usage is the billed total.",
        "",
        "| Cell | State | Audio turns | ASR misses | GPU | Remote seconds | Summary |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for item in statuses:
        summary.append(
            f"| `{item['cell']}` | {item['state']} | {item['completed_turns']}/{item['turns']} | {item['audio_asr_failures']} | "
            f"{item['gpu_name'] or 'not reported'} | {item['gpu_seconds'] if item['gpu_seconds'] is not None else 'not reported'} | "
            f"[`summary.md`](modal/{item['cell']}/summary.md) |"
        )
    (output_root / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    overall = (
        "ok" if all(item["state"] == "ok" for item in statuses) else
        "degraded" if all(item["state"] in {"ok", "degraded"} for item in statuses) else
        "error"
    )
    run_metadata["state"] = overall
    run_metadata["finished_utc"] = _utc_now()
    run_metadata["cell_results"] = statuses
    _write_json(output_root / "run.json", run_metadata)
    print(f"Completed: {overall}. Results: {output_root}")
    return output_root

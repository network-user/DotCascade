"""Prepare immutable audio inputs for reproducible benchmark runs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SUPPORTED_EXTENSIONS = frozenset({".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"})
NORMALIZED_SAMPLE_RATE = 24_000
NORMALIZED_CHANNELS = 1
NORMALIZED_CODEC = "pcm_s16le"
DEFAULT_MAX_FILE_BYTES = 1 * 1024**3
DEFAULT_MAX_DURATION_S = 60 * 60
DEFAULT_TIMEOUT_S = 60 * 60
_REPO_ROOT = Path(__file__).resolve().parents[2]


class AudioInputError(RuntimeError):
    """An input or a required local audio tool is unavailable or invalid."""


@dataclass(frozen=True)
class PreparedTurn:
    """One normalized benchmark input and the metadata needed to reproduce it."""

    conversation_id: str
    turn_id: str
    order: int
    source_path: Path
    normalized_path: Path
    output_path: Path
    reference_text: str | None
    source_sha256: str
    source_size_bytes: int
    original_format: str
    original_codec: str
    original_duration_s: float
    original_sample_rate_hz: int
    original_channels: int
    original_channel_layout: str
    original_bits_per_sample: int | None
    normalized_source_duration_s: float
    normalized_sha256: str
    normalized_size_bytes: int
    output_sha256: str
    output_size_bytes: int
    source_reference_text: str | None
    duration_s: float
    offset_start_s: float
    offset_end_s: float
    segment_index: int | None = None


@dataclass(frozen=True)
class PreparedInputs:
    """The prepared turns and the immutable staging directory for one ingestion."""

    staging_dir: Path
    manifest_path: Path
    turns: list[PreparedTurn]
    vad_enabled: bool


@dataclass(frozen=True)
class _InputTurn:
    conversation_id: str
    turn_id: str
    order: int
    path: Path
    reference_text: str | None
    relative_path: str


@dataclass(frozen=True)
class _Probe:
    format_name: str
    codec_name: str
    duration_s: float
    sample_rate_hz: int
    channels: int
    channel_layout: str
    bits_per_sample: int | None


def prepare_inputs(
    source: str | Path,
    staging_dir: str | Path,
    *,
    manifest_path: str | Path | None = None,
    ffmpeg_bin: str | Path | None = None,
    ffprobe_bin: str | Path | None = None,
    vad_split: bool | None = None,
    speech_bin: str | Path | None = None,
    vad_model: str | Path | None = None,
    max_file_bytes: int | None = DEFAULT_MAX_FILE_BYTES,
    max_duration_s: float | None = DEFAULT_MAX_DURATION_S,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> PreparedInputs:
    """Validate inputs, normalize them, and optionally split one recording with local VAD.

    A directory uses its ``manifest.json`` when present; otherwise its direct audio files
    form one ordered conversation. A manifest is a JSON object with ``conversations`` and
    ``turns`` arrays, or a single-conversation object with a top-level ``turns`` array.
    Each turn names a relative ``audio`` path and may contain ``reference_text``. The
    manifest shape is ``{"conversations": [{"id": "call", "turns": [{"id": "01",
    "audio": "01.wav", "reference_text": "Hello"}]}]}``. A direct audio file is VAD-split
    by default; a directory keeps its files as separate turns.
    """
    if not str(source).strip() or not str(staging_dir).strip():
        raise AudioInputError("source and staging_dir must not be empty")
    source_path = Path(source).expanduser()
    stage_root = Path(staging_dir).expanduser()
    _assert_safe_path(source_path, "audio input")
    _assert_safe_path(stage_root, "staging directory")
    if manifest_path is not None:
        _assert_safe_path(Path(manifest_path).expanduser(), "input manifest")
    if vad_split is not None and not isinstance(vad_split, bool):
        raise AudioInputError("vad_split must be a boolean or None")
    _validate_limits(max_file_bytes, max_duration_s, timeout_s)

    ffmpeg = _resolve_executable(ffmpeg_bin, "ffmpeg")
    ffprobe = _resolve_executable(ffprobe_bin, "ffprobe", sibling_of=ffmpeg)
    entries, input_root = _collect_inputs(source_path, manifest_path)
    direct_single_file = (
        manifest_path is None
        and source_path.is_file()
        and source_path.name.lower() != "manifest.json"
        and source_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    use_vad = direct_single_file if vad_split is None else vad_split
    stage_root = stage_root.resolve()
    input_root = input_root.resolve()
    if stage_root.exists() and not stage_root.is_dir():
        raise AudioInputError(f"Staging path is not a directory: {stage_root}")
    _validate_source_set(entries, input_root, max_file_bytes)
    source_facts = {entry.path: _file_facts(entry.path) for entry in entries}
    probes = {
        entry.path: _probe_audio(ffprobe, entry.path, timeout_s, max_duration_s)
        for entry in entries
    }

    vad_executable: Path | None = None
    vad_weights: Path | None = None
    if use_vad:
        if len(entries) != 1:
            raise AudioInputError("VAD splitting accepts exactly one source audio file")
        vad_executable = _resolve_executable(speech_bin or os.environ.get("BENCH_SPEECH"), "speech")
        vad_weights = _resolve_vad_model(vad_model)

    _make_directory(stage_root, parents=True, exist_ok=True)
    run_dir = stage_root / _new_run_name()
    _make_directory(run_dir, parents=False, exist_ok=False)

    normalized_dir = run_dir / "normalized"
    audio_dir = run_dir / "audio"
    logs_dir = run_dir / "logs"
    _make_directory(normalized_dir, parents=False, exist_ok=False)
    _make_directory(audio_dir, parents=False, exist_ok=False)
    _make_directory(logs_dir, parents=False, exist_ok=False)

    turns: list[PreparedTurn] = []
    for index, entry in enumerate(entries, start=1):
        probe = probes[entry.path]
        _assert_unchanged(entry.path, source_facts[entry.path])
        normalized_path = normalized_dir / f"turn-{index:06d}.wav"
        ffmpeg_log = logs_dir / f"turn-{index:06d}.ffmpeg.stderr.txt"
        _normalize(ffmpeg, entry.path, normalized_path, ffmpeg_log, timeout_s)
        _assert_unchanged(entry.path, source_facts[entry.path])
        normalized_probe = _probe_audio(ffprobe, normalized_path, timeout_s, None)
        _validate_normalized(normalized_probe, normalized_path)

        common = {
            "conversation_id": entry.conversation_id,
            "turn_id": entry.turn_id,
            "order": entry.order,
            "source_path": entry.path,
            "reference_text": entry.reference_text,
            "source_sha256": source_facts[entry.path][1],
            "source_size_bytes": source_facts[entry.path][0],
            "original_format": probe.format_name,
            "original_codec": probe.codec_name,
            "original_duration_s": probe.duration_s,
            "original_sample_rate_hz": probe.sample_rate_hz,
            "original_channels": probe.channels,
            "original_channel_layout": probe.channel_layout,
            "original_bits_per_sample": probe.bits_per_sample,
            "normalized_source_duration_s": normalized_probe.duration_s,
            "normalized_path": normalized_path,
            "normalized_sha256": _sha256_file(normalized_path),
            "normalized_size_bytes": normalized_path.stat().st_size,
            "source_reference_text": entry.reference_text,
        }

        if use_vad:
            assert vad_executable is not None and vad_weights is not None
            vad_turns = _split_with_vad(
                vad_executable,
                vad_weights,
                normalized_path,
                audio_dir,
                logs_dir,
                index,
                entry,
                common,
                ffprobe,
                timeout_s,
            )
            turns.extend(vad_turns)
        else:
            output_path = normalized_path
            turns.append(_prepared_turn(
                common,
                output_path,
                entry.order,
                _sha256_file(output_path),
                normalized_probe.duration_s,
                0.0,
                normalized_probe.duration_s,
                None,
            ))

    if not turns:
        raise AudioInputError("No audio turns were prepared")

    output_manifest = run_dir / "manifest.json"
    _write_manifest(
        output_manifest,
        run_dir,
        input_root,
        turns,
        ffmpeg,
        ffprobe,
        vad_executable,
        vad_weights,
    )
    return PreparedInputs(run_dir, output_manifest, turns, use_vad)


def _validate_limits(
    max_file_bytes: int | None,
    max_duration_s: float | None,
    timeout_s: float,
) -> None:
    if max_file_bytes is not None and (
        isinstance(max_file_bytes, bool) or not isinstance(max_file_bytes, int) or max_file_bytes <= 0
    ):
        raise AudioInputError("max_file_bytes must be a positive integer or None")
    if max_duration_s is not None and (
        not isinstance(max_duration_s, (int, float))
        or isinstance(max_duration_s, bool)
        or not math.isfinite(float(max_duration_s))
        or max_duration_s <= 0
    ):
        raise AudioInputError("max_duration_s must be a finite positive number or None")
    if (
        not isinstance(timeout_s, (int, float))
        or isinstance(timeout_s, bool)
        or not math.isfinite(float(timeout_s))
        or timeout_s <= 0
    ):
        raise AudioInputError("timeout_s must be a finite positive number")


def _resolve_executable(
    requested: str | Path | None,
    default_name: str,
    *,
    sibling_of: Path | None = None,
) -> Path:
    chosen = str(requested).strip() if requested is not None else ""
    if chosen:
        found = shutil.which(chosen)
        candidate = Path(found) if found else Path(chosen).expanduser()
    elif sibling_of is not None:
        suffix = ".exe" if os.name == "nt" else ""
        sibling = sibling_of.with_name(f"{default_name}{suffix}")
        found = shutil.which(default_name)
        candidate = sibling if sibling.is_file() else Path(found) if found else Path(default_name)
    else:
        found = shutil.which(default_name)
        candidate = Path(found) if found else Path(default_name)
    if not candidate.is_file():
        raise AudioInputError(f"Required tool '{default_name}' was not found: {candidate}")
    return candidate.resolve()


def _resolve_vad_model(requested: str | Path | None) -> Path:
    chosen = str(requested).strip() if requested is not None else "silero-vad"
    candidate = Path(chosen).expanduser()
    if candidate.is_file():
        return candidate.resolve()

    if chosen not in {"silero-vad", ""}:
        raise AudioInputError(f"VAD model file was not found: {candidate}")

    model_dirs: list[Path] = []
    configured = os.environ.get("SPEECH_MODEL_DIR", "").strip()
    if configured:
        model_dirs.append(Path(configured).expanduser())
    model_dirs.append(_REPO_ROOT / "models")
    for directory in model_dirs:
        matches = sorted(directory.glob("silero-vad*.gguf")) if directory.is_dir() else []
        if matches:
            return matches[0].resolve()
    raise AudioInputError(
        "VAD splitting needs a local speech binary and a local Silero VAD GGUF; "
        "install them before preparing inputs"
    )


def _collect_inputs(
    source: Path,
    manifest_path: str | Path | None,
) -> tuple[list[_InputTurn], Path]:
    explicit_manifest = Path(manifest_path).expanduser() if manifest_path is not None else None
    if explicit_manifest is not None:
        _assert_safe_path(explicit_manifest, "input manifest")
        if not explicit_manifest.is_file():
            raise AudioInputError(f"Manifest file was not found: {explicit_manifest}")
        return _read_manifest(explicit_manifest)

    if not source.exists():
        raise AudioInputError(f"Audio input was not found: {source}")
    if source.is_file():
        if source.name.lower() == "manifest.json":
            return _read_manifest(source)
        root = source.resolve().parent
        return [_from_direct_file(source.resolve(), root, root.name or "conversation", 1)], root
    if not source.is_dir():
        raise AudioInputError(f"Audio input is not a file or directory: {source}")

    root = source.resolve()
    discovered_manifest = root / "manifest.json"
    if discovered_manifest.is_file():
        return _read_manifest(discovered_manifest)
    files = sorted(
        (path.resolve() for path in root.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda path: path.name.casefold(),
    )
    if not files:
        raise AudioInputError(f"No supported audio files were found in {root}")
    turns = [_from_direct_file(path, root, root.name or "conversation", index) for index, path in enumerate(files, 1)]
    return turns, root


def _from_direct_file(path: Path, root: Path, conversation_id: str, order: int) -> _InputTurn:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioInputError(f"Unsupported audio extension '{path.suffix}': {path}")
    resolved = path.resolve()
    if not _is_relative_to(resolved, root.resolve()):
        raise AudioInputError(f"Audio file resolves outside the input folder: {path}")
    sidecar = resolved.with_suffix(".txt")
    reference_text = _read_sidecar(sidecar, root) if sidecar.is_file() else None
    return _InputTurn(
        conversation_id=conversation_id,
        turn_id=path.stem,
        order=order,
        path=resolved,
        reference_text=reference_text,
        relative_path=resolved.relative_to(root.resolve()).as_posix(),
    )


def _read_manifest(path: Path) -> tuple[list[_InputTurn], Path]:
    _assert_safe_path(path, "input manifest")
    root = path.parent.resolve()
    resolved_manifest = path.resolve()
    if not _is_relative_to(resolved_manifest, root):
        raise AudioInputError(f"Manifest resolves outside its folder: {path}")
    path = resolved_manifest
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AudioInputError(f"Cannot read manifest {path}: {exc}") from exc

    conversation_rows: list[tuple[str, list[Any]]]
    if isinstance(document, dict) and isinstance(document.get("conversations"), list):
        conversation_rows = []
        for index, conversation in enumerate(document["conversations"], 1):
            if not isinstance(conversation, dict) or not isinstance(conversation.get("turns"), list):
                raise AudioInputError(f"Manifest conversation {index} must contain a turns array")
            conversation_id = _identifier(
                conversation.get("conversation_id", conversation.get("id")),
                f"conversation-{index:03d}",
                "conversation_id",
            )
            conversation_rows.append((conversation_id, conversation["turns"]))
    elif isinstance(document, dict) and isinstance(document.get("turns"), list):
        conversation_id = _identifier(document.get("conversation_id", document.get("id")), "conversation-001", "conversation_id")
        conversation_rows = [(conversation_id, document["turns"])]
    elif isinstance(document, list):
        if document and all(isinstance(item, dict) and isinstance(item.get("turns"), list) for item in document):
            conversation_rows = []
            for index, conversation in enumerate(document, 1):
                conversation_id = _identifier(
                    conversation.get("conversation_id", conversation.get("id")),
                    f"conversation-{index:03d}",
                    "conversation_id",
                )
                conversation_rows.append((conversation_id, conversation["turns"]))
        elif all(isinstance(item, dict) for item in document):
            if document and all(
                isinstance(item.get("path"), str)
                and item.get("speaker")
                and item.get("id") is not None
                for item in document
            ) and all(
                str(item["path"]).replace("\\", "/").startswith("out/bench/sources/")
                for item in document
            ):
                root = _REPO_ROOT
            grouped: dict[str, list[Any]] = {}
            for index, turn in enumerate(document, 1):
                conversation_id = _identifier(
                    turn.get("conversation_id", turn.get("speaker")),
                    "conversation-001",
                    "conversation_id",
                )
                grouped.setdefault(conversation_id, []).append({
                    **turn,
                    "order": turn.get("order", len(grouped.get(conversation_id, [])) + 1),
                })
            conversation_rows = list(grouped.items())
        else:
            conversation_rows = [("conversation-001", document)]
    else:
        raise AudioInputError("Manifest must contain a conversations array or a turns array")

    seen_conversations: set[str] = set()
    entries: list[_InputTurn] = []
    for conversation_id, raw_turns in conversation_rows:
        if conversation_id in seen_conversations:
            raise AudioInputError(f"Duplicate conversation_id in manifest: {conversation_id}")
        seen_conversations.add(conversation_id)
        seen_turns: set[str] = set()
        seen_orders: set[int] = set()
        conversation_entries: list[_InputTurn] = []
        for index, turn in enumerate(raw_turns, 1):
            if not isinstance(turn, dict):
                raise AudioInputError(f"Turn {index} in {conversation_id} must be an object")
            raw_audio = turn.get(
                "audio",
                turn.get("path", turn.get("file", turn.get("output_path", turn.get("normalized_path")))),
            )
            if not isinstance(raw_audio, str) or not raw_audio.strip():
                raise AudioInputError(f"Turn {index} in {conversation_id} has no audio path")
            relative = Path(raw_audio)
            if relative.is_absolute():
                raise AudioInputError(f"Manifest audio paths must be relative: {raw_audio}")
            if relative.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise AudioInputError(f"Unsupported audio extension '{relative.suffix}': {raw_audio}")
            audio_path = (root / relative).resolve()
            _assert_safe_path(audio_path, "audio input")
            if not _is_relative_to(audio_path, root):
                raise AudioInputError(f"Manifest audio path leaves its folder: {raw_audio}")
            turn_id = _identifier(turn.get("turn_id", turn.get("id")), f"turn-{index:03d}", "turn_id")
            if turn_id in seen_turns:
                raise AudioInputError(f"Duplicate turn_id in {conversation_id}: {turn_id}")
            seen_turns.add(turn_id)
            text = turn.get("reference_text", turn.get("text"))
            if text is not None and not isinstance(text, str):
                raise AudioInputError(f"reference_text for {conversation_id}/{turn_id} must be a string")
            sidecar = audio_path.with_suffix(".txt")
            if sidecar.is_file() and not _is_relative_to(sidecar.resolve(), root):
                raise AudioInputError(f"Reference text resolves outside the manifest folder: {sidecar}")
            reference_text = text.strip() if text is not None else (_read_sidecar(sidecar, root) if sidecar.is_file() else None)
            order = turn.get("order", index)
            if isinstance(order, bool) or not isinstance(order, int) or order <= 0:
                raise AudioInputError(f"order for {conversation_id}/{turn_id} must be a positive integer")
            if order in seen_orders:
                raise AudioInputError(f"Duplicate order in {conversation_id}: {order}")
            seen_orders.add(order)
            conversation_entries.append(_InputTurn(
                conversation_id=conversation_id,
                turn_id=turn_id,
                order=order,
                path=audio_path,
                reference_text=reference_text or None,
                relative_path=audio_path.relative_to(root).as_posix(),
            ))
        entries.extend(sorted(conversation_entries, key=lambda item: item.order))

    if not entries:
        raise AudioInputError(f"Manifest contains no audio turns: {path}")
    return entries, root


def _identifier(value: Any, default: str, field: str) -> str:
    if value is None:
        return default
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise AudioInputError(f"{field} must be a string or integer")
    rendered = str(value).strip()
    if not rendered or len(rendered) > 200:
        raise AudioInputError(f"{field} must contain 1 to 200 characters")
    return rendered


def _read_sidecar(path: Path, root: Path) -> str:
    _assert_safe_path(path, "reference text")
    resolved = path.resolve()
    if not _is_relative_to(resolved, root.resolve()):
        raise AudioInputError(f"Reference text resolves outside the input folder: {path}")
    try:
        return resolved.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as exc:
        raise AudioInputError(f"Cannot read reference text {path}: {exc}") from exc


def _validate_source_set(
    entries: list[_InputTurn],
    root: Path,
    max_file_bytes: int | None,
) -> None:
    for entry in entries:
        path = entry.path
        _assert_safe_path(path, "audio input")
        if not path.is_file():
            raise AudioInputError(f"Audio file was not found: {path}")
        if not _is_relative_to(path.resolve(), root.resolve()):
            raise AudioInputError(f"Audio file resolves outside the input folder: {entry.relative_path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise AudioInputError(f"Unsupported audio extension '{path.suffix}': {path}")
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise AudioInputError(f"Cannot inspect audio file {path}: {exc}") from exc
        if size <= 0:
            raise AudioInputError(f"Audio file is empty: {path}")
        if max_file_bytes is not None and size > max_file_bytes:
            raise AudioInputError(f"Audio file exceeds max_file_bytes ({max_file_bytes}): {path}")


def _probe_audio(
    ffprobe: Path,
    path: Path,
    timeout_s: float,
    max_duration_s: float | None,
) -> _Probe:
    argv = [
        str(ffprobe), "-v", "error", "-select_streams", "a:0",
        "-show_entries",
        "format=format_name,duration:stream=codec_name,sample_rate,channels,channel_layout,bits_per_sample,bits_per_raw_sample,duration",
        "-of", "json", str(path),
    ]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        raise AudioInputError(f"ffprobe timed out while reading {path}") from exc
    except OSError as exc:
        raise AudioInputError(f"Could not start ffprobe for {path}: {exc}") from exc
    if completed.returncode != 0:
        detail = _clip(completed.stderr)
        raise AudioInputError(f"ffprobe could not read {path}: {detail or completed.returncode}")
    try:
        data = json.loads(completed.stdout)
        streams = data.get("streams")
        formats = data.get("format") or {}
        if not isinstance(formats, dict):
            formats = {}
        stream = streams[0] if isinstance(streams, list) and streams else None
    except (json.JSONDecodeError, AttributeError, IndexError, TypeError) as exc:
        raise AudioInputError(f"ffprobe returned invalid metadata for {path}") from exc
    if not isinstance(stream, dict):
        raise AudioInputError(f"No audio stream was found in {path}")

    duration = _positive_float(stream.get("duration")) or _positive_float(formats.get("duration"))
    sample_rate = _positive_int(stream.get("sample_rate"))
    channels = _positive_int(stream.get("channels"))
    if duration is None or sample_rate is None or channels is None:
        raise AudioInputError(f"Audio metadata is incomplete in {path}")
    if max_duration_s is not None and duration > max_duration_s:
        raise AudioInputError(f"Audio duration exceeds max_duration_s ({max_duration_s:g}): {path}")

    return _Probe(
        format_name=str(formats.get("format_name") or path.suffix.lower().lstrip(".")),
        codec_name=str(stream.get("codec_name") or "unknown"),
        duration_s=duration,
        sample_rate_hz=sample_rate,
        channels=channels,
        channel_layout=str(stream.get("channel_layout") or "unknown"),
        bits_per_sample=_positive_int(stream.get("bits_per_raw_sample")) or _positive_int(stream.get("bits_per_sample")),
    )


def _normalize(ffmpeg: Path, source: Path, output: Path, log_path: Path, timeout_s: float) -> None:
    argv = [
        str(ffmpeg), "-nostdin", "-hide_banner", "-v", "error", "-n",
        "-i", str(source), "-map", "0:a:0", "-vn", "-map_metadata", "-1",
        "-ac", str(NORMALIZED_CHANNELS), "-ar", str(NORMALIZED_SAMPLE_RATE),
        "-c:a", NORMALIZED_CODEC, "-f", "wav", str(output),
    ]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        _write_new(log_path, _as_bytes(exc.stderr or "ffmpeg timed out\n"))
        raise AudioInputError(f"ffmpeg timed out while normalizing {source}") from exc
    except OSError as exc:
        raise AudioInputError(f"Could not start ffmpeg for {source}: {exc}") from exc
    _write_new(log_path, completed.stderr.encode("utf-8", errors="replace"))
    if completed.returncode != 0:
        raise AudioInputError(f"ffmpeg could not normalize {source}: {_clip(completed.stderr) or completed.returncode}")
    if not output.is_file() or output.stat().st_size <= 44:
        raise AudioInputError(f"ffmpeg produced an empty normalized WAV for {source}")


def _validate_normalized(probe: _Probe, path: Path) -> None:
    if probe.sample_rate_hz != NORMALIZED_SAMPLE_RATE or probe.channels != NORMALIZED_CHANNELS:
        raise AudioInputError(f"Normalized WAV has unexpected audio parameters: {path}")
    if probe.codec_name != NORMALIZED_CODEC:
        raise AudioInputError(f"Normalized WAV is not {NORMALIZED_CODEC}: {path}")


def _split_with_vad(
    speech: Path,
    model: Path,
    normalized_path: Path,
    audio_dir: Path,
    logs_dir: Path,
    index: int,
    entry: _InputTurn,
    common: dict[str, Any],
    ffprobe: Path,
    timeout_s: float,
) -> list[PreparedTurn]:
    split_dir = audio_dir / f"input-{index:06d}"
    _make_directory(split_dir, parents=False, exist_ok=False)
    stdout_path = logs_dir / f"turn-{index:06d}.vad.stdout.jsonl"
    stderr_path = logs_dir / f"turn-{index:06d}.vad.stderr.txt"
    argv = [
        str(speech), "vad", str(model), "--device", "cpu", "--format", "json",
        "--split", str(split_dir), str(normalized_path),
    ]
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        _write_new(stdout_path, _as_bytes(exc.stdout or ""))
        _write_new(stderr_path, _as_bytes(exc.stderr or "speech vad timed out\n"))
        raise AudioInputError(f"speech vad timed out while splitting {entry.path}") from exc
    except OSError as exc:
        raise AudioInputError(f"Could not start speech vad for {entry.path}: {exc}") from exc
    _write_new(stdout_path, completed.stdout.encode("utf-8", errors="replace"))
    _write_new(stderr_path, completed.stderr.encode("utf-8", errors="replace"))
    if completed.returncode != 0:
        raise AudioInputError(f"speech vad failed for {entry.path}: {_clip(completed.stderr) or completed.returncode}")

    try:
        records = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
        record = next(item for item in records if isinstance(item, dict) and isinstance(item.get("regions"), list))
        regions = record["regions"]
    except (json.JSONDecodeError, StopIteration, TypeError) as exc:
        raise AudioInputError(f"speech vad returned invalid JSON for {entry.path}") from exc
    if not regions:
        raise AudioInputError(f"speech vad found no speech in {entry.path}; benchmark models were not started")

    stem = normalized_path.stem
    digits = len(str(len(regions)))
    turns: list[PreparedTurn] = []
    previous_end = 0.0
    for segment_index, region in enumerate(regions, 1):
        if not isinstance(region, dict):
            raise AudioInputError(f"speech vad region {segment_index} is not an object")
        start = _nonnegative_float(region.get("start"))
        end = _positive_float(region.get("end"))
        if start is None or end is None or end <= start or start < previous_end:
            raise AudioInputError(f"speech vad returned invalid offsets for region {segment_index}")
        if end > common["normalized_source_duration_s"] + 0.05:
            raise AudioInputError(f"speech vad region {segment_index} exceeds the source duration")
        region_name = f"{stem}-{segment_index:0{digits}d}.wav"
        output_path = split_dir / region_name
        if not output_path.is_file() or output_path.stat().st_size <= 44:
            raise AudioInputError(f"speech vad did not write region {segment_index} for {entry.path}")
        segment_probe = _probe_audio(ffprobe, output_path, timeout_s, None)
        _validate_normalized(segment_probe, output_path)
        turns.append(_prepared_turn(
            common,
            output_path,
            segment_index,
            _sha256_file(output_path),
            segment_probe.duration_s,
            start,
            end,
            segment_index,
        ))
        previous_end = end
    return turns


def _prepared_turn(
    common: dict[str, Any],
    output_path: Path,
    order: int,
    output_sha256: str,
    duration_s: float,
    offset_start_s: float,
    offset_end_s: float,
    segment_index: int | None,
) -> PreparedTurn:
    turn_id = str(common["turn_id"])
    if segment_index is not None:
        turn_id = f"{turn_id}-vad-{segment_index:03d}"
    return PreparedTurn(
        conversation_id=str(common["conversation_id"]),
        turn_id=turn_id,
        order=order,
        source_path=Path(common["source_path"]),
        normalized_path=Path(common["normalized_path"]),
        output_path=output_path,
        source_sha256=str(common["source_sha256"]),
        source_size_bytes=int(common["source_size_bytes"]),
        original_format=str(common["original_format"]),
        original_codec=str(common["original_codec"]),
        original_duration_s=float(common["original_duration_s"]),
        original_sample_rate_hz=int(common["original_sample_rate_hz"]),
        original_channels=int(common["original_channels"]),
        original_channel_layout=str(common["original_channel_layout"]),
        original_bits_per_sample=common["original_bits_per_sample"],
        normalized_source_duration_s=float(common["normalized_source_duration_s"]),
        normalized_sha256=str(common["normalized_sha256"]),
        normalized_size_bytes=int(common["normalized_size_bytes"]),
        output_sha256=output_sha256,
        output_size_bytes=output_path.stat().st_size,
        source_reference_text=common["source_reference_text"],
        reference_text=common["reference_text"] if segment_index is None else None,
        duration_s=duration_s,
        offset_start_s=offset_start_s,
        offset_end_s=offset_end_s,
        segment_index=segment_index,
    )


def _write_manifest(
    destination: Path,
    run_dir: Path,
    input_root: Path,
    turns: list[PreparedTurn],
    ffmpeg: Path,
    ffprobe: Path,
    speech: Path | None,
    vad_model: Path | None,
) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for turn in turns:
        row = asdict(turn)
        row["source_path"] = _relative_or_name(turn.source_path, input_root)
        row["normalized_path"] = turn.normalized_path.relative_to(run_dir).as_posix()
        row["output_path"] = turn.output_path.relative_to(run_dir).as_posix()
        groups.setdefault(turn.conversation_id, []).append(row)

    document = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "normalization": {
            "sample_rate_hz": NORMALIZED_SAMPLE_RATE,
            "channels": NORMALIZED_CHANNELS,
            "codec": NORMALIZED_CODEC,
            "ffmpeg": str(ffmpeg),
            "ffprobe": str(ffprobe),
        },
        "vad": {
            "enabled": speech is not None,
            "command": str(speech) if speech else None,
            "model": str(vad_model) if vad_model else None,
        },
        "conversations": [
            {"conversation_id": conversation_id, "turns": rows}
            for conversation_id, rows in groups.items()
        ],
    }
    data = (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _write_new(destination, data)


def _relative_or_name(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def _new_run_name() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"ingest-{timestamp}-{uuid.uuid4().hex[:8]}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise AudioInputError(f"Cannot read audio file {path}: {exc}") from exc
    return digest.hexdigest()


def _file_facts(path: Path) -> tuple[int, str]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise AudioInputError(f"Cannot inspect audio file {path}: {exc}") from exc
    return size, _sha256_file(path)


def _assert_unchanged(path: Path, expected: tuple[int, str]) -> None:
    if _file_facts(path) != expected:
        raise AudioInputError(f"Source audio changed while it was being prepared: {path}")


def _write_new(path: Path, data: bytes) -> None:
    try:
        with path.open("xb") as handle:
            handle.write(data)
    except OSError as exc:
        raise AudioInputError(f"Cannot write staging file {path}: {exc}") from exc


def _make_directory(path: Path, *, parents: bool, exist_ok: bool) -> None:
    try:
        path.mkdir(parents=parents, exist_ok=exist_ok)
    except OSError as exc:
        raise AudioInputError(f"Cannot create staging directory {path}: {exc}") from exc


def _as_bytes(value: str | bytes) -> bytes:
    return value if isinstance(value, bytes) else value.encode("utf-8", errors="replace")


def _positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _nonnegative_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _clip(text: str, limit: int = 1000) -> str:
    rendered = " ".join(text.strip().split())
    return rendered if len(rendered) <= limit else rendered[:limit] + "..."


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _assert_safe_path(path: Path, label: str) -> None:
    try:
        path = path.expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        raise AudioInputError(f"Cannot resolve {label} path {path}: {exc}") from exc
    rendered = str(path).replace("\\", "/").casefold()
    if any(word in rendered for word in ("secret", "token", "credential", "password", "private")):
        raise AudioInputError(f"{label} path is excluded by the local file-safety rules: {path}")
    if path.name.casefold().startswith(".env") or path.suffix.casefold() in {
        ".pem", ".key", ".p12", ".pfx",
    } or (path.name.casefold().startswith("service-account") and path.suffix.casefold() == ".json"):
        raise AudioInputError(f"{label} path is excluded by the local file-safety rules: {path}")

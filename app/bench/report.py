"""Строки прогона на диск. Звук ребёнка сюда не копируется, только ответ модели."""

from __future__ import annotations

import array
import json
import re
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

from bench.characters import speaker_of


@dataclass
class Row:
    """Один ход одной технологии."""

    profile: str
    run: str
    turn: str
    status: str
    seconds: float | None
    user_text: str
    answer_text: str
    audio: str
    error: str
    note: str
    rss_kb: int | None = None
    timing: str = ""
    model_load_seconds: float | None = None
    inference_seconds: float | None = None
    run_id: str = ""
    started_utc: str = ""
    finished_utc: str = ""
    conversation_id: str = ""
    reference_text: str = ""
    source_reference_text: str = ""
    input_path: str = ""
    input_sha256: str = ""
    input_size_bytes: int | None = None
    input_format: str = ""
    input_codec: str = ""
    input_sample_rate_hz: int | None = None
    input_channels: int | None = None
    input_channel_layout: str = ""
    input_bits_per_sample: int | None = None
    normalized_path: str = ""
    normalized_sha256: str = ""
    input_seconds: float | None = None
    source_seconds: float | None = None
    input_offset_start_s: float | None = None
    input_offset_end_s: float | None = None
    segment_index: int | None = None
    output_seconds: float | None = None
    output_sha256: str = ""
    output_size_bytes: int | None = None
    rtfx: float | None = None
    exit_code: int | None = None
    error_type: str = ""
    stdout_log: str = ""
    stderr_log: str = ""
    stderr_tail: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def clip_text(text: str, limit: int = 4000) -> str:
    """Обрезает длинный stdout. В ячейку не кладётся простыня токенов."""
    cleaned = text.replace("\x00", "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "..."


def write_jsonl(path: Path, rows: list[Row]) -> None:
    """Перезаписывает журнал целиком. Вызов идёт после каждого хода, чтобы обрыв не стирал уже посчитанное."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row.as_dict(), ensure_ascii=False) for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_summary(path: Path, rows: list[Row]) -> None:
    """Короткая таблица для статьи. Полные реплики остаются в transcript.md и jsonl."""
    lines = [
        "# Прогон",
        "",
        "Полные реплики: transcript.md. Ход прогона: progress.log.",
        "",
        "| Профиль | Прогон | Разговор / ход | Статус | Секунды | RTFx | Вход, с | Память, МБ | Ответ |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        seconds = "" if row.seconds is None else f"{row.seconds:.2f}"
        memory = "" if row.rss_kb is None else f"{row.rss_kb / 1024:.0f}"
        rtfx = "" if row.rtfx is None else f"{row.rtfx:.3f}"
        duration = "" if row.input_seconds is None else f"{row.input_seconds:.2f}"
        answer = _summary_answer(row).replace("|", "/")
        if len(answer) > 80:
            answer = answer[:80] + "..."
        turn = f"{row.conversation_id}/{row.turn}" if row.conversation_id else row.turn
        lines.append(
            "| "
            + " | ".join((
                row.profile,
                row.run,
                turn,
                row.status,
                seconds,
                rtfx,
                duration,
                memory,
                answer,
            ))
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_transcript(path: Path, rows: list[Row]) -> None:
    """Читаемый текст каждой реплики: эталон, распознавание и ответ модели."""
    lines = [
        "# Транскрипт",
        "",
        "Эталон - текст, который был у записи. Услышано пишется, только когда каскад или модель сами вернули распознавание. Ответ - то, что модель сказала. WER здесь не считается.",
        "",
    ]
    if not rows:
        lines.append("Реплик пока нет.")
        lines.append("")
    for row in rows:
        turn = f"{row.conversation_id}/{row.turn}" if row.conversation_id else row.turn
        lines.append(f"## {row.run} / {turn}")
        lines.append("")
        lines.append(f"- Статус: {row.status}")
        if row.seconds is not None:
            lines.append(f"- Секунды: {row.seconds:.2f}")
        if row.rtfx is not None:
            lines.append(f"- RTFx: {row.rtfx:.3f}")
        if row.exit_code is not None:
            lines.append(f"- Код выхода: {row.exit_code}")
        _quote(lines, "Эталон", row.reference_text or row.source_reference_text)
        heard = row.user_text.strip()
        reference = (row.reference_text or "").strip()
        if heard and heard != reference:
            _quote(lines, "Услышано", heard)
        _quote(lines, "Ответ", row.answer_text)
        if row.status != "ok" and row.error:
            _quote(lines, "Ошибка", row.error)
        if row.status != "ok" and row.stderr_tail:
            _quote(lines, "Хвост stderr", row.stderr_tail)
        shown = _portable_audio(path.parent, row)
        if shown:
            lines.append(f"- WAV: `{shown}`")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _quote(lines: list[str], title: str, text: str) -> None:
    cleaned = text.replace("\x00", "").strip()
    if not cleaned:
        return
    lines.append(f"### {title}")
    lines.append("")
    lines.append(cleaned)
    lines.append("")


def exit_code(rows: list[Row], allow_missing: bool) -> int:
    """1, если есть ошибка или дырка, которую не разрешили оставить."""
    for row in rows:
        if row.status == "error":
            return 1
        if row.status == "unavailable" and not allow_missing:
            return 1
    return 0


def run_outcome(rows: list[Row]) -> tuple[str, str]:
    """ok, partial или error и короткая сводка сбоев. Один и тот же текст ошибки считается один раз."""
    hard = [row for row in rows if row.status == "error"]
    soft = [row for row in rows if row.status == "degraded"]
    good = [row for row in rows if row.status == "ok"]
    if not hard and not soft:
        return "ok", ""
    if good:
        state = "partial"
    elif hard:
        state = "error"
    else:
        state = "partial"
    lines: list[str] = []
    grouped: dict[str, list[Row]] = {}
    for row in hard + soft:
        grouped.setdefault(row.run or "run", []).append(row)
    for run, items in grouped.items():
        counts: dict[str, int] = {}
        for item in items:
            text = _short_error(item.error) or item.status
            counts[text] = counts.get(text, 0) + 1
        parts = [f"{count}× {text}" if count > 1 else text for text, count in counts.items()]
        lines.append(f"{run}: " + "; ".join(parts))
    return state, "\n".join(lines)


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_LOG_MARK = re.compile(
    r"\[(info|transformers)\]|traceback|userwarning|retrieving checkpoint|fetching \d+ files",
    re.IGNORECASE,
)


def _looks_like_log(text: str) -> bool:
    if "\x1b[" in text:
        return True
    return bool(_LOG_MARK.search(text[:500]))


def _short_error(text: str) -> str:
    plain = _ANSI.sub("", text).replace("\x00", "")
    lines = [line.strip() for line in plain.splitlines() if line.strip()]
    picked = ""
    for line in lines:
        if re.search(r"error|exception|not finite|valueerror|runtimeerror", line, re.IGNORECASE):
            picked = line
    if not picked and lines:
        picked = lines[-1]
    picked = " ".join(picked.split())
    if len(picked) > 160:
        picked = picked[:160] + "..."
    return picked


def _summary_answer(row: Row) -> str:
    answer = row.answer_text.strip()
    if _looks_like_log(answer):
        answer = ""
    if answer:
        return " ".join(answer.split())
    if row.error.strip():
        return _short_error(row.error) or row.status
    return row.status


def _portable_audio(root: Path, row: Row) -> str:
    found = turn_wav(root, row)
    if found is None:
        return ""
    try:
        return found.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(found)


def turn_wav(root: Path, row: Row) -> Path | None:
    """Кусок ответа. Пустой audio не мешает найти уже лежащий WAV по имени хода."""
    audio_dir = root / "audio" / row.run if row.run else None
    names: list[str] = []
    if row.audio:
        names.append(Path(row.audio).name)
    for source in (row.normalized_path, row.input_path):
        if source:
            names.append(Path(source).name)
    if audio_dir is not None:
        for name in names:
            if not name.endswith(".wav"):
                continue
            candidate = audio_dir / name
            if candidate.is_file():
                return candidate
    if row.audio:
        raw = Path(row.audio)
        if raw.is_file():
            return raw
    return None


def write_turn_notes(root: Path, rows: list[Row]) -> None:
    """Текст ответа рядом с WAV, если его ещё нет. Уже записанный файл Haru не затирается."""
    for row in rows:
        text = row.answer_text.strip()
        if not text or _looks_like_log(text):
            continue
        found = turn_wav(root, row)
        if found is not None:
            dest = found.with_suffix(".txt")
        elif row.audio and row.run:
            dest = root / "audio" / row.run / (Path(row.audio).stem + ".txt")
        else:
            continue
        if dest.is_file():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text + "\n", encoding="utf-8")


def write_dialogues(root: Path, rows: list[Row]) -> Path:
    """Полный разговор каждой модели: реплики подряд и, если куски на диске, один WAV."""
    groups: dict[tuple[str, str], list[Row]] = {}
    order: list[tuple[str, str]] = []
    for row in rows:
        key = (row.run, row.conversation_id or "")
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    lines = [
        "# Диалоги",
        "",
        "Куски по ходам лежат в `audio/<модель>/`. Здесь тот же разговор склеен подряд: реплика ребёнка, ответ и ссылка на кусок.",
        "",
    ]
    by_run: dict[str, list[str]] = {}
    if not order:
        lines.append("Реплик пока нет.")
        lines.append("")
    for run, conv in order:
        group = groups[(run, conv)]
        section = _dialogue_section(root, run, conv, group)
        lines.extend(section)
        by_run.setdefault(run, []).extend(section)
    for run, section in by_run.items():
        folder = root / "audio" / run
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "dialogue.md").write_text("\n".join(section).rstrip() + "\n", encoding="utf-8")
    path = root / "dialogue.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    write_turn_notes(root, rows)
    return path


def _dialogue_section(root: Path, run: str, conv: str, rows: list[Row]) -> list[str]:
    title = f"{run} / {conv}" if conv else run
    lines = [f"## {title}", ""]
    shared = _shared_error(rows)
    if shared:
        lines.append(f"Одна ошибка на весь разговор: {shared}")
        lines.append("")
    stitched = _stitch_call(root, run, conv, rows)
    if stitched is not None:
        lines.append(f"Склеенный звук: `{stitched.resolve().relative_to(root.resolve()).as_posix()}`")
        lines.append("")
    for row in rows:
        reference = (row.reference_text or row.source_reference_text).strip()
        heard = row.user_text.strip()
        lines.append("**Ребёнок:** " + (reference or "—"))
        if heard and heard != reference:
            lines.append("**Услышано:** " + heard)
        answer = _saved_answer(root, row)
        speaker = speaker_of(conv)
        if answer:
            lines.append(f"**{speaker}:** " + answer)
        elif row.status == "ok":
            lines.append(f"**{speaker}:** (пусто)")
        piece = turn_wav(root, row)
        if piece is not None:
            try:
                shown = piece.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                shown = str(piece)
            lines.append(f"Кусок: `{shown}`")
        elif row.error.strip() and not shared:
            lines.append("Ошибка: " + (_short_error(row.error) or row.status))
        elif shared and not answer:
            lines.append("Ошибка: та же.")
        lines.append("")
    return lines


def _saved_answer(root: Path, row: Row) -> str:
    """Ответ из журнала или из turn-файла, если журнал ход потерял."""
    answer = row.answer_text.strip()
    if _looks_like_log(answer):
        answer = ""
    if answer:
        return answer
    piece = turn_wav(root, row)
    if piece is None:
        return ""
    sidecar = piece.with_suffix(".txt")
    if not sidecar.is_file():
        return ""
    try:
        text = sidecar.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if not text or _looks_like_log(text) or len(text) > 2000:
        return ""
    return text


def _shared_error(rows: list[Row]) -> str:
    errors = [row.error.strip() for row in rows if row.error.strip()]
    if len(rows) < 2 or len(errors) != len(rows) or len(set(errors)) != 1:
        return ""
    if any(row.answer_text.strip() for row in rows):
        return ""
    return _short_error(errors[0]) or errors[0][:160]


def _stitch_call(root: Path, run: str, conv: str, rows: list[Row]) -> Path | None:
    pieces: list[tuple[int, array.array]] = []
    for row in rows:
        child = _child_wav(root, row)
        reply = turn_wav(root, row)
        for path in (child, reply):
            if path is None:
                continue
            read = _read_pcm(path)
            if read is not None:
                pieces.append(read)
    if not pieces:
        return None
    rate = pieces[0][0]
    gap = array.array("h", [0] * int(rate * 0.3))
    mixed = array.array("h")
    for index, (sample_rate, samples) in enumerate(pieces):
        if index:
            mixed.extend(gap)
        mixed.extend(_resample(samples, sample_rate, rate))
    name = "dialogue.wav" if not conv else f"dialogue-{_safe_name(conv)}.wav"
    dest = root / "audio" / run / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = mixed.tobytes()
    with wave.open(str(dest), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(raw)
    return dest


def _child_wav(root: Path, row: Row) -> Path | None:
    if row.normalized_path:
        raw = Path(row.normalized_path)
        if raw.is_file():
            return raw
        name = raw.name
    else:
        name = ""
    if not name.endswith(".wav"):
        return None
    folder = root / "inputs"
    if not folder.is_dir():
        return None
    matches = sorted(folder.glob(f"**/normalized/{name}"))
    return matches[0] if matches else None


def _read_pcm(path: Path) -> tuple[int, array.array] | None:
    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getsampwidth() != 2 or handle.getnchannels() not in (1, 2):
                return None
            rate = handle.getframerate()
            channels = handle.getnchannels()
            raw = handle.readframes(handle.getnframes())
    except (wave.Error, OSError):
        return None
    if rate <= 0 or len(raw) < 2:
        return None
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    if channels == 2:
        samples = array.array("h", (
            (samples[index] + samples[index + 1]) // 2
            for index in range(0, len(samples) - 1, 2)
        ))
    return rate, samples


def _resample(samples: array.array, source_rate: int, target_rate: int) -> array.array:
    if source_rate == target_rate or len(samples) == 0:
        return samples
    steps = max(1, int(len(samples) * target_rate / source_rate))
    out = array.array("h")
    last = len(samples) - 1
    for index in range(steps):
        position = index * last / max(1, steps - 1)
        left = int(position)
        frac = position - left
        right = min(left + 1, last)
        value = samples[left] * (1 - frac) + samples[right] * frac
        out.append(int(max(-32768, min(32767, round(value)))))
    return out


def _safe_name(text: str) -> str:
    cleaned = re.sub(r"[^\w.-]+", "-", text.strip(), flags=re.UNICODE).strip("-")
    return cleaned or "call"

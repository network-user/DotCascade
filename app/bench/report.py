"""Строки прогона на диск. Звук ребёнка сюда не копируется, только ответ модели."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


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
        answer = (row.answer_text or row.error).replace("|", "/").replace("\n", " ")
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
        if row.audio:
            lines.append(f"- WAV: `{row.audio}`")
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

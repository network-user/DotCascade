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
    """Короткая таблица для статьи. Полные реплики остаются в jsonl."""
    lines = [
        "# Прогон",
        "",
        "| Профиль | Прогон | Ход | Статус | Секунды | Память, МБ | Замер | Ответ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        seconds = "" if row.seconds is None else f"{row.seconds:.2f}"
        memory = "" if row.rss_kb is None else f"{row.rss_kb / 1024:.0f}"
        timing = row.timing.replace("|", "/").replace("\n", " ")
        if len(timing) > 120:
            timing = timing[:120] + "..."
        answer = (row.answer_text or row.error).replace("|", "/").replace("\n", " ")
        if len(answer) > 80:
            answer = answer[:80] + "..."
        lines.append(
            "| "
            + " | ".join((
                row.profile,
                row.run,
                row.turn,
                row.status,
                seconds,
                memory,
                timing,
                answer,
            ))
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def exit_code(rows: list[Row], allow_missing: bool) -> int:
    """1, если есть ошибка или дырка, которую не разрешили оставить."""
    for row in rows:
        if row.status == "error":
            return 1
        if row.status == "unavailable" and not allow_missing:
            return 1
    return 0

"""Три звонка статьи и короткая карточка для моделей без файла правил.

Дед Мороз слышит одни и те же реплики двумя голосами. Снегурочка и Снеговик
слышат свой текст одним голосом: сравнение дикторов остаётся на звонке Деда.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


SOURCES = Path(__file__).resolve().parent / "sources"
PERSONA = Path(__file__).resolve().parents[2] / "persona"


class ScriptError(RuntimeError):
    """Файл реплик персонажа не читается."""


@dataclass(frozen=True)
class Call:
    """Один разговор статьи. synthesize говорит, что папку пишет сам прогон."""

    id: str
    preset: str
    speaker: str
    lines: str
    synthesize: bool = False


CALLS = (
    Call("kseniya", "ded-moroz", "Дед Мороз", "lines.json"),
    Call("drama-3", "ded-moroz", "Дед Мороз", "lines.json"),
    Call("snegurochka", "snegurochka", "Снегурочка", "lines-snegurochka.json", True),
    Call("snegovik", "snegovik", "Снеговик", "lines-snegovik.json", True),
)

_BY_ID = {call.id: call for call in CALLS}
_BY_PRESET = {call.preset: call for call in CALLS}


def article_calls() -> tuple[Call, ...]:
    """Звонки штатного прогона.

    Пустое значение и kseniya оставляют десять реплик Ксении. all берёт все
    звонки. Список через запятую берёт только названные id, в порядке CALLS.
    """
    raw = os.environ.get("BENCH_CALLS", "").strip()
    if raw in {"", "kseniya"}:
        return (CALLS[0],)
    if raw == "all":
        return CALLS
    wanted = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [part for part in wanted if part not in _BY_ID]
    if unknown:
        known = ", ".join(call.id for call in CALLS)
        raise ScriptError(
            f"Неизвестный BENCH_CALLS: {', '.join(unknown)}. Известны: {known}"
        )
    return tuple(call for call in CALLS if call.id in set(wanted))


def script_path(name: str) -> Path:
    """Файл реплик рядом с lines.json."""
    return SOURCES / name


def preset_of(conversation_id: str) -> str | None:
    """Пресет известного разговора. Чужой id остаётся на пресете ячейки."""
    call = _BY_ID.get((conversation_id or "").strip())
    return call.preset if call else None


def speaker_of(conversation_id: str) -> str:
    """Имя в dialogue.md. Неизвестный разговор остаётся Дедом Морозом."""
    call = _BY_ID.get((conversation_id or "").strip())
    if call:
        return call.speaker
    named = _BY_PRESET.get((conversation_id or "").strip())
    return named.speaker if named else "Дед Мороз"


def gender_of(preset: str) -> str:
    """Пол карточки Haru. Голос каскада этот выбор не меняет."""
    return "female" if preset == "snegurochka" else "male"


def system_file(preset: str) -> Path:
    """Длинные правила пресета. У Деда Мороза это общий system.txt."""
    if preset == "snegurochka":
        return PERSONA / "presets" / "snegurochka.txt"
    if preset == "snegovik":
        return PERSONA / "presets" / "snegovik.txt"
    return PERSONA / "system.txt"


def load_script(path: Path) -> list[tuple[str, str]]:
    """Id и текст реплик. Пустой файл и битый JSON не подменяются запасом."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ScriptError(f"Не читается {path}: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise ScriptError(f"В {path.name} нет реплик")
    lines: list[tuple[str, str]] = []
    for row in data:
        if not isinstance(row, dict):
            raise ScriptError(f"Строка {path.name} не объект")
        line_id = str(row.get("id") or "").strip()
        text = str(row.get("text") or "").strip()
        if not line_id or not text:
            raise ScriptError(f"В {path.name} пустой id или текст")
        lines.append((line_id, text))
    return lines


def call_persona(card: dict, preset: str = "ded-moroz") -> str:
    """Короткая карточка. Каскад вместо неё читает файл правил пресета."""
    name = str(card.get("name") or "").strip()
    facts = str(card.get("facts") or "").strip()
    gift = str(card.get("gift") or "").strip()
    if preset == "snegurochka":
        return (
            f"Ты Снегурочка. Звонок с {name}, по-русски, одно или два предложения. "
            "Без «хо-хо-хо». Иногда «смотри-ка». "
            f"Знаешь только: {facts}. Подарок везёт дедушка: {gift}, другой не обещай. "
            "Цвет не называй, если его не сказали. "
            "Отвечай на последние слова и не повторяй прошлую фразу. На прощание попрощайся. "
            "Пол из анкеты. Без адреса, гостей и двери."
        )
    if preset == "snegovik":
        return (
            f"Ты добрый Снеговик. Звонок с {name}, по-русски, одно или два предложения. "
            "Без «хо-хо-хо». Иногда «хрум». Если зовут играть, загадай короткую загадку. "
            f"Знаешь только: {facts}. Подарок везёт Дед Мороз: {gift}, другой не обещай. "
            "Цвет не называй, если его не сказали. "
            "Отвечай на последние слова и не повторяй прошлую фразу. На прощание попрощайся. "
            "Пол из анкеты. Без адреса, гостей и двери."
        )
    return (
        f"Ты Дед Мороз. Звонок с {name}, по-русски, одно или два предложения. "
        "На приветствие один раз «Хо-хо-хо»: весь год наблюдал, слушался родителей, "
        "хорошо себя вёл, какой подарок хочет. "
        f"Знаешь только: {facts}. Подарок: {gift}, другой не обещай. "
        "Отвечай на последние слова и не повторяй прошлую фразу. На прощание попрощайся. "
        "Пол из анкеты. Без адреса, гостей и двери."
    )

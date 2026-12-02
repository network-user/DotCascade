"""Список распознавателей звонка: встроенные GigaAM и свои чекпоинты того же семейства.

Свой список лежит в persona/asr-models.json. Туда попадает имя, которое понимает
gigaam.load_model, или путь к своему .ckpt после дообучения. Веса без распознавания
(ssl, emo, vad) сюда не подходят: у них нет текста.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path

PERSONA_DIR = Path(__file__).resolve().parents[1] / "persona"
CUSTOM_PATH = PERSONA_DIR / "asr-models.json"

# Имена, которые load_model качает как ASR. Короткие ctc/rnnt в текущем пакете ведут на v4.
ASR_NAMES = frozenset({
    "v1_ctc", "v1_rnnt",
    "v2_ctc", "v2_rnnt",
    "v3_ctc", "v3_rnnt", "v3_e2e_ctc", "v3_e2e_rnnt",
    "v4_ctc", "v4_rnnt",
    "multilingual_ctc", "multilingual_large_ctc", "multilingual_v2_rnnt",
    "ctc", "rnnt", "e2e_ctc", "e2e_rnnt", "multilingual_rnnt",
})

_LANGUAGE = re.compile(r"^[A-Za-z][A-Za-z_-]{0,15}$")
_HEADS = frozenset({"e2e", "raw"})

# Порядок в форме. Первая строка — модель по умолчанию.
BUILTIN: tuple[dict[str, str], ...] = (
    {
        "id": "gigaam:v4_rnnt",
        "label": "GigaAM v4 RNN-T",
        "hint": "Последняя модель Sber, ноябрь 2026. Русский и английский, с пунктуацией. Около 240 млн параметров, на процессоре.",
        "backend": "gigaam",
        "model": "v4_rnnt",
        "language": "ru",
        "head": "e2e",
        "group": "GigaAM, на процессоре",
    },
    {
        "id": "gigaam:v4_ctc",
        "label": "GigaAM v4 CTC",
        "hint": "Та же v4, голова CTC. Чуть слабее RNN-T на русской речи, иногда быстрее.",
        "backend": "gigaam",
        "model": "v4_ctc",
        "language": "ru",
        "head": "e2e",
        "group": "GigaAM, на процессоре",
    },
    {
        "id": "gigaam:multilingual_v2_rnnt",
        "label": "GigaAM Multilingual v2",
        "hint": "21 язык, около 780 млн параметров. Нужна, если фраза не на русском и не на английском.",
        "backend": "gigaam",
        "model": "multilingual_v2_rnnt",
        "language": "ru",
        "head": "e2e",
        "group": "GigaAM, на процессоре",
    },
    {
        "id": "speech:qwen3-asr",
        "label": "Qwen3-ASR",
        "hint": "Модель, которую speech.cpp уже держит на порту 8091. На тишине может дописывать слова.",
        "backend": "speech",
        "model": "qwen3-asr",
        "language": "ru",
        "head": "",
        "group": "Модель вкладки «Разобрать»",
    },
)

_BY_ID = {item["id"]: item for item in BUILTIN}


def default_asr_id() -> str:
    """DOTCASCADE_ASR, если такой id есть, иначе GigaAM v4 RNN-T."""
    chosen = os.environ.get("DOTCASCADE_ASR", "").strip()
    if chosen and _find(chosen) is not None:
        return chosen
    return BUILTIN[0]["id"]


def asr_catalog() -> list[dict[str, str]]:
    """Строки для формы: id, подпись, подсказка и можно ли убрать."""
    rows = []
    for item in (*BUILTIN, *_read_custom()):
        rows.append({
            "id": item["id"],
            "label": item["label"],
            "hint": item["hint"],
            "group": item.get("group") or "Свои",
            "removable": "true" if item["id"].startswith("custom:") else "false",
        })
    return rows


def resolve_asr(asr_id: str | None) -> dict[str, str]:
    """Полное описание модели. Пустой id — модель по умолчанию."""
    found = _find((asr_id or "").strip() or default_asr_id())
    if found is None:
        raise ValueError(f"Неизвестная модель распознавания: {asr_id}")
    return dict(found)


def add_asr_model(label: str, model: str, language: str = "ru", head: str = "e2e") -> dict[str, str]:
    """Добавить свою модель и вернуть её строку каталога."""
    entry = _custom_entry(label, model, language, head)
    items = _read_custom()
    items.append(entry)
    _write_custom(items)
    return {
        "id": entry["id"],
        "label": entry["label"],
        "hint": entry["hint"],
        "group": "Свои",
        "removable": "true",
    }


def remove_asr_model(asr_id: str) -> None:
    """Убрать только свою строку. Встроенные модели остаются."""
    asr_id = (asr_id or "").strip()
    if not asr_id.startswith("custom:"):
        raise ValueError("Убрать можно только свою модель")
    items = _read_custom()
    kept = [item for item in items if item["id"] != asr_id]
    if len(kept) == len(items):
        raise ValueError(f"Своей модели нет в списке: {asr_id}")
    _write_custom(kept)


def _find(asr_id: str) -> dict[str, str] | None:
    found = _BY_ID.get(asr_id)
    if found is not None:
        return found
    for item in _read_custom():
        if item["id"] == asr_id:
            return item
    return None


def _custom_entry(label: str, model: str, language: str, head: str) -> dict[str, str]:
    label = " ".join((label or "").split())
    model = (model or "").strip().strip('"')
    language = (language or "").strip()
    head = (head or "e2e").strip().lower()
    if not label or len(label) > 80:
        raise ValueError("Нужно название модели, до 80 знаков")
    if head not in _HEADS:
        raise ValueError("Голова текста: e2e или raw")
    if language and _LANGUAGE.fullmatch(language) is None:
        raise ValueError("Язык — короткий код вроде ru или en, либо пусто")
    model = _checked_model(model)
    hint = "Свой чекпоинт GigaAM." if _is_file_model(model) else f"GigaAM, имя {model}."
    if language:
        hint += f" Язык {language}."
    hint += " С пунктуацией." if head == "e2e" else " Как слышно, без пунктуации."
    return {
        "id": "custom:" + uuid.uuid4().hex[:8],
        "label": label,
        "hint": hint,
        "backend": "gigaam",
        "model": model,
        "language": language,
        "head": head,
        "group": "Свои",
    }


def _checked_model(model: str) -> str:
    if not model or len(model) > 500:
        raise ValueError("Нужно имя модели GigaAM или путь к файлу .ckpt")
    path = Path(model).expanduser()
    if path.suffix.lower() in {".ckpt", ".pt"} or path.is_file():
        if not path.is_file():
            raise ValueError(f"Файл модели не найден: {path}")
        if path.suffix.lower() not in {".ckpt", ".pt"}:
            raise ValueError("Свой файл модели должен быть .ckpt или .pt")
        return str(path.resolve())
    if model not in ASR_NAMES:
        names = ", ".join(sorted(ASR_NAMES))
        raise ValueError(f"Имя «{model}» не из распознавателей GigaAM. Доступны: {names}")
    return model


def _is_file_model(model: str) -> bool:
    return model.lower().endswith((".ckpt", ".pt"))


def _read_custom() -> list[dict[str, str]]:
    if not CUSTOM_PATH.is_file():
        return []
    try:
        data = json.loads(CUSTOM_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Не читается {CUSTOM_PATH.name}: {exc}") from exc
    items = data.get("models") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError(f"{CUSTOM_PATH.name} должен содержать список models")
    cleaned = []
    for item in items:
        if not isinstance(item, dict):
            continue
        asr_id = item.get("id")
        if not isinstance(asr_id, str) or not asr_id.startswith("custom:"):
            continue
        cleaned.append({
            "id": asr_id,
            "label": str(item.get("label") or asr_id),
            "hint": str(item.get("hint") or "Своя модель GigaAM."),
            "backend": "gigaam",
            "model": str(item.get("model") or ""),
            "language": str(item.get("language") or ""),
            "head": item.get("head") if item.get("head") in _HEADS else "e2e",
        })
    return cleaned


def _write_custom(items: list[dict[str, str]]) -> None:
    PERSONA_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"models": items}, ensure_ascii=False, indent=2) + "\n"
    temporary = CUSTOM_PATH.with_suffix(".json.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(CUSTOM_PATH)

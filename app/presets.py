"""Пресеты звонка: кто говорит и по каким коротким правилам пишет ребёнку."""

from __future__ import annotations

import json
from pathlib import Path

_FIELDS = (
    "id",
    "title",
    "hint",
    "voice",
    "speaker",
    "greeting",
    "preview",
    "instructions",
    "persona",
    "system",
)
_PUBLIC = ("id", "title", "hint", "voice", "speaker", "persona")
_TOKENS = ("{name}", "{facts}", "{gift}")


class PresetError(RuntimeError):
    """persona/presets.json или файл правил не сходятся."""


class Presets:
    """Порядок и текст правил читаются один раз при старте сервера."""

    def __init__(self, persona_dir: Path) -> None:
        self._default, self._by_id, self._order = _load(persona_dir)

    @property
    def default_id(self) -> str:
        return self._default

    def get(self, preset_id: str | None) -> dict[str, str]:
        """Пустой id — основной пресет. Неизвестный id — KeyError."""
        key = (preset_id or "").strip() or self._default
        found = self._by_id.get(key)
        if found is None:
            raise KeyError(key)
        return found

    def public(self) -> dict:
        """Список для формы: без системного текста и без фраз синтеза."""
        return {
            "default": self._default,
            "presets": [{key: self._by_id[item][key] for key in _PUBLIC} for item in self._order],
        }


def _load(persona_dir: Path) -> tuple[str, dict[str, dict[str, str]], list[str]]:
    path = persona_dir / "presets.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PresetError(f"Не читается {path.name}: {exc}") from exc
    default_id = raw.get("default") if isinstance(raw, dict) else None
    items = raw.get("presets") if isinstance(raw, dict) else None
    if not isinstance(default_id, str) or not default_id.strip() or not isinstance(items, list) or not items:
        raise PresetError("В presets.json нужны default и непустой список presets")

    root = persona_dir.resolve()
    by_id: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            raise PresetError("Пресет в presets.json должен быть объектом")
        fields: dict[str, str] = {}
        for key in _FIELDS:
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                raise PresetError(f"У пресета пустое поле {key}")
            fields[key] = value.strip()
        preset_id = fields["id"]
        if preset_id in by_id:
            raise PresetError(f"Пресет {preset_id} указан дважды")
        if "{name}" not in fields["greeting"]:
            raise PresetError(f"{preset_id}: в greeting нужен {{name}}")
        system_path = (persona_dir / fields["system"]).resolve()
        if not system_path.is_relative_to(root) or not system_path.is_file():
            raise PresetError(f"{preset_id}: нет файла правил {fields['system']}")
        try:
            system = system_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise PresetError(f"{preset_id}: не читается {fields['system']}: {exc}") from exc
        missing = [token for token in _TOKENS if token not in system]
        if missing:
            raise PresetError(f"{preset_id}: в правилах нет {', '.join(missing)}")
        fields["system"] = system
        by_id[preset_id] = fields
        order.append(preset_id)

    default_id = default_id.strip()
    if default_id not in by_id:
        raise PresetError(f"default {default_id} нет среди пресетов")
    return default_id, by_id, order

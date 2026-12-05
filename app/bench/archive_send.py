"""Архив результатов прогона частями, которые принимает Telegram.

Бот не берёт документ больше 50 МБ. Части — это куски одного zip.
Их склеивают по порядку: cat cpu-i5-results.zip.* > cpu-i5-results.zip
Рядом пишется манифест с именем архива, списком частей и sha256 каждой.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

PART_BYTES = 45 * 1024 * 1024
ARCHIVE_NAME = "cpu-i5-results.zip"
_JOIN = "Concatenate the parts in order to rebuild the zip."


def pack_results(
    src: Path,
    dest_dir: Path,
    max_bytes: int = PART_BYTES,
    archive_name: str = ARCHIVE_NAME,
) -> list[Path]:
    """Кладёт файлы src в zip. Если zip больше max_bytes, режет его на части и сам zip удаляет.

    После этого пишет манифест по оставшимся частям. В сам zip он не входит.
    """
    if max_bytes < 1:
        raise ValueError("max_bytes должен быть больше нуля")
    if not src.is_dir():
        raise FileNotFoundError(f"Нет каталога результатов: {src}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / archive_name
    _write_zip(src, archive)
    size = archive.stat().st_size
    if size <= max_bytes:
        parts = [archive]
    else:
        parts = _split(archive, max_bytes)
        archive.unlink()
    _write_manifest(archive, parts)
    return parts


def _write_zip(src: Path, archive: Path) -> None:
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(item for item in src.rglob("*") if item.is_file()):
            handle.write(path, path.relative_to(src).as_posix())


def _split(archive: Path, max_bytes: int) -> list[Path]:
    parts: list[Path] = []
    index = 1
    with archive.open("rb") as handle:
        while True:
            chunk = handle.read(max_bytes)
            if not chunk:
                break
            part = archive.with_name(f"{archive.name}.{index:03d}")
            part.write_bytes(chunk)
            parts.append(part)
            index += 1
    if not parts:
        raise RuntimeError(f"Пустой архив не разрезан: {archive}")
    return parts


def _write_manifest(archive: Path, parts: list[Path]) -> None:
    """Пишет <stem>.manifest.json рядом с архивом. Пустой список частей ничего не пишет."""
    if not parts:
        return
    rows = []
    for part in parts:
        data = part.read_bytes()
        rows.append({
            "name": part.name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    document = {
        "archive": archive.name,
        "parts": rows,
        "join": _JOIN,
    }
    path = archive.with_name(archive.stem + ".manifest.json")
    payload = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.write_bytes(payload)

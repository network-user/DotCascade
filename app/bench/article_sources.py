"""Два набора реплик одного прогона: kseniya и drama-3.

Manifest лежит рядом с папками, пути в нём относительные. Каждая папка становится
отдельным разговором, и склейка пишет dialogue-<набор>.wav.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "out" / "bench" / "sources"
LINES_PATH = Path(__file__).resolve().parent / "sources" / "lines.json"
MANIFEST_PATH = SOURCES / "article.json"
SETS = ("kseniya", "drama-3")


class ArticleSourcesError(RuntimeError):
    """Одного из двух наборов нет, manifest писать нельзя."""


def load_lines() -> list[tuple[str, str]]:
    """Те же id и тексты, что у lines.json. Пустой файл не подменяется запасом."""
    data = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ArticleSourcesError(f"В {LINES_PATH} нет реплик")
    lines = []
    for row in data:
        if not isinstance(row, dict):
            raise ArticleSourcesError("Строка lines.json не объект")
        line_id = str(row.get("id") or "").strip()
        text = str(row.get("text") or "").strip()
        if not line_id or not text:
            raise ArticleSourcesError("В lines.json пустой id или текст")
        lines.append((line_id, text))
    return lines


def write_article_manifest(sources: Path | None = None) -> Path:
    """Пишет article.json. Оба набора должны уже лежать wav-файлами."""
    root = (sources or SOURCES).resolve()
    conversations = []
    for name in SETS:
        folder = root / name
        turns = []
        for line_id, text in load_lines():
            wav = folder / f"{line_id}.wav"
            if not wav.is_file():
                raise ArticleSourcesError(f"Нет {name}/{line_id}.wav")
            sidecar = wav.with_suffix(".txt")
            reference = sidecar.read_text(encoding="utf-8").strip() if sidecar.is_file() else text
            turns.append({
                "id": line_id,
                "audio": f"{name}/{line_id}.wav",
                "reference_text": reference or text,
            })
        conversations.append({"id": name, "turns": turns})
    path = root / MANIFEST_PATH.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"conversations": conversations}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path

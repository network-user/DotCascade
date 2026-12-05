"""Разговоры одного прогона: два голоса Деда Мороза и звонки Снегурочки и Снеговика.

Manifest лежит рядом с папками, пути в нём относительные. Каждая папка становится
отдельным разговором, и склейка пишет dialogue-<разговор>.wav.
"""

from __future__ import annotations

import json
from pathlib import Path

from bench.characters import ScriptError, article_calls, load_script, script_path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "out" / "bench" / "sources"
LINES_PATH = script_path("lines.json")
MANIFEST_PATH = SOURCES / "article.json"


class ArticleSourcesError(RuntimeError):
    """Одного из разговоров нет, manifest писать нельзя."""


def load_lines() -> list[tuple[str, str]]:
    """Те же id и тексты, что у lines.json. Пустой файл не подменяется запасом."""
    try:
        return load_script(LINES_PATH)
    except ScriptError as exc:
        raise ArticleSourcesError(str(exc)) from exc


def write_article_manifest(sources: Path | None = None, calls: tuple | None = None) -> Path:
    """Пишет article.json. У каждого выбранного разговора уже должны лежать его wav."""
    root = (sources or SOURCES).resolve()
    selected = article_calls() if calls is None else calls
    conversations = []
    for call in selected:
        try:
            lines = load_script(script_path(call.lines))
        except ScriptError as exc:
            raise ArticleSourcesError(str(exc)) from exc
        folder = root / call.id
        turns = []
        for line_id, text in lines:
            wav = folder / f"{line_id}.wav"
            if not wav.is_file():
                raise ArticleSourcesError(f"Нет {call.id}/{line_id}.wav")
            sidecar = wav.with_suffix(".txt")
            reference = sidecar.read_text(encoding="utf-8").strip() if sidecar.is_file() else text
            turns.append({
                "id": line_id,
                "audio": f"{call.id}/{line_id}.wav",
                "reference_text": reference or text,
            })
        conversations.append({
            "id": call.id,
            "preset": call.preset,
            "speaker": call.speaker,
            "turns": turns,
        })
    path = root / MANIFEST_PATH.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"conversations": conversations}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path

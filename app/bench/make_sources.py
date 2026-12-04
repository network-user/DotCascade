"""Реплики из lines.json каждым голосом Silero: WAV в out/bench/sources.

Запуск из корня репозитория: python app/bench/make_sources.py
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
# Запуск из корня не добавляет app в путь импорта.
sys.path.insert(0, str(APP_DIR))

from silero_voice import MODEL_PATH, SAMPLE_RATE, SPEAKERS, synthesize_pcm

# Если lines.json нет, берутся эти фразы. Это демо, не запись ребёнка.
LINES = (
    ("01", "Алло? Дед Мороз? Скажи хо-хо, я проверю."),
    ("02", "Я Маша. Борода настоящая или на резинке?"),
    ("03", "У меня кукла Ляля. Она видела тебя в магазине. Это был ты?"),
    ("04", "Барби можно? С розовым платьем. Зелёную я верну."),
    ("05", "А олени печенье едят? Им тоже положи, не только мне."),
    ("06", "Я в садике принцесс рисую. Тебя нарисовала злым. Обидишься?"),
    ("07", "Я конфетой не поделилась. Ты тогда вообще не придёшь?"),
    ("08", "Снегурочка правда есть? Пусть тоже что-нибудь скажет."),
    ("09", "Барби не забудь. И маме варежки, она мёрзнет. Так можно?"),
    ("10", "Пока! Только хо-хо скажи, а то я трубку не положу."),
)
# Детского диктора в модели нет. У kseniya тон чуть выше и между фразами есть пауза.
KSENIYA_PITCH = "+12%"
KSENIYA_RATE = "102%"

LINES_PATH = Path(__file__).resolve().parent / "sources" / "lines.json"
OUT_DIR = ROOT / "out" / "bench" / "sources"


def load_lines() -> list[tuple[str, str]]:
    if not LINES_PATH.is_file():
        return list(LINES)
    try:
        data = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Не читается {LINES_PATH}: {exc}") from exc
    if not isinstance(data, list):
        raise SystemExit(f"В {LINES_PATH} нет списка реплик с полем text")
    lines: list[tuple[str, str]] = []
    for index, row in enumerate(data, start=1):
        if not isinstance(row, dict) or "text" not in row:
            raise SystemExit(f"В {LINES_PATH} у реплики {index} нет поля text")
        text = row["text"]
        if not isinstance(text, str) or not text.strip():
            raise SystemExit(f"В {LINES_PATH} пустой текст реплики {index}")
        lines.append((_line_id(row.get("id"), index), text))
    if not lines:
        return list(LINES)
    return lines


def _line_id(raw, index: int) -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        token = f"{index:02d}"
    elif isinstance(raw, int):
        token = f"{raw:02d}"
    else:
        token = str(raw).strip()
    if not token or token in {".", ".."} or any(char in token for char in "\\/:"):
        raise SystemExit(f"Плохой id реплики в {LINES_PATH}: {raw}")
    return token


def write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Путь из ASCII. wave на Windows открывает str, не Path.
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm)


def main() -> None:
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Нет модели Silero: {MODEL_PATH}")
    lines = load_lines()
    manifest = []
    for speaker in SPEAKERS:
        for line_id, text in lines:
            path = OUT_DIR / speaker / f"{line_id}.wav"
            if speaker == "kseniya":
                pcm = synthesize_pcm(text, speaker, pitch=KSENIYA_PITCH, rate=KSENIYA_RATE)
            else:
                pcm = synthesize_pcm(text, speaker)
            write_wav(path, pcm)
            path.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
            size = path.stat().st_size
            manifest.append({
                "speaker": speaker,
                "id": line_id,
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": size,
            })
            print(f"{manifest[-1]['path']} {size}", flush=True)
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wav: {len(manifest)}", flush=True)


if __name__ == "__main__":
    main()

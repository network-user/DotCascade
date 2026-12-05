"""Те же реплики из lines.json голосом Qwen3-TTS. Папки Silero не трогает.

Запуск из корня репозитория: python app/bench/make_qwen_sources.py
Второй прогон: bash scripts/cpu-demo.sh run --turns out/bench/sources/qwen-serena
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from bench.make_sources import load_lines

# Дикторы Silero. Их wav уже лежат в out/bench/sources и являются исходником статьи.
SILERO_SPEAKERS = frozenset({"aidar", "baya", "eugene", "kseniya", "xenia"})
# serena: тёплый молодой женский, родной язык китайский. language=ru задаёт слова, не родину голоса.
VOICE = "serena"
LANGUAGE = "ru"
# Одно зерно и пониженная температура, как у русских реплик Qwen в звонке: тембр не прыгает между фразами.
SEED = 120758
TEMPERATURE = 0.6
INSTRUCTIONS = (
    "Говори по-русски, как живой человек. "
    "Тепло, просто, обычная разговорная интонация."
)
DEFAULT_OUT = ROOT / "out" / "bench" / "sources" / "qwen-serena"


def assert_separate(out_dir: Path) -> None:
    """Отказать, если путь попадает в папку Silero, включая kseniya."""
    if out_dir.name.casefold() in SILERO_SPEAKERS:
        raise SystemExit(f"Эта папка занята Silero и не перезаписывается: {out_dir}")


def find_speech() -> Path:
    """Исполняемый speech: SPEECH, затем PATH, затем установленный релиз."""
    requested = os.environ.get("SPEECH", "").strip()
    if requested:
        path = Path(requested)
        if path.is_file():
            return path
        raise SystemExit(f"SPEECH не указывает на файл: {requested}")
    found = shutil.which("speech") or shutil.which("speech.exe")
    if found:
        return Path(found)
    root = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "speech.cpp"
    candidates = sorted(root.glob("*/speech.exe")) if root.is_dir() else []
    if candidates:
        return candidates[-1]
    raise SystemExit("Нет speech. Установи speech.cpp или задай SPEECH.")


def find_model() -> str:
    """Файл 1.7B Q8, если он уже лежит в models/. Иначе имя из каталога speech."""
    requested = os.environ.get("BENCH_QWEN_TTS", "").strip()
    if requested:
        return requested
    matches = sorted((ROOT / "models").glob("**/Qwen3-TTS-12Hz-1.7B-CustomVoice-Q8_0.gguf"))
    if matches:
        return str(matches[0])
    return "qwen3-tts-1.7b"


def speak(speech: Path, model: str, text: str, dest: Path, device: str | None) -> None:
    """Одна реплика в dest. speech сам удаляет файл, если запрос не удался."""
    argv = [str(speech), "tts", model]
    if device:
        argv.extend(["--device", device])
    argv.extend([
        "--voice", VOICE,
        "--language", LANGUAGE,
        "--seed", str(SEED),
        "--temperature", str(TEMPERATURE),
        "--instructions", INSTRUCTIONS,
        "-o", str(dest),
        text,
    ])
    completed = subprocess.run(argv, cwd=str(ROOT), check=False)
    if completed.returncode != 0 or not dest.is_file():
        raise SystemExit(f"speech tts не записал {dest.name}, код {completed.returncode}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Те же фразы lines.json голосом Qwen3-TTS serena")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default=os.environ.get("BENCH_QWEN_DEVICE", "").strip() or None)
    parser.add_argument("--force", action="store_true", help="перезаписать уже лежащие wav этой папки")
    args = parser.parse_args(argv)
    out_dir = args.out.expanduser().resolve()
    assert_separate(out_dir)
    lines = load_lines()
    speech = find_speech()
    model = find_model()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for line_id, text in lines:
        dest = out_dir / f"{line_id}.wav"
        if dest.is_file() and dest.stat().st_size > 44 and not args.force:
            print(f"оставляю {dest.relative_to(ROOT).as_posix()}", flush=True)
        else:
            speak(speech, model, text, dest, args.device)
            written += 1
            print(f"{dest.relative_to(ROOT).as_posix()} {dest.stat().st_size}", flush=True)
        dest.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    print(f"wav новых: {written}, всего реплик: {len(lines)}", flush=True)


if __name__ == "__main__":
    main()

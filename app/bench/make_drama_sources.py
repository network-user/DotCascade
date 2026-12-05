"""Те же реплики из lines.json голосом Drama 3 на процессоре. Папки Silero не трогает.

Модель drama-3:q8_0, около 38.5 ГБ файла и 2 ГБ кэша. В 64 ГБ она входит целиком.
F16, 71.6 ГБ, нет. Имя drama-3 без типа качает Q4_K: его берёт каталог для видеокарты в 32 ГБ.

Запуск на сервере, из корня репозитория: python app/bench/make_drama_sources.py
Штатный CPU-прогон без --turns вызывает этот скрипт сам, до серверов, и клеит оба набора.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

# Дикторы Silero. Их wav уже лежат в out/bench/sources и являются исходником статьи.
SILERO_SPEAKERS = frozenset({"aidar", "baya", "eugene", "kseniya", "xenia"})
# Q8_0: самый точный тип, который вместе с кэшем помещается в 64 ГБ. Каталог без суффикса отдаёт Q4_K.
MODEL = "drama-3:q8_0"
DEVICE = "cpu"
# Одно зерно на все реплики. Голос none каждый раз выбирает тембр заново, реплика задаёт его словами.
SEED = 120758
CUE = "[живой голос молодой женщины]"
LINES_PATH = Path(__file__).resolve().parent / "sources" / "lines.json"
# Файл 38.5 ГБ и около 2.1 ГБ кэшей с момента загрузки. Ниже этого свободного объёма загрузка не начинается.
MIN_FREE_BYTES = 48 * 1024 ** 3
DEFAULT_OUT = ROOT / "out" / "bench" / "sources" / "drama-3"


def assert_separate(out_dir: Path) -> None:
    """Отказать, если путь попадает в папку Silero, включая kseniya."""
    if out_dir.name.casefold() in SILERO_SPEAKERS:
        raise SystemExit(f"Эта папка занята Silero и не перезаписывается: {out_dir}")


def load_lines() -> list[tuple[str, str]]:
    """Реплики из lines.json. Silero отсюда не импортируется: torch на сервере не нужен."""
    data = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    return [(str(row["id"]), str(row["text"])) for row in data]


def cpu_threads() -> str:
    """Не больше восьми. Дальше один поток генерации на этом сервере почти не быстрее."""
    return str(min(8, os.cpu_count() or 2))


def worker_argv(speech: Path) -> list[str]:
    """Один worker на процессоре. Голос none, одно зерно, потоков не больше восьми."""
    return [
        str(speech), "worker", MODEL,
        "--device", DEVICE,
        "--threads", cpu_threads(),
        "--voice", "none",
        "--seed", str(SEED),
    ]


def spoken(text: str) -> str:
    """Реплика с пометкой голоса. В эталонный txt пометка не попадает."""
    return f"{CUE} {text}"


def require_free_ram(free: int | None) -> None:
    """Остановиться, если свободной памяти меньше, чем нужно Q8 на процессоре."""
    if free is None or free >= MIN_FREE_BYTES:
        return
    gib = free / (1024 ** 3)
    raise SystemExit(
        f"Свободно {gib:.1f} ГиБ, а Drama 3 Q8 на процессоре просит не меньше 48 ГиБ. "
        "Этот набор считается на сервере с 64 ГБ, не на ноутбуке."
    )


def available_ram() -> int | None:
    """Свободная память в байтах. None, если её не у кого спросить."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
        return None
    if os.name != "nt":
        return None
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = (
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        )

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullAvailPhys)


def find_speech() -> Path:
    """Исполняемый speech: SPEECH, сборка репозитория, PATH, затем установленный релиз."""
    requested = os.environ.get("SPEECH", "").strip()
    if requested:
        path = Path(requested)
        if path.is_file():
            return path
        raise SystemExit(f"SPEECH не указывает на файл: {requested}")
    for candidate in (
        ROOT / "build" / "speech",
        ROOT / "build" / "speech.exe",
        ROOT / "build" / "Release" / "speech.exe",
    ):
        if candidate.is_file():
            return candidate
    found = shutil.which("speech") or shutil.which("speech.exe")
    if found:
        return Path(found)
    root = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "speech.cpp"
    candidates = sorted(root.glob("*/speech.exe")) if root.is_dir() else []
    if candidates:
        return candidates[-1]
    raise SystemExit("Нет speech. Собери его в build/ или задай SPEECH.")


def _send(proc: subprocess.Popen, message: dict) -> None:
    assert proc.stdin is not None
    line = json.dumps(message, ensure_ascii=False) + "\n"
    proc.stdin.write(line.encode("utf-8"))
    proc.stdin.flush()


def _read(proc: subprocess.Popen) -> dict:
    assert proc.stdout is not None
    raw = proc.stdout.readline()
    if not raw:
        raise SystemExit(f"speech worker закрыл вывод, код {proc.poll()}")
    try:
        message = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"speech worker прислал не JSON: {raw[:200]!r}") from exc
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise SystemExit(f"speech worker прислал не сообщение: {raw[:200]!r}")
    return message


def _fail(message: dict) -> None:
    error = message.get("error") if isinstance(message.get("error"), dict) else {}
    text = error.get("message") or message.get("type")
    raise SystemExit(f"speech worker: {text}")


def _needs_audio(path: Path, force: bool) -> bool:
    return force or not path.is_file() or path.stat().st_size <= 44


def _shown(path: Path) -> str:
    """Путь от корня репозитория. Чужой каталог печатается как есть."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def synthesize_all(lines: list[tuple[str, str]], out_dir: Path, force: bool) -> int:
    """Один процесс worker на все реплики: Q8 грузится один раз.

    Уже лежащие wav не требуют ни speech, ни свободных 48 ГиБ.
    """
    if not any(_needs_audio(out_dir / f"{line_id}.wav", force) for line_id, _ in lines):
        for line_id, text in lines:
            print(f"оставляю {_shown(out_dir / f'{line_id}.wav')}", flush=True)
            (out_dir / f"{line_id}.txt").write_text(text + "\n", encoding="utf-8")
        return 0
    require_free_ram(available_ram())
    proc = subprocess.Popen(
        worker_argv(find_speech()),
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
    )
    written = 0
    try:
        ready = _read(proc)
        if ready.get("type") == "fatal":
            _fail(ready)
        if ready.get("type") != "ready":
            raise SystemExit(f"speech worker начал не с ready: {ready.get('type')}")
        model = ready.get("model") if isinstance(ready.get("model"), dict) else {}
        rate = model.get("sample_rate")
        if not isinstance(rate, int) or rate <= 0:
            raise SystemExit("В ready нет sample_rate модели")
        for line_id, text in lines:
            dest = out_dir / f"{line_id}.wav"
            if not _needs_audio(dest, force):
                print(f"оставляю {_shown(dest)}", flush=True)
            else:
                _send(proc, {
                    "type": "synthesize",
                    "id": line_id,
                    "text": spoken(text),
                    "voice": "none",
                    "seed": SEED,
                })
                pcm = _collect(proc, line_id)
                _write_wav(dest, pcm, rate)
                written += 1
                print(f"{_shown(dest)} {dest.stat().st_size}", flush=True)
            dest.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    return written


def _collect(proc: subprocess.Popen, line_id: str) -> bytes:
    pieces: dict[int, bytes] = {}
    while True:
        message = _read(proc)
        if message.get("id") not in (None, line_id):
            raise SystemExit(f"speech worker ответил не на {line_id}: {message.get('id')}")
        kind = message.get("type")
        if kind == "progress":
            continue
        if kind == "chunk":
            seq = message.get("seq")
            pcm = message.get("pcm")
            if not isinstance(seq, int) or not isinstance(pcm, str):
                raise SystemExit(f"Битый chunk реплики {line_id}")
            pieces[seq] = base64.b64decode(pcm)
            continue
        if kind == "end":
            break
        _fail(message)
    if not pieces:
        raise SystemExit(f"Реплика {line_id} пришла без звука")
    return b"".join(pieces[seq] for seq in sorted(pieces))


def _write_wav(path: Path, pcm: bytes, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Те же фразы lines.json голосом Drama 3 Q8 на процессоре")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="перезаписать уже лежащие wav этой папки")
    args = parser.parse_args(argv)
    out_dir = args.out.expanduser().resolve()
    assert_separate(out_dir)
    lines = load_lines()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = synthesize_all(lines, out_dir, args.force)
    print(f"wav новых: {written}, всего реплик: {len(lines)}", flush=True)


if __name__ == "__main__":
    main()

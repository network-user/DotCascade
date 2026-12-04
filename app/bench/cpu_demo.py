"""Одна команда демо-прогона cpu-i5 после клона. Сервер не арендует.

Из каталога app:
    python -m bench.cpu_demo
    python -m bench.cpu_demo status
    python -m bench.cpu_demo run --turns <каталог WAV> --card <анкета>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from bench.archive_send import pack_results
from bench.catalog import CPU_ARTICLE_RUNS, load_catalog, runs_for
from bench.cpu_prepare import LOG_DIR, PrepareError, prepare
from bench.measure import host_facts
from bench.runner import BenchError, execute, list_turns, load_card
from bench.status_board import StatusBoard
from bench.telegram_progress import from_env, notify, redact, send_file

# Файл лежит в app/bench, корень репозитория на два уровня выше.
REPO_ROOT = Path(__file__).resolve().parents[2]
STATUS_PATH = REPO_ROOT / "out" / "bench" / "status.json"
OUT_DIR = REPO_ROOT / "out" / "bench" / "cpu-i5"
ARCHIVE_DIR = REPO_ROOT / "out" / "bench" / "archive"
DEFAULT_CARD = REPO_ROOT / "app" / "bench" / "demo-card.json"
DEFAULT_TURNS = REPO_ROOT / "out" / "bench" / "sources" / "kseniya"
SOURCES_SCRIPT = REPO_ROOT / "app" / "bench" / "make_sources.py"
PROFILE = "cpu-i5"
IDLE_STATUS = '{"state":"idle","events":[]}'
TELEGRAM_SKIPPED = "Нет TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID"


def main(argv: list[str] | None = None) -> int:
    """run без аргументов гоняет cpu-i5. status печатает журнал, ничего не запуская."""
    parser = argparse.ArgumentParser(description="Демо-прогон cpu-i5 на CPU")
    parser.add_argument("command", nargs="?", default="run", choices=("run", "status"))
    parser.add_argument("--turns", type=Path, default=None, help="каталог WAV-реплик")
    parser.add_argument("--card", type=Path, default=None, help="анкета звонка")
    args = parser.parse_args(argv)
    if args.command == "status":
        return _print_status()
    return _run(args.turns, args.card)


def _print_status() -> int:
    """Печатает файл статуса. Пустой или отсутствующий файл - это ещё не прогон."""
    text = ""
    if STATUS_PATH.is_file():
        text = STATUS_PATH.read_text(encoding="utf-8")
    if not text.strip():
        print(IDLE_STATUS)
        return 0
    print(text, end="" if text.endswith("\n") else "\n")
    return 0


def _turns_dir(arg: Path | None) -> Path:
    if arg is not None:
        return arg
    env = os.environ.get("BENCH_TURNS", "").strip()
    if env:
        return Path(env)
    return DEFAULT_TURNS


def _has_turns(directory: Path) -> bool:
    try:
        list_turns(directory)
    except BenchError:
        return False
    return True


def _prepare_turns(turns: Path) -> str | None:
    """None, если WAV уже лежат. Иначе текст, почему прогон моделей не начат."""
    if _has_turns(turns):
        return None
    if not turns.is_dir():
        if not SOURCES_SCRIPT.is_file():
            return f"Нет скрипта реплик: {SOURCES_SCRIPT}"
        try:
            completed = subprocess.run(
                [sys.executable, str(SOURCES_SCRIPT)],
                cwd=str(REPO_ROOT),
                check=False,
            )
        except OSError as exc:
            return f"Не запустился make_sources.py: {exc}"
        if completed.returncode != 0:
            return f"make_sources.py завершился с кодом {completed.returncode}"
    if _has_turns(turns):
        return None
    if not turns.is_dir():
        return f"Нет каталога реплик: {turns}"
    return f"В каталоге нет WAV-реплик: {turns}"


def _telegram(board: StatusBoard) -> tuple[str, str] | None:
    try:
        creds = from_env()
    except Exception as exc:
        board.update("telegram", "error", str(exc))
        return None
    if creds is None:
        board.update("telegram", "skipped", TELEGRAM_SKIPPED)
        return None
    return creds


def _notify(text: str, creds: tuple[str, str], board: StatusBoard) -> None:
    token, chat_id = creds
    try:
        notify(text, token, chat_id)
    except Exception as exc:
        board.update("telegram", "error", redact(str(exc), token))


def _finish_line(code: int) -> str:
    counts = _status_counts(OUT_DIR / "results.jsonl")
    base = f"Прогон cpu-i5 завершился с кодом {code}"
    if not counts:
        return base
    rendered = ", ".join(f"{name} {counts[name]}" for name in sorted(counts))
    return f"{base}: {rendered}"


def _status_counts(journal: Path) -> dict[str, int]:
    if not journal.is_file():
        return {}
    counts: dict[str, int] = {}
    for line in journal.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        status = str(row.get("status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _row_field(row: object, name: str) -> str:
    """Поле ячейки. execute отдаёт Row или словарь с теми же ключами."""
    if isinstance(row, dict):
        value = row.get(name, "")
    else:
        value = getattr(row, name, "")
    if value is None:
        return ""
    return str(value)


def _clip(text: str, limit: int = 180) -> str:
    cleaned = " ".join(text.replace("\x00", "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "..."


def _cell_stage(row: object) -> str:
    run = _row_field(row, "run") or "run"
    turn = _row_field(row, "turn")
    if turn:
        return f"{run}/{turn}"
    return run


def _cell_detail(row: object, token: str) -> str:
    status = _row_field(row, "status")
    if status == "ok":
        detail = "ок"
    else:
        error = _row_field(row, "error")
        detail = _clip(error) if error else status or "нет текста"
    return redact(detail, token)


def _send_one(
    path: Path,
    creds: tuple[str, str],
    board: StatusBoard,
    caption: str = "",
    timeout: float = 60,
) -> None:
    token, chat_id = creds
    try:
        send_file(path, token, chat_id, caption, timeout=timeout)
    except Exception as exc:
        board.update("telegram", "error", redact(f"{path.name}: {exc}", token))


def _send_row_audio(
    row: object,
    creds: tuple[str, str],
    board: StatusBoard,
    stage: str,
    sent: set[Path],
) -> None:
    """Шлёт wav этой ячейки. Каскад пишет все ходы до колбэка, поэтому папка целиком не годится."""
    raw = _row_field(row, "audio")
    if not raw:
        return
    path = Path(raw)
    if not path.is_file():
        return
    resolved = path.resolve()
    if resolved in sent:
        return
    _send_one(path, creds, board, f"{stage}: {path.name}")
    sent.add(resolved)


def _report_cell(board: StatusBoard, creds: tuple[str, str] | None, sent: set[Path], row: object) -> None:
    """Доска по каждой ячейке. Ошибка Telegram не выходит из колбэка."""
    stage = _cell_stage(row)
    status = _row_field(row, "status") or "unknown"
    token = creds[0] if creds else ""
    board.update(stage, status, _cell_detail(row, token))
    if creds is None:
        return
    try:
        _notify(f"Ячейка {stage}: {status}", creds, board)
        _send_row_audio(row, creds, board, stage, sent)
    except Exception as exc:
        board.update("telegram", "error", redact(str(exc), token))


def _run(turns_arg: Path | None, card_arg: Path | None) -> int:
    board = StatusBoard(STATUS_PATH)
    turns = _turns_dir(turns_arg)
    card = card_arg if card_arg is not None else DEFAULT_CARD
    problem = _prepare_turns(turns)
    if problem is not None:
        board.update("sources", "error", problem)
        print(f"cpu-demo: {problem}", file=sys.stderr)
        return 2
    try:
        load_card(card)
    except BenchError as exc:
        board.update("card", "error", str(exc))
        print(f"cpu-demo: {exc}", file=sys.stderr)
        return 2
    planned = len(runs_for(load_catalog(), PROFILE))
    _write_host()
    board.update("run", "running", f"ячеек {planned}")
    creds = _telegram(board)
    if creds is not None:
        _notify("Прогон cpu-i5 начался", creds, board)
    sent: set[Path] = set()

    def on_cell(row: object) -> None:
        _report_cell(board, creds, sent, row)

    stack = None
    try:
        if os.environ.get("BENCH_PREPARE") == "1":
            stack = prepare(board)
        code = execute(
            PROFILE, turns, card, OUT_DIR,
            allow_missing=True, on_cell=on_cell, run_ids=CPU_ARTICLE_RUNS,
        )
    except PrepareError as exc:
        board.update("prepare", "error", str(exc))
        print(f"cpu-demo: {exc}", file=sys.stderr)
        if creds is not None:
            _notify(f"Прогон cpu-i5 остановился до моделей: {exc}", creds, board)
        return 2
    except BenchError as exc:
        board.update("run", "error", str(exc))
        print(f"cpu-demo: {exc}", file=sys.stderr)
        return 2
    finally:
        if stack is not None:
            _write_servers(stack)
            stack.close()
        _publish()
    if code == 0:
        board.update("done", "ok")
    else:
        board.update("done", "error", f"код {code}")
    if creds is not None:
        summary = OUT_DIR / "summary.md"
        if summary.is_file():
            _send_one(summary, creds, board, "Сводка прогона")
        _notify(_finish_line(code), creds, board)
    _publish()
    if os.environ.get("BENCH_SEND_ARCHIVE") == "1":
        _send_archive(creds, board)
    return code


def _write_host() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "host.json").write_text(
        json.dumps(host_facts(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_servers(stack: object) -> None:
    snapshot = getattr(stack, "snapshot", None)
    if snapshot is None:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "servers.json").write_text(
        json.dumps(snapshot(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _publish() -> None:
    """Копирует доску и логи сборки в каталог результатов, чтобы они попали в архив."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if STATUS_PATH.is_file():
        shutil.copyfile(STATUS_PATH, OUT_DIR / "status.json")
    if not LOG_DIR.is_dir():
        return
    dest = OUT_DIR / "server-logs"
    dest.mkdir(parents=True, exist_ok=True)
    for path in LOG_DIR.iterdir():
        if path.is_file():
            shutil.copyfile(path, dest / path.name)


def _send_archive(creds: tuple[str, str] | None, board: StatusBoard) -> None:
    """Пишет zip результатов. В Telegram уходит, только если бот задан."""
    try:
        parts = pack_results(OUT_DIR, ARCHIVE_DIR)
    except Exception as exc:
        board.update("archive", "error", str(exc))
        print(f"cpu-demo: архив: {exc}", file=sys.stderr)
        return
    board.update("archive", "ok", f"частей {len(parts)}")
    if creds is None:
        return
    total = len(parts)
    for index, part in enumerate(parts, start=1):
        caption = f"Архив {index}/{total}"
        if total > 1:
            caption += ". Склеить по порядку: cat cpu-i5-results.zip.* > cpu-i5-results.zip"
        _send_one(part, creds, board, caption, timeout=300)


if __name__ == "__main__":
    raise SystemExit(main())

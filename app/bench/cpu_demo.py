"""Одна команда демо-прогона cpu-i5 после клона. Сервер не арендует.

Без --turns и без BENCH_TURNS прогон слышит десять готовых реплик kseniya.
BENCH_CALLS=all добавляет drama-3, Снегурочку и Снеговика. Пустую kseniya
скрипт не синтезирует. Явный вход оставляет только его. На CPU серверы
поднимаются после записи разговоров.

Из каталога app:
    python -m bench.cpu_demo
    python -m bench.cpu_demo status
    python -m bench.cpu_demo run --turns <каталог WAV> --card <анкета>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from bench.article_sources import ArticleSourcesError, load_lines, write_article_manifest
from bench.characters import ScriptError, article_calls
from bench.audio_inputs import AudioInputError, PreparedInputs, SUPPORTED_EXTENSIONS, prepare_inputs
from bench.archive_send import pack_results
from bench.catalog import CPU_ARTICLE_RUNS, load_catalog, runs_for
from bench import cpu_prepare
from bench.cpu_prepare import PrepareError
from bench.measure import host_facts
from bench.journal import Journal, JournalError
from bench.report import run_outcome
from bench.runner import BenchError, execute, load_card
from bench.status_board import StatusBoard
from bench.telegram_progress import from_env, notify, redact, send_file

# Файл лежит в app/bench, корень репозитория на два уровня выше.
REPO_ROOT = Path(__file__).resolve().parents[2]
STATUS_PATH = REPO_ROOT / "out" / "bench" / "status.json"
OUT_DIR = REPO_ROOT / "out" / "bench" / "cpu-i5"
ARCHIVE_DIR = REPO_ROOT / "out" / "bench" / "archive"
RUNS_DIR = Path(os.environ.get("BENCH_RUNS_DIR") or (REPO_ROOT / "out" / "bench" / "runs"))
DEFAULT_CARD = REPO_ROOT / "app" / "bench" / "demo-card.json"
DEFAULT_TURNS = REPO_ROOT / "out" / "bench" / "sources" / "kseniya"
SOURCES_SCRIPT = REPO_ROOT / "app" / "bench" / "make_sources.py"
DRAMA_SCRIPT = REPO_ROOT / "app" / "bench" / "make_drama_sources.py"
PROFILE = "cpu-i5"
ARTICLE_RUNS = CPU_ARTICLE_RUNS
LABEL = "cpu-demo"
ARCHIVE_NAME = "cpu-i5-results.zip"
IDLE_STATUS = '{"state":"idle","events":[]}'
# Один и тот же пропуск по ресурсам не шлётся в Telegram на каждую реплику.
_REPORTED_SKIPS: set[tuple[str, str]] = set()
TELEGRAM_SKIPPED = "Нет TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID"


def main(argv: list[str] | None = None) -> int:
    """run без аргументов гоняет cpu-i5. status печатает журнал, ничего не запуская."""
    parser = argparse.ArgumentParser(description=f"Демо-прогон {PROFILE}")
    parser.add_argument("command", nargs="?", default="run", choices=("run", "status"))
    parser.add_argument("--turns", type=Path, default=None, help="аудиофайл или каталог реплик")
    parser.add_argument("--manifest", type=Path, default=None, help="JSON-манифест нескольких бесед и файлов")
    parser.add_argument("--vad-split", action="store_true", help="нарезать один длинный файл по Silero VAD")
    parser.add_argument("--no-vad", action="store_true", help="не нарезать одиночный аудиофайл")
    parser.add_argument("--card", type=Path, default=None, help="анкета звонка")
    args = parser.parse_args(argv)
    if args.command == "status":
        return _print_status()
    if args.vad_split and args.no_vad:
        parser.error("--vad-split and --no-vad cannot be used together")
    return _run(args.turns, args.card, args.manifest, args.vad_split, args.no_vad)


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


def _has_supported_audio(directory: Path) -> bool:
    try:
        return any(
            path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
            for path in directory.iterdir()
        )
    except OSError:
        return False


def _sensitive_path(path: Path) -> bool:
    try:
        path = path.expanduser().resolve()
    except (OSError, RuntimeError):
        return True
    rendered = str(path).replace("\\", "/").casefold()
    if any(word in rendered for word in ("secret", "token", "credential", "password", "private")):
        return True
    name = path.name.casefold()
    return (
        name.startswith(".env")
        or path.suffix.casefold() in {".pem", ".key", ".p12", ".pfx"}
        or (name.startswith("service-account") and path.suffix.casefold() == ".json")
    )


def _sources_python() -> str:
    """Синтез Снегурочки и Снеговика грузит Silero через torch в venv каскада."""
    root = REPO_ROOT / "out" / "bench" / "venvs" / "cascade"
    for candidate in (root / "bin" / "python", root / "Scripts" / "python.exe"):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _prepare_turns(source: Path, *, generate_default: bool) -> str | None:
    """Принимает уже лежащий файл или каталог. Пустой каталог не синтезирует."""
    del generate_default
    if source.is_file():
        if source.name.lower() == "manifest.json" or source.suffix.lower() in SUPPORTED_EXTENSIONS:
            return None
        return f"Неподдерживаемый тип входного файла: {source.suffix}"
    if source.is_dir() and ((source / "manifest.json").is_file() or _has_supported_audio(source)):
        return None
    if not source.exists():
        return f"Не найден аудиовход: {source}"
    return f"В {source} нет поддерживаемых аудиофайлов"


def _prepared_kseniya_problem() -> str | None:
    """Штатный прогон слышит уже лежащие заготовки. make_sources.py их не подменяет."""
    folder = DEFAULT_TURNS
    missing: list[str] = []
    try:
        lines = load_lines()
    except ArticleSourcesError as exc:
        return str(exc)
    for line_id, _text in lines:
        wav = folder / f"{line_id}.wav"
        txt = wav.with_suffix(".txt")
        try:
            wav_ok = wav.is_file() and wav.stat().st_size > 44
        except OSError:
            wav_ok = False
        try:
            txt_ok = txt.is_file() and bool(txt.read_text(encoding="utf-8").strip())
        except OSError:
            txt_ok = False
        if not wav_ok or not txt_ok:
            missing.append(line_id)
    if not missing:
        return None
    shown = ", ".join(missing)
    return (
        f"Нет заготовок kseniya ({shown}). "
        f"Скопируй подготовленные wav и txt в {folder}. "
        "Прогон их не синтезирует заново."
    )


def _prepare_article_sources() -> str | None:
    """Требует kseniya и пишет article.json для звонков из article_calls.

    По умолчанию это десять реплик Ксении. drama-3 и синтез Снегурочки со
    Снеговиком запускаются, только если BENCH_CALLS их назвал. Готовые wav
    Деда Мороза не пересинтезируются. Неполная kseniya останавливает прогон.
    """
    problem = _prepared_kseniya_problem()
    if problem:
        return problem
    try:
        selected = article_calls()
    except ScriptError as exc:
        return str(exc)
    if any(call.id == "drama-3" for call in selected):
        if not DRAMA_SCRIPT.is_file():
            return f"Нет скрипта генерации реплик: {DRAMA_SCRIPT}"
        try:
            completed = subprocess.run(
                [sys.executable, str(DRAMA_SCRIPT)],
                cwd=str(REPO_ROOT),
                check=False,
            )
        except OSError as exc:
            return f"Не запустился make_drama_sources.py: {exc}"
        if completed.returncode != 0:
            return f"make_drama_sources.py завершился с кодом {completed.returncode}"
        drama = DEFAULT_TURNS.parent / "drama-3"
        if not _has_supported_audio(drama):
            return f"Генератор не создал аудио в {drama}"
    if any(call.synthesize for call in selected):
        if not SOURCES_SCRIPT.is_file():
            return f"Нет скрипта генерации реплик: {SOURCES_SCRIPT}"
        try:
            completed = subprocess.run(
                [_sources_python(), str(SOURCES_SCRIPT), "--characters"],
                cwd=str(REPO_ROOT),
                check=False,
            )
        except OSError as exc:
            return f"Не запустился make_sources.py --characters: {exc}"
        if completed.returncode != 0:
            return f"make_sources.py --characters завершился с кодом {completed.returncode}"
        for call in selected:
            if not call.synthesize:
                continue
            folder = DEFAULT_TURNS.parent / call.id
            if not _has_supported_audio(folder):
                return f"Генератор не создал аудио в {folder}"
    try:
        write_article_manifest(DEFAULT_TURNS.parent, selected)
    except (OSError, ArticleSourcesError) as exc:
        return f"Не записался manifest разговоров: {exc}"
    return None


def _input_problem(source: Path, manifest: Path | None, *, generate_default: bool) -> str | None:
    if _sensitive_path(source) or (manifest is not None and _sensitive_path(manifest)):
        return "Audio or manifest path is excluded by the local file-safety rules"
    if manifest is not None and not manifest.is_file():
        return f"Не найден входной manifest: {manifest}"
    if generate_default:
        return None
    if source.is_file():
        if source.name.lower() == "manifest.json" or source.suffix.lower() in SUPPORTED_EXTENSIONS:
            return None
        return f"Неподдерживаемый тип входного файла: {source.suffix}"
    if source.is_dir():
        if manifest is not None or (source / "manifest.json").is_file() or _has_supported_audio(source):
            return None
        return f"В {source} нет поддерживаемых аудиофайлов"
    return f"Не найден аудиовход: {source}"


def _audio_tools_problem() -> str | None:
    for name, env_name in (("ffmpeg", "BENCH_FFMPEG"), ("ffprobe", "BENCH_FFPROBE")):
        requested = os.environ.get(env_name, "").strip()
        found = shutil.which(requested) if requested else shutil.which(name)
        if found is None and (not requested or not Path(requested).is_file()):
            return f"Не найден {name}; установи ffmpeg и ffprobe до запуска CPU-прогона"
    return None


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


def _clip_tail(text: str, limit: int = 180) -> str:
    """Хвост ошибки. Прогресс и лог загрузки стоят впереди, исключение в конце."""
    cleaned = " ".join(text.replace("\x00", "").split())
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-limit:]


def _cell_stage(row: object) -> str:
    run = _row_field(row, "run") or "run"
    turn = _row_field(row, "turn")
    if turn:
        return f"{run}/{turn}"
    return run


def _cell_detail(row: object, token: str) -> str:
    status = _row_field(row, "status")
    answer = _clip(_row_field(row, "answer_text"), 160)
    heard = _clip(_row_field(row, "user_text"), 120)
    reference = _clip(_row_field(row, "reference_text"), 120)
    if status == "ok":
        parts: list[str] = []
        if reference:
            parts.append(f"эталон: {reference}")
        if heard and heard != reference:
            parts.append(f"услышано: {heard}")
        if answer:
            parts.append(f"ответ: {answer}")
        detail = "; ".join(parts) if parts else "ок"
    else:
        error = _row_field(row, "error")
        detail = _clip_tail(error) if error else status or "нет текста"
        if answer:
            detail = f"{detail}; ответ: {answer}"
    return redact(detail, token)


def _adaptation_plan(card_path: Path) -> str:
    """Что эта машина меняет в прогоне. Решение принимается до ячеек."""
    facts = host_facts()
    cores = facts.get("affinity_cpus") or facts.get("cpus")
    cpu = facts.get("cpu") or facts.get("platform") or "процессор не прочитан"
    total_kb = facts.get("mem_total_kb")
    ram = f"{int(total_kb) / (1024 * 1024):.1f} ГиБ" if isinstance(total_kb, int) else "не прочитана"
    language = "ru"
    try:
        raw = json.loads(Path(card_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raw = None
    if isinstance(raw, dict) and str(raw.get("language") or "").strip():
        language = str(raw["language"]).strip()
    lines = [
        f"Машина: {cpu}, ядер {cores}, RAM {ram}, Python {facts.get('python')}.",
        "Подстройка до ячеек:",
        f"- Haru получает язык карточки {language}. language=auto вместе с карточкой speech.cpp не принимает.",
    ]
    omni = os.environ.get("BENCH_QWEN3_OMNI_SKIP_REASON", "").strip()
    if omni:
        lines.append(f"- Qwen3-Omni пропущен до скачивания: {omni}")
    else:
        lines.append("- Qwen3-Omni по памяти запускается.")
    if not os.environ.get("HF_TOKEN", "").strip():
        lines.append("- PersonaPlex будет пропущен: HF_TOKEN пустой.")
    lines.append("- Остальные ячейки запускаются. Новый запуск считает их заново и не удаляет уже скачанные веса.")
    return "\n".join(lines)


def _cell_notice(row: object, stage: str, status: str) -> str:
    """Сообщение в Telegram: статус и сами реплики, если они уже есть."""
    if status == "skipped":
        run = _row_field(row, "run") or stage
        reason = _clip(_row_field(row, "error"), 300)
        lines = [f"Ячейка {run}: skipped"]
        if reason:
            lines.append(reason)
        lines.append("Остальные реплики этой ячейки записаны так же, отдельным сообщением не дублируются.")
        return "\n".join(lines)
    lines = [f"Ячейка {stage}: {status}"]
    reference = _clip(_row_field(row, "reference_text"), 240)
    heard = _clip(_row_field(row, "user_text"), 240)
    answer = _clip(_row_field(row, "answer_text"), 400)
    if reference:
        lines.append(f"Эталон: {reference}")
    if heard and heard != reference:
        lines.append(f"Услышано: {heard}")
    if answer:
        lines.append(f"Ответ: {answer}")
    if status != "ok":
        error = _clip_tail(_row_field(row, "error"), 300)
        if error:
            lines.append(error)
    return "\n".join(lines)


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
    if status == "skipped":
        key = (_row_field(row, "run") or stage, _row_field(row, "error"))
        if key in _REPORTED_SKIPS:
            return
        _REPORTED_SKIPS.add(key)
    try:
        _notify(_cell_notice(row, stage, status), creds, board)
        _send_row_audio(row, creds, board, stage, sent)
    except Exception as exc:
        board.update("telegram", "error", redact(str(exc), token))


def _run(
    turns_arg: Path | None,
    card_arg: Path | None,
    manifest_arg: Path | None = None,
    vad_split_arg: bool = False,
    no_vad: bool = False,
) -> int:
    global OUT_DIR, ARCHIVE_DIR
    if _sensitive_path(RUNS_DIR):
        print(f"{LABEL}: results path is excluded by the local file-safety rules", file=sys.stderr)
        return 2
    _REPORTED_SKIPS.clear()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    OUT_DIR = RUNS_DIR / run_id
    ARCHIVE_DIR = REPO_ROOT / "out" / "bench" / "archive" / run_id
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    os.environ["BENCH_RUN_ID"] = run_id

    board = StatusBoard(STATUS_PATH)
    begin = getattr(board, "begin", None)
    if begin is None:
        board.update("run", "running", f"run_id={run_id}")
    else:
        begin(f"run_id={run_id}")
    card = card_arg if card_arg is not None else DEFAULT_CARD
    manifest = manifest_arg.expanduser().resolve() if manifest_arg is not None else None
    environment_turns = os.environ.get("BENCH_TURNS", "").strip()
    explicit_input = turns_arg is not None or bool(environment_turns) or manifest is not None
    turns = manifest.parent if manifest is not None and turns_arg is None and not environment_turns else _turns_dir(turns_arg)
    generate_default = not explicit_input
    planned = len(ARTICLE_RUNS)
    _write_host(run_id)
    board.update("run", "running", f"profile={PROFILE}; ячеек={planned}")
    creds = _telegram(board)
    if creds is not None:
        _notify(f"Прогон {PROFILE} начался. run_id={run_id}", creds, board)

    stack = None
    prepared: PreparedInputs | None = None
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    code = 2
    failure = ""
    problem = _input_problem(turns, manifest, generate_default=generate_default)
    if problem is None:
        problem = _audio_tools_problem()
    if problem is None:
        try:
            load_card(card)
        except BenchError as exc:
            problem = str(exc)
            board.update("card", "error", problem)
    if problem is None and generate_default:
        problem = _prepared_kseniya_problem()
    if problem is not None:
        failure = problem
        board.update("sources", "error", problem)
        print(f"{LABEL}: {problem}", file=sys.stderr)
    else:
        sent: set[Path] = set()

        def on_cell(row: object) -> None:
            _report_cell(board, creds, sent, row)

        try:
            if generate_default and os.environ.get("BENCH_PREPARE") == "1":
                stack = cpu_prepare.prepare(
                    board, log_dir=OUT_DIR / "server-logs", start_servers=False,
                )
            if generate_default:
                problem = _prepare_article_sources()
                if problem is None:
                    manifest = (DEFAULT_TURNS.parent / "article.json").resolve()
                    turns = manifest.parent
            elif os.environ.get("BENCH_PREPARE") == "1":
                stack = cpu_prepare.prepare(board, log_dir=OUT_DIR / "server-logs")
            if problem is None and stack is not None and getattr(stack, "launch_after_sources", False):
                cpu_prepare.ensure_servers()
            if problem is not None:
                raise AudioInputError(problem)
            if not generate_default:
                problem = _prepare_turns(turns, generate_default=False)
                if problem is not None:
                    raise AudioInputError(problem)
            auto_vad = turns.is_file() and turns.name.lower() != "manifest.json" and not no_vad
            prepared = prepare_inputs(
                turns,
                OUT_DIR / "inputs",
                manifest_path=manifest,
                ffmpeg_bin=os.environ.get("BENCH_FFMPEG") or None,
                ffprobe_bin=os.environ.get("BENCH_FFPROBE") or None,
                vad_split=bool(not no_vad and (vad_split_arg or auto_vad)),
                speech_bin=os.environ.get("BENCH_SPEECH") or None,
                vad_model=os.environ.get("BENCH_VAD_MODEL") or None,
            )
            board.update(
                "audio-input",
                "ok",
                f"turns={len(prepared.turns)}; manifest={prepared.manifest_path}",
            )
            _write_run_metadata(
                run_id, started_utc, turns, card, manifest, prepared, state="running",
            )
            if os.environ.get("BENCH_PREPARE") == "1":
                plan = _adaptation_plan(card)
                print(plan, file=sys.stderr)
                board.update("plan", "ok", _clip(plan, 400))
                if creds is not None:
                    _notify(plan, creds, board)
            code = execute(
                PROFILE, prepared.staging_dir, card, OUT_DIR,
                allow_missing=False, on_cell=on_cell, run_ids=ARTICLE_RUNS,
                prepared_inputs=prepared,
                prepare_models=os.environ.get("BENCH_PREPARE") == "1",
            )
        except PrepareError as exc:
            failure = str(exc)
            board.update("prepare", "error", failure)
            print(f"{LABEL}: {exc}", file=sys.stderr)
        except (AudioInputError, BenchError) as exc:
            failure = str(exc)
            board.update("run", "error", failure)
            print(f"{LABEL}: {exc}", file=sys.stderr)
        except KeyboardInterrupt:
            code = 130
            failure = "Interrupted by user"
            board.update("run", "interrupted", failure)
            print(f"{LABEL}: interrupted; completed rows remain in the journal", file=sys.stderr)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            board.update("run", "error", failure)
            print(f"{LABEL}: {failure}", file=sys.stderr)
        finally:
            if stack is not None:
                _write_servers(stack)
                try:
                    stack.close()
                except Exception as exc:
                    board.update("shutdown", "error", f"{type(exc).__name__}: {exc}")

    outcome, summary = _saved_outcome()
    if failure:
        state = "error"
        reported = f"{failure}\n{summary}".strip() if summary else failure
    elif code != 0 and outcome == "ok":
        state = "error"
        reported = summary or f"код {code}"
    else:
        state = outcome
        reported = "" if outcome == "ok" else summary
    _write_run_metadata(
        run_id, started_utc, turns, card, manifest, prepared,
        state=state, exit_code=code, failure=reported,
    )
    board.update("done", state, reported or f"код {code}")
    _publish()
    if creds is not None:
        summary = OUT_DIR / "summary.md"
        if summary.is_file():
            _send_one(summary, creds, board, "Сводка прогона")
        transcript = OUT_DIR / "transcript.md"
        if transcript.is_file():
            _send_one(transcript, creds, board, "Транскрипт прогона")
        dialogue = OUT_DIR / "dialogue.md"
        if dialogue.is_file():
            _send_one(dialogue, creds, board, "Склеенный диалог")
        _notify(_finish_line(code), creds, board)
    if os.environ.get("BENCH_SEND_ARCHIVE") == "1":
        _send_archive(creds, board)
    _publish()
    if code == 130:
        return 130
    return code if not failure else 2


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_host(run_id: str) -> None:
    facts = host_facts()
    facts["run_id"] = run_id
    _write_text(OUT_DIR / "host.json", json.dumps(facts, ensure_ascii=False, indent=2) + "\n")


def _saved_outcome() -> tuple[str, str]:
    """Сводка журнала для run.json. Пустой прогон не считается провалом сам по себе."""
    if not (OUT_DIR / "results.jsonl").is_file():
        return "ok", ""
    try:
        return run_outcome(Journal(OUT_DIR).rows)
    except JournalError as exc:
        return "error", str(exc)


def _with_served_text_model(runs: list[dict]) -> list[dict]:
    """The matrix still says qwen3-4b. run.json records the GGUF llama-server loaded."""
    served = os.environ.get("DOTCASCADE_TEXT_MODEL", "").strip()
    if not served:
        return runs
    adjusted: list[dict] = []
    for run in runs:
        if run.get("kind") == "cascade" and run.get("text_model"):
            copied = dict(run)
            copied["text_model"] = served
            adjusted.append(copied)
        else:
            adjusted.append(run)
    return adjusted


def _write_run_metadata(
    run_id: str,
    started_utc: str,
    turns: Path,
    card: Path,
    manifest: Path | None,
    prepared: PreparedInputs | None,
    *,
    state: str,
    exit_code: int | None = None,
    failure: str = "",
) -> None:
    selected = [
        run for run in runs_for(load_catalog(), PROFILE)
        if run["id"] in ARTICLE_RUNS
    ]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=10, check=False,
        )
        git_revision = revision.stdout.strip() if revision.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        git_revision = ""
    if _sensitive_path(card):
        card_hash = ""
    else:
        try:
            card_hash = hashlib.sha256(card.read_bytes()).hexdigest()
        except OSError:
            card_hash = ""
    document = {
        "run_id": run_id,
        "profile": PROFILE,
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "state": state,
        "exit_code": exit_code,
        "failure": failure,
        "git_revision": git_revision,
        "audio_source": str(turns.resolve()),
        "input_manifest": str(manifest) if manifest else None,
        "prepared_manifest": str(prepared.manifest_path) if prepared else None,
        "vad_enabled": prepared.vad_enabled if prepared else None,
        "card_path": str(card.resolve()),
        "card_sha256": card_hash,
        "runs": _with_served_text_model(selected),
    }
    _write_text(
        OUT_DIR / "run.json",
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )


def _write_servers(stack: object) -> None:
    snapshot = getattr(stack, "snapshot", None)
    if snapshot is None:
        return
    _write_text(
        OUT_DIR / "servers.json",
        json.dumps(
            {"endpoints": getattr(stack, "endpoints", {}), "processes": snapshot()},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
    )


def _publish() -> None:
    """Копирует доску и логи сборки в каталог результатов, чтобы они попали в архив."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if STATUS_PATH.is_file():
        shutil.copyfile(STATUS_PATH, OUT_DIR / "status.json")
    log_dir = cpu_prepare.LOG_DIR
    if not log_dir.is_dir():
        return
    dest = OUT_DIR / "server-logs"
    if log_dir.resolve() == dest.resolve():
        return
    dest.mkdir(parents=True, exist_ok=True)
    for path in log_dir.iterdir():
        if path.is_file():
            shutil.copyfile(path, dest / path.name)


def _send_archive(creds: tuple[str, str] | None, board: StatusBoard) -> None:
    """Пишет zip результатов. В Telegram уходит, только если бот задан."""
    try:
        parts = pack_results(OUT_DIR, ARCHIVE_DIR, archive_name=ARCHIVE_NAME)
    except Exception as exc:
        board.update("archive", "error", str(exc))
        print(f"{LABEL}: архив: {exc}", file=sys.stderr)
        return
    board.update("archive", "ok", f"частей {len(parts)}")
    if creds is None:
        return
    total = len(parts)
    for index, part in enumerate(parts, start=1):
        caption = f"Архив {index}/{total}"
        if total > 1:
            caption += f". Склеить по порядку: cat {ARCHIVE_NAME}.* > {ARCHIVE_NAME}"
        _send_one(part, creds, board, caption, timeout=300)


if __name__ == "__main__":
    raise SystemExit(main())

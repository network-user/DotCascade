"""Гоняет матрицу профиля и пишет журнал. Не арендует сервер и не читает DPAPI-токен."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path

from dialogue import Dialogue
from llm_client import _polish_spoken

from bench.catalog import CatalogError, load_catalog, order_runs, runs_for
from bench.commands import (
    freeze_argv,
    moshi_argv,
    personaplex_argv,
    python_bin,
    qwen_argv,
    talk_argv,
)
from bench.measure import timing_lines, vmhwm_kb
from bench.http_calls import (
    CallError,
    complete_chat,
    download,
    open_session,
    post_turn,
)
from bench.report import Row, clip_text, exit_code, write_jsonl, write_summary

REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEM_PATH = REPO_ROOT / "persona" / "system.txt"
DEFAULT_SPEECH = Path(r"C:\Users\User\PycharmProjects\DotMoroz\tools\speech\speech.exe")


class BenchError(RuntimeError):
    """Прогон не может начаться: нет анкеты или реплик."""


def load_card(path: Path) -> dict:
    """Анкета звонка. Пустое имя, факты или подарок не подменяются."""
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise BenchError(f"Анкета не объект: {path}")
    for key in ("name", "facts", "gift"):
        if not str(data.get(key) or "").strip():
            raise BenchError(f"В анкете нет поля {key}: {path}")
    return data


def list_turns(directory: Path) -> list[Path]:
    """WAV реплик по имени файла. Нарезку длинной записи этот модуль не делает."""
    if not directory.is_dir():
        raise BenchError(f"Нет папки с репликами: {directory}")
    wavs = sorted(path for path in directory.glob("*.wav") if path.is_file())
    if not wavs:
        raise BenchError(f"В {directory} нет WAV-реплик")
    return wavs


def _speech_bin() -> Path:
    override = os.environ.get("BENCH_SPEECH", "").strip()
    return Path(override) if override else DEFAULT_SPEECH


def _module_exists(name: str) -> bool:
    """Проверяет, что модуль виден текущему интерпретатору, не выполняя модель."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _interp_has(python: str, module: str) -> bool:
    """Тот интерпретатор, которым реально пойдёт ячейка, а не обязательно текущий."""
    if os.path.normcase(os.path.abspath(python)) == os.path.normcase(os.path.abspath(sys.executable)):
        return _module_exists(module)
    code, _, _, _, _ = _run_process([python, "-c", f"import {module}"], 180)
    return code == 0


def _run_process(argv: list[str], timeout: float) -> tuple[int, str, str, float, int | None]:
    """Запускает процесс и пока он жив читает пик VmHWM. На Windows пика нет."""
    started = time.perf_counter()
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        return 127, "", str(exc), time.perf_counter() - started, None
    peak = _watch_rss(proc)
    try:
        stdout_b, stderr_b = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout_b, stderr_b = proc.communicate()
        peak.stop()
        seconds = time.perf_counter() - started
        stdout = (stdout_b or b"").decode("utf-8", errors="replace")
        return 124, stdout, f"Процесс не уложился в {int(timeout)} с", seconds, peak.value
    peak.stop()
    seconds = time.perf_counter() - started
    stdout = (stdout_b or b"").decode("utf-8", errors="replace")
    stderr = (stderr_b or b"").decode("utf-8", errors="replace")
    return proc.returncode or 0, stdout, stderr, seconds, peak.value


class _RssWatch:
    """Пик VmHWM, пока процесс ещё не дочитан. После communicate /proc уже нет."""

    def __init__(self) -> None:
        self.value: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, pid: int) -> None:
        def sample() -> None:
            while not self._stop.is_set():
                current = vmhwm_kb(pid)
                if current is not None and (self.value is None or current > self.value):
                    self.value = current
                self._stop.wait(0.2)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)


def _write_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", errors="replace")


def _wav_seconds(path: Path) -> float | None:
    """Длина ответа. Файл не PCM — длины нет, RTFx остаётся в stderr."""
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            if rate <= 0:
                return None
            return handle.getnframes() / rate
    except (wave.Error, EOFError, OSError):
        return None


def _watch_rss(proc: subprocess.Popen[bytes]) -> _RssWatch:
    watch = _RssWatch()
    watch.start(proc.pid)
    return watch


def _row(profile: str, run_id: str, turn: str, status: str, **kwargs) -> Row:
    return Row(
        profile=profile,
        run=run_id,
        turn=turn,
        status=status,
        seconds=kwargs.get("seconds"),
        user_text=kwargs.get("user_text", ""),
        answer_text=clip_text(kwargs.get("answer_text", "")),
        audio=kwargs.get("audio", ""),
        error=clip_text(kwargs.get("error", "")),
        note=kwargs.get("note", ""),
        rss_kb=kwargs.get("rss_kb"),
        timing=kwargs.get("timing", ""),
    )


def _cascade(profile: dict, run: dict, card: dict, turns: list[Path], out_dir: Path, name: str) -> list[Row]:
    page = str(profile["page"])
    timeout = float(profile.get("timeout_s") or 600)
    note = "Каскад помнит реплики внутри одной сессии."
    try:
        session_id = open_session(page, card, run, timeout)
    except CallError as exc:
        return [_row(name, run["id"], "-", "error", error=str(exc), note=note)]
    rows: list[Row] = []
    audio_dir = out_dir / "audio" / run["id"]
    for wav in turns:
        started = time.perf_counter()
        try:
            payload = post_turn(page, session_id, wav, timeout)
            audio_url = str(payload.get("audio_url") or "")
            dest = audio_dir / f"{wav.stem}.wav"
            if audio_url:
                download(page.rstrip("/") + audio_url, dest, timeout)
            rows.append(_row(
                name, run["id"], wav.name, "ok",
                seconds=time.perf_counter() - started,
                user_text=str(payload.get("user_text") or ""),
                answer_text=str(payload.get("answer_text") or ""),
                audio=str(dest) if audio_url else "",
                note=note,
            ))
        except CallError as exc:
            rows.append(_row(
                name, run["id"], wav.name, "error",
                seconds=time.perf_counter() - started,
                error=str(exc),
                note=note,
            ))
    return rows


def _command_rows(
    profile_name: str,
    run: dict,
    turns: list[Path],
    out_dir: Path,
    argv_for,
    timeout: float,
    note: str,
    missing: str | None,
) -> list[Row]:
    if missing:
        return [_row(profile_name, run["id"], "-", "unavailable", error=missing, note=note)]
    rows: list[Row] = []
    audio_dir = out_dir / "audio" / run["id"]
    audio_dir.mkdir(parents=True, exist_ok=True)
    for wav in turns:
        out_wav = audio_dir / f"{wav.stem}.wav"
        code, stdout, stderr, seconds, rss_kb = _run_process(argv_for(wav, out_wav), timeout)
        _write_log(out_wav.with_name(wav.stem + ".stdout.txt"), stdout)
        _write_log(out_wav.with_name(wav.stem + ".stderr.txt"), stderr)
        spoken = stdout.strip()
        sidecar = out_wav.with_suffix(".json")
        if not spoken and sidecar.is_file():
            spoken = sidecar.read_text(encoding="utf-8", errors="replace")
        source = wav.with_suffix(".txt")
        source_text = source.read_text(encoding="utf-8").strip() if source.is_file() else ""
        timing = timing_lines(stderr)
        heard = _wav_seconds(out_wav)
        if heard is not None:
            timing = (timing + " | " if timing else "") + f"wav {heard:.2f} s"
        if code == 0 and out_wav.is_file() and out_wav.stat().st_size > 0:
            rows.append(_row(
                profile_name, run["id"], wav.name, "ok",
                seconds=seconds,
                user_text=source_text,
                answer_text=spoken,
                audio=str(out_wav),
                note=note,
                rss_kb=rss_kb,
                timing=timing,
            ))
        else:
            rows.append(_row(
                profile_name, run["id"], wav.name, "error",
                seconds=seconds,
                user_text=source_text,
                answer_text=spoken,
                error=stderr or f"Код выхода {code}",
                note=note,
                rss_kb=rss_kb,
                timing=timing,
            ))
    return rows


def _remote_text(profile_name: str, run: dict, card: dict, turns: list[Path]) -> list[Row]:
    """Текст на чужом OpenAI-совместимом URL. Файл токена приложения не читается."""
    base = os.environ.get("BENCH_LLM_BASE", "").strip()
    model = os.environ.get("BENCH_LLM_MODEL", "").strip()
    key = os.environ.get("BENCH_LLM_KEY", "")
    note = "Только текст. Голос этот профиль не синтезирует. Токен DPAPI не используется."
    if not base or not model:
        return [_row(
            profile_name, run["id"], "-", "unavailable",
            error="Нужны BENCH_LLM_BASE и BENCH_LLM_MODEL",
            note=note,
        )]
    system = SYSTEM_PATH.read_text(encoding="utf-8")
    dialogue = Dialogue(system, card["name"], card["facts"], card["gift"])
    timeout = 120.0
    rows: list[Row] = []
    for wav in turns:
        sidecar = wav.with_suffix(".txt")
        if not sidecar.is_file():
            rows.append(_row(
                profile_name, run["id"], wav.name, "unavailable",
                error=f"Рядом нет текста реплики: {sidecar.name}",
                note=note,
            ))
            continue
        user_text = sidecar.read_text(encoding="utf-8").strip()
        if not user_text:
            rows.append(_row(
                profile_name, run["id"], wav.name, "error",
                error=f"Пустой текст реплики: {sidecar.name}",
                note=note,
            ))
            continue
        dialogue.add_user(user_text)
        started = time.perf_counter()
        try:
            raw = complete_chat(base, model, dialogue.messages(), key, timeout)
            spoken = _polish_spoken(raw, dialogue.messages())
            if not spoken:
                raise CallError("После правил устного ответа текст пустой")
            dialogue.add_assistant(spoken)
            rows.append(_row(
                profile_name, run["id"], wav.name, "ok",
                seconds=time.perf_counter() - started,
                user_text=user_text,
                answer_text=spoken,
                note=note,
            ))
        except CallError as exc:
            dialogue.pop_last()
            rows.append(_row(
                profile_name, run["id"], wav.name, "error",
                seconds=time.perf_counter() - started,
                user_text=user_text,
                error=str(exc),
                note=note,
            ))
    return rows


def run_cell(profile_name: str, profile: dict, run: dict, card: dict, turns: list[Path], out_dir: Path) -> list[Row]:
    """Одна технология на все реплики. Чужой вид не подменяется каскадом."""
    kind = run["kind"]
    device = str(profile.get("speech_device") or "cpu")
    timeout = float(profile.get("timeout_s") or 600)
    if kind == "cascade":
        return _cascade(profile, run, card, turns, out_dir, profile_name)
    if kind == "remote-text":
        return _remote_text(profile_name, run, card, turns)
    if kind == "manual":
        # Намеренно не запускается. Это не дырка установки, код выхода из-за неё не падает.
        return [_row(
            profile_name, run["id"], "-", "noted",
            error=str(run.get("detail") or ""),
            note="В матрице нет одного вызова файла.",
        )]
    if kind == "haru":
        speech = _speech_bin()
        note = "Каждый WAV для Haru - отдельный разговор, предыдущие реплики не переносятся."
        if not speech.is_file():
            return [_row(profile_name, run["id"], "-", "unavailable", error=f"Нет бинарника speech: {speech}", note=note)]
        model = str(run["model"])
        max_seconds = int(run.get("max_seconds") or 120)
        return _command_rows(
            profile_name, run, turns, out_dir,
            lambda wav, out: talk_argv(str(speech), model, wav, out, card, device, max_seconds),
            timeout, note, None,
        )
    if kind == "personaplex":
        note = "PersonaPlex говорит по-английски. Русский промпт проверяет модель, а не обещает русский ответ. Весь WAV считается речью ребёнка."
        python = python_bin("BENCH_PYTHON_PERSONAPLEX")
        missing = None if _interp_has(python, "moshi.offline") else "Нет модуля moshi.offline. Это пакет NVIDIA PersonaPlex, не сервер Kyutai."
        return _command_rows(
            profile_name, run, turns, out_dir,
            lambda wav, out: personaplex_argv(wav, out, out.with_suffix(".json"), card, device),
            timeout, note, missing,
        )
    if kind == "moshi":
        note = "Kyutai Moshi говорит по-английски. README описывает живой сервер; файл гоняет moshi.run_inference с batch-size 1."
        python = python_bin("BENCH_PYTHON_MOSHI")
        missing = None if _interp_has(python, "moshi.run_inference") else "Нет модуля moshi.run_inference. Пакет Kyutai и PersonaPlex оба называются moshi, их не ставят в одно окружение."
        return _command_rows(
            profile_name, run, turns, out_dir,
            lambda wav, out: moshi_argv(wav, out, device),
            timeout, note, missing,
        )
    if kind == "qwen-omni":
        note = "Qwen2.5-Omni-3B. 7B BF16 в README занимает больше 31 ГБ и на 24 ГБ не ставится. Другая квантизация сама не подставляется."
        return _command_rows(
            profile_name, run, turns, out_dir,
            lambda wav, out: qwen_argv(wav, out, card),
            timeout, note, None,
        )
    if kind == "freeze":
        root = Path(os.environ.get("BENCH_FREEZE_ROOT", "").strip() or "")
        note = "Freeze-Omni отвечает на один WAV. Русский в README не заявлен."
        if not root.is_dir():
            return [_row(
                profile_name, run["id"], "-", "unavailable",
                error="Нет BENCH_FREEZE_ROOT с клоном VITA-MLLM/Freeze-Omni",
                note=note,
            )]
        script = root / "bin" / "inference.py"
        if not script.is_file():
            return [_row(profile_name, run["id"], "-", "error", error=f"В клоне нет {script}", note=note)]
        return _command_rows(
            profile_name, run, turns, out_dir,
            lambda wav, out: freeze_argv(root, wav, out),
            timeout, note, None,
        )
    return [_row(profile_name, run["id"], "-", "error", error=f"Вид {kind} не подключен")]


def execute(
    profile_name: str,
    turns_dir: Path,
    card_path: Path,
    out_dir: Path,
    allow_missing: bool,
    on_cell: Callable[[Row], None] | None = None,
    *,
    run_ids: tuple[str, ...] | None = None,
) -> int:
    """Пишет results.jsonl и summary.md. Код выхода 1, если ячейка сломалась.

    run_ids задаёт порядок статьи. Id, которого нет в профиле, пропускается.
    Прогон профиля, не названный в run_ids, идёт после названных.
    """
    catalog = load_catalog()
    selected = order_runs(runs_for(catalog, profile_name), run_ids)
    profile = catalog["profiles"][profile_name]
    card = load_card(card_path)
    turns = list_turns(turns_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    journal = out_dir / "results.jsonl"
    for run in selected:
        produced = run_cell(profile_name, profile, run, card, turns, out_dir)
        rows.extend(produced)
        write_jsonl(journal, rows)
        write_summary(out_dir / "summary.md", rows)
        if on_cell is not None:
            for row in produced:
                on_cell(row)
    return exit_code(rows, allow_missing)


def describe(profile_name: str | None = None) -> str:
    """Список профилей и прогонов, без загрузки моделей."""
    catalog = load_catalog()
    names = [profile_name] if profile_name else list(catalog["profiles"])
    lines: list[str] = []
    for name in names:
        profile = catalog["profiles"][name]
        lines.append(f"{name}: {profile.get('title', '')}")
        for run in runs_for(catalog, name):
            lines.append(f"  {run['id']}  {run['kind']}  {run.get('title', '')}")
    return "\n".join(lines)


def tool_status(profile_name: str) -> list[str]:
    """Что из профиля видно на этой машине. Модели не запускаются."""
    catalog = load_catalog()
    if profile_name not in catalog["profiles"]:
        raise CatalogError(f"Нет профиля {profile_name}")
    profile = catalog["profiles"][profile_name]
    lines = [f"{profile_name}: {profile.get('title', '')}"]
    speech = _speech_bin()
    lines.append(f"speech: {speech} ({'есть' if speech.is_file() else 'нет'})")
    page = profile.get("page")
    if page:
        lines.append(f"страница каскада: {page}")
    for module, label in (
        ("moshi.offline", "PersonaPlex"),
        ("moshi.run_inference", "Kyutai Moshi"),
    ):
        lines.append(f"{label}: {'модуль есть' if _module_exists(module) else 'модуля нет'}")
    freeze = os.environ.get("BENCH_FREEZE_ROOT", "").strip()
    lines.append(f"Freeze-Omni: {freeze or 'BENCH_FREEZE_ROOT не задан'}")
    if shutil.which("lowcostgpu"):
        lines.append("lowcostgpu CLI: есть, сам по себе машину не поднимает")
    else:
        lines.append("lowcostgpu CLI: нет, для плана аренды не обязателен")
    return lines

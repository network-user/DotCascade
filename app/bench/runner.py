"""Гоняет матрицу профиля и пишет журнал. Не арендует сервер и не читает DPAPI-токен."""

from __future__ import annotations

import importlib.util
import contextvars
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dialogue import Dialogue
from llm_client import _polish_spoken

from bench.catalog import CatalogError, load_catalog, order_runs, runs_for
from bench.characters import preset_of, system_file
from bench.commands import (
    freeze_argv,
    haru_worker_argv,
    moshi_argv,
    personaplex_argv,
    python_bin,
    qwen_argv,
)
from bench.haru_session import HaruPartial, run_conversation, speech_quality
from bench.measure import model_phase_times, timing_lines, vmhwm_kb
from bench.http_calls import (
    CallError,
    complete_chat,
    download,
    open_session,
    post_turn,
)
from bench.report import Row, clip_text, exit_code
from bench.journal import Journal, JournalError

DEFAULT_SPEECH = Path(r"C:\Users\User\PycharmProjects\DotMoroz\tools\speech\speech.exe")
_ACTIVE_ROW_SINK: contextvars.ContextVar[Callable[[Row], None] | None] = contextvars.ContextVar(
    "bench_active_row_sink", default=None
)
_ACTIVE_TURN_METADATA: contextvars.ContextVar[dict[str, dict[str, Any]]] = contextvars.ContextVar(
    "bench_active_turn_metadata", default={}
)
_ACTIVE_CONVERSATIONS: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar(
    "bench_active_conversations", default={}
)


class BenchError(RuntimeError):
    """Прогон не может начаться: нет анкеты или реплик."""


def load_card(path: Path) -> dict:
    """Анкета звонка. Пустое имя, факты или подарок не подменяются."""
    try:
        resolved_path = Path(path).expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        raise BenchError(f"Не удалось разрешить путь анкеты {path}: {exc}") from exc
    rendered_path = str(resolved_path).replace("\\", "/").casefold()
    if any(word in rendered_path for word in ("secret", "token", "credential", "password", "private")):
        raise BenchError(f"Card path is excluded by the local file-safety rules: {path}")
    if resolved_path.name.casefold().startswith(".env") or resolved_path.suffix.casefold() in {
        ".pem", ".key", ".p12", ".pfx",
    } or (resolved_path.name.casefold().startswith("service-account") and resolved_path.suffix.casefold() == ".json"):
        raise BenchError(f"Card path is excluded by the local file-safety rules: {path}")
    try:
        data = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BenchError(f"Не удалось прочитать JSON-анкету {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise BenchError(f"Анкета не объект: {path}")
    for key in ("name", "facts", "gift"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise BenchError(f"В анкете нет поля {key}: {path}")
        data[key] = value.strip()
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


def _read_log_tail(path: Path, limit_bytes: int = 8 * 1024 * 1024) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit_bytes))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _stop_child(proc: subprocess.Popen[bytes]) -> None:
    """Ask a timed-out child to exit, then force it, and do not wait forever."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except OSError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _run_process(
    argv: list[str],
    timeout: float,
    *,
    stdout_log: Path | None = None,
    stderr_log: Path | None = None,
    on_stdout_line: Callable[[str, int | None], None] | None = None,
) -> tuple[int, str, str, float, int | None]:
    """Run a child, persist its full logs while it runs, and sample peak RSS."""
    started = time.perf_counter()
    if on_stdout_line is not None:
        if stdout_log is None or stderr_log is None:
            raise ValueError("Streaming child output requires both log paths")
        return _run_process_stream(
            argv, timeout, stdout_log, stderr_log, on_stdout_line, started,
        )
    if stdout_log is not None and stderr_log is not None:
        stdout_log.parent.mkdir(parents=True, exist_ok=True)
        stderr_log.parent.mkdir(parents=True, exist_ok=True)
        try:
            with stdout_log.open("wb") as stdout_handle, stderr_log.open("wb") as stderr_handle:
                try:
                    proc = subprocess.Popen(argv, stdout=stdout_handle, stderr=stderr_handle)
                except OSError as exc:
                    stderr_handle.write(str(exc).encode("utf-8", errors="replace"))
                    return 127, "", str(exc), time.perf_counter() - started, None
                peak = _watch_rss(proc)
                try:
                    proc.wait(timeout=timeout)
                    code = proc.returncode or 0
                except subprocess.TimeoutExpired:
                    _stop_child(proc)
                    timeout_note = f"Process timed out after {int(timeout)} seconds\n"
                    stderr_handle.write(timeout_note.encode("utf-8"))
                    code = 124
                except KeyboardInterrupt:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    peak.stop()
                    raise
                stdout_handle.flush()
                stderr_handle.flush()
                os.fsync(stdout_handle.fileno())
                os.fsync(stderr_handle.fileno())
                peak.stop()
            seconds = time.perf_counter() - started
            return code, _read_log_tail(stdout_log), _read_log_tail(stderr_log), seconds, peak.value
        except OSError as exc:
            return 127, "", str(exc), time.perf_counter() - started, None

    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        return 127, "", str(exc), time.perf_counter() - started, None
    peak = _watch_rss(proc)
    try:
        stdout_b, stderr_b = proc.communicate(timeout=timeout)
        code = proc.returncode or 0
    except subprocess.TimeoutExpired:
        _stop_child(proc)
        try:
            stdout_b, stderr_b = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout_b, stderr_b = b"", b""
        code = 124
        timeout_note = f"Process timed out after {int(timeout)} seconds"
        stderr_b = (stderr_b or b"") + (b"\n" if stderr_b else b"") + timeout_note.encode("utf-8")
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        peak.stop()
        raise
    peak.stop()
    seconds = time.perf_counter() - started
    stdout = (stdout_b or b"").decode("utf-8", errors="replace")
    stderr = (stderr_b or b"").decode("utf-8", errors="replace")
    return code, stdout, stderr, seconds, peak.value


def _run_process_stream(
    argv: list[str],
    timeout: float,
    stdout_log: Path,
    stderr_log: Path,
    on_stdout_line: Callable[[str, int | None], None],
    started: float,
) -> tuple[int, str, str, float, int | None]:
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    stderr_log.parent.mkdir(parents=True, exist_ok=True)
    timed_out = threading.Event()
    try:
        with stdout_log.open("wb") as stdout_handle, stderr_log.open("wb") as stderr_handle:
            try:
                proc = subprocess.Popen(
                    argv,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
            except OSError as exc:
                stderr_handle.write(str(exc).encode("utf-8", errors="replace"))
                return 127, "", str(exc), time.perf_counter() - started, None

            peak = _watch_rss(proc)

            def kill_on_timeout() -> None:
                if proc.poll() is not None:
                    return
                timed_out.set()
                _stop_child(proc)

            timer = threading.Timer(timeout, kill_on_timeout)
            timer.daemon = True

            def drain_stderr() -> None:
                assert proc.stderr is not None
                for raw_line in iter(proc.stderr.readline, b""):
                    stderr_handle.write(raw_line)
                    stderr_handle.flush()

            stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
            timer.start()
            stderr_thread.start()
            try:
                assert proc.stdout is not None
                for raw_line in iter(proc.stdout.readline, b""):
                    stdout_handle.write(raw_line)
                    stdout_handle.flush()
                    on_stdout_line(raw_line.decode("utf-8", errors="replace"), peak.value)
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
            finally:
                timer.cancel()
                stderr_thread.join(timeout=8)
                peak.stop()
                if timed_out.is_set():
                    stderr_handle.write(
                        f"Process timed out after {int(timeout)} seconds\n".encode("utf-8")
                    )
                stdout_handle.flush()
                stderr_handle.flush()
                os.fsync(stdout_handle.fileno())
                os.fsync(stderr_handle.fileno())
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
            code = 124 if timed_out.is_set() else (proc.returncode or 0)
        seconds = time.perf_counter() - started
        return code, _read_log_tail(stdout_log), _read_log_tail(stderr_log), seconds, peak.value
    except OSError as exc:
        return 127, "", str(exc), time.perf_counter() - started, None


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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


def _row(profile: str, run_id: str, turn: str, status: str, **kwargs) -> Row:
    input_file = kwargs.get("input_file")
    input_path = kwargs.get("input_path") or (str(input_file) if input_file else "")
    input_seconds = kwargs.get("input_seconds")
    if input_seconds is None and input_file:
        input_seconds = _wav_seconds(Path(input_file))
    seconds = kwargs.get("seconds")
    audio = kwargs.get("audio", "")
    return Row(
        profile=profile,
        run=run_id,
        turn=turn,
        status=status,
        seconds=seconds,
        user_text=kwargs.get("user_text", ""),
        answer_text=clip_text(kwargs.get("answer_text", "")),
        audio=audio,
        error=clip_text(kwargs.get("error", "")),
        note=kwargs.get("note", ""),
        rss_kb=kwargs.get("rss_kb"),
        timing=kwargs.get("timing", ""),
        model_load_seconds=kwargs.get("model_load_seconds"),
        inference_seconds=kwargs.get("inference_seconds"),
        run_id=os.environ.get("BENCH_RUN_ID", ""),
        started_utc=kwargs.get("started_utc", _utc_now()),
        finished_utc=_utc_now(),
        conversation_id=kwargs.get("conversation_id", ""),
        reference_text=kwargs.get("reference_text", ""),
        input_path=input_path,
        input_sha256=kwargs.get("input_sha256") or (_sha256_file(Path(input_file)) if input_file else ""),
        input_format=kwargs.get("input_format", ""),
        input_codec=kwargs.get("input_codec", ""),
        input_seconds=input_seconds,
        source_seconds=kwargs.get("source_seconds"),
        input_offset_start_s=kwargs.get("input_offset_start_s"),
        input_offset_end_s=kwargs.get("input_offset_end_s"),
        output_seconds=_wav_seconds(Path(audio)) if audio else None,
        rtfx=(input_seconds / seconds) if input_seconds is not None and seconds and seconds > 0 else None,
        exit_code=kwargs.get("exit_code"),
        error_type=kwargs.get("error_type", ""),
        stdout_log=kwargs.get("stdout_log", ""),
        stderr_log=kwargs.get("stderr_log", ""),
        stderr_tail=kwargs.get("stderr_tail", ""),
    )


def _emit(rows: list[Row], row: Row) -> None:
    rows.append(row)
    sink = _ACTIVE_ROW_SINK.get()
    if sink is not None:
        sink(row)


def _higher_rss(left: int | None, right: int | None) -> int | None:
    if left is None:
        return right
    if right is None:
        return left
    return left if left >= right else right


def _stack_rss_kb() -> int | None:
    """Peak VmHWM of llama-server and speech serve, in KiB.

    The page process is not a model. VmHWM is a high-water mark, so the larger
    of a sample before the calls and a sample after them is the peak. No stack
    means this process did not start the servers, and the row stays empty.
    """
    from bench import cpu_prepare

    stack = getattr(cpu_prepare, "_ACTIVE_STACK", None)
    snapshot = getattr(stack, "snapshot", None)
    if snapshot is None:
        return None
    try:
        sampled = snapshot()
    except OSError:
        return None
    peak: int | None = None
    for item in sampled:
        if not isinstance(item, dict) or str(item.get("name") or "") not in {"llama", "speech"}:
            continue
        value = item.get("rss_kb")
        if isinstance(value, int):
            peak = _higher_rss(peak, value)
    return peak


def _cascade(profile: dict, run: dict, card: dict, turns: list[Path], out_dir: Path, name: str) -> list[Row]:
    page = os.environ.get("BENCH_PAGE_URL", "").strip() or str(profile["page"])
    timeout = float(profile.get("timeout_s") or 600)
    served = os.environ.get("DOTCASCADE_TEXT_MODEL", "").strip()
    note = "Каскад хранит контекст в пределах одной беседы; отдельные беседы получают отдельные сессии."
    if served:
        note += f" Текстовая модель: {served}."
    rows: list[Row] = []
    audio_dir = out_dir / "audio" / run["id"]
    conversation_ids = _ACTIVE_CONVERSATIONS.get()
    grouped: dict[str, list[Path]] = {}
    for wav in turns:
        conversation_id = conversation_ids.get(str(wav.resolve()), "conversation-001")
        grouped.setdefault(conversation_id, []).append(wav)

    peak = _stack_rss_kb()
    for conversation_id, conversation_turns in grouped.items():
        session_run = dict(run)
        known = preset_of(conversation_id)
        if known:
            session_run["preset"] = known
        try:
            session_id = open_session(page, card, session_run, timeout)
        except CallError as exc:
            peak = _higher_rss(peak, _stack_rss_kb())
            for wav in conversation_turns:
                _emit(rows, _row(
                    name, run["id"], wav.name, "error",
                    error=str(exc), note=note, input_file=wav,
                    conversation_id=conversation_id, error_type="SessionError",
                    rss_kb=peak,
                ))
            continue
        for wav in conversation_turns:
            started = time.perf_counter()
            started_utc = _utc_now()
            try:
                payload = post_turn(page, session_id, wav, timeout)
                audio_url = str(payload.get("audio_url") or "")
                dest = audio_dir / f"{wav.stem}.wav"
                if audio_url:
                    download(page.rstrip("/") + audio_url, dest, timeout)
                peak = _higher_rss(peak, _stack_rss_kb())
                _emit(rows, _row(
                    name, run["id"], wav.name, "ok",
                    seconds=time.perf_counter() - started,
                    user_text=str(payload.get("user_text") or ""),
                    answer_text=str(payload.get("answer_text") or ""),
                    audio=str(dest) if audio_url else "",
                    note=note, input_file=wav,
                    conversation_id=conversation_id, started_utc=started_utc,
                    rss_kb=peak,
                ))
            except CallError as exc:
                peak = _higher_rss(peak, _stack_rss_kb())
                _emit(rows, _row(
                    name, run["id"], wav.name, "error",
                    seconds=time.perf_counter() - started,
                    error=str(exc), note=note, input_file=wav,
                    conversation_id=conversation_id, started_utc=started_utc,
                    error_type="RequestError",
                    rss_kb=peak,
                ))
    return rows


_REPLY_KEYS = ("text", "transcript", "answer", "answer_text", "spoken", "output_text", "response")


def _text_from_payload(value: object) -> str:
    """Достаёт сказанный текст из строки, списка реплик или объекта с известным полем."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [_text_from_payload(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    if isinstance(value, dict):
        for key in _REPLY_KEYS:
            found = _text_from_payload(value.get(key))
            if found:
                return found
        for key in ("turns", "segments", "messages", "items"):
            found = _text_from_payload(value.get(key))
            if found:
                return found
    return ""


def _sidecar_text(path: Path) -> tuple[str, str]:
    """Возвращает разобранный текст и сырой файл. Пути нет - обе строки пустые."""
    if not path.is_file():
        return "", ""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "", ""
    if not raw or path.suffix.lower() != ".json":
        return raw, raw
    try:
        parsed = _text_from_payload(json.loads(raw))
    except json.JSONDecodeError:
        return raw, raw
    return parsed, raw


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_LOG_TAG = re.compile(r"^\[(info|warn|warning|err|error)\]", re.IGNORECASE)


def _drop_runtime_log(text: str) -> str:
    """Строки загрузки Moshi не являются сказанным текстом."""
    kept: list[str] = []
    for line in text.splitlines():
        plain = _ANSI.sub("", line).strip()
        if not plain:
            continue
        if _LOG_TAG.match(plain):
            continue
        if plain.startswith(("Info:", "Warning:", "UserWarning:")) or plain.startswith("warnings.warn"):
            continue
        kept.append(plain)
    return "\n".join(kept).strip()


def _failure_text(code: int, stderr: str) -> str:
    """Хвост stderr и код выхода. Начало лога загрузки причину не содержит."""
    tail = _stderr_tail(stderr, 700)
    if tail:
        return f"{tail}\nКод выхода {code}"
    return f"Код выхода {code}"


def _reply_text(kind: str, stdout: str, text_path: Path, json_path: Path) -> str:
    """Текст ответа. У PersonaPlex файл --output-text важнее stdout."""
    stdout_text = stdout.strip()
    if kind == "moshi":
        stdout_text = _drop_runtime_log(stdout_text)
    file_text, _file_raw = _sidecar_text(text_path)
    json_text, json_raw = _sidecar_text(json_path)
    if kind == "personaplex" and json_text:
        return json_text
    if stdout_text:
        return stdout_text
    if file_text:
        return file_text
    if json_text:
        return json_text
    if kind == "personaplex":
        return json_raw
    return ""


def _stderr_tail(text: str, limit: int = 800) -> str:
    cleaned = text.replace("\x00", "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[-limit:]


def _file_tail(path: Path, limit: int = 800) -> str:
    try:
        return _stderr_tail(path.read_text(encoding="utf-8", errors="replace"), limit)
    except OSError:
        return ""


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
        return [
            _row(
                profile_name, run["id"], wav.name, "unavailable",
                error=missing, note=note, input_file=wav,
            )
            for wav in turns
        ]
    rows: list[Row] = []
    audio_dir = out_dir / "audio" / run["id"]
    audio_dir.mkdir(parents=True, exist_ok=True)
    # Prior turns of this conversation only. The WAV of the current turn stays the audio input.
    history: list[tuple[str, str]] = []
    previous_conversation: str | None = None
    for wav in turns:
        conversation = _turn_conversation(wav)
        if previous_conversation is None:
            previous_conversation = conversation
        elif conversation != previous_conversation:
            history = []
            previous_conversation = conversation
        out_wav = audio_dir / f"{wav.stem}.wav"
        stdout_path = out_wav.with_name(wav.stem + ".stdout.txt")
        stderr_path = out_wav.with_name(wav.stem + ".stderr.txt")
        started_utc = _utc_now()
        code, stdout, stderr, seconds, rss_kb = _run_process(
            argv_for(wav, out_wav, history), timeout,
            stdout_log=stdout_path, stderr_log=stderr_path,
        )
        spoken = _reply_text(
            str(run.get("kind") or ""),
            stdout,
            out_wav.with_suffix(".txt"),
            out_wav.with_suffix(".json"),
        )
        source_text = _turn_reference(wav)
        remembered = spoken if code == 0 and out_wav.is_file() and out_wav.stat().st_size > 0 else ""
        history.append((source_text, remembered))
        tail = _stderr_tail(stderr) if code != 0 or not spoken else ""
        timing = timing_lines(stderr)
        model_load_seconds, inference_seconds = model_phase_times(stderr)
        heard = _wav_seconds(out_wav)
        if heard is not None:
            timing = (timing + " | " if timing else "") + f"wav {heard:.2f} s"
        if code == 0 and out_wav.is_file() and out_wav.stat().st_size > 0:
            _emit(rows, _row(
                profile_name, run["id"], wav.name, "ok",
                seconds=seconds,
                answer_text=spoken,
                audio=str(out_wav),
                note=note,
                rss_kb=rss_kb,
                timing=timing,
                model_load_seconds=model_load_seconds,
                inference_seconds=inference_seconds,
                input_file=wav,
                reference_text=source_text,
                started_utc=started_utc,
                exit_code=code,
                stdout_log=str(stdout_path),
                stderr_log=str(stderr_path),
                stderr_tail=tail,
            ))
        else:
            _emit(rows, _row(
                profile_name, run["id"], wav.name, "error",
                seconds=seconds,
                answer_text=spoken,
                error=_failure_text(code, stderr),
                note=note,
                rss_kb=rss_kb,
                timing=timing,
                model_load_seconds=model_load_seconds,
                inference_seconds=inference_seconds,
                input_file=wav,
                reference_text=source_text,
                started_utc=started_utc,
                exit_code=code,
                error_type="TimeoutError" if code == 124 else "ProcessError",
                stdout_log=str(stdout_path),
                stderr_log=str(stderr_path),
                stderr_tail=tail,
            ))
    return rows


def _haru_groups(turns: list[Path]) -> list[list[Path]]:
    """Реплики одного conversation_id остаются в одном процессе. Чужой id начинает новый."""
    meta = _ACTIVE_TURN_METADATA.get()
    groups: list[list[Path]] = []
    current_id = None
    for wav in turns:
        conv = str(meta.get(wav.name, {}).get("conversation_id") or "")
        if not groups or conv != current_id:
            groups.append([])
            current_id = conv
        groups[-1].append(wav)
    return groups


def _haru_rows(
    profile_name: str,
    run: dict,
    card: dict,
    turns: list[Path],
    out_dir: Path,
    speech: str,
    model: str,
    device: str,
    max_seconds: int,
    note: str,
) -> list[Row]:
    rows: list[Row] = []
    audio_dir = out_dir / "audio" / run["id"]
    audio_dir.mkdir(parents=True, exist_ok=True)
    for group in _haru_groups(turns):
        preset = _preset_for(group[0], run) if group else "ded-moroz"
        argv = haru_worker_argv(speech, model, card, device, max_seconds, preset=preset)
        stderr_path = audio_dir / f"{group[0].stem}.worker.stderr.txt"
        started_utc = _utc_now()
        failure: HaruPartial | None = None
        rss_out: list[int] = []
        try:
            produced = run_conversation(argv, group, audio_dir, stderr_path, rss_out)
        except HaruPartial as exc:
            produced = list(exc.produced)
            failure = exc
        except OSError as exc:
            produced = []
            failure = HaruPartial(str(exc), [], group[0] if group else None)
        rss_kb = max(rss_out) if rss_out else None
        done = {wav: (dest, text, seconds) for wav, dest, text, seconds in produced}
        pending = [wav for wav in group if wav not in done]
        blame = None
        if failure is not None and failure.failed not in done:
            blame = failure.failed if failure.failed in pending else (pending[0] if pending else None)
        for wav in group:
            reference = _sidecar_reference(wav)
            if wav in done:
                dest, text, seconds = done[wav]
                quality = speech_quality(text)
                stopped_here = failure is not None and failure.failed == wav
                if stopped_here:
                    status = "error"
                    error = str(failure)
                    error_type = "ProcessError"
                    exit_code = 1
                elif quality == "ok":
                    status = "ok"
                    error = ""
                    error_type = ""
                    exit_code = 0
                else:
                    status = "degraded"
                    error = _HARU_QUALITY[quality]
                    error_type = "SpeechQuality"
                    exit_code = 0
                _emit(rows, _row(
                    profile_name, run["id"], wav.name, status,
                    seconds=seconds, answer_text=text, audio=str(dest),
                    error=error, note=note, input_file=wav, reference_text=reference,
                    started_utc=started_utc, exit_code=exit_code, error_type=error_type,
                    stdout_log=str(dest.with_suffix(".txt")), stderr_log=str(stderr_path),
                    rss_kb=rss_kb,
                ))
                continue
            if failure is not None and wav == blame:
                _emit(rows, _row(
                    profile_name, run["id"], wav.name, "error",
                    error=str(failure), note=note, input_file=wav, reference_text=reference,
                    started_utc=started_utc, exit_code=1, error_type="ProcessError",
                    stderr_log=str(stderr_path),
                    rss_kb=rss_kb,
                ))
                continue
            _emit(rows, _row(
                profile_name, run["id"], wav.name, "skipped",
                error="Этот ход не запускался: разговор оборвался раньше.",
                note=note, input_file=wav, reference_text=reference,
                started_utc=started_utc, exit_code=0, error_type="Stopped",
                stderr_log=str(stderr_path),
                rss_kb=rss_kb,
            ))
    return rows


_HARU_QUALITY = {
    "thin": "В тексте только обрывок. Звук есть, фраза не сложилась.",
    "empty": "Букв в ответе нет. Звук есть, но это не реплика.",
    "mumble": "Текст не сложился в фразу: модель бормочет.",
}


def _sidecar_reference(wav: Path) -> str:
    source = wav.with_suffix(".txt")
    try:
        return source.read_text(encoding="utf-8").strip() if source.is_file() else ""
    except OSError:
        return ""


def _turn_reference(wav: Path) -> str:
    """Reference already stored for this turn. The sidecar wins, then prepared metadata."""
    sidecar = _sidecar_reference(wav)
    if sidecar:
        return sidecar
    meta = _ACTIVE_TURN_METADATA.get().get(wav.name, {})
    value = meta.get("reference_text") or ""
    return value.strip() if isinstance(value, str) else ""


def _preset_for(wav: Path, run: dict) -> str:
    """Пресет разговора. Чужой id оставляет пресет ячейки, иначе Деда Мороза."""
    known = preset_of(_turn_conversation(wav))
    if known:
        return known
    value = run.get("preset")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "ded-moroz"


def _turn_conversation(wav: Path) -> str:
    meta = _ACTIVE_TURN_METADATA.get().get(wav.name, {})
    named = str(meta.get("conversation_id") or "").strip()
    if named:
        return named
    return str(_ACTIVE_CONVERSATIONS.get().get(str(wav.resolve()), "") or "")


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
    timeout = 120.0
    rows: list[Row] = []
    dialogue: Dialogue | None = None
    current_preset = ""
    for wav in turns:
        preset = preset_of(_turn_conversation(wav)) or "ded-moroz"
        if dialogue is None or preset != current_preset:
            dialogue = Dialogue(
                system_file(preset).read_text(encoding="utf-8"),
                card["name"], card["facts"], card["gift"],
            )
            current_preset = preset
        metadata = _ACTIVE_TURN_METADATA.get().get(wav.name, {})
        sidecar = wav.with_suffix(".txt")
        user_text = str(metadata.get("reference_text") or "")
        if not user_text and sidecar.is_file():
            user_text = sidecar.read_text(encoding="utf-8").strip()
        if not user_text:
            _emit(rows, _row(
                profile_name, run["id"], wav.name, "unavailable",
                error=f"Нет эталонного текста для реплики {wav.name}",
                note=note, input_file=wav,
            ))
            continue
        dialogue.add_user(user_text)
        started = time.perf_counter()
        started_utc = _utc_now()
        try:
            raw = complete_chat(base, model, dialogue.messages(), key, timeout)
            spoken = _polish_spoken(raw, dialogue.messages())
            if not spoken:
                raise CallError("После правил устного ответа текст пустой")
            dialogue.add_assistant(spoken)
            _emit(rows, _row(
                profile_name, run["id"], wav.name, "ok",
                seconds=time.perf_counter() - started,
                user_text=user_text,
                answer_text=spoken,
                note=note, input_file=wav, started_utc=started_utc,
            ))
        except CallError as exc:
            dialogue.pop_last()
            _emit(rows, _row(
                profile_name, run["id"], wav.name, "error",
                seconds=time.perf_counter() - started,
                user_text=user_text,
                error=str(exc),
                note=note, input_file=wav, started_utc=started_utc,
                error_type="RequestError",
            ))
    return rows


def _number(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _qwen3_omni_batch(
    profile_name: str,
    run: dict,
    turns: list[Path],
    out_dir: Path,
    card_path: Path,
    model_dir: Path,
    timeout_per_turn: float,
    *,
    device: str = "cpu",
    gpu_gib: int = 16,
    cpu_gib: int = 80,
) -> list[Row]:
    """Load Qwen3-Omni once, then stream one independent result row per input."""
    batch_dir = out_dir / str(run["id"])
    batch_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio" / run["id"]
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = batch_dir / "turns.json"
    results_path = batch_dir / "adapter-results.jsonl"
    stdout_path = batch_dir / "adapter.stdout.jsonl"
    stderr_path = batch_dir / "adapter.stderr.txt"
    batch_started_utc = _utc_now()
    jobs = [
        {
            "input": str(wav.resolve()),
            "output": str((audio_dir / f"{wav.stem}.wav").resolve()),
            "text_output": str((audio_dir / f"{wav.stem}.txt").resolve()),
        }
        for wav in turns
    ]
    manifest_path.write_text(
        json.dumps(jobs, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    argv = [
        python_bin("BENCH_PYTHON_QWEN3_OMNI"),
        str(Path(__file__).resolve().parent / "adapters" / "qwen3_omni_cpu.py"),
        "--manifest", str(manifest_path),
        "--persona-json", str(card_path),
        "--model-dir", str(model_dir),
        "--results-jsonl", str(results_path),
    ]
    if device != "cpu":
        argv.extend([
            "--device", device,
            "--gpu-gib", str(gpu_gib),
            "--cpu-gib", str(cpu_gib),
        ])
    timeout = float(run.get("timeout_startup_s") or 7200) + len(turns) * timeout_per_turn
    rows: list[Row] = []
    processed: set[int] = set()
    note = (
        f"GPU load keeps {gpu_gib} GiB on the card and the rest of the weights in RAM. "
        "Each WAV is an independent dialogue."
        if device != "cpu" else
        "CPU model loads once per batch; each WAV is an independent dialogue."
    )

    def accept_record(line: str, rss_kb: int | None) -> None:
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            return
        if not isinstance(result, dict):
            return
        try:
            index = int(result.get("batch_index"))
        except (TypeError, ValueError):
            return
        if index < 1 or index > len(turns) or index in processed:
            return
        processed.add(index)
        wav = turns[index - 1]
        output = Path(jobs[index - 1]["output"])
        status = str(result.get("status") or "error")
        if status == "ok" and (not output.is_file() or output.stat().st_size <= 44):
            status = "error"
            result["error"] = "Adapter reported success but output WAV is missing or empty"
        inference_seconds = _number(result.get("inference_seconds"))
        load_seconds = _number(result.get("load_seconds")) if index == 1 else 0.0
        error = str(result.get("error") or "")
        spoken = str(result.get("text") or "").strip()
        text_output = Path(str(jobs[index - 1]["text_output"]))
        if not spoken and text_output.is_file():
            try:
                spoken = text_output.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                spoken = ""
        timing = (
            f"batch {result.get('batch_index')}/{result.get('batch_size')} "
            f"id={result.get('batch_id')} "
            f"load={result.get('load_seconds')} s "
            f"inference={result.get('inference_seconds')} s"
        )
        _emit(rows, _row(
            profile_name, run["id"], wav.name, status,
            seconds=inference_seconds,
            model_load_seconds=load_seconds,
            inference_seconds=inference_seconds,
            answer_text=spoken,
            audio=str(output) if status == "ok" else "",
            error=error,
            error_type="InferenceError" if status != "ok" else "",
            note=note,
            timing=timing,
            rss_kb=rss_kb,
            input_file=wav,
            exit_code=0 if status == "ok" else 1,
            stdout_log=str(stdout_path),
            stderr_log=str(stderr_path),
            stderr_tail="" if status == "ok" else _file_tail(stderr_path),
        ))

    process_code, _, _, batch_seconds, final_rss_kb = _run_process(
        argv,
        timeout,
        stdout_log=stdout_path,
        stderr_log=stderr_path,
        on_stdout_line=accept_record,
    )
    if results_path.is_file():
        try:
            for line in results_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    accept_record(line, final_rss_kb)
        except (OSError, UnicodeError):
            pass
    try:
        stderr_tail = _stderr_tail(stderr_path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        stderr_tail = ""
    for index, wav in enumerate(turns, start=1):
        if index in processed:
            continue
        text_output = Path(str(jobs[index - 1]["text_output"]))
        recovered = ""
        if text_output.is_file():
            try:
                recovered = text_output.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                recovered = ""
        _emit(rows, _row(
            profile_name, run["id"], wav.name, "error",
            input_file=wav,
            answer_text=recovered,
            error=(
                f"Qwen3-Omni adapter exited with code {process_code} before turn {index}; "
                f"inspect {stderr_path}"
            ),
            error_type="TimeoutError" if process_code == 124 else "AdapterProcessError",
            note=note,
            timing=f"batch wall {batch_seconds:.2f} s",
            stderr_log=str(stderr_path),
            stdout_log=str(stdout_path),
            stderr_tail=stderr_tail,
            exit_code=process_code,
        ))
    metrics_path = batch_dir / "batch-metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "run": run["id"],
                "started_utc": batch_started_utc,
                "finished_utc": _utc_now(),
                "batch_seconds": batch_seconds,
                "peak_process_rss_kb": final_rss_kb,
                "process_exit_code": process_code,
                "turn_count": len(turns),
                "row_statuses": [row.status for row in rows],
                "adapter_results": str(results_path),
                "stdout_log": str(stdout_path),
                "stderr_log": str(stderr_path),
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    return rows


def _preflight_skip(profile_name: str, run: dict, turns: list[Path], reason: str, note: str) -> list[Row]:
    """Ресурсы или лицензия не пускают модель. Это не дырка установки."""
    return [
        _row(
            profile_name, run["id"], wav.name, "skipped",
            error=reason, note=note, input_file=wav, error_type="ResourcePreflight",
        )
        for wav in turns
    ]


def _torch_device(profile: dict) -> str:
    """PyTorch берёт cuda или cpu. speech.cpp на Linux берёт gpu или cpu."""
    named = str(profile.get("torch_device") or "").strip()
    if named:
        return named
    speech = str(profile.get("speech_device") or "cpu")
    return "cpu" if speech == "cpu" else "cuda"


def run_cell(profile_name: str, profile: dict, run: dict, card: dict, turns: list[Path], out_dir: Path) -> list[Row]:
    """Одна технология на все реплики. Чужой вид не подменяется каскадом."""
    kind = run["kind"]
    device = str(profile.get("speech_device") or "cpu")
    torch_device = _torch_device(profile)
    timeout = float(run.get("timeout_s") or profile.get("timeout_s") or 600)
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
        note = "Один разговор на беседу: реплика ребёнка, затем тишина, пока Haru не договорит, и только потом следующая реплика."
        if not speech.is_file():
            return [_row(profile_name, run["id"], "-", "unavailable", error=f"Нет бинарника speech: {speech}", note=note)]
        model = str(run["model"])
        max_seconds = max(int(run.get("max_seconds") or 120), 600)
        return _haru_rows(
            profile_name, run, card, turns, out_dir, str(speech), model, device, max_seconds, note,
        )
    if kind == "personaplex":
        note = "PersonaPlex говорит по-английски. Русский промпт проверяет модель, а не обещает русский ответ. Весь WAV считается речью ребёнка."
        skip = os.environ.get("BENCH_PERSONAPLEX_SKIP_REASON", "").strip()
        if skip:
            return _preflight_skip(profile_name, run, turns, skip, note)
        python = python_bin("BENCH_PYTHON_PERSONAPLEX")
        missing = None if _interp_has(python, "moshi.offline") else "Нет модуля moshi.offline. Это пакет NVIDIA PersonaPlex, не сервер Kyutai."
        return _command_rows(
            profile_name, run, turns, out_dir,
            lambda wav, out, history=None: personaplex_argv(
                wav, out, out.with_suffix(".json"), card, torch_device,
                history=history, preset=_preset_for(wav, run),
            ),
            timeout, note, missing,
        )
    if kind == "moshi":
        note = "Kyutai Moshi говорит по-английски. README описывает живой сервер; файл гоняет moshi.run_inference с batch-size 1."
        skip = os.environ.get("BENCH_MOSHI_SKIP_REASON", "").strip()
        if skip:
            return _preflight_skip(profile_name, run, turns, skip, note)
        python = python_bin("BENCH_PYTHON_MOSHI")
        missing = None if _interp_has(python, "moshi.run_inference") else "Нет модуля moshi.run_inference. Пакет Kyutai и PersonaPlex оба называются moshi, их не ставят в одно окружение."
        return _command_rows(
            profile_name, run, turns, out_dir,
            lambda wav, out, history=None: moshi_argv(wav, out, torch_device),
            timeout, note, missing,
        )
    if kind == "qwen-omni":
        note = "Qwen2.5-Omni-3B. 7B BF16 в README занимает больше 31 ГБ и на 24 ГБ не ставится. Другая квантизация сама не подставляется."
        skip = os.environ.get("BENCH_QWEN25_OMNI_SKIP_REASON", "").strip()
        if skip:
            return _preflight_skip(profile_name, run, turns, skip, note)
        return _command_rows(
            profile_name, run, turns, out_dir,
            lambda wav, out, history=None: qwen_argv(
                wav, out, card, history=history, preset=_preset_for(wav, run),
            ),
            timeout, note, None,
        )
    if kind in {"qwen3-omni-cpu", "qwen3-omni-gpu"}:
        skip_reason = os.environ.get("BENCH_QWEN3_OMNI_SKIP_REASON", "").strip()
        on_gpu = kind == "qwen3-omni-gpu"
        gpu_gib = int(run.get("gpu_gib") or 16)
        note = (
            f"Qwen3-Omni loads once per batch. Each WAV is an independent dialogue. "
            f"{gpu_gib} GiB stay on the GPU and the remaining layers stay in RAM."
            if on_gpu else
            "Qwen3-Omni is loaded once per batch; every WAV is an independent dialogue. "
            "The CPU run starts only after resource preflight."
        )
        if skip_reason:
            return [
                _row(
                    profile_name, run["id"], wav.name, "skipped",
                    error=skip_reason, note=note, input_file=wav,
                    error_type="ResourcePreflight",
                )
                for wav in turns
            ]
        model_dir = Path(os.environ.get("BENCH_QWEN3_OMNI_MODEL_DIR", "").strip())
        card_path = Path(os.environ.get("BENCH_CARD_PATH", "").strip())
        python = python_bin("BENCH_PYTHON_QWEN3_OMNI")
        missing: str | None = None
        if not model_dir.is_dir():
            missing = f"Нет локальных весов Qwen3-Omni: {model_dir}"
        elif not card_path.is_file():
            missing = "Не задан путь к JSON-анкете BENCH_CARD_PATH"
        elif not _interp_has(python, "transformers") or not _interp_has(python, "qwen_omni_utils"):
            missing = f"В окружении {python} нет зависимостей Qwen3-Omni"
        if missing:
            return [
                _row(
                    profile_name, run["id"], wav.name, "unavailable",
                    error=missing, note=note, input_file=wav,
                )
                for wav in turns
            ]
        return _qwen3_omni_batch(
            profile_name,
            run,
            turns,
            out_dir,
            card_path,
            model_dir,
            float(run.get("timeout_per_turn_s") or timeout),
            device="cuda" if on_gpu else "cpu",
            gpu_gib=gpu_gib,
            cpu_gib=int(run.get("cpu_gib") or 80),
        )
    if kind == "freeze":
        note = "Freeze-Omni отвечает на один WAV. Официальный скрипт вызывает CUDA. Русский в README не заявлен."
        skip = os.environ.get("BENCH_FREEZE_SKIP_REASON", "").strip()
        if skip:
            return _preflight_skip(profile_name, run, turns, skip, note)
        root = Path(os.environ.get("BENCH_FREEZE_ROOT", "").strip() or "")
        if not root.is_dir():
            return [_row(
                profile_name, run["id"], "-", "unavailable",
                error="Нет BENCH_FREEZE_ROOT с клоном VITA-MLLM/Freeze-Omni",
                note=note,
            )]
        script = root / "bin" / "inference.py"
        if not script.is_file():
            return [_row(profile_name, run["id"], "-", "error", error=f"В клоне нет {script}", note=note)]
        previous_path = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(root) if not previous_path else str(root) + os.pathsep + previous_path
        try:
            return _command_rows(
                profile_name, run, turns, out_dir,
                lambda wav, out, history=None: freeze_argv(root, wav, out),
                timeout, note, None,
            )
        finally:
            if previous_path is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = previous_path
    return [_row(profile_name, run["id"], "-", "error", error=f"Вид {kind} не подключен")]


def _write_progress(out_dir: Path, row: Row) -> None:
    """Одна строка в stderr и в progress.log, чтобы по SSH было видно эталон и ответ."""
    answer = " ".join((row.answer_text or "").split())
    reference = " ".join((row.reference_text or row.source_reference_text or "").split())
    heard = " ".join((row.user_text or "").split())
    error = " ".join((row.error or "").split())
    seconds = "" if row.seconds is None else f"{row.seconds:.2f}"
    rtfx = "" if row.rtfx is None else f"{row.rtfx:.3f}"
    line = (
        f"{_utc_now()} {row.run}/{row.turn} {row.status} "
        f"seconds={seconds} rtfx={rtfx} "
        f"эталон={reference[:160]} услышано={heard[:160]} ответ={answer[:200]}"
    )
    if error and row.status != "ok":
        line += f" ошибка={error[:200]}"
    print(line, file=sys.stderr)
    try:
        with (out_dir / "progress.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError as exc:
        print(f"bench: progress.log: {exc}", file=sys.stderr)


def execute(
    profile_name: str,
    turns_dir: Path,
    card_path: Path,
    out_dir: Path,
    allow_missing: bool,
    on_cell: Callable[[Row], None] | None = None,
    *,
    run_ids: tuple[str, ...] | None = None,
    prepared_inputs: Any | None = None,
    prepare_models: bool = False,
) -> int:
    """Пишет каждую завершённую реплику в JSONL и обновляет таблицы.

    run_ids задаёт порядок статьи. Id, которого нет в профиле, пропускается.
    Прогон профиля, не названный в run_ids, идёт после названных.
    prepare_models качает speech-to-speech перед ячейкой и после неё помечает веса съёмными.
    """
    catalog = load_catalog()
    selected = order_runs(runs_for(catalog, profile_name), run_ids)
    profile = catalog["profiles"][profile_name]
    card = load_card(card_path)
    if prepared_inputs is None:
        turns = list_turns(turns_dir)
        metadata_by_name: dict[str, dict[str, Any]] = {}
        conversations: dict[str, str] = {}
    else:
        turns = [Path(turn.output_path) for turn in prepared_inputs.turns]
        metadata_by_name = {
            path.name: {
                "conversation_id": turn.conversation_id,
                "turn_id": turn.turn_id,
                "source_path": str(turn.source_path),
                "reference_text": turn.reference_text or "",
                "source_reference_text": turn.source_reference_text or "",
                "source_sha256": turn.source_sha256,
                "source_size_bytes": turn.source_size_bytes,
                "original_format": turn.original_format,
                "original_codec": turn.original_codec,
                "original_sample_rate_hz": turn.original_sample_rate_hz,
                "original_channels": turn.original_channels,
                "original_channel_layout": turn.original_channel_layout,
                "original_bits_per_sample": turn.original_bits_per_sample,
                "original_duration_s": turn.original_duration_s,
                "duration_s": turn.duration_s,
                "normalized_path": str(turn.normalized_path),
                "normalized_sha256": turn.normalized_sha256,
                "offset_start_s": turn.offset_start_s,
                "offset_end_s": turn.offset_end_s,
                "segment_index": turn.segment_index,
            }
            for turn in prepared_inputs.turns
            for path in (Path(turn.output_path),)
        }
        conversations = {
            str(Path(turn.output_path).resolve()): turn.conversation_id
            for turn in prepared_inputs.turns
        }
        if not turns:
            raise BenchError("После подготовки входа не осталось аудио-реплик")
    out_dir.mkdir(parents=True, exist_ok=True)
    journal = Journal(out_dir)
    previous_rows = journal.load_existing()
    current_rows: list[Row] = []
    recorded: set[int] = set()
    execution_id = os.environ.get("BENCH_RUN_ID", "")

    def persist(row: Row) -> None:
        identity = id(row)
        if identity in recorded:
            return
        recorded.add(identity)
        meta = metadata_by_name.get(Path(row.turn).name)
        if meta is not None:
            row.conversation_id = str(meta["conversation_id"])
            row.turn = str(meta["turn_id"])
            row.reference_text = str(meta["reference_text"])
            row.source_reference_text = str(meta["source_reference_text"])
            row.input_path = str(meta["source_path"])
            row.input_sha256 = str(meta["source_sha256"])
            row.input_size_bytes = int(meta["source_size_bytes"])
            row.input_format = str(meta["original_format"])
            row.input_codec = str(meta["original_codec"])
            row.input_sample_rate_hz = int(meta["original_sample_rate_hz"])
            row.input_channels = int(meta["original_channels"])
            row.input_channel_layout = str(meta["original_channel_layout"])
            row.input_bits_per_sample = meta["original_bits_per_sample"]
            row.normalized_path = str(meta["normalized_path"])
            row.normalized_sha256 = str(meta["normalized_sha256"])
            row.input_seconds = float(meta["duration_s"])
            row.source_seconds = float(meta["original_duration_s"])
            row.input_offset_start_s = float(meta["offset_start_s"])
            row.input_offset_end_s = float(meta["offset_end_s"])
            row.segment_index = meta["segment_index"]
        row.run_id = row.run_id or execution_id
        if row.output_seconds is None and row.audio:
            output_path = Path(row.audio)
            row.output_seconds = _wav_seconds(output_path)
            if output_path.is_file():
                row.output_sha256 = _sha256_file(output_path)
                try:
                    row.output_size_bytes = output_path.stat().st_size
                except OSError:
                    row.output_size_bytes = None
        if row.rtfx is None and row.input_seconds is not None and row.seconds and row.seconds > 0:
            row.rtfx = row.input_seconds / row.seconds
        _write_progress(out_dir, row)
        journal.append(row)
        journal.finalize()
        current_rows.append(row)
        if on_cell is not None:
            try:
                on_cell(row)
            except Exception as exc:
                with (out_dir / "callback-errors.log").open("a", encoding="utf-8") as handle:
                    handle.write(f"{_utc_now()} {type(exc).__name__}: {exc}\n")

    row_token = _ACTIVE_ROW_SINK.set(persist)
    metadata_token = _ACTIVE_TURN_METADATA.set(metadata_by_name)
    conversation_token = _ACTIVE_CONVERSATIONS.set(conversations)
    previous_card_path = os.environ.get("BENCH_CARD_PATH")
    os.environ["BENCH_CARD_PATH"] = str(card_path.resolve())
    if prepare_models:
        from bench.disk_reclaim import mark_finished, reset
        from bench.s2s_prepare import ensure_run

        reset()
    try:
        for run in selected:
            try:
                try:
                    if str(run.get("kind")) == "cascade":
                        from bench.cpu_prepare import ensure_servers

                        ensure_servers()
                    if prepare_models:
                        ensure_run(run)
                    produced = run_cell(profile_name, profile, run, card, turns, out_dir)
                except JournalError:
                    raise
                except Exception as exc:
                    produced = [_row(
                        profile_name, run["id"], "-", "error",
                        error=f"{type(exc).__name__}: {exc}",
                        error_type=type(exc).__name__,
                        note="Необработанная ошибка изолирована в этой ячейке.",
                    )]
                for row in produced:
                    persist(row)
            finally:
                if prepare_models:
                    mark_finished(str(run.get("id") or ""))
        journal.finalize()
    finally:
        _ACTIVE_ROW_SINK.reset(row_token)
        _ACTIVE_TURN_METADATA.reset(metadata_token)
        _ACTIVE_CONVERSATIONS.reset(conversation_token)
        if previous_card_path is None:
            os.environ.pop("BENCH_CARD_PATH", None)
        else:
            os.environ["BENCH_CARD_PATH"] = previous_card_path
    all_rows = previous_rows + current_rows
    return exit_code(all_rows, allow_missing)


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

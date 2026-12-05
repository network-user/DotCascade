"""Build and start the CPU stack for the article benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from bench.catalog import load_catalog
from bench.measure import host_facts, vmhwm_kb

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS = REPO_ROOT / "models"
THIRD_PARTY = REPO_ROOT / "out" / "bench" / "third_party"
VENVS = REPO_ROOT / "out" / "bench" / "venvs"
LOG_DIR = REPO_ROOT / "out" / "bench" / "logs"
LLAMA_COMMIT = "483cab3dd913fffcce1ce86edeb3617a7672936f"
LLAMA_URL = "https://github.com/ggml-org/llama.cpp"
QWEN_GGUF_REVISION = "a9a60d009fa7ff9606305047c2bf77ac25dbec49"
QWEN_GGUF_URL = (
    "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/"
    f"{QWEN_GGUF_REVISION}/Qwen3-4B-Q4_K_M.gguf"
)
QWEN_GGUF_BYTES = 2497280256
QWEN_GGUF_SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
# Hugging Face model API sha for Qwen/Qwen3-8B-GGUF, read 2026-12-05.
QWEN_8B_REVISION = "7c41481f57cb95916b40956ab2f0b139b296d974"
QWEN_8B_BYTES = 5027783488
QWEN_8B_SHA256 = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
QWEN_14B_REVISION = "530227a7d994db8eca5ab5ced2fb692b614357fd"
QWEN_14B_BYTES = 9001752960
QWEN_14B_SHA256 = "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0"
_GIB = 1024 ** 3
SPEECH_PULL = (
    "haru-4b",
    "haru-4b:q8_0",
    "haru-4b:q4_k",
    "qwen3-tts-1.7b:q6_k",
    "qwen3-asr-0.6b",
    "silero-vad",
)
SPEECH_PULL_GPU = (
    "haru-4b:q8_0",
    "haru-4b:q6_k",
    "haru-4b:q5_k",
    "haru-4b:q4_k",
    "qwen3-tts-1.7b:q6_k",
    "qwen3-asr-0.6b",
    "silero-vad",
)
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
TORCH_CU128_INDEX = "https://download.pytorch.org/whl/cu128"
# Torch 2.8.0 CPU wheels stop at CPython 3.13. Ubuntu 26.04 ships 3.14, and pip
# on that interpreter only offers 2.9.0+cpu and newer. 2.9.0 still installs on
# 3.10 through 3.13, so Ubuntu 22.04 and 24.04 keep the same pin.
TORCH_VERSION = "2.9.0"
TORCHAUDIO_VERSION = "2.9.0"
# transformers 5.2.0 requires tokenizers<=0.23.0, and those wheels stop before
# CPython 3.14. 5.16.0 accepts tokenizers 0.23.3, which publishes a 3.14 wheel,
# and still provides Qwen2.5-Omni and Qwen3-Omni.
TRANSFORMERS_VERSION = "5.16.0"
HUB_FOR_TRANSFORMERS = "1.5.0"
# GigaAM 1.0.0 pins onnx==1.19.* and onnxruntime==1.23.*. Neither publishes a
# CPython 3.14 wheel. The article loads the torch checkpoints, so those two
# packages are not installed into the cascade venv.
_GIGAAM_RUNTIME = (
    "hydra-core==1.3.*",
    "numpy==2.*",
    "omegaconf==2.3.*",
    "soundfile==0.13.1",
    "sentencepiece==0.2.1",
    "tqdm",
)
_OMNI_VENV_MARKER = {
    "pip": "25.2",
    "torch": TORCH_VERSION,
    "transformers": TRANSFORMERS_VERSION,
    "qwen-omni-utils": "0.0.9",
    "accelerate": "1.10.1",
    "soundfile": "0.13.1",
    "huggingface_hub": HUB_FOR_TRANSFORMERS,
    "torch_index": TORCH_CPU_INDEX,
}


class PrepareError(RuntimeError):
    """Стек нельзя поднимать: порт занят или это не Linux."""


class _Skip(RuntimeError):
    """Модель не стартует. Остальные ячейки идут, код выхода из-за неё не меняется."""


class Stack:
    """Процессы, которые поднял этот прогон. Чужие процессы не трогает."""

    def __init__(self) -> None:
        self._procs: list[tuple[str, subprocess.Popen[bytes]]] = []
        self._logs: list[object] = []
        self.endpoints: dict[str, str] = {}
        # (board, speech, llama, page_python, notes). На Vulkan заполняется,
        # пока серверы нельзя сажать на карту рядом с Haru и Qwen3-Omni.
        # Порты выбираются в момент старта: заранее занятый ephemeral-порт за часы загрузок успевает уйти.
        self.pending: tuple[object, Path | None, Path | None, Path | None, list[str]] | None = None
        # CPU-статья ставит это, когда серверы надо поднять после записи drama-3.
        # На Vulkan флаг остаётся ложным: серверы ждут первый каскад.
        self.launch_after_sources = False

    def spawn(
        self,
        name: str,
        argv: list[str],
        log_name: str,
        cwd: Path,
        env: dict[str, str],
    ) -> subprocess.Popen[bytes]:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        handle = (LOG_DIR / log_name).open("ab")
        self._logs.append(handle)
        proc = subprocess.Popen(argv, cwd=str(cwd), env=env, stdout=handle, stderr=subprocess.STDOUT)
        self._procs.append((name, proc))
        return proc

    def snapshot(self) -> list[dict[str, object]]:
        """Пик памяти серверов до остановки. После terminate /proc уже не прочитать."""
        rows: list[dict[str, object]] = []
        for name, proc in self._procs:
            rows.append({
                "name": name,
                "pid": proc.pid,
                "alive": proc.poll() is None,
                "rss_kb": vmhwm_kb(proc.pid),
            })
        return rows

    def close(self) -> None:
        for _, proc in self._procs:
            _stop_process(proc)
        for handle in self._logs:
            handle.close()
        self._procs.clear()
        self._logs.clear()
        self.pending = None
        global _ACTIVE_STACK
        if _ACTIVE_STACK is self:
            _ACTIVE_STACK = None


def prepare(board, log_dir: Path | None = None, *, start_servers: bool = True) -> Stack:
    """Собирает бинарники, качает общие веса и поднимает серверы.

    start_servers=False на CPU не сажает llama и speech в память: Drama 3 Q8
    грузится раньше, пока свободно около 60 ГБ. Вызов ensure_servers поднимает их после.

    Тяжёлые speech-to-speech качаются перед своей ячейкой. Ошибка одной общей модели не обрывает остальные.
    """
    global LOG_DIR
    accel = _accel()
    if os.name != "posix":
        raise PrepareError("Сборка прогона рассчитана на Linux. На Windows стек поднимает scripts/run.ps1.")
    if log_dir is not None:
        LOG_DIR = Path(log_dir)
    for key in (
        "BENCH_QWEN3_OMNI_SKIP_REASON",
        "BENCH_QWEN3_OMNI_MODEL_DIR",
        "BENCH_PYTHON_QWEN3_OMNI",
        "BENCH_PERSONAPLEX_SKIP_REASON",
        "BENCH_MOSHI_SKIP_REASON",
        "BENCH_QWEN25_OMNI_SKIP_REASON",
        "BENCH_FREEZE_SKIP_REASON",
    ):
        os.environ.pop(key, None)
    # The loaded id is published only once llama-server is actually started.
    os.environ.pop("DOTCASCADE_TEXT_MODEL", None)
    MODELS.mkdir(parents=True, exist_ok=True)
    os.environ["SPEECH_MODEL_DIR"] = str(MODELS)
    stack = Stack()
    notes: list[str] = []
    _step(board, "ggml", lambda: _ensure_ggml(), notes)
    speech = _step(board, "speech-build", _ensure_speech, notes)
    if speech is not None:
        os.environ["BENCH_SPEECH"] = str(speech)
        _step(board, "speech-pull", lambda: _speech_pull(speech), notes)
    _step(board, "qwen-gguf", _ensure_qwen_gguf, notes)
    _step(board, "silero", _ensure_silero, notes)
    page_python = _step(board, "cascade-venv", _ensure_cascade_venv, notes)
    if page_python is not None:
        _step(board, "gigaam", lambda: _preload_gigaam(page_python), notes)
    llama = _step(board, "llama-build", _ensure_llama, notes)
    # На 24 ГБ llama и speech serve не сидят рядом с Haru Q8 и Qwen3-Omni.
    # Каскад в статье последний, поэтому на Vulkan серверы ждут его.
    # На CPU их так же откладывает штатный прогон: сначала реплики всех разговоров.
    global _ACTIVE_STACK
    if accel == "vulkan" or not start_servers:
        stack.pending = (board, speech, llama, page_python, notes)
        stack.launch_after_sources = accel != "vulkan" and not start_servers
        if accel == "vulkan":
            board.update(
                "servers",
                "pending",
                "llama, speech и страница стартуют перед первым каскадом",
            )
            print("cpu-prepare: GPU servers wait until the first cascade", file=sys.stderr)
        else:
            board.update(
                "servers",
                "pending",
                "серверы после наборов реплик, пока Drama 3 Q8 занимает память",
            )
            print("cpu-prepare: CPU servers wait until both source sets are written", file=sys.stderr)
    else:
        _launch_servers(board, stack, speech, llama, page_python, notes)
    _ACTIVE_STACK = stack
    # Диск смотрится перед ячейкой: к тому моменту отработавший Haru уже можно снять.
    qwen_id = _article_omni_id()
    qwen_spec = _qwen3_omni_spec(qwen_id)
    qwen_skip = _qwen3_omni_preflight(qwen_spec, check_disk=False)
    if qwen_skip:
        os.environ["BENCH_QWEN3_OMNI_SKIP_REASON"] = qwen_skip
        board.update(qwen_id, "skipped", qwen_skip)
        print(f"cpu-prepare: {qwen_id} skipped: {qwen_skip}", file=sys.stderr)
    else:
        os.environ.pop("BENCH_QWEN3_OMNI_SKIP_REASON", None)
        board.update(
            qwen_id,
            "pending",
            "скачивание перед ячейкой, если после отработавших моделей хватит диска",
        )
    if accel == "vulkan":
        os.environ["BENCH_TORCH_INDEX"] = TORCH_CU128_INDEX
    else:
        os.environ.pop("BENCH_TORCH_INDEX", None)
    if notes:
        board.update("prepare", "partial", "; ".join(notes)[:500])
    else:
        board.update("prepare", "ok")
    return stack


_ACTIVE_STACK: Stack | None = None


def ensure_servers() -> None:
    """Поднимает llama, speech и страницу, если GPU-прогон отложил их до каскада."""
    stack = _ACTIVE_STACK
    if stack is None or stack.pending is None:
        return
    board, speech, llama, page_python, notes = stack.pending
    stack.pending = None
    print("cpu-prepare: servers before cascade", file=sys.stderr)
    _launch_servers(board, stack, speech, llama, page_python, notes)


def _launch_servers(
    board,
    stack: Stack,
    speech: Path | None,
    llama: Path | None,
    page_python: Path | None,
    notes: list[str],
) -> None:
    """Поднимает серверы на свежих портах. Занятый порт пробует ещё два раза."""
    if llama is None and speech is None and page_python is None:
        return
    for attempt in range(1, 4):
        _stop_spawned(stack)
        _reset_server_logs()
        ports = _available_ports(("speech", "llama", "page"))
        stack.endpoints = {
            "speech": f"http://127.0.0.1:{ports['speech']}",
            "llama": f"http://127.0.0.1:{ports['llama']}/v1",
            "page": f"http://127.0.0.1:{ports['page']}",
        }
        os.environ["BENCH_PAGE_URL"] = stack.endpoints["page"]
        if llama is not None:
            _start_llama(board, stack, llama, ports["llama"], notes)
        if speech is not None:
            _start_speech(board, stack, speech, ports["speech"], notes)
        if page_python is not None:
            _start_page(board, stack, page_python, ports, notes)
        if not _address_in_use("llama") and not _address_in_use("speech") and not _address_in_use("page"):
            return
        print(f"cpu-prepare: port already in use, attempt {attempt}", file=sys.stderr)
    notes.append("servers: порт занят после трёх попыток")
    board.update("servers", "error", notes[-1])


def _step(board, stage: str, action, notes: list[str]):
    board.update(stage, "running")
    print(f"cpu-prepare: {stage}", file=sys.stderr)
    try:
        result = action()
    except Exception as exc:
        detail = _clip(str(exc))
        board.update(stage, "error", detail)
        notes.append(f"{stage}: {detail}")
        print(f"cpu-prepare: {stage}: {detail}", file=sys.stderr)
        return None
    board.update(stage, "ok")
    return result


def _stop_spawned(stack: Stack) -> None:
    """Останавливает процессы этой попытки. Глобальный стек не сбрасывает: его ещё поднимут заново."""
    for _, proc in list(stack._procs):
        _stop_process(proc)
    for handle in stack._logs:
        handle.close()
    stack._procs.clear()
    stack._logs.clear()


def _reset_server_logs() -> None:
    """Новая попытка смотрит только свой лог, иначе старое «address already in use» повторяет перезапуск."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("llama.log", "speech.log", "page.log"):
        path = LOG_DIR / name
        try:
            path.write_bytes(b"")
        except OSError:
            pass


def _address_in_use(name: str) -> bool:
    log = LOG_DIR / f"{name}.log"
    try:
        text = log.read_text(encoding="utf-8", errors="replace")[-4000:].lower()
    except OSError:
        return False
    return "address already in use" in text or "eaddrinuse" in text


def _stop_process(proc: subprocess.Popen[bytes]) -> None:
    """Останавливает дочерний процесс и дожидается его, чтобы не оставить зомби."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=8)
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


def _available_ports(names: tuple[str, ...]) -> dict[str, int]:
    sockets: list[socket.socket] = []
    ports: dict[str, int] = {}
    try:
        for name in names:
            probe = socket.socket()
            probe.bind(("127.0.0.1", 0))
            sockets.append(probe)
            ports[name] = int(probe.getsockname()[1])
    finally:
        for probe in sockets:
            probe.close()
    return ports


def _accel() -> str:
    """cpu оставляет прежнюю сборку. vulkan включает карту и у speech, и у llama.cpp."""
    value = os.environ.get("BENCH_ACCEL", "cpu").strip() or "cpu"
    if value not in {"cpu", "vulkan"}:
        raise PrepareError(f"BENCH_ACCEL={value} не поддержан. Нужен cpu или vulkan.")
    return value


def _article_omni_id() -> str:
    return "qwen3-omni-gpu" if _accel() == "vulkan" else "qwen3-omni-cpu"


def ggml_flags(accel: str) -> list[str]:
    """Флаги ggml. CUDA у speech.cpp не проверяется, на Linux карта идёт через Vulkan."""
    if accel not in {"cpu", "vulkan"}:
        raise PrepareError(f"Неизвестный ускоритель {accel}")
    vulkan = "ON" if accel == "vulkan" else "OFF"
    return [
        f"-DGGML_VULKAN={vulkan}",
        "-DGGML_CUDA=OFF",
        "-DGGML_METAL=OFF",
        "-DGGML_OPENMP=OFF",
        "-DGGML_NATIVE=ON",
    ]


def _ensure_ggml() -> None:
    marker = REPO_ROOT / "ggml" / "CMakeLists.txt"
    if marker.is_file():
        return
    _check(["git", "-C", str(REPO_ROOT), "submodule", "update", "--init", "ggml"], timeout=1800)
    if not marker.is_file():
        raise PrepareError("После submodule update нет ggml/CMakeLists.txt")


def _ensure_speech() -> Path:
    build = REPO_ROOT / ("build-vulkan" if _accel() == "vulkan" else "build")
    found = _find_built(build, "speech")
    if found is not None:
        return found
    _ensure_ggml()
    jobs = str(os.cpu_count() or 2)
    _check([
        "cmake", "-S", str(REPO_ROOT), "-B", str(build),
        *ggml_flags(_accel()),
    ], timeout=600)
    _check(["cmake", "--build", str(build), "--target", "speech-cli", "--parallel", jobs], timeout=7200)
    found = _find_built(build, "speech")
    if found is None:
        raise PrepareError("Сборка speech-cli не положила бинарник speech")
    return found


def _speech_pull(speech: Path) -> None:
    env = os.environ.copy()
    env["SPEECH_MODEL_DIR"] = str(MODELS)
    names = SPEECH_PULL_GPU if _accel() == "vulkan" else SPEECH_PULL
    _check([str(speech), "pull", *names], timeout=7200, env=env)


def _qwen_pin(
    model_id: str,
    label: str,
    filename: str,
    repo: str,
    revision: str,
    size: int,
    digest: str,
    context: int,
    url: str,
) -> dict[str, object]:
    return {
        "id": model_id,
        "label": label,
        "filename": filename,
        "repo": repo,
        "revision": revision,
        "bytes": size,
        "sha256": digest,
        "context": context,
        "url": url,
    }


def qwen_choice(mem_total: int | None) -> dict[str, object]:
    """Pick the CPU article GGUF from host MemTotal in bytes.

    40 GiB and above loads 14B, 16 GiB loads 8B, and a smaller host stays on 4B.
    The context is one llama-server slot: 8192, or 4096 on the small host.
    """
    total = 0 if mem_total is None else mem_total
    if total >= 40 * _GIB:
        return _qwen_pin(
            "qwen3-14b",
            "Qwen3-14B",
            "Qwen3-14B-Q4_K_M.gguf",
            "Qwen/Qwen3-14B-GGUF",
            QWEN_14B_REVISION,
            QWEN_14B_BYTES,
            QWEN_14B_SHA256,
            8192,
            "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/"
            f"{QWEN_14B_REVISION}/Qwen3-14B-Q4_K_M.gguf",
        )
    if total >= 16 * _GIB:
        return _qwen_pin(
            "qwen3-8b",
            "Qwen3-8B",
            "Qwen3-8B-Q4_K_M.gguf",
            "Qwen/Qwen3-8B-GGUF",
            QWEN_8B_REVISION,
            QWEN_8B_BYTES,
            QWEN_8B_SHA256,
            8192,
            "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/"
            f"{QWEN_8B_REVISION}/Qwen3-8B-Q4_K_M.gguf",
        )
    return _qwen_pin(
        "qwen3-4b",
        "Qwen3-4B",
        "Qwen3-4B-Q4_K_M.gguf",
        "Qwen/Qwen3-4B-GGUF",
        QWEN_GGUF_REVISION,
        QWEN_GGUF_BYTES,
        QWEN_GGUF_SHA256,
        4096,
        QWEN_GGUF_URL,
    )


def _mem_total_bytes() -> int | None:
    """Bytes of MemTotal, the host.json field mem_total_kb. Available RAM is not the limit."""
    total_kb = host_facts().get("mem_total_kb")
    if isinstance(total_kb, int) and total_kb > 0:
        return total_kb * 1024
    return None


def _article_qwen_spec() -> dict[str, object]:
    """CPU uses MemTotal. Vulkan keeps the 4B file and the context it already used."""
    if _accel() == "vulkan":
        spec = qwen_choice(0)
        spec["context"] = 2048
        return spec
    return qwen_choice(_mem_total_bytes())


def _ensure_qwen_gguf() -> Path:
    return _ensure_pinned_gguf(_article_qwen_spec())


def _ensure_pinned_gguf(spec: dict[str, object]) -> Path:
    """Download one pinned GGUF. A file that is already there with another size or hash stays."""
    filename = str(spec["filename"])
    label = str(spec["label"])
    dest = MODELS / filename
    expected = int(spec["bytes"])
    digest = str(spec["sha256"])
    url = str(spec["url"])
    if dest.is_file():
        if dest.stat().st_size != expected:
            raise PrepareError(
                f"{label} artifact already exists with an unexpected size at {dest}; "
                "it was preserved and must be inspected manually"
            )
        if _sha256_file(dest) != digest:
            raise PrepareError(
                f"{label} artifact already exists with an unexpected SHA-256 at {dest}; "
                "it was preserved and must be inspected manually"
            )
        return dest
    if dest.exists():
        raise PrepareError(
            f"{label} artifact already exists with an unexpected size at {dest}; "
            "it was preserved and must be inspected manually"
        )
    part = dest.with_name(dest.name + ".part")
    MODELS.mkdir(parents=True, exist_ok=True)
    hash_retry = False
    while True:
        _download_until(url, part, expected, time.monotonic() + 6 * 60 * 60)
        if _sha256_file(part) == digest:
            part.replace(dest)
            return dest
        part.unlink(missing_ok=True)
        if hash_retry:
            raise PrepareError(f"{label} download at {part} has an unexpected SHA-256")
        hash_retry = True
        print(f"cpu-prepare: {label} SHA-256 did not match, downloading again", file=sys.stderr)


def _download_until(url: str, part: Path, expected: int, deadline: float, attempts: int = 8) -> None:
    """Качает url в стабильный part. Обрыв сокета оставляет уже скачанные байты и продолжает с Range."""
    for attempt in range(1, attempts + 1):
        if time.monotonic() > deadline:
            raise PrepareError(f"Download exceeded the time limit: {part}")
        if part.is_file() and part.stat().st_size > expected:
            part.unlink()
        if part.is_file() and part.stat().st_size == expected:
            return
        try:
            _stream_once(url, part, expected, deadline)
        except PrepareError:
            raise
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code == 416 and part.is_file():
                part.unlink()
            else:
                print(f"cpu-prepare: download HTTP {exc.code}, will resume {part.name}", file=sys.stderr)
                time.sleep(min(5, attempt))
        except Exception as exc:
            print(f"cpu-prepare: download interrupted, will resume {part.name}: {exc}", file=sys.stderr)
            time.sleep(min(5, attempt))
    size = part.stat().st_size if part.is_file() else 0
    raise PrepareError(f"Download at {part} has {size} bytes; expected {expected}")


def _stream_once(url: str, part: Path, expected: int, deadline: float) -> None:
    offset = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "DotCascade"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        status = int(getattr(response, "status", 0) or response.getcode())
        if status == 206 and offset:
            mode = "ab"
            written = offset
        elif status == 200:
            mode = "wb"
            written = 0
        else:
            raise PrepareError(f"Download returned HTTP {status} for {url}")
        next_mark = ((written // (256 * 1024 * 1024)) + 1) * (256 * 1024 * 1024)
        with part.open(mode) as out:
            while True:
                if time.monotonic() > deadline:
                    raise PrepareError(f"Download exceeded the time limit: {part}")
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if written >= next_mark:
                    print(f"cpu-prepare: {part.name} {written}/{expected} bytes", file=sys.stderr)
                    next_mark += 256 * 1024 * 1024
            out.flush()
            os.fsync(out.fileno())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_silero() -> Path:
    app = str(REPO_ROOT / "app")
    if app not in sys.path:
        sys.path.insert(0, app)
    from silero_voice import ensure_model

    return ensure_model()


def _venv_marker(python: Path) -> Path:
    return python.parent.parent / ".dotcascade-venv.json"


def _cascade_fingerprint() -> dict[str, str]:
    requirements = REPO_ROOT / "app" / "requirements.txt"
    return {
        "requirements_sha256": hashlib.sha256(requirements.read_bytes()).hexdigest(),
        "pip": "25.2",
        "torch": TORCH_VERSION,
        "torchaudio": TORCHAUDIO_VERSION,
        "torch_index": TORCH_CPU_INDEX,
        "gigaam_runtime": " ".join(_GIGAAM_RUNTIME),
    }


def _marker_matches(path: Path, expected: dict[str, str]) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and all(data.get(key) == value for key, value in expected.items())


def _write_marker(path: Path, payload: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _ensure_cascade_venv() -> Path:
    python = _venv_python(VENVS / "cascade")
    marker = _venv_marker(python)
    expected = _cascade_fingerprint()
    if _marker_matches(marker, expected):
        _snapshot_python_packages("cascade", python)
        return python
    _pip(python, ["install", "pip==25.2"], timeout=600)
    _pip(
        python,
        [
            "install",
            f"torch=={TORCH_VERSION}",
            f"torchaudio=={TORCHAUDIO_VERSION}",
            "--index-url",
            TORCH_CPU_INDEX,
        ],
        timeout=3600,
    )
    _pip(
        python,
        ["install", "--no-deps", "-r", str(REPO_ROOT / "app" / "requirements.txt")],
        timeout=1800,
    )
    _pip(python, ["install", *_GIGAAM_RUNTIME], timeout=1800)
    _write_marker(marker, expected)
    _snapshot_python_packages("cascade", python)
    return python


def _preload_gigaam(python: Path) -> None:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'app')!r})\n"
        "from asr_catalog import resolve_asr\n"
        "from gigaam_asr import preload\n"
        "preload(resolve_asr('gigaam:v4_rnnt'))\n"
        "preload(resolve_asr('gigaam:v4_ctc'))\n"
        "preload(resolve_asr('gigaam:multilingual_v2_rnnt'))\n"
    )
    _check([str(python), "-c", code], timeout=1800, cwd=REPO_ROOT / "app")


def _qwen3_omni_spec(run_id: str | None = None) -> dict:
    wanted = run_id or _article_omni_id()
    runs = load_catalog()["runs"]
    for run in runs:
        if run.get("id") == wanted:
            return run
    raise PrepareError(f"В матрице нет описания {wanted}")


def _vram_bytes() -> int | None:
    """Память самой большой карты по nvidia-smi, в байтах. Нет команды - нет карты."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    best = 0
    for line in completed.stdout.splitlines():
        token = line.strip().split()
        if not token:
            continue
        try:
            best = max(best, int(token[0]))
        except ValueError:
            continue
    if best <= 0:
        return None
    return best * 1024 * 1024


def _qwen3_omni_preflight(spec: dict, *, check_disk: bool = True) -> str:
    memory = _memory_facts()
    if memory is None:
        return "Нельзя определить MemTotal/MemAvailable в /proc/meminfo"
    gib = 1024**3
    total_gib = memory["total_bytes"] / gib
    available_gib = memory["available_bytes"] / gib
    minimum_total = float(spec["min_ram_gib"])
    minimum_available = float(spec["min_available_ram_gib"])
    minimum_vram = spec.get("min_vram_gib")
    if minimum_vram is not None:
        vram = _vram_bytes()
        if vram is None:
            return "Нельзя прочитать память GPU через nvidia-smi; веса не скачивались"
        vram_gib = vram / gib
        if vram_gib < float(minimum_vram):
            return (
                f"VRAM {vram_gib:.1f} GiB, нужно не менее {float(minimum_vram):.0f} GiB; "
                "веса не скачивались"
            )
    if total_gib < minimum_total:
        return (
            f"RAM {total_gib:.1f} GiB total, нужно не менее {minimum_total:.0f} GiB; "
            "веса не скачивались"
        )
    if available_gib < minimum_available:
        return (
            f"RAM доступно {available_gib:.1f} GiB, нужно не менее {minimum_available:.0f} GiB; "
            "веса не скачивались"
        )
    if check_disk and not _qwen3_omni_ready(spec):
        from bench.disk_reclaim import reclaim_until

        minimum_disk = float(spec["min_disk_gib"])
        removed = reclaim_until(int(minimum_disk * gib), MODELS)
        try:
            free_gib = shutil.disk_usage(MODELS).free / gib
        except OSError as exc:
            return f"Не удалось проверить свободное место на диске: {exc}"
        if free_gib < minimum_disk:
            note = ""
            if removed:
                note = " Отработанные веса уже удалены: " + ", ".join(removed) + "."
            return (
                f"Свободно на диске {free_gib:.1f} GiB, нужно не менее {minimum_disk:.0f} GiB; "
                f"веса не скачивались.{note}"
            )
    return ""


def _memory_facts() -> dict[str, int] | None:
    values: dict[str, int] = {}
    try:
        lines = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[0] in {"MemTotal:", "MemAvailable:"}:
            values[parts[0]] = int(parts[1]) * 1024
    if "MemTotal:" not in values or "MemAvailable:" not in values:
        return None
    total_bytes = values["MemTotal:"]
    available_bytes = values["MemAvailable:"]
    cgroup_max = None
    cgroup_current = None
    for limit_path, current_path in (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    ):
        try:
            raw_limit = limit_path.read_text(encoding="utf-8").strip()
            raw_current = current_path.read_text(encoding="utf-8").strip()
            if raw_limit != "max":
                parsed_limit = int(raw_limit)
                parsed_current = int(raw_current)
                if 0 < parsed_limit < (1 << 60):
                    cgroup_max = parsed_limit
                    cgroup_current = parsed_current
                    break
        except (OSError, ValueError):
            continue
    if cgroup_max is not None and cgroup_current is not None and cgroup_max < total_bytes:
        total_bytes = cgroup_max
        available_bytes = min(available_bytes, max(0, cgroup_max - cgroup_current))
    return {"total_bytes": total_bytes, "available_bytes": available_bytes}


def _qwen3_omni_ready(spec: dict) -> bool:
    root = MODELS / "Qwen3-Omni-30B-A3B-Instruct"
    marker = root / ".dotcascade-ready.json"
    if not (root / "config.json").is_file() or not marker.is_file():
        return False
    try:
        metadata = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(metadata, dict)
        and metadata.get("repo") == spec.get("model_repo")
        and metadata.get("revision") == spec.get("revision")
    )


def _omni_venv_marker(spec: dict) -> tuple[str, dict[str, str]]:
    """CPU и GPU держат разные колёса torch, поэтому маркер и каталог venv разные."""
    gpu = spec.get("id") == "qwen3-omni-gpu"
    name = "qwen3-omni-gpu" if gpu else "qwen3-omni-cpu"
    expected = dict(_OMNI_VENV_MARKER)
    expected["torch_index"] = TORCH_CU128_INDEX if gpu else TORCH_CPU_INDEX
    if gpu:
        expected["device"] = "cuda"
    return name, expected


def _ensure_qwen3_omni(spec: dict) -> Path:
    root = MODELS / "Qwen3-Omni-30B-A3B-Instruct"
    name, expected = _omni_venv_marker(spec)
    python = _venv_python(VENVS / name)
    marker = _venv_marker(python)
    index = str(expected["torch_index"])
    if _marker_matches(marker, expected):
        _snapshot_python_packages(name, python)
    else:
        _pip(python, ["install", "pip==25.2"], timeout=600)
        _pip(python, ["install", f"torch=={TORCH_VERSION}", "--index-url", index], timeout=3600)
        _pip(python, [
            "install",
            f"transformers=={TRANSFORMERS_VERSION}",
            "qwen-omni-utils==0.0.9",
            "accelerate==1.10.1",
            "soundfile==0.13.1",
            f"huggingface_hub=={HUB_FOR_TRANSFORMERS}",
        ], timeout=3600)
        _write_marker(marker, expected)
        _snapshot_python_packages(name, python)
    if _qwen3_omni_ready(spec):
        os.environ["BENCH_QWEN3_OMNI_MODEL_DIR"] = str(root)
        os.environ["BENCH_PYTHON_QWEN3_OMNI"] = str(python)
        return root
    code = hf_snapshot_code(spec["model_repo"], spec["revision"], root, root / ".dotcascade-ready.json")
    try:
        _check([str(python), "-c", code], timeout=86400, cwd=REPO_ROOT, env=_hub_env())
    except PrepareError as exc:
        refuse_gated_hub(str(exc), spec["model_repo"])
        raise
    if not (root / "config.json").is_file():
        raise PrepareError(f"Загрузка Qwen3-Omni не создала {root / 'config.json'}")
    if not _qwen3_omni_ready(spec):
        raise PrepareError(f"Загрузка Qwen3-Omni не создала marker {root / '.dotcascade-ready.json'}")
    os.environ["BENCH_QWEN3_OMNI_MODEL_DIR"] = str(root)
    os.environ["BENCH_PYTHON_QWEN3_OMNI"] = str(python)
    return root


def _ensure_llama() -> Path:
    root = THIRD_PARTY / "llama.cpp"
    root = _clone_commit(LLAMA_URL, root, LLAMA_COMMIT)
    build = root / ("build-vulkan" if _accel() == "vulkan" else "build")
    found = _find_built(build, "llama-server")
    if found is not None:
        return found
    jobs = str(os.cpu_count() or 2)
    _check([
        "cmake", "-S", str(root), "-B", str(build),
        *ggml_flags(_accel()),
        "-DLLAMA_CURL=OFF",
    ], timeout=600)
    _check(["cmake", "--build", str(build), "--target", "llama-server", "--parallel", jobs], timeout=7200)
    found = _find_built(build, "llama-server")
    if found is None:
        raise PrepareError("Сборка llama.cpp не положила llama-server")
    return found


def llama_server_argv(
    llama: Path,
    gguf: Path,
    port: int,
    *,
    on_gpu: bool,
    threads: int,
    context: int,
) -> list[str]:
    """llama-server arguments. --parallel 1 keeps the whole context for one conversation.

    Without it llama-server splits -c across slots, so a Ded Moroz turn sees only part of the window.
    """
    return [
        str(llama), "-m", str(gguf),
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99" if on_gpu else "0",
        "-c", str(context), "--parallel", "1",
        "-t", str(threads), "--reasoning", "off",
    ]


def _start_llama(board, stack: Stack, llama: Path, port: int, notes: list[str]) -> None:
    spec = _article_qwen_spec()
    filename = str(spec["filename"])
    gguf = MODELS / filename
    if not gguf.is_file():
        os.environ.pop("DOTCASCADE_TEXT_MODEL", None)
        notes.append(f"llama: нет {filename}")
        board.update("llama-serve", "error", notes[-1])
        return
    os.environ["DOTCASCADE_TEXT_MODEL"] = str(spec["id"])
    threads = min(8, os.cpu_count() or 2)
    on_gpu = _accel() == "vulkan"
    proc = stack.spawn(
        "llama",
        llama_server_argv(
            llama, gguf, port,
            on_gpu=on_gpu, threads=threads, context=int(spec["context"]),
        ),
        "llama.log",
        REPO_ROOT,
        os.environ.copy(),
    )
    _wait_http(board, "llama-serve", f"http://127.0.0.1:{port}/health", proc, 600 if on_gpu else 300, notes)


def speech_serve_argv(speech: Path, port: int, *, on_gpu: bool, threads: int) -> list[str]:
    """Аргументы speech serve для страницы.

    На CPU рядом с распознаванием держатся Haru-4B Q8_0 и Qwen3-TTS 1.7B Q6.
    Haru: файл 6.62 ГБ, пик с кэшем на час около 6.9 ГБ. Qwen Q6 около 2 ГБ.
    Вместе с распознаванием это помещается в 64 ГБ. Q6, а не Q8: на процессоре
    уже этот тип говорит Деда Мороза, и он меньше гоняет память. Потоков не
    больше 8. Прогрев выключен, чтобы статья не ждала первый кадр до ячеек.
    """
    if on_gpu:
        # На GPU сервер держит и синтез: каскад с голосом Qwen иначе нечем озвучить.
        models = ["qwen3-tts-1.7b:q6_k", "qwen3-asr-0.6b", "silero-vad"]
        device = ["--device", "gpu"]
    else:
        models = ["haru-4b:q8_0", "qwen3-tts-1.7b:q6_k", "qwen3-asr-0.6b", "silero-vad"]
        device = [
            "--device", "cpu",
            "--threads", str(max(1, min(8, threads))),
            "--talk.language", "ru",
            "--talk.max-seconds", "600",
            "--no-warmup",
        ]
    return [
        str(speech), "serve", *models,
        *device,
        "--host", "127.0.0.1", "--port", str(port),
    ]


def _start_speech(board, stack: Stack, speech: Path, port: int, notes: list[str]) -> None:
    env = os.environ.copy()
    env["SPEECH_MODEL_DIR"] = str(MODELS)
    on_gpu = _accel() == "vulkan"
    threads = min(8, os.cpu_count() or 2)
    proc = stack.spawn(
        "speech",
        speech_serve_argv(speech, port, on_gpu=on_gpu, threads=threads),
        "speech.log",
        REPO_ROOT,
        env,
    )
    _wait_http(board, "speech-serve", f"http://127.0.0.1:{port}/health", proc, 900, notes)


def _page_env(ports: dict[str, int]) -> dict[str, str]:
    """Environment of the page process. resolve_route runs there, not in the bench client."""
    env = os.environ.copy()
    env["DOTCASCADE_NO_OPEN"] = "1"
    env["SPEECH_MODEL_DIR"] = str(MODELS)
    env["DOTCASCADE_PORT"] = str(ports["page"])
    env["DOTCASCADE_UPSTREAM_PORT"] = str(ports["speech"])
    env["DOTCASCADE_SPEECH_BASE"] = f"http://127.0.0.1:{ports['speech']}"
    env["DOTCASCADE_TEXT_BASE"] = f"http://127.0.0.1:{ports['llama']}/v1"
    # open_session reads the same variable and puts it in the session body.
    # The page refuses a catalog id whose file llama-server did not load.
    served = os.environ.get("DOTCASCADE_TEXT_MODEL", "").strip()
    if served:
        env["DOTCASCADE_TEXT_MODEL"] = served
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _start_page(board, stack: Stack, python: Path, ports: dict[str, int], notes: list[str]) -> None:
    env = _page_env(ports)
    proc = stack.spawn("page", [str(python), "-u", "server.py"], "page.log", REPO_ROOT / "app", env)
    _wait_http(board, "page", f"http://127.0.0.1:{ports['page']}/api/presets", proc, 120, notes)


def _wait_http(board, stage: str, url: str, proc: subprocess.Popen[bytes], timeout: float, notes: list[str]) -> None:
    board.update(stage, "running", url)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            detail = f"процесс завершился с кодом {proc.returncode}. Лог: {LOG_DIR}"
            board.update(stage, "error", detail)
            notes.append(f"{stage}: {detail}")
            return
        if _http_ok(url):
            board.update(stage, "ok", url)
            return
        time.sleep(2)
    detail = f"нет ответа {url} за {int(timeout)} с. Лог: {LOG_DIR}"
    board.update(stage, "error", detail)
    notes.append(f"{stage}: {detail}")
    _stop_process(proc)


def _http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _venv_python(root: Path) -> Path:
    python = root / "bin" / "python"
    if python.is_file():
        return python
    if root.exists():
        root = root.with_name(root.name + "-" + uuid.uuid4().hex[:8])
        python = root / "bin" / "python"
    _check([sys.executable, "-m", "venv", str(root)], timeout=300)
    if not python.is_file():
        raise PrepareError(f"venv не создал {python}")
    return python


def _pip(python: Path, args: list[str], timeout: float) -> None:
    _check([str(python), "-m", "pip", *args], timeout=timeout)


def _snapshot_python_packages(name: str, python: Path) -> Path | None:
    argv = [str(python), "-m", "pip", "freeze", "--all"]
    try:
        completed = subprocess.run(argv, capture_output=True, timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        _append_prepare_log(argv, 127, str(exc))
        return None
    output = (completed.stdout or b"").decode("utf-8", errors="replace")
    errors = (completed.stderr or b"").decode("utf-8", errors="replace")
    _append_prepare_log(argv, completed.returncode, output + "\n" + errors)
    if completed.returncode != 0:
        return None
    destination = LOG_DIR / f"{name}-packages.txt"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(output, encoding="utf-8")
    except OSError as exc:
        _append_prepare_log(argv, 1, f"Could not write {destination}: {exc}")
        return None
    return destination


def _opus_present() -> bool:
    if shutil.which("pkg-config") is None:
        return Path("/usr/include/opus/opus.h").is_file()
    completed = subprocess.run(["pkg-config", "--exists", "opus"], check=False)
    return completed.returncode == 0


def _clone_commit(url: str, dest: Path, commit: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").is_dir():
        if dest.exists():
            dest = dest.with_name(dest.name + "-" + uuid.uuid4().hex[:8])
        _check(["git", "clone", "--filter=blob:none", url, str(dest)], timeout=1800)
    head = _git_head(dest)
    if head == commit:
        return dest
    _check(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit], timeout=1800)
    _check(["git", "-C", str(dest), "checkout", "--detach", commit], timeout=120)
    return dest


def _git_head(dest: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def _find_built(build: Path, name: str) -> Path | None:
    if not build.is_dir():
        return None
    relatives = (
        name,
        f"{name}.exe",
        str(Path("bin") / name),
        str(Path("bin") / f"{name}.exe"),
        str(Path("Release") / f"{name}.exe"),
        str(Path("bin") / "Release" / f"{name}.exe"),
    )
    for relative in relatives:
        path = build / relative
        if path.is_file():
            return path
    return None


def _append_prepare_log(argv: list[str], code: int, text: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    kept = text[-80000:] if len(text) > 80000 else text
    with (LOG_DIR / "prepare.log").open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ {' '.join(argv)}\nкод {code}\n{kept}")
        if kept and not kept.endswith("\n"):
            handle.write("\n")


def _check(argv: list[str], timeout: float, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = ((exc.stdout or b"") + (exc.stderr or b"")).decode("utf-8", errors="replace")
        _append_prepare_log(argv, 124, output)
        raise PrepareError(f"{Path(argv[0]).name} не уложился в {int(timeout)} с") from exc
    except OSError as exc:
        _append_prepare_log(argv, 127, str(exc))
        raise PrepareError(str(exc)) from exc
    output = (completed.stdout or b"").decode("utf-8", errors="replace")
    errors = (completed.stderr or b"").decode("utf-8", errors="replace")
    _append_prepare_log(argv, completed.returncode, output + "\n" + errors)
    if completed.returncode != 0:
        raise PrepareError(
            f"{Path(argv[0]).name} завершился с кодом {completed.returncode}: {_clip(errors or output)}"
        )


def _clip(text: str, limit: int = 400) -> str:
    """Оставляет хвост. У traceback и прогресса huggingface причина в конце, не в начале."""
    cleaned = " ".join(text.replace("\x00", "").split())
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-limit:]


def _hub_env() -> dict[str, str]:
    """Xet выключен до старта интерпретатора: huggingface_hub читает флаг при импорте."""
    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    return env


def hf_snapshot_code(repo: str, revision: str, root: Path, marker: Path) -> str:
    """Код загрузки одного снимка. 401 и 403 печатают маркер без traceback."""
    # Some hub builds raise a plain exception whose text says the repo is gated,
    # instead of GatedRepoError. The marker is repeated at the end because the
    # prepare log keeps the tail of stderr.
    return (
        "import os\n"
        "import sys\n"
        "os.environ['HF_HUB_DISABLE_XET'] = '1'\n"
        "import json\n"
        "token = os.environ.get('HF_TOKEN') or None\n"
        "try:\n"
        "    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError\n"
        "except ImportError:\n"
        "    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError\n"
        "from huggingface_hub import snapshot_download\n"
        "def _gated(exc):\n"
        "    text = str(exc).replace('\\n', ' ')\n"
        "    sys.stderr.write('DOTCASCADE_HF_GATED ' + text + ' DOTCASCADE_HF_GATED\\n')\n"
        "    raise SystemExit(1)\n"
        "try:\n"
        f"    snapshot_download(repo_id={repo!r}, revision={revision!r}, "
        f"local_dir={str(root)!r}, token=token)\n"
        "except GatedRepoError as exc:\n"
        "    _gated(exc)\n"
        "except HfHubHTTPError as exc:\n"
        "    status = getattr(getattr(exc, 'response', None), 'status_code', None)\n"
        "    if status in (401, 403):\n"
        "        _gated(exc)\n"
        "    raise\n"
        "except Exception as exc:\n"
        "    if 'gated' not in str(exc).lower():\n"
        "        raise\n"
        "    _gated(exc)\n"
        f"with open({str(marker)!r}, 'w', encoding='utf-8') as handle:\n"
        f"    json.dump({{'repo': {repo!r}, 'revision': {revision!r}}}, handle)\n"
        "    handle.write('\\n')\n"
        "    handle.flush()\n"
        "    os.fsync(handle.fileno())\n"
    )


def refuse_gated_hub(message: str, repo: str) -> None:
    """Лицензия не принята. Это пропуск ячейки, не падение прогона."""
    # The marker is the normal path. A hub message that only says the repo is
    # gated is the same refusal when that marker was clipped off the front.
    if "DOTCASCADE_HF_GATED" not in message and "gated repo" not in message.lower():
        return
    raise _Skip(f"Лицензию {repo} нужно принять на Hugging Face. Веса не скачивались.")

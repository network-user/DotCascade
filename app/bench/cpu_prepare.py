"""Сборка и запуск CPU-стека статьи. Вызывается только при BENCH_PREPARE=1.

На i5-14500 без видеокарты в прогон входят Haru Q8_0, Haru Q4_K и PersonaPlex,
затем два каскада на Silero v5.6. Qwen2.5-Omni, Qwen3-Omni, Moshi, Step-Audio,
Kimi-Audio и Freeze-Omni на этом CPU не стартуют: нет пути без CUDA или веса
не влезают в 64 ГБ. LFM3-Audio не берётся: у llama.cpp нет одного входа WAV
и одного выхода WAV. GPU-профиль в матрице остаётся заготовкой и здесь не запускается.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from bench.measure import vmhwm_kb

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS = REPO_ROOT / "models"
THIRD_PARTY = REPO_ROOT / "out" / "bench" / "third_party"
VENVS = REPO_ROOT / "out" / "bench" / "venvs"
LOG_DIR = REPO_ROOT / "out" / "bench" / "logs"
LLAMA_COMMIT = "483cab3dd913fffcce1ce86edeb3617a7672936f"
LLAMA_URL = "https://github.com/ggml-org/llama.cpp"
PERSONAPLEX_COMMIT = "5eaf65760b25b076478166b62a7b84c44bb81124"
PERSONAPLEX_URL = "https://github.com/NVIDIA/personaplex"
QWEN_GGUF_URL = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
QWEN_GGUF_BYTES = 2497280256
SPEECH_PULL = ("haru-4b:q8_0", "haru-4b:q4_k", "qwen3-asr-0.6b")
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PORTS = (8091, 8092, 8765)


class PrepareError(RuntimeError):
    """Стек нельзя поднимать: порт занят или это не Linux."""


class Stack:
    """Процессы, которые поднял этот прогон. Чужие процессы не трогает."""

    def __init__(self) -> None:
        self._procs: list[tuple[str, subprocess.Popen[bytes]]] = []
        self._logs: list[object] = []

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
            if proc.poll() is None:
                proc.terminate()
        deadline = time.time() + 8
        for _, proc in self._procs:
            if proc.poll() is not None:
                continue
            try:
                proc.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()
        for handle in self._logs:
            handle.close()
        self._procs.clear()
        self._logs.clear()


def prepare(board) -> Stack:
    """Собирает бинарники, качает веса и поднимает серверы. Ошибка одной модели не обрывает остальные."""
    if os.name != "posix":
        raise PrepareError("Сборка CPU-прогона рассчитана на Linux. На Windows стек поднимает scripts/run.ps1.")
    _require_free_ports()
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
    _step(board, "personaplex", _ensure_personaplex, notes)
    if llama is not None:
        _start_llama(board, stack, llama, notes)
    if speech is not None:
        _start_speech(board, stack, speech, notes)
    if page_python is not None:
        _start_page(board, stack, page_python, notes)
    if notes:
        board.update("prepare", "partial", "; ".join(notes)[:500])
    else:
        board.update("prepare", "ok")
    return stack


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


def _require_free_ports() -> None:
    busy = [port for port in PORTS if _port_open(port)]
    if busy:
        listed = ", ".join(str(port) for port in busy)
        raise PrepareError(f"Порт уже занят: {listed}. Закрой предыдущий прогон и запусти снова.")


def _port_open(port: int) -> bool:
    probe = socket.socket()
    try:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0
    finally:
        probe.close()


def _ensure_ggml() -> None:
    marker = REPO_ROOT / "ggml" / "CMakeLists.txt"
    if marker.is_file():
        return
    _check(["git", "-C", str(REPO_ROOT), "submodule", "update", "--init", "ggml"], timeout=1800)
    if not marker.is_file():
        raise PrepareError("После submodule update нет ggml/CMakeLists.txt")


def _ensure_speech() -> Path:
    found = _find_built(REPO_ROOT / "build", "speech")
    if found is not None:
        return found
    _ensure_ggml()
    jobs = str(os.cpu_count() or 2)
    build = REPO_ROOT / "build"
    _check([
        "cmake", "-S", str(REPO_ROOT), "-B", str(build),
        "-DGGML_VULKAN=OFF", "-DGGML_CUDA=OFF", "-DGGML_METAL=OFF",
        "-DGGML_OPENMP=OFF", "-DGGML_NATIVE=ON",
    ], timeout=600)
    _check(["cmake", "--build", str(build), "--target", "speech-cli", "--parallel", jobs], timeout=7200)
    found = _find_built(build, "speech")
    if found is None:
        raise PrepareError("Сборка speech-cli не положила бинарник speech")
    return found


def _speech_pull(speech: Path) -> None:
    env = os.environ.copy()
    env["SPEECH_MODEL_DIR"] = str(MODELS)
    _check([str(speech), "pull", *SPEECH_PULL], timeout=7200, env=env)


def _ensure_qwen_gguf() -> Path:
    dest = MODELS / "Qwen3-4B-Q4_K_M.gguf"
    if dest.is_file() and dest.stat().st_size == QWEN_GGUF_BYTES:
        return dest
    if dest.exists():
        dest.unlink()
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(QWEN_GGUF_URL, headers={"User-Agent": "DotCascade"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if not part.is_file() or part.stat().st_size != QWEN_GGUF_BYTES:
            size = part.stat().st_size if part.is_file() else 0
            raise PrepareError(f"Qwen3-4B скачался размером {size}, ожидался {QWEN_GGUF_BYTES}")
        part.replace(dest)
    finally:
        if part.exists():
            part.unlink()
    return dest


def _ensure_silero() -> Path:
    app = str(REPO_ROOT / "app")
    if app not in sys.path:
        sys.path.insert(0, app)
    from silero_voice import ensure_model

    return ensure_model()


def _ensure_cascade_venv() -> Path:
    python = _venv_python(VENVS / "cascade")
    _pip(python, ["install", "--upgrade", "pip"], timeout=600)
    _pip(python, ["install", "torch", "torchaudio", "--index-url", TORCH_CPU_INDEX], timeout=3600)
    _pip(python, ["install", "-r", str(REPO_ROOT / "app" / "requirements.txt")], timeout=1800)
    return python


def _preload_gigaam(python: Path) -> None:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'app')!r})\n"
        "from asr_catalog import resolve_asr\n"
        "from gigaam_asr import preload\n"
        "preload(resolve_asr('gigaam:v4_rnnt'))\n"
    )
    _check([str(python), "-c", code], timeout=1800, cwd=REPO_ROOT / "app")


def _ensure_llama() -> Path:
    root = THIRD_PARTY / "llama.cpp"
    _clone_commit(LLAMA_URL, root, LLAMA_COMMIT)
    found = _find_built(root / "build", "llama-server")
    if found is not None:
        return found
    jobs = str(os.cpu_count() or 2)
    build = root / "build"
    _check([
        "cmake", "-S", str(root), "-B", str(build),
        "-DGGML_VULKAN=OFF", "-DGGML_CUDA=OFF", "-DGGML_METAL=OFF",
        "-DGGML_OPENMP=OFF", "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF",
    ], timeout=600)
    _check(["cmake", "--build", str(build), "--target", "llama-server", "--parallel", jobs], timeout=7200)
    found = _find_built(build, "llama-server")
    if found is None:
        raise PrepareError("Сборка llama.cpp не положила llama-server")
    return found


def _ensure_personaplex() -> Path | None:
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        raise PrepareError("Нет HF_TOKEN. PersonaPlex пропущен. Лицензию nvidia/personaplex-7b-v1 нужно принять на Hugging Face.")
    if not _opus_present():
        raise PrepareError("Нет libopus. Поставь libopus-dev и запусти снова. Остальной прогон идёт дальше.")
    root = THIRD_PARTY / "personaplex"
    _clone_commit(PERSONAPLEX_URL, root, PERSONAPLEX_COMMIT)
    python = _venv_python(VENVS / "personaplex")
    _pip(python, ["install", "--upgrade", "pip"], timeout=600)
    _pip(python, ["install", "torch", "torchaudio", "accelerate", "--index-url", TORCH_CPU_INDEX], timeout=3600)
    _pip(python, ["install", str(root / "moshi")], timeout=1800)
    os.environ["BENCH_PYTHON_PERSONAPLEX"] = str(python)
    os.environ.setdefault("BENCH_PERSONAPLEX_VOICE", "NATM1.pt")
    os.environ["HF_TOKEN"] = token
    return python


def _start_llama(board, stack: Stack, llama: Path, notes: list[str]) -> None:
    gguf = MODELS / "Qwen3-4B-Q4_K_M.gguf"
    if not gguf.is_file():
        notes.append("llama: нет Qwen3-4B-Q4_K_M.gguf")
        board.update("llama-serve", "error", notes[-1])
        return
    threads = str(min(8, os.cpu_count() or 2))
    proc = stack.spawn(
        "llama",
        [
            str(llama), "-m", str(gguf),
            "--host", "127.0.0.1", "--port", "8092",
            "-ngl", "0", "-c", "2048", "-t", threads, "--reasoning", "off",
        ],
        "llama.log",
        REPO_ROOT,
        os.environ.copy(),
    )
    _wait_http(board, "llama-serve", "http://127.0.0.1:8092/health", proc, 300, notes)


def _start_speech(board, stack: Stack, speech: Path, notes: list[str]) -> None:
    env = os.environ.copy()
    env["SPEECH_MODEL_DIR"] = str(MODELS)
    proc = stack.spawn(
        "speech",
        [
            str(speech), "serve", "qwen3-asr-0.6b",
            "--device", "cpu", "--host", "127.0.0.1", "--port", "8091",
        ],
        "speech.log",
        REPO_ROOT,
        env,
    )
    _wait_http(board, "speech-serve", "http://127.0.0.1:8091/health", proc, 600, notes)


def _start_page(board, stack: Stack, python: Path, notes: list[str]) -> None:
    env = os.environ.copy()
    env["DOTCASCADE_NO_OPEN"] = "1"
    env["SPEECH_MODEL_DIR"] = str(MODELS)
    proc = stack.spawn("page", [str(python), "server.py"], "page.log", REPO_ROOT / "app", env)
    _wait_http(board, "page", "http://127.0.0.1:8765/api/presets", proc, 120, notes)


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
        shutil.rmtree(root)
    _check([sys.executable, "-m", "venv", str(root)], timeout=300)
    if not python.is_file():
        raise PrepareError(f"venv не создал {python}")
    return python


def _pip(python: Path, args: list[str], timeout: float) -> None:
    _check([str(python), "-m", "pip", *args], timeout=timeout)


def _opus_present() -> bool:
    if shutil.which("pkg-config") is None:
        return Path("/usr/include/opus/opus.h").is_file()
    completed = subprocess.run(["pkg-config", "--exists", "opus"], check=False)
    return completed.returncode == 0


def _clone_commit(url: str, dest: Path, commit: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").is_dir():
        if dest.exists():
            shutil.rmtree(dest)
        _check(["git", "clone", "--filter=blob:none", url, str(dest)], timeout=1800)
    head = _git_head(dest)
    if head == commit:
        return
    _check(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit], timeout=1800)
    _check(["git", "-C", str(dest), "checkout", "--detach", commit], timeout=120)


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
    cleaned = " ".join(text.replace("\x00", "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "..."

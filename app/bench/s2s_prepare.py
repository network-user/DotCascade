"""Ставит чужие speech-to-speech модели для CPU-прогона статьи.

PersonaPlex и Moshi живут в разных venv: оба пакета называются moshi.
Freeze-Omni официально вызывает CUDA. Подготовка всё равно качает код и веса,
чтобы ячейка стартовала и записала отказ, а не исчезла из прогона.
Каждая модель качается перед своей ячейкой. Если на диске нет её бюджета,
сначала снимаются веса ячеек, которые уже отработали.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

from bench.cpu_prepare import (
    HUB_FOR_TRANSFORMERS,
    MODELS,
    REPO_ROOT,
    THIRD_PARTY,
    TORCH_CPU_INDEX,
    TORCH_VERSION,
    TORCHAUDIO_VERSION,
    TRANSFORMERS_VERSION,
    VENVS,
    PrepareError,
    _Skip,
    _check,
    _clip,
    _clone_commit,
    _hub_env,
    hf_snapshot_code,
    refuse_gated_hub,
    _marker_matches,
    _opus_present,
    _pip,
    _snapshot_python_packages,
    _venv_marker,
    _venv_python,
    _write_marker,
)
from bench.disk_reclaim import GIB, WORKING_FREE_BYTES, reclaim_until, register

PERSONAPLEX_COMMIT = "5eaf65760b25b076478166b62a7b84c44bb81124"
PERSONAPLEX_URL = "https://github.com/NVIDIA/personaplex"
PERSONAPLEX_REPO = "nvidia/personaplex-7b-v1"
PERSONAPLEX_REVISION = "fdaf4090a61cb315c138a1faee287ffd6c716309"
MOSHI_COMMIT = "e6a55d2722a65870ef52a6c9f6ecfc0e90f38362"
MOSHI_URL = "https://github.com/kyutai-labs/moshi"
MOSHI_REPO = "kyutai/moshiko-pytorch-bf16"
MOSHI_REVISION = "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
QWEN25_REPO = "Qwen/Qwen2.5-Omni-3B"
QWEN25_REVISION = "f75b40e3da2003cdd6e1829b1f420ca70797c34e"
FREEZE_COMMIT = "163a24880e533b2a07038fb8dcfe02dbbb8457e6"
FREEZE_URL = "https://github.com/VITA-MLLM/Freeze-Omni"
FREEZE_REPO = "VITA-MLLM/Freeze-Omni"
FREEZE_REVISION = "c8b191874fee0f18fa6d207f26ca9843471726e2"
QWEN2_REPO = "Qwen/Qwen2-7B-Instruct"
QWEN2_REVISION = "f2826a00ceef68f0f2b946d945ecc0477ce4450c"

_HUB = {
    "pip": "25.2",
    "huggingface_hub": "0.34.4",
    "accelerate": "1.10.1",
}
_CPU_TORCH = {
    "torch": TORCH_VERSION,
    "torchaudio": TORCHAUDIO_VERSION,
    "torch_index": TORCH_CPU_INDEX,
}
# Официальные пины PersonaPlex и Moshi не имеют колёс CPython 3.14: torch ниже 2.5,
# numpy ниже 2.2 или 2.3. На 3.14 пакет ставится без зависимостей, а эти версии ставятся отдельно.
_PY314_S2S = [
    "numpy==2.3.2",
    "safetensors==0.5.3",
    "einops==0.7",
    "sentencepiece==0.2.1",
    "sounddevice==0.5.0",
    "sphn==0.2.1",
    "aiohttp==3.13.5",
]
# Pillow 12.3.0 publishes CPython 3.10 through 3.14 wheels. 13.0.0 drops 3.10.
# torchvision 0.24.0 matches torch 2.9 and accepts pillow>=5.3.0,!=8.3.*.
QWEN25_PILLOW = "12.3.0"
QWEN25_TORCHVISION = "0.24.0"
FREEZE_TRANSFORMERS = "4.45.2"
FREEZE_HUB = "0.34.4"


def ensure_run(run: dict) -> None:
    """Готовит одну ячейку. Общие модели к этому моменту уже лежат на диске."""
    run_id = str(run.get("id") or "")
    reclaim_until(WORKING_FREE_BYTES, MODELS)
    if run_id in _HARU_FILES:
        repo, digest = _HARU_FILES[run_id]
        register(run_id, [MODELS / repo / digest])
        return
    if run_id in {"qwen3-omni-cpu", "qwen3-omni-gpu"}:
        _ensure_qwen3_cell(run_id)
        return
    action = _CELL_PREPARE.get(run_id)
    if action is None:
        return
    function, skip_env = action
    _run_skippable(run_id, function, skip_env)


def ensure_personaplex() -> Path:
    """Клонирует PersonaPlex, ставит CPU-окружение и качает закреплённые веса."""
    weights = MODELS / "personaplex-7b-v1"
    register("personaplex", [weights, VENVS / "personaplex", THIRD_PARTY / "personaplex"])
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        raise _Skip(
            "Нет HF_TOKEN. PersonaPlex пропущен. "
            "Лицензию nvidia/personaplex-7b-v1 нужно принять на Hugging Face."
        )
    if not _opus_present():
        raise _Skip("Нет libopus. Поставь libopus-dev и запусти снова.")
    if not _weights_ready(weights, PERSONAPLEX_REPO, PERSONAPLEX_REVISION, "model.safetensors"):
        _require_disk(20, "PersonaPlex")
    source = _clone_commit(PERSONAPLEX_URL, THIRD_PARTY / "personaplex", PERSONAPLEX_COMMIT)
    python = _cpu_venv(
        "personaplex",
        {**_CPU_TORCH, **_HUB, "source": PERSONAPLEX_COMMIT},
        ["accelerate==1.10.1", "huggingface_hub==0.34.4"],
        source / "moshi",
        _PY314_S2S,
    )
    register("personaplex", [python.parent.parent])
    _snapshot(python, PERSONAPLEX_REPO, PERSONAPLEX_REVISION, weights, "model.safetensors")
    voice_dir = _extract_voice(weights)
    os.environ["HF_TOKEN"] = token
    os.environ["BENCH_PYTHON_PERSONAPLEX"] = str(python)
    os.environ["BENCH_PERSONAPLEX_DIR"] = str(weights)
    os.environ["BENCH_PERSONAPLEX_VOICE"] = "NATM1.pt"
    if voice_dir is not None:
        os.environ["BENCH_PERSONAPLEX_VOICE_DIR"] = str(voice_dir)
    return python


def ensure_moshi() -> Path:
    """Отдельное окружение Kyutai. Его нельзя ставить рядом с пакетом PersonaPlex."""
    weights = MODELS / "moshiko-pytorch-bf16"
    register("moshi-file", [weights, VENVS / "moshi", THIRD_PARTY / "moshi"])
    if not _opus_present():
        raise _Skip("Нет libopus. Kyutai Moshi зависит от sphn и пропущен.")
    ready = _weights_ready(weights, MOSHI_REPO, MOSHI_REVISION, "model.safetensors")
    if not ready:
        _require_disk(18, "Kyutai Moshi")
    source = _clone_commit(MOSHI_URL, THIRD_PARTY / "moshi", MOSHI_COMMIT)
    python = _cpu_venv(
        "moshi",
        {**_CPU_TORCH, **_HUB, "source": MOSHI_COMMIT},
        ["huggingface_hub==0.34.4"],
        source / "moshi",
        [*_PY314_S2S, "bitsandbytes==0.49.2", "tqdm==4.67.1"],
    )
    register("moshi-file", [python.parent.parent])
    _snapshot(python, MOSHI_REPO, MOSHI_REVISION, weights, "model.safetensors")
    os.environ["BENCH_PYTHON_MOSHI"] = str(python)
    os.environ["BENCH_MOSHI_WEIGHT"] = str(weights / "model.safetensors")
    os.environ["BENCH_MIMI_WEIGHT"] = str(weights / "tokenizer-e351c8d8-checkpoint125.safetensors")
    os.environ["BENCH_MOSHI_TOKENIZER"] = str(weights / "tokenizer_spm_32k_3.model")
    return python


def qwen25_install() -> tuple[dict[str, str], list[str], list[str]]:
    """Marker, PyPI packages, and wheels that must come from the CPU torch index.

    Qwen2_5OmniProcessor refuses to load when torchvision and Pillow are absent.
    Pillow is not on the CPU index. torchvision is, and a second index would let
    pip prefer the CUDA torch wheel.
    """
    marker = {
        **_CPU_TORCH,
        **_HUB,
        "huggingface_hub": HUB_FOR_TRANSFORMERS,
        "transformers": TRANSFORMERS_VERSION,
        "soundfile": "0.13.1",
        "pillow": QWEN25_PILLOW,
        "torchvision": QWEN25_TORCHVISION,
    }
    packages = [
        f"transformers=={TRANSFORMERS_VERSION}",
        "accelerate==1.10.1",
        "soundfile==0.13.1",
        f"huggingface_hub=={HUB_FOR_TRANSFORMERS}",
        f"Pillow=={QWEN25_PILLOW}",
    ]
    index_packages = [f"torchvision=={QWEN25_TORCHVISION}"]
    return marker, packages, index_packages


def ensure_qwen25() -> Path:
    """Qwen2.5-Omni-3B в локальный каталог. На CPU адаптер грузит fp32."""
    weights = MODELS / "Qwen2.5-Omni-3B"
    register("qwen25-omni-3b", [weights, VENVS / "qwen25-omni"])
    if not _weights_ready(weights, QWEN25_REPO, QWEN25_REVISION, "config.json"):
        _require_disk(12, "Qwen2.5-Omni-3B")
    marker, packages, index_packages = qwen25_install()
    python = _cpu_venv(
        "qwen25-omni",
        marker,
        packages,
        None,
        index_packages=index_packages,
    )
    register("qwen25-omni-3b", [python.parent.parent])
    _snapshot(python, QWEN25_REPO, QWEN25_REVISION, weights, "config.json")
    os.environ["BENCH_PYTHON_QWEN_OMNI"] = str(python)
    os.environ["BENCH_QWEN_OMNI_MODEL"] = str(weights)
    return weights


def freeze_python_pins(py_version: tuple[int, ...] | None = None) -> tuple[str, str]:
    """Return (transformers, huggingface_hub) for this interpreter.

    transformers 4.45.2 collects tokenizers>=0.20,<0.21. tokenizers 0.20.3 has
    no CPython 3.14 wheel and the source build fails. 5.16.0 publishes wheels
    and requires huggingface_hub>=1.5, so the older hub pin cannot stay beside it.
    """
    version = sys.version_info if py_version is None else py_version
    if version >= (3, 14):
        return TRANSFORMERS_VERSION, HUB_FOR_TRANSFORMERS
    return FREEZE_TRANSFORMERS, FREEZE_HUB


def ensure_freeze() -> Path:
    """Клон и веса Freeze-Omni плюс Qwen2-7B-Instruct, как в их README."""
    checkpoints = MODELS / "Freeze-Omni"
    llm = MODELS / "Qwen2-7B-Instruct"
    register("freeze-omni", [
        checkpoints,
        llm,
        VENVS / "freeze-omni",
        THIRD_PARTY / "freeze-omni",
    ])
    code = _clone_commit(FREEZE_URL, THIRD_PARTY / "freeze-omni", FREEZE_COMMIT)
    script = code / "bin" / "inference.py"
    if not script.is_file():
        raise PrepareError(f"В клоне Freeze-Omni нет {script}")
    need_disk = not (
        _weights_ready(checkpoints, FREEZE_REPO, FREEZE_REVISION, "checkpoints/server.json")
        and _weights_ready(llm, QWEN2_REPO, QWEN2_REVISION, "config.json")
    )
    if need_disk:
        _require_disk(28, "Freeze-Omni и Qwen2-7B-Instruct")
    transformers_pin, hub_pin = freeze_python_pins()
    python = _cpu_venv(
        "freeze-omni",
        {
            **_CPU_TORCH,
            "pip": "25.2",
            "transformers": transformers_pin,
            "huggingface_hub": hub_pin,
            "source": FREEZE_COMMIT,
        },
        [
            f"transformers=={transformers_pin}",
            f"huggingface_hub=={hub_pin}",
            "soundfile==0.12.1",
            "PyYAML==6.0.2",
            "librosa==0.10.2.post1",
            "silero-vad==5.1.2",
        ],
        None,
    )
    register("freeze-omni", [python.parent.parent])
    _snapshot(python, FREEZE_REPO, FREEZE_REVISION, checkpoints, "checkpoints/server.json")
    _snapshot(python, QWEN2_REPO, QWEN2_REVISION, llm, "config.json")
    os.environ["BENCH_PYTHON_FREEZE"] = str(python)
    os.environ["BENCH_FREEZE_ROOT"] = str(code)
    os.environ["BENCH_FREEZE_MODEL"] = str(checkpoints / "checkpoints")
    os.environ["BENCH_FREEZE_LLM"] = str(llm)
    return code


def _active_torch_index() -> str:
    """GPU-скрипт подставляет колесо CUDA. Без переменной остаётся CPU-колесо."""
    return os.environ.get("BENCH_TORCH_INDEX", "").strip() or TORCH_CPU_INDEX


def _cpu_venv(
    name: str,
    marker: dict[str, str],
    packages: list[str],
    local_package: Path | None,
    py314_compat: list[str] | None = None,
    index_packages: list[str] | None = None,
) -> Path:
    python = _venv_python(VENVS / name)
    path = _venv_marker(python)
    marker = dict(marker)
    index = _active_torch_index()
    marker["torch_index"] = index
    if local_package is not None and sys.version_info >= (3, 14) and py314_compat:
        marker["py314_compat"] = " ".join(py314_compat)
    if _marker_matches(path, marker):
        _snapshot_python_packages(name, python)
        return python
    _pip(python, ["install", "pip==25.2"], timeout=600)
    pypi_packages = list(packages)
    # Pillow is not on the CPU index. A second index lets pip take the CUDA torch
    # wheel, so Pillow comes from PyPI and torchvision is installed with --no-deps
    # after torch. Its other requirements are already satisfied by that torch wheel.
    pillow_packages = [item for item in pypi_packages if item.lower().startswith("pillow==")]
    if index_packages and pillow_packages:
        _pip(python, ["install", *pillow_packages], timeout=3600)
        pypi_packages = [item for item in pypi_packages if item not in pillow_packages]
    _pip(
        python,
        [
            "install",
            f"torch=={TORCH_VERSION}",
            f"torchaudio=={TORCHAUDIO_VERSION}",
            "--index-url",
            index,
        ],
        timeout=3600,
    )
    if index_packages:
        _pip(
            python,
            ["install", "--no-deps", *index_packages, "--index-url", index],
            timeout=3600,
        )
    if pypi_packages:
        _pip(python, ["install", *pypi_packages], timeout=3600)
    if local_package is not None:
        # Чужой пакет может заменить уже поставленное колесо torch.
        # На 3.14 его собственные пины не резолвятся, поэтому зависимости не ставятся вместе с ним.
        if sys.version_info >= (3, 14) and py314_compat:
            _pip(python, ["install", "--no-deps", str(local_package)], timeout=3600)
            _pip(python, ["install", *py314_compat], timeout=3600)
        else:
            _pip(python, ["install", str(local_package)], timeout=3600)
        _pip(
            python,
            [
                "install",
                f"torch=={TORCH_VERSION}",
                f"torchaudio=={TORCHAUDIO_VERSION}",
                "--index-url",
                index,
            ],
            timeout=3600,
        )
    _write_marker(path, marker)
    _snapshot_python_packages(name, python)
    return python


# speech pull writes <owner>--<name>/<sha256>/<file>. The repository directory is shared by quantizations.
_HARU_FILES = {
    "haru-f16": (
        "sakasegawa--Haru-4B-GGUF",
        "ea6caae8deccbf58f9b87dd11f893b13dfb96510357393994be94ce4258cc489",
    ),
    "haru-q8": (
        "sakasegawa--Haru-4B-GGUF",
        "c372a527e63ca4251429a48863535b8bca03ebd6f414bbf31f28a9d175349934",
    ),
    "haru-q6": (
        "sakasegawa--Haru-4B-GGUF",
        "8db05e86acca046bc183d4e30fbda22ac775ba4767ae5a10bcd0d48f8d7db793",
    ),
    "haru-q5": (
        "sakasegawa--Haru-4B-GGUF",
        "9b0f703a03c764d14a8e66ff8af1fa20a444d3cf2510c145288a5accf7d935ce",
    ),
    "haru-q4": (
        "sakasegawa--Haru-4B-GGUF",
        "e0e5fdd049b41c0510cac04f30468795565ec7f532aeb4552730d75406be19df",
    ),
}
_CELL_PREPARE = {
    "personaplex": (ensure_personaplex, "BENCH_PERSONAPLEX_SKIP_REASON"),
    "moshi-file": (ensure_moshi, "BENCH_MOSHI_SKIP_REASON"),
    "qwen25-omni-3b": (ensure_qwen25, "BENCH_QWEN25_OMNI_SKIP_REASON"),
    "freeze-omni": (ensure_freeze, "BENCH_FREEZE_SKIP_REASON"),
}


def _run_skippable(stage: str, action, skip_env: str) -> None:
    """Пропуск по лицензии или диску не делает код выхода 1. Остальные ошибки всплывают в ячейку."""
    os.environ.pop(skip_env, None)
    print(f"cpu-prepare: {stage}", file=sys.stderr)
    _status(stage, "running")
    try:
        action()
    except _Skip as exc:
        reason = _clip(str(exc))
        os.environ[skip_env] = reason
        print(f"cpu-prepare: {stage} skipped: {reason}", file=sys.stderr)
        _status(stage, "skipped", reason)
        return
    except Exception as exc:
        _status(stage, "error", _clip(str(exc)))
        raise
    _status(stage, "ok")


def _ensure_qwen3_cell(run_id: str) -> None:
    """Качает Qwen3-Omni после Haru. Ранний отказ по RAM или VRAM уже записан подготовкой."""
    from bench.cpu_prepare import _ensure_qwen3_omni, _omni_venv_marker, _qwen3_omni_preflight, _qwen3_omni_spec

    root = MODELS / "Qwen3-Omni-30B-A3B-Instruct"
    spec = _qwen3_omni_spec(run_id)
    venv_name, _expected = _omni_venv_marker(spec)
    register(run_id, [root, VENVS / venv_name])
    if os.environ.get("BENCH_QWEN3_OMNI_SKIP_REASON", "").strip():
        return
    reason = _qwen3_omni_preflight(spec, check_disk=True)
    if reason:
        os.environ["BENCH_QWEN3_OMNI_SKIP_REASON"] = reason
        print(f"cpu-prepare: {run_id} skipped: {reason}", file=sys.stderr)
        _status(run_id, "skipped", reason)
        return
    os.environ.pop("BENCH_QWEN3_OMNI_SKIP_REASON", None)
    print(f"cpu-prepare: {run_id}", file=sys.stderr)
    _status(run_id, "running", "скачивание")
    try:
        _ensure_qwen3_omni(spec)
    except _Skip as exc:
        reason = _clip(str(exc))
        os.environ["BENCH_QWEN3_OMNI_SKIP_REASON"] = reason
        print(f"cpu-prepare: {run_id} skipped: {reason}", file=sys.stderr)
        _status(run_id, "skipped", reason)
        return
    except Exception as exc:
        _status(run_id, "error", _clip(str(exc)))
        raise
    python = os.environ.get("BENCH_PYTHON_QWEN3_OMNI", "").strip()
    extra = [Path(python).parent.parent] if python else []
    register(run_id, [root, VENVS / venv_name, *extra])
    _status(run_id, "ok")


def _status(stage: str, state: str, detail: str = "") -> None:
    path = REPO_ROOT / "out" / "bench" / "status.json"
    if not path.is_file():
        return
    try:
        from bench.status_board import StatusBoard

        StatusBoard(path).update(stage, state, detail)
    except (OSError, ValueError, json.JSONDecodeError):
        return


def _require_disk(minimum_gib: float, label: str) -> None:
    removed = reclaim_until(int(minimum_gib * GIB), MODELS)
    try:
        free_gib = shutil.disk_usage(MODELS).free / GIB
    except OSError as exc:
        raise _Skip(f"Не удалось проверить свободное место для {label}: {exc}") from exc
    if free_gib < minimum_gib:
        note = ""
        if removed:
            note = " Отработанные веса уже удалены: " + ", ".join(removed) + "."
        raise _Skip(
            f"Свободно на диске {free_gib:.1f} GiB, для {label} нужно не менее {minimum_gib:.0f} GiB; "
            f"веса не скачивались.{note}"
        )


def _weights_ready(root: Path, repo: str, revision: str, required: str) -> bool:
    marker = root / ".dotcascade-ready.json"
    if not (root / required).is_file() or not marker.is_file():
        return False
    try:
        metadata = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(metadata, dict) and metadata.get("repo") == repo and metadata.get("revision") == revision


def _snapshot(python: Path, repo: str, revision: str, root: Path, required: str) -> None:
    if _weights_ready(root, repo, revision, required):
        return
    root.mkdir(parents=True, exist_ok=True)
    marker = root / ".dotcascade-ready.json"
    code = hf_snapshot_code(repo, revision, root, marker)
    try:
        _check([str(python), "-c", code], timeout=86400, env=_hub_env())
    except PrepareError as exc:
        refuse_gated_hub(str(exc), repo)
        raise
    if not _weights_ready(root, repo, revision, required):
        raise PrepareError(f"Загрузка {repo} не создала {root / required}")


def _extract_voice(weights: Path) -> Path | None:
    archive = weights / "voices.tgz"
    if not archive.is_file():
        return None
    found = next(weights.rglob("NATM1.pt"), None)
    if found is None:
        with tarfile.open(archive, "r:gz") as tar:
            try:
                tar.extractall(weights, filter="data")
            except TypeError:
                tar.extractall(weights)
        found = next(weights.rglob("NATM1.pt"), None)
    if found is None:
        return None
    return found.parent

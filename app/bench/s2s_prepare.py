"""Ставит чужие speech-to-speech модели для CPU-прогона статьи.

PersonaPlex и Moshi живут в разных venv: оба пакета называются moshi.
Freeze-Omni официально вызывает CUDA. Подготовка всё равно качает код и веса,
чтобы ячейка стартовала и записала отказ, а не исчезла из прогона.
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from pathlib import Path

from bench.cpu_prepare import (
    MODELS,
    THIRD_PARTY,
    TORCH_CPU_INDEX,
    VENVS,
    PrepareError,
    _Skip,
    _check,
    _clone_commit,
    _marker_matches,
    _opus_present,
    _pip,
    _snapshot_python_packages,
    _venv_marker,
    _venv_python,
    _write_marker,
)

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
    "torch": "2.8.0",
    "torchaudio": "2.8.0",
    "torch_index": TORCH_CPU_INDEX,
}


def ensure_personaplex() -> Path:
    """Клонирует PersonaPlex, ставит CPU-окружение и качает закреплённые веса."""
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        raise _Skip(
            "Нет HF_TOKEN. PersonaPlex пропущен. "
            "Лицензию nvidia/personaplex-7b-v1 нужно принять на Hugging Face."
        )
    if not _opus_present():
        raise _Skip("Нет libopus. Поставь libopus-dev и запусти снова.")
    weights = MODELS / "personaplex-7b-v1"
    if not _weights_ready(weights, PERSONAPLEX_REPO, PERSONAPLEX_REVISION, "model.safetensors"):
        _require_disk(20, "PersonaPlex")
    source = _clone_commit(PERSONAPLEX_URL, THIRD_PARTY / "personaplex", PERSONAPLEX_COMMIT)
    python = _cpu_venv(
        "personaplex",
        {**_CPU_TORCH, **_HUB, "source": PERSONAPLEX_COMMIT},
        ["accelerate==1.10.1", "huggingface_hub==0.34.4"],
        source / "moshi",
    )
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
    if not _opus_present():
        raise _Skip("Нет libopus. Kyutai Moshi зависит от sphn и пропущен.")
    weights = MODELS / "moshiko-pytorch-bf16"
    ready = _weights_ready(weights, MOSHI_REPO, MOSHI_REVISION, "model.safetensors")
    if not ready:
        _require_disk(18, "Kyutai Moshi")
    source = _clone_commit(MOSHI_URL, THIRD_PARTY / "moshi", MOSHI_COMMIT)
    python = _cpu_venv(
        "moshi",
        {**_CPU_TORCH, **_HUB, "source": MOSHI_COMMIT},
        ["huggingface_hub==0.34.4"],
        source / "moshi",
    )
    _snapshot(python, MOSHI_REPO, MOSHI_REVISION, weights, "model.safetensors")
    os.environ["BENCH_PYTHON_MOSHI"] = str(python)
    os.environ["BENCH_MOSHI_WEIGHT"] = str(weights / "model.safetensors")
    os.environ["BENCH_MIMI_WEIGHT"] = str(weights / "tokenizer-e351c8d8-checkpoint125.safetensors")
    os.environ["BENCH_MOSHI_TOKENIZER"] = str(weights / "tokenizer_spm_32k_3.model")
    return python


def ensure_qwen25() -> Path:
    """Qwen2.5-Omni-3B в локальный каталог. На CPU адаптер грузит fp32."""
    weights = MODELS / "Qwen2.5-Omni-3B"
    if not _weights_ready(weights, QWEN25_REPO, QWEN25_REVISION, "config.json"):
        _require_disk(12, "Qwen2.5-Omni-3B")
    python = _cpu_venv(
        "qwen25-omni",
        {
            **_CPU_TORCH,
            **_HUB,
            "transformers": "5.2.0",
            "soundfile": "0.13.1",
        },
        [
            "transformers==5.2.0",
            "accelerate==1.10.1",
            "soundfile==0.13.1",
            "huggingface_hub==0.34.4",
        ],
        None,
    )
    _snapshot(python, QWEN25_REPO, QWEN25_REVISION, weights, "config.json")
    os.environ["BENCH_PYTHON_QWEN_OMNI"] = str(python)
    os.environ["BENCH_QWEN_OMNI_MODEL"] = str(weights)
    return weights


def ensure_freeze() -> Path:
    """Клон и веса Freeze-Omni плюс Qwen2-7B-Instruct, как в их README."""
    code = _clone_commit(FREEZE_URL, THIRD_PARTY / "freeze-omni", FREEZE_COMMIT)
    script = code / "bin" / "inference.py"
    if not script.is_file():
        raise PrepareError(f"В клоне Freeze-Omni нет {script}")
    checkpoints = MODELS / "Freeze-Omni"
    llm = MODELS / "Qwen2-7B-Instruct"
    need_disk = not (
        _weights_ready(checkpoints, FREEZE_REPO, FREEZE_REVISION, "checkpoints/server.json")
        and _weights_ready(llm, QWEN2_REPO, QWEN2_REVISION, "config.json")
    )
    if need_disk:
        _require_disk(28, "Freeze-Omni и Qwen2-7B-Instruct")
    python = _cpu_venv(
        "freeze-omni",
        {
            **_CPU_TORCH,
            "pip": "25.2",
            "transformers": "4.45.2",
            "huggingface_hub": "0.34.4",
            "source": FREEZE_COMMIT,
        },
        [
            "transformers==4.45.2",
            "huggingface_hub==0.34.4",
            "soundfile==0.12.1",
            "PyYAML==6.0.2",
            "librosa==0.10.2.post1",
            "silero-vad==5.1.2",
        ],
        None,
    )
    _snapshot(python, FREEZE_REPO, FREEZE_REVISION, checkpoints, "checkpoints/server.json")
    _snapshot(python, QWEN2_REPO, QWEN2_REVISION, llm, "config.json")
    os.environ["BENCH_PYTHON_FREEZE"] = str(python)
    os.environ["BENCH_FREEZE_ROOT"] = str(code)
    os.environ["BENCH_FREEZE_MODEL"] = str(checkpoints / "checkpoints")
    os.environ["BENCH_FREEZE_LLM"] = str(llm)
    return code


def _cpu_venv(name: str, marker: dict[str, str], packages: list[str], local_package: Path | None) -> Path:
    python = _venv_python(VENVS / name)
    path = _venv_marker(python)
    if _marker_matches(path, marker):
        _snapshot_python_packages(name, python)
        return python
    _pip(python, ["install", "pip==25.2"], timeout=600)
    _pip(
        python,
        ["install", "torch==2.8.0", "torchaudio==2.8.0", "--index-url", TORCH_CPU_INDEX],
        timeout=3600,
    )
    if packages:
        _pip(python, ["install", *packages], timeout=3600)
    if local_package is not None:
        # The upstream package can replace the CPU wheel with another torch build.
        _pip(python, ["install", str(local_package)], timeout=3600)
        _pip(
            python,
            ["install", "torch==2.8.0", "torchaudio==2.8.0", "--index-url", TORCH_CPU_INDEX],
            timeout=3600,
        )
    _write_marker(path, marker)
    _snapshot_python_packages(name, python)
    return python


def _require_disk(minimum_gib: float, label: str) -> None:
    try:
        free_gib = shutil.disk_usage(MODELS).free / (1024 ** 3)
    except OSError as exc:
        raise _Skip(f"Не удалось проверить свободное место для {label}: {exc}") from exc
    if free_gib < minimum_gib:
        raise _Skip(
            f"Свободно на диске {free_gib:.1f} GiB, для {label} нужно не менее {minimum_gib:.0f} GiB; "
            "веса не скачивались"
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
    code = (
        "import json\n"
        "from huggingface_hub import snapshot_download\n"
        f"snapshot_download(repo_id={repo!r}, revision={revision!r}, local_dir={str(root)!r})\n"
        f"with open({str(marker)!r}, 'w', encoding='utf-8') as marker:\n"
        f"    json.dump({{'repo': {repo!r}, 'revision': {revision!r}}}, marker)\n"
        "    marker.write('\\n')\n"
        "    marker.flush()\n"
        "    import os\n"
        "    os.fsync(marker.fileno())\n"
    )
    _check([str(python), "-c", code], timeout=86400)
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

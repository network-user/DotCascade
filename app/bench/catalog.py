"""Матрица прогонов. Один JSON, профили на него только ссылаются."""

from __future__ import annotations

import json
from pathlib import Path

MATRIX_PATH = Path(__file__).with_name("matrix.json")
KINDS = frozenset({
    "cascade", "haru", "personaplex", "moshi", "qwen-omni",
    "qwen3-omni-cpu", "qwen3-omni-gpu", "freeze", "manual", "remote-text",
})


class CatalogError(RuntimeError):
    """Матрица противоречит сама себе."""


def load_catalog(path: Path | None = None) -> dict:
    """Читает матрицу и отказывается от битой ссылки, а не пропускает её."""
    raw = json.loads((path or MATRIX_PATH).read_text(encoding="utf-8"))
    profiles = raw.get("profiles")
    runs = raw.get("runs")
    if not isinstance(profiles, dict) or not isinstance(runs, list):
        raise CatalogError("В матрице нет объектов profiles и runs")
    seen: set[str] = set()
    for run in runs:
        run_id = str(run.get("id") or "")
        kind = str(run.get("kind") or "")
        if not run_id or run_id in seen:
            raise CatalogError(f"Повтор или пустой id прогона: {run_id!r}")
        seen.add(run_id)
        if kind not in KINDS:
            raise CatalogError(f"Неизвестный вид прогона {run_id}: {kind}")
        named = run.get("profiles")
        if not isinstance(named, list) or not named:
            raise CatalogError(f"У прогона {run_id} нет профилей")
        for name in named:
            if name not in profiles:
                raise CatalogError(f"Прогон {run_id} ссылается на неизвестный профиль {name}")
    return raw


# CPU article profile includes the historical speech-to-speech candidates and four cascades.
# Haru F16 is slow and Haru Q4 previously produced non-finite audio; both remain measurable cells.
# Resource and dependency checks still record unsupported Omni, PersonaPlex, Moshi, and Freeze-Omni cells.
CPU_ARTICLE_RUNS = (
    "haru-f16",
    "haru-q8",
    "haru-q4",
    "qwen3-omni-cpu",
    "personaplex",
    "moshi-file",
    "qwen25-omni-3b",
    "freeze-omni",
    "cascade-gigaam-rnnt-qwen4b-ded",
    "cascade-gigaam-ctc-qwen4b-ded",
    "cascade-gigaam-multi-qwen4b-ded",
    "cascade-qwen-asr-qwen4b-ded",
)

# Прогон статьи на RTX 4090 24 ГБ и 128 ГБ RAM. Сначала речь в речь, затем каскад.
# Qwen3-Omni в 24 ГБ целиком не входит: 16 ГиБ остаются на карте, остальные слои в RAM.
GPU_ARTICLE_RUNS = (
    "haru-q8",
    "haru-q6",
    "haru-q5",
    "haru-q4",
    "qwen3-omni-gpu",
    "personaplex",
    "moshi-file",
    "qwen25-omni-3b",
    "freeze-omni",
    "cascade-gigaam-rnnt-qwen4b-silero",
    "cascade-gigaam-ctc-qwen4b-silero",
    "cascade-gigaam-multi-qwen4b-silero",
    "cascade-qwen-asr-qwen4b-silero",
    "cascade-gigaam-rnnt-qwen4b-qwen-voice",
)


def runs_for(catalog: dict, profile: str) -> list[dict]:
    """Прогоны одного профиля в порядке матрицы."""
    if profile not in catalog["profiles"]:
        known = ", ".join(catalog["profiles"])
        raise CatalogError(f"Нет профиля {profile}. В матрице есть: {known}")
    return [run for run in catalog["runs"] if profile in run["profiles"]]


def order_runs(runs: list[dict], run_ids: tuple[str, ...] | None = None) -> list[dict]:
    """Ставит названные id впереди. Остальные сохраняют порядок матрицы."""
    if not run_ids:
        return list(runs)
    rank = {run_id: index for index, run_id in enumerate(run_ids)}
    tail = len(rank)
    return sorted(runs, key=lambda run: rank.get(str(run.get("id") or ""), tail))

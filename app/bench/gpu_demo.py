"""Одна команда демо-прогона gpu-4090 после клона. Сервер не арендует.

Из каталога app:
    python -m bench.gpu_demo
    python -m bench.gpu_demo status
    python -m bench.gpu_demo run --turns <каталог WAV> --card <анкета>

Сборка и загрузка моделей включаются scripts/gpu-demo.sh через BENCH_PREPARE.
"""

from __future__ import annotations

import os

from bench.catalog import GPU_ARTICLE_RUNS
from bench.cpu_prepare import TORCH_CU128_INDEX
from bench import cpu_demo


def main(argv: list[str] | None = None) -> int:
    """Тот же журнал, что у cpu-demo, на профиле RTX 4090."""
    cpu_demo.PROFILE = "gpu-4090"
    cpu_demo.ARTICLE_RUNS = GPU_ARTICLE_RUNS
    cpu_demo.LABEL = "gpu-demo"
    cpu_demo.ARCHIVE_NAME = "gpu-4090-results.zip"
    os.environ["BENCH_ACCEL"] = "vulkan"
    os.environ["BENCH_TORCH_INDEX"] = TORCH_CU128_INDEX
    return cpu_demo.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

"""Команды LowCostGPU по их документации. Этот модуль ничего не арендует.

Управление машиной (CLI, REST) и инференс модели - разные вещи.
CLI поднимает контейнер или serverless-эндпоинт. Модель после этого
говорит по SSH внутри контейнера либо по OpenAI-совместимому URL.
Ключ pg_live_ сюда не подставляется: он остаётся в LOWCOSTGPU_API_KEY.
"""

from __future__ import annotations

# Прайс https://lowcostgpu.com/pricing , снимок, который сверяли 2026-12-03.
# Это не вечная цена. Перед арендой цифра смотрится в консоли ещё раз.
SUGGESTED_GPU = "rtx-3090"
SUGGESTED_VRAM_GB = 24
SUGGESTED_PRICE_PER_HOUR = 0.140
STEP_UP_GPU = "rtx-a6000"
STEP_UP_VRAM_GB = 48
STEP_UP_PRICE_PER_HOUR = 0.330
TEMPLATE = "pytorch"
MIN_HOST_RAM_GB = 64


def volume_argv(name: str, size_gb: int, region: str) -> list[str]:
    """Том с весами. Регион обязан совпасть с регионом машины."""
    return [
        "lowcostgpu", "volume", "create",
        "--name", name,
        "--size", str(size_gb),
        "--region", region,
    ]


def instance_argv(gpu: str, disk_gb: int, volume: str) -> list[str]:
    """Контейнер PyTorch. Режим on-demand в этой команде не передаётся.

    В CLI из документации режима нет, он выбирается в консоли.
    В REST то же поле называется type и для обычной аренды равно od.
    Interruptible вдвое дешевле и может получить SIGTERM посреди прогона.
    """
    return [
        "lowcostgpu", "launch",
        "--gpu", gpu,
        "--template", TEMPLATE,
        "--disk", str(disk_gb),
        "--volume", volume,
        "--json",
    ]


def endpoint_argv(name: str, gpu: str, model: str) -> list[str]:
    """Serverless vLLM. Это только текст, не Haru и не speech-to-speech."""
    return [
        "lowcostgpu", "endpoint", "create",
        "--name", name,
        "--template", "vllm",
        "--gpu", gpu,
        "--min", "0",
        "--max", "1",
        "--env", f"MODEL={model}",
    ]


def plan_text() -> str:
    """Текст плана без сетевых вызовов и без ключа."""
    volume = volume_argv("speech-weights", 200, "<регион машины>")
    instance = instance_argv(
        SUGGESTED_GPU,
        80,
        "speech-weights:/root/.cache/huggingface",
    )
    step_up = instance_argv(
        STEP_UP_GPU,
        80,
        "speech-weights:/root/.cache/huggingface",
    )
    endpoint = endpoint_argv("ded-text", SUGGESTED_GPU, "<id модели Hugging Face>")
    return "\n".join([
        "LowCostGPU: инференс на стороне, две разные формы.",
        "",
        "1. Контейнер с видеокартой. Сюда ставятся Haru, каскад и чужие speech-to-speech.",
        f"   Карта по умолчанию: {SUGGESTED_GPU}, {SUGGESTED_VRAM_GB} ГБ, "
        f"около ${SUGGESTED_PRICE_PER_HOUR:.3f}/час на листе 2026-12-03.",
        f"   Если веса не влезли: {STEP_UP_GPU}, {STEP_UP_VRAM_GB} ГБ, "
        f"около ${STEP_UP_PRICE_PER_HOUR:.3f}/час.",
        f"   В фильтре консоли оперативная память хоста не меньше {MIN_HOST_RAM_GB} ГБ.",
        "   Оффер с 24 ГБ RAM не брать: файл модели грузится через оперативную память хоста.",
        "   Шаблон pytorch (CUDA 12.8, SSH, Jupyter). Режим On-demand, не Interruptible.",
        "   Драйвер в контейнер не ставить, его даёт хост.",
        "   Том:",
        "   " + " ".join(volume),
        "   Запуск:",
        "   " + " ".join(instance),
        "   Если 24 ГБ видеопамяти мало, та же команда на старшую карту:",
        "   " + " ".join(step_up),
        "   Дальше SSH, nvidia-smi, и уже на машине:",
        "   python -m bench run --profile gpu-instance --turns <wav> --card <json> --out out/bench/gpu",
        "   После прогона: lowcostgpu stop <id>. Destroy сотрёт диск инстанции, том останется.",
        "",
        "2. Serverless-эндпоинт. Это URL текстовой модели, не место для Haru.",
        "   vLLM говорит OpenAI chat/completions. Речь туда не отправляется.",
        "   " + " ".join(endpoint),
        "   Домашний прогон смотрит на выданный https://…/v1 через переменные",
        "   BENCH_LLM_BASE, BENCH_LLM_MODEL и BENCH_LLM_KEY.",
        "   Ключ LOWCOSTGPU_API_KEY нужен только CLI, который арендует.",
        "   В репозиторий и в results.jsonl его не пишут.",
        "   Профиль: python -m bench run --profile gpu-serverless --turns <wav> --card <json> --out out/bench/text",
        "",
        "REST https://lowcostgpu.com/v1/instances управляет машиной и модель не считает.",
        "Скрипт прогона после SSH к этому API не обращается.",
    ])

"""Командные строки чужих программ. Сами программы здесь не запускаются."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def ded_persona(card: dict) -> str:
    """Короткая карточка для моделей, у которых нет system.txt каскада."""
    return (
        "Ты Дед Мороз. Говоришь по-русски, тепло, живо и коротко, одно или два предложения. "
        f"Ребёнка зовут {card['name'].strip()}. Про ребёнка знаешь только это: {card['facts'].strip()}. "
        f"Подарок один: {card['gift'].strip()}. Другой не обещай. "
        "Подхвати то, что ребёнок только что сказал. Если в анкете девочка, говори про неё. "
        "Не спрашивай адрес, не зови в гости и не проси открыть дверь."
    )


def python_bin(env_name: str) -> str:
    """Интерпретатор конкретного окружения, если оно задано, иначе текущий."""
    chosen = os.environ.get(env_name, "").strip() or os.environ.get("BENCH_PYTHON", "").strip()
    return chosen or sys.executable


def talk_argv(
    speech: str,
    model: str,
    wav: Path,
    out_wav: Path,
    card: dict,
    device: str,
    max_seconds: int,
) -> list[str]:
    """speech talk на один WAV ребёнка.

    Память Haru живёт внутри одного запуска. Предыдущие реплики сюда не переносятся.
    --max-seconds держит короткий KV: это одна фраза, не часовой разговор.
    """
    return [
        speech,
        "talk",
        model,
        "--device",
        device,
        "--max-seconds",
        str(max_seconds),
        "--persona",
        ded_persona(card),
        "--name",
        "Дед Мороз",
        "--gender",
        "male",
        "--other-name",
        card["name"].strip(),
        "--relationship",
        "Добрый волшебный друг ребёнка",
        "--situation",
        "Тёплый новогодний звонок с ребёнком.",
        "--speak-first=false",
        "-o",
        str(out_wav),
        str(wav),
    ]


def personaplex_argv(wav: Path, out_wav: Path, out_text: Path, card: dict, device: str) -> list[str]:
    """Офлайн PersonaPlex: весь WAV считается речью пользователя.

    --cpu-offload есть в их CLI и нужен на машине без видеокарты.
    Голос берётся из BENCH_PERSONAPLEX_VOICE, если автор его скачал.
    """
    argv = [
        python_bin("BENCH_PYTHON_PERSONAPLEX"),
        "-m",
        "moshi.offline",
        "--input-wav",
        str(wav),
        "--output-wav",
        str(out_wav),
        "--output-text",
        str(out_text),
        "--text-prompt",
        ded_persona(card),
        "--device",
        device,
    ]
    if device == "cpu":
        argv.append("--cpu-offload")
    voice = os.environ.get("BENCH_PERSONAPLEX_VOICE", "").strip()
    if voice:
        argv.extend(["--voice-prompt", voice])
    return argv


def moshi_argv(wav: Path, out_wav: Path, device: str) -> list[str]:
    """Файл через moshi-inference.

    Пакет по умолчанию размножает вход на batch 8. Для одной реплики это и лишняя
    память, и восемь копий ответа, поэтому размер батча зафиксирован единицей.
    """
    return [
        python_bin("BENCH_PYTHON_MOSHI"),
        "-m",
        "moshi.run_inference",
        "--device",
        device,
        "--batch-size",
        "1",
        "--hf-repo",
        "kyutai/moshiko-pytorch-bf16",
        str(wav),
        str(out_wav),
    ]


def qwen_argv(wav: Path, out_wav: Path, card: dict) -> list[str]:
    """Адаптер Qwen2.5-Omni из этого репозитория, модель по умолчанию 3B."""
    adapter = Path(__file__).resolve().parent / "adapters" / "qwen_omni.py"
    argv = [
        python_bin("BENCH_PYTHON_QWEN_OMNI"),
        str(adapter),
        "--in",
        str(wav),
        "--out",
        str(out_wav),
        "--system",
        ded_persona(card),
    ]
    model = os.environ.get("BENCH_QWEN_OMNI_MODEL", "").strip()
    if model:
        argv.extend(["--model", model])
    return argv


def freeze_argv(root: Path, wav: Path, out_wav: Path) -> list[str]:
    """Официальный bin/inference.py. Другого входа у этого репозитория скрипт не ищет."""
    return [
        python_bin("BENCH_PYTHON_FREEZE"),
        str(root / "bin" / "inference.py"),
        "--input_wav",
        str(wav),
        "--output_wav",
        str(out_wav),
    ]

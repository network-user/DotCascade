"""Командные строки чужих программ. Сами программы здесь не запускаются."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path


def ded_persona(card: dict) -> str:
    """Короткая карточка для моделей, у которых нет system.txt каскада."""
    return (
        "Ты Дед Мороз. По-русски, тепло и живо, одно или два предложения. "
        f"Ребёнка зовут {card['name'].strip()}. На приветствие скажи «Хо-хо-хо», "
        "что наблюдал весь год, что ребёнок слушался родителей и хорошо себя вёл, "
        "и один раз спроси, какой подарок хочет. "
        f"Про ребёнка знаешь только это: {card['facts'].strip()}. "
        f"Подарок один: {card['gift'].strip()}. Другой не обещай. "
        "Отвечай на последние слова ребёнка и не повторяй свою прошлую фразу. "
        "На прощание попрощайся. Если в анкете девочка, говори про неё. "
        "Не спрашивай адрес, не зови в гости и не проси открыть дверь."
    )


# Six earlier turns keep the prompt bounded. A line longer than this is cut, not summarized.
_HISTORY_TURNS = 6
_HISTORY_CHARS = 160
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_LOG_LINE = re.compile(
    r"^(?:\[(?:info|warn|warning|err|error)\]|Info:|Warning:|UserWarning:|warnings\.warn|"
    r"Код выхода\b|Traceback\b|Process timed out\b)",
    re.IGNORECASE,
)


def _clip_line(text: str) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= _HISTORY_CHARS:
        return cleaned
    return cleaned[:_HISTORY_CHARS].rstrip()


def _usable_answer(text: str) -> str:
    """Spoken text only. A log line or a process failure is not a reply."""
    kept: list[str] = []
    for line in text.replace("\x00", "").splitlines():
        plain = _ANSI.sub("", line).strip()
        if not plain or _LOG_LINE.match(plain):
            continue
        kept.append(plain)
    return " ".join(" ".join(kept).split())


def _history_block(history: list[tuple[str, str]] | None) -> str:
    """Earlier child and model lines. The current utterance stays in the audio file."""
    if not history:
        return ""
    pairs: list[tuple[str, str]] = []
    for child, answer in history:
        child_line = _clip_line(str(child or ""))
        answer_line = _clip_line(_usable_answer(str(answer or "")))
        if not child_line and not answer_line:
            continue
        pairs.append((child_line, answer_line))
    pairs = pairs[-_HISTORY_TURNS:]
    if not pairs:
        return ""
    lines = ["Что уже сказано:"]
    for child_line, answer_line in pairs:
        if child_line:
            lines.append(f"Ребёнок: {child_line}")
        if answer_line:
            lines.append(f"Дед Мороз: {answer_line}")
    return "\n".join(lines)


def _prompt_with_history(card: dict, history: list[tuple[str, str]] | None) -> str:
    persona = ded_persona(card)
    block = _history_block(history)
    if not block:
        return persona
    return persona + "\n" + block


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
    Карточка написана по-русски. Haru не принимает language=auto вместе с полями карточки.
    """
    language = str(card.get("language") or "ru").strip() or "ru"
    return [
        speech,
        "talk",
        model,
        "--device",
        device,
        "--language",
        language,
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


def haru_worker_argv(
    speech: str,
    model: str,
    card: dict,
    device: str,
    max_seconds: int,
) -> list[str]:
    """Один воркер на весь разговор. Язык карточки обязателен, как и у speech talk."""
    language = str(card.get("language") or "ru").strip() or "ru"
    return [
        speech,
        "worker",
        model,
        "--device",
        device,
        "--language",
        language,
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
    ]


def personaplex_argv(
    wav: Path,
    out_wav: Path,
    out_text: Path,
    card: dict,
    device: str,
    *,
    history: list[tuple[str, str]] | None = None,
) -> list[str]:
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
        _prompt_with_history(card, history),
        "--device",
        device,
    ]
    if device == "cpu":
        argv.append("--cpu-offload")
    voice = os.environ.get("BENCH_PERSONAPLEX_VOICE", "").strip()
    if voice:
        argv.extend(["--voice-prompt", voice])
    voice_dir = os.environ.get("BENCH_PERSONAPLEX_VOICE_DIR", "").strip()
    if voice_dir:
        argv.extend(["--voice-prompt-dir", voice_dir])
    weights = os.environ.get("BENCH_PERSONAPLEX_DIR", "").strip()
    if weights:
        root = Path(weights)
        argv.extend([
            "--moshi-weight",
            str(root / "model.safetensors"),
            "--mimi-weight",
            str(root / "tokenizer-e351c8d8-checkpoint125.safetensors"),
            "--tokenizer",
            str(root / "tokenizer_spm_32k_3.model"),
        ])
    return argv


def moshi_argv(wav: Path, out_wav: Path, device: str) -> list[str]:
    """Файл через moshi-inference.

    Пакет по умолчанию размножает вход на batch 8. Для одной реплики это и лишняя
    память, и восемь копий ответа, поэтому размер батча зафиксирован единицей.
    """
    # torch.compile raises on Python 3.14 before it honors TORCHDYNAMO_DISABLE.
    # The launcher replaces it, then runs moshi.run_inference with these flags.
    launcher = Path(__file__).resolve().parent / "adapters" / "moshi_cpu.py"
    argv = [
        python_bin("BENCH_PYTHON_MOSHI"),
        str(launcher),
        "--device",
        device,
        "--batch-size",
        "1",
    ]
    weight = os.environ.get("BENCH_MOSHI_WEIGHT", "").strip()
    mimi = os.environ.get("BENCH_MIMI_WEIGHT", "").strip()
    tokenizer = os.environ.get("BENCH_MOSHI_TOKENIZER", "").strip()
    if weight and mimi and tokenizer:
        argv.extend([
            "--moshi-weight", weight,
            "--mimi-weight", mimi,
            "--tokenizer", tokenizer,
        ])
    else:
        argv.extend(["--hf-repo", "kyutai/moshiko-pytorch-bf16"])
    argv.extend([str(wav), str(out_wav)])
    return argv


def qwen_argv(
    wav: Path,
    out_wav: Path,
    card: dict,
    *,
    history: list[tuple[str, str]] | None = None,
) -> list[str]:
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
        _prompt_with_history(card, history),
    ]
    model = os.environ.get("BENCH_QWEN_OMNI_MODEL", "").strip()
    if model:
        argv.extend(["--model", model])
    return argv


def freeze_argv(root: Path, wav: Path, out_wav: Path) -> list[str]:
    """Официальный bin/inference.py. Другого входа у этого репозитория скрипт не ищет."""
    model = os.environ.get("BENCH_FREEZE_MODEL", "").strip() or str(root / "checkpoints")
    llm = os.environ.get("BENCH_FREEZE_LLM", "").strip() or str(root / "Qwen2-7B-Instruct")
    return [
        python_bin("BENCH_PYTHON_FREEZE"),
        str(root / "bin" / "inference.py"),
        "--model_path",
        model,
        "--llm_path",
        llm,
        "--input_wav",
        str(wav),
        "--output_wav",
        str(out_wav),
        "--top_p",
        "0.8",
        "--top_k",
        "20",
        "--temperature",
        "0.8",
    ]

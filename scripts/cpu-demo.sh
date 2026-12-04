#!/usr/bin/env bash
# Один CPU-прогон статьи после git clone.
# Спрашивает Telegram и необязательный HF_TOKEN, собирает speech.cpp и llama.cpp,
# качает веса, сначала гоняет речь в речь, затем каскад, и шлёт архив частями.
# status только печатает out/bench/status.json и ничего не качает.
# Вызов: bash scripts/cpu-demo.sh [run|status]
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

cmd="${1:-run}"

if [[ "$cmd" == "run" ]]; then
    if command -v apt-get >/dev/null 2>&1; then
        missing=()
        command -v cmake >/dev/null 2>&1 || missing+=(cmake)
        command -v g++ >/dev/null 2>&1 || missing+=(g++)
        command -v git >/dev/null 2>&1 || missing+=(git)
        command -v curl >/dev/null 2>&1 || missing+=(curl)
        command -v pkg-config >/dev/null 2>&1 || missing+=(pkg-config)
        if ! pkg-config --exists opus 2>/dev/null; then
            missing+=(libopus-dev)
        fi
        if ! python3 -c "import venv" >/dev/null 2>&1; then
            missing+=(python3-venv)
        fi
        if [[ ${#missing[@]} -gt 0 ]]; then
            echo "Не хватает пакетов: ${missing[*]}"
            if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
                sudo -n apt-get update || true
                sudo -n apt-get install -y build-essential cmake git curl pkg-config libopus-dev python3-venv python3-pip || echo "apt не поставил пакеты. Шаг сборки запишет, чего не хватило."
            else
                echo "От root: apt-get install -y build-essential cmake git curl pkg-config libopus-dev python3-venv python3-pip"
            fi
        fi
    fi
    if [[ -t 0 ]]; then
        if [[ -z "${TELEGRAM_BOT_TOKEN:-}" || -z "${TELEGRAM_CHAT_ID:-}" ]]; then
            echo "Telegram. Пустой ответ оставляет отправку выключенной."
            read -r -p "Токен бота: " TELEGRAM_BOT_TOKEN || true
            read -r -p "Id чата (в личке с ботом это id пользователя): " TELEGRAM_CHAT_ID || true
            export TELEGRAM_BOT_TOKEN TELEGRAM_CHAT_ID
        fi
        if [[ -z "${HF_TOKEN:-}" ]]; then
            echo "Hugging Face нужен только для PersonaPlex."
            echo "Сначала прими лицензию https://huggingface.co/nvidia/personaplex-7b-v1"
            read -r -s -p "HF_TOKEN (пусто — пропустить PersonaPlex): " HF_TOKEN || true
            echo
            export HF_TOKEN
        fi
    fi
    if [[ -z "${BENCH_PERSONAPLEX_VOICE:-}" ]]; then
        export BENCH_PERSONAPLEX_VOICE="NATM1.pt"
    fi
    export BENCH_PREPARE=1
    export BENCH_SEND_ARCHIVE=1
    export DOTCASCADE_NO_OPEN=1
    export SPEECH_MODEL_DIR="$root/models"
fi

cd "$root/app"
if command -v python3 >/dev/null 2>&1; then
    exec python3 -m bench.cpu_demo "$@"
fi
exec python -m bench.cpu_demo "$@"

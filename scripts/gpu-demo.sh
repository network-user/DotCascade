#!/usr/bin/env bash
# Один GPU-прогон статьи после git clone.
# Цель: Timeweb, Intel Core i9-14900KS, 128 ГБ RAM, RTX 4090 24 ГБ.
# Прайс на 2026-12-04: 79,29 ₽/час, 58 040 ₽/мес. Скрипт сервер не арендует.
# speech.cpp и llama.cpp собираются с Vulkan. PyTorch speech-to-speech берёт CUDA-колесо.
# Серверы каскада поднимает уже сам прогон, перед первой каскадной ячейкой.
# После вопросов про токены вывод пишется ещё и в out/bench/gpu-setup.log.
# На терминале спрашивает токен бота, id чата и HF_TOKEN, если их ещё нет в окружении.
# Вызов: bash scripts/gpu-demo.sh [run|status]
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

cmd="run"
case "${1:-}" in
    "") ;;
    status) cmd="status" ;;
    run) ;;
    -h|--help) cmd="help" ;;
    -*) ;;
    *)
        echo "Usage: bash scripts/gpu-demo.sh [run|status] [options]" >&2
        exit 2
        ;;
esac

if [[ "$cmd" == "run" ]]; then
    if [[ -t 0 ]]; then
        if [[ -z "${TELEGRAM_BOT_TOKEN:-}" ]]; then
            reply=""
            read -r -s -p "Токен бота (пустая строка отключает Telegram): " reply || true
            echo
            export TELEGRAM_BOT_TOKEN="$reply"
        fi
        if [[ -z "${TELEGRAM_CHAT_ID:-}" ]]; then
            reply=""
            read -r -p "Id чата (в личке с ботом это id пользователя, пустая строка отключает Telegram): " reply || true
            export TELEGRAM_CHAT_ID="$reply"
        fi
        if [[ -z "${HF_TOKEN:-}" ]]; then
            reply=""
            read -r -s -p "HF_TOKEN (пустая строка пропускает PersonaPlex): " reply || true
            echo
            export HF_TOKEN="$reply"
        fi
        unset reply
    fi
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
        echo "gpu-demo: нет nvidia-smi. Драйвер NVIDIA скрипт не ставит: на образе Timeweb с GPU он уже должен быть." >&2
        exit 1
    fi
    largest=0
    # Память - последнее поле: в имени карты тоже бывает запятая.
    while IFS= read -r line; do
        mem="${line##*,}"
        mem="${mem// /}"
        name="${line%,*}"
        echo "gpu-demo: ${name}, ${mem} MiB"
        if [[ "$mem" =~ ^[0-9]+$ ]] && (( mem > largest )); then
            largest=$mem
        fi
    done < <(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits)
    if (( largest < 20480 )); then
        echo "gpu-demo: карта меньше 20 ГиБ. Qwen3-Omni будет skipped, остальные ячейки идут."
    fi
    collect_missing() {
        missing=()
        command -v cmake >/dev/null 2>&1 || missing+=(cmake)
        command -v g++ >/dev/null 2>&1 || missing+=(g++)
        command -v git >/dev/null 2>&1 || missing+=(git)
        command -v curl >/dev/null 2>&1 || missing+=(curl)
        command -v ffmpeg >/dev/null 2>&1 || missing+=(ffmpeg)
        command -v ffprobe >/dev/null 2>&1 || missing+=(ffprobe)
        if ! { command -v pkg-config >/dev/null 2>&1 && pkg-config --exists opus; } && [[ ! -f /usr/include/opus/opus.h ]]; then
            missing+=(pkg-config libopus-dev)
        fi
        if [[ ! -f /usr/include/vulkan/vulkan.h ]]; then
            missing+=(libvulkan-dev libvulkan1)
        fi
        if ! python3 -c "import venv" >/dev/null 2>&1; then
            missing+=(python3-venv)
        fi
        sndfile_ok=0
        if ldconfig -p 2>/dev/null | grep -q 'libsndfile\.so\.1'; then
            sndfile_ok=1
        fi
        for candidate in /usr/lib/x86_64-linux-gnu/libsndfile.so.1 /usr/lib/aarch64-linux-gnu/libsndfile.so.1 /usr/lib64/libsndfile.so.1; do
            if [[ -e "$candidate" ]]; then
                sndfile_ok=1
            fi
        done
        if [[ "$sndfile_ok" -eq 0 ]]; then
            missing+=(libsndfile1)
        fi
    }
    apt_packages="build-essential cmake git curl ffmpeg python3-venv python3-pip pkg-config libopus-dev libsndfile1 libvulkan1 libvulkan-dev vulkan-tools"
    collect_missing
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "Не хватает пакетов: ${missing[*]}"
        if command -v apt-get >/dev/null 2>&1; then
            install_cmd="export DEBIAN_FRONTEND=noninteractive; apt-get update && apt-get install -y ${apt_packages}"
            if [[ "$(id -u)" -eq 0 ]]; then
                bash -c "$install_cmd" || echo "apt could not install packages."
            elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
                sudo -n bash -c "$install_cmd" || echo "apt could not install packages."
            else
                echo "От root: apt-get install -y ${apt_packages}"
            fi
        fi
        collect_missing
        if [[ ${#missing[@]} -gt 0 ]]; then
            echo "gpu-demo: после установки всё ещё нет: ${missing[*]}" >&2
            exit 1
        fi
    fi
    if ! command -v glslc >/dev/null 2>&1; then
        version="1.4.357.0"
        sdk_root="$root/out/bench/third_party/vulkansdk"
        mkdir -p "$sdk_root"
        if [[ ! -f "$sdk_root/$version/setup-env.sh" ]]; then
            archive="$sdk_root/vulkansdk-linux-x86_64-${version}.tar.xz"
            curl -L --fail -o "$archive" "https://sdk.lunarg.com/sdk/download/${version}/linux/vulkansdk-linux-x86_64-${version}.tar.xz"
            tar -xJf "$archive" -C "$sdk_root"
        fi
        # shellcheck disable=SC1091
        source "$sdk_root/$version/setup-env.sh"
    fi
    if ! command -v glslc >/dev/null 2>&1; then
        echo "gpu-demo: нет glslc. Сборка Vulkan его требует." >&2
        exit 1
    fi
    export BENCH_PREPARE=1
    export BENCH_SEND_ARCHIVE=1
    export BENCH_ACCEL=vulkan
    export BENCH_TORCH_INDEX="https://download.pytorch.org/whl/cu128"
    export DOTCASCADE_NO_OPEN=1
    export SPEECH_MODEL_DIR="$root/models"
fi

cd "$root/app"
mkdir -p "$root/out/bench"
# Токены уже спрошены выше и в этот файл не попадают.
log="$root/out/bench/gpu-setup.log"
if [[ "$cmd" != "run" ]]; then
    log="$root/out/bench/gpu-status.log"
fi
set +e
if command -v python3 >/dev/null 2>&1; then
    python3 -m bench.gpu_demo "$@" 2>&1 | tee -a "$log"
    code=${PIPESTATUS[0]}
else
    python -m bench.gpu_demo "$@" 2>&1 | tee -a "$log"
    code=${PIPESTATUS[0]}
fi
exit "$code"

#!/usr/bin/env bash
# Один CPU-прогон статьи после git clone.
# Машина этого прогона: Ubuntu 26.04, AMD EPYC-Rome, 8 ядер, 62 ГБ RAM, 200 ГБ NVMe, без видеокарты.
# Профиль в матрице остаётся cpu-i5. 22.04 и 24.04 тоже годятся: нужен glibc 2.34 или новее.
# Qwen3-Omni на 64 ГБ не скачивается. Не запускать scripts/gpu-demo.sh.
# На терминале спрашивает токен бота, id чата и HF_TOKEN, если их ещё нет в окружении.
# Пустой Telegram оставляет отправку выключенной.
# The CPU profile includes three Haru variants, five other speech-to-speech models, and four cascades.
# Existing resource preflights record unsupported Omni, PersonaPlex, Moshi, and Freeze-Omni cells.
# Собирает CPU stack, получает модели перед своей ячейкой, снимает уже отработавшие,
# если на диске тесно, прогоняет все статьи и сохраняет архив.
# Без --turns берёт уже лежащие заготовки out/bench/sources/kseniya (wav и txt), десять реплик.
# Пустую kseniya не синтезирует. BENCH_CALLS=all добавляет drama-3, Снегурочку и Снеговика.
# drama-3 пишет на этой машине, пока серверы не занимают память.
# Снегурочка и Снеговик синтезируются своими репликами голосом kseniya, готовый wav с тем же текстом пропускается.
# Штатный архив содержит склейку dialogue-kseniya.wav. С all добавляются остальные звонки.
# status только печатает out/bench/status.json и ничего не качает.
# Вызов из корня, внутри tmux: bash scripts/cpu-demo.sh [run|status]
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
        echo "Usage: bash scripts/cpu-demo.sh [run|status] [options]" >&2
        exit 2
        ;;
esac

if [[ "$cmd" == "run" ]]; then
    # Без терминала вопросы не задаются: значения остаются теми, что уже в окружении.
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
    apt_packages="build-essential cmake git curl ffmpeg python3-venv python3-pip pkg-config libopus-dev libsndfile1"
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
            echo "cpu-demo: после установки всё ещё нет: ${missing[*]}" >&2
            exit 1
        fi
    fi
    export BENCH_PREPARE=1
    export BENCH_SEND_ARCHIVE=1
    export DOTCASCADE_NO_OPEN=1
    export SPEECH_MODEL_DIR="$root/models"
fi

cd "$root/app"
mkdir -p "$root/out/bench"
# Токены уже спрошены выше и в этот файл не попадают.
log="$root/out/bench/cpu-setup.log"
if [[ "$cmd" != "run" ]]; then
    log="$root/out/bench/cpu-status.log"
fi
set +e
if command -v python3 >/dev/null 2>&1; then
    python3 -m bench.cpu_demo "$@" 2>&1 | tee -a "$log"
    code=${PIPESTATUS[0]}
else
    python -m bench.cpu_demo "$@" 2>&1 | tee -a "$log"
    code=${PIPESTATUS[0]}
fi
exit "$code"

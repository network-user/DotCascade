# CPU article benchmark

## Input recordings

The prepared synthetic recordings are in `out/bench/sources/kseniya/01.wav` through `10.wav`. Their reference text is beside each WAV as a `.txt` file. The source phrases live in `app/bench/sources/lines.json`, and `app/bench/make_sources.py` creates the recordings. They are adult Silero voices with pitch adjustment, not child recordings.

The default card is `app/bench/demo-card.json`. `persona/call.json` is not used or overwritten by the CPU article run.

`scripts/cpu-demo.sh` accepts WAV, FLAC, MP3, M4A, AAC, OGG and OPUS files. Pass a directory with `--turns` for ordered independent files in one conversation. Pass a single file to run local Silero VAD and split a long recording into turns; `--no-vad` keeps a single file whole. `--vad-split` also enables VAD for a directory containing exactly one audio file. An optional JSON manifest can group turns into multiple conversations:

```json
{
  "conversations": [
    {
      "conversation_id": "call-01",
      "turns": [
        {"audio": "child/01.m4a", "reference_text": "Привет"},
        {"audio": "child/02.wav", "reference_text": "Как дела?"}
      ]
    }
  ]
}
```

Example:

```sh
bash scripts/cpu-demo.sh run --turns /data/calls/call-01.mp3 --card app/bench/demo-card.json
```

Input audio is copied into a unique run folder and normalized to mono 24 kHz PCM16. The original files are left untouched. `ffmpeg` and `ffprobe` are required. The input manifest records the original format, codec, duration, channels, hashes, reference text and VAD offsets. VAD requires the local `speech` executable and the `silero-vad` GGUF model.

## CPU runs

One command starts the CPU stack, prepares inputs, runs every eligible article cell and writes a unique output folder at `out/bench/runs/<run_id>/`:

1. Haru 4B Q8_0 speech-to-speech.
2. Haru 4B Q4_K speech-to-speech.
3. Qwen3-Omni 30B-A3B speech-to-speech, conditional on preflight.
4. GigaAM v4 RNN-T, Qwen3-4B Q4, Silero `eugene`.
5. GigaAM v4 CTC, Qwen3-4B Q4, Silero `eugene`.
6. GigaAM Multilingual v2 RNN-T, Qwen3-4B Q4, Silero `eugene`.
7. Qwen3-ASR 0.6B, Qwen3-4B Q4, Silero `eugene`.

The four cascades keep context across turns within each conversation. Haru handles each WAV independently. Qwen3-Omni only downloads after the host has at least 128 GiB total RAM, 96 GiB available RAM and 100 GiB free disk. On the current 64 GiB i5 profile it records a per-turn `skipped` result and downloads no Omni weights.

The shell script does not prompt for credentials. Telegram reporting is enabled only when both `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are supplied in the environment. Failed cells are recorded as `unavailable` or `error`, the remaining cells continue, and the final exit code is non-zero when a cell is unavailable or fails. A resource-preflight `skipped` Qwen3-Omni cell does not fail the CPU profile. The script does not rent a GPU or contact LowCostGPU.

## Results

`results.jsonl` is appended and synced after every completed turn. `results.csv` and `summary.md` are refreshed alongside it. The folder also contains `run.json`, `host.json`, `servers.json`, `status.json`, normalized input audio, the input manifest, generated reply WAV files, per-process stdout and stderr logs, VAD and FFmpeg logs, preparation/server logs and package snapshots for the cascade and Qwen3-Omni virtual environments. The Qwen3-Omni batch writes `qwen3-omni-cpu/batch-metrics.json` with model-load time, total batch time, process status and peak RSS.

Rows include run and conversation IDs, model and turn, status, input/output text, elapsed time, RTFx, peak process RSS where Linux exposes it, input and output durations, input and output hashes, source format and codec, sample rate, channel count, VAD offsets, exit code, error type and log paths. `out/bench/status.json` shows progress for the latest run.

No WER or subjective speech-quality score is inferred from generated text. Reference text is stored where supplied so article analysis can compare it later. Real recordings without reference transcripts remain usable for qualitative analysis and timing only.

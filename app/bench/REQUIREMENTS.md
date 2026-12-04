# CPU article benchmark

## Input recordings

The prepared synthetic recordings are in `out/bench/sources/kseniya/01.wav` through `10.wav`. Their reference text is beside each WAV as a `.txt` file. The source phrases live in `app/bench/sources/lines.json`, and `app/bench/make_sources.py` creates the recordings. They are adult Silero voices with pitch adjustment, not child recordings. The ten turns are one call, and each line stands alone. It names its own subject and asks for one reply: a greeting, her name, whether he is real, the old doll, kindergarten, and a Barbie with a pink dress and pink shoes. A line does not depend on what Ded Moroz said before it. The article run uses this one voice so the models are compared on the same child.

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
4. NVIDIA PersonaPlex, if `HF_TOKEN` is set and `libopus` is installed.
5. Kyutai Moshi, file mode, batch size 1.
6. Qwen2.5-Omni 3B.
7. Freeze-Omni with Qwen2-7B-Instruct. Its official script calls CUDA.
8. GigaAM v4 RNN-T, Qwen3-4B Q4, Silero `eugene`.
9. GigaAM v4 CTC, Qwen3-4B Q4, Silero `eugene`.
10. GigaAM Multilingual v2 RNN-T, Qwen3-4B Q4, Silero `eugene`.
11. Qwen3-ASR 0.6B, Qwen3-4B Q4, Silero `eugene`.

The four cascades keep context across turns within each conversation. Haru and the other speech-to-speech cells handle each WAV independently. Qwen3-Omni downloads only after the host has at least 128 GiB total RAM and 96 GiB available RAM, and only just before its cell if at least 100 GiB is free. On the current 64 GiB i5 profile it records a per-turn `skipped` result and downloads no Omni weights. PersonaPlex is `skipped` without `HF_TOKEN` or `libopus`. Moshi is `skipped` without `libopus`. Each heavy speech-to-speech model is downloaded immediately before its own cell. If free space is below that download's budget, or below 8 GiB before any later cell, weights and virtual environments of cells that have already finished are deleted. Qwen3-4B, Silero, GigaAM, Qwen3-ASR, the cascade environment, llama.cpp and the result files stay. If the disk is still short after that, the cell is `skipped` and its weights are not downloaded. A `skipped` cell does not fail the profile.

On a terminal, `bash scripts/cpu-demo.sh` asks for a missing Telegram bot token, chat id and `HF_TOKEN` before it installs packages. The token prompts do not echo. An empty Telegram answer leaves reporting off. An empty `HF_TOKEN` skips PersonaPlex. A run without a terminal does not ask and keeps the values already in the environment. Telegram reporting stays enabled only when both `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are set. `HF_TOKEN` is required only for PersonaPlex. Failed cells are recorded as `unavailable` or `error`, the remaining cells continue, and the final exit code is non-zero when a cell is unavailable or fails. Freeze-Omni is still launched on a CPU host; the official entry point calls CUDA, so that cell can finish as `error` after the weights are downloaded. The script does not rent a GPU or contact LowCostGPU.

## Results

`results.jsonl` is appended and synced after every completed turn. `results.csv` and `summary.md` are refreshed alongside it. The folder also contains `run.json`, `host.json`, `servers.json`, `status.json`, normalized input audio, the input manifest, generated reply WAV files, per-process stdout and stderr logs, VAD and FFmpeg logs, preparation/server logs and package snapshots for the cascade, Qwen3-Omni and speech-to-speech virtual environments. The Qwen3-Omni batch writes `qwen3-omni-cpu/batch-metrics.json` with model-load time, total batch time, process status and peak RSS.

Rows include run and conversation IDs, model and turn, status, input/output text, elapsed time, RTFx, peak process RSS where Linux exposes it, input and output durations, input and output hashes, source format and codec, sample rate, channel count, VAD offsets, exit code, error type and log paths. `out/bench/status.json` shows progress for the latest run.

No WER or subjective speech-quality score is inferred from generated text. Reference text is stored where supplied so article analysis can compare it later. Real recordings without reference transcripts remain usable for qualitative analysis and timing only.

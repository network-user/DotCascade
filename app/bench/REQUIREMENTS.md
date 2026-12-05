# CPU article benchmark

## Input recordings

The prepared synthetic recordings are in `out/bench/sources/kseniya/01.wav` through `10.wav`. Their reference text is beside each WAV as a `.txt` file. The source phrases live in `app/bench/sources/lines.json`. `app/bench/make_sources.py` can create a Silero set locally. The CPU article does not resynthesize the prepared Ded Moroz `kseniya` folder and stops if any of those wav or txt files is missing. Copy that folder onto the server before the run. The same script with `--characters` speaks Snegurochka and Snegovik, from `lines-snegurochka.json` and `lines-snegovik.json`, in the `kseniya` voice and skips a wav whose text already matches. They are adult Silero voices with pitch adjustment, not child recordings. Masha's ten lines are one call. Each line names its own subject: a greeting, her name, whether he is real, the old doll and tea, love for the doll, kindergarten and princesses, a Barbie in a pink dress, pink shoes, the gift repeated, and thanks and goodbye. The same models are compared on the same lines. `bash scripts/cpu-demo.sh` with no `--turns` hears four conversations: `out/bench/sources/kseniya`, `drama-3`, `snegurochka` and `snegovik`. Drama 3 is not run again for the two snow calls. `app/bench/make_drama_sources.py` speaks the second set with Drama 3 Q8 (`drama-3:q8_0`) on `--device cpu` before llama and `speech serve` start, and does not overwrite `kseniya`. F16 does not fit in 64 GB. An explicit `--turns` or `BENCH_TURNS` keeps that one folder. `out/bench/sources/qwen-serena` is a smaller Qwen3-TTS 1.7B take and is not that run.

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

The host that was available is a Timeweb Moscow AMD EPYC-Rome VM: 8 cores, 62 GiB RAM, 193 GB disk, Ubuntu 26.04, no GPU. The matrix profile id stays `cpu-i5`. Qwen3-Omni is not run on it. The command, from the repository root inside tmux, is `bash scripts/cpu-demo.sh`.

One command starts the CPU stack, prepares inputs, runs every eligible article cell and writes a unique output folder at `out/bench/runs/<run_id>/`:

1. Haru 4B F16 speech-to-speech.
2. Haru 4B Q8_0 speech-to-speech.
3. Haru 4B Q4_K speech-to-speech.
4. Qwen3-Omni 30B-A3B speech-to-speech, conditional on preflight.
5. NVIDIA PersonaPlex, if `HF_TOKEN` is set and `libopus` is installed.
6. Kyutai Moshi, file mode, batch size 1.
7. Qwen2.5-Omni 3B.
8. Freeze-Omni with Qwen2-7B-Instruct. Its official script calls CUDA.
9. GigaAM v4 RNN-T, Qwen3-4B Q4, Qwen3-TTS `uncle_fu`.
10. GigaAM v4 CTC, Qwen3-4B Q4, Qwen3-TTS `uncle_fu`.
11. GigaAM Multilingual v2 RNN-T, Qwen3-4B Q4, Qwen3-TTS `uncle_fu`.
12. Qwen3-ASR 0.6B, Qwen3-4B Q4, Qwen3-TTS `uncle_fu`.

Those four CPU cascades use `qwen:uncle_fu` from Qwen3-TTS 1.7B Q6, with the same seed and grandfather instructions as the call. Silero `eugene` stays on the GPU profiles. Speech-to-speech cells speak with their own models. On the default calls the journal has 432 rows: twelve cells times 36 turns (ten Ded Moroz lines in each of two voices, then eight Snegurochka lines and eight Snegovik lines). `dialogue.md` labels the answer with that character. Each cell stitches `audio/<cell>/dialogue-kseniya.wav`, `dialogue-drama-3.wav`, `dialogue-snegurochka.wav` and `dialogue-snegovik.wav`. Cascade, Haru, PersonaPlex and Qwen2.5 receive that character's card. Moshi and Freeze-Omni have no persona flag; the saved dialogue still names the character the child called. `speech serve` on this profile loads `haru-4b:q8_0` and `qwen3-tts-1.7b:q6_k` on the CPU, at most 8 threads.

The four cascades keep context across turns within each conversation. Haru and the other speech-to-speech cells handle each WAV independently. Qwen3-Omni downloads only after the host has at least 128 GiB total RAM and 96 GiB available RAM, and only just before its cell if at least 100 GiB is free. On the current 64 GiB cpu-i5 profile it records a per-turn `skipped` result and downloads no Omni weights. PersonaPlex is `skipped` without `HF_TOKEN` or `libopus`. Moshi is `skipped` without `libopus`. Each heavy speech-to-speech model is downloaded immediately before its own cell. If free space is below that download's budget, or below 8 GiB before any later cell, weights and virtual environments of cells that have already finished are deleted. Qwen3-4B, Silero, GigaAM, Qwen3-ASR, the cascade environment, llama.cpp and the result files stay. If the disk is still short after that, the cell is `skipped` and its weights are not downloaded. A `skipped` cell does not fail the profile.

On a terminal, `bash scripts/cpu-demo.sh` asks for a missing Telegram bot token, chat id and `HF_TOKEN` before it installs packages. The token prompts do not echo. An empty Telegram answer leaves reporting off. An empty `HF_TOKEN` skips PersonaPlex. A run without a terminal does not ask and keeps the values already in the environment. Telegram reporting stays enabled only when both `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are set. `HF_TOKEN` is required only for PersonaPlex. Failed cells are recorded as `unavailable` or `error`, the remaining cells continue, and the final exit code is non-zero when a cell is unavailable or fails. Freeze-Omni is still launched on a CPU host; the official entry point calls CUDA, so that cell can finish as `error` after the weights are downloaded. The script does not rent a GPU or contact LowCostGPU.

## GPU run

`bash scripts/gpu-demo.sh` is the same article on the Timeweb host chosen on 2026-12-04: Intel Core i9-14900KS, 128 GiB RAM, RTX 4090 24 GiB, 79.29 ₽/hour. The script does not rent the server. It expects `nvidia-smi` from the GPU image and does not install the NVIDIA driver. speech.cpp and llama.cpp are built with Vulkan into `build-vulkan`, separate from the CPU build. PyTorch speech-to-speech environments use the CUDA 12.8 wheel. GigaAM stays on the CPU torch wheel.

The profile is `gpu-4090`. On ten default lines it writes 140 rows:

1. Haru 4B Q8_0, Q6_K, Q5_K and Q4_K.
2. Qwen3-Omni 30B-A3B. The bf16 weights do not fit in 24 GiB, so 16 GiB stay on the card and the remaining layers stay in RAM. The cell is skipped below 128 GiB total RAM, 64 GiB available RAM, 20 GiB of VRAM or 100 GiB of free disk.
3. PersonaPlex, Moshi, Qwen2.5-Omni 3B and Freeze-Omni, the same skip rules as the CPU run. Freeze-Omni calls CUDA, so on this host it is a real cell rather than an expected failure.
4. The four Silero `eugene` cascades, then GigaAM v4 RNN-T with Qwen3-4B Q4 and the Qwen voice `uncle_fu`.

llama.cpp and `speech serve` stay down until the first cascade cell. On a 24 GiB card they would otherwise sit in VRAM beside Haru and the 16 GiB Qwen3-Omni budget. The cascade then loads `qwen3-tts-1.7b:q6_k`, `qwen3-asr-0.6b` and `silero-vad` on the GPU, and llama.cpp loads Qwen3-4B Q4 with every layer on the GPU. The archive name is `gpu-4090-results.zip`. The script copies its own output to `out/bench/gpu-setup.log` after the token prompts, so the token itself is not written there. It also installs `libsndfile1` and stops if cmake, ffmpeg, libopus, libsndfile or the Vulkan headers are still missing. The default Silero lines are synthesized by the cascade virtualenv, which has torch. The Qwen3-4B download resumes from `models/Qwen3-4B-Q4_K_M.gguf.part`. Server ports are chosen when llama and speech actually start.

## Results

`results.jsonl` is appended and synced after every completed turn. `results.csv`, `summary.md` and `transcript.md` are refreshed alongside it. `progress.log` and the process stderr get one line per turn with the status, the reference and the reply. `transcript.md` keeps the full reference, the cascade ASR when the cascade returned one, and the model reply. A speech-to-speech cell leaves the heard-text field empty unless that program printed a recognition. The folder also contains `run.json`, `host.json`, `servers.json`, `status.json`, normalized input audio, the input manifest, generated reply WAV files, per-process stdout and stderr logs, VAD and FFmpeg logs, preparation/server logs and package snapshots for the cascade, Qwen3-Omni and speech-to-speech virtual environments. The Qwen3-Omni batch writes `qwen3-omni-cpu/batch-metrics.json` with model-load time, total batch time, process status and peak RSS.

Rows include run and conversation IDs, model and turn, status, input/output text, elapsed time, RTFx, peak process RSS where Linux exposes it, input and output durations, input and output hashes, source format and codec, sample rate, channel count, VAD offsets, exit code, error type and log paths. `out/bench/status.json` shows progress for the latest run.

No WER or subjective speech-quality score is inferred from generated text. Reference text is stored where supplied so article analysis can compare it later. Real recordings without reference transcripts remain usable for qualitative analysis and timing only.

## Modal frontier benchmark

`app/bench/modal_frontier.py` runs three pinned speech-to-speech models followed by the repository cascade. The speech-to-speech cells are Haru-122B-A10B-Preview NVFP4 and Qwen3-Omni-30B-A3B-Instruct on RTX PRO 6000, with Sophon-Realtime-4B-Flash on L4. Qwen uses up to 80 GiB of the 96 GiB GPU, with 96 GiB of host memory available for offload. The cascade uses GigaAM v4 RNN-T on CPU, Qwen3-4B Q4 through llama.cpp on CUDA, and Qwen3-TTS 1.7B Q6 `uncle_fu` through speech.cpp on CUDA. It uses the same prepared `kseniya` WAVs and character card as the CPU run.

The requested GPU choices and rates from the run's price list are RTX PRO 6000 at $3.39/h, L4 at $0.74/h and T4 at $0.54/h. The report computes a GPU-only estimate from measured function runtime. It excludes CPU, memory, image-build and application-load time; check Modal Usage for the billed total. The selected resource profiles are 16 CPU cores and 64 GiB for Haru, eight CPU cores and 128 GiB for Qwen3-Omni, eight CPU cores and 64 GiB for Sophon, and eight CPU cores and 64 GiB for the cascade. The reports record the actual GPU name returned by `nvidia-smi`.

Install and configure the local client once:

```powershell
uv sync --project app/bench/modal
$env:PYTHONIOENCODING = "utf-8"
uv run --project app/bench/modal modal setup
```

Run the full comparison serially:

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv run --project app/bench/modal modal run app/bench/modal_frontier.py `
  --models all `
  --turns out/bench/sources/kseniya `
  --card app/bench/demo-card.json `
  --out out/bench/runs
```

`--models` accepts `all`, one cell id or a comma-separated subset. The input folder must contain mono PCM16 24 kHz WAV files. Each WAV may have a `.txt` reference beside it. The entrypoint checks for a locally installed `speech.exe` and a fetched `qwen3-asr-0.6b` before any Modal invocation. Pass `--asr-executable <path>` or set `DOTCASCADE_SPEECH_EXE` when the executable is outside PATH and the standard speech.cpp install directory. After each GPU cell, local Qwen3-ASR transcribes every generated WAV and saves the text in `audio_validation.json` and `transcript.md`; a missing or empty transcript marks the cell `degraded`. This check measures intelligible words and signal level, not subjective voice quality.

Inputs and the character card are uploaded to the Modal functions. Modal retains function inputs and outputs for up to seven days. Each model cache uses its own persistent Modal Volume, which stays in the account until deleted. The command uploads only the selected prepared audio, its text sidecars, the character card and the CPU system prompt needed by the cascade. It does not deploy an endpoint.

Every run creates `out/bench/runs/<run_id>/`. The root contains `input_manifest.json`, `run.json` and `summary.md`. Each cell folder under `modal/<cell-id>/` contains `results.jsonl`, `results.csv`, `audio_validation.json`, `metrics.json`, `run.json`, `summary.md`, `transcript.md`, and generated WAV files under `audio/`. Source recordings are not copied into the results folder.

The former standalone Haru-4B Modal workflow remains available below.

## Legacy Modal Haru-4B GPU run

`app/bench/modal_haru.py` runs the pinned official Haru-4B PyTorch implementation on a Modal CUDA GPU. This is separate from the `speech.cpp` Vulkan worker. The code and Python packages are pinned by `reference/haru/pyproject.toml` and `reference/haru/uv.lock`; `reference/haru/model_pin.py` pins the checkpoint revision and file hashes.

Install the local Modal client with `uv sync --project app/bench/modal`. It includes Modal and proxy support. Modal installs Haru, PyTorch and CUDA Python packages in its remote image from `reference/haru/uv.lock` on the first run.

Set up the local Modal CLI once from the repository root:

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv run --project app/bench/modal modal setup
```

Run one WAV first:

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv run --project app/bench/modal modal run app/bench/modal_haru.py `
  --turns out/bench/sources/kseniya/01.wav `
  --card app/bench/demo-card.json `
  --gpu L4
```

Run all prepared Kseniya turns by passing the directory instead:

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv run --project app/bench/modal modal run app/bench/modal_haru.py `
  --turns out/bench/sources/kseniya `
  --card app/bench/demo-card.json `
  --gpu L4
```

Inputs must be mono uncompressed PCM16 WAV files. A directory selects its top-level WAV files in filename order. A `.txt` beside a WAV supplies its reference text. The optional `--voice-reference` takes a mono PCM16 WAV recording of at least three seconds. The default GPU is L4; supported choices are L4, L40S, A10, A100, H100 and H200.

The model weights are downloaded into the persistent Modal Volume `dotcascade-haru-model-cache` in the United States. The checkpoint is about 10.5 GB. The Volume remains in the Modal account until deleted. Modal Function inputs and outputs are retained for up to seven days. Payloads over 2 MiB and durable Volume or Image files are stored in the United States. The selected WAVs and character card are uploaded; an optional voice reference is uploaded too. Modal requires a valid payment method to run GPU functions. The current L4 list rate is about $0.74 per GPU-hour, with the allocated eight CPU cores and 32 GiB of memory billed separately. Check [Modal GPU requirements](https://modal.com/docs/guide/gpu), [Modal pricing](https://modal.com/pricing), [data retention](https://modal.com/docs/guide/security#data-privacy), and [data residency](https://modal.com/docs/guide/data-residency).

Each run saves a unique local directory under `out/bench/modal-haru/<run_id>/` with `results.jsonl`, `results.csv`, `summary.md`, `transcript.md`, `input_manifest.json`, `metrics.json`, `run.json`, and generated reply WAV files under `audio/`. The source recordings are not copied into that directory. The command does not deploy a persistent endpoint.

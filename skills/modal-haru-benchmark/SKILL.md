---
name: modal-haru-benchmark
description: Prepare or run the pinned Modal frontier speech benchmark: Haru-122B, Qwen3-Omni, Sophon-Realtime, and the repository cascade. Use when the user asks to compare frontier speech-to-speech models or run these GPU benchmarks.
---

# Modal frontier speech benchmark

This skill runs three pinned speech-to-speech models and the repository's cascade on Modal. It does not run the `speech.cpp` Vulkan worker. Read [the benchmark notes](../../app/bench/REQUIREMENTS.md#modal-frontier-benchmark) for models, GPU selection, data retention, and output files. The older `app/bench/modal_haru.py` entrypoint remains available for a standalone Haru-4B run.

## Setup

From the repository root, configure the local Modal CLI once:

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv sync --project app/bench/modal
uv run --project app/bench/modal modal setup
```

The local environment installs Modal and proxy support. Model runtimes install in isolated Modal images on the first run. `modal setup` configures Modal access. It does not upload project files or audio.

## Run the full comparison

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv run --project app/bench/modal modal run app/bench/modal_frontier.py `
  --models all `
  --turns out/bench/sources/kseniya `
  --card app/bench/demo-card.json `
  --out out/bench/runs
```

The full comparison runs serially to avoid overlapping GPU allocations. It uses Haru-122B NVFP4 and Qwen3-Omni on RTX PRO 6000, Sophon-Realtime on L4, then the GigaAM/Qwen3 cascade on T4. `--models` can select one model id or a comma-separated subset from `app/bench/modal_frontier_client.py`.

The input directory must contain prepared mono PCM16 24 kHz WAV files. Each WAV can have a `.txt` sidecar with reference text. The demo card and selected audio are uploaded to Modal. Before any GPU invocation, the local entrypoint requires `speech.exe` with `qwen3-asr-0.6b` already fetched; pass `--asr-executable <path>` or set `DOTCASCADE_SPEECH_EXE` when it is not on PATH or in the standard speech.cpp install directory. It independently transcribes every generated WAV on the local CPU.

Modal requires a valid payment method for GPU functions. Each cell has a separate persistent Volume for model weights; Volumes remain in the account until deleted. Modal Function inputs and outputs are retained for up to seven days. The local reports estimate GPU cost from the rates supplied for this run; CPU and memory are billed separately by Modal.

Each run saves a unique folder under `out/bench/runs/<run_id>/`. The root contains the input manifest, run metadata, and a summary. Each model folder under `modal/<cell-id>/` contains JSONL and CSV results, generated WAV files, model metrics, an independent ASR audit, a transcript, and a cell summary. The source recordings are not copied into the output tree. The command does not deploy persistent endpoints.

If Modal is not configured, give the setup command and wait for the user to finish account configuration. After the run, report each cell's state, actual GPU, generated audio count, independent ASR result, model load time, remote function time, and saved summary path. Do not claim to have listened to the files; the local ASR and signal checks are the audio verification performed by this workflow.

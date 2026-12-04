"""Run independent local WAV turns through Qwen3-Omni on the CPU.

Usage:
    python qwen3_omni_cpu.py --input turn.wav --output reply.wav \
        --text-output reply.txt --persona-json card.json --model-dir models/Qwen3-Omni
    python qwen3_omni_cpu.py --manifest turns.json --persona-json card.json \
        --model-dir models/Qwen3-Omni --results-jsonl results.jsonl

The manifest is a JSON array with one object per turn. Each object has input,
output and text_output paths. Relative paths are resolved beside the manifest.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Job:
    input: Path
    output: Path
    text_output: Path
    error: str | None = None


class ModelLoadError(RuntimeError):
    def __init__(self, error: Exception, seconds: float) -> None:
        super().__init__(f"{type(error).__name__}: {error}")
        self.seconds = seconds


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run independent WAV turns through Qwen3-Omni on CPU")
    parser.add_argument("--manifest", type=Path, help="JSON array of input/output/text_output turn objects")
    parser.add_argument("--input", type=Path, help="Local input WAV for a single turn")
    parser.add_argument("--output", type=Path, help="Output WAV path for a single turn")
    parser.add_argument("--text-output", type=Path, help="Output UTF-8 text path for a single turn")
    parser.add_argument("--persona-json", required=True, type=Path, help="JSON with name, facts and gift")
    parser.add_argument("--model-dir", required=True, type=Path, help="Local Qwen3-Omni model directory")
    parser.add_argument("--results-jsonl", type=Path, help="Durable per-turn JSONL journal")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum generated thinker tokens")
    parser.add_argument("--seed", type=int, default=0, help="Base Python and Torch random seed")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu-gib", type=int, default=16, help="GPU budget when --device cuda")
    parser.add_argument("--cpu-gib", type=int, default=80, help="RAM budget for the layers that do not fit on the GPU")
    args = parser.parse_args(argv)

    direct = (args.input, args.output, args.text_output)
    if args.manifest is not None and any(value is not None for value in direct):
        parser.error("--manifest cannot be combined with --input, --output or --text-output")
    if args.manifest is None and not all(value is not None for value in direct):
        parser.error("provide --manifest or all of --input, --output and --text-output")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.device == "cuda" and (args.gpu_gib < 1 or args.cpu_gib < 1):
        parser.error("--gpu-gib and --cpu-gib must be positive when --device cuda")
    return args


def _path(value: object, label: str, base: Path | None = None) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty path string")
    path = Path(value).expanduser()
    if base is not None and not path.is_absolute():
        path = base / path
    resolved = path.resolve()
    _assert_safe_path(resolved, label)
    return resolved


def _assert_safe_path(path: Path, label: str) -> None:
    rendered = str(path).replace("\\", "/").casefold()
    if any(word in rendered for word in ("secret", "token", "credential", "password", "private")):
        raise ValueError(f"{label} path is excluded by the local file-safety rules: {path}")
    name = path.name.casefold()
    if name.startswith(".env") or path.suffix.casefold() in {".pem", ".key", ".p12", ".pfx"}:
        raise ValueError(f"{label} path is excluded by the local file-safety rules: {path}")
    if name.startswith("service-account") and path.suffix.casefold() == ".json":
        raise ValueError(f"{label} path is excluded by the local file-safety rules: {path}")


def _is_within(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def _read_jobs(args: argparse.Namespace) -> tuple[Path | None, list[Job]]:
    if args.manifest is None:
        input_path = args.input.expanduser().resolve()
        output_path = args.output.expanduser().resolve()
        text_path = args.text_output.expanduser().resolve()
        for path, label in ((input_path, "input"), (output_path, "output"), (text_path, "text output")):
            _assert_safe_path(path, label)
        return None, [
            Job(
                input=input_path,
                output=output_path,
                text_output=text_path,
            )
        ]

    manifest_path = args.manifest.expanduser().resolve()
    _assert_safe_path(manifest_path, "manifest")
    if not manifest_path.is_file():
        raise ValueError(f"--manifest is not a local file: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read batch manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, list) or not manifest:
        raise ValueError(f"Batch manifest must be a non-empty JSON array: {manifest_path}")

    jobs: list[Job] = []
    for index, item in enumerate(manifest, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest item {index} is not an object")
        try:
            jobs.append(Job(
                input=_path(item.get("input"), f"manifest item {index} input", manifest_path.parent),
                output=_path(item.get("output"), f"manifest item {index} output", manifest_path.parent),
                text_output=_path(item.get("text_output"), f"manifest item {index} text_output", manifest_path.parent),
            ))
        except ValueError as exc:
            raise ValueError(f"Invalid manifest item {index}: {exc}") from exc
    return manifest_path, jobs


def _preflight_jobs(
    jobs: list[Job],
    protected: set[Path],
    protected_directories: set[Path],
) -> list[Job]:
    all_inputs = {job.input for job in jobs}
    occupied_outputs: dict[Path, int] = {}
    checked: list[Job] = []
    for index, job in enumerate(jobs, start=1):
        errors: list[str] = []
        if job.input.suffix.lower() != ".wav":
            errors.append(f"input must have a .wav extension: {job.input}")
        if not job.input.is_file():
            errors.append(f"input is not a local file: {job.input}")
        if job.output.suffix.lower() != ".wav":
            errors.append(f"output must have a .wav extension: {job.output}")
        if job.output == job.text_output:
            errors.append("output and text_output must name different files")

        for destination in (job.output, job.text_output):
            if destination in protected:
                errors.append(f"output path would overwrite a protected input: {destination}")
            for directory in protected_directories:
                if destination == directory or directory in destination.parents:
                    errors.append(f"output path is inside a protected directory: {destination}")
                    break
            if destination in all_inputs:
                errors.append(f"output path would overwrite a batch input: {destination}")
            previous = occupied_outputs.get(destination)
            if previous is not None:
                errors.append(f"output path duplicates an output from manifest item {previous}: {destination}")
            else:
                occupied_outputs[destination] = index

        checked.append(Job(job.input, job.output, job.text_output, "; ".join(errors) or None))
    return checked


def _persona_prompt(path: Path) -> str:
    _assert_safe_path(path.resolve(), "persona JSON")
    if not path.is_file():
        raise ValueError(f"--persona-json is not a local file: {path}")
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read persona JSON {path}: {exc}") from exc
    if not isinstance(card, dict):
        raise ValueError(f"Persona JSON is not an object: {path}")

    values: dict[str, str] = {}
    for key in ("name", "facts", "gift"):
        value = card.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Persona JSON has no non-empty string field {key}: {path}")
        values[key] = value.strip()

    return (
        "\u0422\u044b \u0414\u0435\u0434 \u041c\u043e\u0440\u043e\u0437. \u041e\u0442\u0432\u0435\u0447\u0430\u0439 \u043f\u043e-\u0440\u0443\u0441\u0441\u043a\u0438, \u0442\u0451\u043f\u043b\u043e \u0438 \u043a\u043e\u0440\u043e\u0442\u043a\u043e, \u043e\u0434\u043d\u0438\u043c \u0438\u043b\u0438 \u0434\u0432\u0443\u043c\u044f \u043f\u0440\u0435\u0434\u043b\u043e\u0436\u0435\u043d\u0438\u044f\u043c\u0438. "
        f"\u0420\u0435\u0431\u0451\u043d\u043a\u0430 \u0437\u043e\u0432\u0443\u0442 {values['name']}. \u041f\u0440\u043e \u0440\u0435\u0431\u0451\u043d\u043a\u0430 \u0437\u043d\u0430\u0435\u0448\u044c \u0442\u043e\u043b\u044c\u043a\u043e \u044d\u0442\u043e: {values['facts']}. "
        f"\u0420\u0430\u0437\u0440\u0435\u0448\u0451\u043d\u043d\u044b\u0439 \u043f\u043e\u0434\u0430\u0440\u043e\u043a \u043e\u0434\u0438\u043d: {values['gift']}. \u0414\u0440\u0443\u0433\u0438\u0445 \u043f\u043e\u0434\u0430\u0440\u043a\u043e\u0432 \u043d\u0435 \u043e\u0431\u0435\u0449\u0430\u0439. "
        "\u041f\u043e\u0434\u0445\u0432\u0430\u0442\u0438 \u0441\u043c\u044b\u0441\u043b \u043f\u043e\u0441\u043b\u0435\u0434\u043d\u0435\u0439 \u0440\u0435\u043f\u043b\u0438\u043a\u0438. \u041d\u0435 \u0441\u043f\u0440\u0430\u0448\u0438\u0432\u0430\u0439 \u0430\u0434\u0440\u0435\u0441, \u043d\u0435 \u0437\u043e\u0432\u0438 \u0432 \u0433\u043e\u0441\u0442\u0438 \u0438 \u043d\u0435 \u043f\u0440\u043e\u0441\u0438 \u043e\u0442\u043a\u0440\u044b\u0442\u044c \u0434\u0432\u0435\u0440\u044c."
    )


def _load_runtime(model_dir: Path, device: str = "cpu", gpu_gib: int = 16, cpu_gib: int = 80):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import soundfile as sf
            import torch
            from qwen_omni_utils import process_mm_info
            from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
    except ImportError as exc:
        raise RuntimeError(f"Missing Qwen3-Omni dependency: {exc}") from exc

    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested, but this torch build does not see a GPU")
            # 30B-A3B bf16 does not fit in 24 GiB. The card keeps gpu_gib, the rest stays in RAM.
            load = {
                "dtype": "auto",
                "attn_implementation": "sdpa",
                "local_files_only": True,
            }
            if device == "cuda":
                load["device_map"] = "auto"
                load["max_memory"] = {0: f"{gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"}
            else:
                load["device_map"] = "cpu"
            model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(str(model_dir), **load)
            processor = Qwen3OmniMoeProcessor.from_pretrained(
                str(model_dir),
                local_files_only=True,
            )
    except Exception as exc:
        raise ModelLoadError(exc, time.perf_counter() - started) from exc
    return sf, torch, process_mm_info, model, processor, time.perf_counter() - started


def _record(
    job: Job,
    *,
    index: int,
    count: int,
    model_dir: Path,
    batch_id: str,
    load_seconds: float | None,
    inference_seconds: float | None,
    seed: int,
    max_new_tokens: int,
    status: str,
    **fields: object,
) -> dict[str, object]:
    return {
        "status": status,
        "batch_index": index,
        "batch_size": count,
        "batch_id": batch_id,
        "model": str(model_dir),
        "input": str(job.input),
        "output": str(job.output),
        "text_output": str(job.text_output),
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "text": "",
        **fields,
    }


def _open_journal(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    journal = path.open("a+b")
    journal.seek(0, os.SEEK_END)
    if journal.tell():
        journal.seek(-1, os.SEEK_END)
        if journal.read(1) != b"\n":
            journal.seek(0, os.SEEK_END)
            journal.write(b"\n")
            journal.flush()
            os.fsync(journal.fileno())
    return journal


def _emit(record: dict[str, object], journal) -> None:
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    if journal is not None:
        journal.write(line.encode("utf-8"))
        journal.flush()
        os.fsync(journal.fileno())
    sys.stdout.write(line)
    sys.stdout.flush()


def _error_record(
    job: Job,
    *,
    index: int,
    count: int,
    model_dir: Path,
    batch_id: str,
    load_seconds: float | None,
    seed: int,
    args: argparse.Namespace,
    message: str,
) -> dict[str, object]:
    return _record(
        job,
        index=index,
        count=count,
        model_dir=model_dir,
        batch_id=batch_id,
        load_seconds=load_seconds,
        inference_seconds=None,
        seed=seed,
        max_new_tokens=args.max_new_tokens,
        status="error",
        error=message,
    )


def _run_one(
    job: Job,
    *,
    index: int,
    count: int,
    model_dir: Path,
    batch_id: str,
    prompt: str,
    runtime,
    load_seconds: float,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    sf, torch, process_mm_info, model, processor = runtime
    inference_started: float | None = None
    inference_seconds: float | None = None
    audio_info = None
    try:
        audio_info = sf.info(str(job.input))
        if audio_info.frames < 1 or audio_info.samplerate < 1 or audio_info.channels < 1:
            raise ValueError(f"Input WAV has no audio frames: {job.input}")

        random.seed(seed)
        torch.manual_seed(seed)
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": prompt}]},
            {"role": "user", "content": [{"type": "audio", "audio": str(job.input)}]},
        ]
        use_audio_in_video = False
        inference_started = time.perf_counter()
        with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
            text = processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
            )
            audios, images, videos = process_mm_info(
                conversation,
                use_audio_in_video=use_audio_in_video,
            )
            inputs = processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=use_audio_in_video,
            )
            inputs = inputs.to(model.device)
            text_ids, audio = model.generate(
                **inputs,
                speaker="Ethan",
                thinker_return_dict_in_generate=True,
                thinker_max_new_tokens=args.max_new_tokens,
                return_audio=True,
                use_audio_in_video=use_audio_in_video,
            )
            decoded = processor.batch_decode(
                text_ids.sequences[:, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        inference_seconds = time.perf_counter() - inference_started
        print(
            f"qwen3-omni-cpu: row={index}/{count} inference_seconds={inference_seconds:.3f}",
            file=sys.stderr,
            flush=True,
        )
        if audio is None:
            raise RuntimeError("Qwen3-Omni returned no audio")
        spoken = decoded[0].strip() if decoded else ""
        waveform = audio.reshape(-1).detach().float().cpu().numpy()
        if waveform.size == 0:
            raise RuntimeError("Qwen3-Omni returned an empty audio waveform")

        job.output.parent.mkdir(parents=True, exist_ok=True)
        job.text_output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(job.output), waveform, samplerate=24000)
        job.text_output.write_text(spoken + "\n", encoding="utf-8")
        return _record(
            job,
            index=index,
            count=count,
            model_dir=model_dir,
            batch_id=batch_id,
            load_seconds=load_seconds,
            inference_seconds=inference_seconds,
            seed=seed,
            max_new_tokens=args.max_new_tokens,
            status="ok",
            input_seconds=audio_info.duration,
            input_samplerate=audio_info.samplerate,
            input_channels=audio_info.channels,
            text=spoken,
        )
    except Exception as exc:
        if inference_started is not None and inference_seconds is None:
            inference_seconds = time.perf_counter() - inference_started
        elapsed = "unknown" if inference_seconds is None else f"{inference_seconds:.3f}"
        print(
            f"qwen3-omni-cpu: row={index}/{count} inference_seconds={elapsed} "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc(file=sys.stderr)
        return _record(
            job,
            index=index,
            count=count,
            model_dir=model_dir,
            batch_id=batch_id,
            load_seconds=load_seconds,
            inference_seconds=inference_seconds,
            seed=seed,
            max_new_tokens=args.max_new_tokens,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            input_seconds=None if audio_info is None else audio_info.duration,
            input_samplerate=None if audio_info is None else audio_info.samplerate,
            input_channels=None if audio_info is None else audio_info.channels,
        )


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    journal = None
    active_job: Job | None = None
    active_index = 0
    active_load_seconds: float | None = None
    active_batch_id = ""
    active_model_dir = args.model_dir.expanduser().resolve()
    try:
        manifest_path, jobs = _read_jobs(args)
        persona_path = args.persona_json.expanduser().resolve()
        model_dir = args.model_dir.expanduser().resolve()
        journal_path = None if args.results_jsonl is None else args.results_jsonl.expanduser().resolve()
        _assert_safe_path(model_dir, "model directory")
        if journal_path is not None:
            _assert_safe_path(journal_path, "results journal")
        batch_id = uuid.uuid4().hex
        active_batch_id = batch_id
        protected = {persona_path, model_dir}
        protected_directories = {model_dir}
        if manifest_path is not None:
            protected.add(manifest_path)
        count = len(jobs)
        if journal_path is not None:
            batch_paths = {
                path
                for job in jobs
                for path in (job.input, job.output, job.text_output)
            }
            if journal_path in protected or journal_path in batch_paths or _is_within(journal_path, model_dir):
                message = f"--results-jsonl conflicts with a model, input or output path: {journal_path}"
                print(f"qwen3-omni-cpu: {message}", file=sys.stderr, flush=True)
                for index, job in enumerate(jobs, start=1):
                    _emit(_error_record(
                        job,
                        index=index,
                        count=count,
                        model_dir=model_dir,
                        batch_id=batch_id,
                        load_seconds=None,
                        seed=args.seed + index - 1,
                        args=args,
                        message=job.error or message,
                    ), None)
                return 1
            protected.add(journal_path)
        jobs = _preflight_jobs(jobs, protected, protected_directories)

        if journal_path is not None:
            try:
                journal = _open_journal(journal_path)
            except Exception as exc:
                message = f"Cannot open results journal {journal_path}: {type(exc).__name__}: {exc}"
                print(f"qwen3-omni-cpu: {message}", file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
                for index, job in enumerate(jobs, start=1):
                    _emit(_error_record(
                        job,
                        index=index,
                        count=count,
                        model_dir=model_dir,
                        batch_id=batch_id,
                        load_seconds=None,
                        seed=args.seed + index - 1,
                        args=args,
                        message=job.error or message,
                    ), None)
                return 1

        valid_jobs = [job for job in jobs if job.error is None]
        if not valid_jobs:
            for index, job in enumerate(jobs, start=1):
                _emit(_error_record(
                    job,
                    index=index,
                    count=count,
                    model_dir=model_dir,
                    batch_id=batch_id,
                    load_seconds=None,
                    seed=args.seed + index - 1,
                    args=args,
                    message=job.error or "Input validation failed",
                ), journal)
            return 1

        try:
            prompt = _persona_prompt(persona_path)
            if not model_dir.is_dir():
                raise ValueError(f"--model-dir is not a local directory: {model_dir}")
            sf, torch, process_mm_info, model, processor, load_seconds = _load_runtime(
                model_dir, args.device, args.gpu_gib, args.cpu_gib,
            )
        except Exception as exc:
            load_seconds = exc.seconds if isinstance(exc, ModelLoadError) else None
            print(f"qwen3-omni-cpu: startup {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            for index, job in enumerate(jobs, start=1):
                message = job.error or f"Startup failed: {type(exc).__name__}: {exc}"
                _emit(_error_record(
                    job,
                    index=index,
                    count=count,
                    model_dir=model_dir,
                    batch_id=batch_id,
                    load_seconds=load_seconds,
                    seed=args.seed + index - 1,
                    args=args,
                    message=message,
                ), journal)
            return 1

        runtime = (sf, torch, process_mm_info, model, processor)
        active_load_seconds = load_seconds
        print(f"qwen3-omni-cpu: load_seconds={load_seconds:.3f}", file=sys.stderr, flush=True)
        failed = False
        for index, job in enumerate(jobs, start=1):
            seed = args.seed + index - 1
            if job.error is not None:
                failed = True
                _emit(_error_record(
                    job,
                    index=index,
                    count=count,
                    model_dir=model_dir,
                    batch_id=batch_id,
                    load_seconds=load_seconds,
                    seed=seed,
                    args=args,
                    message=job.error,
                ), journal)
                continue

            active_job = job
            active_index = index
            row = _run_one(
                job,
                index=index,
                count=count,
                model_dir=model_dir,
                batch_id=batch_id,
                prompt=prompt,
                runtime=runtime,
                load_seconds=load_seconds,
                seed=seed,
                args=args,
            )
            active_job = None
            _emit(row, journal)
            if row["status"] != "ok":
                failed = True
        return 1 if failed else 0
    except KeyboardInterrupt:
        if active_job is not None:
            try:
                _emit(_error_record(
                    active_job,
                    index=active_index,
                    count=len(jobs),
                    model_dir=active_model_dir,
                    batch_id=active_batch_id,
                    load_seconds=active_load_seconds,
                    seed=args.seed + active_index - 1,
                    args=args,
                    message="Interrupted while processing this turn; output files may be incomplete",
                ), journal)
            except Exception as exc:
                print(f"qwen3-omni-cpu: could not record interruption: {exc}", file=sys.stderr, flush=True)
        print("qwen3-omni-cpu: interrupted", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        print(f"qwen3-omni-cpu: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        if journal is not None:
            journal.close()


if __name__ == "__main__":
    raise SystemExit(main())

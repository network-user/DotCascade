"""Run pinned Qwen3-Omni with a bounded GPU and host-memory offload on Modal."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import time

import modal

from bench.modal_shared import MODEL_CACHE_PATH, app

MODEL_REPOSITORY = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
MODEL_REVISION = "26291f793822fb6be9555850f06dfe95f2d7e695"
MODEL_VOLUME = modal.Volume.from_name("dotcascade-qwen3-omni-cache", create_if_missing=True)
IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .run_commands(
        "python -m pip install --index-url https://download.pytorch.org/whl/cu128 "
        "torch==2.10.0 torchvision==0.25.0"
    )
    .pip_install(
        "transformers==5.18.0",
        "qwen-omni-utils==0.0.9",
        "audioread==3.0.1",
        "accelerate==1.10.1",
        "soundfile==0.13.1",
        "huggingface_hub==1.31.0",
    )
)


def _persona(card: dict) -> str:
    name = str(card["name"]).strip()
    facts = str(card["facts"]).strip()
    gift = str(card["gift"]).strip()
    return (
        f"Ты Дед Мороз. Звонок с {name}, по-русски, одно или два предложения. "
        "На приветствие один раз «Хо-хо-хо»: весь год наблюдал, слушался родителей, "
        "хорошо себя вёл, какой подарок хочет. "
        f"Знаешь только: {facts}. Подарок: {gift}, другой не обещай. "
        "Отвечай на последние слова и не повторяй прошлую фразу. На прощание попрощайся. "
        "Пол из анкеты. Без адреса, гостей и двери."
    )


@app.function(
    name="qwen3-omni-30b-a3b",
    image=IMAGE,
    volumes={MODEL_CACHE_PATH: MODEL_VOLUME},
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=131072,
    timeout=21_600,
)
def run_remote(turns: list[dict], character_card: dict):
    """Load Qwen3-Omni once and generate audio for each prepared WAV."""
    function_started = time.perf_counter()
    os.environ["HF_HOME"] = f"{MODEL_CACHE_PATH}/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    MODEL_VOLUME.reload()

    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("Modal did not provide a usable CUDA GPU")
    model_dir = snapshot_download(
        MODEL_REPOSITORY,
        revision=MODEL_REVISION,
        cache_dir=f"{MODEL_CACHE_PATH}/huggingface",
    )
    load_started = time.perf_counter()
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        model_dir,
        dtype="auto",
        device_map="auto",
        max_memory={0: "80GiB", "cpu": "96GiB"},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(model_dir, local_files_only=True)
    load_seconds = time.perf_counter() - load_started
    MODEL_VOLUME.commit()
    torch.cuda.reset_peak_memory_stats()
    yield {
        "kind": "metrics",
        "model_load_seconds": load_seconds,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "gpu_memory_limit_gib": 80,
        "cpu_offload_limit_gib": 96,
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
    }

    prompt = _persona(character_card)
    for index, item in enumerate(turns, start=1):
        started = time.perf_counter()
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(prefix="dotcascade-qwen-input-", suffix=".wav", delete=False) as handle:
                temporary = handle.name
                handle.write(item["audio"])
            info = sf.info(temporary)
            if info.channels != 1 or info.frames < 1:
                raise ValueError(f"Turn {item['id']} must contain non-empty mono audio")
            conversation = [
                {"role": "system", "content": [{"type": "text", "text": prompt}]},
                {"role": "user", "content": [{"type": "audio", "audio": temporary}]},
            ]
            text = processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
            )
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
            inputs = processor(
                text=text,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            ).to(model.device)
            with contextlib.redirect_stdout(io.StringIO()), torch.inference_mode():
                text_ids, audio = model.generate(
                    **inputs,
                    speaker="Ethan",
                    thinker_return_dict_in_generate=True,
                    thinker_max_new_tokens=128,
                    return_audio=True,
                    use_audio_in_video=False,
                )
            torch.cuda.synchronize()
            if audio is None:
                raise RuntimeError("Qwen3-Omni returned no speech audio")
            waveform = audio.reshape(-1).detach().float().cpu().numpy()
            if waveform.size == 0:
                raise RuntimeError("Qwen3-Omni returned an empty waveform")
            decoded = processor.batch_decode(
                text_ids[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            answer = decoded[0].strip() if decoded else ""
            output_buffer = io.BytesIO()
            sf.write(output_buffer, waveform, 24_000, format="WAV", subtype="PCM_16")
            yield {
                "id": item["id"],
                "status": "ok",
                "audio": output_buffer.getvalue(),
                "answer_text": answer,
                "input_seconds": float(info.duration),
                "output_seconds": float(waveform.size / 24_000),
                "seconds": time.perf_counter() - started,
                "batch_index": index,
            }
        except Exception as exc:
            yield {
                "id": item["id"],
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - started,
                "batch_index": index,
            }
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    torch.cuda.synchronize()
    yield {
        "kind": "metrics_update",
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "remote_function_seconds": time.perf_counter() - function_started,
    }

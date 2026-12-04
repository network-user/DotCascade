"""Один короткий WAV через Qwen2.5-Omni.

Запуск чужим интерпретатором, где стоят torch и transformers:
    python qwen_omni.py --in turn.wav --out reply.wav --system "..."

Модель по умолчанию Qwen/Qwen2.5-Omni-3B. В README проекта 7B BF16
просит больше 31 ГБ уже на 15 секундах видео, поэтому на 24 ГБ она
не подставляется. Другой id задаётся флагом --model и только им.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Один ответ Qwen2.5-Omni на WAV")
    parser.add_argument("--in", dest="src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    args = parser.parse_args(argv)
    try:
        import soundfile as sf
        import torch
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    except ImportError as exc:
        print(f"Нет зависимости Qwen2.5-Omni: {exc}", file=sys.stderr)
        return 127

    local = Path(args.model).is_dir()
    if torch.cuda.is_available():
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=local,
        )
    else:
        # bf16 and device_map="auto" assume a GPU. A CPU-only host loads fp32 with SDPA.
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            args.model,
            dtype=torch.float32,
            device_map="cpu",
            attn_implementation="sdpa",
            local_files_only=local,
        )
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=local)
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": args.system}]},
        {"role": "user", "content": [{"type": "audio", "audio": args.src}]},
    ]
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)
    generated, audio = model.generate(**inputs, speaker="Ethan", use_audio_in_video=False)
    text = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    spoken = text[0] if text else ""
    wave = audio.reshape(-1).detach().float().cpu().numpy()
    sf.write(args.out, wave, samplerate=24000)
    print(spoken)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

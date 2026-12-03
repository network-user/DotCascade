"""Локальный русский синтез Silero на CPU. Веса загружаются один раз за процесс."""

import re
from functools import lru_cache
from pathlib import Path
from threading import Lock
from xml.sax.saxutils import escape


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "silero_v5_5_ru.pt"
SAMPLE_RATE = 24000
_lock = Lock()


@lru_cache(maxsize=1)
def _load_model():
    import torch

    torch.set_num_threads(4)
    model = torch.package.PackageImporter(str(MODEL_PATH)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    return model


SPEAKERS = ("aidar", "baya", "kseniya", "eugene", "xenia")
# Как ждёт эта сборка Silero: pitch со знаком, rate без знака. Иначе тег отвергается.
_PITCH = re.compile(r"^[+-]\d{1,3}%$")
_RATE = re.compile(r"^\d{1,3}%$")


def synthesize_pcm(
    text: str,
    speaker: str = "eugene",
    pitch: str | None = None,
    rate: str | None = None,
) -> bytes:
    """Вернуть mono PCM16LE при SAMPLE_RATE для голоса из SPEAKERS.

    pitch и rate, если заданы, идут в SSML как у этой модели: pitch="+12%", rate="102%".
    Без них вызов тот же, что и раньше: обычный текст, без сдвига тона.
    """
    import torch

    if speaker not in SPEAKERS:
        raise ValueError(f"Нет голоса Silero: {speaker}")
    with _lock, torch.inference_mode():
        model = _load_model()
        if pitch or rate:
            audio = model.apply_tts(
                ssml_text=_prosody_ssml(text, pitch, rate),
                speaker=speaker,
                sample_rate=SAMPLE_RATE,
            )
        else:
            audio = model.apply_tts(text=text, speaker=speaker, sample_rate=SAMPLE_RATE)
        return audio.clamp(-1, 1).mul(32767).round().numpy().astype("<i2").tobytes()


def _prosody_ssml(text: str, pitch: str | None, rate: str | None) -> str:
    """Одна реплика с паузой между предложениями. Детского диктора у модели нет."""
    attrs = []
    if pitch:
        if not _PITCH.match(pitch):
            raise ValueError(f"Плохой pitch для Silero: {pitch}")
        attrs.append(f'pitch="{pitch}"')
    if rate:
        if not _RATE.match(rate):
            raise ValueError(f"Плохой rate для Silero: {rate}")
        attrs.append(f'rate="{rate}"')
    clauses = [
        f"<s>{escape(part)}</s>"
        for part in re.split(r"(?<=[.!?…])\s+", text.strip())
        if part.strip()
    ]
    body = "".join(clauses) if clauses else f"<s>{escape(text.strip())}</s>"
    return f"<speak><prosody {' '.join(attrs)}>{body}</prosody></speak>"

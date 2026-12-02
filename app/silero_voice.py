"""Локальный русский синтез Silero на CPU. Веса загружаются один раз за процесс."""

from functools import lru_cache
from pathlib import Path
from threading import Lock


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


def synthesize_pcm(text: str, speaker: str = "eugene") -> bytes:
    """Вернуть mono PCM16LE при SAMPLE_RATE для голоса из SPEAKERS."""
    import torch

    if speaker not in SPEAKERS:
        raise ValueError(f"Нет голоса Silero: {speaker}")
    with _lock, torch.inference_mode():
        audio = _load_model().apply_tts(text=text, speaker=speaker, sample_rate=SAMPLE_RATE)
        return audio.clamp(-1, 1).mul(32767).round().numpy().astype("<i2").tobytes()

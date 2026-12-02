"""Локальный GigaAM. Один чекпоинт на процесс, веса в models/gigaam.

Видеокарта уже занята speech.cpp и llama.cpp, поэтому по умолчанию модель
на процессоре. DOTCASCADE_ASR_DEVICE=cuda переносит её на GPU.
ffmpeg пакету не нужен: WAV звонка читается здесь, а не через его load_audio.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from threading import Lock

DOWNLOAD_ROOT = Path(__file__).resolve().parents[1] / "models" / "gigaam"
# Короткий кусок уходит в transcribe. Дальше 30 секунд официальный код требует longform.
_SHORT_SECONDS = 30

_lock = Lock()
_loaded_key: tuple | None = None
_model = None
_audio_patched = False


def preload(choice: dict) -> None:
    """Скачать и собрать модель заранее, чтобы первая фраза не ждала веса."""
    with _lock:
        _load(choice)


def transcribe_wav(wav: bytes, choice: dict) -> str:
    """WAV одной фразы в текст выбранной головы. Тишину сюда уже не кладут."""
    with _lock:
        model = _load(choice)
        _patch_load_audio()
        path = _write_temp(wav)
        try:
            return _recognize(model, path, choice)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass


def _load(choice: dict):
    global _loaded_key, _model
    key = (choice["model"], _device(), choice.get("language") or "")
    if _model is not None and _loaded_key == key:
        return _model
    try:
        import gigaam
    except ImportError as exc:
        raise RuntimeError(
            "Пакет gigaam не установлен. Поставь его: "
            "python -m pip install -r app\\requirements.txt"
        ) from exc
    _patch_load_audio()
    DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    device = _device()
    _model = gigaam.load_model(
        choice["model"],
        fp16_encoder=device == "cuda",
        use_flash=False,
        device=device,
        download_root=str(DOWNLOAD_ROOT),
        language=choice.get("language") or None,
    )
    _loaded_key = key
    return _model


def _device() -> str:
    chosen = os.environ.get("DOTCASCADE_ASR_DEVICE", "").strip().lower()
    if chosen in {"cuda", "cpu"}:
        return chosen
    return "cpu"


def _recognize(model, path: str, choice: dict) -> str:
    import torch

    head = choice.get("head") or "e2e"
    language = choice.get("language") or None
    long_form = _longer_than_short(path)
    with torch.inference_mode():
        if long_form:
            result = _call(model.transcribe_longform, path, language)
        else:
            try:
                result = _call(model.transcribe, path, language)
            except ValueError as exc:
                if "longform" not in str(exc).lower() and "too long" not in str(exc).lower():
                    raise
                result = _call(model.transcribe_longform, path, language)
    return _text_of(result, head)


def _call(method, path: str, language: str | None):
    """У v4 язык есть у двух голов. У старой одной головы аргумента нет."""
    try:
        return method(path, language=language)
    except TypeError:
        return method(path)


def _text_of(result, head: str) -> str:
    if isinstance(result, dict):
        item = result.get(head) or result.get("e2e") or result.get("raw")
        if item is None and result:
            item = next(iter(result.values()))
        return _text_of(item, head) if item is not None else ""
    segments = getattr(result, "segments", None)
    if segments:
        parts = [segment.text.strip() for segment in segments if getattr(segment, "text", "").strip()]
        return " ".join(parts)
    text = getattr(result, "text", "")
    return text.strip() if isinstance(text, str) else ""


def _longer_than_short(path: str) -> bool:
    import torch
    import gigaam.preprocess as preprocess

    samples = preprocess.load_audio(path)
    if not isinstance(samples, torch.Tensor):
        return False
    return int(samples.numel()) > _SHORT_SECONDS * 16000


def _write_temp(wav: bytes) -> str:
    handle = tempfile.NamedTemporaryFile(prefix="gigaam-", suffix=".wav", delete=False)
    try:
        handle.write(wav)
    finally:
        handle.close()
    return handle.name


def _patch_load_audio() -> None:
    """Официальный load_audio зовёт ffmpeg. В WAV звонка его заменяет чтение PCM."""
    global _audio_patched
    if _audio_patched:
        return
    import gigaam.model as model_module
    import gigaam.preprocess as preprocess

    def load_audio(audio_path: str, sample_rate: int = preprocess.SAMPLE_RATE):
        return _read_wav(audio_path, sample_rate)

    preprocess.load_audio = load_audio
    model_module.load_audio = load_audio
    _audio_patched = True


def _read_wav(audio_path: str, sample_rate: int):
    import torch
    import torchaudio
    import wave

    with wave.open(audio_path, "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise RuntimeError("GigaAM здесь читает только 16-битный WAV")
    audio = torch.frombuffer(bytearray(frames), dtype=torch.int16).to(torch.float32).div(32768)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(dim=1)
    if rate != sample_rate:
        audio = torchaudio.functional.resample(audio.unsqueeze(0), rate, sample_rate).squeeze(0)
    return audio.contiguous()

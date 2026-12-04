"""Локальный русский синтез Silero v5 на CPU. Веса загружаются один раз за процесс.

Модель v5_6_ru сама ставит ударения и омографы и говорит вопросы и восклицания.
Пакет pinned: https://models.silero.ai/models/tts/ru/v5_6_ru.pt
Уже скачанный файл может называться silero-v5_6_ru.pt. Новая загрузка пишет silero_v5_6_ru.pt.
"""

import hashlib
import re
import urllib.request
from functools import lru_cache
from pathlib import Path
from threading import Lock
from xml.sax.saxutils import escape


MODEL_URL = "https://models.silero.ai/models/tts/ru/v5_6_ru.pt"
MODEL_BYTES = 147664410
MODEL_SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
# Сначала имя новой загрузки, потом пакет, который уже лежит в models/.
_PACKAGE_NAMES = ("silero_v5_6_ru.pt", "silero-v5_6_ru.pt")
SAMPLE_RATE = 24000
_lock = Lock()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_ok(path: Path) -> bool:
    return path.is_file() and path.stat().st_size == MODEL_BYTES and _sha256(path) == MODEL_SHA256


def find_model() -> Path | None:
    """Пакет v5_6_ru, если он уже лежит в models/ и совпадает с pin."""
    for name in _PACKAGE_NAMES:
        path = MODEL_DIR / name
        if _package_ok(path):
            return path
    return None


def ensure_model() -> Path:
    """Вернуть проверенный пакет. Если его нет, скачать по MODEL_URL."""
    found = find_model()
    if found is not None:
        return found
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Нет каталога моделей: {MODEL_DIR}")
    dest = MODEL_DIR / _PACKAGE_NAMES[0]
    part = dest.with_name(dest.name + ".part")
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "DotCascade"})
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if not _package_ok(part):
            raise RuntimeError("Скачанный Silero v5 не совпал с контрольной суммой")
        part.replace(dest)
    finally:
        if part.exists():
            part.unlink()
    return dest


# Путь для скриптов, которые только читают файл и сами ничего не качают.
MODEL_PATH = find_model() or (MODEL_DIR / _PACKAGE_NAMES[0])


def preload() -> None:
    """Загрузить веса до первой реплики."""
    with _lock:
        _load_model()


@lru_cache(maxsize=1)
def _load_model():
    import torch

    path = ensure_model()
    torch.set_num_threads(4)
    model = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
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

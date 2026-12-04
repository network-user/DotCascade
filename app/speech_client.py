"""Клиент speech.cpp: синтез и распознавание речи, только стандартная библиотека."""

from __future__ import annotations

import base64
import io
import json
import os
import struct
import time
import urllib.error
import urllib.request
import uuid

BASE_URL = os.environ.get("DOTCASCADE_SPEECH_BASE", "http://127.0.0.1:8091")
TIMEOUT_SECONDS = 300

DEFAULT_VOICE = "uncle_fu"
# Группы в форме звонка. Ответы в реальном времени говорит Silero v5 на процессоре.
# Qwen: те же девять дикторов, что вкладка «Сказать» берёт из загруженной модели.
SILERO_GROUP = "Silero v5, основной голос звонка"
QWEN_GROUP = "Qwen, те же, что во вкладке «Сказать»"

def _silero(speaker: str, name: str, hint: str) -> dict[str, str]:
    return {
        "id": f"silero:{speaker}",
        "label": f"{speaker}, {name}",
        "hint": hint,
        "group": SILERO_GROUP,
        "backend": "silero",
        "speaker": speaker,
    }

def _qwen(speaker: str, gloss: str, native: str) -> dict[str, str]:
    return {
        "id": f"qwen:{speaker}",
        "label": f"{speaker}, {gloss}",
        "hint": (
            f"Тот же {speaker}, что во вкладке «Сказать». "
            f"В звонке говорит по-русски, считает видеокарта. Тембр {native}."
        ),
        "group": QWEN_GROUP,
        "backend": "qwen",
        "speaker": speaker,
    }

# Порядок Qwen как на вкладке «Сказать»: язык тембра по-русски, внутри языка как в модели.
VOICES = (
    _silero("eugene", "Евгений", "Основной голос ответов. Русский мужской, Silero v5, на процессоре."),
    _silero("aidar", "Айдар", "Русский мужской, Silero v5, на процессоре."),
    _silero("kseniya", "Ксения", "Русский женский, Silero v5, на процессоре."),
    _silero("baya", "Бая", "Другой русский женский, Silero v5, на процессоре."),
    _silero("xenia", "Ксения вторая", "Ещё один русский женский, Silero v5, на процессоре."),
    _qwen("aiden", "солнечный американский мужской", "английский"),
    _qwen("ryan", "энергичный мужской", "английский"),
    _qwen("dylan", "молодой пекинский мужской", "китайский"),
    _qwen("eric", "живой чэндуский мужской", "китайский"),
    _qwen("serena", "тёплый молодой женский", "китайский"),
    _qwen("uncle_fu", "низкий взрослый мужской", "китайский"),
    _qwen("vivian", "яркий молодой женский", "китайский"),
    _qwen("sohee", "тёплый корейский женский", "корейский"),
    _qwen("ono_anna", "игривый японский женский", "японский"),
)
_VOICE_CACHE: tuple[float, list[dict[str, str]]] | None = None
_VOICE_CACHE_SECONDS = 30
# Одно зерно на все реплики Qwen: без него каждый ответ заново бросает тембр.
VOICE_SEED = 120758
TTS_TEMPERATURE = 0.6
# Инструкцию держим короткой. Длинное «сыграй другого деда» меняет голос от фразы к фразе.
STYLE_INSTRUCTIONS = (
    "Один и тот же низкий голос доброго дедушки. "
    "По-русски, тепло, обычная разговорная интонация: вопрос чуть вверх, конец фразы спокойно вниз."
)

# Латинские буквы, которые Qwen3-ASR подмешивает в русские слова (Миша -> Misha).
_LATIN_LOOKALIKES = str.maketrans({
    "A": "А", "a": "а", "B": "В", "E": "Е", "e": "е", "K": "К", "M": "М",
    "H": "Н", "O": "О", "o": "о", "P": "Р", "p": "р", "C": "С", "c": "с",
    "T": "Т", "y": "у", "Y": "У", "X": "Х", "x": "х",
})

# Поля, которые можно снять при 400 (голос снимается никогда).
SYNTH_OPTIONAL_FIELDS = ("instructions", "language")
ASR_OPTIONAL_FIELDS = ("prompt", "chunking_strategy", "language")

class SpeechError(RuntimeError):
    """speech-сервер недоступен или вернул ошибку."""

def voice_catalog() -> list[dict[str, str]]:
    """Список для формы: id, подпись, группа и короткая подсказка."""
    return [
        {"id": item["id"], "label": item["label"], "hint": item["hint"], "group": item["group"]}
        for item in _all_voices()
    ]

def _all_voices() -> list[dict[str, str]]:
    """Свой список плюс дикторы загруженной модели, которых в нём ещё нет."""
    global _VOICE_CACHE
    now = time.monotonic()
    if _VOICE_CACHE is not None and now - _VOICE_CACHE[0] < _VOICE_CACHE_SECONDS:
        return _VOICE_CACHE[1]
    merged = [dict(item) for item in VOICES]
    known = {item["id"] for item in merged}
    for extra in _remote_qwen_voices():
        if extra["id"] not in known:
            merged.append(extra)
            known.add(extra["id"])
    _VOICE_CACHE = (now, merged)
    return merged

def _remote_qwen_voices() -> list[dict[str, str]]:
    """Дикторы модели, которую speech.cpp уже держит. Пусто, если сервер не ответил."""
    try:
        request = urllib.request.Request(BASE_URL + "/speech/models")
        with urllib.request.urlopen(request, timeout=2) as response:
            held = json.load(response).get("synthesis", {}).get("held") or {}
    except (OSError, urllib.error.URLError, json.JSONDecodeError, TimeoutError, ValueError):
        return []
    rows = []
    for voice in (held.get("model") or {}).get("voices") or []:
        if not isinstance(voice, dict):
            continue
        name = voice.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        gloss = voice.get("description") or voice.get("gender") or "голос модели"
        rows.append({
            "id": f"qwen:{name}",
            "label": f"{name}, {gloss}",
            "hint": f"Тот же {name}, что во вкладке «Сказать». В звонке говорит по-русски.",
            "group": QWEN_GROUP,
            "backend": "qwen",
            "speaker": name,
        })
    return rows

def resolve_voice(voice_id: str | None) -> dict:
    """id с формы или, если его нет, запас из DOTMOROZ_TTS."""
    if voice_id:
        for item in _all_voices():
            if item["id"] == voice_id:
                return item
        raise ValueError(f"Неизвестная модель голоса: {voice_id}")
    backend = os.environ.get("DOTMOROZ_TTS", "silero").strip().lower()
    fallback = {"silero": "silero:eugene", "qwen": "qwen:uncle_fu"}.get(backend)
    if fallback is None:
        raise ValueError("DOTMOROZ_TTS должен быть silero или qwen")
    return resolve_voice(fallback)

def default_voice_id() -> str:
    return resolve_voice(None)["id"]

def _local_pcm(text: str, choice: dict) -> tuple[int, bytes] | None:
    if choice["backend"] != "silero":
        return None
    from silero_voice import SAMPLE_RATE, synthesize_pcm
    try:
        pcm = synthesize_pcm(text, speaker=choice["speaker"])
    except Exception as exc:
        raise SpeechError(f"Ошибка локального синтеза Silero: {exc}") from exc
    if not pcm:
        raise SpeechError("Silero вернул пустое аудио")
    return SAMPLE_RATE, pcm

def synthesize(text: str, voice_id: str | None = None, instructions: str | None = None) -> bytes:
    """Текст -> WAV (bytes). При 400 одно поле снимается, регистр голоса исправляется."""
    text = _clean_text(text)
    choice = resolve_voice(voice_id)
    style = _style(instructions)
    local = _local_pcm(text, choice)
    if local is not None:
        return _pcm_wav(*local)
    voice, dropped = choice["speaker"], set()
    voice_retried = False
    detail = ""
    for _ in range(5):
        status, raw = _post_json(BASE_URL + "/v1/audio/speech", _synth_payload(text, voice, dropped, "wav", style))
        if 200 <= status < 300:
            if not raw:
                raise SpeechError("Синтез вернул пустое аудио")
            return raw
        detail = _error_text(status, raw)
        if status != 400:
            break
        voice, voice_retried, retry = _retry_synth(detail, voice, voice_retried, dropped)
        if retry:
            continue
        break
    raise SpeechError(f"Синтез речи не удался: {detail or 'сервер не ответил текстом ошибки'}")


def speech_sse(pcm: bytes, chunk_bytes: int = 9600) -> list[bytes]:
    """События speech.audio для уже готового PCM16, в том виде, как их читает вкладка «Сказать»."""
    if chunk_bytes <= 0 or chunk_bytes % 2:
        raise ValueError("Кусок PCM должен быть положительным и чётным")
    frames = []
    step = chunk_bytes
    for offset in range(0, len(pcm), step):
        audio = base64.b64encode(pcm[offset:offset + step]).decode("ascii")
        frames.append(f'data: {{"type":"speech.audio.delta","audio":"{audio}"}}\n\n'.encode("ascii"))
    samples = len(pcm) // 2
    frames.append(
        f'data: {{"type":"speech.audio.done","samples":{samples},"stop":"complete"}}\n\n'.encode("ascii")
    )
    return frames


def open_pcm(text: str, voice_id: str | None = None, instructions: str | None = None):
    """Вернуть частоту и закрываемый поток mono PCM16LE."""
    text = _clean_text(text)
    choice = resolve_voice(voice_id)
    style = _style(instructions)
    local = _local_pcm(text, choice)
    if local is not None:
        rate, pcm = local
        return rate, io.BytesIO(pcm)
    voice, dropped = choice["speaker"], set()
    voice_retried = False
    detail = ""
    for _ in range(5):
        status, resp, raw = _open_json(BASE_URL + "/v1/audio/speech", _synth_payload(text, voice, dropped, "pcm", style))
        if 200 <= status < 300 and resp is not None:
            rate = int(resp.headers.get("X-Sample-Rate") or "24000")
            return rate, resp
        detail = _error_text(status, raw)
        if status != 400:
            break
        voice, voice_retried, retry = _retry_synth(detail, voice, voice_retried, dropped)
        if retry:
            continue
        break
    raise SpeechError(f"Синтез речи не удался: {detail or 'сервер не ответил текстом ошибки'}")


def _clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Пустой текст нельзя синтезировать")
    return text.strip()


def _style(instructions: str | None) -> str:
    """Пустая инструкция остаётся стилем основного пресета, Деда Мороза."""
    if isinstance(instructions, str) and instructions.strip():
        return instructions.strip()
    return STYLE_INSTRUCTIONS


def _synth_payload(text: str, voice: str, dropped: set[str], response_format: str, instructions: str) -> dict:
    payload: dict = {
        "input": text,
        "voice": voice,
        "response_format": response_format,
        "seed": VOICE_SEED,
        "temperature": TTS_TEMPERATURE,
    }
    if "language" not in dropped:
        payload["language"] = "ru"
    if "instructions" not in dropped:
        payload["instructions"] = instructions
    return payload


def _retry_synth(detail: str, voice: str, voice_retried: bool, dropped: set[str]) -> tuple[str, bool, bool]:
    """Один повтор: либо регистр голоса из текста ошибки, либо снятие одного необязательного поля."""
    if not voice_retried:
        corrected = _same_voice_other_case(detail)
        if corrected:
            return corrected, True, True
    if _drop_first_match(detail, SYNTH_OPTIONAL_FIELDS, dropped):
        return voice, voice_retried, True
    return voice, voice_retried, False

def transcribe(wav_bytes: bytes, prompt: str = "", model_id: str | None = None) -> str:
    """WAV (bytes) -> распознанный текст. Тишина не уходит в модель.

    prompt нужен только Qwen3-ASR: он удерживает имя ребёнка. GigaAM словарь не читает.
    """
    if not isinstance(wav_bytes, (bytes, bytearray)):
        raise ValueError("Ожидаются байты WAV")
    wav = _audible_wav(bytes(wav_bytes))
    if wav is None:
        return ""
    if not wav:
        raise ValueError("Пустая запись не распознаётся")

    from asr_catalog import resolve_asr

    choice = resolve_asr(model_id)
    if choice["backend"] == "gigaam":
        from gigaam_asr import transcribe_wav
        try:
            return _plain_transcript(transcribe_wav(wav, choice))
        except Exception as exc:
            raise SpeechError(f"Распознавание GigaAM не удалось: {exc}") from exc

    dropped: set[str] = set()
    detail = ""
    for _ in range(4):
        body, boundary = _make_multipart(wav, dropped, prompt)
        status, raw = _post_raw(
            BASE_URL + "/v1/audio/transcriptions",
            body,
            f"multipart/form-data; boundary={boundary}",
        )
        if 200 <= status < 300:
            return _clean_transcript(_text_of(raw))
        detail = _error_text(status, raw)
        if status != 400:
            break
        if not _drop_first_match(detail, ASR_OPTIONAL_FIELDS, dropped):
            break
    raise SpeechError(f"Распознавание не удалось: {detail or 'сервер не ответил текстом ошибки'}")

# ------------------------------------------------------------------ служебное

def _post_json(url: str, payload: dict) -> tuple[int, bytes]:
    status, resp, raw = _open_json(url, payload)
    if resp is not None:
        try:
            raw = resp.read()
        finally:
            resp.close()
    return status, raw


def _open_json(url: str, payload: dict):
    """POST JSON. При успехе возвращает открытый ответ, чтобы PCM можно было читать по кускам."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
    )
    request.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        response = urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)
        return response.status, response, b""
    except urllib.error.HTTPError as exc:
        return exc.code, None, exc.read() or b""
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SpeechError(f"speech-сервер недоступен на {BASE_URL}: {exc}") from exc

def _post_raw(url: str, data: bytes, content_type: str) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=data, method="POST")
    request.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read() or b""
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SpeechError(f"speech-сервер недоступен на {BASE_URL}: {exc}") from exc

def _make_multipart(wav: bytes, dropped: set[str], prompt: str = "") -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    # Кусок уже нарезан паузой в браузере. Повторный VAD режет слово и портит текст.
    fields: list[tuple[str, str]] = [("response_format", "text")]
    if prompt.strip() and "prompt" not in dropped:
        fields.append(("prompt", prompt.strip()))
    if "language" not in dropped:
        fields.append(("language", "ru"))

    parts: list[bytes] = []
    for name, value in fields:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
        )
    parts.append(
        (
            f'--{boundary}\r\n'
            'Content-Disposition: form-data; name="file"; filename="input.wav"\r\n'
            'Content-Type: audio/wav\r\n\r\n'
        ).encode("utf-8")
        + wav
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), boundary

def _same_voice_other_case(message: str) -> str | None:
    """Находит в тексте ошибки голос по имени, но в другом регистре."""
    lowered = message.lower()
    start = 0
    while True:
        pos = lowered.find(DEFAULT_VOICE, start)
        if pos == -1:
            return None
        spelling = message[pos : pos + len(DEFAULT_VOICE)]
        if spelling != DEFAULT_VOICE:
            return spelling
        start = pos + len(DEFAULT_VOICE)

def _drop_first_match(message: str, fields: tuple[str, ...], dropped: set[str]) -> bool:
    lowered = message.lower()
    for field in fields:
        if field not in dropped and field in lowered:
            dropped.add(field)
            return True
    return False

def _error_text(status: int, raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return f"HTTP {status}"
    try:
        data = json.loads(text)
    except ValueError:
        return f"HTTP {status}: {text[:300]}"
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message") if isinstance(error.get("message"), str) else json.dumps(error, ensure_ascii=False)
            return f"HTTP {status}: {str(message)[:300]}"
        if isinstance(error, str):
            return f"HTTP {status}: {error[:300]}"
        message = data.get("message") or data.get("detail") or json.dumps(data, ensure_ascii=False)
        return f"HTTP {status}: {str(message)[:300]}"
    return f"HTTP {status}: {text[:300]}"

def _clean_transcript(text: str) -> str:
    """Убирает латинские двойники в русском тексте и случайный префикс словаря."""
    text = " ".join(text.replace("\u00a0", " ").split())
    lowered = text.lower()
    if lowered.startswith("vocabulary:"):
        text = text.split(":", 1)[1].strip()
    if any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in text):
        text = text.translate(_LATIN_LOOKALIKES)
    return text.strip(" .") and text.strip() or text.strip()


def _plain_transcript(text: str) -> str:
    """Схлопывает пробелы. Латинские двойники здесь не трогаем: v4 пишет и по-английски."""
    return " ".join(text.replace("\u00a0", " ").split())


def _audible_wav(wav: bytes) -> bytes | None:
    """Срезает тишину по краям. None, если громкого куска нет: модели его не отдают."""
    parsed = _wav_pcm16(wav)
    if parsed is None:
        return wav
    rate, samples = parsed
    if not samples:
        return None
    frame = max(1, int(rate * 0.02))
    pad = int(rate * 0.08)
    loud_at = None
    loud_end = None
    for start in range(0, len(samples), frame):
        window = samples[start:start + frame]
        energy = sum(sample * sample for sample in window) / len(window)
        if (energy ** 0.5) / 32768 >= 0.012:
            if loud_at is None:
                loud_at = start
            loud_end = start + len(window)
    if loud_at is None or loud_end is None:
        return None
    begin = max(0, loud_at - pad)
    end = min(len(samples), loud_end + pad)
    if end - begin >= len(samples) - frame:
        return wav
    return _wav_bytes(rate, samples[begin:end])


def _wav_pcm16(wav: bytes):
    if len(wav) < 44 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        return None
    pos = 12
    audio_format = channels = rate = bits = None
    data = b""
    while pos + 8 <= len(wav):
        kind = wav[pos:pos + 4]
        size = struct.unpack_from("<I", wav, pos + 4)[0]
        body = wav[pos + 8:pos + 8 + size]
        if kind == b"fmt " and len(body) >= 16:
            audio_format, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", body)
        elif kind == b"data":
            data = body
        pos += 8 + size + (size % 2)
    if audio_format != 1 or channels != 1 or bits != 16 or not rate or len(data) < 2:
        return None
    count = len(data) // 2
    samples = list(struct.unpack("<" + "h" * count, data[:count * 2]))
    return rate, samples


def _wav_bytes(rate: int, samples: list[int]) -> bytes:
    pcm = struct.pack("<" + "h" * len(samples), *samples)
    return _pcm_wav(rate, pcm)


def _pcm_wav(rate: int, pcm: bytes) -> bytes:
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        rate,
        rate * 2,
        2,
        16,
        b"data",
        len(pcm),
    )
    return header + pcm


def _text_of(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        return text
    if isinstance(data, dict):
        for key in ("text", "transcript", "result"):
            value = data.get(key)
            if isinstance(value, str):
                return value.strip()
    return text

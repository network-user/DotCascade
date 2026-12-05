"""Один разговор Haru на все реплики беседы.

Модель отвечает кадром на каждый кадр, который слышит. Короткий файл заканчивается
вместе с речью ребёнка, и в ответ попадает тишина. После файла сюда подаётся тишина,
пока Haru не договорит, и только потом следующая реплика того же разговора.
"""

from __future__ import annotations

import array
import base64
import json
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from bench.measure import vmhwm_kb

RATE = 24000
FRAME = 3200
FRAME_S = FRAME / RATE
REPLY_S = 20.0
WAIT_S = 8.0
QUIET_S = 1.2
SPEECH_RMS = 500
READY_TIMEOUT_S = 900.0
FRAME_TIMEOUT_S = 180.0


class HaruError(RuntimeError):
    """Разговор не дошёл до ответа: воркер закрылся или не прислал кадр."""


class HaruPartial(HaruError):
    """Воркер оборвался после части ходов. Готовые ходы уже лежат в produced."""

    def __init__(self, message: str, produced: list[tuple], failed: Path | None) -> None:
        super().__init__(message)
        self.produced = produced
        self.failed = failed


@dataclass
class Frame:
    pcm: bytes
    text: str


def is_word(text: str) -> bool:
    """В кадре есть речь. Пробел у Haru значит, что он замолчал."""
    return any(ch.isalnum() for ch in text)


def rms(pcm: bytes) -> float:
    count = len(pcm) // 2
    if count == 0:
        return 0.0
    total = 0
    for index in range(count):
        sample = int.from_bytes(pcm[index * 2:index * 2 + 2], "little", signed=True)
        total += sample * sample
    return (total / count) ** 0.5


def is_speech(frame: Frame) -> bool:
    return is_word(frame.text) or rms(frame.pcm) >= SPEECH_RMS


def take_reply(push_silence, *, reply_frames: int, wait_frames: int, quiet_frames: int) -> tuple[bytes, str, bool]:
    """Кадры после реплики ребёнка, пока модель говорит и чуть-чуть после.

    Третье значение истинно, если модель так и не замолчала до потолка reply_frames.
    """
    spoken = False
    quiet = 0
    audio = bytearray()
    parts: list[str] = []
    hit_cap = False
    for index in range(reply_frames):
        frame = push_silence()
        audio += frame.pcm
        if is_word(frame.text):
            parts.append(frame.text)
        if is_speech(frame):
            spoken = True
            quiet = 0
            continue
        if spoken:
            quiet += 1
            if quiet >= quiet_frames:
                break
        elif index + 1 >= wait_frames:
            break
    else:
        hit_cap = spoken
    return bytes(audio), " ".join("".join(parts).split()), hit_cap


def merge_reply(during: list[Frame], tail_audio: bytes, tail_text: str) -> tuple[bytes, str]:
    """Речь, пока ребёнок ещё говорит, плюс хвост после его файла.

    Haru полнодуплексный: текст кадра — это то, что модель уже начала говорить,
    на кадр раньше слышимого. Хвост тишины без этих кадров оставляет последний слог.
    """
    audio = bytearray()
    parts: list[str] = []
    for frame in during:
        audio += frame.pcm
        if is_word(frame.text):
            parts.append(frame.text)
    audio += tail_audio
    if tail_text.strip():
        parts.append(tail_text)
    return bytes(audio), " ".join("".join(parts).split())


_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]{2,}")
_VOWEL = re.compile(r"[аеёиоуыэюяaeiouy]", re.IGNORECASE)


def speech_quality(text: str) -> str:
    """ok, thin, empty или mumble. Короткий обрывок и слоговая каша — не реплика."""
    if not text.strip():
        return "empty"
    words = _WORD.findall(text)
    real = [word for word in words if len(word) >= 3 and _VOWEL.search(word)]
    long_words = [word for word in real if len(word) >= 4]
    if len(words) >= 6 and len(long_words) * 3 < len(words):
        return "mumble"
    if words and not real:
        return "mumble"
    if len(real) >= 2 and long_words:
        return "ok"
    return "thin"


def read_wav(path: Path) -> array.array:
    """Моно PCM16. Подготовка статьи уже пишет 24 кГц, другая частота растягивается линейно."""
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise HaruError(f"{path} не моно PCM16")
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if rate == RATE or rate <= 0 or len(samples) == 0:
        return samples
    stretched = array.array("h")
    last = len(samples) - 1
    steps = max(1, int(len(samples) * RATE / rate))
    for index in range(steps):
        position = index * (len(samples) - 1) / max(1, steps - 1)
        left = int(position)
        frac = position - left
        right = min(left + 1, last)
        value = samples[left] * (1 - frac) + samples[right] * frac
        stretched.append(int(max(-32768, min(32767, round(value)))))
    return stretched


def frames_of(samples: array.array) -> list[array.array]:
    """Целые кадры модели. Хвост короче кадра дополняется тишиной, иначе он пропадёт."""
    if len(samples) == 0:
        samples = array.array("h", [0] * FRAME)
    out: list[array.array] = []
    for start in range(0, len(samples), FRAME):
        piece = samples[start:start + FRAME]
        if len(piece) < FRAME:
            piece.extend([0] * (FRAME - len(piece)))
        out.append(piece)
    return out


def encode_pcm(samples: array.array) -> str:
    raw = samples
    if sys.byteorder != "little":
        raw = array.array("h", samples)
        raw.byteswap()
    return base64.b64encode(raw.tobytes()).decode("ascii")


def decode_pcm(text: str) -> bytes:
    raw = base64.b64decode(text)
    if len(raw) % 2 != 0:
        raise HaruError("кадр воркера содержит нечётное число байт")
    return raw


def write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(pcm or b"\x00\x00" * FRAME)


class _Worker:
    def __init__(self, argv: list[str], stderr_path: Path) -> None:
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr = stderr_path.open("wb")
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
        )
        self._queue: queue.Queue[dict | None] = queue.Queue()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        self.seq = 0
        self.conv = "call"

    def _read(self) -> None:
        stdout = self.proc.stdout
        assert stdout is not None
        while True:
            line = stdout.readline()
            if not line:
                self._queue.put(None)
                return
            try:
                self._queue.put(json.loads(line.decode("utf-8")))
            except json.JSONDecodeError as exc:
                self._queue.put({"type": "error", "error": {"message": f"не JSON: {exc}"}})
                return

    def send(self, payload: dict) -> None:
        stdin = self.proc.stdin
        if stdin is None:
            raise HaruError("воркер уже закрыт")
        stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        stdin.flush()

    def recv(self, timeout: float) -> dict:
        try:
            message = self._queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise HaruError(f"воркер молчит дольше {timeout:.0f} с") from exc
        if message is None:
            raise HaruError("воркер закрыл stdout")
        if message.get("type") in {"error", "fatal"}:
            error = message.get("error") or {}
            detail = error.get("message") if isinstance(error, dict) else str(error)
            raise HaruError(str(detail or message.get("type")))
        return message

    def recv_type(self, kind: str, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise HaruError(f"нет сообщения {kind}")
            message = self.recv(left)
            if message.get("type") == "progress":
                continue
            if message.get("type") != kind:
                raise HaruError(f"ожидался {kind}, пришло {message.get('type')}")
            return message

    def start(self, timeout: float) -> None:
        self.recv_type("ready", timeout)
        self.send({"type": "dialogue", "id": self.conv, "sample_rate": RATE})
        self.recv_type("chunk", FRAME_TIMEOUT_S)

    def push(self, samples: array.array) -> Frame:
        self.send({
            "type": "chunk",
            "id": self.conv,
            "seq": self.seq,
            "pcm": encode_pcm(samples),
        })
        self.seq += 1
        message = self.recv_type("chunk", FRAME_TIMEOUT_S)
        return Frame(decode_pcm(str(message.get("pcm") or "")), str(message.get("text") or ""))

    def hang_up(self) -> None:
        self.send({"type": "hang_up", "id": self.conv})
        deadline = time.monotonic() + FRAME_TIMEOUT_S
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return
            message = self.recv(left)
            if message.get("type") == "end":
                return

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._thread.join(timeout=2)
        if self.proc.stdout is not None:
            self.proc.stdout.close()
        self._stderr.close()


def silence() -> array.array:
    return array.array("h", [0] * FRAME)


def run_conversation(
    argv: list[str],
    turns: list[Path],
    out_dir: Path,
    stderr_path: Path,
    rss_out: list[int] | None = None,
) -> list[tuple[Path, Path, str, float]]:
    """Слушает каждую реплику, пишет WAV ответа и возвращает путь, текст и секунды.

    Если воркер умирает на середине, HaruPartial несёт уже записанные ходы.
    Сессия, которая 20 секунд бормочет слогами, дальше не кормится.
    rss_out receives one peak VmHWM of this worker, in KiB. The sample is taken
    before close, because /proc/<pid> disappears after wait.
    """
    worker = _Worker(argv, stderr_path)
    results: list[tuple[Path, Path, str, float]] = []
    current: Path | None = None
    peak: int | None = None

    def note() -> None:
        nonlocal peak
        if rss_out is None:
            return
        try:
            current_kb = vmhwm_kb(worker.proc.pid)
        except OSError:
            return
        if isinstance(current_kb, int) and (peak is None or current_kb > peak):
            peak = current_kb

    try:
        note()
        worker.start(READY_TIMEOUT_S)
        reply_frames = max(1, int(REPLY_S / FRAME_S))
        wait_frames = max(1, int(WAIT_S / FRAME_S))
        quiet_frames = max(1, int(QUIET_S / FRAME_S))
        for wav in turns:
            current = wav
            started = time.perf_counter()
            during: list[Frame] = []
            for piece in frames_of(read_wav(wav)):
                during.append(worker.push(piece))
            tail_audio, tail_text, hit_cap = take_reply(
                lambda: worker.push(silence()),
                reply_frames=reply_frames,
                wait_frames=wait_frames,
                quiet_frames=quiet_frames,
            )
            audio, text = merge_reply(during, tail_audio, tail_text)
            dest = out_dir / f"{wav.stem}.wav"
            write_wav(dest, audio)
            text_path = out_dir / f"{wav.stem}.txt"
            text_path.write_text(text, encoding="utf-8")
            results.append((wav, dest, text, time.perf_counter() - started))
            note()
            if hit_cap and speech_quality(text) == "mumble":
                raise HaruPartial(
                    "модель не замолкает и бормочет вместо фразы; следующие реплики этой сессии не запускались",
                    results,
                    wav,
                )
        worker.hang_up()
        note()
    except HaruPartial:
        raise
    except HaruError as exc:
        failed = current
        if results and current is not None and results[-1][0] == current:
            failed = None
        if failed is None and not results and turns:
            failed = turns[0]
        raise HaruPartial(str(exc), results, failed) from exc
    finally:
        note()
        if rss_out is not None and peak is not None:
            rss_out.append(peak)
        worker.close()
    return results

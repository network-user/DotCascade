"""Локальный сервер страницы speech.cpp и API звонка Деду Морозу.

Запуск: python app\\server.py (или через scripts\\run.ps1).
Только 127.0.0.1:8765. Сам HTTP-сервер на стандартной библиотеке.
Распознавание грузит GigaAM в этом же процессе.

Страница: tools\\server\\page, GET / и GET /page/<файл>.
/health, /speech/ и /v1/ (включая WebSocket Live и Talk) уходят на speech.cpp,
127.0.0.1:8091. /api/* остаётся здесь.

API:
    GET  /api/preset     -> persona\\call.json как есть
    GET  /api/presets    -> {"default","presets":[{"id","title","hint","voice","speaker","persona"}]}
    GET  /api/voices     -> {"default","voices":[{"id","label","hint","group"}]}
    GET  /api/asr-models -> {"default","models":[{"id","label","hint","group","removable"}]}
    POST /api/asr-models {"label","model","language"?,"head"?} -> список моделей
    POST /api/asr-models/remove {"id"} -> {"removed": id}
    GET  /api/text-agent -> {"provider","base_url","model","models","extra","token_set"}
    POST /api/text-agent {"provider"?,"base_url"?,"model"?,"token"?,"extra"?,"refresh"?}
                         -> те же поля, токен в ответ не входит
    POST /api/session    {"name","facts","gift","voice"?,"preset"?,"asr"?,"text_model"?}
                         -> {"session_id","greeting"?}
    POST /api/turn       multipart(session_id + file|text) или json {"session_id","text"}
                         -> {"user_text","answer_text","audio_url"}
    POST /api/turn/stream  тот же вход, ответ ndjson: user, answer, pcm (base64), done
    POST /api/speak      {"input","voice":"silero:…"} -> SSE speech.audio, как у speech.cpp
    POST /api/interrupt  {"session_id"} -> {"interrupted": bool}
    GET  /api/audio/{id} -> WAV

Сессии, история разговора и WAV живут только в памяти.
Токен текстовой модели лежит отдельно и защищён DPAPI.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import socket
import threading
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from asr_catalog import add_asr_model, asr_catalog, default_asr_id, remove_asr_model, resolve_asr
from dialogue import Dialogue
from llm_client import LlmError, answer
from presets import PresetError, Presets
from text_agent import AuthError, TextAgentError, public_settings, resolve_route, save_settings
from speech_client import (
    SpeechError,
    default_voice_id,
    open_pcm,
    resolve_voice,
    speech_sse,
    synthesize,
    transcribe,
    voice_catalog,
)

BASE_DIR = Path(__file__).resolve().parents[1]
PAGE_DIR = BASE_DIR / "tools" / "server" / "page"
PERSONA_DIR = BASE_DIR / "persona"
try:
    PRESETS = Presets(PERSONA_DIR)
except PresetError as exc:
    raise SystemExit(f"Пресеты звонка не загрузились: {exc}") from exc

HOST = "127.0.0.1"
PORT = int(os.environ.get("DOTCASCADE_PORT", "8765"))
UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = int(os.environ.get("DOTCASCADE_UPSTREAM_PORT", "8091"))

# Не копировать с ответа speech.cpp: тело уже без chunked-рамки, сокет наш.
HOP_BY_HOP = frozenset({"transfer-encoding", "connection", "keep-alive"})

MAX_BODY_BYTES = 25 * 1024 * 1024
MAX_AUDIO_KEEP = 64  # сколько последних WAV держать в памяти
MAX_SESSIONS = 32

STATE_LOCK = threading.Lock()  # короткие мутации сессий и аудио
TURN_LOCK = threading.Lock()   # один диалоговый ход за раз (CPU-модель не параллелят)

SESSIONS: dict[str, dict] = {}
SESSION_ORDER: deque[str] = deque()
AUDIO: dict[str, bytes] = {}
AUDIO_ORDER: deque[str] = deque()

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".wav": "audio/wav",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".mjs": "text/javascript; charset=utf-8",
}

# --------------------------------------------------------------------- утилиты

def _clean(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""

def _voice_id(value: object) -> str:
    raw = _clean(value)
    return resolve_voice(raw or None)["id"]

def _asr_id(value: object) -> str:
    raw = _clean(value)
    return resolve_asr(raw or None)["id"]


def _preset(value: object) -> dict[str, str]:
    """Пустое поле — основной пресет. Неизвестный id — ошибка запроса."""
    try:
        return PRESETS.get(_clean(value) or None)
    except KeyError as exc:
        raise ValueError("Неизвестный пресет") from exc

def _asr_prompt(session: dict) -> str:
    """Словарь для Qwen3-ASR: имя, подарок и слова из фактов, без инструкции."""
    words: list[str] = []
    for piece in (session.get("name") or "", session.get("gift") or ""):
        piece = piece.strip()
        if piece and piece not in words:
            words.append(piece)
    for piece in re.split(r"[^\wёЁ-]+", session.get("facts") or ""):
        if len(piece) >= 3 and piece not in words:
            words.append(piece)
    return "Vocabulary: " + ", ".join(words[:12]) + "."

def _calm_if_scared(user_text: str, name: str) -> str | None:
    """Испуг не отдаём модели: одна и та же спокойная фраза, без сказки и без вопросов."""
    norm = re.sub(r"\bне\s+(?:боюсь|плачу|плачет|страшно)\b", "", user_text.lower().replace("ё", "е"))
    cues = (
        "мне страшно",
        "я боюсь",
        "боюсь",
        "плачу",
        "плачет",
        "позови мам",
        "позови пап",
        "хочу к маме",
        "хочу к папе",
        "где мама",
        "где папа",
    )
    if not any(cue in norm for cue in cues):
        return None
    who = "папу" if "пап" in norm and "мам" not in norm else "маму"
    child = name.strip() or "родной"
    return f"Хорошо, {child}. Можно позвать {who}."

def _store_audio(data: bytes) -> str:
    audio_id = uuid.uuid4().hex
    with STATE_LOCK:
        AUDIO[audio_id] = data
        AUDIO_ORDER.append(audio_id)
        while len(AUDIO_ORDER) > MAX_AUDIO_KEEP:
            stale = AUDIO_ORDER.popleft()
            AUDIO.pop(stale, None)
    return audio_id

def _parse_multipart(body: bytes, boundary: str) -> dict[str, tuple[str | None, bytes]]:
    """Минимальный парсер multipart/form-data: имя -> (filename | None, данные)."""
    marker = b"--" + boundary.encode("ascii")
    parts: dict[str, tuple[str | None, bytes]] = {}
    for chunk in body.split(marker)[1:]:
        if chunk.startswith(b"--"):
            break
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        raw_headers, sep, payload = chunk.partition(b"\r\n\r\n")
        if not sep:
            continue
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        disposition = raw_headers.decode("utf-8", errors="replace")
        name_match = re.search(r'name="([^"]*)"', disposition)
        if not name_match:
            continue
        file_match = re.search(r'filename="([^"]*)"', disposition)
        filename = file_match.group(1) if file_match else None
        parts[name_match.group(1)] = (filename, payload)
    return parts

def _is_upstream(path: str) -> bool:
    """Пути speech.cpp. /api сюда не входит и в прокси не попадает."""
    if path == "/api" or path.startswith("/api/"):
        return False
    return path == "/health" or path.startswith("/speech/") or path.startswith("/v1/")


def _wants_websocket(headers) -> bool:
    upgrade = headers.get("Upgrade", "")
    return any(part.strip().lower() == "websocket" for part in upgrade.split(","))


def _rewrite_origin(value: str) -> str:
    """speech serve принимает Origin только своего порта. Страница открыта у нас."""
    ours = {
        f"http://{HOST}:{PORT}",
        f"http://localhost:{PORT}",
        f"http://[::1]:{PORT}",
    }
    if value.strip().lower() in ours:
        return f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}"
    return value


# ---------------------------------------------------------------------- хендлер

class Handler(BaseHTTPRequestHandler):
    server_version = "DotMoroz/1.0"

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/preset":
            self._handle_preset()
        elif path == "/api/presets":
            self._handle_presets()
        elif path == "/api/voices":
            self._handle_voices()
        elif path == "/api/asr-models":
            self._handle_asr_models()
        elif path == "/api/text-agent":
            self._handle_text_agent()
        elif path.startswith("/api/audio/"):
            self._handle_audio(unquote(path[len("/api/audio/") :]))
        elif not self._serve_upstream():
            self._handle_static(path)

    def do_POST(self) -> None:
        self._streaming = False
        path = urlparse(self.path).path
        if path in (
            "/api/session",
            "/api/turn",
            "/api/turn/stream",
            "/api/speak",
            "/api/interrupt",
            "/api/asr-models",
            "/api/asr-models/remove",
            "/api/text-agent",
        ):
            self._post_api(path)
        elif not self._serve_upstream():
            self._send_json(404, {"error": f"Неизвестный путь {path}"})

    def do_PUT(self) -> None:
        self._upstream_or_missing()

    def do_DELETE(self) -> None:
        self._upstream_or_missing()

    def _post_api(self, path: str) -> None:
        try:
            if path == "/api/session":
                self._handle_session()
            elif path == "/api/turn":
                self._handle_turn()
            elif path == "/api/turn/stream":
                self._handle_turn_stream()
            elif path == "/api/speak":
                self._handle_speak_silero()
            elif path == "/api/interrupt":
                self._handle_interrupt()
            elif path == "/api/asr-models":
                self._handle_asr_add()
            elif path == "/api/asr-models/remove":
                self._handle_asr_remove()
            elif path == "/api/text-agent":
                self._handle_text_agent_save()
            else:
                self._send_json(404, {"error": f"Неизвестный путь {path}"})
        except AuthError as exc:
            self._fail(400, str(exc))
        except (SpeechError, LlmError, TextAgentError) as exc:
            self._fail(502, str(exc))
        except ValueError as exc:  # битый JSON/multipart, слишком большой запрос
            self._fail(400, str(exc))
        except Exception as exc:  # поток не должен падать молча
            print(f"[server] ошибка на {path}: {exc}")
            self._fail(500, f"Внутренняя ошибка: {exc}")

    def _upstream_or_missing(self) -> None:
        if not self._serve_upstream():
            path = urlparse(self.path).path
            self._send_json(404, {"error": f"Неизвестный путь {path}"})

    def _serve_upstream(self) -> bool:
        path = urlparse(self.path).path
        if not _is_upstream(path):
            return False
        if _wants_websocket(self.headers):
            self._tunnel_websocket()
        else:
            self._proxy_http()
        return True

    # ---------------------------------------------------------------- GET

    def _handle_preset(self) -> None:
        raw = (PERSONA_DIR / "call.json").read_bytes()
        self._send_raw(200, "application/json; charset=utf-8", raw)

    def _handle_presets(self) -> None:
        self._send_json(200, PRESETS.public())

    def _handle_voices(self) -> None:
        self._send_json(200, {"default": default_voice_id(), "voices": voice_catalog()})

    def _handle_asr_models(self) -> None:
        self._send_json(200, {"default": default_asr_id(), "models": asr_catalog()})

    def _handle_text_agent(self) -> None:
        self._send_json(200, public_settings())

    def _handle_text_agent_save(self) -> None:
        self._send_json(200, save_settings(self._parse_payload()))

    def _handle_asr_add(self) -> None:
        data = self._parse_payload()
        added = add_asr_model(
            _clean(data.get("label")),
            _clean(data.get("model")),
            _clean(data.get("language")) or "ru",
            _clean(data.get("head")) or "e2e",
        )
        self._send_json(200, {"model": added, "default": default_asr_id(), "models": asr_catalog()})

    def _handle_asr_remove(self) -> None:
        data = self._parse_payload()
        asr_id = _clean(data.get("id"))
        remove_asr_model(asr_id)
        self._send_json(200, {"removed": asr_id, "default": default_asr_id(), "models": asr_catalog()})

    def _handle_audio(self, audio_id: str) -> None:
        with STATE_LOCK:
            data = AUDIO.get(audio_id)
        if data is None:
            self._send_json(404, {"error": "Звук не найден или устарел"})
            return
        self._send_raw(200, "audio/wav", data)

    def _handle_static(self, path: str) -> None:
        root = PAGE_DIR.resolve()
        if path in ("", "/"):
            target = (PAGE_DIR / "index.html").resolve()
        elif path.startswith("/page/"):
            target = (PAGE_DIR / unquote(path[len("/page/") :])).resolve()
        else:
            self._send_json(404, {"error": "Файл не найден"})
            return
        if not target.is_relative_to(root) or not target.is_file():
            self._send_json(404, {"error": "Файл не найден"})
            return
        mime = MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send_raw(200, mime, target.read_bytes())

    # --------------------------------------------------------------- POST

    def _handle_session(self) -> None:
        data = self._parse_payload()
        name = _clean(data.get("name"))
        facts = _clean(data.get("facts"))
        gift = _clean(data.get("gift"))
        if not name or not facts or not gift:
            self._send_json(400, {"error": "Нужны непустые поля name, facts и gift"})
            return
        preset = _preset(data.get("preset"))
        voice = _voice_id(data.get("voice") or preset["voice"])
        asr = _asr_id(data.get("asr"))
        route = resolve_route(_clean(data.get("text_model")) or None)
        system = preset["system"]
        if route.extra:
            system = system.rstrip() + "\n" + route.extra
        session_id = uuid.uuid4().hex
        greeting = None
        if data.get("prepare_greeting") is True:
            greeting_text = preset["greeting"].replace("{name}", name)
            with TURN_LOCK:
                rate, stream = open_pcm(greeting_text, voice, preset["instructions"])
                try:
                    pcm = stream.read()
                finally:
                    stream.close()
            if not pcm:
                raise SpeechError("Не удалось озвучить приветствие")
            greeting = {"text": greeting_text, "rate": rate, "audio": base64.b64encode(pcm).decode("ascii")}
        dialogue = Dialogue(system, name, facts, gift)
        if greeting:
            dialogue.add_assistant(greeting["text"])
        with STATE_LOCK:
            SESSIONS[session_id] = {
                "dialogue": dialogue,
                "pending": greeting["text"] if greeting else None,
                "name": name,
                "facts": facts,
                "gift": gift,
                "voice": voice,
                "asr": asr,
                "text": route,
                "instructions": preset["instructions"],
                "gen": 0,
                "heard": False,
            }
            SESSION_ORDER.append(session_id)
            while len(SESSION_ORDER) > MAX_SESSIONS:
                stale = SESSION_ORDER.popleft()
                SESSIONS.pop(stale, None)
        result = {"session_id": session_id}
        if greeting:
            result["greeting"] = greeting
        self._send_json(200, result)

    def _handle_interrupt(self) -> None:
        data = self._parse_payload()
        session_id = _clean(data.get("session_id"))
        with STATE_LOCK:
            session = SESSIONS.get(session_id)
            interrupted = False
            if session is not None:
                # gen сдвигается, чтобы текущий поток синтеза перестал писать звук.
                session["gen"] = session.get("gen", 0) + 1
                pending = session.get("pending")
                heard = bool(session.get("heard"))
                session["pending"] = None
                session["heard"] = False
                if pending:
                    interrupted = True
                    dialogue = session["dialogue"]
                    if heard:
                        # Ребёнок уже услышал начало: реплика остаётся в памяти.
                        if not dialogue.ends_with_assistant(pending):
                            dialogue.add_assistant(pending)
                    else:
                        dialogue.drop_last_assistant(pending)
        self._send_json(200, {"interrupted": interrupted})

    def _handle_turn(self) -> None:
        data = self._parse_payload()
        session_id = _clean(data.get("session_id"))
        with STATE_LOCK:
            session = SESSIONS.get(session_id)
        if session is None:
            self._send_json(404, {"error": "Сессия не найдена: позвони заново"})
            return

        with TURN_LOCK:
            with STATE_LOCK:
                session = SESSIONS.get(session_id)
            if session is None:
                self._send_json(404, {"error": "Сессия не найдена: позвони заново"})
                return
            # Подтверждение и запись истории идут под TURN_LOCK: два параллельных
            # /api/turn не задвоят одну pending-реплику.
            self._confirm_pending(session)
            dialogue: Dialogue = session["dialogue"]

            wav_bytes = data.get("file")
            text = _clean(data.get("text"))
            if isinstance(wav_bytes, (bytes, bytearray)) and wav_bytes:
                user_text = transcribe(bytes(wav_bytes), prompt=_asr_prompt(session), model_id=session.get("asr"))
            elif text:
                user_text = text
            else:
                self._send_json(400, {"error": "Нужен файл file (WAV) или поле text"})
                return
            user_text = user_text.strip()
            if not user_text:
                self._send_json(400, {"error": "Речь не распознана, попробуй ещё раз"})
                return

            dialogue.add_user(user_text)
            answer_text = _calm_if_scared(user_text, session.get("name") or "") or answer(
                dialogue.messages(), session.get("text")
            )
            speech_wav = synthesize(answer_text, session.get("voice"), session.get("instructions"))
            audio_id = _store_audio(speech_wav)
            if not dialogue.ends_with_assistant(answer_text):
                dialogue.add_assistant(answer_text)

            with STATE_LOCK:
                session["pending"] = answer_text

        self._send_json(
            200,
            {
                "user_text": user_text,
                "answer_text": answer_text,
                "audio_url": f"/api/audio/{audio_id}",
            },
        )

    def _handle_turn_stream(self) -> None:
        """Ход звонка потоком: текст сразу, PCM по мере синтеза, без целого WAV в конце."""
        data = self._parse_payload()
        session_id = _clean(data.get("session_id"))
        with STATE_LOCK:
            session = SESSIONS.get(session_id)
        if session is None:
            self._send_json(404, {"error": "Сессия не найдена: позвони заново"})
            return

        with TURN_LOCK:
            with STATE_LOCK:
                session = SESSIONS.get(session_id)
            if session is None:
                self._send_json(404, {"error": "Сессия не найдена: позвони заново"})
                return
            self._confirm_pending(session)
            with STATE_LOCK:
                session["gen"] = session.get("gen", 0) + 1
                my_gen = session["gen"]
                session["heard"] = False
            dialogue: Dialogue = session["dialogue"]

            user_text = self._user_text(session, data)
            if user_text is None:
                return
            with STATE_LOCK:
                if session.get("gen") != my_gen:
                    self._send_json(409, {"error": "Ход прерван"})
                    return
            dialogue.add_user(user_text)
            try:
                answer_text = _calm_if_scared(user_text, session.get("name") or "") or answer(
                    dialogue.messages(), session.get("text")
                )
            except LlmError:
                dialogue.pop_last()
                raise

            with STATE_LOCK:
                if session.get("gen") != my_gen:
                    dialogue.pop_last()
                    self._send_json(409, {"error": "Ход прерван"})
                    return
                if not dialogue.ends_with_assistant(answer_text):
                    dialogue.add_assistant(answer_text)
                session["pending"] = answer_text

            self._begin_ndjson()
            self._write_event({"type": "user", "text": user_text})
            self._write_event({"type": "answer", "text": answer_text})
            print(
                f"[turn] услышал {len(user_text)} симв., ответ {len(answer_text)} симв., "
                f"в памяти {len(dialogue)} реплик",
                flush=True,
            )

            rate, resp = open_pcm(answer_text, session.get("voice"), session.get("instructions"))
            try:
                while True:
                    with STATE_LOCK:
                        if session.get("gen") != my_gen:
                            break
                    chunk = resp.read(9600)
                    if not chunk:
                        break
                    self._write_event(
                        {
                            "type": "pcm",
                            "rate": rate,
                            "audio": base64.b64encode(chunk).decode("ascii"),
                        }
                    )
                    with STATE_LOCK:
                        if session.get("gen") == my_gen:
                            session["heard"] = True
            finally:
                resp.close()

            with STATE_LOCK:
                still = session.get("gen") == my_gen
            if still:
                self._write_event({"type": "done"})

    def _user_text(self, session: dict, data: dict) -> str | None:
        wav_bytes = data.get("file")
        text = _clean(data.get("text"))
        if isinstance(wav_bytes, (bytes, bytearray)) and wav_bytes:
            user_text = transcribe(bytes(wav_bytes), prompt=_asr_prompt(session), model_id=session.get("asr"))
        elif text:
            user_text = text
        else:
            self._send_json(400, {"error": "Нужен файл file (WAV) или поле text"})
            return None
        user_text = user_text.strip()
        if not user_text:
            self._send_json(400, {"error": "Речь не распознана, скажи ещё раз"})
            return None
        return user_text

    def _handle_speak_silero(self) -> None:
        """Текст вкладки «Сказать» голосом Silero. Поток тот же, что speech.cpp отдаёт для pcm+sse."""
        data = self._parse_payload()
        voice = data.get("voice")
        text = data.get("input")
        if not isinstance(voice, str) or not voice.startswith("silero:"):
            raise ValueError("Этот запрос ждёт голос Silero")
        if not isinstance(text, str):
            raise ValueError("Нужен текст input")
        rate, stream = open_pcm(text, voice)
        try:
            pcm = stream.read()
        finally:
            stream.close()
        self.close_connection = True
        self.protocol_version = "HTTP/1.1"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Sample-Rate", str(rate))
        self.send_header("Connection", "close")
        self.end_headers()
        self._streaming = True
        try:
            for frame in speech_sse(pcm):
                self.wfile.write(frame)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _begin_ndjson(self) -> None:
        self._streaming = True
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_event(self, payload: dict) -> None:
        line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.wfile.write(line)
        self.wfile.flush()

    def _fail(self, status: int, message: str) -> None:
        if getattr(self, "_streaming", False):
            try:
                self._write_event({"type": "error", "error": message})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        code = 400 if status == 400 else status
        self._send_json(code, {"error": message})

    @staticmethod
    def _confirm_pending(session: dict) -> None:
        """Предыдущий ответ уже в памяти. Сюда он попадает второй раз только если ход оборвался раньше записи."""
        with STATE_LOCK:
            pending = session["pending"]
            session["pending"] = None
        if pending and not session["dialogue"].ends_with_assistant(pending):
            session["dialogue"].add_assistant(pending)

    # ------------------------------------------------------------ общее

    def _parse_payload(self) -> dict:
        content_type = self.headers.get("Content-Type", "")
        body = self._read_body()
        if content_type.startswith("application/json"):
            return json.loads(body.decode("utf-8")) if body else {}
        if content_type.startswith("multipart/form-data"):
            boundary_match = re.search(r'boundary="?([^";]+)"?', content_type)
            if not boundary_match:
                raise ValueError("В multipart-запросе нет boundary")
            parts = _parse_multipart(body, boundary_match.group(1))
            result: dict[object] = {}
            for name, (filename, payload) in parts.items():
                if name == "file":
                    result[name] = payload if filename else b""
                else:
                    result[name] = payload.decode("utf-8", errors="replace").strip()
            return result
        parsed = parse_qs(body.decode("utf-8"), keep_blank_values=True)
        return {key: value[0] for key, value in parsed.items() if value}

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0:
            return b""
        if length > MAX_BODY_BYTES:
            raise ValueError("Слишком большой запрос")
        return self.rfile.read(length)

    def _send_json(self, status: int, payload: dict) -> None:
        self._send_raw(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _send_raw(self, status: int, content_type: str, data: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # клиент закрыл соединение: страницу закрыли или оборвали звонок

    # --------------------------------------------------------------- прокси

    def _proxy_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        for key, value in self.headers.items():
            low = key.lower()
            if low in HOP_BY_HOP or low in ("host", "content-length"):
                continue
            if low == "origin":
                value = _rewrite_origin(value)
            headers[key] = value
        headers["Host"] = f"{UPSTREAM_HOST}:{UPSTREAM_PORT}"
        return headers

    def _request_body(self) -> bytes | None:
        if self.headers.get("Content-Length") is None:
            return None
        return self._read_body()

    def _proxy_http(self) -> None:
        try:
            body = self._request_body()
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=None)
        started = False
        try:
            conn.request(self.command, self.path, body=body, headers=self._proxy_headers())
            resp = conn.getresponse()
            # HTTP/1.1 и своя chunked-рамка, если длины нет: синтез и /speech/load
            # приходят потоком, а http.client уже снял Transfer-Encoding speech.cpp.
            stream = resp.length is None
            self.protocol_version = "HTTP/1.1"
            self.close_connection = True
            self.send_response(resp.status, resp.reason)
            started = True
            for key, value in resp.getheaders():
                low = key.lower()
                if low in HOP_BY_HOP:
                    continue
                if stream and low == "content-length":
                    continue
                self.send_header(key, value)
            if stream:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                piece = resp.read1(64 * 1024)
                if not piece:
                    break
                if stream:
                    self.wfile.write(f"{len(piece):X}\r\n".encode("ascii"))
                    self.wfile.write(piece)
                    self.wfile.write(b"\r\n")
                else:
                    self.wfile.write(piece)
                self.wfile.flush()
            if stream:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except ConnectionError as exc:
            if not started:
                self._proxy_down(exc)
        except (OSError, http.client.HTTPException) as exc:
            if not started:
                self._proxy_down(exc)
            else:
                print(f"[server] прокси {self.path}: {exc}")
        finally:
            conn.close()

    def _proxy_down(self, exc: BaseException) -> None:
        detail = str(exc).strip() or exc.__class__.__name__
        self._send_json(502, {"error": f"Нет соединения с speech.cpp ({UPSTREAM_HOST}:{UPSTREAM_PORT}): {detail}"})

    def _tunnel_websocket(self) -> None:
        """Исходный handshake на speech.cpp, дальше байты в обе стороны."""
        self.close_connection = True
        try:
            upstream = socket.create_connection((UPSTREAM_HOST, UPSTREAM_PORT))
        except OSError as exc:
            self._proxy_down(exc)
            return
        upstream.settimeout(None)
        try:
            upstream.sendall(self._websocket_request())
            pending = self._buffered_client_bytes()
            if pending:
                upstream.sendall(pending)
        except OSError as exc:
            upstream.close()
            self._proxy_down(exc)
            return

        client = self.connection
        client.settimeout(None)
        self.log_message("websocket %s", self.path)

        def pump(src: socket.socket, dst: socket.socket) -> None:
            try:
                while True:
                    data = src.recv(64 * 1024)
                    if not data:
                        break
                    dst.sendall(data)
            except OSError:
                pass
            finally:
                try:
                    dst.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        back = threading.Thread(target=pump, args=(upstream, client), daemon=True)
        back.start()
        pump(client, upstream)
        back.join()
        upstream.close()

    def _websocket_request(self) -> bytes:
        lines = [f"{self.command} {self.path} {self.request_version}\r\n"]
        saw_host = False
        for key, value in self.headers.items():
            low = key.lower()
            if low == "host":
                value = f"{UPSTREAM_HOST}:{UPSTREAM_PORT}"
                saw_host = True
            elif low == "origin":
                value = _rewrite_origin(value)
            lines.append(f"{key}: {value}\r\n")
        if not saw_host:
            lines.append(f"Host: {UPSTREAM_HOST}:{UPSTREAM_PORT}\r\n")
        lines.append("\r\n")
        return "".join(lines).encode("iso-8859-1", "replace")

    def _buffered_client_bytes(self) -> bytes:
        """Байты, которые rfile уже забрал с сокета вместе с заголовками."""
        sock = self.connection
        sock.settimeout(0)
        parts: list[bytes] = []
        try:
            while True:
                piece = self.rfile.read1(64 * 1024)
                if not piece:
                    break
                parts.append(piece)
        except OSError:
            pass
        finally:
            sock.settimeout(None)
        return b"".join(parts)


def _preload_silero() -> None:
    """Греет Silero v5 до первой реплики. Ошибка здесь не роняет страницу."""
    try:
        from silero_voice import preload

        preload()
        print("[server] Silero v5 готов")
    except Exception as exc:
        print(f"[server] Silero v5 загрузится на первой фразе: {exc}")


def _preload_asr() -> None:
    """Качает GigaAM v4 до первой фразы. Ошибка здесь не роняет страницу."""
    try:
        choice = resolve_asr(default_asr_id())
        if choice["backend"] != "gigaam":
            return
        from gigaam_asr import preload
        preload(choice)
        print(f"[server] распознавание готово: {choice['label']}")
    except Exception as exc:
        print(f"[server] GigaAM загрузится на первой фразе: {exc}")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"Дед Мороз слушает: http://{HOST}:{PORT}/")
    print(f"Страница: {PAGE_DIR}")
    threading.Thread(target=_preload_silero, daemon=True).start()
    threading.Thread(target=_preload_asr, daemon=True).start()
    if os.environ.get("DOTCASCADE_NO_OPEN") != "1":
        threading.Timer(0.8, lambda: os.startfile(f"http://{HOST}:{PORT}/")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Остановка.")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()

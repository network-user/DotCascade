"""HTTP каскада и текстового эндпоинта. Токены в результат не попадают."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_TIMEOUT_S = 600


class CallError(RuntimeError):
    """Сервис ответил отказом или не тем JSON."""


def redact(text: str, secret: str) -> str:
    """Вырезает секрет из текста ошибки. Пустой секрет не трогает строку."""
    if secret and secret in text:
        return text.replace(secret, "***")
    return text


def encode_multipart(session_id: str, wav: Path) -> tuple[bytes, str]:
    """Тело multipart, которое разбирает app/server.py."""
    boundary = "----dotcascadebench"
    marker = boundary.encode("ascii")
    file_bytes = wav.read_bytes()
    head = (
        b"--" + marker + b"\r\n"
        b'Content-Disposition: form-data; name="session_id"\r\n\r\n'
        + session_id.encode("utf-8") + b"\r\n"
        b"--" + marker + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="turn.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\n"
    )
    body = head + file_bytes + b"\r\n--" + marker + b"--\r\n"
    return body, "multipart/form-data; boundary=" + boundary


def _read(url: str, data: bytes | None, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read()
        finally:
            exc.close()


def request_json(
    url: str,
    payload: dict | None,
    timeout: float,
    secret: str = "",
    extra_headers: dict[str, str] | None = None,
) -> dict:
    """POST JSON или GET. Тело ошибки возвращается текстом внутри CallError, уже без секрета."""
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    if extra_headers:
        headers.update(extra_headers)
    try:
        status, body = _read(url, data, headers, timeout)
    except urllib.error.URLError as exc:
        raise CallError(redact(f"Нет ответа от {url}: {exc.reason}", secret)) from exc
    text = redact(body.decode("utf-8", errors="replace"), secret)
    try:
        parsed = json.loads(text) if text else {}
    except json.JSONDecodeError as exc:
        raise CallError(f"Ответ {status} не JSON: {text[:500]}") from exc
    if status >= 400:
        message = parsed.get("error") if isinstance(parsed, dict) else None
        raise CallError(str(message or text[:500] or status))
    if not isinstance(parsed, dict):
        raise CallError("Ответ JSON не объект")
    return parsed


def post_bytes(url: str, body: bytes, content_type: str, timeout: float) -> dict:
    """POST уже собранного тела. Используется для WAV одного хода."""
    headers = {"Accept": "application/json", "Content-Type": content_type}
    try:
        status, raw = _read(url, body, headers, timeout)
    except urllib.error.URLError as exc:
        raise CallError(f"Нет ответа от {url}: {exc.reason}") from exc
    text = raw.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text) if text else {}
    except json.JSONDecodeError as exc:
        raise CallError(f"Ответ {status} не JSON: {text[:500]}") from exc
    if status >= 400:
        message = parsed.get("error") if isinstance(parsed, dict) else None
        raise CallError(str(message or text[:500] or status))
    if not isinstance(parsed, dict):
        raise CallError("Ответ JSON не объект")
    return parsed


def download(url: str, dest: Path, timeout: float) -> None:
    """Скачивает WAV ответа. Пустой файл не считается успехом."""
    try:
        status, raw = _read(url, None, {}, timeout)
    except urllib.error.URLError as exc:
        raise CallError(f"Не скачался звук {url}: {exc.reason}") from exc
    if status >= 400 or not raw:
        raise CallError(f"Звук {url} не пришёл, статус {status}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)


def open_session(page: str, card: dict, run: dict, timeout: float) -> str:
    """Сессия каскада. Загруженный id заменяет qwen3-4b из матрицы, если он задан."""
    payload = {
        "name": card["name"].strip(),
        "facts": card["facts"].strip(),
        "gift": card["gift"].strip(),
        "preset": run.get("preset") or "ded-moroz",
    }
    if run.get("voice"):
        payload["voice"] = run["voice"]
    if run.get("asr"):
        payload["asr"] = run["asr"]
    # DOTCASCADE_TEXT_MODEL is set on this process and copied onto the page.
    # The matrix still says qwen3-4b when llama-server loaded a larger file.
    served = os.environ.get("DOTCASCADE_TEXT_MODEL", "").strip()
    named = run.get("text_model")
    text_model = served or (named.strip() if isinstance(named, str) else "")
    if text_model:
        payload["text_model"] = text_model
    opened = request_json(page.rstrip("/") + "/api/session", payload, timeout)
    session_id = opened.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise CallError("Сессия не вернула session_id")
    return session_id


def post_turn(page: str, session_id: str, wav: Path, timeout: float) -> dict:
    """Один ход каскада файлом WAV."""
    body, content_type = encode_multipart(session_id, wav)
    return post_bytes(page.rstrip("/") + "/api/turn", body, content_type, timeout)


def complete_chat(base_url: str, model: str, messages: list[dict[str, str]], key: str, timeout: float) -> str:
    """OpenAI-совместимый chat/completions. Ключ читает вызывающий и сюда передаёт на один запрос."""
    if not base_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise CallError("Адрес текстовой модели должен быть https или localhost")
    headers = {}
    if key:
        headers["Authorization"] = "Bearer " + key
    elif not base_url.startswith(("http://127.0.0.1", "http://localhost")):
        raise CallError("Для внешнего адреса нужен BENCH_LLM_KEY")
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 80,
        "temperature": 0.35,
        "stream": False,
    }
    data = request_json(
        base_url.rstrip("/") + "/chat/completions",
        payload,
        timeout,
        secret=key,
        extra_headers=headers,
    )
    try:
        content = data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise CallError("Неожиданный ответ текстовой модели") from exc
    if not isinstance(content, str) or not content.strip():
        raise CallError("Текстовая модель вернула пустой ответ")
    return content

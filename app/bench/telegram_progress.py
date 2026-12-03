"""Прогресс прогона ботом Telegram.

Токен приходит аргументом или из окружения и на диск не пишется.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

_API_ROOT = "https://api.telegram.org"


def endpoint(token: str, method: str) -> str:
    """Адрес метода Bot API. Токен остаётся только внутри этого URL."""
    return f"{_API_ROOT}/bot{token}/{method}"


def redact(text: str, token: str) -> str:
    """Заменяет токен на ***. Пустой токен не меняет строку."""
    if not token:
        return text
    return text.replace(token, "***")


def from_env() -> tuple[str, str] | None:
    """Читает TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID. Пустое значение отключает отправку."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or ""
    chat_id = os.environ.get("TELEGRAM_CHAT_ID") or ""
    if not token or not chat_id:
        return None
    return token, chat_id


def notify(text: str, token: str, chat_id: str, timeout: float = 30) -> None:
    """POST sendMessage. Тело ошибки приходит уже без токена."""
    payload = {"chat_id": chat_id, "text": text}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"}
    _post(endpoint(token, "sendMessage"), body, headers, timeout, token)


def send_file(path: Path, token: str, chat_id: str, caption: str = "", timeout: float = 60) -> None:
    """POST sendDocument. В теле есть файл, chat_id и подпись, если она не пустая."""
    body, content_type = _encode_document(path, chat_id, caption)
    headers = {"Content-Type": content_type}
    _post(endpoint(token, "sendDocument"), body, headers, timeout, token)


def _post(url: str, data: bytes, headers: dict[str, str], timeout: float, token: str) -> None:
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read()
        finally:
            exc.close()
        text = raw.decode("utf-8", errors="replace") if raw else f"HTTP {exc.code}"
        raise RuntimeError(redact(text, token)) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(redact(str(exc.reason), token)) from None


def _encode_document(path: Path, chat_id: str, caption: str) -> tuple[bytes, str]:
    file_bytes = path.read_bytes()
    filename = path.name.replace('"', "_").replace("\r", "").replace("\n", "")
    boundary = "----dotcascadetelegram"
    marker = boundary.encode("ascii")
    # Граница не должна встречаться в файле, иначе разбор multipart ломается.
    while marker in file_bytes:
        boundary += "x"
        marker = boundary.encode("ascii")
    chunks = [
        _field(marker, "chat_id", chat_id.encode("utf-8")),
    ]
    if caption:
        chunks.append(_field(marker, "caption", caption.encode("utf-8")))
    header = (
        b"--" + marker + b"\r\n"
        b'Content-Disposition: form-data; name="document"; filename="'
        + filename.encode("utf-8") + b'"\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n"
    )
    chunks.append(header + file_bytes + b"\r\n")
    chunks.append(b"--" + marker + b"--\r\n")
    return b"".join(chunks), "multipart/form-data; boundary=" + boundary


def _field(marker: bytes, name: str, value: bytes) -> bytes:
    return (
        b"--" + marker + b"\r\n"
        b'Content-Disposition: form-data; name="' + name.encode("ascii") + b'"\r\n\r\n'
        + value + b"\r\n"
    )

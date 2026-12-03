"""Отправка прогресса в Telegram без выхода в сеть."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.error
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import patch

from bench.telegram_progress import endpoint, from_env, notify, redact, send_file


def _blocked(*args, **kwargs):
    raise AssertionError("запрос в сеть запрещён")


def _http_error(url: str, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, 400, "Bad Request", EmailMessage(), io.BytesIO(body))


class _Ok:
    def __init__(self, body: bytes) -> None:
        self.status = 200
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _Ok:
        return self

    def __exit__(self, *args) -> bool:
        return False


class TelegramProgressTests(unittest.TestCase):
    def setUp(self) -> None:
        self._socket = patch("socket.create_connection", _blocked)
        self._socket.start()
        self.addCleanup(self._socket.stop)

    def test_from_env_is_none_when_empty(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(from_env())
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": "1"}, clear=True):
            self.assertIsNone(from_env())
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": ""}, clear=True):
            self.assertIsNone(from_env())

    def test_from_env_returns_both_values(self) -> None:
        with patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "token-a", "TELEGRAM_CHAT_ID": "77"},
            clear=True,
        ):
            self.assertEqual(from_env(), ("token-a", "77"))

    def test_redact_replaces_every_copy_and_ignores_empty_token(self) -> None:
        self.assertEqual(redact("a SECRET b SECRET", "SECRET"), "a *** b ***")
        self.assertEqual(redact("как было", ""), "как было")

    def test_notify_http_error_hides_token(self) -> None:
        token = "999:secret-token"
        chat_id = "42"
        sent = {}

        def urlopen(request, timeout=None):
            sent["timeout"] = timeout
            sent["data"] = request.data
            url = request.full_url
            method = url.rsplit("/", 1)[-1]
            if method != "sendMessage" or token not in url:
                raise AssertionError("адрес sendMessage собран неверно")
            if "api.telegram.org" not in url:
                raise AssertionError("не тот хост")
            body = f"Bad Request {token} rejected".encode("utf-8")
            raise _http_error(url, body)

        with patch("urllib.request.urlopen", urlopen):
            with self.assertRaises(RuntimeError) as caught:
                notify("привет", token, chat_id)
        message = str(caught.exception)
        if token in message:
            self.fail("токен попал в текст ошибки")
        self.assertIn("***", message)
        self.assertNotIn("api.telegram.org", message)
        payload = json.loads(sent["data"].decode("utf-8"))
        self.assertEqual(payload, {"chat_id": chat_id, "text": "привет"})
        self.assertEqual(sent["timeout"], 30)

    def test_send_file_puts_filename_in_body(self) -> None:
        token = "999:secret-token"
        captured = {}

        def urlopen(request, timeout=None):
            captured["data"] = request.data
            captured["timeout"] = timeout
            url = request.full_url
            method = url.rsplit("/", 1)[-1]
            if method != "sendDocument" or token not in url:
                raise AssertionError("адрес sendDocument собран неверно")
            if token.encode("utf-8") in request.data:
                raise AssertionError("токен попал в тело")
            return _Ok(b'{"ok":true}')

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_bytes(b"hello-file")
            with patch("urllib.request.urlopen", urlopen):
                send_file(path, token, "7", caption="готово")
        data = captured["data"]
        self.assertIn(b"note.txt", data)
        self.assertIn(b"hello-file", data)
        self.assertIn(b'name="chat_id"', data)
        self.assertIn(b"7", data)
        self.assertIn("готово".encode("utf-8"), data)
        self.assertEqual(captured["timeout"], 60)
        self.assertTrue(endpoint(token, "sendDocument").endswith("/sendDocument"))

    def test_send_file_http_error_hides_token(self) -> None:
        token = "999:secret-token"

        def urlopen(request, timeout=None):
            body = f"upload failed {token}".encode("utf-8")
            raise _http_error(request.full_url, body)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_bytes(b"x")
            with patch("urllib.request.urlopen", urlopen):
                with self.assertRaises(RuntimeError) as caught:
                    send_file(path, token, "7")
        if token in str(caught.exception):
            self.fail("токен попал в текст ошибки")
        self.assertIn("***", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

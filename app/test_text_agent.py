"""Настройки текстового агента без сети и без настоящего DPAPI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import text_agent


class TextAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        root = Path(self._dir.name)
        self._old = (
            text_agent.SETTINGS_PATH,
            text_agent.TOKEN_PATH,
            text_agent.protect,
            text_agent.unprotect,
            text_agent.fetch_models,
        )
        text_agent.SETTINGS_PATH = root / "text-agent.json"
        text_agent.TOKEN_PATH = root / "text-agent.token"
        text_agent.protect = lambda data: b"enc:" + data
        text_agent.unprotect = lambda data: data[len(b"enc:") :]
        text_agent.fetch_models = lambda provider, base, token: [
            {"id": "deepseek-chat", "label": "deepseek-chat"},
            {"id": "deepseek-reasoner", "label": "deepseek-reasoner"},
        ]

    def tearDown(self) -> None:
        (
            text_agent.SETTINGS_PATH,
            text_agent.TOKEN_PATH,
            text_agent.protect,
            text_agent.unprotect,
            text_agent.fetch_models,
        ) = self._old
        self._dir.cleanup()

    def test_parse_models_drops_bad_ids(self) -> None:
        payload = {
            "data": [
                {"id": "deepseek-chat", "name": "DeepSeek Chat"},
                {"id": "deepseek-chat", "name": "повтор"},
                "qwen-flash",
                {"id": "bad\nid"},
                {"id": "x" * 201},
                {"id": ""},
                "  ",
            ]
        }
        found = text_agent.parse_models(payload)
        self.assertEqual(
            [("deepseek-chat", "DeepSeek Chat"), ("qwen-flash", "qwen-flash")],
            [(item["id"], item["label"]) for item in found],
        )

    def test_custom_url_rules(self) -> None:
        self.assertEqual(text_agent.LOCAL_BASE, text_agent.canonical_base("local", "http://evil"))
        self.assertEqual(text_agent.DEEPSEEK_BASE, text_agent.canonical_base("deepseek", "https://evil"))
        self.assertEqual(
            "https://api.example.com/v1",
            text_agent.canonical_base("custom", "https://api.example.com/v1"),
        )
        self.assertEqual(
            "http://127.0.0.1:8092/v1",
            text_agent.canonical_base("custom", "http://127.0.0.1:8092/v1"),
        )
        with self.assertRaises(ValueError):
            text_agent.canonical_base("custom", "http://192.168.0.5/v1")
        with self.assertRaises(ValueError):
            text_agent.canonical_base("custom", "https://user:secret@api.example.com/v1")

    def test_redact_hides_token(self) -> None:
        self.assertEqual("ключ [скрыто] внутри", text_agent.redact("ключ sk-test внутри", "sk-test"))
        self.assertEqual("без токена", text_agent.redact("без токена", None))

    def test_save_keeps_token_out_of_json(self) -> None:
        saved = text_agent.save_settings(
            {
                "provider": "deepseek",
                "token": "sk-test",
                "model": "deepseek-chat",
                "extra": "Говори тише.",
                "refresh": True,
            }
        )
        raw = text_agent.SETTINGS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("sk-test", raw)
        self.assertNotIn("token", json.loads(raw))
        self.assertTrue(text_agent.TOKEN_PATH.read_bytes().startswith(b"enc:"))
        self.assertEqual(b"sk-test", text_agent.unprotect(text_agent.TOKEN_PATH.read_bytes()))
        self.assertTrue(saved["token_set"])
        self.assertNotIn("token", saved)
        self.assertEqual("deepseek-chat", saved["model"])
        self.assertEqual("Говори тише.", saved["extra"])

    def test_auth_failure_does_not_store_new_token(self) -> None:
        def reject(provider, base, token):
            raise text_agent.AuthError("Токен не принят")

        text_agent.fetch_models = reject
        with self.assertRaises(text_agent.AuthError):
            text_agent.save_settings({"provider": "deepseek", "token": "sk-bad", "refresh": True})
        self.assertFalse(text_agent.SETTINGS_PATH.exists())
        self.assertFalse(text_agent.TOKEN_PATH.exists())

    def test_model_change_keeps_saved_token(self) -> None:
        text_agent.save_settings({"provider": "deepseek", "token": "sk-test", "refresh": True})
        first = text_agent.TOKEN_PATH.read_bytes()
        saved = text_agent.save_settings({"model": "deepseek-reasoner"})
        self.assertEqual(first, text_agent.TOKEN_PATH.read_bytes())
        self.assertEqual("deepseek-reasoner", saved["model"])
        self.assertTrue(saved["token_set"])

    def test_empty_token_forgets_secret(self) -> None:
        text_agent.save_settings({"provider": "deepseek", "token": "sk-test", "refresh": True})
        saved = text_agent.save_settings({"token": "", "refresh": False})
        self.assertFalse(text_agent.TOKEN_PATH.exists())
        self.assertFalse(saved["token_set"])
        self.assertEqual("deepseek", saved["provider"])

    def test_unknown_session_model_is_rejected(self) -> None:
        text_agent.save_settings({"provider": "deepseek", "token": "sk-test", "refresh": True})
        route = text_agent.resolve_route("deepseek-chat")
        self.assertEqual("deepseek-chat", route.model)
        self.assertEqual("", route.extra)
        with self.assertRaises(ValueError):
            text_agent.resolve_route("не-из-списка")


if __name__ == "__main__":
    unittest.main()

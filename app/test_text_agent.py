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
            text_agent.list_local_models,
        )
        text_agent.SETTINGS_PATH = root / "text-agent.json"
        text_agent.TOKEN_PATH = root / "text-agent.token"
        text_agent.protect = lambda data: b"enc:" + data
        text_agent.unprotect = lambda data: data[len(b"enc:") :]
        text_agent.fetch_models = lambda provider, base, token: [
            {"id": "deepseek-chat", "label": "deepseek-chat"},
            {"id": "deepseek-reasoner", "label": "deepseek-reasoner"},
        ]
        text_agent._local_cache = None
        text_agent.list_local_models = lambda: text_agent.local_choices(
            [r"C:\models\Qwen3-4B-Q4_K_M.gguf"],
            {"Qwen3-4B-Q4_K_M.gguf"},
        )

    def tearDown(self) -> None:
        (
            text_agent.SETTINGS_PATH,
            text_agent.TOKEN_PATH,
            text_agent.protect,
            text_agent.unprotect,
            text_agent.fetch_models,
            text_agent.list_local_models,
        ) = self._old
        text_agent._local_cache = None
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
        first = text_agent.save_settings({"provider": "deepseek", "token": "sk-test", "refresh": True})
        self.assertEqual("deepseek", first["provider"])
        self.assertEqual("deepseek-chat", first["model"])
        saved = text_agent.save_settings({"token": "", "refresh": False})
        self.assertFalse(text_agent.TOKEN_PATH.exists())
        self.assertFalse(saved["token_set"])
        self.assertEqual("deepseek", saved["provider"])
        self.assertEqual("deepseek-chat", saved["model"])

    def test_unknown_session_model_is_rejected(self) -> None:
        text_agent.save_settings({"provider": "deepseek", "token": "sk-test", "refresh": True})
        route = text_agent.resolve_route("deepseek-chat")
        self.assertEqual("deepseek-chat", route.model)
        shown = text_agent.public_settings()
        labels = [item["label"] for item in shown["models"]]
        self.assertIn("Qwen3 4B", labels)
        self.assertIn("Qwen3 8B", labels)
        self.assertIn("Vikhr Gemma 2B", labels)
        self.assertIn("DeepSeek Chat", labels)
        self.assertIn("DeepSeek Reasoner", labels)
        self.assertNotIn("Локальная", labels)
        self.assertEqual("Qwen3 4B", text_agent._human_local(r"C:\models\Qwen3-4B-Q4_K_M.gguf")[0])
        self.assertEqual("", route.extra)
        with self.assertRaises(ValueError):
            text_agent.resolve_route("не-из-списка")

    def test_catalog_names_every_chat_model(self) -> None:
        rows = text_agent.local_choices(
            [r"C:\models\Qwen3-4B-Q4_K_M.gguf"],
            {"Qwen3-4B-Q4_K_M.gguf"},
        )
        self.assertEqual(
            ["qwen3-1.7b", "vikhr-gemma-2b", "qwen3-4b", "gemma-3-4b", "qwen3-8b", "qwen3-14b"],
            [row["id"] for row in rows],
        )
        by_id = {row["id"]: row for row in rows}
        self.assertEqual("Qwen3 4B", by_id["qwen3-4b"]["label"])
        self.assertEqual("true", by_id["qwen3-4b"]["ready"])
        self.assertEqual("true", by_id["qwen3-4b"]["present"])
        self.assertEqual("", by_id["qwen3-8b"]["ready"])
        self.assertEqual("", by_id["qwen3-8b"]["present"])
        self.assertTrue(by_id["qwen3-4b"]["api_model"].endswith("Qwen3-4B-Q4_K_M.gguf"))
        self.assertNotIn("Локальная", [row["label"] for row in rows])

    def test_missing_file_cannot_be_chosen(self) -> None:
        with self.assertRaises(ValueError):
            text_agent.resolve_route("qwen3-8b")
        route = text_agent.resolve_route("qwen3-4b")
        self.assertEqual("local", route.provider)
        self.assertEqual("qwen3-4b", route.model)
        with self.assertRaises(ValueError):
            text_agent.save_settings({"model": "qwen3-14b"})
        self.assertFalse(text_agent.SETTINGS_PATH.exists())

    def test_complete_uses_loaded_file_id(self) -> None:
        captured: dict[str, str] = {}

        def fake(method, url, token, payload, timeout):
            captured["model"] = payload["model"]
            return {"choices": [{"message": {"content": "Хо-хо."}, "finish_reason": "stop"}]}

        original = text_agent._request_json
        text_agent._request_json = fake
        try:
            text, finish = text_agent.complete(
                [{"role": "user", "content": "привет"}],
                text_agent.Route("local", text_agent.LOCAL_BASE, "qwen3-4b", ""),
            )
        finally:
            text_agent._request_json = original
        self.assertEqual("Хо-хо.", text)
        self.assertEqual("stop", finish)
        self.assertTrue(captured["model"].endswith("Qwen3-4B-Q4_K_M.gguf"))


if __name__ == "__main__":
    unittest.main()

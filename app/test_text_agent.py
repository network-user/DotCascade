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
        self.assertEqual(
            "https://api.example.com/v1",
            text_agent.canonical_base("api", "https://api.example.com/v1"),
        )
        self.assertEqual(
            "http://127.0.0.1:8092/v1",
            text_agent.canonical_base("api", "http://127.0.0.1:8092/v1"),
        )
        with self.assertRaises(ValueError):
            text_agent.canonical_base("api", "http://192.168.0.5/v1")
        with self.assertRaises(ValueError):
            text_agent.canonical_base("api", "https://user:secret@api.example.com/v1")

    def test_redact_hides_token(self) -> None:
        self.assertEqual("ключ [скрыто] внутри", text_agent.redact("ключ sk-test внутри", "sk-test"))
        self.assertEqual("без токена", text_agent.redact("без токена", None))

    def test_save_keeps_token_out_of_json(self) -> None:
        saved = text_agent.save_settings(
            {
                "base_url": "https://api.example.com/v1",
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
        self.assertEqual("api", saved["provider"])
        self.assertEqual("https://api.example.com/v1", saved["base_url"])
        self.assertEqual("deepseek-chat", saved["model"])
        self.assertEqual("Говори тише.", saved["extra"])

    def test_auth_failure_does_not_store_new_token(self) -> None:
        def reject(provider, base, token):
            raise text_agent.AuthError("Токен не принят")

        text_agent.fetch_models = reject
        with self.assertRaises(text_agent.AuthError):
            text_agent.save_settings(
                {
                    "base_url": "https://api.example.com/v1",
                    "token": "sk-bad",
                    "refresh": True,
                }
            )
        self.assertFalse(text_agent.SETTINGS_PATH.exists())
        self.assertFalse(text_agent.TOKEN_PATH.exists())

    def test_model_change_keeps_saved_token(self) -> None:
        text_agent.save_settings(
            {
                "base_url": "https://api.example.com/v1",
                "token": "sk-test",
                "refresh": True,
            }
        )
        first = text_agent.TOKEN_PATH.read_bytes()
        saved = text_agent.save_settings({"model": "deepseek-reasoner"})
        self.assertEqual(first, text_agent.TOKEN_PATH.read_bytes())
        self.assertEqual("deepseek-reasoner", saved["model"])
        self.assertEqual("https://api.example.com/v1", saved["base_url"])
        self.assertTrue(saved["token_set"])
        again = text_agent.save_settings(
            {
                "base_url": "https://api.example.com/v1",
                "model": "deepseek-reasoner",
                "refresh": True,
            }
        )
        self.assertEqual(first, text_agent.TOKEN_PATH.read_bytes())
        self.assertEqual("https://api.example.com/v1", again["base_url"])
        self.assertTrue(again["token_set"])
        self.assertEqual("deepseek-reasoner", again["model"])

    def test_empty_token_forgets_secret(self) -> None:
        first = text_agent.save_settings(
            {
                "base_url": "https://api.example.com/v1",
                "token": "sk-test",
                "refresh": True,
            }
        )
        self.assertEqual("api", first["provider"])
        self.assertEqual("deepseek-chat", first["model"])
        self.assertEqual("https://api.example.com/v1", first["base_url"])
        saved = text_agent.save_settings({"token": "", "refresh": False})
        self.assertFalse(text_agent.TOKEN_PATH.exists())
        self.assertFalse(saved["token_set"])
        self.assertEqual("api", saved["provider"])
        self.assertEqual("deepseek-chat", saved["model"])
        self.assertEqual("https://api.example.com/v1", saved["base_url"])
        self.assertEqual(
            [],
            [item for item in saved["models"] if item.get("provider") == "api"],
        )

    def test_unknown_session_model_is_rejected(self) -> None:
        text_agent.save_settings(
            {
                "base_url": "https://api.example.com/v1",
                "token": "sk-test",
                "refresh": True,
            }
        )
        route = text_agent.resolve_route("deepseek-chat")
        self.assertEqual("api", route.provider)
        self.assertEqual("deepseek-chat", route.model)
        self.assertEqual("https://api.example.com/v1", route.base_url)
        current = text_agent.resolve_route(None)
        self.assertEqual("api", current.provider)
        self.assertEqual("deepseek-chat", current.model)
        shown = text_agent.public_settings()
        labels = [item["label"] for item in shown["models"]]
        self.assertIn("Qwen3 4B", labels)
        self.assertIn("Qwen3 8B", labels)
        self.assertIn("Vikhr Gemma 2B", labels)
        self.assertIn("deepseek-chat", labels)
        self.assertIn("deepseek-reasoner", labels)
        self.assertNotIn("DeepSeek Chat", labels)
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

    def test_loaded_14b_is_accepted_and_4b_is_not(self) -> None:
        text_agent.list_local_models = lambda: text_agent.local_choices(
            [r"C:\models\Qwen3-14B-Q4_K_M.gguf"],
            {"Qwen3-14B-Q4_K_M.gguf"},
        )
        route = text_agent.resolve_route("qwen3-14b")
        self.assertEqual("local", route.provider)
        self.assertEqual("qwen3-14b", route.model)
        with self.assertRaises(ValueError):
            text_agent.resolve_route("qwen3-4b")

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

    def test_address_stays_when_a_local_model_is_chosen(self) -> None:
        text_agent.save_settings(
            {
                "base_url": "https://api.example.com/v1",
                "token": "sk-test",
                "refresh": True,
            }
        )
        saved = text_agent.save_settings({"model": "qwen3-4b"})
        self.assertEqual("local", saved["provider"])
        self.assertEqual("qwen3-4b", saved["model"])
        self.assertEqual("https://api.example.com/v1", saved["base_url"])

    def test_fresh_list_prefers_deepseek(self) -> None:
        text_agent.fetch_models = lambda provider, base, token: [
            {"id": "glm-4-flash", "label": "glm-4-flash"},
            {"id": "deepseek-v4-flash", "label": "deepseek-v4-flash"},
        ]
        saved = text_agent.save_settings(
            {"base_url": "https://api.example.com/v1", "token": "sk-test", "refresh": True}
        )
        self.assertEqual("api", saved["provider"])
        self.assertEqual("deepseek-v4-flash", saved["model"])
        self.assertEqual(
            ["glm-4-flash", "deepseek-v4-flash"],
            [item["id"] for item in saved["models"] if item.get("provider") == "api"],
        )

    def test_old_named_provider_drops_the_fixed_host(self) -> None:
        text_agent.SETTINGS_PATH.write_text(
            json.dumps(
                {
                    "provider": "deepseek",
                    "base_url": "https://api.deepseek.com/v1",
                    "model": "deepseek-chat",
                    "models": [{"id": "deepseek-chat", "label": "DeepSeek Chat"}],
                    "extra": "",
                }
            ),
            encoding="utf-8",
        )
        shown = text_agent.public_settings()
        self.assertEqual("api", shown["provider"])
        self.assertEqual("", shown["base_url"])
        self.assertNotIn("DeepSeek Chat", [item["label"] for item in shown["models"]])
        self.assertEqual(
            [],
            [item for item in shown["models"] if item.get("provider") == "api"],
        )
        with self.assertRaises(ValueError) as caught:
            text_agent.resolve_route(None)
        self.assertIn("адрес", str(caught.exception))
        self.assertIn("токен", str(caught.exception))

    def test_address_starts_empty_and_is_not_filled_in(self) -> None:
        shown = text_agent.public_settings()
        self.assertEqual("", shown["base_url"])
        self.assertEqual("local", shown["provider"])
        with self.assertRaises(ValueError) as caught:
            text_agent.save_settings({"token": "sk-new", "refresh": True})
        self.assertIn("адрес", str(caught.exception))
        self.assertIn("токен", str(caught.exception))
        self.assertFalse(text_agent.TOKEN_PATH.exists())
        self.assertFalse(text_agent.SETTINGS_PATH.exists())
        saved = text_agent.save_settings({"base_url": "", "model": "qwen3-4b"})
        self.assertEqual("", saved["base_url"])

    def test_api_without_token_does_not_use_local_model(self) -> None:
        text_agent.save_settings(
            {
                "base_url": "https://api.example.com/v1",
                "token": "sk-test",
                "refresh": True,
            }
        )
        text_agent.save_settings({"token": "", "refresh": False})
        with self.assertRaises(ValueError) as caught:
            text_agent.resolve_route("deepseek-chat")
        message = str(caught.exception)
        self.assertIn("адрес", message)
        self.assertIn("токен", message)

    def test_saved_models_stay_visible_without_address(self) -> None:
        text_agent.SETTINGS_PATH.write_text(
            json.dumps(
                {
                    "provider": "api",
                    "base_url": "",
                    "model": "deepseek-v4-pro",
                    "models": [
                        {"id": "deepseek-v4-pro", "label": "deepseek-v4-pro"},
                        {"id": "other-model", "label": "other-model"},
                    ],
                    "extra": "",
                }
            ),
            encoding="utf-8",
        )
        hidden = text_agent.public_settings()
        self.assertEqual("", hidden["base_url"])
        self.assertEqual(
            [],
            [item for item in hidden["models"] if item.get("provider") == "api"],
        )
        text_agent.TOKEN_PATH.write_bytes(b"enc:sk-test")
        shown = text_agent.public_settings()
        self.assertEqual("", shown["base_url"])
        self.assertEqual("deepseek-v4-pro", shown["model"])
        self.assertEqual(
            ["deepseek-v4-pro", "other-model"],
            [item["id"] for item in shown["models"] if item.get("provider") == "api"],
        )
        with self.assertRaises(ValueError) as caught:
            text_agent.resolve_route("other-model")
        self.assertIn("адрес", str(caught.exception))
        picked = text_agent.save_settings({"provider": "api", "model": "other-model"})
        self.assertEqual("api", picked["provider"])
        self.assertEqual("other-model", picked["model"])
        self.assertEqual("", picked["base_url"])
        self.assertEqual(
            ["deepseek-v4-pro", "other-model"],
            [item["id"] for item in picked["models"] if item.get("provider") == "api"],
        )

    def test_api_list_shows_ids(self) -> None:
        text_agent.fetch_models = lambda provider, base, token: [
            {"id": "deepseek-v4-flash", "label": "Не имя сервиса"},
            {"id": "other-model", "label": "other-model"},
        ]
        saved = text_agent.save_settings(
            {
                "base_url": "https://api.example.com/v1",
                "token": "sk-test",
                "refresh": True,
            }
        )
        api = [item for item in saved["models"] if item.get("provider") == "api"]
        self.assertEqual("deepseek-v4-flash", saved["model"])
        self.assertEqual(["deepseek-v4-flash", "other-model"], [item["label"] for item in api])
        self.assertNotIn("Не имя сервиса", [item["label"] for item in api])


if __name__ == "__main__":
    unittest.main()

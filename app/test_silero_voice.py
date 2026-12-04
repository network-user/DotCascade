"""SSML для исходников и pin пакета Silero v5.6. Модель здесь не грузится."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from silero_voice import (
    MODEL_BYTES,
    MODEL_SHA256,
    MODEL_URL,
    SPEAKERS,
    _package_ok,
    _prosody_ssml,
    find_model,
)
from speech_client import default_voice_id, voice_catalog

APP = Path(__file__).resolve().parent


class SileroProsodyTests(unittest.TestCase):
    def test_kseniya_line_splits_into_sentences(self) -> None:
        ssml = _prosody_ssml("Алло? Дед Мороз, это правда ты?", "+12%", "102%")
        self.assertIn('pitch="+12%"', ssml)
        self.assertIn('rate="102%"', ssml)
        self.assertIn("<s>Алло?</s>", ssml)
        self.assertIn("<s>Дед Мороз, это правда ты?</s>", ssml)
        self.assertTrue(ssml.startswith("<speak><prosody "))
        self.assertTrue(ssml.endswith("</prosody></speak>"))

    def test_bad_pitch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _prosody_ssml("Алло.", "выше", None)

    def test_package_pin_is_v5_6(self) -> None:
        self.assertTrue(MODEL_URL.endswith("/v5_6_ru.pt"))
        self.assertEqual(MODEL_BYTES, 147664410)
        self.assertEqual(len(MODEL_SHA256), 64)
        self.assertEqual(SPEAKERS, ("aidar", "baya", "kseniya", "eugene", "xenia"))

    def test_small_file_is_not_the_package(self) -> None:
        stray = APP / "_not_silero.pt"
        stray.write_bytes(b"nope")
        try:
            self.assertFalse(_package_ok(stray))
        finally:
            stray.unlink()

    def test_live_default_is_silero_eugene(self) -> None:
        previous = os.environ.get("DOTMOROZ_TTS")
        os.environ["DOTMOROZ_TTS"] = "silero"
        try:
            self.assertEqual(default_voice_id(), "silero:eugene")
            ids = [row["id"] for row in voice_catalog()]
        finally:
            if previous is None:
                os.environ.pop("DOTMOROZ_TTS", None)
            else:
                os.environ["DOTMOROZ_TTS"] = previous
        self.assertEqual(
            ids[:5],
            ["silero:eugene", "silero:aidar", "silero:kseniya", "silero:baya", "silero:xenia"],
        )

    def test_local_package_matches_pin(self) -> None:
        found = find_model()
        if found is None:
            self.skipTest("нет файла Silero v5.6")
        self.assertTrue(found.name in {"silero_v5_6_ru.pt", "silero-v5_6_ru.pt"})
        self.assertTrue(_package_ok(found))

    def test_demo_lines_are_masha_and_barbie(self) -> None:
        card = json.loads((APP / "bench" / "demo-card.json").read_text(encoding="utf-8"))
        lines = json.loads((APP / "bench" / "sources" / "lines.json").read_text(encoding="utf-8"))
        self.assertEqual(card["name"], "Маша")
        self.assertIn("кукол", card["facts"])
        self.assertIn("Барби", card["gift"])
        texts = [row["text"] for row in lines]
        self.assertGreaterEqual(len(texts), 8)
        joined = " ".join(texts)
        self.assertIn("Маша", joined)
        self.assertIn("Барби", joined)
        self.assertIn("Ляля", joined)


if __name__ == "__main__":
    unittest.main()

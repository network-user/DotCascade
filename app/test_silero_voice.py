"""SSML для исходников. Модель Silero здесь не грузится."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from silero_voice import _prosody_ssml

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

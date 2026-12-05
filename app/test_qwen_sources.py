"""Второй набор фраз не имеет права перезаписать Silero, в том числе kseniya."""

from __future__ import annotations

import unittest
from pathlib import Path

import bench.make_qwen_sources as qwen_sources
from bench.make_sources import load_lines


class QwenSources(unittest.TestCase):
    def test_default_folder_is_not_kseniya(self) -> None:
        self.assertEqual(qwen_sources.DEFAULT_OUT.name, "qwen-serena")
        self.assertNotIn(qwen_sources.DEFAULT_OUT.name, qwen_sources.SILERO_SPEAKERS)

    def test_silero_folders_are_refused(self) -> None:
        root = Path("out") / "bench" / "sources"
        for name in qwen_sources.SILERO_SPEAKERS:
            with self.assertRaises(SystemExit):
                qwen_sources.assert_separate(root / name)

    def test_lines_are_the_article_lines(self) -> None:
        texts = [text for _, text in load_lines()]
        joined = " ".join(texts).casefold()
        self.assertIn("маша", joined)
        self.assertIn("барби", joined)
        self.assertIn("кукла", joined)
        self.assertNotIn("ляля", joined)
        self.assertGreaterEqual(len(texts), 8)


if __name__ == "__main__":
    unittest.main()

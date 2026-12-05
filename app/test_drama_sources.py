"""Набор Drama 3 не перезаписывает Silero и не стартует на машине меньше 64 ГБ."""

from __future__ import annotations

import unittest
from pathlib import Path

import bench.make_drama_sources as drama


class DramaSources(unittest.TestCase):
    def test_default_folder_is_not_kseniya(self) -> None:
        self.assertEqual(drama.DEFAULT_OUT.name, "drama-3")
        self.assertNotIn(drama.DEFAULT_OUT.name, drama.SILERO_SPEAKERS)
        self.assertEqual(drama.MODEL, "drama-3:q8_0")
        self.assertEqual(drama.DEVICE, "cpu")

    def test_silero_folders_are_refused(self) -> None:
        root = Path("out") / "bench" / "sources"
        for name in drama.SILERO_SPEAKERS:
            with self.assertRaises(SystemExit):
                drama.assert_separate(root / name)

    def test_cue_stays_out_of_the_reference(self) -> None:
        text = "Алло. Здравствуй, Дед Мороз."
        self.assertTrue(drama.spoken(text).startswith(drama.CUE + " "))
        self.assertNotIn(drama.CUE, text)

    def test_small_machine_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            drama.require_free_ram(4 * 1024 ** 3)
        drama.require_free_ram(60 * 1024 ** 3)
        drama.require_free_ram(None)


if __name__ == "__main__":
    unittest.main()

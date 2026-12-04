"""Нарезка архива результатов без сети и без моделей."""

from __future__ import annotations

import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from bench.archive_send import pack_results


class ArchivePackTests(unittest.TestCase):
    def test_small_tree_stays_one_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "cpu-i5"
            src.mkdir()
            (src / "summary.md").write_text("сводка", encoding="utf-8")
            parts = pack_results(src, root / "archive", max_bytes=1024 * 1024)
            self.assertEqual([part.name for part in parts], ["cpu-i5-results.zip"])
            with zipfile.ZipFile(parts[0]) as handle:
                self.assertEqual(handle.read("summary.md").decode("utf-8"), "сводка")

    def test_large_zip_splits_and_concatenates_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "cpu-i5"
            audio = src / "audio"
            audio.mkdir(parents=True)
            payload = os.urandom(4000)
            (audio / "01.wav").write_bytes(payload)
            (src / "results.jsonl").write_text('{"ok":true}\n', encoding="utf-8")
            parts = pack_results(src, root / "archive", max_bytes=500)
            self.assertGreater(len(parts), 1)
            self.assertTrue(all(part.stat().st_size <= 500 for part in parts))
            joined = root / "joined.zip"
            joined.write_bytes(b"".join(part.read_bytes() for part in parts))
            with zipfile.ZipFile(joined) as handle:
                self.assertEqual(handle.read("audio/01.wav"), payload)
                self.assertIn("results.jsonl", handle.namelist())


if __name__ == "__main__":
    unittest.main()

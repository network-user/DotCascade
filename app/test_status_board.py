"""Журнал статуса читается с диска между шагами. Сеть не нужна."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.status_board import StatusBoard


class StatusBoardTests(unittest.TestCase):
    def test_two_updates_are_visible_and_keep_detail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run" / "status.json"
            board = StatusBoard(path)
            idle = board.snapshot()
            self.assertEqual(idle["state"], "idle")
            self.assertEqual(idle["events"], [])
            self.assertFalse(path.exists())

            first = board.update("cell", "running", "считаю ячейку")
            second = board.update("sources", "ok", "источники готовы")
            shot = board.snapshot()

            self.assertEqual(shot, second)
            self.assertEqual(len(shot["events"]), 2)
            self.assertEqual(shot["events"][0], first["events"][0])
            self.assertEqual(shot["events"][0]["stage"], "cell")
            self.assertEqual(shot["events"][0]["state"], "running")
            self.assertEqual(shot["events"][0]["detail"], "считаю ячейку")
            self.assertEqual(shot["events"][1]["stage"], "sources")
            self.assertEqual(shot["events"][1]["state"], "ok")
            self.assertEqual(shot["events"][1]["detail"], "источники готовы")
            self.assertEqual(shot["stage"], "sources")
            self.assertEqual(shot["state"], "ok")
            self.assertEqual(shot["detail"], "источники готовы")
            self.assertTrue(shot["updated"].endswith("Z"))
            self.assertTrue(shot["events"][0]["time"].endswith("Z"))
            self.assertIn("T", shot["events"][0]["time"])

            text = path.read_text(encoding="utf-8")
            self.assertEqual(json.loads(text), shot)
            self.assertIn("считаю ячейку", text)
            self.assertNotIn("\\u", text)
            self.assertIn('\n  "detail"', text)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_update_creates_the_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "deeper" / "board.json"
            self.assertFalse(path.parent.exists())
            document = StatusBoard(path).update("telegram", "skipped")
            self.assertTrue(path.is_file())
            self.assertEqual(document["detail"], "")
            self.assertEqual(document["events"][0]["detail"], "")
            self.assertEqual(document["stage"], "telegram")
            self.assertEqual(document["state"], "skipped")
            again = StatusBoard(path).snapshot()
            self.assertEqual(again["events"], document["events"])


if __name__ == "__main__":
    unittest.main()

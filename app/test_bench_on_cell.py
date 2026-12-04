"""on_cell после записи журнала. Модели и процессы ячейки не запускаются."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from bench.catalog import load_catalog, runs_for
from bench.report import Row
from bench.runner import execute


def _wav(path: Path) -> None:
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 160)


def _row(profile_name: str, run_id: str, turn: str) -> Row:
    return Row(
        profile=profile_name,
        run=run_id,
        turn=turn,
        status="ok",
        seconds=1.25,
        user_text="алло",
        answer_text="привет",
        audio="",
        error="",
        note="",
    )


class OnCellTests(unittest.TestCase):
    def _layout(self, root: Path) -> tuple[Path, Path, Path]:
        turns = root / "turns"
        turns.mkdir()
        _wav(turns / "01.wav")
        _wav(turns / "02.wav")
        card = root / "card.json"
        card.write_text(
            json.dumps(
                {"name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор"},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return turns, card, root / "out"

    def test_on_cell_gets_each_journaled_row_in_order(self) -> None:
        created: list[Row] = []
        seen: list[Row] = []
        catalog_runs = [run["id"] for run in runs_for(load_catalog(), "cpu-i5")]

        def fake_run_cell(profile_name, profile, run, card, turns, out_dir):
            self.assertEqual(profile_name, "cpu-i5")
            self.assertEqual([path.name for path in turns], ["01.wav", "02.wav"])
            row = _row(profile_name, run["id"], "01.wav")
            created.append(row)
            return [row]

        with tempfile.TemporaryDirectory() as tmp:
            turns, card, out_dir = self._layout(Path(tmp))

            def on_cell(row: Row) -> None:
                lines = [
                    json.loads(line)
                    for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                    if line
                ]
                self.assertEqual(len(lines), len(seen) + 1)
                self.assertEqual(lines[-1], row.as_dict())
                self.assertIn(row.run, (out_dir / "summary.md").read_text(encoding="utf-8"))
                seen.append(row)

            with patch("bench.runner.run_cell", side_effect=fake_run_cell):
                code = execute("cpu-i5", turns, card, out_dir, False, on_cell)

        self.assertEqual(code, 0)
        self.assertEqual([row.run for row in seen], catalog_runs)
        self.assertEqual(len(seen), len(created))
        for got, made in zip(seen, created):
            self.assertIs(got, made)

    def test_one_cell_with_two_rows_reports_both_after_the_write(self) -> None:
        """Ячейка матрицы может записать несколько ходов. Хук получает каждый Row."""
        produced: list[Row] = []

        def fake_run_cell(profile_name, profile, run, card, turns, out_dir):
            rows = [_row(profile_name, run["id"], name) for name in ("01.wav", "02.wav")]
            produced.extend(rows)
            return rows

        seen: list[Row] = []
        with tempfile.TemporaryDirectory() as tmp:
            turns, card, out_dir = self._layout(Path(tmp))

            def on_cell(row: Row) -> None:
                lines = [
                    json.loads(line)
                    for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                    if line
                ]
                self.assertEqual(len(lines), len(seen) + 1)
                self.assertEqual(lines, [item.as_dict() for item in produced[:len(seen) + 1]])
                seen.append(row)

            with patch("bench.runner.run_cell", side_effect=fake_run_cell):
                code = execute("gpu-serverless", turns, card, out_dir, False, on_cell)

        self.assertEqual(code, 0)
        self.assertEqual(len(runs_for(load_catalog(), "gpu-serverless")), 1)
        self.assertEqual(len(seen), 2)
        self.assertIs(seen[0], produced[0])
        self.assertIs(seen[1], produced[1])
        self.assertEqual([row.turn for row in seen], ["01.wav", "02.wav"])

    def test_omitted_on_cell_still_writes_the_journal(self) -> None:
        def fake_run_cell(profile_name, profile, run, card, turns, out_dir):
            return [_row(profile_name, run["id"], "-")]

        with tempfile.TemporaryDirectory() as tmp:
            turns, card, out_dir = self._layout(Path(tmp))
            with patch("bench.runner.run_cell", side_effect=fake_run_cell) as run_cell:
                code = execute("cpu-i5", turns, card, out_dir, False)
            lines = [
                json.loads(line)
                for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line
            ]
        expected = [run["id"] for run in runs_for(load_catalog(), "cpu-i5")]
        self.assertEqual(code, 0)
        self.assertEqual([line["run"] for line in lines], expected)
        self.assertEqual(run_cell.call_count, len(expected))

    def test_on_cell_exception_is_logged_and_does_not_stop_later_cells(self) -> None:
        def fake_run_cell(profile_name, profile, run, card, turns, out_dir):
            return [_row(profile_name, run["id"], "-")]

        def on_cell(row: Row) -> None:
            raise RuntimeError(f"stop {row.run}")

        with tempfile.TemporaryDirectory() as tmp:
            turns, card, out_dir = self._layout(Path(tmp))
            with patch("bench.runner.run_cell", side_effect=fake_run_cell) as run_cell:
                code = execute("cpu-i5", turns, card, out_dir, True, on_cell)
            lines = [
                json.loads(line)
                for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if line
            ]
            callback_errors = (out_dir / "callback-errors.log").read_text(encoding="utf-8")
        expected = [run["id"] for run in runs_for(load_catalog(), "cpu-i5")]
        self.assertEqual(code, 0)
        self.assertEqual(run_cell.call_count, len(expected))
        self.assertEqual([line["run"] for line in lines], expected)
        self.assertEqual(callback_errors.count("RuntimeError: stop"), len(expected))


if __name__ == "__main__":
    unittest.main()

"""Снятие отработавших весов не трогает чужие файлы и незавершённую ячейку."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from bench.cpu_prepare import PrepareError, _Skip, _qwen3_omni_preflight
from bench.disk_reclaim import WORKING_FREE_BYTES, Store
from bench.report import Row
from bench.runner import execute
from bench.s2s_prepare import _HARU_FILES, _require_disk


def _wav(path: Path) -> None:
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 160)


class ReclaimTests(unittest.TestCase):
    def test_reclaim_stops_after_the_oldest_finished_cell_frees_enough(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models, _venvs, _third, store = _store(Path(tmp))
            first = _weight(models / "personaplex-7b-v1")
            second = _weight(models / "moshiko-pytorch-bf16")
            pending = _weight(models / "Qwen2.5-Omni-3B")
            store.register("personaplex", [first])
            store.register("moshi-file", [second])
            store.register("qwen25-omni-3b", [pending])
            store.mark_finished("personaplex")
            store.mark_finished("moshi-file")
            calls = {"n": 0}

            def measure(_anchor: Path) -> int:
                calls["n"] += 1
                if calls["n"] == 1:
                    return 0
                return WORKING_FREE_BYTES

            removed = store.reclaim_until(WORKING_FREE_BYTES, models, measure)
            self.assertEqual(removed, ["personaplex"])
            self.assertFalse(first.exists())
            self.assertTrue(second.exists())
            self.assertTrue(pending.exists())

    def test_reclaim_leaves_an_unfinished_cell_when_space_is_still_short(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models, _venvs, _third, store = _store(Path(tmp))
            done = _weight(models / "Freeze-Omni")
            pending = _weight(models / "Qwen2-7B-Instruct")
            store.register("freeze-omni", [done])
            store.register("qwen25-omni-3b", [pending])
            store.mark_finished("freeze-omni")
            removed = store.reclaim_until(WORKING_FREE_BYTES, models, lambda _anchor: 0)
            self.assertEqual(removed, ["freeze-omni"])
            self.assertFalse(done.exists())
            self.assertTrue(pending.is_dir())

    def test_shared_and_outside_paths_are_not_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models, _venvs, _third, store = _store(root)
            gguf = models / "Qwen3-4B-Q4_K_M.gguf"
            gguf.write_bytes(b"keep")
            asr = models / "sakasegawa--Qwen3-ASR-0.6B-GGUF" / ("ab" * 32)
            asr.mkdir(parents=True)
            (asr / "Qwen3-ASR-0.6B-Q8_0.gguf").write_bytes(b"keep")
            repo = models / "sakasegawa--Haru-4B-GGUF"
            sha = repo / ("cd" * 32)
            sha.mkdir(parents=True)
            (sha / "Haru-4B-Q8_0.gguf").write_bytes(b"drop")
            outside = root / "sources" / "keep.gguf"
            outside.parent.mkdir()
            outside.write_bytes(b"keep")
            gigaam = models / "gigaam" / "model.ckpt"
            gigaam.parent.mkdir()
            gigaam.write_bytes(b"keep")

            store.register("cascade", [gguf, asr, gigaam])
            store.register("haru-q8", [sha])
            store.register("leak", [outside, repo])
            store.paths["forced"] = [gguf.resolve(), repo.resolve(), asr.resolve()]
            store.mark_finished("cascade")
            store.mark_finished("haru-q8")
            store.mark_finished("leak")
            store.mark_finished("forced")
            removed = store.reclaim_until(1, models, lambda _anchor: 0)
            self.assertEqual(removed, ["haru-q8"])

            self.assertTrue(gguf.is_file())
            self.assertTrue(asr.is_dir())
            self.assertTrue(gigaam.is_file())
            self.assertTrue(outside.is_file())
            self.assertTrue(repo.is_dir())
            self.assertFalse(sha.exists())
            self.assertEqual(store.paths["leak"], [])

    def test_article_qwen_files_are_not_reclaimed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models, _venvs, _third, store = _store(Path(tmp))
            names = (
                "Qwen3-4B-Q4_K_M.gguf",
                "Qwen3-8B-Q4_K_M.gguf",
                "Qwen3-14B-Q4_K_M.gguf",
            )
            files = []
            for name in names:
                path = models / name
                path.write_bytes(b"keep")
                files.append(path)
            other = models / "personaplex-weights.bin"
            other.write_bytes(b"drop")
            store.paths["forced"] = [path.resolve() for path in files]
            store.paths["forced"].append(other.resolve())
            store.mark_finished("forced")
            removed = store.reclaim_until(1, models, lambda _anchor: 0)
            self.assertEqual(removed, ["forced"])
            for path in files:
                self.assertTrue(path.is_file())
            self.assertFalse(other.exists())

    def test_haru_entries_name_one_quant_directory_each(self) -> None:
        self.assertEqual(set(_HARU_FILES), {"haru-f16", "haru-q8", "haru-q6", "haru-q5", "haru-q4"})
        repos = {item[0] for item in _HARU_FILES.values()}
        self.assertEqual(repos, {"sakasegawa--Haru-4B-GGUF"})
        digests = [item[1] for item in _HARU_FILES.values()]
        self.assertEqual(len(set(digests)), 5)
        for digest in digests:
            self.assertEqual(len(digest), 64)
            self.assertTrue(all(char in "0123456789abcdef" for char in digest))


class DiskBudgetTests(unittest.TestCase):
    def test_require_disk_skips_after_reclaim_when_space_is_still_short(self) -> None:
        with patch("bench.s2s_prepare.reclaim_until", return_value=["haru-q8"]) as reclaim, \
                patch("bench.s2s_prepare.shutil.disk_usage", return_value=Mock(free=1024)):
            with self.assertRaises(_Skip) as caught:
                _require_disk(20, "PersonaPlex")
        self.assertIn("haru-q8", str(caught.exception))
        self.assertIn("веса не скачивались", str(caught.exception))
        reclaim.assert_called_once()

    def test_require_disk_continues_when_the_disk_has_room(self) -> None:
        with patch("bench.s2s_prepare.reclaim_until", return_value=[]) as reclaim, \
                patch("bench.s2s_prepare.shutil.disk_usage", return_value=Mock(free=30 * 1024 ** 3)):
            _require_disk(20, "PersonaPlex")
        reclaim.assert_called_once()

    def test_omni_disk_preflight_reclaims_before_it_skips(self) -> None:
        spec = {
            "min_ram_gib": 1,
            "min_available_ram_gib": 1,
            "min_disk_gib": 100,
            "model_repo": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            "revision": "missing",
        }
        memory = {"total_bytes": 200 * 1024 ** 3, "available_bytes": 200 * 1024 ** 3}
        with patch("bench.cpu_prepare._memory_facts", return_value=memory), \
                patch("bench.cpu_prepare._qwen3_omni_ready", return_value=False), \
                patch("bench.disk_reclaim.reclaim_until", return_value=["haru-q4"]) as reclaim, \
                patch("bench.cpu_prepare.shutil.disk_usage", return_value=Mock(free=50 * 1024 ** 3)):
            reason = _qwen3_omni_preflight(spec, check_disk=True)
        reclaim.assert_called_once()
        self.assertIn("haru-q4", reason)
        self.assertIn("веса не скачивались", reason)

    def test_omni_ram_preflight_does_not_touch_the_disk(self) -> None:
        spec = {
            "min_ram_gib": 128,
            "min_available_ram_gib": 96,
            "min_disk_gib": 100,
        }
        memory = {"total_bytes": 64 * 1024 ** 3, "available_bytes": 40 * 1024 ** 3}
        with patch("bench.cpu_prepare._memory_facts", return_value=memory), \
                patch("bench.disk_reclaim.reclaim_until") as reclaim:
            reason = _qwen3_omni_preflight(spec, check_disk=False)
        self.assertIn("RAM", reason)
        reclaim.assert_not_called()


class PrepareBeforeCellTests(unittest.TestCase):
    def test_prepare_models_downloads_before_the_cell_and_marks_it_finished_after(self) -> None:
        order: list[tuple[str, str]] = []

        def fake_ensure(run: dict) -> None:
            order.append(("ensure", str(run["id"])))
            if run["id"] == "cascade-gigaam-rnnt-qwen4b-ded":
                raise PrepareError("нет места")

        def fake_cell(profile_name, profile, run, card, turns, out_dir):
            order.append(("cell", str(run["id"])))
            return [Row(
                profile=profile_name,
                run=run["id"],
                turn="01.wav",
                status="ok",
                seconds=0.1,
                user_text="алло",
                answer_text="привет",
                audio="",
                error="",
                note="",
            )]

        def fake_finish(run_id: str) -> None:
            order.append(("finish", run_id))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            turns = root / "turns"
            turns.mkdir()
            _wav(turns / "01.wav")
            card = root / "card.json"
            card.write_text(
                json.dumps({"name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор"}, ensure_ascii=False),
                encoding="utf-8",
            )
            with patch("bench.s2s_prepare.ensure_run", side_effect=fake_ensure), \
                    patch("bench.disk_reclaim.mark_finished", side_effect=fake_finish), \
                    patch("bench.disk_reclaim.reset"), \
                    patch("bench.runner.run_cell", side_effect=fake_cell):
                code = execute(
                    "cpu-i5", turns, card, root / "out", False,
                    run_ids=("haru-q8",),
                    prepare_models=True,
                )
        self.assertEqual(code, 1)
        by_run: dict[str, list[str]] = {}
        for kind, run_id in order:
            by_run.setdefault(run_id, []).append(kind)
        self.assertEqual(by_run["haru-q8"], ["ensure", "cell", "finish"])
        failed = "cascade-gigaam-rnnt-qwen4b-ded"
        self.assertEqual(by_run[failed], ["ensure", "finish"])
        self.assertNotIn("cell", by_run[failed])
        self.assertLess(order.index(("finish", "haru-q8")), order.index(("ensure", failed)))
        self.assertEqual(by_run["cascade-gigaam-ctc-qwen4b-ded"], ["ensure", "cell", "finish"])

    def test_execute_without_prepare_models_does_not_download(self) -> None:
        def fake_cell(profile_name, profile, run, card, turns, out_dir):
            return [Row(
                profile=profile_name,
                run=run["id"],
                turn="01.wav",
                status="ok",
                seconds=0.1,
                user_text="алло",
                answer_text="привет",
                audio="",
                error="",
                note="",
            )]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            turns = root / "turns"
            turns.mkdir()
            _wav(turns / "01.wav")
            card = root / "card.json"
            card.write_text(
                json.dumps({"name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор"}, ensure_ascii=False),
                encoding="utf-8",
            )
            with patch("bench.s2s_prepare.ensure_run") as ensure, \
                    patch("bench.runner.run_cell", side_effect=fake_cell):
                code = execute("cpu-i5", turns, card, root / "out", False, prepare_models=False)
        self.assertEqual(code, 0)
        ensure.assert_not_called()


def _store(root: Path) -> tuple[Path, Path, Path, Store]:
    models = root / "models"
    venvs = root / "venvs"
    third = root / "third"
    for path in (models, venvs, third):
        path.mkdir()
    return models, venvs, third, Store(models, venvs, third)


def _weight(path: Path) -> Path:
    path.mkdir()
    (path / "weights.bin").write_bytes(b"x" * 100)
    return path

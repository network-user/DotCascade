"""Два набора одного прогона: manifest и две склейки в архиве."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path

from bench.archive_send import pack_results
from bench.article_sources import ArticleSourcesError, load_lines, write_article_manifest
from bench.report import Row, write_dialogues


def _wav(path: Path, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x01\x00" * 160)


class ArticleSourceTests(unittest.TestCase):
    def test_manifest_names_both_sets_with_relative_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("kseniya", "drama-3"):
                for line_id, text in load_lines():
                    _wav(root / name / f"{line_id}.wav")
                    (root / name / f"{line_id}.txt").write_text(text + "\n", encoding="utf-8")
            path = write_article_manifest(root)
            self.assertEqual(path.name, "article.json")
            document = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([item["id"] for item in document["conversations"]], ["kseniya", "drama-3"])
            for item in document["conversations"]:
                self.assertEqual(len(item["turns"]), len(load_lines()))
                for turn in item["turns"]:
                    self.assertFalse(Path(turn["audio"]).is_absolute())
                    self.assertTrue((root / turn["audio"]).is_file())
                    self.assertNotIn("[живой голос", turn["reference_text"])

    def test_missing_wav_refuses_the_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for line_id, text in load_lines():
                _wav(root / "kseniya" / f"{line_id}.wav")
                (root / "kseniya" / f"{line_id}.txt").write_text(text + "\n", encoding="utf-8")
            with self.assertRaises(ArticleSourcesError):
                write_article_manifest(root)

    def test_one_cell_stitches_both_calls_into_the_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            rows = []
            for conv in ("kseniya", "drama-3"):
                child = run / "inputs" / conv / "child.wav"
                reply = run / "audio" / "haru-q8" / f"{conv}-reply.wav"
                _wav(child, 16000)
                _wav(reply, 24000)
                rows.append(Row(
                    profile="cpu-i5",
                    run="haru-q8",
                    turn="01",
                    status="ok",
                    seconds=1.0,
                    user_text="",
                    answer_text="Здравствуй.",
                    audio=str(reply),
                    error="",
                    note="",
                    conversation_id=conv,
                    normalized_path=str(child),
                ))
            write_dialogues(run, rows)
            names = {
                "audio/haru-q8/dialogue-kseniya.wav",
                "audio/haru-q8/dialogue-drama-3.wav",
            }
            for name in names:
                self.assertTrue((run / name).is_file())
                self.assertGreater((run / name).stat().st_size, 44)
            parts = pack_results(run, root / "archive", max_bytes=8 * 1024 * 1024)
            with zipfile.ZipFile(parts[0]) as handle:
                stored = set(handle.namelist())
            self.assertTrue(names <= stored)


if __name__ == "__main__":
    unittest.main()

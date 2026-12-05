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
from bench.characters import CALLS, load_script, script_path
from bench.report import Row, write_dialogues


def _wav(path: Path, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x01\x00" * 160)


def _fill(root: Path, name: str, lines: list[tuple[str, str]]) -> None:
    for line_id, text in lines:
        _wav(root / name / f"{line_id}.wav")
        (root / name / f"{line_id}.txt").write_text(text + "\n", encoding="utf-8")


class ArticleSourceTests(unittest.TestCase):
    def test_manifest_names_every_call_with_relative_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for call in CALLS:
                _fill(root, call.id, load_script(script_path(call.lines)))
            path = write_article_manifest(root, CALLS)
            self.assertEqual(path.name, "article.json")
            document = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([item["id"] for item in document["conversations"]], [call.id for call in CALLS])
            by_id = {call.id: call for call in CALLS}
            for item in document["conversations"]:
                call = by_id[item["id"]]
                self.assertEqual(item["preset"], call.preset)
                self.assertEqual(item["speaker"], call.speaker)
                self.assertEqual(len(item["turns"]), len(load_script(script_path(call.lines))))
                for turn in item["turns"]:
                    self.assertFalse(Path(turn["audio"]).is_absolute())
                    self.assertTrue((root / turn["audio"]).is_file())
                    self.assertNotIn("[живой голос", turn["reference_text"])

    def test_snow_scripts_keep_masha_and_stay_shorter_than_ded(self) -> None:
        ded = " ".join(text for _, text in load_lines())
        self.assertIn("Маша", ded)
        self.assertIn("Барби", ded)
        self.assertIn("кукла", ded)
        self.assertLess(len(load_script(script_path("lines-snegurochka.json"))), len(load_lines()))
        self.assertLess(len(load_script(script_path("lines-snegovik.json"))), len(load_lines()))
        for name, who in (
            ("lines-snegurochka.json", "Снегурочка"),
            ("lines-snegovik.json", "Снеговик"),
        ):
            text = " ".join(line for _, line in load_script(script_path(name)))
            self.assertIn("Маша", text)
            self.assertIn("Барби", text)
            self.assertIn("кукла", text)
            self.assertIn(who, text)
            self.assertNotIn("Хо-хо-хо", text)
            self.assertNotIn("Дед Мороз", text)

    def test_missing_wav_refuses_the_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for line_id, text in load_lines():
                _wav(root / "kseniya" / f"{line_id}.wav")
                (root / "kseniya" / f"{line_id}.txt").write_text(text + "\n", encoding="utf-8")
            with self.assertRaises(ArticleSourcesError):
                write_article_manifest(root, CALLS)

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
            snow_reply = run / "audio" / "haru-q8" / "snegurochka-reply.wav"
            _wav(snow_reply, 24000)
            rows.append(Row(
                profile="cpu-i5",
                run="haru-q8",
                turn="01",
                status="ok",
                seconds=1.0,
                user_text="",
                answer_text="Привет, Маша.",
                audio=str(snow_reply),
                error="",
                note="",
                conversation_id="snegurochka",
                normalized_path=str(run / "inputs" / "snegurochka" / "child.wav"),
            ))
            _wav(run / "inputs" / "snegurochka" / "child.wav", 16000)
            write_dialogues(run, rows)
            dialogue = (run / "dialogue.md").read_text(encoding="utf-8")
            self.assertIn("**Дед Мороз:** Здравствуй.", dialogue)
            self.assertIn("**Снегурочка:** Привет, Маша.", dialogue)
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

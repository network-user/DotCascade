"""Набор Drama 3 не перезаписывает Silero и не стартует на машине меньше 64 ГБ."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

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

    def test_worker_caps_threads_at_eight(self) -> None:
        argv = drama.worker_argv(Path("speech"))
        self.assertEqual(argv[1:3], ["worker", drama.MODEL])
        self.assertEqual(argv[argv.index("--device") + 1], "cpu")
        threads = int(argv[argv.index("--threads") + 1])
        self.assertGreaterEqual(threads, 1)
        self.assertLessEqual(threads, 8)

    def test_existing_wavs_do_not_load_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "drama-3"
            out.mkdir()
            for line_id, _text in drama.load_lines():
                path = out / f"{line_id}.wav"
                with wave.open(str(path), "w") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(16000)
                    handle.writeframes(b"\x00\x00" * 160)
            with patch.object(drama, "require_free_ram") as ram, patch.object(drama, "find_speech") as speech:
                written = drama.synthesize_all(drama.load_lines(), out, False)
        self.assertEqual(written, 0)
        ram.assert_not_called()
        speech.assert_not_called()


if __name__ == "__main__":
    unittest.main()

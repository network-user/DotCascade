"""Ожидание ответа Haru без модели и без воркера."""

from __future__ import annotations

import array
import sys
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bench.commands import haru_worker_argv
from bench.haru_session import (
    Frame,
    HaruPartial,
    frames_of,
    is_word,
    merge_reply,
    read_wav,
    run_conversation,
    speech_quality,
    take_reply,
    write_wav,
)


def _tone(level: int, text: str) -> Frame:
    pcm = array.array("h", [level] * 8).tobytes()
    return Frame(pcm, text)


class HaruReplyTests(unittest.TestCase):
    def test_reply_waits_until_the_model_falls_quiet(self) -> None:
        frames = [
            _tone(0, ""),
            _tone(2000, "Алло"),
            _tone(2000, ", Маша."),
            _tone(0, " "),
            _tone(0, ""),
            _tone(2000, "лишнее"),
        ]
        audio, text, hit_cap = take_reply(iter(frames).__next__, reply_frames=10, wait_frames=6, quiet_frames=2)
        self.assertEqual(text, "Алло, Маша.")
        self.assertEqual(len(audio), 8 * 2 * 5)
        self.assertFalse(hit_cap)
        self.assertTrue(is_word("Алло"))
        self.assertFalse(is_word(" "))

    def test_silence_stops_when_the_model_never_speaks(self) -> None:
        frames = [_tone(0, "") for _ in range(4)]
        _, text, hit_cap = take_reply(iter(frames).__next__, reply_frames=10, wait_frames=3, quiet_frames=2)
        self.assertEqual(text, "")
        self.assertFalse(hit_cap)

    def test_reply_that_never_stops_hits_the_cap(self) -> None:
        frames = [_tone(2000, "ин") for _ in range(4)]
        _, text, hit_cap = take_reply(iter(frames).__next__, reply_frames=3, wait_frames=2, quiet_frames=2)
        self.assertTrue(hit_cap)
        self.assertIn("ин", text)

    def test_words_spoken_while_the_child_talks_stay_in_the_reply(self) -> None:
        during = [_tone(2000, "Хо-хо-хо, Маша."), _tone(2000, "Я следил весь год.")]
        audio, text = merge_reply(during, b"\x02\x00" * 4, "Какой подарок?")
        self.assertIn("Хо-хо-хо, Маша.", text)
        self.assertIn("весь год", text)
        self.assertIn("Какой подарок?", text)
        self.assertEqual(len(audio), 8 * 2 * 2 + 8)

    def test_syllable_soup_is_mumble_and_a_sentence_is_not(self) -> None:
        self.assertEqual(speech_quality("Н аин п я ин л да ин нана вин и ин инин ин инва ин ин"), "mumble")
        self.assertEqual(speech_quality(""), "empty")
        self.assertEqual(speech_quality("Маша"), "thin")
        self.assertEqual(speech_quality("Хо-хо-хо! Здравствуй, Маша!"), "ok")

    def test_short_wav_is_padded_to_a_frame(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "child.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(b"\x01\x00" * 10)
            pieces = frames_of(read_wav(path))
        self.assertEqual(len(pieces), 1)
        self.assertEqual(len(pieces[0]), 3200)
        self.assertEqual(pieces[0][0], 1)
        self.assertEqual(pieces[0][-1], 0)

    def test_worker_argv_passes_the_card_language(self) -> None:
        argv = haru_worker_argv(
            "speech", "haru-4b:q8_0",
            {"name": "Маша", "facts": "Любит кукол.", "gift": "Барби", "language": "ru"},
            "cpu", 600,
        )
        self.assertEqual(argv[1], "worker")
        self.assertEqual(argv[argv.index("--language") + 1], "ru")
        self.assertEqual(argv[argv.index("--name") + 1], "Дед Мороз")
        self.assertIn("--speak-first=false", argv)
        girl = haru_worker_argv(
            "speech", "haru-4b:q8_0",
            {"name": "Маша", "facts": "Любит кукол.", "gift": "Барби"},
            "cpu", 600, preset="snegurochka",
        )
        self.assertEqual(girl[girl.index("--name") + 1], "Снегурочка")
        self.assertEqual(girl[girl.index("--gender") + 1], "female")
        self.assertIn("Ты Снегурочка", girl[girl.index("--persona") + 1])

    def test_sampler_peak_is_kept_when_the_worker_dies(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            found: list[int] = []
            with patch("bench.haru_session.vmhwm_kb", return_value=32100):
                with self.assertRaises(HaruPartial):
                    run_conversation(
                        [sys.executable, "-c", "raise SystemExit(0)"],
                        [root / "missing.wav"],
                        root,
                        root / "worker.stderr.txt",
                        found,
                    )
        self.assertEqual(found, [32100])

    def test_written_wav_is_audible_pcm(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reply.wav"
            write_wav(path, array.array("h", [1000, -1000] * 100).tobytes())
            with wave.open(str(path), "rb") as handle:
                self.assertEqual(handle.getframerate(), 24000)
                self.assertGreater(max(abs(sample) for sample in array.array("h", handle.readframes(handle.getnframes()))), 0)


if __name__ == "__main__":
    unittest.main()

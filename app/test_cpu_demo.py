"""Демо-команда cpu-i5 без моделей и без сети."""

from __future__ import annotations

import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import bench.cpu_demo as cpu_demo
from bench.report import Row


def _wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 160)


def _scenario(root: Path) -> tuple[Path, Path]:
    turns = root / "turns"
    turns.mkdir()
    _wav(turns / "01.wav")
    card = root / "card.json"
    card.write_text(
        json.dumps(
            {"name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return turns, card


class _Board:
    def __init__(self, path: Path) -> None:
        self.path = path

    def update(self, stage: str, state: str, detail: str = "") -> dict:
        updates.append((stage, state, detail))
        return {}


updates: list[tuple[str, str, str]] = []


class CpuDemoTests(unittest.TestCase):
    def test_skipped_telegram_still_runs_with_allow_missing(self) -> None:
        updates.clear()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            turns, card = _scenario(root)
            during: dict[str, object] = {}

            def fake_execute(*args, **kwargs):
                during["updates"] = list(updates)
                during["args"] = args
                during["kwargs"] = kwargs
                on_cell = kwargs.get("on_cell")
                if on_cell is None:
                    raise AssertionError("on_cell is missing")
                on_cell({"run": "haru-q4", "turn": "01.wav", "status": "ok"})
                on_cell({
                    "run": "moshi-file",
                    "turn": "02.wav",
                    "status": "error",
                    "error": "нет ответа",
                })
                return 0

            with patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "from_env", return_value=None) as from_env, \
                    patch.object(cpu_demo, "notify") as notify, \
                    patch.object(cpu_demo, "send_file") as send_file, \
                    patch.object(cpu_demo, "execute", side_effect=fake_execute):
                code = cpu_demo.main(["run", "--turns", str(turns), "--card", str(card)])

        self.assertEqual(code, 0)
        from_env.assert_called()
        saved_args = during["args"]
        saved_kwargs = during["kwargs"]
        assert isinstance(saved_args, tuple)
        assert isinstance(saved_kwargs, dict)
        self.assertEqual(saved_args[0], "cpu-i5")
        self.assertEqual(saved_args[1], turns)
        self.assertEqual(saved_args[2], card)
        self.assertEqual(saved_args[3], cpu_demo.OUT_DIR)
        self.assertEqual(saved_kwargs.get("allow_missing"), True)
        self.assertIsNotNone(saved_kwargs.get("on_cell"))
        seen_during = during["updates"]
        assert isinstance(seen_during, list)
        self.assertIn(("run", "running"), [(stage, state) for stage, state, _ in seen_during])
        self.assertIn(
            ("telegram", "skipped", cpu_demo.TELEGRAM_SKIPPED),
            seen_during,
        )
        self.assertNotIn(("done", "ok"), [(stage, state) for stage, state, _ in seen_during])
        self.assertIn(("done", "ok"), [(stage, state) for stage, state, _ in updates])
        self.assertIn(("haru-q4/01.wav", "ok", "ок"), updates)
        self.assertIn(("moshi-file/02.wav", "error", "нет ответа"), updates)
        cell_at = next(i for i, item in enumerate(updates) if item[0] == "haru-q4/01.wav")
        done_at = next(i for i, item in enumerate(updates) if item[0] == "done")
        self.assertLess(cell_at, done_at)
        notify.assert_not_called()
        send_file.assert_not_called()

    def test_on_cell_sends_one_new_wav_and_summary(self) -> None:
        updates.clear()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            turns, card = _scenario(root)
            out = root / "demo-out"
            _wav(out / "audio" / "legacy" / "old.wav")
            during: dict[str, object] = {}

            def fake_execute(*args, **kwargs):
                during["args"] = args
                during["kwargs"] = kwargs
                reply = out / "audio" / "haru-q4" / "reply.wav"
                _wav(reply)
                kwargs["on_cell"]({
                    "profile": "cpu-i5",
                    "run": "haru-q4",
                    "turn": "01.wav",
                    "status": "ok",
                    "audio": str(reply),
                })
                kwargs["on_cell"](Row(
                    profile="cpu-i5",
                    run="haru-q4",
                    turn="02.wav",
                    status="error",
                    seconds=None,
                    user_text="",
                    answer_text="",
                    audio="",
                    error="модель не ответила",
                    note="",
                ))
                (out / "summary.md").write_text("# Прогон\n", encoding="utf-8")
                (out / "results.jsonl").write_text(
                    "\n".join([
                        json.dumps({"status": "ok"}, ensure_ascii=False),
                        json.dumps({"status": "error"}, ensure_ascii=False),
                    ]) + "\n",
                    encoding="utf-8",
                )
                return 1

            with patch.object(cpu_demo, "OUT_DIR", out), \
                    patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "from_env", return_value=("test-token", "1")), \
                    patch.object(cpu_demo, "notify") as notify, \
                    patch.object(cpu_demo, "send_file") as send_file, \
                    patch.object(cpu_demo, "execute", side_effect=fake_execute):
                code = cpu_demo.main(["run", "--turns", str(turns), "--card", str(card)])

        self.assertEqual(code, 1)
        saved_args = during["args"]
        saved_kwargs = during["kwargs"]
        assert isinstance(saved_args, tuple)
        assert isinstance(saved_kwargs, dict)
        self.assertEqual(saved_args[0], "cpu-i5")
        self.assertEqual(saved_args[3], out)
        self.assertEqual(saved_kwargs.get("allow_missing"), True)
        self.assertIsNotNone(saved_kwargs.get("on_cell"))
        self.assertEqual(
            [call.args[0] for call in notify.call_args_list],
            [
                "Прогон cpu-i5 начался",
                "Ячейка haru-q4/01.wav: ok",
                "Ячейка haru-q4/02.wav: error",
                "Прогон cpu-i5 завершился с кодом 1: error 1, ok 1",
            ],
        )
        sent = [call.args[0].name for call in send_file.call_args_list]
        self.assertEqual(sent, ["reply.wav", "summary.md"])
        self.assertEqual(send_file.call_args_list[0].args[3], "haru-q4/01.wav: reply.wav")
        self.assertEqual(send_file.call_args_list[1].args[3], "Сводка прогона")
        self.assertIn(("haru-q4/01.wav", "ok", "ок"), updates)
        self.assertIn(("haru-q4/02.wav", "error", "модель не ответила"), updates)

    def test_telegram_failure_inside_cell_is_redacted_and_not_fatal(self) -> None:
        updates.clear()
        token = "secret-token-value"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            turns, card = _scenario(root)
            out = root / "demo-out"
            _wav(out / "audio" / "legacy" / "old.wav")

            def fake_execute(*args, **kwargs):
                reply = out / "audio" / "haru-q4" / "reply.wav"
                _wav(reply)
                kwargs["on_cell"]({
                    "run": "haru-q4",
                    "turn": "01.wav",
                    "status": "ok",
                    "audio": str(reply),
                })
                kwargs["on_cell"]({
                    "run": "haru-q4",
                    "turn": "02.wav",
                    "status": "error",
                    "error": "нет ответа",
                })
                return 0

            def notify_side(text: str, got: str, chat_id: str) -> None:
                if "02.wav" in text:
                    raise RuntimeError(f"fail {got}")

            def send_side(path: Path, got: str, chat_id: str, caption: str = "") -> None:
                raise RuntimeError(f"upload {got} {path.name}")

            with patch.object(cpu_demo, "OUT_DIR", out), \
                    patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "from_env", return_value=(token, "1")), \
                    patch.object(cpu_demo, "notify", side_effect=notify_side) as notify, \
                    patch.object(cpu_demo, "send_file", side_effect=send_side) as send_file, \
                    patch.object(cpu_demo, "execute", side_effect=fake_execute):
                code = cpu_demo.main(["run", "--turns", str(turns), "--card", str(card)])

        self.assertEqual(code, 0)
        texts = [call.args[0] for call in notify.call_args_list]
        self.assertEqual(texts[0], "Прогон cpu-i5 начался")
        self.assertIn("Ячейка haru-q4/01.wav: ok", texts)
        self.assertIn("Ячейка haru-q4/02.wav: error", texts)
        self.assertTrue(texts[-1].startswith("Прогон cpu-i5 завершился"))
        self.assertEqual([call.args[0].name for call in send_file.call_args_list], ["reply.wav"])
        self.assertIn(("haru-q4/02.wav", "error", "нет ответа"), updates)
        details = " ".join(detail for _, _, detail in updates)
        self.assertNotIn(token, details)
        self.assertIn("***", details)

    def test_default_turns_are_kseniya(self) -> None:
        self.assertEqual(cpu_demo.DEFAULT_TURNS.name, "kseniya")
        with patch.dict("os.environ", {"BENCH_TURNS": ""}):
            self.assertEqual(cpu_demo._turns_dir(None), cpu_demo.DEFAULT_TURNS)

    def test_status_prints_idle_for_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "status.json"
            path.write_bytes(b"")
            stdout = StringIO()
            with patch.object(cpu_demo, "STATUS_PATH", path), redirect_stdout(stdout):
                code = cpu_demo.main(["status"])
            self.assertEqual(path.read_bytes(), b"")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"state": "idle", "events": []})


if __name__ == "__main__":
    unittest.main()

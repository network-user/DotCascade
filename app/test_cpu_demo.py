"""Демо-команда cpu-i5 без моделей и без сети."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import bench.cpu_demo as cpu_demo
from bench.article_sources import load_lines
from bench.characters import CALLS, load_script, script_path
from bench.catalog import CPU_ARTICLE_RUNS
from bench.report import Row


def _wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 160)


_FFPROBE = """import json
import sys
import wave
from pathlib import Path

path = Path(sys.argv[-1])
with wave.open(str(path), "rb") as src:
    rate = src.getframerate()
    channels = src.getnchannels()
    frames = src.getnframes()
duration = frames / float(rate)
print(json.dumps({
    "streams": [{
        "codec_name": "pcm_s16le",
        "sample_rate": str(rate),
        "channels": channels,
        "channel_layout": "mono" if channels == 1 else "stereo",
        "bits_per_sample": 16,
        "duration": f"{duration:.6f}",
    }],
    "format": {"format_name": "wav", "duration": f"{duration:.6f}"},
}))
"""

_FFMPEG = """import sys
import wave
from pathlib import Path

args = sys.argv[1:]
source = None
for index, arg in enumerate(args):
    if arg == "-i" and index + 1 < len(args):
        source = Path(args[index + 1])
output = Path(args[-1])
with wave.open(str(source), "rb") as src:
    duration = src.getnframes() / float(src.getframerate())
count = max(1, int(round(duration * 24000)))
output.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(output), "wb") as dst:
    dst.setnchannels(1)
    dst.setsampwidth(2)
    dst.setframerate(24000)
    dst.writeframes(b"\\x00\\x00" * count)
"""


def _launcher(directory: Path, name: str, script: Path) -> Path:
    python = sys.executable
    if os.name == "nt":
        path = directory / f"{name}.cmd"
        path.write_text(f'@echo off\r\n"{python}" "{script}" %*\r\n', encoding="ascii")
        return path
    path = directory / name
    path.write_text(f'#!/bin/sh\nexec "{python}" "{script}" "$@"\n', encoding="ascii")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _audio_env(directory: Path) -> dict[str, str]:
    """Подставные ffmpeg и ffprobe: тест проверяет подготовку входа без системного FFmpeg."""
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / "ffprobe_tool.py"
    ffmpeg = directory / "ffmpeg_tool.py"
    probe.write_text(_FFPROBE, encoding="ascii")
    ffmpeg.write_text(_FFMPEG, encoding="ascii")
    return {
        "BENCH_FFMPEG": str(_launcher(directory, "ffmpeg", ffmpeg)),
        "BENCH_FFPROBE": str(_launcher(directory, "ffprobe", probe)),
        "BENCH_PREPARE": "",
        "BENCH_SEND_ARCHIVE": "",
        "BENCH_TURNS": "",
    }


def _fill_set(folder: Path) -> None:
    _fill_set_lines(folder, load_lines())


def _fill_set_lines(folder: Path, lines: list[tuple[str, str]]) -> None:
    for line_id, text in lines:
        _wav(folder / f"{line_id}.wav")
        (folder / f"{line_id}.txt").write_text(text + "\n", encoding="utf-8")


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
            runs = root / "runs"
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
                    patch.object(cpu_demo, "RUNS_DIR", runs), \
                    patch.object(cpu_demo, "from_env", return_value=None) as from_env, \
                    patch.object(cpu_demo, "notify") as notify, \
                    patch.object(cpu_demo, "send_file") as send_file, \
                    patch.object(cpu_demo, "execute", side_effect=fake_execute), \
                    patch.dict(os.environ, _audio_env(root / "tools")):
                code = cpu_demo.main(["run", "--turns", str(turns), "--card", str(card)])

        self.assertEqual(code, 0)
        from_env.assert_called()
        saved_args = during["args"]
        saved_kwargs = during["kwargs"]
        assert isinstance(saved_args, tuple)
        assert isinstance(saved_kwargs, dict)
        prepared = saved_kwargs.get("prepared_inputs")
        self.assertEqual(saved_args[0], "cpu-i5")
        self.assertEqual(saved_args[2], card)
        self.assertEqual(saved_args[3], cpu_demo.OUT_DIR)
        self.assertEqual(saved_args[3].parent, runs)
        self.assertNotEqual(saved_args[1], turns)
        self.assertEqual(saved_kwargs.get("allow_missing"), False)
        self.assertEqual(saved_kwargs.get("run_ids"), CPU_ARTICLE_RUNS)
        self.assertFalse(saved_kwargs.get("prepare_models"))
        assert prepared is not None
        self.assertEqual(len(prepared.turns), 1)
        self.assertEqual(prepared.turns[0].source_path.resolve(), (turns / "01.wav").resolve())
        self.assertEqual(prepared.manifest_path.name, "manifest.json")
        self.assertFalse(prepared.vad_enabled)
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
            runs = root / "runs"
            during: dict[str, object] = {}

            def fake_execute(*args, **kwargs):
                during["args"] = args
                during["kwargs"] = kwargs
                out = cpu_demo.OUT_DIR
                _wav(out / "audio" / "legacy" / "old.wav")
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

            with patch.object(cpu_demo, "RUNS_DIR", runs), \
                    patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "from_env", return_value=("test-token", "1")), \
                    patch.object(cpu_demo, "notify") as notify, \
                    patch.object(cpu_demo, "send_file") as send_file, \
                    patch.object(cpu_demo, "execute", side_effect=fake_execute), \
                    patch.dict(os.environ, _audio_env(root / "tools")):
                code = cpu_demo.main(["run", "--turns", str(turns), "--card", str(card)])

        self.assertEqual(code, 1)
        saved_args = during["args"]
        saved_kwargs = during["kwargs"]
        assert isinstance(saved_args, tuple)
        assert isinstance(saved_kwargs, dict)
        self.assertEqual(saved_args[0], "cpu-i5")
        self.assertEqual(saved_args[3], cpu_demo.OUT_DIR)
        self.assertEqual(saved_args[3].parent, runs)
        self.assertEqual(saved_kwargs.get("allow_missing"), False)
        self.assertIsNotNone(saved_kwargs.get("on_cell"))
        texts = [call.args[0] for call in notify.call_args_list]
        self.assertTrue(texts[0].startswith("Прогон cpu-i5 начался"))
        self.assertEqual(
            texts[1:],
            [
                "Ячейка haru-q4/01.wav: ok",
                "Ячейка haru-q4/02.wav: error\nмодель не ответила",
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
            runs = root / "runs"

            def fake_execute(*args, **kwargs):
                reply = cpu_demo.OUT_DIR / "audio" / "haru-q4" / "reply.wav"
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

            with patch.object(cpu_demo, "RUNS_DIR", runs), \
                    patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "from_env", return_value=(token, "1")), \
                    patch.object(cpu_demo, "notify", side_effect=notify_side) as notify, \
                    patch.object(cpu_demo, "send_file", side_effect=send_side) as send_file, \
                    patch.object(cpu_demo, "execute", side_effect=fake_execute), \
                    patch.dict(os.environ, _audio_env(root / "tools")):
                code = cpu_demo.main(["run", "--turns", str(turns), "--card", str(card)])

        self.assertEqual(code, 0)
        texts = [call.args[0] for call in notify.call_args_list]
        self.assertTrue(texts[0].startswith("Прогон cpu-i5 начался"))
        self.assertIn("Ячейка haru-q4/01.wav: ok", texts)
        self.assertIn("Ячейка haru-q4/02.wav: error\nнет ответа", texts)
        self.assertTrue(texts[-1].startswith("Прогон cpu-i5 завершился"))
        self.assertEqual([call.args[0].name for call in send_file.call_args_list], ["reply.wav"])
        self.assertIn(("haru-q4/02.wav", "error", "нет ответа"), updates)
        details = " ".join(detail for _, _, detail in updates)
        self.assertNotIn(token, details)
        self.assertIn("***", details)

    def test_one_resource_skip_is_one_telegram(self) -> None:
        cpu_demo._REPORTED_SKIPS.clear()
        board = cpu_demo.StatusBoard.__new__(cpu_demo.StatusBoard)
        board.update = lambda *args, **kwargs: None
        rows = [
            {
                "run": "qwen3-omni-cpu",
                "turn": f"{index:02d}.wav",
                "status": "skipped",
                "error": "RAM 62.8 GiB total, нужно не менее 128 GiB; веса не скачивались",
                "reference_text": f"реплика {index}",
            }
            for index in (5, 6)
        ]
        with patch.object(cpu_demo, "notify") as notify, patch.object(cpu_demo, "send_file"):
            for row in rows:
                cpu_demo._report_cell(board, ("token", "1"), set(), row)
        self.assertEqual(len(notify.call_args_list), 1)
        text = notify.call_args_list[0].args[0]
        self.assertIn("Ячейка qwen3-omni-cpu: skipped", text)
        self.assertIn("62.8 GiB", text)
        self.assertNotIn("Эталон", text)

    def test_adaptation_plan_names_the_omni_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / "card.json"
            card.write_text('{"language": "ru"}', encoding="utf-8")
            facts = {"cpu": "AMD EPYC-Rome", "cpus": 8, "mem_total_kb": int(62.8 * 1024 * 1024), "python": "3.14.4"}
            with patch.object(cpu_demo, "host_facts", return_value=facts), patch.dict(
                os.environ,
                {"BENCH_QWEN3_OMNI_SKIP_REASON": "RAM 62.8 GiB total, нужно не менее 128 GiB", "HF_TOKEN": ""},
                clear=False,
            ):
                text = cpu_demo._adaptation_plan(card)
        self.assertIn("AMD EPYC-Rome", text)
        self.assertIn("Qwen3-Omni пропущен", text)
        self.assertIn("PersonaPlex будет пропущен", text)
        self.assertIn("язык карточки ru", text)

    def test_cell_notice_keeps_the_end_of_a_traceback(self) -> None:
        row = {
            "run": "moshi-file",
            "turn": "08.wav",
            "status": "error",
            "reference_text": "А у Барби пусть будут розовые туфельки.",
            "answer_text": "",
            "error": ("Info: starting inference " * 40) + "RuntimeError: out of memory\nКод выхода -9",
        }
        text = cpu_demo._cell_notice(row, "moshi-file/08.wav", "error")
        self.assertIn("RuntimeError: out of memory", text)
        self.assertIn("Код выхода -9", text)
        self.assertNotIn("Ответ:", text)

    def test_empty_folder_is_not_synthesized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            turns = Path(tmp) / "audio"
            turns.mkdir()
            with patch.object(cpu_demo.subprocess, "run") as run:
                problem = cpu_demo._prepare_turns(turns, generate_default=True)
        run.assert_not_called()
        self.assertIn("нет поддерживаемых аудиофайлов", problem or "")

    def test_missing_audio_tools_stop_before_the_run(self) -> None:
        updates.clear()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            turns, card = _scenario(root)
            runs = root / "runs"
            with patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "RUNS_DIR", runs), \
                    patch.object(cpu_demo.shutil, "which", return_value=None), \
                    patch.object(cpu_demo, "execute") as execute, \
                    patch.dict(os.environ, {"BENCH_FFMPEG": "", "BENCH_FFPROBE": "", "BENCH_PREPARE": ""}):
                code = cpu_demo.main(["run", "--turns", str(turns), "--card", str(card)])
        self.assertEqual(code, 2)
        execute.assert_not_called()
        self.assertTrue(any(stage == "sources" and state == "error" for stage, state, _ in updates))

    def test_default_article_hears_both_sets_before_servers(self) -> None:
        updates.clear()
        calls: list[tuple] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = root / "sources"
            kseniya = sources / "kseniya"
            _fill_set(kseniya)
            prepared_wav = (kseniya / "01.wav").read_bytes()
            (sources / "manifest.json").write_text("[]", encoding="utf-8")
            _card = root / "card.json"
            _card.write_text(
                json.dumps({"name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор"}, ensure_ascii=False),
                encoding="utf-8",
            )

            def fake_prepare(board, log_dir=None, start_servers=True):
                calls.append(("prepare", start_servers))
                stack = type("Stack", (), {})()
                stack.launch_after_sources = not start_servers
                stack.close = lambda: calls.append(("close",))
                return stack

            real_run = cpu_demo.subprocess.run

            def fake_run(argv, cwd=None, check=False, **kwargs):
                parts = [str(part) for part in argv]
                if any(part.endswith("make_drama_sources.py") for part in parts):
                    calls.append(("drama",))
                    _fill_set(cpu_demo.DEFAULT_TURNS.parent / "drama-3")
                    return subprocess.CompletedProcess(argv, 0)
                if "--characters" in parts:
                    calls.append(("characters",))
                    root = cpu_demo.DEFAULT_TURNS.parent
                    for call in CALLS:
                        if call.synthesize:
                            _fill_set_lines(root / call.id, load_script(script_path(call.lines)))
                    return subprocess.CompletedProcess(argv, 0)
                return real_run(argv, cwd=cwd, check=check, **kwargs)

            def fake_servers():
                calls.append(("servers",))

            def fake_execute(*args, **kwargs):
                calls.append(("execute",))
                prepared = kwargs["prepared_inputs"]
                self.assertEqual(kwargs.get("run_ids"), CPU_ARTICLE_RUNS)
                ids = {turn.conversation_id for turn in prepared.turns}
                folders = {turn.source_path.parent.name for turn in prepared.turns}
                self.assertEqual(ids, {call.id for call in CALLS})
                self.assertEqual(folders, {call.id for call in CALLS})
                expected = sum(len(load_script(script_path(call.lines))) for call in CALLS)
                self.assertEqual(len(prepared.turns), expected)
                self.assertTrue((cpu_demo.DEFAULT_TURNS.parent / "article.json").is_file())
                return 0

            env = _audio_env(root / "tools")
            env["BENCH_PREPARE"] = "1"
            env["BENCH_CALLS"] = "all"
            with patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "RUNS_DIR", root / "runs"), \
                    patch.object(cpu_demo, "DEFAULT_TURNS", kseniya), \
                    patch.object(cpu_demo, "from_env", return_value=None), \
                    patch.object(cpu_demo, "notify"), \
                    patch.object(cpu_demo, "send_file"), \
                    patch.object(cpu_demo.subprocess, "run", side_effect=fake_run), \
                    patch.object(cpu_demo.cpu_prepare, "prepare", side_effect=fake_prepare), \
                    patch.object(cpu_demo.cpu_prepare, "ensure_servers", side_effect=fake_servers), \
                    patch.object(cpu_demo, "execute", side_effect=fake_execute), \
                    patch.dict(os.environ, env):
                code = cpu_demo.main(["run", "--card", str(_card)])
                self.assertEqual((kseniya / "01.wav").read_bytes(), prepared_wav)
        self.assertEqual(code, 0)
        self.assertEqual(
            [item[0] for item in calls if item[0] != "close"],
            ["prepare", "drama", "characters", "servers", "execute"],
        )
        self.assertEqual(calls[0], ("prepare", False))

    def test_default_article_hears_only_kseniya(self) -> None:
        updates.clear()
        calls: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kseniya = root / "sources" / "kseniya"
            _fill_set(kseniya)
            card = root / "card.json"
            card.write_text(
                '{"name":"Миша","facts":"Любит динозавров.","gift":"конструктор"}',
                encoding="utf-8",
            )

            def fake_prepare(board, log_dir=None, start_servers=True):
                calls.append(f"prepare:{start_servers}")
                stack = type("Stack", (), {})()
                stack.launch_after_sources = not start_servers
                stack.close = lambda: None
                return stack

            def fake_execute(*args, **kwargs):
                calls.append("execute")
                prepared = kwargs["prepared_inputs"]
                self.assertEqual(
                    {turn.conversation_id for turn in prepared.turns},
                    {"kseniya"},
                )
                self.assertEqual(len(prepared.turns), len(load_lines()))
                return 0

            env = _audio_env(root / "tools")
            env["BENCH_PREPARE"] = "1"
            env["BENCH_CALLS"] = ""
            with patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "RUNS_DIR", root / "runs"), \
                    patch.object(cpu_demo, "DEFAULT_TURNS", kseniya), \
                    patch.object(cpu_demo, "from_env", return_value=None), \
                    patch.object(cpu_demo, "notify"), \
                    patch.object(cpu_demo, "send_file"), \
                    patch.object(cpu_demo.cpu_prepare, "prepare", side_effect=fake_prepare), \
                    patch.object(cpu_demo.cpu_prepare, "ensure_servers", side_effect=lambda: calls.append("servers")), \
                    patch.object(cpu_demo, "execute", side_effect=fake_execute), \
                    patch.dict(os.environ, env):
                code = cpu_demo.main(["run", "--card", str(card)])
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["prepare:False", "servers", "execute"])

    def test_drama_failure_does_not_start_servers_or_cells(self) -> None:
        updates.clear()
        calls: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kseniya = root / "sources" / "kseniya"
            _fill_set(kseniya)
            card = root / "card.json"
            card.write_text('{"name":"Миша","facts":"Любит динозавров.","gift":"конструктор"}', encoding="utf-8")

            def fake_prepare(board, log_dir=None, start_servers=True):
                calls.append(f"prepare:{start_servers}")
                stack = type("Stack", (), {})()
                stack.launch_after_sources = not start_servers
                stack.close = lambda: None
                return stack

            real_run = cpu_demo.subprocess.run

            def fake_run(argv, cwd=None, check=False, **kwargs):
                if argv and Path(str(argv[1] if len(argv) > 1 else "")).name == "make_drama_sources.py":
                    calls.append("drama")
                    return subprocess.CompletedProcess(argv, 1)
                return real_run(argv, cwd=cwd, check=check, **kwargs)

            env = _audio_env(root / "tools")
            env["BENCH_PREPARE"] = "1"
            env["BENCH_CALLS"] = "all"
            with patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "RUNS_DIR", root / "runs"), \
                    patch.object(cpu_demo, "DEFAULT_TURNS", kseniya), \
                    patch.object(cpu_demo, "from_env", return_value=None), \
                    patch.object(cpu_demo.subprocess, "run", side_effect=fake_run), \
                    patch.object(cpu_demo.cpu_prepare, "prepare", side_effect=fake_prepare), \
                    patch.object(cpu_demo.cpu_prepare, "ensure_servers", side_effect=lambda: calls.append("servers")), \
                    patch.object(cpu_demo, "execute", side_effect=lambda *a, **k: calls.append("execute")), \
                    patch.dict(os.environ, env):
                code = cpu_demo.main(["run", "--card", str(card)])
        self.assertEqual(code, 2)
        self.assertEqual(calls, ["prepare:False", "drama"])

    def test_missing_kseniya_stops_before_prepare_and_drama(self) -> None:
        updates.clear()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kseniya = root / "sources" / "kseniya"
            kseniya.mkdir(parents=True)
            _fill_set(kseniya)
            (kseniya / "04.wav").unlink()
            card = root / "card.json"
            card.write_text('{"name":"Миша","facts":"Любит динозавров.","gift":"конструктор"}', encoding="utf-8")
            env = _audio_env(root / "tools")
            env["BENCH_PREPARE"] = "1"
            with patch.object(cpu_demo, "StatusBoard", _Board), \
                    patch.object(cpu_demo, "RUNS_DIR", root / "runs"), \
                    patch.object(cpu_demo, "DEFAULT_TURNS", kseniya), \
                    patch.object(cpu_demo, "from_env", return_value=None), \
                    patch.object(cpu_demo.cpu_prepare, "prepare") as prepare, \
                    patch.object(cpu_demo.subprocess, "run") as run, \
                    patch.object(cpu_demo, "execute") as execute, \
                    patch.dict(os.environ, env):
                code = cpu_demo.main(["run", "--card", str(card)])
        self.assertEqual(code, 2)
        prepare.assert_not_called()
        execute.assert_not_called()
        launched = " ".join(str(part) for call in run.call_args_list for part in (call.args[0] if call.args else []))
        self.assertNotIn("make_drama_sources.py", launched)
        self.assertNotIn("make_sources.py", launched)
        details = " ".join(detail for stage, state, detail in updates if stage == "sources" and state == "error")
        self.assertIn("04", details)
        self.assertIn("не синтезирует", details)

    def test_default_turns_are_kseniya(self) -> None:
        self.assertEqual(cpu_demo.DEFAULT_TURNS.name, "kseniya")
        with patch.dict("os.environ", {"BENCH_TURNS": ""}):
            self.assertEqual(cpu_demo._turns_dir(None), cpu_demo.DEFAULT_TURNS)

    def test_run_json_records_the_loaded_text_model(self) -> None:
        runs = [
            {"id": "cascade-gigaam-rnnt-qwen4b-ded", "kind": "cascade", "text_model": "qwen3-4b"},
            {"id": "haru-q8", "kind": "haru", "model": "haru-4b:q8_0"},
        ]
        self.assertEqual(cpu_demo._with_served_text_model(runs), runs)
        with patch.dict(os.environ, {"DOTCASCADE_TEXT_MODEL": "qwen3-14b"}):
            adjusted = cpu_demo._with_served_text_model(runs)
        self.assertEqual(adjusted[0]["text_model"], "qwen3-14b")
        self.assertEqual(runs[0]["text_model"], "qwen3-4b")
        self.assertEqual(adjusted[1], runs[1])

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

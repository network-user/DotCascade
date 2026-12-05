"""Прогон статьи без моделей: матрица, команды и два маленьких HTTP-сервера."""

from __future__ import annotations

import json
import os
import sys
import time
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import server
from bench.adapters.qwen3_omni_cpu import _arguments
from bench.catalog import CPU_ARTICLE_RUNS, GPU_ARTICLE_RUNS, load_catalog, order_runs, runs_for
from bench.cpu_prepare import (
    TORCH_VERSION,
    Stack,
    _Skip,
    _cascade_fingerprint,
    _clip,
    _download_until,
    ensure_servers,
    ggml_flags,
    hf_snapshot_code,
    refuse_gated_hub,
    speech_serve_argv,
)
from bench.journal import Journal
from bench.runner import (
    BenchError,
    _failure_text,
    _reply_text,
    _run_process,
    _torch_device,
    execute,
    list_turns,
    run_cell,
)
from bench.commands import moshi_argv, personaplex_argv, talk_argv
from bench.http_calls import complete_chat, encode_multipart
from bench.lowcostgpu import SUGGESTED_GPU, plan_text
from bench.report import Row, exit_code, run_outcome
import bench.cpu_prepare as cpu_prepare



def _wav(path: Path) -> None:
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 160)


class SpeechServeTests(unittest.TestCase):
    def test_cpu_page_loads_haru_q8_on_eight_threads(self) -> None:
        argv = speech_serve_argv(Path("speech"), 8091, on_gpu=False, threads=12)
        self.assertIn("haru-4b:q8_0", argv)
        self.assertEqual(argv[argv.index("--device") + 1], "cpu")
        self.assertEqual(argv[argv.index("--threads") + 1], "8")
        self.assertEqual(argv[argv.index("--talk.language") + 1], "ru")
        self.assertIn("qwen3-tts-1.7b:q6_k", argv)

    def test_gpu_page_does_not_load_haru(self) -> None:
        argv = speech_serve_argv(Path("speech"), 8091, on_gpu=True, threads=8)
        self.assertNotIn("haru-4b:q8_0", argv)
        self.assertIn("qwen3-tts-1.7b:q6_k", argv)
        self.assertEqual(argv[argv.index("--device") + 1], "gpu")


class CatalogTests(unittest.TestCase):
    def test_cascade_pins_install_on_python_314(self) -> None:
        fingerprint = _cascade_fingerprint()
        self.assertEqual(fingerprint["torch"], TORCH_VERSION)
        self.assertEqual(fingerprint["torch"], "2.9.0")
        self.assertEqual(fingerprint["torchaudio"], "2.9.0")
        self.assertIn("sentencepiece==0.2.1", fingerprint["gigaam_runtime"])
        self.assertNotIn("onnx", fingerprint["gigaam_runtime"])

    def test_profiles_point_at_real_runs(self) -> None:
        catalog = load_catalog()
        self.assertIn("cpu-i5", catalog["profiles"])
        self.assertIn("gpu-instance", catalog["profiles"])
        self.assertIn("gpu-serverless", catalog["profiles"])
        cpu = [run["id"] for run in runs_for(catalog, "cpu-i5")]
        gpu = {run["id"] for run in runs_for(catalog, "gpu-instance")}
        remote = [run["kind"] for run in runs_for(catalog, "gpu-serverless")]
        self.assertEqual(set(cpu), set(CPU_ARTICLE_RUNS))
        self.assertIn("personaplex", cpu)
        self.assertIn("moshi-file", cpu)
        self.assertIn("qwen25-omni-3b", cpu)
        self.assertIn("freeze-omni", cpu)
        self.assertIn("qwen3-omni-cpu", cpu)
        self.assertNotIn("haru-q5", cpu)
        self.assertIn("moshi-file", gpu)
        self.assertIn("haru-q5", gpu)
        self.assertEqual(remote, ["remote-text"])

    def test_article_order_puts_speech_ahead_of_the_cascade(self) -> None:
        catalog = load_catalog()
        ordered = [run["id"] for run in order_runs(runs_for(catalog, "cpu-i5"), CPU_ARTICLE_RUNS)]
        self.assertEqual(ordered, list(CPU_ARTICLE_RUNS))
        self.assertLess(ordered.index("haru-q8"), ordered.index("cascade-gigaam-rnnt-qwen4b-ded"))
        self.assertLess(ordered.index("freeze-omni"), ordered.index("cascade-gigaam-rnnt-qwen4b-ded"))
        catalog_runs = {run["id"]: run for run in catalog["runs"]}
        for run_id in CPU_ARTICLE_RUNS:
            if run_id.startswith("cascade-"):
                self.assertEqual(catalog_runs[run_id]["voice"], "qwen:uncle_fu")
                self.assertEqual(catalog_runs[run_id]["profiles"], ["cpu-i5"])
        self.assertNotIn("cpu-i5", catalog_runs["cascade-gigaam-rnnt-qwen4b-silero"]["profiles"])

    def test_gpu_4090_adds_the_planned_cells(self) -> None:
        catalog = load_catalog()
        profile = catalog["profiles"]["gpu-4090"]
        self.assertEqual(profile["speech_device"], "gpu")
        self.assertEqual(profile["torch_device"], "cuda")
        self.assertEqual(profile["vram_gib"], 24)
        self.assertEqual(profile["ram_gib"], 128)
        ordered = [run["id"] for run in order_runs(runs_for(catalog, "gpu-4090"), GPU_ARTICLE_RUNS)]
        self.assertEqual(ordered, list(GPU_ARTICLE_RUNS))
        self.assertIn("haru-q5", ordered)
        self.assertIn("haru-q6", ordered)
        self.assertIn("qwen3-omni-gpu", ordered)
        self.assertIn("cascade-gigaam-rnnt-qwen4b-qwen-voice", ordered)
        self.assertNotIn("qwen3-omni-cpu", ordered)
        self.assertNotIn("llama-omni2", ordered)
        self.assertNotIn("glm4-voice", ordered)
        cpu_flags = ggml_flags("cpu")
        gpu_flags = ggml_flags("vulkan")
        self.assertIn("-DGGML_VULKAN=OFF", cpu_flags)
        self.assertIn("-DGGML_CUDA=OFF", cpu_flags)
        self.assertIn("-DGGML_VULKAN=ON", gpu_flags)
        self.assertIn("-DGGML_CUDA=OFF", gpu_flags)
        self.assertEqual(_torch_device({"speech_device": "cpu"}), "cpu")
        self.assertEqual(_torch_device({"speech_device": "gpu", "torch_device": "cuda"}), "cuda")
        self.assertEqual(_torch_device({"speech_device": "gpu"}), "cuda")
        args = _arguments([
            "--persona-json", "card.json",
            "--model-dir", "models/Qwen3-Omni",
            "--input", "a.wav",
            "--output", "b.wav",
            "--text-output", "c.txt",
            "--device", "cuda",
            "--gpu-gib", "16",
            "--cpu-gib", "80",
        ])
        self.assertEqual(args.device, "cuda")
        self.assertEqual(args.gpu_gib, 16)

    def test_commands_keep_one_utterance_and_the_child(self) -> None:
        card = {"name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор"}
        wav = Path("child.wav")
        out = Path("reply.wav")
        talk = talk_argv("speech", "haru-4b:q4_k", wav, out, card, "cpu", 120)
        spoken = " ".join(talk)
        self.assertIn("--device", talk)
        self.assertIn("cpu", talk)
        self.assertIn("--speak-first=false", talk)
        self.assertEqual(talk[talk.index("--language") + 1], "ru")
        self.assertIn("Миша", spoken)
        self.assertIn("конструктор", spoken)
        self.assertEqual(talk[-2:], [str(out), str(wav)])
        moshi = moshi_argv(wav, out, "cuda")
        self.assertEqual(moshi[moshi.index("--batch-size") + 1], "1")
        cpu_plex = personaplex_argv(wav, out, Path("reply.json"), card, "cpu")
        gpu_plex = personaplex_argv(wav, out, Path("reply.json"), card, "cuda")
        self.assertIn("--cpu-offload", cpu_plex)
        self.assertNotIn("--cpu-offload", gpu_plex)
        self.assertIn("--input-wav", cpu_plex)
        self.assertNotIn("--moshi-weight", moshi)

    def test_personaplex_skip_does_not_fail_the_article(self) -> None:
        catalog = load_catalog()
        run = next(item for item in catalog["runs"] if item["id"] == "personaplex")
        profile = catalog["profiles"]["cpu-i5"]
        card = {"name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "01.wav"
            _wav(wav)
            os.environ["BENCH_PERSONAPLEX_SKIP_REASON"] = "нет токена"
            try:
                rows = run_cell("cpu-i5", profile, run, card, [wav], root / "out")
            finally:
                os.environ.pop("BENCH_PERSONAPLEX_SKIP_REASON", None)
        self.assertEqual([row.status for row in rows], ["skipped"])
        self.assertEqual(exit_code(rows, False), 0)

    def test_gpu_plan_does_not_carry_a_key(self) -> None:
        text = plan_text()
        self.assertIn(SUGGESTED_GPU, text)
        self.assertIn("On-demand", text)
        self.assertIn("Interruptible", text)
        self.assertIn("BENCH_LLM_BASE", text)
        self.assertNotIn("pg_live_", text)
        self.assertNotIn("LOWCOSTGPU_API_KEY=", text)


class WireTests(unittest.TestCase):
    def test_turn_body_matches_the_page_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "turn.wav"
            _wav(wav)
            body, content_type = encode_multipart("abc", wav)
            boundary = content_type.split("boundary=", 1)[1]
            parts = server._parse_multipart(body, boundary)
        self.assertEqual(parts["session_id"][1], b"abc")
        self.assertEqual(parts["file"][0], "turn.wav")
        self.assertTrue(parts["file"][1].startswith(b"RIFF"))

    def test_remote_text_redacts_the_key_and_polishes(self) -> None:
        secret = "super-secret-token"

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                auth = self.headers.get("Authorization") or ""
                if payload.get("model") == "leak":
                    body = json.dumps({"error": auth}).encode("utf-8")
                    self.send_response(401)
                else:
                    body = json.dumps({
                        "choices": [{
                            "message": {"content": "Хо-хо-хо! Привет. Какой у тебя любимый динозавр?"},
                            "finish_reason": "stop",
                        }]
                    }).encode("utf-8")
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server_http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server_http.serve_forever, daemon=True)
        thread.start()
        host, port = server_http.server_address
        base = f"http://127.0.0.1:{port}/v1"

        def stop() -> None:
            server_http.shutdown()
            thread.join(timeout=2)
            server_http.server_close()

        self.addCleanup(stop)
        with self.assertRaises(Exception) as caught:
            complete_chat(base, "leak", [{"role": "user", "content": "привет"}], secret, 5)
        self.assertNotIn(secret, str(caught.exception))

        os.environ["BENCH_LLM_BASE"] = base
        os.environ["BENCH_LLM_MODEL"] = "demo"
        os.environ["BENCH_LLM_KEY"] = secret
        self.addCleanup(os.environ.pop, "BENCH_LLM_BASE", None)
        self.addCleanup(os.environ.pop, "BENCH_LLM_MODEL", None)
        self.addCleanup(os.environ.pop, "BENCH_LLM_KEY", None)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            wav = folder / "01.wav"
            _wav(wav)
            wav.with_suffix(".txt").write_text("Привет, дедушка!", encoding="utf-8")
            rows = run_cell(
                "gpu-serverless",
                {"timeout_s": 10},
                {"id": "remote-text", "kind": "remote-text"},
                {"name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор"},
                list_turns(folder),
                folder / "out",
            )
        self.assertEqual(rows[0].status, "ok")
        self.assertNotIn(secret, rows[0].answer_text)
        self.assertNotIn("Хо-хо-хо! Хо-хо-хо!", rows[0].answer_text)
        self.assertTrue(rows[0].answer_text)

    def test_missing_turns_stop_before_a_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(BenchError):
                execute(
                    "local",
                    Path(tmp) / "nope",
                    Path(__file__).resolve().parents[1] / "persona" / "call.json",
                    Path(tmp) / "out",
                    False,
                )

    def test_streamed_timeout_keeps_stderr_and_exit_124(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stdout_log = root / "stdout.txt"
            stderr_log = root / "stderr.txt"
            code, _stdout, stderr, seconds, _rss = _run_process(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                0.6,
                stdout_log=stdout_log,
                stderr_log=stderr_log,
                on_stdout_line=lambda _line, _peak: None,
            )
            self.assertEqual(code, 124)
            self.assertIn("timed out", stderr)
            self.assertIn("timed out", stderr_log.read_text(encoding="utf-8"))
            self.assertLess(seconds, 15)

    def test_manual_cell_is_a_note(self) -> None:
        catalog = load_catalog()
        run = next(item for item in catalog["runs"] if item["id"] == "glm4-voice")
        rows = run_cell("gpu-instance", catalog["profiles"]["gpu-instance"], run, {
            "name": "Миша", "facts": "Любит динозавров.", "gift": "конструктор",
        }, [], Path("."))
        self.assertEqual(rows[0].status, "noted")
        self.assertIn("web_demo.py", rows[0].error)
        self.assertEqual(exit_code(rows, False), 0)
        missing = [Row("p", "r", "-", "unavailable", None, "", "", "", "нет", "")]
        self.assertEqual(exit_code(missing, False), 1)
        self.assertEqual(exit_code(missing, True), 0)
        skipped = [Row("p", "r", "01.wav", "skipped", None, "", "", "", "мало памяти", "")]
        self.assertEqual(exit_code(skipped, False), 0)


class TranscriptTests(unittest.TestCase):
    def test_personaplex_prefers_parsed_output_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = root / "turn.txt"
            payload = root / "turn.json"
            text.write_text("из файла txt", encoding="utf-8")
            payload.write_text(
                json.dumps({"turns": [{"text": "hello there"}, {"text": "friend"}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            spoken = _reply_text("personaplex", "stdout noise", text, payload)
            self.assertEqual(spoken, "hello there\nfriend")
            self.assertEqual(_reply_text("haru", "модель сказала", text, payload), "модель сказала")
            self.assertEqual(_reply_text("moshi", "", text, root / "missing.json"), "из файла txt")
            logs = "\x1b[1;34m[Info]\x1b[0m loading moshi\nInfo: starting inference\nUserWarning: no config\n"
            self.assertEqual(_reply_text("moshi", logs, text, root / "missing.json"), "из файла txt")
            self.assertEqual(_reply_text("moshi", logs + "hello child\n", text, root / "missing.json"), "hello child")

    def test_failure_text_keeps_the_traceback_tail(self) -> None:
        stderr = ("loading mimi\n" * 80) + "RuntimeError: out of memory\n"
        text = _failure_text(-9, stderr)
        self.assertIn("RuntimeError: out of memory", text)
        self.assertTrue(text.endswith("Код выхода -9"))
        self.assertLess(text.index("RuntimeError: out of memory"), text.index("Код выхода -9"))

    def test_prepare_clip_keeps_the_huggingface_error(self) -> None:
        noise = "Fetching 16 files: 50% " + ("# " * 300)
        clipped = _clip(noise + "HfHubHTTPError: 429 Too Many Requests", 80)
        self.assertIn("HfHubHTTPError: 429", clipped)
        self.assertNotIn("Fetching 16 files", clipped)

    def test_snapshot_script_disables_xet_and_a_refused_license_skips(self) -> None:
        code = hf_snapshot_code("nvidia/personaplex-7b-v1", "rev", Path("weights"), Path("marker.json"))
        compile(code, "<snapshot>", "exec")
        self.assertLess(code.index("HF_HUB_DISABLE_XET"), code.index("huggingface_hub"))
        self.assertIn("token=token", code)
        with self.assertRaises(_Skip) as caught:
            refuse_gated_hub("python завершился: DOTCASCADE_HF_GATED 403", "nvidia/personaplex-7b-v1")
        self.assertIn("nvidia/personaplex-7b-v1", str(caught.exception))
        refuse_gated_hub("обычная ошибка сети", "nvidia/personaplex-7b-v1")

    def test_transcript_keeps_reference_and_reply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            row = Row(
                profile="gpu-4090",
                run="haru-q8",
                turn="01.wav",
                status="ok",
                seconds=2.5,
                user_text="",
                answer_text="Здравствуй",
                audio="out/reply.wav",
                error="",
                note="",
                reference_text="Привет, Дед Мороз",
                rtfx=0.4,
            )
            journal = Journal(out)
            journal.append(row)
            paths = journal.finalize()
            text = paths["transcript"].read_text(encoding="utf-8")
            self.assertIn("Привет, Дед Мороз", text)
            self.assertIn("Здравствуй", text)
            self.assertNotIn("### Услышано", text)
            self.assertIn("transcript.md", paths["summary"].read_text(encoding="utf-8"))
            self.assertIn("haru-q8", text)
            payload = row.as_dict()
            payload.pop("stderr_tail")
            (out / "results.jsonl").write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
            loaded = Journal(out).load_existing()
            self.assertEqual(loaded[0].answer_text, "Здравствуй")
            self.assertEqual(loaded[0].stderr_tail, "")
            dialogue = (out / "dialogue.md").read_text(encoding="utf-8")
            self.assertIn("**Ребёнок:** Привет, Дед Мороз", dialogue)
            self.assertIn("**Дед Мороз:** Здравствуй", dialogue)
            self.assertIn("haru-q8", dialogue)

    def test_dialogue_file_keeps_turns_in_order_and_skips_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            wav = out / "audio" / "cascade" / "turn-000001.wav"
            wav.parent.mkdir(parents=True)
            with wave.open(str(wav), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(b"\x01\x00" * 24)
            rows = [
                Row(
                    profile="cpu-i5", run="cascade", turn="01", status="ok",
                    seconds=1.0, user_text="Алло, здравствуй.", answer_text="Хо-хо-хо! Здравствуй, Маша!",
                    audio=str(wav), error="", note="", conversation_id="kseniya",
                    reference_text="Алло. Здравствуй, Дед Мороз.",
                ),
                Row(
                    profile="cpu-i5", run="cascade", turn="02", status="ok",
                    seconds=1.0, user_text="", answer_text="\x1b[1;34m[Info]\x1b[0m retrieving checkpoint",
                    audio="", error="ValueError: нет звука", note="", conversation_id="kseniya",
                    reference_text="Это Маша звонит.",
                ),
            ]
            journal = Journal(out)
            for row in rows:
                journal.append(row)
            paths = journal.finalize()
            text = paths["dialogue"].read_text(encoding="utf-8")
            self.assertLess(text.index("Алло. Здравствуй"), text.index("Это Маша звонит."))
            self.assertIn("Хо-хо-хо! Здравствуй, Маша!", text)
            self.assertNotIn("[Info]", text)
            self.assertNotIn("retrieving checkpoint", text)
            self.assertIn("ValueError: нет звука", text)
            self.assertIn("audio/cascade/turn-000001.wav", text)
            summary = paths["summary"].read_text(encoding="utf-8")
            self.assertNotIn("[Info]", summary)
            self.assertNotIn("\x1b", summary)
            self.assertTrue((out / "audio" / "cascade" / "dialogue.md").is_file())
            self.assertTrue((wav.with_suffix(".txt")).is_file())
            state, failure = run_outcome(rows)
            self.assertEqual(state, "ok")
            broken = [
                Row("cpu-i5", "haru-q4", "01", "ok", 1.0, "", "Маша", "", "", ""),
                Row("cpu-i5", "haru-q4", "06", "error", None, "", "", "", "numbers that are not finite", ""),
            ]
            state, failure = run_outcome(broken)
            self.assertEqual(state, "partial")
            self.assertIn("haru-q4", failure)
            self.assertEqual(exit_code(broken, False), 1)

    def test_ensure_servers_starts_a_pending_stack_once(self) -> None:
        calls: list[tuple] = []
        stack = Stack()
        stack.pending = ("board", None, None, None, [])
        previous = cpu_prepare._ACTIVE_STACK
        original = cpu_prepare._launch_servers
        cpu_prepare._ACTIVE_STACK = stack
        cpu_prepare._launch_servers = lambda *args: calls.append(args)
        try:
            ensure_servers()
            ensure_servers()
        finally:
            cpu_prepare._launch_servers = original
            cpu_prepare._ACTIVE_STACK = previous
        self.assertEqual(len(calls), 1)
        self.assertIsNone(stack.pending)

    def test_qwen_download_resumes_from_the_part_file(self) -> None:
        payload = b"0123456789abcdef"

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                return

            def do_GET(self) -> None:
                header = self.headers.get("Range")
                if header:
                    start = int(header.split("=", 1)[1].split("-", 1)[0])
                    body = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                else:
                    body = payload[:4]
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server_http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server_http.serve_forever, daemon=True)
        thread.start()
        host, port = server_http.server_address

        def stop() -> None:
            server_http.shutdown()
            thread.join(timeout=2)
            server_http.server_close()

        self.addCleanup(stop)
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "Qwen3-4B-Q4_K_M.gguf.part"
            _download_until(
                f"http://{host}:{port}/model",
                part,
                len(payload),
                time.monotonic() + 10,
            )
            self.assertEqual(part.read_bytes(), payload)

    def test_servers_claim_ports_at_launch(self) -> None:
        stack = Stack()
        notes: list[str] = []
        previous = os.environ.get("BENCH_PAGE_URL")

        def claim(names: tuple[str, ...]) -> dict[str, int]:
            return {"speech": 11, "llama": 22, "page": 33}

        class Board:
            def update(self, *args: object) -> None:
                return

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(cpu_prepare, "LOG_DIR", Path(tmp)), \
                patch.object(cpu_prepare, "_available_ports", claim), \
                patch.object(cpu_prepare, "_start_llama", lambda *args: None), \
                patch.object(cpu_prepare, "_start_speech", lambda *args: None), \
                patch.object(cpu_prepare, "_start_page", lambda *args: None):
            cpu_prepare._launch_servers(Board(), stack, Path("speech"), Path("llama"), None, notes)
        self.assertEqual(stack.endpoints["page"], "http://127.0.0.1:33")
        self.assertEqual(os.environ.get("BENCH_PAGE_URL"), "http://127.0.0.1:33")
        if previous is None:
            os.environ.pop("BENCH_PAGE_URL", None)
        else:
            os.environ["BENCH_PAGE_URL"] = previous


if __name__ == "__main__":
    unittest.main()

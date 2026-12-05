"""Run three frontier speech-to-speech models and one cascade on Modal."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from bench.characters import system_file
from bench.modal_frontier_client import MODEL_CELLS, execute
from bench.modal_shared import app
from bench.modal_cascade import run_remote as cascade
from bench.modal_haru122 import run_remote as haru
from bench.modal_qwen3_omni import run_remote as qwen3_omni
from bench.modal_sophon import run_remote as sophon

REMOTE_FUNCTIONS = {
    "haru-122b-nvfp4": haru,
    "qwen3-omni-30b-a3b": qwen3_omni,
    "sophon-realtime-4b-flash": sophon,
    "cascade-gigaam-rnnt-qwen4b-qwen-voice": cascade,
}


@app.local_entrypoint()
def main(
    models: str = "all",
    turns: str = "out/bench/sources/kseniya",
    card: str = "app/bench/demo-card.json",
    out: str = "out/bench/runs",
    asr_executable: str = "",
) -> None:
    """Run selected cells serially and save results in the local benchmark tree."""
    chosen = models.strip()
    if chosen != "all":
        wanted = {part.strip() for part in chosen.split(",") if part.strip()}
        known = {spec["id"] for spec in MODEL_CELLS}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Unknown model cell(s): {', '.join(sorted(unknown))}")
        chosen = ",".join(spec["id"] for spec in MODEL_CELLS if spec["id"] in wanted)
    execute(
        models=chosen,
        turns_path=turns,
        card_path=card,
        out_root=out,
        remote_functions=REMOTE_FUNCTIONS,
        system_path=str(system_file("ded-moroz")),
        asr_executable=asr_executable,
    )

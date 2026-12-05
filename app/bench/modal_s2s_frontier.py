"""Run the three frontier speech-to-speech models on Modal."""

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
from bench.modal_haru122 import run_remote as haru
from bench.modal_qwen3_omni import run_remote as qwen3_omni
from bench.modal_sophon import run_remote as sophon

S2S_IDS = (
    "haru-122b-nvfp4",
    "qwen3-omni-30b-a3b",
    "sophon-realtime-4b-flash",
)
REMOTE_FUNCTIONS = {
    S2S_IDS[0]: haru,
    S2S_IDS[1]: qwen3_omni,
    S2S_IDS[2]: sophon,
}


@app.local_entrypoint()
def main(
    models: str = "all",
    turns: str = "out/bench/sources/kseniya",
    card: str = "app/bench/demo-card.json",
    out: str = "out/bench/runs",
    asr_executable: str = "",
) -> None:
    """Run selected speech-to-speech cells serially and save local results."""
    if models == "all":
        chosen = ",".join(S2S_IDS)
    else:
        wanted = {part.strip() for part in models.split(",") if part.strip()}
        known = set(S2S_IDS)
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Unknown speech-to-speech cell(s): {', '.join(sorted(unknown))}")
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

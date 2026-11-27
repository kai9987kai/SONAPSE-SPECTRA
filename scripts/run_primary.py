"""Preregistered 5-seed primary experiment campaign (`python scripts/run_primary.py`)."""
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_spectra.experiments.runner import ExperimentRunner

if __name__ == "__main__":
    offline = "--offline" in sys.argv
    runner = ExperimentRunner(ROOT, force_offline=offline)
    res = runner.run_primary(resume="--no-resume" not in sys.argv)
    print(json.dumps({
        "status": "completed",
        "total_seed_runs": res["total_seed_runs"],
        "wall_sec": res["total_campaign_wall_sec"],
        "max_heap_mb": res["max_observed_heap_mb"],
        "candidate_breakthroughs": res["candidate_breakthroughs_for_expert_review"],
    }, indent=2))

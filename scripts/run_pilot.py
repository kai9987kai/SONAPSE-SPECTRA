"""Bounded 2-seed pilot study + AI supervision event-batch export (`python scripts/run_pilot.py`)."""
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_spectra.experiments.runner import ExperimentRunner

if __name__ == "__main__":
    offline = "--offline" in sys.argv
    runner = ExperimentRunner(ROOT, force_offline=offline)
    res = runner.run_pilot(resume="--no-resume" not in sys.argv)
    print(json.dumps(res, indent=2))

"""Standalone offline smoke-test command (`python scripts/run_smoke.py`)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_spectra.experiments.runner import ExperimentRunner
import json

if __name__ == "__main__":
    runner = ExperimentRunner(ROOT, force_offline=True)
    res = runner.run_smoke()
    print(json.dumps(res, indent=2))

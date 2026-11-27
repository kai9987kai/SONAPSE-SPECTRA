"""Resume an interrupted pilot or primary experiment campaign (`python scripts/run_resume.py`)."""
from pathlib import Path
import argparse
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sonapse_spectra.experiments.runner import ExperimentRunner

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Resume SONAPSE-SPECTRA runs from JSONL journal")
    p.add_argument("--mode", choices=["pilot", "primary"], default="primary")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    runner = ExperimentRunner(ROOT, force_offline=args.offline)
    out = runner.run_pilot(resume=True) if args.mode == "pilot" else runner.run_primary(resume=True)
    print(json.dumps({"status": "resumed_ok", "mode": args.mode}, indent=2))

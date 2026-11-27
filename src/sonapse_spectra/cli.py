"""Command-Line Interface for SONAPSE-SPECTRA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sonapse_spectra.experiments.runner import ExperimentRunner


def main() -> None:
    parser = argparse.ArgumentParser(prog="sonapse-spectra", description="SONAPSE-SPECTRA Research Laboratory CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke", help="Run fast offline deterministic smoke test")
    p_smoke.add_argument("--root", type=Path, default=Path("."))

    p_pilot = sub.add_parser("pilot", help="Run 2-seed pilot study and export high-value AI review batch")
    p_pilot.add_argument("--root", type=Path, default=Path("."))
    p_pilot.add_argument("--offline", action="store_true")
    p_pilot.add_argument("--no-resume", action="store_true")

    p_sup = sub.add_parser("apply-review", help="Validate & apply reviewed AI supervision JSON batch with rollback guard")
    p_sup.add_argument("--root", type=Path, default=Path("."))
    p_sup.add_argument("--batch", type=Path, required=True)

    p_prim = sub.add_parser("primary", help="Run preregistered 5-seed primary experiment matrix")
    p_prim.add_argument("--root", type=Path, default=Path("."))
    p_prim.add_argument("--offline", action="store_true")
    p_prim.add_argument("--no-resume", action="store_true")

    p_res = sub.add_parser("resume", help="Resume an interrupted pilot or primary campaign")
    p_res.add_argument("--root", type=Path, default=Path("."))
    p_res.add_argument("--mode", choices=["pilot", "primary"], default="primary")
    p_res.add_argument("--offline", action="store_true")

    args = parser.parse_args()

    if args.cmd == "smoke":
        runner = ExperimentRunner(args.root, force_offline=True)
        res = runner.run_smoke()
        print(json.dumps({"status": "ok", "mode": "smoke", "wall_sec": res["wall_sec"]}, indent=2))
    elif args.cmd == "pilot":
        runner = ExperimentRunner(args.root, force_offline=args.offline)
        res = runner.run_pilot(resume=not args.no_resume)
        print(json.dumps(res, indent=2))
    elif args.cmd == "apply-review":
        runner = ExperimentRunner(args.root)
        res = runner.execute_reviewed_supervision_and_transfer_check(args.batch)
        print(json.dumps(res, indent=2))
    elif args.cmd == "primary":
        runner = ExperimentRunner(args.root, force_offline=args.offline)
        res = runner.run_primary(resume=not args.no_resume)
        print(json.dumps({
            "status": "ok",
            "total_seed_runs": res["total_seed_runs"],
            "wall_sec": res["total_campaign_wall_sec"],
            "max_heap_mb": res["max_observed_heap_mb"],
            "candidate_breakthroughs": res["candidate_breakthroughs_for_expert_review"],
        }, indent=2))
    elif args.cmd == "resume":
        runner = ExperimentRunner(args.root, force_offline=args.offline)
        res = runner.run_pilot(resume=True) if args.mode == "pilot" else runner.run_primary(resume=True)
        print(json.dumps({"status": "resumed_and_completed", "mode": args.mode}, indent=2))


if __name__ == "__main__":
    main()

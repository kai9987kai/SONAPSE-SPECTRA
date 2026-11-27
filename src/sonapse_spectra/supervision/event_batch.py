"""Direct Antigravity AI Supervision & Event-Batch Review Interface.

Contract compliance:
1. Exports compact high-value event summaries (prioritized by uncertainty, protocol-selector
   disagreement, unexpected interference spikes, or candidate causal breakthroughs) — NEVER
   full weight arrays or multi-MB logs.
2. Strictly separates `automatic_judgement` (programmatic baseline heuristic) from
   `supervisor_decision` (`review_source == 'direct_antigravity_ai'`). Scripted heuristics
   are NEVER mislabelled as AI supervision!
3. Supports individual `accept`, `reject`, `relabel`, `bounded_edit`, `alternative_demo`,
   and executable validation with full checkpoint rollback if validation loss degrades!
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class SupervisionEvent:
    event_id: str
    checkpoint_id: str
    task_name: str
    step: int
    priority_score: float
    trigger_reason: str  # 'high_uncertainty' | 'protocol_disagreement' | 'interference_spike' | 'candidate_breakthrough'
    compact_observation: Dict[str, Any]
    model_prediction: List[float]
    automatic_judgement: Dict[str, Any]  # {'auto_rating': float, 'auto_action': str, 'rule_note': str}
    supervisor_decision: Optional[Dict[str, Any]] = None  # Populated ONLY by genuine AI review!
    applied_intervention: Optional[Dict[str, Any]] = None


class SupervisionBatchManager:
    """Manages bounded pilot event export, genuine AI review ingestion, executable validation & rollback."""

    def __init__(self, supervision_dir: Path, max_batch_events: int = 8) -> None:
        self.supervision_dir = Path(supervision_dir)
        self.supervision_dir.mkdir(parents=True, exist_ok=True)
        self.max_batch_events = min(16, max(1, int(max_batch_events)))
        self.journal_path = self.supervision_dir / "intervention_journal.jsonl"

    def export_high_value_batch(
        self,
        batch_id: str,
        candidates: List[SupervisionEvent],
    ) -> Path:
        """Select top-priority events within conservative usage budget and write compact JSON batch."""
        ranked = sorted(candidates, key=lambda e: e.priority_score, reverse=True)[: self.max_batch_events]
        out_path = self.supervision_dir / f"{batch_id}_pending.json"
        payload = {
            "batch_id": batch_id,
            "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "budget_max_events": self.max_batch_events,
            "selected_count": len(ranked),
            "total_candidates_screened": len(candidates),
            "note": "Automatic judgements are programmatic diagnostics ONLY; supervisor_decision is null until reviewed.",
            "events": [asdict(ev) for ev in ranked],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def apply_reviewed_batch_with_validation(
        self,
        reviewed_json_path: Path,
        apply_intervention_fn: Callable[[Dict[str, Any]], None],
        validate_fn: Callable[[], float],
        rollback_fn: Callable[[], None],
    ) -> Dict[str, Any]:
        """Validate and apply genuine AI-reviewed decisions; rollback automatically if validation degrades."""
        doc = json.loads(Path(reviewed_json_path).read_text(encoding="utf-8"))
        events = doc.get("events", [])
        pre_val_loss = float(validate_fn())

        applied_records = []
        genuinely_reviewed_count = 0

        for ev in events:
            dec = ev.get("supervisor_decision")
            if not dec or dec.get("review_source") != "direct_antigravity_ai":
                continue
            genuinely_reviewed_count += 1
            verdict = dec.get("verdict", "reject")
            bounded_edit = dec.get("bounded_edit", {})

            if verdict in ("accept", "bounded_edit", "relabel", "alternative_demo"):
                apply_intervention_fn({"event_id": ev["event_id"], "verdict": verdict, **bounded_edit})

            rec = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "event_id": ev["event_id"],
                "checkpoint_id": ev["checkpoint_id"],
                "auto_rating": ev["automatic_judgement"].get("auto_rating"),
                "ai_rating": dec.get("ai_rating"),
                "verdict": verdict,
                "rationale": dec.get("rationale", ""),
                "bounded_edit": bounded_edit,
                "genuinely_reviewed_by_ai": True,
            }
            applied_records.append(rec)

        post_val_loss = float(validate_fn())
        rolled_back = False
        if post_val_loss > pre_val_loss + 1e-5:
            # Executable validation overrides authority alone: rollback model + optimizer + plasticity!
            rollback_fn()
            rolled_back = True
            final_val_loss = float(validate_fn())
        else:
            final_val_loss = post_val_loss

        summary = {
            "batch_id": doc.get("batch_id", "unknown"),
            "genuinely_reviewed_events": genuinely_reviewed_count,
            "pre_intervention_val_loss": round(pre_val_loss, 6),
            "post_intervention_val_loss": round(post_val_loss, 6),
            "final_val_loss": round(final_val_loss, 6),
            "rolled_back": rolled_back,
            "records": applied_records,
        }
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        return summary

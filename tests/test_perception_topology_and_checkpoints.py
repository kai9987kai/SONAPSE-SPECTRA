"""4D geometry, developmental topology, determinism, checkpoint rollback & AI review tests."""
from __future__ import annotations

import json
import numpy as np
from scipy import sparse as sp
import torch
import torch.nn as nn

from sonapse_spectra.core.runtime import (
    CheckpointManager,
    derive_split_seed,
    set_deterministic_seed,
    state_sha256,
)
from sonapse_spectra.experiments.runner import ExperimentRunner
from sonapse_spectra.perception.benchmark_4d import (
    make_polytope_4d,
    observe_4d_via_projection_and_slice,
    so4_rotation_matrix,
)
from sonapse_spectra.supervision.event_batch import SupervisionBatchManager, SupervisionEvent
from sonapse_spectra.topology.adaptive_causal import (
    CounterfactualPerturber,
    DevelopmentalTopologyManager,
)


def test_so4_orthogonality_and_4d_projection_no_w_leakage():
    verts_t, edges_t = make_polytope_4d("tesseract")
    assert verts_t.shape == (16, 4)
    assert len(edges_t) == 32

    verts_24, edges_24 = make_polytope_4d("cell24")
    assert verts_24.shape == (24, 4)
    assert len(edges_24) == 96

    angles = np.array([0.4, -0.7, 1.1, 0.2, -0.9, 0.6], dtype=np.float32)
    R = so4_rotation_matrix(angles)
    assert np.allclose(R.T @ R, np.eye(4), atol=1e-5)
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-5

    obs_vec, aux = observe_4d_via_projection_and_slice(verts_t @ R.T, slice_w0=0.2)
    # 16*3(proj3d) + 16(vis) + 16(slice) + 3(mean_slice) = 83; raw w is NOT in obs_vec
    assert obs_vec.shape == (83,)
    assert np.all(np.isfinite(obs_vec))
    assert aux["true_w"].shape == (16,)


def test_developmental_topology_preserves_anatomical_edges_and_motifs():
    W = np.zeros((12, 12), dtype=np.float32)
    # Add 3-node feedforward motif 0 -> 1, 1 -> 2, 0 -> 2
    W[0, 1] = 0.8
    W[1, 2] = 0.8
    W[0, 2] = 0.6
    for i in range(3, 12):
        W[i, (i + 1) % 12] = 0.5
    anat_csr = sp.csr_matrix(W)

    mgr = DevelopmentalTopologyManager(anat_csr, max_overlay_edges=4, seed=42)
    acts = np.random.default_rng(1).standard_normal((16, 12)).astype(np.float32)
    errs = np.random.default_rng(2).standard_normal((16, 12)).astype(np.float32)

    mgr.step_development("causal_rewire", acts, errs, lambda m: float(1.0 / (1.0 + m.nnz * 0.05)))
    # Anatomical reference CSR must remain 100% untouched!
    assert (mgr.anatomical_csr != anat_csr).nnz == 0
    stab = mgr.validate_delay_and_spectral_stability()
    assert stab["is_stable"] is True

    blocked_csr, removed = CounterfactualPerturber.block_motifs_csr(anat_csr, max_motifs=4)
    assert removed >= 2
    assert (anat_csr != sp.csr_matrix(W)).nnz == 0  # Original untouched


def test_determinism_split_isolation_and_full_checkpoint_rollback(tmp_path):
    assert derive_split_seed(101, "train") != derive_split_seed(101, "val")
    assert derive_split_seed(101, "val") != derive_split_seed(101, "test")

    set_deterministic_seed(123)
    m1 = nn.Linear(8, 4)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-2)
    x = torch.randn(5, 8)
    loss = (m1(x) ** 2).mean()
    loss.backward()
    opt1.step()

    ckpt_mgr = CheckpointManager(tmp_path / "ckpts")
    rec = ckpt_mgr.save("step1", m1, opt1, plasticity_state={"overlay_edges": [{"src": 1, "dst": 3}]}, seed=123, step=1)
    saved_digest = state_sha256(m1.state_dict())

    # Corrupt/mutate weights & optimizer state, then verify exact rollback!
    for _ in range(3):
        opt1.zero_grad()
        ((m1(x) - 5.0) ** 2).mean().backward()
        opt1.step()
    assert state_sha256(m1.state_dict()) != saved_digest

    restored_payload = ckpt_mgr.load_and_rollback("step1", m1, opt1, restore_rng=True)
    assert state_sha256(m1.state_dict()) == saved_digest
    assert restored_payload["plasticity_state"]["overlay_edges"][0]["dst"] == 3
    assert len(rec.sha256) == 64


def test_ai_supervision_rollback_when_validation_degrades(tmp_path):
    sup = SupervisionBatchManager(tmp_path / "sup", max_batch_events=4)
    ev = SupervisionEvent(
        event_id="ev_01",
        checkpoint_id="ckpt_01",
        task_name="T1",
        step=5,
        priority_score=0.9,
        trigger_reason="high_uncertainty",
        compact_observation={"mse": 0.3},
        model_prediction=[0.1, 0.2],
        automatic_judgement={"auto_rating": 0.7, "auto_action": "keep_current", "rule_note": "auto"},
    )
    pending_p = sup.export_high_value_batch("b1", [ev])
    doc = json.loads(pending_p.read_text(encoding="utf-8"))
    doc["events"][0]["supervisor_decision"] = {
        "review_source": "direct_antigravity_ai",
        "ai_rating": 0.4,
        "verdict": "bounded_edit",
        "rationale": "Test harmful edit to trigger automatic executable validation rollback.",
        "bounded_edit": {"delta": 1.0},
    }
    rev_p = tmp_path / "sup" / "b1_reviewed.json"
    rev_p.write_text(json.dumps(doc), encoding="utf-8")

    state = {"val_loss": 0.20}
    res = sup.apply_reviewed_batch_with_validation(
        rev_p,
        apply_intervention_fn=lambda _: state.update({"val_loss": 0.35}),
        validate_fn=lambda: state["val_loss"],
        rollback_fn=lambda: state.update({"val_loss": 0.20}),
    )
    assert res["rolled_back"] is True
    assert res["final_val_loss"] == 0.20


def test_end_to_end_offline_smoke_runner(tmp_path):
    runner = ExperimentRunner(tmp_path / "smoke_lab", force_offline=True)
    res = runner.run_smoke()
    assert res["offline_verified"] is True
    assert len(res["results"]) == 6

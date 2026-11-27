"""Reproducible Scientific Plotting Script (`python scripts/generate_figures.py`).

Generates publication-grade figures strictly from measured experimental outputs in:
- `results/primary_summary.json`
- `results/telemetry/live_traces.json`
- `results/supervision/ai_supervision_evaluation.json`
Never substitutes synthetic or illustrative curves for actual experimental measurements.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def generate_all_figures() -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "primary_summary.json"
    traces_path = RESULTS_DIR / "telemetry" / "live_traces.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}; run primary experiments first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    agg = summary["aggregates"]
    traces = json.loads(traces_path.read_text(encoding="utf-8")) if traces_path.exists() else {}

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.28,
    })

    saved: list[str] = []

    # ------------------------------------------------------------------
    # Figure 1: T1 Signal-Source Separation Across Regimes & Pareto Wire Cost
    # ------------------------------------------------------------------
    arms = [
        "C1_scalar_only",
        "C2_matched_vector",
        "C3_phase_spectral",
        "C4_temporal_pattern",
        "C5_adaptive_mixer",
        "C6_learned_routing",
        "C7_structural_adaptive",
    ]
    short_labels = ["C1 Scalar", "C2 Vector", "C3 Phase/Spec", "C4 Temporal", "C5 Mixer", "C6 Routing", "C7 Struct"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(arms))
    width = 0.26
    for idx, (reg, r_label, col) in enumerate([
        ("R1_matched_bandwidth", "R1 Matched Bandwidth", "#2563eb"),
        ("R2_matched_compute", "R2 Matched Compute", "#059669"),
        ("R3_unrestricted", "R3 Unrestricted", "#d97706"),
    ]):
        means = [agg[f"T1::{reg}::{a}"]["test_mse_mean"] for a in arms]
        sds = [agg[f"T1::{reg}::{a}"]["test_mse_sd"] for a in arms]
        axes[0].bar(x + (idx - 1) * width, means, width, yerr=sds, capsize=2.5, label=r_label, color=col, alpha=0.88)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, rotation=24, ha="right")
    axes[0].set_ylabel("Sealed Held-Out Test MSE (Lower = Better)")
    axes[0].set_title("T1 Multi-Graft Signal Separation (n=5 Seeds ± SD)")
    axes[0].legend(frameon=True, fontsize=8.5)

    # Panel B: Pareto Frontier (Effective Bits/Step vs Test MSE in R2 Matched Compute)
    for a, lbl in zip(arms, short_labels):
        rec = agg[f"T1::R2_matched_compute::{a}"]
        bx = rec["bits_per_step_mean"]
        my = rec["test_mse_mean"]
        sy = rec["test_mse_sd"]
        axes[1].errorbar(bx, my, yerr=sy, fmt="o", markersize=7.5, capsize=3, label=lbl)
        offset = (-56, -12) if a == "C7_structural_adaptive" else (5, 4)
        axes[1].annotate(lbl, (bx, my), xytext=offset, textcoords="offset points", fontsize=8)

    axes[1].set_xlabel("Effective Payload Bits / Step")
    axes[1].set_ylabel("Sealed Test MSE (R2 Matched Compute)")
    axes[1].set_title("Communication Efficiency Frontier (Bits/Step vs Error)")
    fig.tight_layout()
    p1 = FIG_DIR / "fig1_signal_separation_regimes.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # ------------------------------------------------------------------
    # Figure 2: T2 Full Larval Drosophila Connectome (N=3,013, E=111,243)
    # ------------------------------------------------------------------
    t2_arms = [
        ("C1_scalar_only", "Bio Scalar"),
        ("C2_matched_vector", "Bio Vector"),
        ("bio_undirected_laplacian", "Bio Undir L_sym\n(Upstream Ctrl)"),
        ("bio_rewired_phase_spectral", "Maslov-Sneppen\nRewired Null"),
        ("C3_phase_spectral", "Bio Magnetic\nSigned L_mag"),
        ("C5_adaptive_mixer", "Bio Adaptive\nMixer"),
        ("C6_learned_routing", "Bio Learned\nRouting"),
        ("ctrl_gru", "Conventional\nGRU"),
        ("ctrl_mpnn", "Conventional\nMPNN"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    t2_means = [agg[f"T2::{k}"]["test_mse_mean"] for k, _ in t2_arms]
    t2_sds = [agg[f"T2::{k}"]["test_mse_sd"] for k, _ in t2_arms]
    colors = ["#64748b", "#3b82f6", "#ef4444", "#f59e0b", "#10b981", "#0d9488", "#6366f1", "#8b5cf6", "#ec4899"]
    bars = ax.bar(np.arange(len(t2_arms)), t2_means, yerr=t2_sds, capsize=3.5, color=colors, alpha=0.9)
    ax.set_xticks(np.arange(len(t2_arms)))
    ax.set_xticklabels([lbl for _, lbl in t2_arms], rotation=18, ha="right")
    ax.set_ylabel("Sensorimotor Integration Test MSE (n=5 ± SD)")
    ax.set_title("T2 Verified Full Larval Drosophila Connectome (N=3,013, E=111,243) vs Controls")
    for b, v in zip(bars, t2_means):
        ax.text(b.get_x() + b.get_width() / 2.0, v + max(t2_sds) * 0.15, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    p2 = FIG_DIR / "fig2_larva_connectome_comparison.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # ------------------------------------------------------------------
    # Figure 3: T3A (3D+Time) & T3B (R^4 Four Spatial Coordinates) Perception
    # ------------------------------------------------------------------
    t3_configs = [
        ("flat", "C1_scalar_only", "Flat Scalar"),
        ("flat", "C2_matched_vector", "Flat Vector"),
        ("compartmented", "C2_matched_vector", "Comp. Vector"),
        ("compartmented", "C3_phase_spectral", "Comp. Phase/Spec"),
        ("compartmented", "C4_temporal_pattern", "Comp. Temporal"),
        ("flat", "C5_adaptive_mixer", "Flat Mixer"),
        ("compartmented", "C5_adaptive_mixer", "Comp. Mixer"),
        ("compartmented", "C6_learned_routing", "Comp. Routing"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    idx_arr = np.arange(len(t3_configs))
    for ax_i, (task_key, title) in enumerate([
        ("T3A_3d_time", "Sense A: 3D+Time Occluded Motion & Ordering"),
        ("T3B_4d_spatial", "Sense B: R^4 Spatial Slice/Projection & Bypass"),
    ]):
        m_vals = [agg[f"{task_key}::{rep}::{arm}"]["test_mse_mean"] for rep, arm, _ in t3_configs]
        s_vals = [agg[f"{task_key}::{rep}::{arm}"]["test_mse_sd"] for rep, arm, _ in t3_configs]
        c_bars = ["#94a3b8" if rep == "flat" else "#0ea5e9" for rep, _, _ in t3_configs]
        axes[ax_i].bar(idx_arr, m_vals, yerr=s_vals, capsize=3, color=c_bars, alpha=0.9)
        axes[ax_i].set_xticks(idx_arr)
        axes[ax_i].set_xticklabels([lbl for _, _, lbl in t3_configs], rotation=25, ha="right")
        axes[ax_i].set_ylabel("Sealed Test MSE (n=5 ± SD)")
        axes[ax_i].set_title(title)
    fig.tight_layout()
    p3 = FIG_DIR / "fig3_4d_perception_senses.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # ------------------------------------------------------------------
    # Figure 4: T4 Developmental Rewiring + Counterfactuals & T5 Real PDB Proteins / 3D Meshes
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))

    # Panel A: T4 Rewiring & Counterfactual Perturbations
    t4_modes = ["fixed_topology", "random_rewire", "causal_rewire", "learned_protocol_overlay"]
    t4_lbls = ["Fixed", "Random", "Causal", "Causal+Proto"]
    clean_m = [agg[f"T4::{m}"]["test_mse_mean"] for m in t4_modes]
    phase_m = [agg[f"T4::{m}"]["cf_alter_phase_mse_mean"] for m in t4_modes]
    motif_m = [agg[f"T4::{m}"]["cf_block_motif_mse_mean"] for m in t4_modes]
    xx = np.arange(len(t4_modes))
    axes[0].bar(xx - 0.25, clean_m, 0.24, label="Intact Test", color="#10b981")
    axes[0].bar(xx, phase_m, 0.24, label="CF: Alter Phase", color="#f59e0b")
    axes[0].bar(xx + 0.25, motif_m, 0.24, label="CF: Block Motif", color="#ef4444")
    axes[0].set_xticks(xx)
    axes[0].set_xticklabels(t4_lbls)
    axes[0].set_ylabel("MSE")
    axes[0].set_title("T4 Topology & Counterfactual Replay")
    axes[0].legend(fontsize=7.5)

    # Panel B: T5A Real Held-Out CC0 PDB Proteins (1TEN, 1A2P) Dihedral Circular MAE
    t5_arms = ["C1_scalar_only", "C2_matched_vector", "ctrl_undirected_laplacian", "C3_phase_spectral", "C5_adaptive_mixer"]
    t5_lbls = ["Scalar", "Vector", "Undir L_sym", "Mag L_mag", "Mixer"]
    p_m = [agg[f"T5::{a}"]["protein_test_dihedral_mae_rad_mean"] for a in t5_arms]
    p_s = [agg[f"T5::{a}"]["protein_test_dihedral_mae_rad_sd"] for a in t5_arms]
    axes[1].bar(np.arange(len(t5_arms)), p_m, yerr=p_s, capsize=3, color=["#64748b", "#3b82f6", "#ef4444", "#10b981", "#0d9488"])
    axes[1].set_xticks(np.arange(len(t5_arms)))
    axes[1].set_xticklabels(t5_lbls, rotation=20, ha="right")
    axes[1].set_ylabel("Circular Dihedral MAE (rad)")
    axes[1].set_title("T5A Held-Out PDB (1TEN, 1A2P)")

    # Panel C: T5B Held-Out 3D Manifold Surface Mesh Curvature RMSE
    m_m = [agg[f"T5::{a}"]["mesh_test_curvature_rmse_mean"] for a in t5_arms]
    m_s = [agg[f"T5::{a}"]["mesh_test_curvature_rmse_sd"] for a in t5_arms]
    axes[2].bar(np.arange(len(t5_arms)), m_m, yerr=m_s, capsize=3, color=["#64748b", "#3b82f6", "#ef4444", "#6366f1", "#0d9488"])
    axes[2].set_xticks(np.arange(len(t5_arms)))
    axes[2].set_xticklabels(t5_lbls, rotation=20, ha="right")
    axes[2].set_ylabel("Mean Curvature RMSE")
    axes[2].set_title("T5B Held-Out 3D Surface Meshes")

    fig.tight_layout()
    p4 = FIG_DIR / "fig4_topology_counterfactuals_and_nontoy.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))

    # ------------------------------------------------------------------
    # Figure 5: Real Oscilloscope/FFT Spectrum, Protocol Timeline & 4D Slice Projection
    # ------------------------------------------------------------------
    if traces and "arms" in traces and "C6_learned_routing" in traces["arms"]:
        tr_c6 = traces["arms"]["C6_learned_routing"]
        tr_c5 = traces["arms"].get("C5_adaptive_mixer", tr_c6)
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))

        # Panel A: Oscilloscope & Source Recovery
        gt = np.array(tr_c5["ground_truth_sources"]).reshape(4, 3)
        pr = np.array(tr_c5["predicted_sources"]).reshape(4, 3)
        t_steps = np.arange(4)
        for s_i, col in enumerate(["#2563eb", "#059669", "#dc2626"]):
            axes[0].plot(t_steps, gt[:, s_i], "-o", color=col, label=f"True S{s_i+1}")
            axes[0].plot(t_steps, pr[:, s_i], "--x", color=col, alpha=0.85, label=f"Pred S{s_i+1}")
        axes[0].set_xlabel("Decoding Step Window")
        axes[0].set_ylabel("Signal Amplitude")
        axes[0].set_title("Recovered vs Ground-Truth Multi-Graft Sources")
        axes[0].legend(ncol=2, fontsize=7)

        # Panel B: Learned Protocol-Selection Timeline
        ptl = tr_c6.get("protocol_timeline", [])
        if ptl:
            ep_x = [row["epoch"] for row in ptl]
            p_mat = np.array([row["probs"] for row in ptl])
            p_names = ["Scalar", "Temporal", "Phase/Spec", "Vector", "Hybrid"]
            for j, nm in enumerate(p_names):
                axes[1].plot(ep_x, p_mat[:, j], linewidth=1.8, label=nm)
            axes[1].set_xlabel("Training Epoch")
            axes[1].set_ylabel("Selection Probability")
            axes[1].set_title("C6 Learned Protocol Allocation Timeline")
            axes[1].legend(fontsize=7.5)

        # Panel C: 4D Tesseract Perspective Projection (x_p, y_p) Colored by Hidden Spatial Coordinate w
        exp4 = traces.get("explorer_4d", {})
        if exp4 and exp4.get("frames"):
            fr = exp4["frames"][6]
            pts = np.array(fr["proj3d"])
            w_true = np.array(fr["true_w"])
            for u, v in exp4["edges"]:
                axes[2].plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]], color="#94a3b8", linewidth=0.9, alpha=0.7)
            sc = axes[2].scatter(pts[:, 0], pts[:, 1], c=w_true, cmap="coolwarm", s=55, zorder=4, edgecolors="k", linewidths=0.5)
            plt.colorbar(sc, ax=axes[2], label="Hidden 4th Spatial Coord w")
            axes[2].set_xlabel("Projected x / (3.2 - w)")
            axes[2].set_ylabel("Projected y / (3.2 - w)")
            axes[2].set_title(f"R^4 Tesseract Projection (Slice w0={fr['slice_w0']})")

        fig.tight_layout()
        p5 = FIG_DIR / "fig5_live_oscilloscope_spectrum_4d_slice.png"
        fig.savefig(p5)
        plt.close(fig)
        saved.append(str(p5))

    return saved


if __name__ == "__main__":
    paths = generate_all_figures()
    print(json.dumps({"generated_figures": paths}, indent=2))

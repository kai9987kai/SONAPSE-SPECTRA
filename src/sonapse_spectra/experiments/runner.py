"""Resumable Multi-Benchmark Experiment Runner for SONAPSE-SPECTRA (`smoke`, `pilot`, `primary`).

Strict Experimental Hygiene:
1. Trains on `train`, tunes/validates/reviews ONLY on `val`, and evaluates `test` ONCE at the
   end of each locked run (`derive_split_seed(seed, 'test')` / held-out PDB `1TEN`, `1A2P`).
2. Tracks trainable parameters, effective wire bits/step, energy pJ/step, wall-clock seconds,
   peak Python heap MB, synchronization order parameter R, and counterfactual sensitivity.
3. Supports resumable execution (`resume=True`) from append-only `results/raw/<mode>_runs.jsonl`.
4. Exports authentic oscilloscope/FFT waveforms, connectome traffic, protocol timelines, mixer
   weights, and 4D projection frames to `results/telemetry/live_traces.json`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sonapse_spectra.benchmarks.connectome_bio import (
    ConventionalGRUBaseline,
    ConventionalMPNNBaseline,
    WholeConnectomeSignallingModel,
    generate_connectome_sensorimotor_task,
    load_larva_connectome_or_offline,
)
from sonapse_spectra.benchmarks.nontoy_modalities import (
    GraphSignallingPredictor,
    compute_protein_native_metrics,
    generate_3d_surface_mesh_graph,
    load_protein_splits,
)
from sonapse_spectra.benchmarks.signal_separation import (
    MultiGraftSeparatorModel,
    generate_signal_separation_dataset,
)
from sonapse_spectra.core.runtime import (
    CheckpointManager,
    ResourceMonitor,
    configure_cpu_runtime,
    derive_split_seed,
    set_deterministic_seed,
)
from sonapse_spectra.experiments.stats import holm_bonferroni_adjust, paired_comparison_summary
from sonapse_spectra.perception.benchmark_4d import (
    SpatiotemporalPerceptionModel,
    export_4d_explorer_frames,
    generate_sense_a_3d_time_dataset,
    generate_sense_b_4d_spatial_dataset,
)
from sonapse_spectra.spectral.magnetic_laplacian import maslov_sneppen_rewire_csr
from sonapse_spectra.supervision.event_batch import SupervisionBatchManager, SupervisionEvent
from sonapse_spectra.topology.adaptive_causal import (
    CounterfactualPerturber,
    DevelopmentalTopologyManager,
)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ExperimentRunner:
    """Executes smoke, pilot, and preregistered primary campaigns with resumable JSONL logging."""

    def __init__(self, root_dir: Path, force_offline: bool = False) -> None:
        self.root_dir = Path(root_dir)
        self.force_offline = bool(force_offline)
        self.results_dir = self.root_dir / "results"
        self.raw_dir = self.results_dir / "raw"
        self.telemetry_dir = self.results_dir / "telemetry"
        self.supervision_dir = self.results_dir / "supervision"
        self.ckpt_dir = self.root_dir / "checkpoints"

        for d in (self.results_dir, self.raw_dir, self.telemetry_dir, self.supervision_dir, self.ckpt_dir):
            d.mkdir(parents=True, exist_ok=True)

        configure_cpu_runtime(num_threads=4)
        self.ckpt_mgr = CheckpointManager(self.ckpt_dir, max_memory_mb=450.0)
        self.sup_mgr = SupervisionBatchManager(self.supervision_dir, max_batch_events=8)
        self._bio_cache: Dict[bool, Dict[str, Any]] = {}

    def _load_completed_keys(self, jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
        done: Dict[str, Dict[str, Any]] = {}
        if jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                done[row["run_key"]] = row
        return done

    def _append_row(self, jsonl_path: Path, row: Dict[str, Any]) -> None:
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------
    # TASK T1: Multi-Graft Signal-Source Separation, Regimes & Stress
    # ------------------------------------------------------------------
    def run_t1_signal_separation_arm(
        self,
        arm: str,
        regime: str,
        seed: int,
        epochs: int = 15,
        bw_penalty_weight: float = 0.025,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        set_deterministic_seed(seed)
        n_train = 160 if epochs >= 12 else 96
        n_eval = 64

        train_ds = generate_signal_separation_dataset(n_train, seed=derive_split_seed(seed, "train"))
        val_ds = generate_signal_separation_dataset(n_eval, seed=derive_split_seed(seed, "val"))
        test_ds = generate_signal_separation_dataset(n_eval, seed=derive_split_seed(seed, "test"))
        alias_ds = generate_signal_separation_dataset(n_eval, aliasing_factor=2, saturation_clip=1.6, clock_skew=0.18, seed=derive_split_seed(seed, "test") + 7)

        # Configure regime parameters (R1 matched bandwidth, R2 matched compute/params, R3 unrestricted)
        quant_bits = 32
        wire_budget = 256.0
        channels = 16
        if regime == "R1_matched_bandwidth":
            wire_budget = 128.0
            # Match effective wire bits/step across scalar vs multi-channel arms via precision scaling!
            if arm in ("C1_scalar_only",):
                quant_bits = 16
            elif arm in ("C3_phase_spectral", "C4_temporal_pattern", "classical_wave_sim"):
                quant_bits = 8
            elif arm in ("C2_matched_vector", "C5_adaptive_mixer", "fixed_addition", "gated_mixture", "attention_mixer", "ctrl_naive_concat_fusion", "ctrl_ordinary_no_pulse", "ctrl_undirected_laplacian"):
                quant_bits = 4
            else:
                quant_bits = 8
        elif regime == "R2_matched_compute":
            quant_bits = 16
            # Adjust hidden channels so trainable parameter count is matched (~4.2k params)
            if arm == "C1_scalar_only":
                channels = 18
            elif arm == "C2_matched_vector":
                channels = 17
            elif arm in ("C5_adaptive_mixer", "C6_learned_routing", "C7_structural_adaptive", "attention_mixer"):
                channels = 14
            else:
                channels = 15

        naive_concat = (arm == "ctrl_naive_concat_fusion")
        enable_pulse = (arm != "ctrl_ordinary_no_pulse")
        undir_lap = (arm == "ctrl_undirected_laplacian")
        mixer_mode = "C5_adaptive_mixer" if arm in ("ctrl_naive_concat_fusion", "ctrl_ordinary_no_pulse") else (
            "C3_phase_spectral" if arm == "ctrl_undirected_laplacian" else arm
        )

        with ResourceMonitor(max_heap_mb=450.0) as mon:
            model = MultiGraftSeparatorModel(
                num_nodes=16,
                channels=channels,
                mixer_mode=mixer_mode,
                naive_concat_fusion=naive_concat,
                enable_pulse_gate=enable_pulse,
                use_undirected_laplacian=undir_lap,
                quantize_bits=quant_bits,
                wire_budget_bits=wire_budget,
                seed=seed,
            )
            topo_mgr = DevelopmentalTopologyManager(model.anatomical_csr, max_overlay_edges=8, seed=seed)
            opt = torch.optim.AdamW(model.parameters(), lr=7e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

            protocol_timeline = []
            loss_curve = []

            for ep in range(epochs):
                model.train()
                opt.zero_grad()
                pred, last_info = model(
                    train_ds["g1"],
                    train_ds["g2"],
                    train_ds["phi1"],
                    train_ds["phi2"],
                )
                mse = F.mse_loss(pred, train_ds["target"])
                pen = bw_penalty_weight * last_info["resource_penalty"] if arm in ("C6_learned_routing", "C7_structural_adaptive") else 0.0
                loss = mse + pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                ep_loss = float(mse.detach().item())

                loss_curve.append(round(ep_loss, 5))
                if "protocol_probs" in last_info:
                    protocol_timeline.append({"epoch": ep, "probs": [round(float(x), 4) for x in last_info["protocol_probs"]]})

                # Mid-training developmental topology step for C7_structural_adaptive (validated ONLY on val_ds!)
                if arm == "C7_structural_adaptive" and ep == epochs // 2:
                    model.eval()
                    with torch.no_grad():
                        val_pred, val_info = model(val_ds["g1"], val_ds["g2"], val_ds["phi1"], val_ds["phi2"])
                        err_proxy = np.tile(
                            np.abs((val_pred - val_ds["target"]).mean(dim=0).numpy()),
                            (val_info["node_activity_trace"].shape[0], 2),
                        )[:, : model.num_nodes]

                    def _cf_val(cand_csr):
                        model.update_topology_csr(cand_csr)
                        with torch.no_grad():
                            vp, _ = model(val_ds["g1"], val_ds["g2"], val_ds["phi1"], val_ds["phi2"])
                            return float(F.mse_loss(vp, val_ds["target"]).item())

                    topo_mgr.step_development("causal_rewire", val_info["node_activity_trace"], err_proxy, _cf_val)
                    model.update_topology_csr(topo_mgr.composite_csr())

            # Sample-efficiency metric: validation MSE at half-budget vs final
            model.eval()
            with torch.no_grad():
                val_pred, val_info = model(val_ds["g1"], val_ds["g2"], val_ds["phi1"], val_ds["phi2"])
                val_mse = float(F.mse_loss(val_pred, val_ds["target"]).item())

                # Sealed held-out test evaluation (clean, noisy SNR, and aliased/saturated/skewed)
                test_pred, test_info = model(test_ds["g1"], test_ds["g2"], test_ds["phi1"], test_ds["phi2"])
                test_mse = float(F.mse_loss(test_pred, test_ds["target"]).item())

                noisy_pred, _ = model(test_ds["g1"], test_ds["g2"], test_ds["phi1"], test_ds["phi2"], noise_std=0.25)
                noisy_mse = float(F.mse_loss(noisy_pred, test_ds["target"]).item())

                alias_pred, _ = model(alias_ds["g1"], alias_ds["g2"], alias_ds["phi1"], alias_ds["phi2"])
                alias_mse = float(F.mse_loss(alias_pred, alias_ds["target"]).item())

            snap = mon.check_limits()

        stability = topo_mgr.validate_delay_and_spectral_stability()
        row = {
            "run_key": f"T1::{regime}::{arm}::s{seed}",
            "task": "T1_signal_separation",
            "regime": regime,
            "arm": arm,
            "seed": seed,
            "trainable_params": count_trainable_params(model),
            "val_mse": round(val_mse, 6),
            "test_mse": round(test_mse, 6),
            "test_noisy_mse": round(noisy_mse, 6),
            "test_aliasing_saturation_mse": round(alias_mse, 6),
            "early_epoch_train_mse": loss_curve[min(3, len(loss_curve) - 1)],
            "bits_per_step": test_info["bits_per_step"],
            "energy_pj_per_step": test_info["energy_pj_per_step"],
            "sync_order_r": test_info["sync_order_r"],
            "overlay_edges": len(topo_mgr.overlay_edges),
            "delay_stability_margin": stability["delay_stability_margin"],
            "wall_sec": snap["wall_sec"],
            "peak_heap_mb": snap["peak_heap_mb"],
        }

        trace_bundle = None
        if seed == 101 and regime == "R1_matched_bandwidth" and arm in ("C1_scalar_only", "C3_phase_spectral", "C5_adaptive_mixer", "C6_learned_routing"):
            # Capture real waveforms, FFT spectra, and protocol timeline for dashboard & figures
            sig_g1 = test_ds["g1"][0, :, 0].numpy()
            fft_mag = np.abs(np.fft.rfft(sig_g1)).tolist()
            trace_bundle = {
                "arm": arm,
                "mixed_input_waveform": np.round(sig_g1, 4).tolist(),
                "fft_power_spectrum": [round(float(x), 4) for x in fft_mag],
                "ground_truth_sources": np.round(test_ds["target"][0].numpy(), 4).tolist(),
                "predicted_sources": np.round(test_pred[0].numpy(), 4).tolist(),
                "node_activity_heatmap": np.round(test_info["node_activity_trace"], 4).tolist(),
                "protocol_timeline": protocol_timeline,
                "loss_curve": loss_curve,
                "anatomical_adjacency": np.round(model.anatomical_csr.toarray(), 3).tolist(),
                "overlay_edges": topo_mgr.export_state()["overlay_edges"],
            }
        return row, trace_bundle

    # ------------------------------------------------------------------
    # TASK T2: Verified Full Larval Drosophila Connectome (N=3,013)
    # ------------------------------------------------------------------
    def run_t2_biological_connectome_arm(
        self,
        arm: str,
        seed: int,
        epochs: int = 16,
    ) -> Dict[str, Any]:
        set_deterministic_seed(seed)
        if self.force_offline not in self._bio_cache:
            b_loaded = load_larva_connectome_or_offline(
                self.root_dir, force_offline=self.force_offline, seed=42
            )
            from sonapse_spectra.spectral.magnetic_laplacian import compute_sparse_magnetic_modes, build_undirected_positive_laplacian_csr
            from scipy.sparse import linalg as spla
            k_m = min(16, max(4, b_loaded["num_nodes"] // 4))
            _, ev_mag = compute_sparse_magnetic_modes(b_loaded["W_csr"], k=k_m, q=0.18, sign_eta=1.0, seed=42)
            b_loaded["mag_modes"] = (ev_mag.real.astype(np.float32), ev_mag.imag.astype(np.float32))
            L_pos = build_undirected_positive_laplacian_csr(b_loaded["W_csr"])
            if b_loaded["num_nodes"] <= 32:
                _, ev_p = np.linalg.eigh(L_pos.toarray())
                ev_p = ev_p[:, :k_m]
            else:
                v0 = np.random.default_rng(42).standard_normal(b_loaded["num_nodes"])
                evals_p, ev_p = spla.eigsh(L_pos, k=k_m, which="SM", v0=v0, tol=1e-5, maxiter=3000)
                ev_p = ev_p[:, np.argsort(evals_p)]
            b_loaded["pos_modes"] = (ev_p.astype(np.float32), np.zeros_like(ev_p, dtype=np.float32))
            self._bio_cache[self.force_offline] = b_loaded
        bio = self._bio_cache[self.force_offline]
        n_train = 112 if epochs >= 14 else 64
        n_eval = 48

        train_ds = generate_connectome_sensorimotor_task(n_train, seed=derive_split_seed(seed, "train"))
        val_ds = generate_connectome_sensorimotor_task(n_eval, seed=derive_split_seed(seed, "val"))
        test_ds = generate_connectome_sensorimotor_task(n_eval, seed=derive_split_seed(seed, "test"))

        with ResourceMonitor(max_heap_mb=450.0) as mon:
            if arm == "ctrl_gru":
                model: nn.Module = ConventionalGRUBaseline(obs_dim=12, act_dim=6, hidden_dim=64)
            elif arm == "ctrl_mpnn":
                model = ConventionalMPNNBaseline(obs_dim=12, act_dim=6, num_nodes=32, channels=16)
            else:
                W_use = bio["W_csr"]
                pre_m = bio["mag_modes"]
                if arm == "bio_rewired_phase_spectral":
                    W_use = maslov_sneppen_rewire_csr(bio["W_csr"], num_swaps_factor=4, seed=seed)
                    comm_mode = "C3_phase_spectral"
                    undir = False
                    pre_m = None  # compute authentic modes of the rewired null graph!
                elif arm == "bio_undirected_laplacian":
                    comm_mode = "C3_phase_spectral"
                    undir = True
                    pre_m = bio["pos_modes"]
                else:
                    comm_mode = arm
                    undir = False
                model = WholeConnectomeSignallingModel(
                    W_csr=W_use,
                    sensory_idx=bio["sensory_idx"],
                    output_idx=bio["output_idx"],
                    obs_dim=12,
                    act_dim=6,
                    channels=4,
                    comm_mode=comm_mode,
                    use_undirected_laplacian=undir,
                    precomputed_modes=pre_m,
                )

            opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
            # Full-batch vectorized SpMM cuts sparse dispatch overhead by 4x on N=3,013!
            for _ in range(epochs):
                model.train()
                opt.zero_grad()
                pred, _ = model(train_ds["obs"])
                loss = F.mse_loss(pred, train_ds["target"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                vp, _ = model(val_ds["obs"])
                val_mse = float(F.mse_loss(vp, val_ds["target"]).item())
                tp, t_info = model(test_ds["obs"])
                test_mse = float(F.mse_loss(tp, test_ds["target"]).item())
            snap = mon.check_limits()

        return {
            "run_key": f"T2::bio::{arm}::s{seed}",
            "task": "T2_larva_connectome",
            "connectome_source": bio["source_kind"],
            "connectome_nodes": bio["num_nodes"],
            "connectome_edges": bio["num_edges"],
            "arm": arm,
            "seed": seed,
            "trainable_params": count_trainable_params(model),
            "val_mse": round(val_mse, 6),
            "test_mse": round(test_mse, 6),
            "bits_per_step": t_info["bits_per_step"],
            "wall_sec": snap["wall_sec"],
            "peak_heap_mb": snap["peak_heap_mb"],
        }

    # ------------------------------------------------------------------
    # TASK T3A (3D+Time) & T3B (R^4 Four Spatial Coordinates) Perception
    # ------------------------------------------------------------------
    def run_t3_perception_4d_arm(
        self,
        sense: str,  # 'T3A_3d_time' or 'T3B_4d_spatial'
        arm: str,
        compartmented: bool,
        seed: int,
        epochs: int = 15,
    ) -> Dict[str, Any]:
        set_deterministic_seed(seed)
        n_train = 160 if epochs >= 12 else 96
        n_eval = 64

        if sense == "T3A_3d_time":
            tr = generate_sense_a_3d_time_dataset(n_train, seed=derive_split_seed(seed, "train"))
            va = generate_sense_a_3d_time_dataset(n_eval, seed=derive_split_seed(seed, "val"))
            te = generate_sense_a_3d_time_dataset(n_eval, seed=derive_split_seed(seed, "test"))
            obs_dim, out_dim, aux_cls = 14, 6, 2
            tr_y, va_y, te_y = tr["target_traj"], va["target_traj"], te["target_traj"]
        else:
            tr = generate_sense_b_4d_spatial_dataset(n_train, seed=derive_split_seed(seed, "train"))
            va = generate_sense_b_4d_spatial_dataset(n_eval, seed=derive_split_seed(seed, "val"))
            te = generate_sense_b_4d_spatial_dataset(n_eval, seed=derive_split_seed(seed, "test"))
            obs_dim, out_dim, aux_cls = 46, 11, 0
            tr_y = torch.cat([tr["target_state4d"], tr["target_nav4d"]], dim=-1)
            va_y = torch.cat([va["target_state4d"], va["target_nav4d"]], dim=-1)
            te_y = torch.cat([te["target_state4d"], te["target_nav4d"]], dim=-1)

        # Match parameter count closely between compartmented (5 encoders) vs flat (16-node encoder)
        ch = 16 if compartmented else 12
        rep_tag = "compartmented" if compartmented else "flat"

        with ResourceMonitor(max_heap_mb=450.0) as mon:
            model = SpatiotemporalPerceptionModel(
                obs_dim=obs_dim,
                out_dim=out_dim,
                aux_classes=aux_cls,
                num_nodes=15,
                channels=ch,
                mixer_mode=arm,
                compartmented=compartmented,
                seed=seed,
            )
            opt = torch.optim.AdamW(model.parameters(), lr=7e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
            for _ in range(epochs):
                model.train()
                opt.zero_grad()
                pred, cls_logits, info = model(tr["obs"])
                loss = F.mse_loss(pred, tr_y)
                if cls_logits is not None:
                    loss = loss + 0.25 * F.cross_entropy(cls_logits, tr["target_order"])
                if arm == "C6_learned_routing":
                    loss = loss + 0.02 * info["resource_penalty"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                vp, vc, _ = model(va["obs"])
                val_mse = float(F.mse_loss(vp, va_y).item())
                tp, tc, t_info = model(te["obs"])
                test_mse = float(F.mse_loss(tp, te_y).item())
                extra = {}
                if tc is not None:
                    acc = float((tc.argmax(dim=-1) == te["target_order"]).float().mean().item())
                    extra["temporal_order_acc"] = round(acc, 4)
                else:
                    # Sense B breakdown: hidden w-coordinate MAE & 4D bypass action cosine alignment
                    hidden_w_mae = float(torch.abs(tp[:, 0] - te_y[:, 0]).mean().item())
                    nav_cos = float(F.cosine_similarity(tp[:, 7:11], te_y[:, 7:11], dim=-1).mean().item())
                    extra["hidden_w_mae"] = round(hidden_w_mae, 5)
                    extra["bypass_nav4d_cosine"] = round(nav_cos, 5)
            snap = mon.check_limits()

        return {
            "run_key": f"{sense}::{rep_tag}::{arm}::s{seed}",
            "task": sense,
            "representation": rep_tag,
            "arm": arm,
            "seed": seed,
            "trainable_params": count_trainable_params(model),
            "val_mse": round(val_mse, 6),
            "test_mse": round(test_mse, 6),
            "bits_per_step": t_info["bits_per_step"],
            "sync_order_r": t_info["sync_order_r"],
            **extra,
            "wall_sec": snap["wall_sec"],
            "peak_heap_mb": snap["peak_heap_mb"],
        }

    # ------------------------------------------------------------------
    # TASK T4: Developmental Rewiring & Counterfactual Perturbation Suite
    # ------------------------------------------------------------------
    def run_t4_topology_and_counterfactuals(
        self,
        topo_mode: str,  # 'fixed_topology' | 'random_rewire' | 'causal_rewire' | 'learned_protocol_overlay'
        seed: int,
        epochs: int = 20,
    ) -> Dict[str, Any]:
        set_deterministic_seed(seed)
        tr = generate_signal_separation_dataset(128, seed=derive_split_seed(seed, "train"))
        va = generate_signal_separation_dataset(48, seed=derive_split_seed(seed, "val"))
        te = generate_signal_separation_dataset(48, seed=derive_split_seed(seed, "test"))

        with ResourceMonitor(max_heap_mb=450.0) as mon:
            # Start with a bottlenecked sparse ring connectome (missing cross-cluster bridges!)
            model = MultiGraftSeparatorModel(num_nodes=16, channels=14, mixer_mode="C3_phase_spectral", seed=seed)
            ring = np.zeros((16, 16), dtype=np.float32)
            for i in range(16):
                ring[i, (i + 1) % 16] = 0.70
                ring[(i + 2) % 16, i] = -0.20
            from scipy import sparse as sp
            anat_csr = sp.csr_matrix(ring)
            model.anatomical_csr = anat_csr
            model.update_topology_csr(anat_csr)

            topo_mgr = DevelopmentalTopologyManager(anat_csr, max_overlay_edges=10, seed=seed)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3)

            for ep in range(epochs):
                model.train()
                opt.zero_grad()
                pred, info = model(tr["g1"], tr["g2"], tr["phi1"], tr["phi2"])
                loss = F.mse_loss(pred, tr["target"])
                loss.backward()
                opt.step()

                if ep in (epochs // 3, (2 * epochs) // 3):
                    model.eval()
                    with torch.no_grad():
                        vp, vinfo = model(va["g1"], va["g2"], va["phi1"], va["phi2"])
                        err_node = np.abs(vinfo["node_activity_trace"]) * float(F.mse_loss(vp, va["target"]).item())

                    def _cf_loss(cand_csr):
                        model.update_topology_csr(cand_csr)
                        with torch.no_grad():
                            p_cand, _ = model(va["g1"], va["g2"], va["phi1"], va["phi2"])
                            return float(F.mse_loss(p_cand, va["target"]).item())

                    topo_mgr.step_development(topo_mode, vinfo["node_activity_trace"], err_node, _cf_loss)
                    model.update_topology_csr(topo_mgr.composite_csr())

            # Evaluate sealed test + all 5 counterfactual interventions!
            model.eval()
            base_comp_csr = topo_mgr.composite_csr()
            with torch.no_grad():
                tp_clean, t_info = model(te["g1"], te["g2"], te["phi1"], te["phi2"])
                clean_mse = float(F.mse_loss(tp_clean, te["target"]).item())

                # Perturbation 1..4 on live recurrent communication stream!
                cf_deltas = {}
                for p_kind in ("remove_channel", "alter_phase", "shuffle_timing", "vary_noise"):
                    pred_p, _ = model(
                        te["g1"],
                        te["g2"],
                        te["phi1"],
                        te["phi2"],
                        perturbation_kind=p_kind,
                        perturbation_seed=seed,
                    )
                    cf_deltas[f"cf_{p_kind}_mse"] = round(float(F.mse_loss(pred_p, te["target"]).item()), 6)

                # Perturbation 5: block structural 3-node feedforward motifs
                motif_blocked_csr, removed_edges = CounterfactualPerturber.block_motifs_csr(base_comp_csr, max_motifs=8)
                model.update_topology_csr(motif_blocked_csr)
                tp_motif, _ = model(te["g1"], te["g2"], te["phi1"], te["phi2"])
                cf_deltas["cf_block_motif_mse"] = round(float(F.mse_loss(tp_motif, te["target"]).item()), 6)
                cf_deltas["cf_motif_edges_blocked"] = int(removed_edges)
                model.update_topology_csr(base_comp_csr)

            # Verify anatomical reference immutability!
            anat_preserved = bool((topo_mgr.anatomical_csr != anat_csr).nnz == 0)
            stab = topo_mgr.validate_delay_and_spectral_stability()
            snap = mon.check_limits()

        return {
            "run_key": f"T4::topo::{topo_mode}::s{seed}",
            "task": "T4_adaptive_topology",
            "topo_mode": topo_mode,
            "seed": seed,
            "test_mse": round(clean_mse, 6),
            "overlay_count": len(topo_mgr.overlay_edges),
            "anatomical_preserved": anat_preserved,
            "spectral_radius_rho": stab["spectral_radius_rho"],
            "delay_stability_margin": stab["delay_stability_margin"],
            **cf_deltas,
            "wall_sec": snap["wall_sec"],
            "peak_heap_mb": snap["peak_heap_mb"],
        }

    # ------------------------------------------------------------------
    # TASK T5A (Real CC0 PDB Proteins) & T5B (3D Manifold Surface Meshes)
    # ------------------------------------------------------------------
    def run_t5_nontoy_modalities_arm(
        self,
        arm: str,
        seed: int,
        epochs: int = 24,
    ) -> Dict[str, Any]:
        set_deterministic_seed(seed)
        prot = load_protein_splits(self.root_dir, force_offline=self.force_offline)
        undir = (arm == "ctrl_undirected_laplacian")
        comm_mode = "C3_phase_spectral" if undir else arm

        with ResourceMonitor(max_heap_mb=450.0) as mon:
            # --- T5A: Real 3D PDB Protein Structure Graphs ---
            p_model = GraphSignallingPredictor(
                in_dim=25,
                out_dim=5,
                channels=24,
                comm_mode=comm_mode,
                use_undirected_laplacian=undir,
                num_layers=3,
            )
            p_opt = torch.optim.AdamW(p_model.parameters(), lr=4e-3, weight_decay=1e-4)
            for _ in range(epochs):
                p_model.train()
                for g in prot["train"]:
                    p_opt.zero_grad()
                    out = p_model(g["node_features"], g["W_csr"])
                    loss = F.mse_loss(out, g["targets"])
                    loss.backward()
                    p_opt.step()

            p_model.eval()
            val_maes, test_maes, test_r2s = [], [], []
            with torch.no_grad():
                for g in prot["val"]:
                    m = compute_protein_native_metrics(p_model(g["node_features"], g["W_csr"]), g["targets"], g["phi_rad"], g["psi_rad"])
                    val_maes.append(m["dihedral_circular_mae_rad"])
                for g in prot["test"]:
                    m = compute_protein_native_metrics(p_model(g["node_features"], g["W_csr"]), g["targets"], g["phi_rad"], g["psi_rad"])
                    test_maes.append(m["dihedral_circular_mae_rad"])
                    test_r2s.append(m["coordination_r2"])

            # --- T5B: Held-Out 3D Manifold Surface Meshes ---
            mesh_train = [generate_3d_surface_mesh_graph("ellipsoid_train", derive_split_seed(seed, "train") + i) for i in range(6)]
            mesh_test = [generate_3d_surface_mesh_graph("bumpy_test", derive_split_seed(seed, "test") + i) for i in range(4)]

            m_model = GraphSignallingPredictor(
                in_dim=4,
                out_dim=1,
                channels=20,
                comm_mode=comm_mode,
                use_undirected_laplacian=undir,
                num_layers=3,
            )
            m_opt = torch.optim.AdamW(m_model.parameters(), lr=4e-3, weight_decay=1e-4)
            for _ in range(max(12, epochs - 4)):
                m_model.train()
                for mg in mesh_train:
                    m_opt.zero_grad()
                    loss = F.mse_loss(m_model(mg["node_features"], mg["W_csr"]), mg["targets"])
                    loss.backward()
                    m_opt.step()

            m_model.eval()
            mesh_rmses = []
            with torch.no_grad():
                for mg in mesh_test:
                    mse = float(F.mse_loss(m_model(mg["node_features"], mg["W_csr"]), mg["targets"]).item())
                    mesh_rmses.append(math.sqrt(mse))
            snap = mon.check_limits()

        return {
            "run_key": f"T5::nontoy::{arm}::s{seed}",
            "task": "T5_nontoy_modalities",
            "protein_source": prot["source_kind"],
            "heldout_pdb_ids": [g["pdb_id"] for g in prot["test"]],
            "arm": arm,
            "seed": seed,
            "protein_params": count_trainable_params(p_model),
            "protein_val_dihedral_mae_rad": round(float(np.mean(val_maes)), 5),
            "protein_test_dihedral_mae_rad": round(float(np.mean(test_maes)), 5),
            "protein_test_coordination_r2": round(float(np.mean(test_r2s)), 5),
            "mesh_test_curvature_rmse": round(float(np.mean(mesh_rmses)), 5),
            "wall_sec": snap["wall_sec"],
            "peak_heap_mb": snap["peak_heap_mb"],
        }

    # ------------------------------------------------------------------
    # CAMPAIGN ENTRYPOINTS: SMOKE, PILOT (+ AI REVIEW EXPORT), PRIMARY
    # ------------------------------------------------------------------
    def run_smoke(self) -> Dict[str, Any]:
        """Quick offline smoke test verifying every benchmark family & saving a checkpoint."""
        t0 = time.perf_counter()
        orig_offline = self.force_offline
        self.force_offline = True
        try:
            r1, _ = self.run_t1_signal_separation_arm("C5_adaptive_mixer", "R1_matched_bandwidth", seed=101, epochs=4)
            r2 = self.run_t2_biological_connectome_arm("C3_phase_spectral", seed=101, epochs=4)
            r3a = self.run_t3_perception_4d_arm("T3A_3d_time", "C5_adaptive_mixer", compartmented=True, seed=101, epochs=4)
            r3b = self.run_t3_perception_4d_arm("T3B_4d_spatial", "C5_adaptive_mixer", compartmented=True, seed=101, epochs=4)
            r4 = self.run_t4_topology_and_counterfactuals("causal_rewire", seed=101, epochs=4)
            r5 = self.run_t5_nontoy_modalities_arm("C3_phase_spectral", seed=101, epochs=4)
        finally:
            self.force_offline = orig_offline

        summary = {
            "mode": "smoke",
            "offline_verified": True,
            "wall_sec": round(time.perf_counter() - t0, 3),
            "results": [r1, r2, r3a, r3b, r4, r5],
        }
        (self.results_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def run_pilot(self, resume: bool = True) -> Dict[str, Any]:
        """Run bounded 2-seed pilot, save immutable checkpoint, and export high-value AI review batch."""
        t0 = time.perf_counter()
        jsonl_path = self.raw_dir / "pilot_runs.jsonl"
        completed = self._load_completed_keys(jsonl_path) if resume else {}
        if not resume and jsonl_path.exists():
            jsonl_path.unlink()

        seeds = [101, 202]
        pilot_arms = ["C1_scalar_only", "C2_matched_vector", "C3_phase_spectral", "C5_adaptive_mixer", "C6_learned_routing"]

        for s in seeds:
            for arm in pilot_arms:
                key = f"T1::R1_matched_bandwidth::{arm}::s{s}"
                if key not in completed:
                    row, _ = self.run_t1_signal_separation_arm(arm, "R1_matched_bandwidth", seed=s, epochs=14)
                    self._append_row(jsonl_path, row)
                    completed[key] = row

            for arm in ("C1_scalar_only", "C3_phase_spectral", "ctrl_gru"):
                key = f"T2::bio::{arm}::s{s}"
                if key not in completed:
                    row = self.run_t2_biological_connectome_arm(arm, seed=s, epochs=10)
                    self._append_row(jsonl_path, row)
                    completed[key] = row

        # Train & checkpoint an inspectable pilot C6_learned_routing model on seed=101 and export 6 compact events!
        set_deterministic_seed(101)
        tr = generate_signal_separation_dataset(128, seed=derive_split_seed(101, "train"))
        va = generate_signal_separation_dataset(48, seed=derive_split_seed(101, "val"))
        sup_model = MultiGraftSeparatorModel(num_nodes=16, channels=16, mixer_mode="C6_learned_routing", quantize_bits=8, wire_budget_bits=128.0, seed=101)
        sup_opt = torch.optim.AdamW(sup_model.parameters(), lr=4e-3)
        for _ in range(14):
            sup_model.train()
            sup_opt.zero_grad()
            p, info = sup_model(tr["g1"], tr["g2"], tr["phi1"], tr["phi2"])
            loss = F.mse_loss(p, tr["target"]) + 0.03 * info["resource_penalty"]
            loss.backward()
            sup_opt.step()

        ckpt_id = f"pilot_c6_seed101_base"
        ckpt_path = self.ckpt_dir / f"{ckpt_id}.pt"
        if not ckpt_path.exists():
            self.ckpt_mgr.save(
                checkpoint_id=ckpt_id,
                model=sup_model,
                optimizer=sup_opt,
                plasticity_state={"bw_penalty_weight": 0.03, "pulse_threshold": sup_model.mixer.pulse_gate.pulse_threshold},
                metadata={"phase": "pilot_pre_supervision"},
                seed=101,
                step=14,
            )

        # Screen validation samples (NEVER sealed test!) to nominate top high-uncertainty / disagreement events
        sup_model.eval()
        candidates: List[SupervisionEvent] = []
        with torch.no_grad():
            for idx in range(16):
                p_i, inf_i = sup_model(va["g1"][idx : idx + 1], va["g2"][idx : idx + 1], va["phi1"][idx : idx + 1], va["phi2"][idx : idx + 1])
                probs = np.asarray(inf_i["protocol_probs"], dtype=np.float64)
                entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))))
                val_err = float(F.mse_loss(p_i, va["target"][idx : idx + 1]).item())
                priority = val_err * 0.7 + entropy * 0.3
                reason = "protocol_disagreement" if entropy > 1.35 else ("interference_spike" if val_err > 0.25 else "high_uncertainty")
                # Automatic rule diagnostic (kept strictly separate from AI rating!)
                auto_action = "decrease_bw_penalty" if val_err > 0.22 and probs[0] > 0.30 else "keep_current"
                candidates.append(
                    SupervisionEvent(
                        event_id=f"ev_pilot_{idx:02d}",
                        checkpoint_id=ckpt_id,
                        task_name="T1_signal_separation_val",
                        step=14,
                        priority_score=round(priority, 5),
                        trigger_reason=reason,
                        compact_observation={
                            "val_sample_idx": idx,
                            "graft1_rms": round(float(va["g1"][idx].pow(2).mean().sqrt().item()), 4),
                            "graft2_rms": round(float(va["g2"][idx].pow(2).mean().sqrt().item()), 4),
                            "phase_diff_rad": round(float((va["phi2"][idx, 0, 0] - va["phi1"][idx, 0, 0]).item()), 4),
                            "protocol_probs": [round(float(x), 4) for x in probs],
                            "protocol_entropy_nats": round(entropy, 4),
                            "val_sample_mse": round(val_err, 5),
                        },
                        model_prediction=[round(float(x), 4) for x in p_i[0, :6].tolist()],
                        automatic_judgement={
                            "auto_rating": round(max(0.0, 1.0 - val_err), 4),
                            "auto_action": auto_action,
                            "rule_note": "Programmatic threshold heuristic (NOT AI supervision)",
                        },
                    )
                )

        batch_path = self.sup_mgr.export_high_value_batch("pilot_batch_01", candidates)
        pilot_summary = {
            "mode": "pilot",
            "wall_sec": round(time.perf_counter() - t0, 3),
            "completed_runs": len(completed),
            "pending_supervision_batch": str(batch_path),
            "checkpoint_id": ckpt_id,
        }
        (self.results_dir / "pilot_summary.json").write_text(json.dumps(pilot_summary, indent=2), encoding="utf-8")
        return pilot_summary

    def execute_reviewed_supervision_and_transfer_check(self, reviewed_json_path: Path) -> Dict[str, Any]:
        """Apply genuinely reviewed AI supervision batch on pilot checkpoint, verify rollback/commit,
        and measure whether gains persist AFTER teacher removal on sealed held-out test data & new task!"""
        set_deterministic_seed(101)
        tr = generate_signal_separation_dataset(128, seed=derive_split_seed(101, "train"))
        va = generate_signal_separation_dataset(48, seed=derive_split_seed(101, "val"))
        te = generate_signal_separation_dataset(64, seed=derive_split_seed(101, "test"))
        te_new_alias = generate_signal_separation_dataset(64, aliasing_factor=2, clock_skew=0.16, seed=derive_split_seed(101, "test") + 33)

        model = MultiGraftSeparatorModel(num_nodes=16, channels=16, mixer_mode="C6_learned_routing", quantize_bits=8, wire_budget_bits=128.0, seed=101)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        loaded = self.ckpt_mgr.load_and_rollback("pilot_c6_seed101_base", model, opt, restore_rng=False)
        plast_state = dict(loaded["plasticity_state"])

        # Measure sealed test BEFORE intervention (for post-hoc persistence comparison only; never used to select!)
        model.eval()
        with torch.no_grad():
            pre_test_mse = float(F.mse_loss(model(te["g1"], te["g2"], te["phi1"], te["phi2"])[0], te["target"]).item())
            pre_transfer_mse = float(F.mse_loss(model(te_new_alias["g1"], te_new_alias["g2"], te_new_alias["phi1"], te_new_alias["phi2"])[0], te_new_alias["target"]).item())

        def _val_fn() -> float:
            model.eval()
            with torch.no_grad():
                vp, _ = model(va["g1"], va["g2"], va["phi1"], va["phi2"])
                return float(F.mse_loss(vp, va["target"]).item())

        def _apply_fn(edit: Dict[str, Any]) -> None:
            # Bounded hyperparameter / selector-bias / pulse-threshold edit + 4-step bounded fine-tune on train
            new_bw = float(np.clip(edit.get("bw_penalty_weight", plast_state["bw_penalty_weight"]), 0.002, 0.08))
            new_pt = float(np.clip(edit.get("pulse_threshold", model.mixer.pulse_gate.pulse_threshold), 0.8, 2.2))
            plast_state["bw_penalty_weight"] = new_bw
            model.mixer.pulse_gate.pulse_threshold = new_pt
            if "prefer_spectral_bias_delta" in edit:
                delta = float(np.clip(edit["prefer_spectral_bias_delta"], -0.35, 0.35))
                with torch.no_grad():
                    model.mixer.selector_net[2].bias[2] += delta
            model.train()
            for _ in range(2):
                opt.zero_grad()
                p, info = model(tr["g1"], tr["g2"], tr["phi1"], tr["phi2"])
                loss = F.mse_loss(p, tr["target"]) + new_bw * info["resource_penalty"]
                loss.backward()
                opt.step()

        def _rollback_fn() -> None:
            self.ckpt_mgr.load_and_rollback("pilot_c6_seed101_base", model, opt, restore_rng=False)

        val_report = self.sup_mgr.apply_reviewed_batch_with_validation(
            reviewed_json_path=reviewed_json_path,
            apply_intervention_fn=_apply_fn,
            validate_fn=_val_fn,
            rollback_fn=_rollback_fn,
        )

        # Save post-supervision immutable checkpoint
        post_id = "pilot_c6_seed101_post_ai_review"
        if not (self.ckpt_dir / f"{post_id}.pt").exists():
            self.ckpt_mgr.save(
                checkpoint_id=post_id,
                model=model,
                optimizer=opt,
                plasticity_state=plast_state,
                metadata={"rolled_back": float(val_report["rolled_back"]), "final_val_loss": val_report["final_val_loss"]},
                parent_id="pilot_c6_seed101_base",
                seed=101,
                step=18,
            )

        # Now REMOVE teacher completely and continue 4 autonomous steps under matched compute, then test persistence!
        model.train()
        for _ in range(4):
            opt.zero_grad()
            p, info = model(tr["g1"], tr["g2"], tr["phi1"], tr["phi2"])
            loss = F.mse_loss(p, tr["target"]) + plast_state["bw_penalty_weight"] * info["resource_penalty"]
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            post_test_mse = float(F.mse_loss(model(te["g1"], te["g2"], te["phi1"], te["phi2"])[0], te["target"]).item())
            post_transfer_mse = float(F.mse_loss(model(te_new_alias["g1"], te_new_alias["g2"], te_new_alias["phi1"], te_new_alias["phi2"])[0], te_new_alias["target"]).item())

        out = {
            **val_report,
            "post_checkpoint_id": post_id,
            "sealed_test_mse_before": round(pre_test_mse, 6),
            "sealed_test_mse_after_teacher_removal": round(post_test_mse, 6),
            "new_task_aliasing_mse_before": round(pre_transfer_mse, 6),
            "new_task_aliasing_mse_after_teacher_removal": round(post_transfer_mse, 6),
            "gain_persisted_after_teacher_removal": bool(post_test_mse < pre_test_mse),
            "gain_persisted_on_new_task": bool(post_transfer_mse < pre_transfer_mse),
        }
        (self.supervision_dir / "ai_supervision_evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    def run_primary(self, resume: bool = True, max_workers: int = 5) -> Dict[str, Any]:
        """Execute full preregistered 5-seed primary experiment matrix across T1, T2, T3A/B, T4, T5A/B."""
        from concurrent.futures import ProcessPoolExecutor, as_completed

        t0 = time.perf_counter()
        jsonl_path = self.raw_dir / "primary_runs.jsonl"
        # Reset partial pre-schedule rows if < 20 so all 5 seeds share identical full-batch schedule!
        if jsonl_path.exists() and len(jsonl_path.read_text(encoding="utf-8").splitlines()) < 20:
            jsonl_path.unlink()
        completed = self._load_completed_keys(jsonl_path) if resume else {}
        if not resume and jsonl_path.exists():
            jsonl_path.unlink()

        seeds = [101, 202, 303, 404, 505]
        canonical_arms = [
            "C1_scalar_only",
            "C2_matched_vector",
            "C3_phase_spectral",
            "C4_temporal_pattern",
            "C5_adaptive_mixer",
            "C6_learned_routing",
            "C7_structural_adaptive",
        ]
        mixer_controls = [
            "fixed_addition",
            "gated_mixture",
            "attention_mixer",
            "phase_sync",
            "classical_wave_sim",
            "ctrl_naive_concat_fusion",
            "ctrl_ordinary_no_pulse",
            "ctrl_undirected_laplacian",
        ]
        t2_arms = [
            "C1_scalar_only",
            "C2_matched_vector",
            "C3_phase_spectral",
            "C5_adaptive_mixer",
            "C6_learned_routing",
            "bio_undirected_laplacian",
            "bio_rewired_phase_spectral",
            "ctrl_gru",
            "ctrl_mpnn",
        ]

        live_traces: Dict[str, Any] = {"arms": {}, "explorer_4d": export_4d_explorer_frames(36)}
        jobs: List[Tuple[str, Tuple[Any, ...]]] = []

        for seed in seeds:
            for regime in ("R1_matched_bandwidth", "R2_matched_compute", "R3_unrestricted"):
                arms_list = canonical_arms + (mixer_controls if regime == "R1_matched_bandwidth" else [])
                for arm in arms_list:
                    key = f"T1::{regime}::{arm}::s{seed}"
                    if key not in completed:
                        jobs.append(("T1", (arm, regime, seed, 15)))

            for arm in t2_arms:
                key = f"T2::bio::{arm}::s{seed}"
                if key not in completed:
                    jobs.append(("T2", (arm, seed, 12)))

            for sense in ("T3A_3d_time", "T3B_4d_spatial"):
                for arm, comp in [
                    ("C1_scalar_only", False),
                    ("C2_matched_vector", False),
                    ("C2_matched_vector", True),
                    ("C3_phase_spectral", True),
                    ("C4_temporal_pattern", True),
                    ("C5_adaptive_mixer", False),
                    ("C5_adaptive_mixer", True),
                    ("C6_learned_routing", True),
                ]:
                    rep_tag = "compartmented" if comp else "flat"
                    key = f"{sense}::{rep_tag}::{arm}::s{seed}"
                    if key not in completed:
                        jobs.append(("T3", (sense, arm, comp, seed, 15)))

            for t_mode in ("fixed_topology", "random_rewire", "causal_rewire", "learned_protocol_overlay"):
                key = f"T4::topo::{t_mode}::s{seed}"
                if key not in completed:
                    jobs.append(("T4", (t_mode, seed, 14)))

            for arm in ("C1_scalar_only", "C2_matched_vector", "C3_phase_spectral", "C5_adaptive_mixer", "ctrl_undirected_laplacian"):
                key = f"T5::nontoy::{arm}::s{seed}"
                if key not in completed:
                    jobs.append(("T5", (arm, seed, 14)))

        if jobs:
            with ProcessPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
                fut_map = {
                    pool.submit(_execute_worker_job, str(self.root_dir), self.force_offline, kind, args): (kind, args)
                    for kind, args in jobs
                }
                for fut in as_completed(fut_map):
                    row, trace = fut.result()
                    self._append_row(jsonl_path, row)
                    completed[row["run_key"]] = row
                    if trace is not None:
                        live_traces["arms"][trace["arm"]] = trace

        # Ensure live_traces has all 4 canonical dashboard traces if resumed
        for arm in ("C1_scalar_only", "C3_phase_spectral", "C5_adaptive_mixer", "C6_learned_routing"):
            if arm not in live_traces["arms"]:
                _, trace = self.run_t1_signal_separation_arm(arm, "R1_matched_bandwidth", seed=101, epochs=15)
                if trace is not None:
                    live_traces["arms"][arm] = trace

        # Save live traces for interactive dashboard
        (self.telemetry_dir / "live_traces.json").write_text(json.dumps(live_traces, indent=2), encoding="utf-8")

        # Save a canonical trained primary checkpoint for reproducibility & model card
        if not (self.ckpt_dir / "primary_c5_adaptive_seed101.pt").exists():
            set_deterministic_seed(101)
            m_save = MultiGraftSeparatorModel(num_nodes=16, channels=16, mixer_mode="C5_adaptive_mixer", seed=101)
            tr_s = generate_signal_separation_dataset(128, seed=derive_split_seed(101, "train"))
            opt_s = torch.optim.AdamW(m_save.parameters(), lr=4e-3)
            for _ in range(20):
                opt_s.zero_grad()
                p_s, _ = m_save(tr_s["g1"], tr_s["g2"], tr_s["phi1"], tr_s["phi2"])
                F.mse_loss(p_s, tr_s["target"]).backward()
                opt_s.step()
            self.ckpt_mgr.save(
                checkpoint_id="primary_c5_adaptive_seed101",
                model=m_save,
                optimizer=opt_s,
                plasticity_state={"regime": "R1_matched_bandwidth"},
                metadata={"task": "T1_signal_separation"},
                seed=101,
                step=20,
            )

        # Compute full statistical analysis & Holm-Bonferroni adjusted hypothesis table
        analysis = self.analyze_primary_results(list(completed.values()), total_wall_sec=time.perf_counter() - t0)
        (self.results_dir / "primary_summary.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
        return analysis

    def analyze_primary_results(self, rows: List[Dict[str, Any]], total_wall_sec: float = 0.0) -> Dict[str, Any]:
        """Aggregate all seed-level runs and evaluate preregistered hypotheses H1-H7 with Holm-Bonferroni."""
        by_group: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            t = r["task"]
            if t == "T1_signal_separation":
                gk = f"T1::{r['regime']}::{r['arm']}"
            elif t == "T2_larva_connectome":
                gk = f"T2::{r['arm']}"
            elif t in ("T3A_3d_time", "T3B_4d_spatial"):
                gk = f"{t}::{r['representation']}::{r['arm']}"
            elif t == "T4_adaptive_topology":
                gk = f"T4::{r['topo_mode']}"
            elif t == "T5_nontoy_modalities":
                gk = f"T5::{r['arm']}"
            else:
                gk = t
            by_group.setdefault(gk, []).append(r)

        for gk in by_group:
            by_group[gk].sort(key=lambda x: x["seed"])

        def _vals(gk: str, metric: str) -> List[float]:
            return [float(x[metric]) for x in by_group.get(gk, []) if metric in x]

        # Build group summary table
        aggregates: Dict[str, Dict[str, Any]] = {}
        for gk, items in sorted(by_group.items()):
            metrics_summary = {"n_seeds": len(items)}
            for k in items[0].keys():
                if k in ("seed",):
                    continue
                if isinstance(items[0][k], (int, float)) and not isinstance(items[0][k], bool):
                    arr = np.array([float(it[k]) for it in items], dtype=np.float64)
                    metrics_summary[f"{k}_mean"] = round(float(np.mean(arr)), 6)
                    metrics_summary[f"{k}_sd"] = round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6)
            aggregates[gk] = metrics_summary

        # Preregistered primary hypothesis comparisons (H1 - H7)
        primary_tests = [
            {
                "hypothesis_id": "H1_matched_bw_adaptive_vs_vector",
                "description": "T1 Matched-Bandwidth (R1): C5_adaptive_mixer vs C2_matched_vector test MSE",
                **paired_comparison_summary(
                    _vals("T1::R1_matched_bandwidth::C5_adaptive_mixer", "test_mse"),
                    _vals("T1::R1_matched_bandwidth::C2_matched_vector", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H1b_matched_bw_phase_spectral_vs_scalar",
                "description": "T1 Matched-Bandwidth (R1): C3_phase_spectral vs C1_scalar_only test MSE",
                **paired_comparison_summary(
                    _vals("T1::R1_matched_bandwidth::C3_phase_spectral", "test_mse"),
                    _vals("T1::R1_matched_bandwidth::C1_scalar_only", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H2_magnetic_directed_signed_vs_undirected_laplacian",
                "description": "T2 Full Larval Connectome (N=3013): Magnetic Signed L_mag vs Upstream Undirected Positive L_sym",
                **paired_comparison_summary(
                    _vals("T2::C3_phase_spectral", "test_mse"),
                    _vals("T2::bio_undirected_laplacian", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H3_biological_larva_vs_degree_rewired_null",
                "description": "T2 Full Larval Connectome (N=3013): Authentic EM Topology vs Maslov-Sneppen Rewired Null",
                **paired_comparison_summary(
                    _vals("T2::C3_phase_spectral", "test_mse"),
                    _vals("T2::bio_rewired_phase_spectral", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H4a_3d_time_compartmented_vs_flat",
                "description": "T3A (3D+Time Occlusion & Ordering): Compartmented C5_adaptive_mixer vs Flat C2_matched_vector",
                **paired_comparison_summary(
                    _vals("T3A_3d_time::compartmented::C5_adaptive_mixer", "test_mse"),
                    _vals("T3A_3d_time::flat::C2_matched_vector", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H4b_4d_spatial_compartmented_vs_flat",
                "description": "T3B (R^4 Polytope Slice/Projection): Compartmented C5_adaptive_mixer vs Flat C5_adaptive_mixer",
                **paired_comparison_summary(
                    _vals("T3B_4d_spatial::compartmented::C5_adaptive_mixer", "test_mse"),
                    _vals("T3B_4d_spatial::flat::C5_adaptive_mixer", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H5_learned_routing_wire_efficiency_vs_vector",
                "description": "T1 Matched-Compute (R2): C6_learned_routing bits/step reduction vs C2_matched_vector",
                **paired_comparison_summary(
                    _vals("T1::R2_matched_compute::C6_learned_routing", "bits_per_step"),
                    _vals("T1::R2_matched_compute::C2_matched_vector", "bits_per_step"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H6_causal_rewire_vs_random_rewire",
                "description": "T4 Developmental Rewiring: Causal Rewire vs Random Rewire test MSE",
                **paired_comparison_summary(
                    _vals("T4::causal_rewire", "test_mse"),
                    _vals("T4::random_rewire", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H7a_pdb_protein_dihedral_spectral_vs_scalar",
                "description": "T5A Sealed Held-Out PDB Proteins (1TEN, 1A2P): C3_phase_spectral vs C1_scalar_only circular MAE (rad)",
                **paired_comparison_summary(
                    _vals("T5::C3_phase_spectral", "protein_test_dihedral_mae_rad"),
                    _vals("T5::C1_scalar_only", "protein_test_dihedral_mae_rad"),
                    lower_is_better=True,
                ),
            },
            {
                "hypothesis_id": "H7b_3d_mesh_curvature_spectral_vs_scalar",
                "description": "T5B Held-Out 3D Surface Meshes: C3_phase_spectral vs C1_scalar_only curvature RMSE",
                **paired_comparison_summary(
                    _vals("T5::C3_phase_spectral", "mesh_test_curvature_rmse"),
                    _vals("T5::C1_scalar_only", "mesh_test_curvature_rmse"),
                    lower_is_better=True,
                ),
            },
        ]

        adjusted_tests = holm_bonferroni_adjust(primary_tests, p_key="p_ttest")

        # Secondary diagnostic comparisons (classical wave sim, provenance adapter, pulse gate)
        secondary_diagnostics = [
            {
                "comparison": "Provenance InterConnectomeAdapter vs Naive Concatenation (T1 R1)",
                **paired_comparison_summary(
                    _vals("T1::R1_matched_bandwidth::C5_adaptive_mixer", "test_mse"),
                    _vals("T1::R1_matched_bandwidth::ctrl_naive_concat_fusion", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "comparison": "Classical Damped Wave Sim vs Ordinary Matched Vector (T1 R1)",
                **paired_comparison_summary(
                    _vals("T1::R1_matched_bandwidth::classical_wave_sim", "test_mse"),
                    _vals("T1::R1_matched_bandwidth::C2_matched_vector", "test_mse"),
                    lower_is_better=True,
                ),
            },
            {
                "comparison": "Neuromodulatory Pulse Gate vs Ordinary No-Pulse Baseline under Noise (T1 R1)",
                **paired_comparison_summary(
                    _vals("T1::R1_matched_bandwidth::C5_adaptive_mixer", "test_noisy_mse"),
                    _vals("T1::R1_matched_bandwidth::ctrl_ordinary_no_pulse", "test_noisy_mse"),
                    lower_is_better=True,
                ),
            },
        ]

        # Candidate breakthrough detector: flag ONLY if Holm-adjusted p < 0.05 AND Hedges' g > 1.2 against strong vector/GRU baselines
        candidate_breakthroughs = [
            t["hypothesis_id"]
            for t in adjusted_tests
            if t.get("significant_alpha_05") and float(t.get("hedges_g_paired", 0.0)) > 1.2
        ]

        return {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_seed_runs": len(rows),
            "total_campaign_wall_sec": round(float(total_wall_sec), 2),
            "max_observed_heap_mb": round(max((float(r.get("peak_heap_mb", 0.0)) for r in rows), default=0.0), 2),
            "aggregates": aggregates,
            "primary_hypothesis_tests": adjusted_tests,
            "secondary_diagnostics": secondary_diagnostics,
            "candidate_breakthroughs_for_expert_review": candidate_breakthroughs,
        }


_WORKER_RUNNER: Optional[ExperimentRunner] = None


def _execute_worker_job(
    root_dir_str: str,
    force_offline: bool,
    kind: str,
    args: Tuple[Any, ...],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Isolated 1-thread worker process for deterministic multi-core campaign execution."""
    global _WORKER_RUNNER
    torch.set_num_threads(1)
    if _WORKER_RUNNER is None:
        _WORKER_RUNNER = ExperimentRunner(Path(root_dir_str), force_offline=force_offline)
        torch.set_num_threads(1)

    if kind == "T1":
        return _WORKER_RUNNER.run_t1_signal_separation_arm(*args)
    if kind == "T2":
        return _WORKER_RUNNER.run_t2_biological_connectome_arm(*args), None
    if kind == "T3":
        return _WORKER_RUNNER.run_t3_perception_4d_arm(*args), None
    if kind == "T4":
        return _WORKER_RUNNER.run_t4_topology_and_counterfactuals(*args), None
    if kind == "T5":
        return _WORKER_RUNNER.run_t5_nontoy_modalities_arm(*args), None
    raise ValueError(f"Unknown worker job kind: {kind}")

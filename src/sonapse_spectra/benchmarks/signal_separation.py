"""Multi-Graft Cocktail-Party Signal-Source Separation & Interference Stress Benchmark (T1).

Tests simultaneous recovery of M=3 mixed neuronal signal sources (phase-modulated oscillation,
multi-timescale burst pattern, and signed rate step) transmitted across two heterogeneous
connectome grafts under:
- Conduction delays & asynchronous regional clock drift
- Destructive/constructive phase interference
- Sub-Nyquist aliasing & amplitude saturation
- Bandwidth / quantization bottlenecks (R1 matched wire bits vs R2 matched params vs R3 unrestricted)
- Provenance-preserving InterConnectomeAdapter vs naive vector concatenation
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse as sp
import torch
import torch.nn as nn

from sonapse_spectra.mixers.signal_mixer import InterConnectomeAdapter, SpectralConnectomeMixer


def generate_signal_separation_dataset(
    n_samples: int,
    seq_len: int = 12,
    aliasing_factor: int = 1,
    saturation_clip: float = 2.8,
    clock_skew: float = 0.08,
    seed: int = 101,
) -> Dict[str, torch.Tensor]:
    """Generate mixed multi-source multi-graft observations and clean ground-truth separated sources."""
    rng = np.random.default_rng(seed)
    t_base = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)

    obs_graft1 = []
    obs_graft2 = []
    phase_g1 = []
    phase_g2 = []
    clean_targets = []

    # Fixed non-singular mixing matrices simulating cross-talk + interference
    mix_g1 = np.array(
        [
            [0.85, 0.45, -0.30],
            [-0.35, 0.80, 0.40],
            [0.40, -0.35, 0.80],
            [0.50, 0.50, 0.50],
        ],
        dtype=np.float32,
    )
    mix_g2 = np.array(
        [
            [0.60, -0.55, 0.45],
            [0.50, 0.65, -0.40],
            [-0.45, 0.40, 0.75],
            [0.30, -0.30, 0.60],
        ],
        dtype=np.float32,
    )

    for _ in range(n_samples):
        # Source 1: Phase/frequency-modulated harmonic carrier
        f1 = float(rng.uniform(1.2, 3.2))
        phi1 = float(rng.uniform(-math.pi, math.pi))
        amp1 = float(rng.uniform(0.6, 1.4))
        s1 = amp1 * np.sin(2.0 * math.pi * f1 * t_base + phi1)

        # Source 2: Sparse localized temporal burst doublet
        center = float(rng.uniform(0.25, 0.75))
        polarity2 = float(rng.choice([-1.0, 1.0]))
        s2 = polarity2 * (
            np.exp(-((t_base - center) ** 2) / 0.012)
            - 0.6 * np.exp(-((t_base - (center + 0.12)) ** 2) / 0.012)
        )

        # Source 3: Signed ramp + step state signal
        step_idx = int(rng.integers(3, seq_len - 2))
        level = float(rng.uniform(-1.1, 1.1))
        s3 = np.zeros(seq_len, dtype=np.float32)
        s3[step_idx:] = level
        s3 += float(rng.uniform(-0.4, 0.4)) * (t_base - 0.5)

        S = np.stack([s1, s2, s3], axis=-1).astype(np.float32)  # (T, 3)

        # Graft 1 observes prompt clock; Graft 2 has conduction delay + clock skew + phase shift
        skew = 1.0 + float(rng.normal(0.0, clock_skew))
        t_g2 = np.clip(t_base * skew - 0.08, 0.0, 1.0)
        S_delayed = np.stack(
            [
                np.interp(t_g2, t_base, s1),
                np.interp(t_g2, t_base, s2),
                np.interp(t_g2, t_base, s3),
            ],
            axis=-1,
        ).astype(np.float32)

        raw_g1 = S @ mix_g1.T + rng.normal(0.0, 0.05, size=(seq_len, 4)).astype(np.float32)
        raw_g2 = S_delayed @ mix_g2.T + rng.normal(0.0, 0.06, size=(seq_len, 4)).astype(np.float32)

        # Optional sub-Nyquist sample-and-hold aliasing & amplitude saturation
        if aliasing_factor > 1:
            for k in range(0, seq_len, aliasing_factor):
                raw_g1[k : k + aliasing_factor] = raw_g1[k]
                raw_g2[k : k + aliasing_factor] = raw_g2[k]

        raw_g1 = np.clip(raw_g1, -saturation_clip, saturation_clip)
        raw_g2 = np.clip(raw_g2, -saturation_clip, saturation_clip)

        obs_graft1.append(raw_g1)
        obs_graft2.append(raw_g2)
        phase_g1.append(np.full((seq_len, 1), phi1, dtype=np.float32))
        phase_g2.append(np.full((seq_len, 1), phi1 + 0.25, dtype=np.float32))
        clean_targets.append(S[-4:, :].reshape(-1))  # Recover last 4 steps of all 3 clean sources (12 dims)

    return {
        "g1": torch.tensor(np.stack(obs_graft1), dtype=torch.float32),       # (N, T, 4)
        "g2": torch.tensor(np.stack(obs_graft2), dtype=torch.float32),       # (N, T, 4)
        "phi1": torch.tensor(np.stack(phase_g1), dtype=torch.float32),       # (N, T, 1)
        "phi2": torch.tensor(np.stack(phase_g2), dtype=torch.float32),       # (N, T, 1)
        "target": torch.tensor(np.stack(clean_targets), dtype=torch.float32),  # (N, 12)
    }


class MultiGraftSeparatorModel(nn.Module):
    """Two-graft connectome fusion + trainable signal mixer for cocktail-party source recovery."""

    def __init__(
        self,
        num_nodes: int = 16,
        channels: int = 16,
        mixer_mode: str = "C5_adaptive_mixer",
        naive_concat_fusion: bool = False,
        enable_pulse_gate: bool = True,
        use_undirected_laplacian: bool = False,
        quantize_bits: int = 32,
        wire_budget_bits: float = 128.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.channels = int(channels)

        rng = np.random.default_rng(seed)
        W = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        # Directed two-cluster connectome with signed inhibitory lateral competition (critical for unmixing!)
        half = self.num_nodes // 2
        for i in range(self.num_nodes):
            W[i, (i + 1) % self.num_nodes] = 0.70
            if i < half:
                W[i, (i + half) % self.num_nodes] = 0.55
            else:
                W[i, i - half] = -0.35
        self.anatomical_csr = sp.csr_matrix(W)

        self.inter_adapter = InterConnectomeAdapter(
            donor_dim=4,
            recipient_dim=self.num_nodes * self.channels,
            num_grafts=2,
            naive_concat=naive_concat_fusion,
        )
        self.mixer = SpectralConnectomeMixer(
            W_anatomical=self.anatomical_csr,
            channels=self.channels,
            mixer_mode=mixer_mode,
            use_undirected_laplacian=use_undirected_laplacian,
            enable_pulse_gate=enable_pulse_gate,
            quantize_bits=quantize_bits,
            wire_budget_bits=wire_budget_bits,
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.num_nodes * self.channels, self.channels * 2),
            nn.SiLU(),
            nn.Linear(self.channels * 2, 12),
        )

    def update_topology_csr(self, new_csr: sp.spmatrix) -> None:
        """Hot-swap composite anatomical + overlay CSR into the mixer while keeping learned weights."""
        W_csr = sp.csr_matrix(new_csr, dtype=np.float32)
        abs_row = np.asarray(np.abs(W_csr).sum(axis=1)).ravel()
        inv_row = np.where(abs_row > 1e-8, 1.0 / np.maximum(abs_row, 1e-8), 0.0).astype(np.float32)
        W_norm_csr = sp.diags(inv_row) @ W_csr
        if self.num_nodes <= 256:
            self.mixer.W_sparse = torch.tensor(W_norm_csr.toarray(), dtype=torch.float32)
        else:
            W_norm = W_norm_csr.tocoo()
            w_idx = torch.tensor(np.vstack([W_norm.row, W_norm.col]), dtype=torch.long)
            w_val = torch.tensor(W_norm.data, dtype=torch.float32)
            self.mixer.W_sparse = torch.sparse_coo_tensor(w_idx, w_val, size=(self.num_nodes, self.num_nodes)).coalesce()

    def forward(
        self,
        g1: torch.Tensor,
        g2: torch.Tensor,
        phi1: torch.Tensor,
        phi2: torch.Tensor,
        noise_std: float = 0.0,
        perturbation_kind: str = "none",
        perturbation_seed: int = 42,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        bsz, seq_len, _ = g1.shape
        h = torch.zeros(bsz, self.num_nodes, self.channels, device=g1.device)
        h_prev = torch.zeros_like(h)
        phase = torch.zeros(bsz, self.num_nodes, device=g1.device)
        wave_prev = torch.zeros_like(h)

        bits_acc = 0.0
        energy_acc = 0.0
        sync_acc = 0.0
        pen_acc = torch.tensor(0.0, device=g1.device)
        node_act_trace = []

        from sonapse_spectra.topology.adaptive_causal import CounterfactualPerturber

        for t in range(seq_len):
            t_eff = (seq_len - 1 - t) if perturbation_kind == "shuffle_timing" else t
            p1_t = (phi1[:, t_eff, :] + math.pi) if perturbation_kind == "alter_phase" else phi1[:, t_eff, :]
            p2_t = (phi2[:, t_eff, :] - math.pi * 0.7) if perturbation_kind == "alter_phase" else phi2[:, t_eff, :]
            fused = self.inter_adapter(
                graft_signals=[g1[:, t_eff, :], g2[:, t_eff, :]],
                graft_phases=[p1_t, p2_t],
                graft_delays=[0.0, 1.0],
                graft_uncertainties=[0.05, 0.08],
            ).view(bsz, self.num_nodes, self.channels)

            h_in = h + 0.50 * fused
            if perturbation_kind in ("remove_channel", "alter_phase", "vary_noise"):
                h_in, phase = CounterfactualPerturber.perturb_state_stream(
                    h_in, phase, kind=perturbation_kind, seed=perturbation_seed + t, severity=0.65
                )
            h_next, phase, wave_prev, tele = self.mixer(h_in, h_prev, phase, wave_prev=wave_prev, noise_std=noise_std)
            h_prev = h
            h = h_next
            node_act_trace.append(h.mean(dim=(0, 2)).detach().cpu().numpy())

            bits_acc += tele["bits_per_step"]
            energy_acc += tele["energy_pj_per_step"]
            sync_acc += tele["sync_order_r"]
            pen_acc = pen_acc + tele["resource_penalty"]

        pred = self.decoder(h.reshape(bsz, self.num_nodes * self.channels))
        info = {
            "bits_per_step": round(bits_acc / seq_len, 3),
            "energy_pj_per_step": round(energy_acc / seq_len, 3),
            "sync_order_r": round(sync_acc / seq_len, 4),
            "resource_penalty": pen_acc / float(seq_len),
            "protocol_probs": tele["protocol_probs"],
            "node_activity_trace": np.stack(node_act_trace, axis=0),  # (T, N)
            "final_h": h,
            "final_phase": phase,
        }
        return pred, info

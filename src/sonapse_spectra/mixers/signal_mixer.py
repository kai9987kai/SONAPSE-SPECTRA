"""Trainable Multi-Channel Signal Mixer, Connectome Mixer, Learned Protocol Router & Pulse Gate.

Implements and compares:
1. `fixed_addition`: Equal-weight linear superposition baseline
2. `gated_mixture`: Context- & compartment-conditioned sigmoid/softmax gating
3. `attention_mixer`: Content- & provenance-keyed multi-head cross-channel mixing
4. `spectral_filter`: Sparse Chebyshev polynomial filtering on directed/signed Magnetic Laplacian
5. `phase_sync`: Classical Kuramoto-CTC phase-locked loop with constructive/destructive interference
6. `local_routing`: Degree-normalized sparse anatomical message passing
7. `learned_protocol_selector`: Bandwidth- & energy-penalized Gumbel-Softmax protocol selector
8. `classical_wave_sim`: Discrete second-order damped graph wave baseline (labelled classical sim!)
9. `NeuromodulatoryPulseGate`: Bounded local/global reset & phase-coordination pulse with stability clamp
10. `InterConnectomeAdapter`: Timing- & provenance-preserving cross-connectome bridge vs naive concat
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from sonapse_spectra.spectral.magnetic_laplacian import (
    build_magnetic_signed_laplacian_csr,
    build_undirected_positive_laplacian_csr,
    chebyshev_sparse_filter_real_iso,
    complex_csr_to_real_block_torch,
)


PROTOCOL_WIRE_BITS = {
    "scalar": 8.0,
    "temporal": 32.0,
    "phase_spectral": 48.0,
    "vector": 96.0,
    "hybrid": 128.0,
}

PROTOCOL_ENERGY_PJ = {
    "scalar": 4.0,
    "temporal": 17.6,
    "phase_spectral": 31.2,
    "vector": 62.4,
    "hybrid": 96.0,
}


class NeuromodulatoryPulseGate(nn.Module):
    """Bounded local or network-wide pulse/shock-like neuromodulator with Lyapunov norm clamp.

    Provides phase coordination reset, gain modulation, and plasticity gating while guaranteeing
    bounded post-pulse state norms (`||h||_inf <= stability_clamp`).
    """

    def __init__(
        self,
        channels: int,
        enabled: bool = True,
        pulse_threshold: float = 1.35,
        max_pulse_gain: float = 0.40,
        stability_clamp: float = 3.5,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.enabled = bool(enabled)
        self.pulse_threshold = float(pulse_threshold)
        self.max_pulse_gain = float(max_pulse_gain)
        self.stability_clamp = float(stability_clamp)

        self.surprise_proj = nn.Linear(self.channels, 2)
        self.reset_vector = nn.Parameter(torch.zeros(self.channels))
        self.last_pulse_magnitude: float = 0.0
        self.pulse_events_triggered: int = 0

    def forward(
        self,
        h: torch.Tensor,
        phase: torch.Tensor,
        surprise_signal: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Apply bounded neuromodulatory pulse if enabled and surprise exceeds threshold.

        Args:
            h: (B, N, C) hidden neural state
            phase: (B, N) regional oscillator phases in [-pi, pi]
            surprise_signal: optional (B, 1) external prediction error / shock trigger
        """
        if not self.enabled:
            self.last_pulse_magnitude = 0.0
            return h, phase, {"pulse_mag": 0.0, "phase_reset_strength": 0.0}

        pooled = h.mean(dim=1)  # (B, C)
        ctrl = self.surprise_proj(pooled)  # (B, 2)
        if surprise_signal is not None:
            trig = torch.sigmoid((surprise_signal - self.pulse_threshold) * 3.0 + ctrl[:, :1])
        else:
            act_std = h.std(dim=(1, 2), keepdim=False).unsqueeze(-1)
            trig = torch.sigmoid((act_std - self.pulse_threshold) * 3.0 + ctrl[:, :1])

        gain = self.max_pulse_gain * trig.unsqueeze(1)  # (B, 1, 1)
        reset_strength = (0.5 * torch.sigmoid(ctrl[:, 1:2]) * trig).squeeze(-1)  # (B,)

        # Modulate neural state toward stable attractor + coordinate oscillator phases toward ensemble mean
        h_mod = (1.0 - 0.5 * gain) * h + gain * torch.tanh(self.reset_vector).view(1, 1, -1)
        h_mod = torch.clamp(h_mod, -self.stability_clamp, self.stability_clamp)

        mean_sin = torch.sin(phase).mean(dim=1, keepdim=True)
        mean_cos = torch.cos(phase).mean(dim=1, keepdim=True)
        mean_angle = torch.atan2(mean_sin, mean_cos)
        rs = reset_strength.unsqueeze(-1)
        # Circular interpolation toward ensemble phase
        delta_phi = torch.atan2(torch.sin(mean_angle - phase), torch.cos(mean_angle - phase))
        phase_mod = phase + rs * delta_phi
        phase_mod = torch.atan2(torch.sin(phase_mod), torch.cos(phase_mod))

        mag = float(gain.mean().detach().item())
        self.last_pulse_magnitude = mag
        if mag > 0.12:
            self.pulse_events_triggered += 1

        return h_mod, phase_mod, {
            "pulse_mag": round(mag, 4),
            "phase_reset_strength": round(float(reset_strength.mean().detach().item()), 4),
        }


class SpectralConnectomeMixer(nn.Module):
    """Unified Trainable Signal & Connectome Mixer supporting all 8 modes + resource accounting."""

    def __init__(
        self,
        W_anatomical: sp.spmatrix,
        channels: int = 16,
        mixer_mode: str = "adaptive_mixer",
        cheb_k: int = 3,
        magnetic_q: float = 0.15,
        sign_eta: float = 1.0,
        use_undirected_laplacian: bool = False,
        enable_pulse_gate: bool = True,
        quantize_bits: int = 32,
        wire_budget_bits: float = 512.0,
        dt: float = 0.08,
    ) -> None:
        super().__init__()
        self.n_nodes = int(W_anatomical.shape[0])
        self.channels = int(channels)
        self.mixer_mode = str(mixer_mode)
        self.cheb_k = max(2, int(cheb_k))
        self.quantize_bits = int(quantize_bits)
        self.wire_budget_bits = float(wire_budget_bits)
        self.dt = float(dt)

        # Build anatomical message-passing operator: strictly sparse for N > 256, fast BLAS buffer for N <= 256
        W_csr = sp.csr_matrix(W_anatomical, dtype=np.float32)
        abs_row = np.asarray(np.abs(W_csr).sum(axis=1)).ravel()
        inv_row = np.where(abs_row > 1e-8, 1.0 / np.maximum(abs_row, 1e-8), 0.0).astype(np.float32)
        W_norm_csr = sp.diags(inv_row) @ W_csr
        if self.n_nodes <= 256:
            self.register_buffer("W_sparse", torch.tensor(W_norm_csr.toarray(), dtype=torch.float32))
        else:
            W_norm = W_norm_csr.tocoo()
            w_idx = torch.tensor(np.vstack([W_norm.row, W_norm.col]), dtype=torch.long)
            w_val = torch.tensor(W_norm.data, dtype=torch.float32)
            self.register_buffer(
                "W_sparse",
                torch.sparse_coo_tensor(w_idx, w_val, size=(self.n_nodes, self.n_nodes)).coalesce(),
            )

        # Build rescaled Laplacian L_tilde = L - I in 2N x 2N real-isomorphic format
        if use_undirected_laplacian:
            L_pos = build_undirected_positive_laplacian_csr(W_csr)
            L_tilde = L_pos - sp.eye(self.n_nodes, format="csr")
            L_2n = complex_csr_to_real_block_torch(L_tilde.astype(np.complex128))
        else:
            L_mag = build_magnetic_signed_laplacian_csr(W_csr, q=magnetic_q, sign_eta=sign_eta)
            L_tilde = L_mag - sp.eye(self.n_nodes, dtype=np.complex128, format="csr")
            L_2n = complex_csr_to_real_block_torch(L_tilde)
        if self.n_nodes <= 256:
            L_2n = L_2n.to_dense()
        self.register_buffer("L_tilde_2n", L_2n)

        # Instantiate ONLY sub-modules active under `mixer_mode` so parameter counts & optimizer steps are exact!
        m = self.mixer_mode
        need_scalar = m in ("C1_scalar_only", "scalar_only", "fixed_addition", "attention_mixer", "C5_adaptive_mixer", "adaptive_mixer", "C6_learned_routing", "C7_structural_adaptive", "learned_protocol_selector")
        need_vec = m in ("C2_matched_vector", "matched_vector", "local_routing", "phase_sync", "fixed_addition", "gated_mixture", "attention_mixer", "C5_adaptive_mixer", "adaptive_mixer", "C6_learned_routing", "C7_structural_adaptive", "learned_protocol_selector")
        need_temp = m in ("C4_temporal_pattern", "temporal_pattern", "fixed_addition", "gated_mixture", "attention_mixer", "C5_adaptive_mixer", "adaptive_mixer", "C6_learned_routing", "C7_structural_adaptive", "learned_protocol_selector")
        need_spec = m in ("C3_phase_spectral", "phase_spectral", "spectral_filter", "fixed_addition", "gated_mixture", "attention_mixer", "C5_adaptive_mixer", "adaptive_mixer", "C6_learned_routing", "C7_structural_adaptive", "learned_protocol_selector")
        need_gate = m in ("gated_mixture", "C5_adaptive_mixer", "adaptive_mixer")
        need_attn = m in ("attention_mixer", "C5_adaptive_mixer", "adaptive_mixer")
        need_sel = m in ("C6_learned_routing", "C7_structural_adaptive", "learned_protocol_selector")

        self.scalar_proj = nn.Linear(self.channels, 1) if need_scalar else None
        self.scalar_expand = nn.Linear(1, self.channels) if need_scalar else None
        self.vec_proj = nn.Linear(self.channels, self.channels) if need_vec else None
        self.temporal_conv = nn.Linear(self.channels * 2, self.channels) if need_temp else None
        self.cheb_proj_re = nn.Linear(self.channels * self.cheb_k, self.channels) if need_spec else None
        self.cheb_proj_im = nn.Linear(self.channels * self.cheb_k, self.channels) if need_spec else None

        self.gate_net = nn.Sequential(nn.Linear(self.channels * 2, self.channels), nn.Sigmoid()) if need_gate else None
        self.attn_q = nn.Linear(self.channels, self.channels, bias=False) if need_attn else None
        self.attn_k = nn.Linear(self.channels, self.channels, bias=False) if need_attn else None
        self.attn_v = nn.Linear(self.channels, self.channels, bias=False) if need_attn else None

        init_omega = torch.linspace(0.8, 2.4, steps=self.n_nodes, dtype=torch.float32)
        self.omega = nn.Parameter(init_omega)
        self.phase_drive = nn.Linear(self.channels, 1)

        self.protocol_names = ["scalar", "temporal", "phase_spectral", "vector", "hybrid"]
        self.selector_net = (
            nn.Sequential(
                nn.Linear(self.channels + 2, 16),
                nn.SiLU(),
                nn.Linear(16, len(self.protocol_names)),
            )
            if need_sel
            else None
        )

        self.pulse_gate = NeuromodulatoryPulseGate(self.channels, enabled=enable_pulse_gate)
        self.norm = nn.LayerNorm(self.channels)

        # Telemetry history
        self.last_protocol_probs: np.ndarray = np.ones(len(self.protocol_names), dtype=np.float32) / len(self.protocol_names)
        self.last_sync_r: float = 0.0

    def _quantize_ste(self, x: torch.Tensor, bits: int) -> torch.Tensor:
        """Straight-through estimator (STE) quantization to simulate finite wire precision."""
        if bits >= 32:
            return x
        limit = 3.5
        xc = torch.clamp(x, -limit, limit)
        levels = float((1 << bits) - 1)
        half = levels * 0.5
        xq = torch.round((xc / limit) * half) * (limit / half)
        return xc + (xq - xc).detach()

    def _sparse_msg(self, x: torch.Tensor) -> torch.Tensor:
        """Compute W_sparse @ x for x of shape (B, N, C)."""
        if not self.W_sparse.is_sparse:
            return torch.matmul(self.W_sparse, x)
        bsz, n, ch = x.shape
        flat = x.permute(1, 0, 2).reshape(n, bsz * ch)
        out = torch.sparse.mm(self.W_sparse, flat)
        return out.reshape(n, bsz, ch).permute(1, 0, 2)

    def forward(
        self,
        h: torch.Tensor,
        h_prev: torch.Tensor,
        phase: torch.Tensor,
        wave_prev: Optional[torch.Tensor] = None,
        noise_std: float = 0.0,
        temperature: float = 0.8,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Advance one neuronal communication + mixing step.

        Args:
            h: (B, N, C) current state
            h_prev: (B, N, C) previous state (for temporal pattern / damped wave velocity)
            phase: (B, N) oscillator phases in [-pi, pi]
            wave_prev: optional (B, N, C) wave displacement state
        Returns:
            (h_next, phase_next, wave_curr, telemetry_dict)
        """
        bsz, n, ch = h.shape
        mode = self.mixer_mode

        # Advance classical phase oscillators with activity-driven phase modulation
        d_phi = self.omega.view(1, n) * self.dt + 0.25 * torch.tanh(self.phase_drive(h).squeeze(-1))
        # Sparse local Kuramoto coupling through W_sparse on unit phasors [cos(phi), sin(phi)]
        phasor = torch.stack([torch.cos(phase), torch.sin(phase)], dim=-1)  # (B, N, 2)
        nbr_phasor = self._sparse_msg(phasor)
        kuramoto_torque = nbr_phasor[..., 1] * torch.cos(phase) - nbr_phasor[..., 0] * torch.sin(phase)
        phase_next = phase + d_phi + 0.20 * kuramoto_torque
        phase_next = torch.atan2(torch.sin(phase_next), torch.cos(phase_next))

        # Kuramoto synchronization order parameter R(t) = |1/N sum_j exp(i * phi_j)|
        sync_r = torch.sqrt(torch.cos(phase_next).mean(dim=1) ** 2 + torch.sin(phase_next).mean(dim=1) ** 2)
        self.last_sync_r = float(sync_r.mean().detach().item())

        # Compute ONLY active candidate protocol streams required by `mode`
        def _calc_scalar() -> torch.Tensor:
            s_raw = self._quantize_ste(self.scalar_proj(h), self.quantize_bits)
            if noise_std > 0.0:
                s_raw = s_raw + torch.randn_like(s_raw) * noise_std
            return self.scalar_expand(self._sparse_msg(s_raw))

        def _calc_vector() -> torch.Tensor:
            s_raw = self._quantize_ste(self.vec_proj(h), self.quantize_bits)
            if noise_std > 0.0:
                s_raw = s_raw + torch.randn_like(s_raw) * noise_std
            return self._sparse_msg(s_raw)

        def _calc_temporal() -> torch.Tensor:
            t_feat = torch.cat([h, h - h_prev], dim=-1)
            s_raw = self._quantize_ste(self.temporal_conv(t_feat), self.quantize_bits)
            if noise_std > 0.0:
                s_raw = s_raw + torch.randn_like(s_raw) * noise_std
            return self._sparse_msg(s_raw)

        def _calc_spectral() -> torch.Tensor:
            c_phi = torch.cos(phase_next).unsqueeze(-1)
            s_phi = torch.sin(phase_next).unsqueeze(-1)
            x_re = self._quantize_ste(h * c_phi, self.quantize_bits)
            x_im = self._quantize_ste(h * s_phi, self.quantize_bits)
            if noise_std > 0.0:
                x_re = x_re + torch.randn_like(x_re) * noise_std
                x_im = x_im + torch.randn_like(x_im) * noise_std
            filt_re, filt_im = chebyshev_sparse_filter_real_iso(self.L_tilde_2n, x_re, x_im, order_k=self.cheb_k)
            return self.cheb_proj_re(filt_re) * c_phi + self.cheb_proj_im(filt_im) * s_phi

        w_prev = h_prev if wave_prev is None else wave_prev
        bits_per_step = 0.0
        energy_pj = 0.0
        proto_probs_tensor = None

        if mode in ("C1_scalar_only", "scalar_only"):
            mixed = _calc_scalar()
            bits_per_step = float(self.quantize_bits * 1.0)
            energy_pj = bits_per_step * 0.50
        elif mode in ("C2_matched_vector", "matched_vector", "local_routing"):
            mixed = _calc_vector()
            bits_per_step = float(self.quantize_bits * min(ch, 8))
            energy_pj = bits_per_step * 0.65
        elif mode in ("C3_phase_spectral", "phase_spectral", "spectral_filter"):
            mixed = _calc_spectral()
            bits_per_step = float(self.quantize_bits * 4.0)
            energy_pj = bits_per_step * 0.65
        elif mode == "phase_sync":
            ctc_gain = 0.5 * (1.0 + torch.cos(phase_next - phase_next.mean(dim=1, keepdim=True))).unsqueeze(-1)
            mixed = ctc_gain * _calc_vector()
            bits_per_step = float(self.quantize_bits * 4.0)
            energy_pj = bits_per_step * 0.60
        elif mode in ("C4_temporal_pattern", "temporal_pattern"):
            mixed = _calc_temporal()
            bits_per_step = float(self.quantize_bits * 4.0)
            energy_pj = bits_per_step * 0.55
        elif mode == "fixed_addition":
            mixed = 0.25 * (_calc_scalar() + _calc_vector() + _calc_temporal() + _calc_spectral())
            bits_per_step = float(self.quantize_bits * 8.0)
            energy_pj = bits_per_step * 0.65
        elif mode == "gated_mixture":
            m_v, m_s, m_t = _calc_vector(), _calc_spectral(), _calc_temporal()
            gate = self.gate_net(torch.cat([m_v, m_s], dim=-1))
            mixed = gate * m_s + (1.0 - gate) * m_t
            bits_per_step = float(self.quantize_bits * 6.0)
            energy_pj = bits_per_step * 0.65
        elif mode == "attention_mixer":
            streams = torch.stack([_calc_scalar(), _calc_vector(), _calc_temporal(), _calc_spectral()], dim=2)
            q = self.attn_q(h).unsqueeze(2)
            k = self.attn_k(streams)
            v = self.attn_v(streams)
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(ch))
            weights = F.softmax(scores, dim=-1)
            mixed = torch.matmul(weights, v).squeeze(2)
            bits_per_step = float(self.quantize_bits * 8.0)
            energy_pj = bits_per_step * 0.70
        elif mode == "classical_wave_sim":
            lap_h, _ = chebyshev_sparse_filter_real_iso(self.L_tilde_2n, h, torch.zeros_like(h), order_k=2)
            l_h = lap_h[..., ch:] + h
            dt_w = 0.25
            zeta = 0.35
            mixed = torch.clamp((2.0 - 2.0 * zeta * dt_w) * h - (1.0 - 2.0 * zeta * dt_w) * w_prev - (dt_w ** 2) * l_h, -3.5, 3.5)
            bits_per_step = float(self.quantize_bits * 4.0)
            energy_pj = bits_per_step * 0.80
        elif mode in ("C5_adaptive_mixer", "adaptive_mixer"):
            m_sc, m_vc, m_tp, m_sp = _calc_scalar(), _calc_vector(), _calc_temporal(), _calc_spectral()
            streams = torch.stack([m_sc, m_vc, m_tp, m_sp], dim=2)
            q = self.attn_q(h).unsqueeze(2)
            k = self.attn_k(streams)
            v = self.attn_v(streams)
            weights = F.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(ch)), dim=-1)
            attn_out = torch.matmul(weights, v).squeeze(2)
            gate = self.gate_net(torch.cat([attn_out, m_sp], dim=-1))
            mixed = gate * attn_out + (1.0 - gate) * m_sp
            bits_per_step = float(self.quantize_bits * 6.0)
            energy_pj = bits_per_step * 0.68
        elif mode in ("C6_learned_routing", "C7_structural_adaptive", "learned_protocol_selector"):
            surprise = (h - h_prev).abs().mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
            ctx = torch.cat([h.mean(dim=1), surprise, sync_r.unsqueeze(-1)], dim=-1)
            logits = self.selector_net(ctx)
            if self.training:
                probs = F.gumbel_softmax(logits, tau=max(0.25, temperature), hard=False, dim=-1)
            else:
                probs = F.softmax(logits / max(0.25, temperature), dim=-1)
            proto_probs_tensor = probs
            self.last_protocol_probs = probs.mean(dim=0).detach().cpu().numpy()

            m_sc, m_vc, m_tp, m_sp = _calc_scalar(), _calc_vector(), _calc_temporal(), _calc_spectral()
            m_hybrid = 0.5 * (m_sp + m_tp)
            proto_stack = torch.stack([m_sc, m_tp, m_sp, m_vc, m_hybrid], dim=2)
            mixed = (proto_stack * probs.view(bsz, 1, 5, 1)).sum(dim=2)

            wire_costs = torch.tensor(
                [PROTOCOL_WIRE_BITS[p] * (self.quantize_bits / 16.0) for p in self.protocol_names],
                device=h.device,
                dtype=torch.float32,
            )
            energy_costs = torch.tensor(
                [PROTOCOL_ENERGY_PJ[p] * (self.quantize_bits / 16.0) for p in self.protocol_names],
                device=h.device,
                dtype=torch.float32,
            )
            exp_bits = (probs * wire_costs.unsqueeze(0)).sum(dim=-1).mean()
            exp_energy = (probs * energy_costs.unsqueeze(0)).sum(dim=-1).mean()
            bits_per_step = float(exp_bits.detach().item())
            energy_pj = float(exp_energy.detach().item())
        else:
            raise ValueError(f"Unknown mixer_mode: {mode}")

        # Residual leaky integration + LayerNorm + optional bounded neuromodulatory pulse
        h_cand = self.norm(0.55 * h + 0.45 * torch.tanh(mixed))
        surprise_scalar = (h - h_prev).abs().mean(dim=(1, 2)).unsqueeze(-1)
        h_out, phase_out, pulse_info = self.pulse_gate(h_cand, phase_next, surprise_signal=surprise_scalar)

        # Differentiable resource cost tensor for bandwidth/energy-penalized training (H5)
        if proto_probs_tensor is not None:
            w_t = torch.tensor(
                [PROTOCOL_WIRE_BITS[p] * (self.quantize_bits / 16.0) for p in self.protocol_names],
                device=h.device,
            )
            resource_penalty = (proto_probs_tensor * w_t.unsqueeze(0)).sum(dim=-1).mean() / max(1.0, self.wire_budget_bits)
        else:
            resource_penalty = torch.tensor(bits_per_step / max(1.0, self.wire_budget_bits), device=h.device)

        telemetry = {
            "bits_per_step": round(bits_per_step, 3),
            "energy_pj_per_step": round(energy_pj, 3),
            "sync_order_r": round(self.last_sync_r, 4),
            "resource_penalty": resource_penalty,
            "protocol_probs": self.last_protocol_probs.tolist(),
            **pulse_info,
        }
        return h_out, phase_out, h, telemetry


class InterConnectomeAdapter(nn.Module):
    """Cross-connectome bridge preserving conduction timing, phase alignment, Dale's Law signs & provenance.

    Explicitly contrasted against `naive_concat=True` (simple vector concatenation without timing/phase
    calibration or provenance embeddings).
    """

    def __init__(
        self,
        donor_dim: int,
        recipient_dim: int,
        num_grafts: int = 2,
        naive_concat: bool = False,
    ) -> None:
        super().__init__()
        self.donor_dim = int(donor_dim)
        self.recipient_dim = int(recipient_dim)
        self.num_grafts = int(num_grafts)
        self.naive_concat = bool(naive_concat)

        if self.naive_concat:
            self.concat_proj = nn.Linear(self.donor_dim * self.num_grafts, self.recipient_dim)
        else:
            self.provenance_emb = nn.Embedding(self.num_grafts, self.recipient_dim)
            # Enforce Dale's Law presynaptic sign separation: W_eff = softplus(W_raw) * sign
            self.w_raw = nn.Parameter(torch.randn(self.num_grafts, self.donor_dim, self.recipient_dim) * 0.1)
            dale_signs = torch.ones(self.donor_dim)
            dale_signs[int(0.8 * self.donor_dim) :] = -1.0
            self.register_buffer("dale_signs", dale_signs)
            self.delay_phase_comp = nn.Parameter(torch.zeros(self.num_grafts, 1))
            self.uncertainty_gate = nn.Linear(2, 1)

    def forward(
        self,
        graft_signals: List[torch.Tensor],
        graft_phases: List[torch.Tensor],
        graft_delays: List[float],
        graft_uncertainties: List[float],
    ) -> torch.Tensor:
        """Fuse signals from multiple donor connectomes into recipient space."""
        if self.naive_concat:
            # Naive baseline: drops phase, delay compensation, uncertainty, and provenance identity
            cat = torch.cat(graft_signals, dim=-1)
            return torch.tanh(self.concat_proj(cat))

        fused = torch.zeros(graft_signals[0].shape[0], self.recipient_dim, device=graft_signals[0].device)
        ref_phase = graft_phases[0]
        for gid, (sig, phi, dly, unc) in enumerate(zip(graft_signals, graft_phases, graft_delays, graft_uncertainties)):
            w_signed = F.softplus(self.w_raw[gid]) * self.dale_signs.view(-1, 1)
            proj = torch.matmul(sig, w_signed)
            # Compensate conduction delay phase lag & compute non-negative CTC alignment
            comp_phi = phi - float(dly) * 0.25 + self.delay_phase_comp[gid]
            ctc = 0.5 * (1.0 + torch.cos(comp_phi - ref_phase))  # (B, 1) in [0, 1]
            u_feat = torch.tensor([[float(unc), float(dly) * 0.1]], device=sig.device, dtype=torch.float32).expand(sig.shape[0], 2)
            rel_weight = torch.sigmoid(self.uncertainty_gate(u_feat))
            prov = self.provenance_emb(torch.tensor(gid, device=sig.device)).unsqueeze(0)
            fused = fused + rel_weight * ctc * (proj + 0.15 * prov)
        return torch.tanh(fused)

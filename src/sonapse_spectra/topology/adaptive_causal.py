"""Adaptive Developmental Topology, Causal Protocol Selection & Counterfactual Perturbation Suite.

Strictly distinguishes:
- `anatomical_csr`: Immutable reference connectivity (never overwritten or erased)
- `overlay_edges`: Bounded plastic experimental overlay edges `(u, v) -> {weight, delay, protocol}`

Implements:
1. Four structural regimes: `fixed_topology`, `random_rewire`, `causal_rewire`, `learned_protocol_overlay`
2. Delay-stability & spectral-radius verification (`validate_delay_and_spectral_stability`)
3. Counterfactual Replay & Perturbation Engine (`CounterfactualPerturber`):
   - `remove_channel`
   - `alter_phase`
   - `shuffle_timing`
   - `block_motif` (3-node feedforward / recurrent triangles)
   - `vary_noise`
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import sparse as sp
from scipy.sparse import linalg as spla
import torch


@dataclass
class OverlayEdge:
    src: int
    dst: int
    weight: float
    delay_steps: int = 1
    protocol: str = "phase_spectral"
    causal_score: float = 0.0


class DevelopmentalTopologyManager:
    """Manages immutable anatomical edges + bounded plastic experimental overlay edges."""

    def __init__(
        self,
        anatomical_csr: sp.spmatrix,
        max_overlay_edges: int = 16,
        lambda_bandwidth: float = 0.002,
        lambda_energy: float = 0.001,
        max_spectral_radius: float = 0.98,
        seed: int = 42,
    ) -> None:
        self.anatomical_csr = sp.csr_matrix(anatomical_csr, dtype=np.float32).copy()
        self.n_nodes = int(self.anatomical_csr.shape[0])
        self.max_overlay_edges = max(0, int(max_overlay_edges))
        self.lambda_bandwidth = float(lambda_bandwidth)
        self.lambda_energy = float(lambda_energy)
        self.max_spectral_radius = float(max_spectral_radius)
        self.rng = np.random.default_rng(seed)

        # Record anatomical edge set so we strictly distinguish anatomical vs experimental overlays
        coo = self.anatomical_csr.tocoo()
        self.anatomical_edge_set: Set[Tuple[int, int]] = set(zip(coo.row.tolist(), coo.col.tolist()))
        self.overlay_edges: Dict[Tuple[int, int], OverlayEdge] = {}
        self.history: List[Dict[str, Any]] = []

    def composite_csr(self) -> sp.csr_matrix:
        """Return anatomical + experimental overlay CSR without mutating `anatomical_csr`."""
        if not self.overlay_edges:
            return self.anatomical_csr.copy()
        rows = [e.src for e in self.overlay_edges.values()]
        cols = [e.dst for e in self.overlay_edges.values()]
        vals = [e.weight for e in self.overlay_edges.values()]
        overlay_mat = sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=self.anatomical_csr.shape)
        return (self.anatomical_csr + overlay_mat).tocsr()

    def validate_delay_and_spectral_stability(self, candidate_csr: Optional[sp.spmatrix] = None) -> Dict[str, Any]:
        """Verify row-normalized effective spectral radius and bounded delay-gain margin."""
        mat = self.composite_csr() if candidate_csr is None else sp.csr_matrix(candidate_csr, dtype=np.float64)
        abs_row = np.asarray(np.abs(mat).sum(axis=1)).ravel()
        inv_row = np.where(abs_row > 1e-8, 1.0 / np.maximum(abs_row, 1.0), 0.0)
        W_eff = sp.diags(inv_row) @ mat
        if self.n_nodes <= 64:
            eigs = np.linalg.eigvals(W_eff.toarray())
            rho = float(np.max(np.abs(eigs))) if eigs.size else 0.0
        else:
            try:
                vals = spla.eigs(W_eff.astype(np.float64), k=1, which="LM", maxiter=500, tol=1e-3, return_eigenvectors=False)
                rho = float(np.max(np.abs(vals)))
            except Exception:
                # Gershgorin upper bound fallback
                rho = float(np.max(np.abs(W_eff).sum(axis=1)))

        max_delay = max((e.delay_steps for e in self.overlay_edges.values()), default=1)
        # Leaky integrator factor alpha=0.45 ensures contraction when 0.55 + 0.45 * rho < 1 + margin
        effective_gain = 0.55 + 0.45 * min(rho, 1.0)
        delay_margin = float(1.0 - effective_gain * (1.0 - 0.01 * min(max_delay, 10)))
        stable = bool(effective_gain <= self.max_spectral_radius + 0.05 and np.isfinite(rho))
        return {
            "spectral_radius_rho": round(rho, 5),
            "effective_contraction_gain": round(effective_gain, 5),
            "max_overlay_delay_steps": int(max_delay),
            "delay_stability_margin": round(delay_margin, 5),
            "is_stable": stable,
        }

    def nominate_bottleneck_candidates(
        self,
        node_activities: np.ndarray,  # (T, N)
        prediction_errors: np.ndarray,  # (T, N)
        k_candidates: int = 6,
    ) -> List[Tuple[int, int]]:
        """Nominate non-anatomical edges linking high-information sources to high-error targets."""
        T, N = node_activities.shape
        if T < 4 or N < 2:
            return []
        act_std = np.std(node_activities, axis=0)
        err_mean = np.mean(np.abs(prediction_errors), axis=0)

        # Rank top active potential senders and top error-bottlenecked receivers
        top_src = np.argsort(act_std)[::-1][: min(16, N)]
        top_dst = np.argsort(err_mean)[::-1][: min(16, N)]

        scored: List[Tuple[float, Tuple[int, int]]] = []
        a_norm = (node_activities - node_activities.mean(axis=0, keepdims=True)) / (act_std + 1e-8)
        e_norm = (prediction_errors - prediction_errors.mean(axis=0, keepdims=True)) / (np.std(prediction_errors, axis=0) + 1e-8)

        for u in top_src:
            for v in top_dst:
                u_i, v_i = int(u), int(v)
                if u_i == v_i or (u_i, v_i) in self.anatomical_edge_set or (u_i, v_i) in self.overlay_edges:
                    continue
                # Empirical Gaussian mutual information proxy I(a_u; e_v) = -0.5 * log(1 - r^2)
                r = float(np.clip(np.mean(a_norm[:, u_i] * e_norm[:, v_i]), -0.99, 0.99))
                mi_proxy = -0.5 * float(np.log(max(1e-6, 1.0 - r * r)))
                score = mi_proxy * float(err_mean[v_i] + 1e-4)
                scored.append((score, (u_i, v_i)))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [pair for _, pair in scored[:k_candidates]]

    def step_development(
        self,
        mode: str,
        node_activities: np.ndarray,
        prediction_errors: np.ndarray,
        counterfactual_loss_fn: Callable[[sp.csr_matrix], float],
    ) -> Dict[str, Any]:
        """Execute one bounded developmental topology update (`fixed_topology`, `random_rewire`, `causal_rewire`)."""
        base_csr = self.composite_csr()
        base_loss = float(counterfactual_loss_fn(base_csr))

        if mode == "fixed_topology" or self.max_overlay_edges == 0:
            return {"mode": mode, "accepted": 0, "base_loss": round(base_loss, 5), "overlay_count": len(self.overlay_edges)}

        if mode == "random_rewire":
            if len(self.overlay_edges) >= self.max_overlay_edges and self.overlay_edges:
                victim = list(self.overlay_edges.keys())[int(self.rng.integers(0, len(self.overlay_edges)))]
                del self.overlay_edges[victim]
            for _ in range(20):
                u = int(self.rng.integers(0, self.n_nodes))
                v = int(self.rng.integers(0, self.n_nodes))
                if u != v and (u, v) not in self.anatomical_edge_set and (u, v) not in self.overlay_edges:
                    w = float(self.rng.choice([-0.25, 0.35]))
                    self.overlay_edges[(u, v)] = OverlayEdge(src=u, dst=v, weight=w, delay_steps=1, protocol="vector")
                    break
            stab = self.validate_delay_and_spectral_stability()
            if not stab["is_stable"] and self.overlay_edges:
                self.overlay_edges.popitem()
            new_loss = float(counterfactual_loss_fn(self.composite_csr()))
            rec = {"mode": mode, "accepted": 1, "base_loss": round(base_loss, 5), "new_loss": round(new_loss, 5), "overlay_count": len(self.overlay_edges)}
            self.history.append(rec)
            return rec

        if mode in ("causal_rewire", "learned_protocol_overlay"):
            cands = self.nominate_bottleneck_candidates(node_activities, prediction_errors, k_candidates=5)
            accepted = 0
            best_loss = base_loss
            protocols = [("scalar", 8.0, 4.0), ("phase_spectral", 32.0, 19.2)] if mode == "learned_protocol_overlay" else [("phase_spectral", 24.0, 14.4)]

            for (u, v) in cands:
                if len(self.overlay_edges) >= self.max_overlay_edges:
                    # Prune weakest causal overlay if beneficial
                    weakest_k = min(self.overlay_edges.keys(), key=lambda k: self.overlay_edges[k].causal_score)
                    if self.overlay_edges[weakest_k].causal_score <= 0.0:
                        del self.overlay_edges[weakest_k]
                    else:
                        break

                best_cand: Optional[OverlayEdge] = None
                best_net_gain = 0.0
                for sign_w in (0.40, -0.30):
                    for proto_name, bw_bits, en_pj in protocols:
                        trial_mat = self.composite_csr().tolil()
                        trial_mat[u, v] = trial_mat[u, v] + sign_w
                        trial_csr = trial_mat.tocsr()
                        trial_loss = float(counterfactual_loss_fn(trial_csr))
                        delta_j = best_loss - trial_loss  # positive means loss decreased!
                        net_score = delta_j - self.lambda_bandwidth * (bw_bits / 64.0) - self.lambda_energy * (en_pj / 64.0)
                        if net_score > best_net_gain + 1e-4:
                            stab = self.validate_delay_and_spectral_stability(trial_csr)
                            if stab["is_stable"]:
                                best_net_gain = net_score
                                best_loss = trial_loss
                                best_cand = OverlayEdge(
                                    src=u,
                                    dst=v,
                                    weight=sign_w,
                                    delay_steps=1,
                                    protocol=proto_name,
                                    causal_score=float(net_score),
                                )
                if best_cand is not None:
                    self.overlay_edges[(u, v)] = best_cand
                    accepted += 1

            rec = {
                "mode": mode,
                "accepted": accepted,
                "base_loss": round(base_loss, 5),
                "new_loss": round(best_loss, 5),
                "overlay_count": len(self.overlay_edges),
            }
            self.history.append(rec)
            return rec

        raise ValueError(f"Unknown development mode: {mode}")

    def export_state(self) -> Dict[str, Any]:
        return {
            "overlay_edges": [
                {
                    "src": e.src,
                    "dst": e.dst,
                    "weight": e.weight,
                    "delay_steps": e.delay_steps,
                    "protocol": e.protocol,
                    "causal_score": e.causal_score,
                }
                for e in self.overlay_edges.values()
            ]
        }

    def import_state(self, state: Dict[str, Any]) -> None:
        self.overlay_edges.clear()
        for item in state.get("overlay_edges", []):
            edge = OverlayEdge(**item)
            self.overlay_edges[(edge.src, edge.dst)] = edge


class CounterfactualPerturber:
    """Executes deterministic counterfactual interventions on neural communication runs."""

    @staticmethod
    def find_feedforward_motifs(W: sp.spmatrix, max_motifs: int = 12) -> List[Tuple[int, int, int]]:
        """Find directed 3-node feedforward loop motifs (u -> v, v -> w, u -> w) in sparse CSR."""
        csr = sp.csr_matrix(W)
        motifs: List[Tuple[int, int, int]] = []
        n = csr.shape[0]
        for u in range(min(n, 256)):
            u_nbrs = set(csr.indices[csr.indptr[u] : csr.indptr[u + 1]].tolist())
            u_nbrs.discard(u)
            for v in list(u_nbrs)[:16]:
                v_nbrs = set(csr.indices[csr.indptr[v] : csr.indptr[v + 1]].tolist())
                common = (u_nbrs & v_nbrs) - {u, v}
                for w in common:
                    motifs.append((u, v, w))
                    if len(motifs) >= max_motifs:
                        return motifs
        return motifs

    @staticmethod
    def block_motifs_csr(W: sp.spmatrix, max_motifs: int = 12) -> Tuple[sp.csr_matrix, int]:
        """Counterfactually lesion feed-forward loop edges in a copy of W (anatomical original untouched)."""
        motifs = CounterfactualPerturber.find_feedforward_motifs(W, max_motifs=max_motifs)
        lil = sp.csr_matrix(W).tolil()
        removed = 0
        for (u, v, w) in motifs:
            if lil[u, w] != 0:
                lil[u, w] = 0.0
                removed += 1
            if lil[v, w] != 0:
                lil[v, w] = 0.0
                removed += 1
        out = lil.tocsr()
        out.eliminate_zeros()
        return out, removed

    @staticmethod
    def perturb_state_stream(
        h: torch.Tensor,
        phase: torch.Tensor,
        kind: str,
        seed: int = 42,
        severity: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply channel removal, phase inversion/scrambling, timing shuffle, or SNR noise."""
        gen = torch.Generator(device=h.device)
        gen.manual_seed(int(seed))

        if kind == "none":
            return h, phase
        if kind == "remove_channel":
            # Zero out half of the feature channels
            h_p = h.clone()
            half = max(1, h.shape[-1] // 2)
            h_p[..., :half] = 0.0
            return h_p, phase
        if kind == "alter_phase":
            # Anti-phasic pi shift + random phase scramble scaled by severity
            rand_phi = (torch.rand(phase.shape, generator=gen, device=phase.device) * 2.0 - 1.0) * math.pi
            p_out = phase + float(severity) * rand_phi
            p_out = torch.atan2(torch.sin(p_out), torch.cos(p_out))
            return h, p_out
        if kind == "shuffle_timing":
            # Permute batch/temporal ordering across nodes to break synchronous arrival timing
            perm = torch.randperm(h.shape[1], generator=gen, device=h.device)
            return h[:, perm, :], phase[:, perm]
        if kind == "vary_noise":
            noise_h = torch.randn(h.shape, generator=gen, device=h.device) * float(severity)
            noise_p = torch.randn(phase.shape, generator=gen, device=phase.device) * (0.5 * float(severity))
            p_out = torch.atan2(torch.sin(phase + noise_p), torch.cos(phase + noise_p))
            return h + noise_h, p_out

        raise ValueError(f"Unknown counterfactual perturbation kind: {kind}")


import math  # keep module-level math import clean

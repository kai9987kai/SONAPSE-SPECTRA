"""4D Perception Benchmark Suite in Two Distinct Mathematical Senses (Sense A & Sense B).

Scientific Scope & Explicit Non-Claims:
- Sense A (`3D + Time`): Spatiotemporal motion prediction through 3D spatial occlusion slabs
  and asynchronous multimodal temporal event ordering.
- Sense B (`4 Spatial Coordinates (x, y, z, w) in R^4`): Strictly a synthetic mathematical
  environment with deterministic 4D polytopes (8-cell Tesseract, 16-cell Orthoplex, 24-cell),
  exact SO(4) Givens-plane single & Clifford isoclinic double rotations, 4D depth occlusion,
  and partial lower-dimensional observations (3D perspective projections + 3D hyperplane slices
  `w in [w0 - delta, w0 + delta]`).
- NO claim is made that any biological nervous system naturally senses a fourth spatial coordinate.
- All compared neural architectures receive IDENTICAL lower-dimensional projected/sliced observations.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from sonapse_spectra.mixers.signal_mixer import SpectralConnectomeMixer


# ==============================================================================
# 1. EXACT 4D POLYTOPES & SO(4) GEOMETRY
# ==============================================================================

SO4_PLANES: Tuple[Tuple[int, int], ...] = (
    (0, 1),  # xy
    (0, 2),  # xz
    (0, 3),  # xw (rotates into hidden 4th spatial coordinate w)
    (1, 2),  # yz
    (1, 3),  # yw (rotates into hidden 4th spatial coordinate w)
    (2, 3),  # zw (rotates into hidden 4th spatial coordinate w)
)


def make_polytope_4d(kind: str = "tesseract") -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Return deterministic vertices (V, 4) and edge list for canonical regular 4-polytopes."""
    if kind == "tesseract":
        # 8-cell: 16 vertices (+/-1, +/-1, +/-1, +/-1), 32 edges (Hamming distance 1)
        verts = np.array(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=np.float32) * 0.75
        edges = []
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                if np.sum(np.abs(verts[i] - verts[j]) > 1e-5) == 1:
                    edges.append((i, j))
        return verts, edges

    if kind == "orthoplex16":
        # 16-cell: 8 vertices (+/- e_k), 24 edges
        verts_l = []
        for axis in range(4):
            for sgn in (-1.2, 1.2):
                v = np.zeros(4, dtype=np.float32)
                v[axis] = sgn
                verts_l.append(v)
        verts = np.stack(verts_l, axis=0)
        edges = []
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                if not np.allclose(verts[i], -verts[j]):
                    edges.append((i, j))
        return verts, edges

    if kind == "cell24":
        # 24-cell: 24 vertices (permutations of (+/-1, +/-1, 0, 0)), 96 edges
        verts_set = set()
        for axes in itertools.combinations(range(4), 2):
            for s1, s2 in itertools.product([-1.0, 1.0], repeat=2):
                v = [0.0, 0.0, 0.0, 0.0]
                v[axes[0]] = s1
                v[axes[1]] = s2
                verts_set.add(tuple(v))
        verts = np.array(sorted(verts_set), dtype=np.float32)
        edges = []
        for i in range(len(verts)):
            for j in range(i + 1, len(verts)):
                if abs(float(np.linalg.norm(verts[i] - verts[j])) - math.sqrt(2.0)) < 1e-4:
                    edges.append((i, j))
        return verts, edges

    raise ValueError(f"Unknown 4D polytope kind: {kind}")


def so4_rotation_matrix(angles6: np.ndarray) -> np.ndarray:
    """Construct exact orthogonal 4x4 matrix R in SO(4) (det R = +1, R^T R = I_4) from 6 Givens angles."""
    R = np.eye(4, dtype=np.float32)
    for idx, (i, j) in enumerate(SO4_PLANES):
        theta = float(angles6[idx])
        if abs(theta) < 1e-12:
            continue
        G = np.eye(4, dtype=np.float32)
        c, s = math.cos(theta), math.sin(theta)
        G[i, i] = c
        G[j, j] = c
        G[i, j] = -s
        G[j, i] = s
        R = G @ R
    return R


def observe_4d_via_projection_and_slice(
    points4d: np.ndarray,  # (K, 4)
    slice_w0: float = 0.0,
    slice_thickness: float = 0.55,
    camera_w_dist: float = 3.2,
    occluder_w_threshold: float = -0.35,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Project R^4 -> R^3 perspective + hyperplane slice with 4D w-occlusion.

    Crucially, raw hidden coordinate `w` is NEVER included in the returned observation vector!
    Only 3D projected coordinates `(x_p, y_p, z_p)`, occlusion visibility mask, and 3D slice
    intersection intensity `exp(-((w - w0)/sigma)^2)` are exposed.
    """
    x, y, z, w = points4d[:, 0], points4d[:, 1], points4d[:, 2], points4d[:, 3]
    denom = np.maximum(0.6, camera_w_dist - w)
    proj3d = np.stack([x / denom, y / denom, z / denom], axis=-1).astype(np.float32)

    # 4D hyper-occluder attenuates vertices lying behind w < occluder_w_threshold near central x,y
    central_xy = (np.abs(x) < 0.65) & (np.abs(y) < 0.65)
    occluded = central_xy & (w < occluder_w_threshold)
    visibility = np.where(occluded, 0.15, 1.0).astype(np.float32)
    proj3d_obs = proj3d * visibility[:, None]

    # Hyperplane slice sensor at w = slice_w0 (analogous to a 2D plane slicing a 3D CT volume)
    slice_intensity = np.exp(-0.5 * ((w - slice_w0) / max(0.1, slice_thickness)) ** 2).astype(np.float32)
    slice_xyz = proj3d * slice_intensity[:, None]

    obs_vec = np.concatenate(
        [proj3d_obs.reshape(-1), visibility, slice_intensity, slice_xyz.mean(axis=0)],
        axis=0,
    ).astype(np.float32)
    aux = {
        "proj3d": proj3d_obs,
        "visibility": visibility,
        "slice_intensity": slice_intensity,
        "true_w": w.copy(),
    }
    return obs_vec, aux


# ==============================================================================
# 2. SYNTHETIC DATASET GENERATORS FOR SENSE A (3D+TIME) & SENSE B (R^4 SPATIAL)
# ==============================================================================

def generate_sense_a_3d_time_dataset(
    n_samples: int,
    seq_len: int = 10,
    seed: int = 101,
) -> Dict[str, torch.Tensor]:
    """Generate Sense A (3D Space + Time) occluded motion prediction + multimodal temporal ordering."""
    rng = np.random.default_rng(seed)
    # 2 interacting 3D bodies + asynchronous auditory/visual/proprioceptive timing pulses
    # Observation per step: [body1_vis_xyz(3), body2_vis_xyz(3), occluded_flag(1),
    #                        delayed_audio_pulse(2), delayed_vis_pulse(2), proprio_vel(3)] = 14 dims
    obs_list = []
    target_future_xyz = []
    target_order_cls = []

    for _ in range(n_samples):
        pos1 = rng.uniform(-1.2, 1.2, size=3).astype(np.float32)
        vel1 = rng.uniform(-0.35, 0.35, size=3).astype(np.float32)
        omega_orb = float(rng.uniform(0.35, 0.85))
        phase0 = float(rng.uniform(-math.pi, math.pi))

        # Event A (audio) vs Event B (visual) true emission steps + variable axonal conduction delays
        t_event_a = int(rng.integers(2, seq_len - 3))
        delta_order = int(rng.choice([-2, -1, 1, 2]))  # <0: A before B (class 0), >0: B before A (class 1)
        t_event_b = min(max(1, t_event_a + delta_order), seq_len - 2)
        order_label = 0 if t_event_a < t_event_b else 1

        # Known axonal channel delay metadata vs arrival pulse
        delay_a = 2
        delay_b = 1

        seq_obs = np.zeros((seq_len, 14), dtype=np.float32)
        for t in range(seq_len):
            pos1 = pos1 + vel1
            # Soft reflective arena walls
            for d in range(3):
                if abs(pos1[d]) > 1.5:
                    vel1[d] *= -1.0
                    pos1[d] = float(np.clip(pos1[d], -1.5, 1.5))

            ang = phase0 + omega_orb * t
            pos2 = np.array([math.cos(ang), math.sin(ang), 0.5 * math.sin(2.0 * ang)], dtype=np.float32)

            # Occlusion zone: when pos1[0] in [-0.35, 0.35], direct visual coordinates are zeroed!
            occ = 1.0 if abs(float(pos1[0])) < 0.35 else 0.0
            vis1 = np.zeros(3, dtype=np.float32) if occ > 0.5 else pos1
            vis2 = pos2 * (1.0 - 0.5 * occ)

            aud_arr = 1.0 if t == min(seq_len - 1, t_event_a + delay_a) else 0.0
            vis_arr = 1.0 if t == min(seq_len - 1, t_event_b + delay_b) else 0.0

            seq_obs[t, 0:3] = vis1
            seq_obs[t, 3:6] = vis2
            seq_obs[t, 6] = occ
            seq_obs[t, 7:9] = [aud_arr, float(delay_a) * 0.25]
            seq_obs[t, 9:11] = [vis_arr, float(delay_b) * 0.25]
            seq_obs[t, 11:14] = vel1 * (1.0 - 0.7 * occ) + rng.normal(0.0, 0.02, size=3)

        # Target: 2-step ahead true unoccluded 3D position of body1 + relative 3D offset to body2
        fut_pos1 = pos1 + 2.0 * vel1
        fut_ang = phase0 + omega_orb * (seq_len + 1)
        fut_pos2 = np.array([math.cos(fut_ang), math.sin(fut_ang), 0.5 * math.sin(2.0 * fut_ang)], dtype=np.float32)
        target_vec = np.concatenate([fut_pos1, fut_pos1 - fut_pos2], axis=0).astype(np.float32)

        obs_list.append(seq_obs)
        target_future_xyz.append(target_vec)
        target_order_cls.append(order_label)

    return {
        "obs": torch.tensor(np.stack(obs_list), dtype=torch.float32),               # (N, T, 14)
        "target_traj": torch.tensor(np.stack(target_future_xyz), dtype=torch.float32),  # (N, 6)
        "target_order": torch.tensor(np.array(target_order_cls), dtype=torch.long),     # (N,)
    }


def generate_sense_b_4d_spatial_dataset(
    n_samples: int,
    seq_len: int = 8,
    seed: int = 101,
) -> Dict[str, torch.Tensor]:
    """Generate Sense B (R^4 four spatial coordinates) hidden-w inference, SO(4) rotation & 4D bypass."""
    rng = np.random.default_rng(seed)
    base_verts, _ = make_polytope_4d("orthoplex16")  # 8 canonical 4D vertices -> compact, exact SO(4) geometry
    # Per-step observation from 8 vertices: 8*3(24) + 8(vis) + 8(slice) + 3(mean_slice) + 3(agent_xyz_proj) = 46 dims
    obs_list = []
    target_hidden_w_and_next = []
    target_bypass_action = []

    for _ in range(n_samples):
        center4d = rng.uniform(-0.8, 0.8, size=4).astype(np.float32)
        vel4d = rng.uniform(-0.18, 0.18, size=4).astype(np.float32)
        # Include genuine SO(4) double rotation (e.g., simultaneous xy + zw or xw + yz angular velocity!)
        omega6 = rng.uniform(-0.32, 0.32, size=6).astype(np.float32)
        angles = rng.uniform(-0.5, 0.5, size=6).astype(np.float32)

        # Agent starting in 4D bypass puzzle: wall blocks x in [-0.35, 0.35] when |w| < 0.55
        agent_pos4 = np.array([-1.2, rng.uniform(-0.5, 0.5), 0.0, rng.uniform(-0.4, 0.4)], dtype=np.float32)
        goal_pos4 = np.array([1.2, 0.0, 0.0, float(rng.choice([-0.85, 0.85]))], dtype=np.float32)

        seq_obs = np.zeros((seq_len, 46), dtype=np.float32)
        for t in range(seq_len):
            angles = angles + omega6
            center4d = center4d + vel4d
            R = so4_rotation_matrix(angles)
            pts4 = (base_verts @ R.T) + center4d[None, :]

            # Sweep hyperplane slice w0 deterministically over time so temporal integration can triangulate w!
            slice_w0 = 0.85 * math.sin(2.0 * math.pi * t / float(seq_len))
            obs_p, _ = observe_4d_via_projection_and_slice(pts4, slice_w0=slice_w0)

            # Agent's own 3D projected displacement toward goal (without raw w!)
            rel_xyz = goal_pos4[:3] - agent_pos4[:3]
            seq_obs[t, :43] = obs_p
            seq_obs[t, 43:46] = rel_xyz

        # Optimal 4D navigation action: move +x while steering w toward goal_pos4[3] (+/- 0.85) to clear |w|<0.55 barrier!
        next_angles = angles + omega6
        next_center4 = center4d + vel4d
        next_R = so4_rotation_matrix(next_angles)
        next_pts4 = (base_verts @ next_R.T) + next_center4[None, :]

        # Predict: [hidden center_w, hidden vel_w, xw+yw+zw rotation energy, next_pts4[0] (4 coords)] = 7 dims
        rot_w_energy = float(np.linalg.norm(omega6[[2, 4, 5]]))
        target_vec = np.concatenate(
            [
                np.array([next_center4[3], vel4d[3], rot_w_energy], dtype=np.float32),
                next_pts4[0].astype(np.float32),
            ],
            axis=0,
        )
        # 4D control vector to bypass hyperwall and align with goal in R^4
        opt_act4 = goal_pos4 - agent_pos4
        opt_act4 = opt_act4 / max(1e-6, float(np.linalg.norm(opt_act4)))

        obs_list.append(seq_obs)
        target_hidden_w_and_next.append(target_vec)
        target_bypass_action.append(opt_act4.astype(np.float32))

    return {
        "obs": torch.tensor(np.stack(obs_list), dtype=torch.float32),                       # (N, T, 46)
        "target_state4d": torch.tensor(np.stack(target_hidden_w_and_next), dtype=torch.float32),  # (N, 7)
        "target_nav4d": torch.tensor(np.stack(target_bypass_action), dtype=torch.float32),        # (N, 4)
    }


# ==============================================================================
# 3. COMPARTMENTED GEOMETRIC VS FLAT REPRESENTATION MODELS
# ==============================================================================

class SpatiotemporalPerceptionModel(nn.Module):
    """Graph-coupled perception network comparing Compartmented Geometric vs Flat representations."""

    def __init__(
        self,
        obs_dim: int,
        out_dim: int,
        aux_classes: int = 0,
        num_nodes: int = 16,
        channels: int = 16,
        mixer_mode: str = "C5_adaptive_mixer",
        compartmented: bool = True,
        quantize_bits: int = 32,
        wire_budget_bits: float = 256.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.out_dim = int(out_dim)
        self.aux_classes = int(aux_classes)
        self.num_nodes = int(num_nodes)
        self.channels = int(channels)
        self.compartmented = bool(compartmented)

        # Build modular directed signed 5-compartment ring-hub graph
        rng = np.random.default_rng(seed)
        W = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        for i in range(self.num_nodes):
            W[i, (i + 1) % self.num_nodes] = 0.75
            W[i, (i + 3) % self.num_nodes] = 0.45
            W[(i + 2) % self.num_nodes, i] = -0.25  # inhibitory feedback motif
        W_csr = sp.csr_matrix(W)

        if self.compartmented:
            # 5 dedicated functional compartments:
            # [0: location, 1: direction, 2: time_phase, 3: uncertainty, 4: relational_geometry]
            self.comp_encoders = nn.ModuleList([nn.Linear(self.obs_dim, self.channels) for _ in range(5)])
            node_to_comp = [i % 5 for i in range(self.num_nodes)]
            self.register_buffer("node_comp_idx", torch.tensor(node_to_comp, dtype=torch.long))
        else:
            self.flat_encoder = nn.Linear(self.obs_dim, self.num_nodes * self.channels)

        self.mixer = SpectralConnectomeMixer(
            W_anatomical=W_csr,
            channels=self.channels,
            mixer_mode=mixer_mode,
            quantize_bits=quantize_bits,
            wire_budget_bits=wire_budget_bits,
        )
        self.readout = nn.Sequential(
            nn.Linear(self.num_nodes * self.channels, self.channels * 2),
            nn.SiLU(),
            nn.Linear(self.channels * 2, self.out_dim),
        )
        self.cls_head = nn.Linear(self.num_nodes * self.channels, self.aux_classes) if self.aux_classes > 0 else None

    def forward(self, obs_seq: torch.Tensor, noise_std: float = 0.0) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        """Process temporal sequence `obs_seq` of shape (B, T, obs_dim)."""
        bsz, seq_len, _ = obs_seq.shape
        h = torch.zeros(bsz, self.num_nodes, self.channels, device=obs_seq.device)
        h_prev = torch.zeros_like(h)
        phase = torch.zeros(bsz, self.num_nodes, device=obs_seq.device)
        wave_prev = torch.zeros_like(h)

        bits_acc = 0.0
        energy_acc = 0.0
        sync_acc = 0.0
        pen_acc = torch.tensor(0.0, device=obs_seq.device)

        for t in range(seq_len):
            x_t = obs_seq[:, t, :]
            if self.compartmented:
                comp_feats = torch.stack([enc(x_t) for enc in self.comp_encoders], dim=1)  # (B, 5, C)
                drive = comp_feats[:, self.node_comp_idx, :]  # (B, N, C)
                # Explicit uncertainty-precision modulation from compartment 3 onto relational geometry (comp 4)
                unc_gate = torch.sigmoid(comp_feats[:, 3:4, :])
                drive = drive * (0.7 + 0.3 * unc_gate)
            else:
                drive = self.flat_encoder(x_t).view(bsz, self.num_nodes, self.channels)

            h_in = h + 0.45 * torch.tanh(drive)
            h_next, phase, wave_prev, tele = self.mixer(h_in, h_prev, phase, wave_prev=wave_prev, noise_std=noise_std)
            h_prev = h
            h = h_next
            bits_acc += tele["bits_per_step"]
            energy_acc += tele["energy_pj_per_step"]
            sync_acc += tele["sync_order_r"]
            pen_acc = pen_acc + tele["resource_penalty"]

        flat_h = h.reshape(bsz, self.num_nodes * self.channels)
        pred = self.readout(flat_h)
        cls_logits = self.cls_head(flat_h) if self.cls_head is not None else None
        summary = {
            "bits_per_step": round(bits_acc / seq_len, 3),
            "energy_pj_per_step": round(energy_acc / seq_len, 3),
            "sync_order_r": round(sync_acc / seq_len, 4),
            "resource_penalty": pen_acc / float(seq_len),
            "protocol_probs": tele["protocol_probs"],
        }
        return pred, cls_logits, summary


def export_4d_explorer_frames(num_frames: int = 36) -> Dict[str, Any]:
    """Export deterministic 4D Tesseract & 24-Cell rotation/slice trajectories for interactive dashboard."""
    verts, edges = make_polytope_4d("tesseract")
    frames = []
    for f in range(num_frames):
        t = 2.0 * math.pi * f / float(num_frames)
        # Clifford isoclinic double rotation in xy and xw/zw planes
        angles = np.array([t, 0.35 * t, 0.8 * t, 0.0, 0.5 * t, t], dtype=np.float32)
        R = so4_rotation_matrix(angles)
        pts4 = verts @ R.T
        slice_w0 = 0.75 * math.sin(t)
        _, aux = observe_4d_via_projection_and_slice(pts4, slice_w0=slice_w0)
        frames.append(
            {
                "frame": f,
                "slice_w0": round(slice_w0, 4),
                "proj3d": np.round(aux["proj3d"], 4).tolist(),
                "true_w": np.round(aux["true_w"], 4).tolist(),
                "visibility": np.round(aux["visibility"], 3).tolist(),
                "slice_intensity": np.round(aux["slice_intensity"], 4).tolist(),
            }
        )
    return {
        "polytope": "8-cell Tesseract (16 vertices, 32 edges, R^4 Euclidean geometry)",
        "axes_note": "x,y,z are projected 3D spatial axes; w is the 4th mathematical spatial coordinate (NOT time). Perspective camera at w=+3.2; central hyper-occluder at w<-0.35.",
        "edges": edges,
        "frames": frames,
    }

"""Real Non-Toy Domain Modalities (T5A: RCSB PDB 3D Protein Graphs & T5B: 3D Surface Meshes).

Domain Discipline:
- Never flattens unlike modalities into a fake shared accuracy score!
- Modality A (Real Experimental CC0 PDB Protein Structures): Evaluates held-out proteins
  (`1TEN`, `1A2P`) using native structural-biology metrics:
  1. Backbone Ramachandran dihedral circular MAE in radians (`dihedral_circular_mae_rad`)
  2. 3D C_alpha coordination / burial R^2 (`coordination_r2`)
- Modality B (3D Triangulated Manifold Meshes): Evaluates held-out geometric families
  (twisted bumpy genus-0 & genus-1 surfaces) using native differential-geometry metric:
  discrete mean curvature RMSE (`mesh_curvature_rmse`).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

AA_VOCAB = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_VOCAB)}
# Normalized Kyte-Doolittle hydropathy & sidechain volume/charge descriptors
AA_HYDRO = {
    "ILE": 1.0, "VAL": 0.93, "LEU": 0.84, "PHE": 0.62, "CYS": 0.56, "MET": 0.42, "ALA": 0.40,
    "GLY": -0.09, "THR": -0.16, "SER": -0.18, "TRP": -0.20, "TYR": -0.29, "PRO": -0.36,
    "HIS": -0.71, "GLU": -0.78, "GLN": -0.78, "ASP": -0.78, "ASN": -0.78, "LYS": -0.87, "ARG": -1.0,
}
AA_CHARGE = {"ARG": 1.0, "LYS": 1.0, "HIS": 0.3, "ASP": -1.0, "GLU": -1.0}


def _dihedral_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute signed IUPAC torsion angle in radians [-pi, pi] from 4 3D backbone coordinates."""
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    nrm = float(np.linalg.norm(b1))
    if nrm < 1e-8:
        return 0.0
    b1 = b1 / nrm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return math.atan2(y, x)


def parse_pdb_structure_graph(pdb_path: Path) -> Dict[str, Any]:
    """Parse first chain backbone (N, CA, C) from a real PDB file into a directed signed 3D graph."""
    residues: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    chosen_chain = None

    with pdb_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break  # First NMR/X-ray model only
            if not line.startswith("ATOM  "):
                continue
            atom_name = line[12:16].strip()
            alt_loc = line[16].strip()
            if alt_loc not in ("", "A"):
                continue
            if atom_name not in ("N", "CA", "C"):
                continue
            res_name = line[17:20].strip()
            chain_id = line[21].strip() or "A"
            if chosen_chain is None:
                chosen_chain = chain_id
            if chain_id != chosen_chain:
                continue
            try:
                res_seq = int(line[22:26].strip())
                ins_code = line[26].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            key = (chain_id, res_seq, ins_code)
            entry = residues.setdefault(key, {"res_name": res_name, "atoms": {}})
            entry["atoms"][atom_name] = np.array([x, y, z], dtype=np.float32)

    valid = [v for v in residues.values() if all(a in v["atoms"] for a in ("N", "CA", "C"))]
    n_res = len(valid)
    if n_res < 8:
        raise ValueError(f"Insufficient complete backbone residues ({n_res}) in {pdb_path}")

    ca_coords = np.stack([r["atoms"]["CA"] for r in valid], axis=0)  # (L, 3)
    n_coords = np.stack([r["atoms"]["N"] for r in valid], axis=0)
    c_coords = np.stack([r["atoms"]["C"] for r in valid], axis=0)

    # Node features: 20 one-hot AA + hydropathy + charge + local C_alpha bond lengths/cosine (25 dims)
    # Note: raw 3D coordinates or exact dihedral angles are NOT given in node features; only sequence
    # identity + pairwise C_alpha distance/direction graph!
    feats = np.zeros((n_res, 25), dtype=np.float32)
    phi_angles = np.zeros(n_res, dtype=np.float32)
    psi_angles = np.zeros(n_res, dtype=np.float32)

    for i, r in enumerate(valid):
        aa = r["res_name"]
        if aa in AA_TO_IDX:
            feats[i, AA_TO_IDX[aa]] = 1.0
        feats[i, 20] = AA_HYDRO.get(aa, 0.0)
        feats[i, 21] = AA_CHARGE.get(aa, 0.0)
        feats[i, 22] = float(i) / float(max(1, n_res - 1))  # normalized N->C sequence index
        if 0 < i < n_res - 1:
            u1 = ca_coords[i] - ca_coords[i - 1]
            u2 = ca_coords[i + 1] - ca_coords[i]
            u1 /= max(1e-6, float(np.linalg.norm(u1)))
            u2 /= max(1e-6, float(np.linalg.norm(u2)))
            feats[i, 23] = float(np.dot(u1, u2))  # C_alpha virtual bond bend cosine
            feats[i, 24] = float(np.linalg.norm(ca_coords[i + 1] - ca_coords[i - 1]) / 7.6)

        if i > 0:
            phi_angles[i] = _dihedral_angle(c_coords[i - 1], n_coords[i], ca_coords[i], c_coords[i])
        if i < n_res - 1:
            psi_angles[i] = _dihedral_angle(n_coords[i], ca_coords[i], c_coords[i], n_coords[i + 1])

    # Build directed signed contact + N->C peptide graph (cutoff = 8.0 Angstrom)
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    # 8-A coordination number target (solvent burial proxy)
    coord_num = ((dist < 8.0) & (dist > 0.1)).sum(axis=1).astype(np.float32) / 12.0

    rows, cols, weights = [], [], []
    for i in range(n_res):
        for j in range(n_res):
            if i == j or dist[i, j] >= 8.0:
                continue
            # Directed N->C sequence orientation gives positive forward flow; reverse long-range contacts negative sign
            seq_sep = j - i
            rbf = math.exp(-((float(dist[i, j]) - 3.8) ** 2) / 12.0)
            if seq_sep == 1:
                w = 1.0  # forward peptide bond
            elif seq_sep == -1:
                w = 0.35
            elif seq_sep > 1:
                w = 0.65 * rbf
            else:
                w = -0.45 * rbf  # signed reverse contact encoding backbone orientation
            rows.append(i)
            cols.append(j)
            weights.append(w)

    W_csr = sp.csr_matrix((np.array(weights, dtype=np.float32), (rows, cols)), shape=(n_res, n_res))
    targets = np.stack(
        [np.sin(phi_angles), np.cos(phi_angles), np.sin(psi_angles), np.cos(psi_angles), coord_num],
        axis=-1,
    ).astype(np.float32)

    return {
        "pdb_id": pdb_path.stem.upper(),
        "num_residues": n_res,
        "node_features": torch.tensor(feats, dtype=torch.float32),
        "targets": torch.tensor(targets, dtype=torch.float32),
        "phi_rad": torch.tensor(phi_angles, dtype=torch.float32),
        "psi_rad": torch.tensor(psi_angles, dtype=torch.float32),
        "W_csr": W_csr,
    }


def make_synthetic_protein_fallback(seed: int = 42, n_res: int = 48) -> Dict[str, Any]:
    """Offline fallback alpha-beta chain when running with `--offline` and no PDB cache."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * math.pi, n_res, dtype=np.float32)
    ca = np.stack([2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * np.arange(n_res, dtype=np.float32)], axis=-1)
    feats = rng.uniform(-0.5, 0.5, size=(n_res, 25)).astype(np.float32)
    phi = -1.05 + 0.25 * np.sin(t)
    psi = -0.82 + 0.25 * np.cos(t)
    dist = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    coord = ((dist < 8.0) & (dist > 0.1)).sum(axis=1).astype(np.float32) / 12.0
    W = np.where((dist < 8.0) & (dist > 0.1), np.exp(-dist / 5.0), 0.0).astype(np.float32)
    targets = np.stack([np.sin(phi), np.cos(phi), np.sin(psi), np.cos(psi), coord], axis=-1).astype(np.float32)
    return {
        "pdb_id": f"SYN_{seed}",
        "num_residues": n_res,
        "node_features": torch.tensor(feats, dtype=torch.float32),
        "targets": torch.tensor(targets, dtype=torch.float32),
        "phi_rad": torch.tensor(phi, dtype=torch.float32),
        "psi_rad": torch.tensor(psi, dtype=torch.float32),
        "W_csr": sp.csr_matrix(W),
    }


def load_protein_splits(root_dir: Path, force_offline: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """Load train (8), val (2), and sealed held-out test (`1TEN`, `1A2P`) PDB protein graphs."""
    pdb_dir = Path(root_dir) / "data" / "external" / "rcsb_pdb_cc0"
    train_ids = ["1CRN", "1UBQ", "1L2Y", "1VII", "5PTI", "1SHG", "1PGA", "1ENH"]
    val_ids = ["2CI2", "1CSP"]
    test_ids = ["1TEN", "1A2P"]  # Sealed held-out test structures!

    if not force_offline and all((pdb_dir / f"{pid}.pdb").exists() for pid in train_ids + val_ids + test_ids):
        return {
            "source_kind": "verified_rcsb_pdb_cc0",
            "train": [parse_pdb_structure_graph(pdb_dir / f"{pid}.pdb") for pid in train_ids],
            "val": [parse_pdb_structure_graph(pdb_dir / f"{pid}.pdb") for pid in val_ids],
            "test": [parse_pdb_structure_graph(pdb_dir / f"{pid}.pdb") for pid in test_ids],
        }

    return {
        "source_kind": "offline_synthetic_protein_fixture",
        "train": [make_synthetic_protein_fallback(10 + i, 44) for i in range(4)],
        "val": [make_synthetic_protein_fallback(30 + i, 44) for i in range(2)],
        "test": [make_synthetic_protein_fallback(50 + i, 48) for i in range(2)],
    }


def generate_3d_surface_mesh_graph(family: str, seed: int, nu: int = 12, nv: int = 12) -> Dict[str, Any]:
    """Build triangulated 3D manifold mesh graph and discrete mean-curvature ground truth."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    v = np.linspace(0.15, math.pi - 0.15, nv, dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    uu = uu.reshape(-1)
    vv = vv.reshape(-1)
    n_verts = uu.size

    if family == "ellipsoid_train":
        a, b, c = rng.uniform(0.8, 1.5, size=3)
        pos = np.stack([a * np.sin(vv) * np.cos(uu), b * np.sin(vv) * np.sin(uu), c * np.cos(vv)], axis=-1)
    elif family == "torus_val":
        R0, r0 = float(rng.uniform(1.4, 1.8)), float(rng.uniform(0.45, 0.7))
        v2 = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False, dtype=np.float32)
        uu2, vv2 = np.meshgrid(u, v2, indexing="ij")
        uu2, vv2 = uu2.reshape(-1), vv2.reshape(-1)
        pos = np.stack([(R0 + r0 * np.cos(vv2)) * np.cos(uu2), (R0 + r0 * np.cos(vv2)) * np.sin(uu2), r0 * np.sin(vv2)], axis=-1)
    else:
        # Sealed held-out bumpy harmonic surface: r(u, v) = 1 + alpha * sin(3u) * sin(2v)
        amp = float(rng.uniform(0.22, 0.38))
        rad = 1.0 + amp * np.sin(3.0 * uu) * np.sin(2.0 * vv)
        pos = np.stack([rad * np.sin(vv) * np.cos(uu), rad * np.sin(vv) * np.sin(uu), rad * np.cos(vv)], axis=-1)

    pos = pos.astype(np.float32)
    rows, cols, weights = [], [], []
    for i in range(nu):
        for j in range(nv):
            idx = i * nv + j
            nbrs = [((i + 1) % nu) * nv + j, ((i - 1) % nu) * nv + j]
            if j + 1 < nv:
                nbrs.append(i * nv + (j + 1))
            if j - 1 >= 0:
                nbrs.append(i * nv + (j - 1))
            for nb in nbrs:
                d = max(1e-4, float(np.linalg.norm(pos[idx] - pos[nb])))
                rows.append(idx)
                cols.append(nb)
                weights.append(1.0 / d)

    W_csr = sp.csr_matrix((np.array(weights, dtype=np.float32), (rows, cols)), shape=(n_verts, n_verts))
    deg = np.asarray(W_csr.sum(axis=1)).ravel()
    lap_pos = pos - (sp.diags(1.0 / np.maximum(deg, 1e-6)) @ W_csr @ pos)
    mean_curv = np.linalg.norm(lap_pos, axis=-1, keepdims=True).astype(np.float32) * 2.5

    # Node features: noisy vertex positions + normalized degree (must denoise & infer curvature via spectral passing)
    noisy_feats = np.concatenate(
        [pos + rng.normal(0.0, 0.03, size=pos.shape).astype(np.float32), (deg / np.max(deg))[:, None].astype(np.float32)],
        axis=-1,
    )
    return {
        "node_features": torch.tensor(noisy_feats, dtype=torch.float32),
        "targets": torch.tensor(mean_curv, dtype=torch.float32),
        "W_csr": W_csr,
    }


class GraphSignallingPredictor(nn.Module):
    """Variable-topology node-level predictor comparing scalar, vector, and Magnetic spectral signalling."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        channels: int = 24,
        comm_mode: str = "C3_phase_spectral",
        use_undirected_laplacian: bool = False,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.comm_mode = str(comm_mode)
        self.use_undirected_laplacian = bool(use_undirected_laplacian)
        self.num_layers = int(num_layers)

        self.in_proj = nn.Linear(in_dim, self.channels)
        self.phase_proj = nn.Linear(self.channels, 1)
        self.scalar_down = nn.ModuleList([nn.Linear(self.channels, 1) for _ in range(num_layers)])
        self.scalar_up = nn.ModuleList([nn.Linear(1, self.channels) for _ in range(num_layers)])
        self.vec_layers = nn.ModuleList([nn.Linear(self.channels, self.channels) for _ in range(num_layers)])
        self.cheb_re = nn.ModuleList([nn.Linear(self.channels * 3, self.channels) for _ in range(num_layers)])
        self.cheb_im = nn.ModuleList([nn.Linear(self.channels * 3, self.channels) for _ in range(num_layers)])
        self.gates = nn.ModuleList([nn.Linear(self.channels * 2, self.channels) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(self.channels) for _ in range(num_layers)])
        self.out_head = nn.Sequential(
            nn.Linear(self.channels, self.channels),
            nn.SiLU(),
            nn.Linear(self.channels, out_dim),
        )
        self._op_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_operators(self, W_csr: sp.csr_matrix, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = id(W_csr)
        if key in self._op_cache:
            return self._op_cache[key]
        n = W_csr.shape[0]
        abs_row = np.asarray(np.abs(W_csr).sum(axis=1)).ravel()
        inv_row = np.where(abs_row > 1e-8, 1.0 / np.maximum(abs_row, 1e-8), 0.0).astype(np.float32)
        W_norm_csr = sp.diags(inv_row) @ W_csr
        if n <= 256:
            W_sp = torch.tensor(W_norm_csr.toarray(), dtype=torch.float32, device=device)
        else:
            W_norm = W_norm_csr.tocoo()
            W_sp = torch.sparse_coo_tensor(
                torch.tensor(np.vstack([W_norm.row, W_norm.col]), dtype=torch.long, device=device),
                torch.tensor(W_norm.data, dtype=torch.float32, device=device),
                size=(n, n),
            ).coalesce()

        if self.use_undirected_laplacian:
            L_p = build_undirected_positive_laplacian_csr(W_csr) - sp.eye(n, format="csr")
            L_2n = complex_csr_to_real_block_torch(L_p.astype(np.complex128)).to(device)
        else:
            L_m = build_magnetic_signed_laplacian_csr(W_csr, q=0.20, sign_eta=1.0) - sp.eye(n, dtype=np.complex128, format="csr")
            L_2n = complex_csr_to_real_block_torch(L_m).to(device)
        if n <= 256:
            L_2n = L_2n.to_dense()
        self._op_cache[key] = (W_sp, L_2n)
        return W_sp, L_2n

    def forward(self, x: torch.Tensor, W_csr: sp.csr_matrix) -> torch.Tensor:
        W_sp, L_2n = self._get_operators(W_csr, x.device)
        mm_fn = torch.sparse.mm if W_sp.is_sparse else torch.matmul

        h = F.silu(self.in_proj(x))
        for lyr in range(self.num_layers):
            phi = math.pi * torch.tanh(self.phase_proj(h))  # (N, 1)
            if self.comm_mode == "C1_scalar_only":
                msg = self.scalar_up[lyr](mm_fn(W_sp, self.scalar_down[lyr](h)))
            elif self.comm_mode == "C2_matched_vector":
                msg = mm_fn(W_sp, self.vec_layers[lyr](h))
            elif self.comm_mode == "C3_phase_spectral":
                cp, sp_ = torch.cos(phi), torch.sin(phi)
                fr, fi = chebyshev_sparse_filter_real_iso(L_2n, h * cp, h * sp_, order_k=3)
                msg = self.cheb_re[lyr](fr) * cp + self.cheb_im[lyr](fi) * sp_
            else:
                # Adaptive mixer / learned routing
                m_vc = mm_fn(W_sp, self.vec_layers[lyr](h))
                cp, sp_ = torch.cos(phi), torch.sin(phi)
                fr, fi = chebyshev_sparse_filter_real_iso(L_2n, h * cp, h * sp_, order_k=3)
                m_sp = self.cheb_re[lyr](fr) * cp + self.cheb_im[lyr](fi) * sp_
                g = torch.sigmoid(self.gates[lyr](torch.cat([m_vc, m_sp], dim=-1)))
                msg = g * m_sp + (1.0 - g) * m_vc

            h = self.norms[lyr](h + 0.55 * F.silu(msg))
        return self.out_head(h)


def compute_protein_native_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    phi_true: torch.Tensor,
    psi_true: torch.Tensor,
) -> Dict[str, float]:
    """Compute circular dihedral MAE (in radians) on interior residues + coordination R^2."""
    # Interior residues 1..L-2 have both phi and psi well-defined
    phi_pred = torch.atan2(pred[1:-1, 0], pred[1:-1, 1])
    psi_pred = torch.atan2(pred[1:-1, 2], pred[1:-1, 3])
    d_phi = torch.abs(torch.atan2(torch.sin(phi_pred - phi_true[1:-1]), torch.cos(phi_pred - phi_true[1:-1])))
    d_psi = torch.abs(torch.atan2(torch.sin(psi_pred - psi_true[1:-1]), torch.cos(psi_pred - psi_true[1:-1])))
    circ_mae = 0.5 * float((d_phi.mean() + d_psi.mean()).detach().item())

    y_true = target[:, 4].detach().cpu().numpy()
    y_hat = pred[:, 4].detach().cpu().numpy()
    ss_res = float(np.sum((y_true - y_hat) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    return {
        "dihedral_circular_mae_rad": round(circ_mae, 4),
        "coordination_r2": round(r2, 4),
    }

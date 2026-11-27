"""Sparse Directed & Signed Graph Spectral Operators (Magnetic Laplacian & Chebyshev Filtering).

Mathematical formulation (classical linear algebra — NO physical quantum claims):
Given a directed, signed weighted adjacency matrix W in R^(N x N) stored in sparse CSR format:
1. Unsigned magnitude: M_ij = |W_ij|, symmetrized magnitude: A^(s)_ij = 0.5 * (|W_ij| + |W_ji|).
2. Net directional skew: Delta_ij = |W_ij| - |W_ji| = -Delta_ji.
   Normalized directional phase: Theta^(q)_ij = 2 * pi * q * Delta_ij / (|W_ij| + |W_ji| + eps),
   with potential parameter q in [0, 0.5] (Zhang et al., NeurIPS 2021, MagNet).
3. Signed polarity phase (Dale's Law excitatory/inhibitory structure, Kunegis et al., 2010):
   Net signed interaction S_ij = W_ij + W_ji; inhibitory phase Phi^(sign)_ij = pi if S_ij < 0 else 0,
   note Phi^(sign)_ij = Phi^(sign)_ji (symmetric), so to preserve Hermitian symmetry H = H^*,
   signed polarity multiplies A^(s)_ij by sgn_pm(S_ij) in {-1, +1} when eta > 0:
       H^(q, eta)_ij = A^(s)_ij * ((1 - eta) + eta * sgn_pm(S_ij)) * exp(i * Theta^(q)_ij)
   Because sgn_pm(S_ij) = sgn_pm(S_ji) is real symmetric and Theta^(q)_ji = -Theta^(q)_ij is
   skew-symmetric, H^(q, eta) is strictly HERMITIAN: (H^(q, eta))^* = H^(q, eta)!
4. Normalized Hermitian Magnetic Signed Laplacian:
       L_mag = I - D_s^(-1/2) H^(q, eta) D_s^(-1/2),   where (D_s)_ii = sum_j A^(s)_ij.
   Eigenvalues of L_mag are strictly REAL and lie in [0, 2] (by Gershgorin / Rayleigh quotient
   |<x, D_s^(-1/2) H D_s^(-1/2) x>| <= <y, A^(s) |y|> / <x, x> <= ||x||^2)!
5. Exact 2N x 2N Real-Block Isomorphism:
       L_real_iso = [[Re(L_mag), -Im(L_mag)],
                     [Im(L_mag),  Re(L_mag)]] in R^(2N x 2N)
   allowing pure real-valued PyTorch sparse/Chebyshev execution without complex autograd issues.
6. Sparse Chebyshev Polynomial Filtering (Defferrard et al., NeurIPS 2016):
   T_0(L_tilde) X = X,  T_1(L_tilde) X = L_tilde X,  T_k(L_tilde) X = 2 L_tilde T_{k-1}(X) - T_{k-2}(X)
   where L_tilde = L_mag - I has spectrum in [-1, 1]. Complexity is O(K * nnz(W)) with ZERO dense matrices!
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
from scipy import sparse as sp
from scipy.sparse import linalg as spla
import torch


def build_magnetic_signed_laplacian_csr(
    W: sp.spmatrix,
    q: float = 0.15,
    sign_eta: float = 1.0,
) -> sp.csr_matrix:
    """Construct sparse Hermitian normalized Magnetic Signed Laplacian L_mag in C^(N x N)."""
    W_csr = sp.csr_matrix(W, dtype=np.float64)
    n = W_csr.shape[0]
    if W_csr.shape != (n, n):
        raise ValueError(f"Expected square sparse adjacency, got {W_csr.shape}")

    W_csr = W_csr.copy()
    W_csr.setdiag(0.0)
    W_csr.eliminate_zeros()

    M = np.abs(W_csr)
    A_sym = (M + M.T) * 0.5
    if A_sym.nnz == 0:
        return sp.eye(n, dtype=np.complex128, format="csr")

    skew = M - M.T
    sym_signed = W_csr + W_csr.T

    coo = A_sym.tocoo()
    r, c, a_val = coo.row, coo.col, coo.data
    d_val = np.asarray(skew[r, c]).ravel()
    s_val = np.asarray(sym_signed[r, c]).ravel()

    # Skew-symmetric directional phase: Theta_ji = -Theta_ij
    theta = 2.0 * np.pi * float(q) * (d_val / (2.0 * a_val + 1e-12))
    # Symmetric signed polarity factor in [-1, +1]
    sgn = np.where(s_val < -1e-12, -1.0, 1.0)
    sign_factor = (1.0 - float(sign_eta)) + float(sign_eta) * sgn

    h_entries = a_val * sign_factor * np.exp(1j * theta)
    H = sp.csr_matrix((h_entries, (r, c)), shape=(n, n), dtype=np.complex128)

    deg = np.asarray(A_sym.sum(axis=1)).ravel()
    inv_sqrt = np.zeros(n, dtype=np.float64)
    nz = deg > 1e-12
    inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    D_inv = sp.diags(inv_sqrt, format="csr")

    L_mag = sp.eye(n, dtype=np.complex128, format="csr") - (D_inv @ H @ D_inv)
    # Enforce numerical Hermitian exactness against floating-point roundoff
    L_mag = ((L_mag + L_mag.conj().T) * 0.5).tocsr()
    return L_mag


def build_undirected_positive_laplacian_csr(W: sp.spmatrix) -> sp.csr_matrix:
    """Upstream baseline reproduction: clamps W >= 0 and symmetrizes 0.5*(W + W^T)."""
    W_csr = sp.csr_matrix(W, dtype=np.float64).copy()
    W_csr.data = np.maximum(W_csr.data, 0.0)
    W_csr.setdiag(0.0)
    W_csr.eliminate_zeros()
    n = W_csr.shape[0]
    A_sym = ((W_csr + W_csr.T) * 0.5).tocsr()
    deg = np.asarray(A_sym.sum(axis=1)).ravel()
    inv_sqrt = np.zeros(n, dtype=np.float64)
    nz = deg > 1e-12
    inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    D_inv = sp.diags(inv_sqrt, format="csr")
    L = sp.eye(n, dtype=np.float64, format="csr") - (D_inv @ A_sym @ D_inv)
    return ((L + L.T) * 0.5).tocsr()


def complex_csr_to_real_block_torch(L_complex: sp.spmatrix) -> torch.Tensor:
    """Convert N x N complex Hermitian CSR matrix into exact 2N x 2N real torch.sparse_coo_tensor."""
    L_csr = sp.csr_matrix(L_complex)
    n = L_csr.shape[0]
    L_re = L_csr.real.tocoo()
    L_im = L_csr.imag.tocoo()

    rows_list = [L_re.row, L_re.row + n]
    cols_list = [L_re.col, L_re.col + n]
    vals_list = [L_re.data.astype(np.float32), L_re.data.astype(np.float32)]

    if L_im.nnz > 0:
        nz_mask = np.abs(L_im.data) > 1e-12
        if np.any(nz_mask):
            ir = L_im.row[nz_mask]
            ic = L_im.col[nz_mask]
            id_ = L_im.data[nz_mask].astype(np.float32)
            # Top-right: -Im(L), Bottom-left: +Im(L)
            rows_list.extend([ir, ir + n])
            cols_list.extend([ic + n, ic])
            vals_list.extend([-id_, id_])

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    values = torch.tensor(vals, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=(2 * n, 2 * n)).coalesce()


def chebyshev_sparse_filter_real_iso(
    L_tilde_real_2n: torch.Tensor,
    x_re: torch.Tensor,
    x_im: torch.Tensor,
    order_k: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate Chebyshev polynomials T_0..T_{K-1}(L_tilde) on [x_re; x_im].

    Uses sparse.mm when L_tilde_real_2n is sparse (N > 256 whole-brain graphs) and fast BLAS
    matmul when L_tilde_real_2n is a compact strided buffer (N <= 256).
    """
    squeeze_batch = False
    if x_re.dim() == 2:
        x_re = x_re.unsqueeze(0)
        x_im = x_im.unsqueeze(0)
        squeeze_batch = True

    bsz, n, ch = x_re.shape
    x0_re = x_re.permute(1, 0, 2).reshape(n, bsz * ch)
    x0_im = x_im.permute(1, 0, 2).reshape(n, bsz * ch)
    t_prev = torch.cat([x0_re, x0_im], dim=0)  # (2N, B*C)
    mm_fn = torch.sparse.mm if L_tilde_real_2n.is_sparse else torch.matmul

    terms = [t_prev]
    if order_k >= 2:
        t_curr = mm_fn(L_tilde_real_2n, t_prev)
        terms.append(t_curr)
        for _ in range(2, order_k):
            t_next = 2.0 * mm_fn(L_tilde_real_2n, t_curr) - t_prev
            terms.append(t_next)
            t_prev, t_curr = t_curr, t_next

    re_parts = []
    im_parts = []
    for term in terms:
        re_t = term[:n].reshape(n, bsz, ch).permute(1, 0, 2)
        im_t = term[n:].reshape(n, bsz, ch).permute(1, 0, 2)
        re_parts.append(re_t)
        im_parts.append(im_t)

    out_re = torch.cat(re_parts, dim=-1)
    out_im = torch.cat(im_parts, dim=-1)
    if squeeze_batch:
        return out_re.squeeze(0), out_im.squeeze(0)
    return out_re, out_im


def compute_sparse_magnetic_modes(
    W: sp.spmatrix,
    k: int = 8,
    q: float = 0.15,
    sign_eta: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute lowest-k real eigenvalues and canonicalized complex eigenvectors of sparse L_mag."""
    L_mag = build_magnetic_signed_laplacian_csr(W, q=q, sign_eta=sign_eta)
    n = L_mag.shape[0]
    k_eff = min(max(1, int(k)), max(1, n - 2)) if n > 16 else min(int(k), n)

    if n <= 32 or k_eff >= n - 1:
        evals, evecs = np.linalg.eigh(L_mag.toarray())
        evals = evals[:k_eff]
        evecs = evecs[:, :k_eff]
    else:
        rng = np.random.default_rng(seed)
        v0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        # Shift-invert around -1e-4 or standard SM with bounded tol
        evals, evecs = spla.eigsh(L_mag, k=k_eff, which="SM", v0=v0, tol=1e-5, maxiter=max(1500, n * 4))
        order = np.argsort(evals.real)
        evals = evals.real[order]
        evecs = evecs[:, order]

    # Deterministic U(1) global phase gauge fixing per eigenvector:
    # rotate each column by exp(-i * angle(v[pivot])) where pivot = argmax |v_i|
    for j in range(evecs.shape[1]):
        col = evecs[:, j]
        piv = int(np.argmax(np.abs(col)))
        if np.abs(col[piv]) > 1e-12:
            phase = np.angle(col[piv])
            evecs[:, j] = col * np.exp(-1j * phase)

    return np.clip(evals.real, 0.0, 2.0).astype(np.float32), evecs.astype(np.complex64)


def maslov_sneppen_rewire_csr(
    W: sp.spmatrix,
    num_swaps_factor: int = 5,
    seed: int = 42,
) -> sp.csr_matrix:
    """Directed degree-preserving edge-swap null graph (Maslov & Sneppen, Science 2002).

    Strictly preserves every neuron's exact out-degree, in-degree, and the multiset of
    synaptic weights/signs while randomizing motif and modular pathway structure.
    """
    coo = sp.csr_matrix(W).tocoo()
    rows = coo.row.copy()
    cols = coo.col.copy()
    data = coo.data.copy()
    m = len(rows)
    if m < 4:
        return sp.csr_matrix(W).copy()

    rng = np.random.default_rng(seed)
    edge_set = set(zip(rows.tolist(), cols.tolist()))
    n_trials = int(m * max(1, num_swaps_factor))

    idx_a = rng.integers(0, m, size=n_trials)
    idx_b = rng.integers(0, m, size=n_trials)

    for e1, e2 in zip(idx_a, idx_b):
        if e1 == e2:
            continue
        u1, v1 = int(rows[e1]), int(cols[e1])
        u2, v2 = int(rows[e2]), int(cols[e2])
        if u1 == u2 or v1 == v2 or u1 == v2 or u2 == v1:
            continue
        if (u1, v2) in edge_set or (u2, v1) in edge_set:
            continue
        edge_set.remove((u1, v1))
        edge_set.remove((u2, v2))
        edge_set.add((u1, v2))
        edge_set.add((u2, v1))
        cols[e1] = v2
        cols[e2] = v1

    return sp.csr_matrix((data, (rows, cols)), shape=W.shape)

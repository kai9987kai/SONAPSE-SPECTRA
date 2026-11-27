"""Spectral mathematics, Hermitian Magnetic Laplacian, Maslov-Sneppen & mixer stability tests."""
from __future__ import annotations

import numpy as np
from scipy import sparse as sp
import torch

from sonapse_spectra.mixers.signal_mixer import SpectralConnectomeMixer
from sonapse_spectra.spectral.magnetic_laplacian import (
    build_magnetic_signed_laplacian_csr,
    chebyshev_sparse_filter_real_iso,
    complex_csr_to_real_block_torch,
    compute_sparse_magnetic_modes,
    maslov_sneppen_rewire_csr,
)


def test_magnetic_signed_laplacian_hermitian_and_spectrum_bounds():
    rng = np.random.default_rng(7)
    n = 28
    W = rng.normal(0.0, 0.6, size=(n, n)) * (rng.random((n, n)) < 0.25)
    np.fill_diagonal(W, 0.0)
    W_csr = sp.csr_matrix(W)

    L_mag = build_magnetic_signed_laplacian_csr(W_csr, q=0.20, sign_eta=1.0)
    L_dense = L_mag.toarray()

    # Strictly Hermitian: L == L^*
    assert np.allclose(L_dense, L_dense.conj().T, atol=1e-10)
    # Strictly real eigenvalues within [0, 2]
    evals = np.linalg.eigvalsh(L_dense)
    assert float(np.min(evals)) >= -1e-7
    assert float(np.max(evals)) <= 2.0 + 1e-7

    # Sparse Lanczos mode extraction matches dense lowest eigenvalues
    sp_evals, sp_evecs = compute_sparse_magnetic_modes(W_csr, k=6, q=0.20, sign_eta=1.0, seed=7)
    assert sp_evals.shape == (6,)
    assert sp_evecs.shape == (n, 6)
    assert np.allclose(sp_evals, np.sort(evals)[:6], atol=1e-4)


def test_complex_to_real_block_chebyshev_exactness():
    rng = np.random.default_rng(13)
    n = 12
    W_csr = sp.csr_matrix(rng.normal(0.0, 0.5, size=(n, n)))
    L_mag = build_magnetic_signed_laplacian_csr(W_csr, q=0.15, sign_eta=1.0)
    L_tilde = L_mag - sp.eye(n, dtype=np.complex128, format="csr")
    L_2n = complex_csr_to_real_block_torch(L_tilde)

    x_re = torch.randn(2, n, 3)
    x_im = torch.randn(2, n, 3)
    out_re, out_im = chebyshev_sparse_filter_real_iso(L_2n, x_re, x_im, order_k=3)
    assert out_re.shape == (2, n, 9)
    assert out_im.shape == (2, n, 9)

    # Verify T_1(L_tilde) matches exact complex matrix product L_tilde @ (x_re + i * x_im)
    z0 = x_re[0].numpy() + 1j * x_im[0].numpy()
    z1_exact = L_tilde.toarray() @ z0
    assert np.allclose(out_re[0, :, 3:6].numpy(), z1_exact.real, atol=1e-5)
    assert np.allclose(out_im[0, :, 3:6].numpy(), z1_exact.imag, atol=1e-5)


def test_maslov_sneppen_preserves_exact_in_and_out_degrees():
    rng = np.random.default_rng(99)
    n = 40
    mask = rng.random((n, n)) < 0.15
    np.fill_diagonal(mask, False)
    W = (rng.choice([-1.0, 1.0], size=(n, n)) * rng.uniform(0.2, 2.0, size=(n, n)) * mask).astype(np.float32)
    W_csr = sp.csr_matrix(W)
    W_rew = maslov_sneppen_rewire_csr(W_csr, num_swaps_factor=6, seed=99)

    orig_out = np.diff(W_csr.indptr)
    rew_out = np.diff(W_rew.indptr)
    orig_in = np.diff(W_csr.tocsc().indptr)
    rew_in = np.diff(W_rew.tocsc().indptr)
    assert np.array_equal(orig_out, rew_out)
    assert np.array_equal(orig_in, rew_in)
    assert W_csr.nnz == W_rew.nnz


def test_all_mixer_modes_and_pulse_stability_bounds():
    W_csr = sp.csr_matrix(np.eye(10, k=1, dtype=np.float32) - 0.3 * np.eye(10, k=-1, dtype=np.float32))
    modes = [
        "C1_scalar_only",
        "C2_matched_vector",
        "C3_phase_spectral",
        "C4_temporal_pattern",
        "C5_adaptive_mixer",
        "C6_learned_routing",
        "fixed_addition",
        "gated_mixture",
        "attention_mixer",
        "phase_sync",
        "classical_wave_sim",
    ]
    h = torch.randn(3, 10, 8) * 5.0  # Extreme shock input to verify bounded pulse stability
    h_prev = torch.zeros_like(h)
    phase = torch.zeros(3, 10)

    for m in modes:
        mixer = SpectralConnectomeMixer(W_csr, channels=8, mixer_mode=m, quantize_bits=8)
        h_next, p_next, _, tele = mixer(h, h_prev, phase, noise_std=0.05)
        assert h_next.shape == (3, 10, 8)
        assert torch.isfinite(h_next).all()
        assert float(h_next.abs().max().item()) <= 3.5 + 1e-5  # Stability clamp respected!
        assert torch.isfinite(p_next).all()
        assert tele["bits_per_step"] > 0.0

"""E1 correctness: adjoint tests, perfect reconstruction, L estimation, masks."""
import numpy as np

from src.data import gaussian_matrix
from src.operators import (DenseOp, PartialDCTOp, SynthesisDCT2D, SynthesisWavelet2D,
                           CompositeOp, variable_density_mask, estimate_L, adjoint_error)


def test_adjoint_dense():
    A = gaussian_matrix(64, 128, 0)
    assert adjoint_error(DenseOp(A)) < 1e-10


def test_adjoint_dct_basis():
    psi = SynthesisDCT2D((64, 64))
    assert adjoint_error(psi) < 1e-10


def test_adjoint_wavelet_basis():
    psi = SynthesisWavelet2D((64, 64), wavelet="db4", level=4)
    assert adjoint_error(psi) < 1e-10


def test_adjoint_partial_dct():
    mask = variable_density_mask((64, 64), 1024, seed=0)
    phi = PartialDCTOp((64, 64), mask)
    assert phi.shape[0] == 1024
    assert adjoint_error(phi) < 1e-10


def test_adjoint_composite():
    mask = variable_density_mask((64, 64), 1024, seed=0)
    A = CompositeOp(PartialDCTOp((64, 64), mask), SynthesisWavelet2D((64, 64), "db4", 4))
    assert adjoint_error(A) < 1e-10


def test_perfect_reconstruction_dct():
    u = np.random.default_rng(1).standard_normal(64 * 64)
    psi = SynthesisDCT2D((64, 64))
    err = np.linalg.norm(psi.rmatvec(psi.matvec(u)) - u) / np.linalg.norm(u)
    assert err < 1e-12


def test_perfect_reconstruction_wavelet():
    u = np.random.default_rng(2).standard_normal(64 * 64)
    psi = SynthesisWavelet2D((64, 64), "db4", 4)
    err = np.linalg.norm(psi.rmatvec(psi.matvec(u)) - u) / np.linalg.norm(u)
    assert err < 1e-12


def test_estimate_L_matches_svd():
    A = gaussian_matrix(32, 64, 3)
    L = estimate_L(DenseOp(A), n_iter=200, seed=0)
    Ltrue = float(np.linalg.norm(A, 2) ** 2)
    assert abs(L - Ltrue) / Ltrue < 1e-4


def test_estimate_L_composite():
    mask = variable_density_mask((64, 64), 1024, seed=0)
    A = CompositeOp(PartialDCTOp((64, 64), mask), SynthesisDCT2D((64, 64)))
    L = estimate_L(A, n_iter=200, seed=0)
    assert 0.5 < L < 50.0  # ||A|| = ||masked dct|| <= 1; sanity range


def test_mask_counts():
    for m in [100, 1024, 4096]:
        mask = variable_density_mask((64, 64), m, seed=0)
        assert int(mask.sum()) == m
        assert mask[0, 0]  # DC coefficient always kept

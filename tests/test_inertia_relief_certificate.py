"""Review regressions (Codex astra, c387962a6) for the mechanism certificate.

Each case reaches ``_mechanism_check`` directly with the reviewer's probe input.
A certificate must never be ``resolved`` when the smallest elastic eigenvalue is
not proven above the gate; it may refuse (``unresolved``).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import block_diag

import anyfesolver.inertia_relief as ir
from anyfesolver import linalg

sys.path.insert(0, str(Path(__file__).parent))
from test_inertia_relief import (bar, folded_thin_plate, _dense_elastic_spectrum,  # noqa: E402
                                 _scaled_elastic_operator)
from anyfesolver import solve_inertia_relief  # noqa: E402


def _no_pardiso(monkeypatch):
    monkeypatch.setattr(linalg, "_HAS_PYPARDISO", False)


def _pivot_growth_case():
    E = np.diff(np.eye(4), axis=0)
    G = np.kron(np.eye(6), E.T @ E)/8
    W = np.kron(np.eye(6), np.ones((4, 1))/np.sqrt(4))
    p, q = 2e-9, 6e-9
    s = (p+q)/2
    v = np.array([.24, .35])
    D = np.block([[p*np.eye(2)+v[:, None]*v, v[:, None]], [v[None, :], np.array([[s+1e-17]])]])
    K = block_diag(G, D, np.diag(q*np.arange(1, 10)), 1.)
    U = np.vstack([W, np.zeros((len(K)-len(W), 6))])
    return sparse.csr_matrix(K), U, np.linalg.eigvalsh(D)[0]


def test_h1_pivot_growth_without_pardiso_is_not_certified(monkeypatch):
    _no_pardiso(monkeypatch)
    K, U, true_minimum = _pivot_growth_case()
    assert true_minimum < -.3
    result = ir._mechanism_check(K, U, np.ones(K.shape[0]), None)
    assert result["status"] == "unresolved", result


@pytest.mark.parametrize("backend", ["pardiso", "dense"])
def test_h1_pivot_growth_inertia_count_is_exact(backend):
    K, U, _ = _pivot_growth_case()
    Q = np.linalg.qr(U/np.linalg.norm(U, axis=0))[0]
    A = K/np.max(np.asarray(abs(K).sum(axis=1)).ravel())
    B = ir._bordered(sparse.csr_matrix(A), Q, 4e-9)
    if backend == "pardiso" and not linalg._HAS_PYPARDISO:
        with pytest.raises(ir._InertiaUnavailable):
            ir._symmetric_inertia(B, backends=(backend,))
        return
    expected = int(np.count_nonzero(np.linalg.eigvalsh(B.toarray()) < 0))
    assert ir._symmetric_inertia(B, backends=(backend,))["negative"] == expected


def test_h2_admitted_nonsymmetric_block_with_negative_mode_is_not_certified():
    p = np.array([2, 5, 6, 7, 8, 9, 12, 14, 16])*1e-12
    D = np.array([[4e-11, 2e-11], [11e-11, 4e-11]])
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), np.diag(p), D, 1.))
    ir._finite_symmetric(K, "stiffness")  # admitted by the existing symmetry gate
    result = ir._mechanism_check(K, np.eye(K.shape[0], 6), np.ones(K.shape[0]), None)
    assert result["status"] == "unresolved", result


def test_h3_lower_margin_includes_rounding():
    h = 1e-12
    a, b = np.random.default_rng(42).uniform(.1, .48, 2)
    c = (b*b)/(a-h)+h
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), [[a, b], [b, c]], 1.))
    result = ir._mechanism_check(K, np.eye(9, 6), np.ones(9), None)
    # The exact minimum is 9.999989e-13 (65-digit arithmetic), below the gate.
    assert result["status"] == "unresolved", result


def test_h4_rigid_or_rank_deficient_ritz_basis_is_not_certified(monkeypatch):
    U = np.eye(8, 6)
    K = sparse.diags([0.]*6+[-1., 1.], format="csr")
    monkeypatch.setattr(ir, "eigsh", lambda *args, **kwargs: (np.ones(2), U[:, :2].copy()))
    result = ir._mechanism_check(K, U, np.ones(8), None)
    assert result["status"] == "unresolved", result


def test_ninefold_minimum_is_certified_as_on_main():
    K = sparse.diags([0.]*6+[1.]*9, format="csr")
    result = ir._mechanism_check(K, np.eye(15, 6), np.ones(15), None)
    assert result["status"] == "resolved", result
    np.testing.assert_allclose(result["minimum_eigenvalue"], 1., rtol=1e-12)
    assert result["certified_group_size"] == 9


@pytest.mark.parametrize("make", [lambda: bar(), lambda: bar(n=64), lambda: folded_thin_plate(4)])
def test_reported_residual_is_never_looser_than_the_pair_residual(make):
    mechanism = solve_inertia_relief(make()).diagnostics["mechanism"]
    assert mechanism["status"] == "resolved"
    assert mechanism["eigenpair_residual"] >= mechanism["ritz_residuals"][0]
    assert mechanism["eigenvalue_lower_margin"] == mechanism["minimum_eigenvalue"]-mechanism["eigenpair_residual"]


@pytest.mark.parametrize("route", ["no_pardiso", "perturbed_pivots"])
@pytest.mark.parametrize("make", [lambda: bar(), lambda: bar(n=4, consistent=False), lambda: bar(n=512),
                                  lambda: folded_thin_plate(4)])
def test_superlu_and_dense_route_certifies_what_main_certifies(monkeypatch, route, make):
    """Without an unperturbed PARDISO factor: SuperLU solves and a dense LDL^T count."""
    if route == "no_pardiso":
        _no_pardiso(monkeypatch)
    else:
        def perturbed(*args, **kwargs):
            raise linalg.PardisoPerturbedPivotError(1, phase=12, mtype=-2)
        monkeypatch.setattr(linalg, "_pardiso_full_factorize", perturbed)
    model = make()
    result = solve_inertia_relief(model)
    assert result.converged, result.to_dict()
    mechanism = result.diagnostics["mechanism"]
    assert mechanism["factorization_backend"] == "scipy_superlu"
    assert mechanism["inertia_backend"] == "dense"
    if model.mesh.dof_manager.total_dofs <= 600:
        np.testing.assert_allclose(mechanism["minimum_eigenvalue"], _dense_elastic_spectrum(model)[0], rtol=1e-6)


def test_large_model_without_any_inertia_backend_refuses_typed(monkeypatch):
    _no_pardiso(monkeypatch)
    monkeypatch.setattr(ir, "_DENSE_INERTIA_LIMIT", 100)
    result = solve_inertia_relief(folded_thin_plate(4))
    assert result.status == "unresolved_elastic_stiffness"
    assert "Inertia count unavailable" in result.diagnostics["mechanism"]["error"]

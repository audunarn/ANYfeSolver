"""Stage-2 mechanism certificate: review regressions (Codex astra r1 on c387962a6,
r2 on 433bd3512) and the two-stage contract.

Probes call the stage-2 certificate ``_certified_mechanism_check`` directly, or
force stage 2 with a zero stage-1 budget. A certificate must never be
``resolved`` when the smallest elastic eigenvalue is not proven above the gate;
it may refuse (``unresolved``).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import block_diag

import anyfesolver.inertia_relief as ir
from anyfesolver import CancellationToken, SolveCancelled, linalg, solve_inertia_relief

sys.path.insert(0, str(Path(__file__).parent))
from test_inertia_relief import bar, folded_thin_plate, _dense_elastic_spectrum  # noqa: E402

certify = ir._certified_mechanism_check


def _no_pardiso(monkeypatch):
    monkeypatch.setattr(linalg, "_HAS_PYPARDISO", False)


def _stage2_only(monkeypatch):
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", 0)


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


# --- two-stage contract -------------------------------------------------------

@pytest.mark.parametrize("make", [lambda: bar(), lambda: bar(n=4, consistent=False),
                                  lambda: folded_thin_plate(4)])
def test_stage1_verdict_within_budget_is_mains(make):
    mechanism = solve_inertia_relief(make()).diagnostics["mechanism"]
    assert mechanism["decided_by"] == "stage1_lanczos"
    assert mechanism["method"] == "scaled_projected_lanczos"
    assert mechanism["operator_applications"] <= ir._STAGE1_APPLICATION_BUDGET


def test_budget_exhaustion_hands_over_to_stage2(monkeypatch):
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", 50)
    mechanism = solve_inertia_relief(folded_thin_plate(4)).diagnostics["mechanism"]
    assert mechanism["decided_by"] == "stage2_certificate"
    assert mechanism["stage1_application_budget"] == 50
    assert mechanism["status"] == "resolved"


def test_stage1_refusal_stands(monkeypatch):
    from scipy.sparse.linalg import ArpackNoConvergence
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs.get("which"))
        raise ArpackNoConvergence("forced", np.empty(0), np.empty((12, 0)))
    monkeypatch.setattr(ir, "eigsh", fail)
    mechanism = solve_inertia_relief(bar()).diagnostics["mechanism"]
    assert mechanism["decided_by"] == "stage1_lanczos" and mechanism["status"] == "unresolved"
    assert calls == ["SA"]


# --- r1 regressions (stage 2) --------------------------------------------------

def test_h1_pivot_growth_without_pardiso_is_not_certified(monkeypatch):
    _no_pardiso(monkeypatch)
    K, U, true_minimum = _pivot_growth_case()
    assert true_minimum < -.3
    assert certify(K, U, np.ones(K.shape[0]), None)["status"] == "unresolved"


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
    assert certify(K, np.eye(K.shape[0], 6), np.ones(K.shape[0]), None)["status"] == "unresolved"


def test_h3_lower_margin_includes_rounding():
    h = 1e-12
    a, b = np.random.default_rng(42).uniform(.1, .48, 2)
    c = (b*b)/(a-h)+h
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), [[a, b], [b, c]], 1.))
    # The exact minimum is 9.999989e-13 (65-digit arithmetic), below the gate.
    assert certify(K, np.eye(9, 6), np.ones(9), None)["status"] == "unresolved"


def test_h4_rigid_or_rank_deficient_ritz_basis_is_not_certified(monkeypatch):
    U = np.eye(8, 6)
    K = sparse.diags([0.]*6+[-1., 1.], format="csr")
    monkeypatch.setattr(ir, "eigsh", lambda *args, **kwargs: (np.ones(2), U[:, :2].copy()))
    assert certify(K, U, np.ones(8), None)["status"] == "unresolved"


def test_ninefold_minimum_is_certified_as_on_main():
    K = sparse.diags([0.]*6+[1.]*9, format="csr")
    result = certify(K, np.eye(15, 6), np.ones(15), None)
    assert result["status"] == "resolved", result
    np.testing.assert_allclose(result["minimum_eigenvalue"], 1., rtol=1e-12)
    assert result["certified_group_size"] == 9


@pytest.mark.parametrize("make", [lambda: bar(), lambda: bar(n=64), lambda: folded_thin_plate(4)])
def test_reported_residual_is_never_looser_than_the_pair_residual(monkeypatch, make):
    _stage2_only(monkeypatch)
    mechanism = solve_inertia_relief(make()).diagnostics["mechanism"]
    assert mechanism["status"] == "resolved"
    assert mechanism["eigenpair_residual"] >= mechanism["ritz_residuals"][0]
    assert mechanism["eigenvalue_lower_margin"] == mechanism["minimum_eigenvalue"]-mechanism["eigenpair_residual"]


@pytest.mark.parametrize("route", ["no_pardiso", "perturbed_pivots"])
@pytest.mark.parametrize("make", [lambda: bar(), lambda: bar(n=4, consistent=False), lambda: bar(n=512),
                                  lambda: folded_thin_plate(4)])
def test_superlu_and_dense_route_certifies_what_main_certifies(monkeypatch, route, make):
    """Without an unperturbed PARDISO factor: SuperLU solves and a dense LDL^T count."""
    _stage2_only(monkeypatch)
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
    _stage2_only(monkeypatch)
    _no_pardiso(monkeypatch)
    monkeypatch.setattr(ir, "_DENSE_INERTIA_LIMIT", 100)
    result = solve_inertia_relief(folded_thin_plate(4))
    assert result.status == "unresolved_elastic_stiffness"
    assert "Inertia count unavailable" in result.diagnostics["mechanism"]["error"]


# --- r2 regressions (stage 2) --------------------------------------------------

def near_dependent_rigid_case():
    """Six full-rank but nearly dependent rigid columns; the exact complement has -0.5."""
    R = np.zeros((8, 6))
    R[:2, :2] = 1.
    R[2, 1] = 1e-26
    R[3:7, 2:] = np.eye(4)
    K = np.diag([0., 0., 4e-11, 0., 0., 0., 0., 1.])
    K[:2, :2] = [[-.25, .25], [.25, -.25]]
    return sparse.csr_matrix(K), R


def test_r2_near_dependent_rigid_columns_are_not_certified():
    K, R = near_dependent_rigid_case()
    result = certify(K, R, np.ones(8), None)
    assert result["status"] == "unresolved", result
    assert "dependent" in result["error"]


def test_r2_dense_count_checks_the_counted_factor(monkeypatch):
    real = ir.linalg.ldl

    def flipped(matrix, **kwargs):
        lower, d, perm = real(matrix, **kwargs)
        d = d.copy()
        diagonal, below = np.diag(d), np.r_[np.diag(d, -1), 0.]
        above = np.r_[0., np.diag(d, -1)]
        index = int(np.flatnonzero((diagonal < 0) & (below == 0) & (above == 0))[0])
        d[index, index] = -d[index, index]
        return lower, d, perm
    monkeypatch.setattr(ir.linalg, "ldl", flipped)
    _no_pardiso(monkeypatch)
    K, U, _ = _pivot_growth_case()
    assert certify(K, U, np.ones(K.shape[0]), None)["status"] == "unresolved"
    Q = np.linalg.qr(U/np.linalg.norm(U, axis=0))[0]
    B = ir._bordered(sparse.csr_matrix(K/np.max(np.asarray(abs(K).sum(axis=1)).ravel())), Q, 4e-9)
    with pytest.raises(ir._InertiaUnavailable, match="backward error"):
        ir._symmetric_inertia(B, backends=("dense",))


def test_r2_unrelated_dense_row_does_not_inflate_the_bound():
    n = 540
    D = sparse.eye(n, format="lil")
    D[0, 0] = .5
    for j in range(2, n):
        D[1, j] = D[j, 1] = 1e-6
    K = sparse.block_diag([np.zeros((6, 6)), D], format="csr")
    result = certify(K, np.eye(n+6, 6), np.ones(n+6), None)
    assert result["status"] == "resolved", result


def test_r2_symmetrization_does_not_overflow():
    K = sparse.diags([0.]*6+[1e308, 5e307], format="csr")
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == "resolved", result
    np.testing.assert_allclose(result["minimum_eigenvalue"], .5, rtol=1e-12)


def test_r2_ilp64_interface_never_reaches_pardiso(monkeypatch):
    monkeypatch.setenv("MKL_INTERFACE_LAYER", "ILP64")
    reached = []

    def forbidden(**kwargs):  # never run MKL under a mismatched integer interface
        reached.append(1)
        raise AssertionError("PyPardiso constructed under ILP64")
    monkeypatch.setattr(linalg, "_new_pypardiso_solver", forbidden)
    backend = linalg.DEFAULT_BACKEND
    for name in ("pypardiso_min_dimension", "pypardiso_min_nnz",
                 "pypardiso_warm_min_dimension", "pypardiso_warm_min_nnz"):
        if hasattr(backend, name):
            monkeypatch.setattr(backend, name, 1)
    _stage2_only(monkeypatch)
    n = 200
    K = sparse.diags([0.]*6+list(np.linspace(1e-6, 1., n)), format="csr")
    mechanism = ir._mechanism_check(K, np.eye(n+6, 6), np.ones(n+6), None)
    assert mechanism["status"] == "resolved", mechanism
    assert mechanism["factorization_backend"] == "scipy_superlu"
    assert mechanism["inertia_backend"] == "dense"
    assert not reached

def test_r2_failed_solve_inside_lanczos_refuses(monkeypatch):
    def fail(self, rhs):
        raise RuntimeError("injected solve failure")
    if linalg._HAS_PYPARDISO:
        monkeypatch.setattr(ir._PardisoLDLT, "solve", fail)
    else:
        monkeypatch.setattr(linalg.FactorizationHandle, "solve", fail)
    _stage2_only(monkeypatch)
    mechanism = solve_inertia_relief(folded_thin_plate(4)).diagnostics["mechanism"]
    assert mechanism["status"] == "unresolved"
    assert "injected" in mechanism["error"]


def test_r2_release_error_of_a_failed_construction_is_reported(monkeypatch):
    if not linalg._HAS_PYPARDISO:
        with pytest.raises(ir._InertiaUnavailable, match="not installed"):
            ir._PardisoLDLT(sparse.identity(4, format="csr"))
        return

    def perturbed(*args, **kwargs):
        raise linalg.PardisoPerturbedPivotError(1, phase=12, mtype=-2)
    monkeypatch.setattr(linalg, "_pardiso_full_factorize", perturbed)
    monkeypatch.setattr(linalg._MklSolverOwner, "release", lambda self: (True, OSError("injected release")))
    with pytest.raises(ir._InertiaUnavailable, match="release also failed"):
        ir._PardisoLDLT(sparse.identity(4, format="csr"))


def test_r2_cancellation_after_failed_factorization_is_not_delayed(monkeypatch):
    token = CancellationToken()

    class Fails:
        def __init__(self, matrix):
            token.cancel("stop")
            raise ir._InertiaUnavailable("pypardiso is not installed")
    generic = []
    monkeypatch.setattr(ir, "_PardisoLDLT", Fails)
    monkeypatch.setattr(linalg, "factorize", lambda *a, **k: generic.append(1))
    _stage2_only(monkeypatch)
    with pytest.raises(SolveCancelled):
        solve_inertia_relief(folded_thin_plate(4), cancellation_token=token)
    assert not generic


# --- round 3 (owner-approved extra round) --------------------------------------

def test_r3_exactly_symmetric_subnormal_stiffness_is_used_unchanged():
    tiny = 5e-324
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), tiny*np.array([[3., 1.], [1., 3.]])))
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    # Exact: eigenvalues (2, 4) tiny, normalized by the row sum 4 tiny -> 0.5.
    np.testing.assert_allclose(result["minimum_eigenvalue"], .5, rtol=1e-12)


def test_r3_nonsymmetric_subnormal_stiffness_refuses():
    tiny = 5e-324
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), tiny*np.array([[3., 1.], [3., 3.]])))
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == "unresolved"
    assert "symmetric part" in result["error"]


def test_r3_pending_cancellation_at_the_budget_is_observed_in_stage1(monkeypatch):
    budget = 40
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", budget)
    started = []
    real = ir._certified_mechanism_check
    monkeypatch.setattr(ir, "_certified_mechanism_check", lambda *a: started.append(1) or real(*a))

    class Late(CancellationToken):
        count = 0

        def raise_if_cancelled(self, stage=""):
            super().raise_if_cancelled(stage)
            if stage == "inertia_relief.mechanism_iteration":
                self.count += 1
                if self.count == budget:
                    self.cancel("requested during the last stage-1 application")
    with pytest.raises(SolveCancelled) as caught:
        solve_inertia_relief(folded_thin_plate(4), cancellation_token=Late())
    assert caught.value.stage == "inertia_relief.mechanism_iteration"
    assert not started


def _exact_residual_norms(A, U, X, theta, lift):
    """||H x_j - theta_j x_j|| in exact rational arithmetic on the float inputs."""
    from fractions import Fraction
    import math
    n, m = X.shape
    Af = [[Fraction(float(v)) for v in row] for row in A.toarray()]
    Uf = [[Fraction(float(v)) for v in row] for row in U]
    norms = []
    for j in range(m):
        x = [Fraction(float(v)) for v in X[:, j]]
        c = [sum(Uf[i][k]*x[i] for i in range(n)) for k in range(6)]
        p = [x[i]-sum(Uf[i][k]*c[k] for k in range(6)) for i in range(n)]
        a = [sum(Af[i][l]*p[l] for l in range(n) if Af[i][l]) for i in range(n)]
        b = [sum(Uf[i][k]*a[i] for i in range(n)) for k in range(6)]
        t = Fraction(float(theta[j]))
        r = [a[i]-sum(Uf[i][k]*b[k] for k in range(6))+lift*sum(Uf[i][k]*c[k] for k in range(6))-t*x[i]
             for i in range(n)]
        norms.append(r)
    return norms


def test_r3_residual_rounding_bound_dominates_the_exact_residual_error():
    rng = np.random.default_rng(7)
    n, m = 48, 4
    dense = rng.normal(size=(n, n))*(rng.uniform(size=(n, n)) < .3)*np.logspace(0, -9, n)[None, :]
    dense = dense+dense.T
    A = sparse.csr_matrix(dense/np.max(np.abs(dense).sum(axis=1)))
    U = np.linalg.qr(rng.normal(size=(n, 6)))[0]
    X = np.linalg.qr(rng.normal(size=(n, m)) - U @ (U.T @ rng.normal(size=(n, m))))[0]
    theta = rng.uniform(1e-10, 1e-3, m)
    row_length = np.diff(A.indptr).astype(float)
    computed, direct, extra = ir._certified_residual(A, U, X, theta, row_length)
    rounding = np.linalg.norm(direct, axis=0)+extra
    exact = _exact_residual_norms(A, U, X, theta, ir._RIGID_LIFT)
    from fractions import Fraction
    for j in range(m):
        error = float(sum((e-Fraction(float(c)))**2 for e, c in zip(exact[j], computed[:, j])))**.5
        assert error <= rounding[j], (j, error, rounding[j])


def test_r3_reported_residual_is_never_looser_than_mains_pair_residual(monkeypatch):
    _stage2_only(monkeypatch)
    for model in (bar(n=64), folded_thin_plate(4)):
        mechanism = solve_inertia_relief(model).diagnostics["mechanism"]
        group = mechanism["certified_group_size"]
        plain = mechanism["ritz_computed_residuals"][:group]
        assert mechanism["eigenpair_residual"] >= max(plain)
        assert all(b >= p for b, p in zip(mechanism["ritz_residuals"], mechanism["ritz_computed_residuals"]))

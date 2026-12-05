"""Stage-2 mechanism certificate: review regressions (Codex astra r1 on c387962a6,
r2 on 433bd3512) and the two-stage contract.

Probes call the stage-2 certificate ``_certified_mechanism_check`` directly, or
force stage 2 with a zero stage-1 budget. A certificate must never be
``resolved`` when the smallest elastic eigenvalue is not proven above the gate;
it may refuse (``unresolved``). Since design B (owner, 2026-12-04) stage 2 is one
bordered inertia count at the gate: no Lanczos, Ritz pairs or residual bounds;
tests of those deleted parts were replaced by tests of the count and allowances.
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
# Stage 2 counts only with PARDISO (no other backend, no retry).
needs_pardiso = pytest.mark.skipif(not linalg._HAS_PYPARDISO, reason="stage 2 counts with PyPardiso only")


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
    assert mechanism["status"] == "resolved"
    if not linalg._HAS_PYPARDISO:  # stage 2 unavailable: main's classifier, no budget
        assert mechanism["decided_by"] == "stage1_lanczos"
        assert mechanism["operator_applications"] > 50 and "stage2_unavailable" in mechanism
        return
    assert mechanism["decided_by"] == "stage2_certificate"
    assert mechanism["stage1_application_budget"] == 50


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


def test_h1_pivot_growth_inertia_count_is_exact():
    K, U, _ = _pivot_growth_case()
    Q = np.linalg.qr(U/np.linalg.norm(U, axis=0))[0]
    A = K/np.max(np.asarray(abs(K).sum(axis=1)).ravel())
    B = ir._bordered(sparse.csr_matrix(A), Q, 4e-9)
    if not linalg._HAS_PYPARDISO:
        with pytest.raises(ir._InertiaUnavailable):
            ir._pardiso_inertia(B)
        return
    expected = int(np.count_nonzero(np.linalg.eigvalsh(B.toarray()) < 0))
    assert ir._pardiso_inertia(B)["negative"] == expected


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


def test_stage2_never_calls_lanczos(monkeypatch):
    monkeypatch.setattr(ir, "eigsh", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Lanczos in stage 2")))
    K = sparse.diags([0.]*6+[-1., 1.], format="csr")
    assert certify(K, np.eye(8, 6), np.ones(8), None)["status"] == "unresolved"
    K = sparse.diags([0.]*6+[1., 1.], format="csr")
    assert certify(K, np.eye(8, 6), np.ones(8), None)["status"] == (
        "resolved" if linalg._HAS_PYPARDISO else "unresolved")


@needs_pardiso
def test_ninefold_minimum_is_resolved_as_on_main(monkeypatch):
    """PARDISO 0.4.7/MKL 2026.0 fails this 21-order bordered matrix (error -2); with no
    retry the certificate refuses as unavailable and main's classifier resolves it."""
    K = sparse.diags([0.]*6+[1.]*9, format="csr")
    result = certify(K, np.eye(15, 6), np.ones(15), None)
    if result["status"] == "resolved":
        assert result["inertia_eigenvalues_below_shift"] == 0
        assert 1e-12 < result["certified_lower_bound"] <= 2e-12
    else:
        assert result.get("inertia_count_unavailable") and "refusal" not in result, result
    _stage2_only(monkeypatch)
    mechanism = ir._mechanism_check(K, np.eye(15, 6), np.ones(15), None)
    assert mechanism["status"] == "resolved", mechanism


@pytest.mark.parametrize("make", [lambda: bar(), lambda: bar(n=64), lambda: folded_thin_plate(4)])
def test_stage2_resolves_mains_regression_models(monkeypatch, make):
    if not linalg._HAS_PYPARDISO:
        pytest.skip("stage 2 needs PyPardiso; without it main's classifier decides (test_rb_without_pardiso_*)")
    _stage2_only(monkeypatch)
    model = make()
    mechanism = solve_inertia_relief(model).diagnostics["mechanism"]
    assert mechanism["status"] == "resolved", mechanism
    assert mechanism["decided_by"] == "stage2_certificate"
    assert mechanism["method"] == "bordered_inertia_count_at_gate"
    assert mechanism["certified_lower_bound"] <= _dense_elastic_spectrum(model)[0]


@pytest.mark.parametrize("route", ["no_pardiso", "perturbed_pivots"])
@pytest.mark.parametrize("make", [lambda: bar(), lambda: bar(n=4, consistent=False), lambda: bar(n=512),
                                  lambda: folded_thin_plate(4)])
def test_without_an_unperturbed_pardiso_factor_no_new_refusal(monkeypatch, route, make):
    """Coordinator: no PARDISO -> stage 1 without a budget, exactly main's classifier.
    Perturbed PARDISO pivots -> no retry: stage 1 again runs without a budget."""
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
    assert mechanism["decided_by"] == "stage1_lanczos"
    assert mechanism["method"] == "scaled_projected_lanczos"
    if route == "no_pardiso" or not linalg._HAS_PYPARDISO:
        assert "pypardiso" in mechanism["stage2_unavailable"]
    else:
        # the handover's reference count meets the perturbation first
        assert "PardisoPerturbedPivotError" in mechanism["stage2_unavailable"]


def test_unavailable_count_falls_back_to_mains_classifier(monkeypatch):
    if not linalg._HAS_PYPARDISO:
        pytest.skip("PyPardiso is not installed")
    _stage2_only(monkeypatch)

    def perturbed(*args, **kwargs):
        raise linalg.PardisoPerturbedPivotError(1, phase=12, mtype=-2)
    monkeypatch.setattr(linalg, "_pardiso_full_factorize", perturbed)
    result = solve_inertia_relief(folded_thin_plate(4))
    assert result.converged, result.to_dict()
    mechanism = result.diagnostics["mechanism"]
    assert mechanism["decided_by"] == "stage1_lanczos"
    assert "PardisoPerturbedPivotError" in mechanism["stage2_unavailable"]
    # the certificate itself refuses typed
    assert "Inertia count unavailable" in certify(*_mechanism_inputs(folded_thin_plate(4)), None)["error"]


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


@needs_pardiso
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
    """Owner D2: beyond 1e200 stage 2 refuses (typed); just inside, it certifies."""
    K = sparse.diags([0.]*6+[1e308, 5e307], format="csr")
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == "unresolved" and "magnitude" in result["error"], result
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), 1e199*np.array([[2., .5], [.25, 1.]])))
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == ("resolved" if linalg._HAS_PYPARDISO else "unresolved"), result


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
    assert mechanism["decided_by"] == "stage1_lanczos"
    assert ("ILP64" if linalg._HAS_PYPARDISO else "pypardiso") in mechanism["stage2_unavailable"]
    assert not reached

def test_r2_failed_check_solve_refuses(monkeypatch):
    if not linalg._HAS_PYPARDISO:
        pytest.skip("PyPardiso is not installed")

    def fail(self, rhs):
        raise RuntimeError("injected solve failure")
    monkeypatch.setattr(ir._PardisoLDLT, "solve", fail)
    _stage2_only(monkeypatch)
    mechanism = solve_inertia_relief(folded_thin_plate(4)).diagnostics["mechanism"]
    assert mechanism["decided_by"] == "stage1_lanczos"  # main's classifier, no budget
    assert "injected" in mechanism["stage2_unavailable"]
    assert certify(*_mechanism_inputs(folded_thin_plate(4)), None)["status"] == "unresolved"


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
    if not linalg._HAS_PYPARDISO:
        pytest.skip("stage 2 needs PyPardiso; without it main's classifier decides (test_rb_without_pardiso_*)")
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

def test_r3_exactly_symmetric_subnormal_stiffness_refuses():
    """Owner D2 (was: used unchanged): subnormal-range stiffness is out of the certified range."""
    tiny = 5e-324
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), tiny*np.array([[3., 1.], [1., 3.]])))
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == "unresolved" and "magnitude" in result["error"], result


def test_r3_nonsymmetric_subnormal_stiffness_refuses():
    tiny = 5e-324
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), tiny*np.array([[3., 1.], [3., 3.]])))
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == "unresolved"
    assert "magnitude" in result["error"]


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


# --- design B: inertia count at the gate (owner-approved, 2026-12-04) --------------

def _spring_mechanism(c):
    """Six rigid unit DOFs plus a free spring pair: a true mechanism (null vector (1, 1))."""
    K = sparse.csr_matrix(block_diag(np.zeros((6, 6)), c*np.array([[1., -1.], [-1., 1.]])))
    return K, np.eye(8, 6), np.r_[np.ones(6), 3.7, 1.3]


@pytest.mark.parametrize("c", [1e-315, 1e-310, 1e-300, 1e300])
def test_b_extreme_stiffness_magnitude_never_certifies_a_mechanism(c):
    """Design review 2a: fl(D K D) in the subnormal range is not D K D (false pass at 1e-315)."""
    K, R, scale = _spring_mechanism(c)
    result = certify(K, R, scale, None)
    assert result["status"] == "unresolved", result


@pytest.mark.parametrize("smallest", [0., -1e-14, 5e-13, 1e-12, 1.5e-12, 2e-12])
def test_b_smallest_at_or_near_the_gate_is_never_certified(smallest):
    """Owner D1: (1e-12, 2e-12] is the refused band (main resolved 1.5e-12 and 2e-12)."""
    K = sparse.diags([0.]*6+[smallest, 1.], format="csr")
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] != "resolved", result
    if smallest != 0. and linalg._HAS_PYPARDISO:  # zero is caught earlier as a zero-stiffness mechanism
        assert "refused band" in result["error"]
        assert result["inertia_eigenvalues_below_shift"] == 1


@needs_pardiso
def test_b_three_times_the_gate_is_certified():
    K = sparse.diags([0.]*6+[3e-12, 1.], format="csr")
    result = certify(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == "resolved", result


def test_b_pardiso_factor_error_is_compared_with_the_allowance(monkeypatch):
    """Design review 2c: a PARDISO solve backward error that cannot fit the allowance refuses."""
    if not linalg._HAS_PYPARDISO:
        pytest.skip("PyPardiso is not installed")
    monkeypatch.setattr(ir, "_solve_backward_error", lambda B, solve: 5e-13)
    result = certify(*_mechanism_inputs(bar()), None)
    assert result["status"] == "unresolved", result
    assert "factor backward error bound" in result["error"]


def _mechanism_inputs(model):
    """K_red, rigid columns and scale exactly as the solver passes them to the classifier."""
    captured = {}
    real = ir._mechanism_check

    def capture(K, R, scale, token):
        captured.update(K=K, R=R, scale=scale)
        return real(K, R, scale, token)
    mp = pytest.MonkeyPatch()
    mp.setattr(ir, "_mechanism_check", capture)
    try:
        solve_inertia_relief(model)
    finally:
        mp.undo()
    return captured["K"], captured["R"], captured["scale"]


def _exact_inertia(M):
    """Exact inertia of a symmetric float matrix (rational LDL^T with 1x1/2x2 pivots)."""
    from fractions import Fraction
    a = [[Fraction(float(x)) for x in row] for row in M]
    positive = negative = 0
    while a:
        k = next((i for i in range(len(a)) if a[i][i] != 0), None)
        if k is not None:
            p = a[k][k]
            positive, negative = positive+(p > 0), negative+(p < 0)
            rest = [i for i in range(len(a)) if i != k]
            a = [[a[i][j]-a[i][k]*a[k][j]/p for j in rest] for i in rest]
            continue
        pair = next(((i, j) for i in range(len(a)) for j in range(i+1, len(a)) if a[i][j] != 0), None)
        if pair is None:
            return positive, negative, len(a)
        i, j = pair
        b = a[i][j]  # pivot [[0, b], [b, 0]]: one positive, one negative
        positive, negative = positive+1, negative+1
        rest = [r for r in range(len(a)) if r not in pair]
        # inverse of [[0, b], [b, 0]] is [[0, 1/b], [1/b, 0]]
        a = [[a[r][c]-(a[r][i]*a[j][c]+a[r][j]*a[i][c])/b for c in rest] for r in rest]
    return positive, negative, 0


@pytest.mark.parametrize("seed", range(6))
def test_b_congruence_lemma_never_loses_a_negative_eigenvalue(seed):
    """Lemma E: if the compression has an eigenvalue <= t - delta, every symmetric E with
    ||E||_2 < delta/kappa leaves at least seven negative eigenvalues (exact inertia)."""
    rng = np.random.default_rng(seed)
    n = 9
    M = rng.normal(size=(n, n))
    A = M+M.T
    A /= np.max(np.abs(A).sum(axis=1))
    V = rng.normal(size=(n, 6))
    V /= np.linalg.norm(V, axis=0)
    Z = np.linalg.svd(V, full_matrices=True)[0][:, 6:]
    smallest = np.linalg.eigvalsh(Z.T @ A @ Z)[0]
    delta = 1e-3
    shift = smallest+delta
    alpha = np.max(np.abs(A).sum(axis=1))*(1+1e-12)
    sigma = min(1., np.linalg.svd(V, compute_uv=False)[-1])
    kappa = (.5*(alpha+np.sqrt(alpha**2+4.)))**2/sigma**2
    B = np.block([[A-shift*np.eye(n), V], [V.T, np.zeros((6, 6))]])
    size = .99*delta/kappa
    perturbations = [size*np.eye(n+6)]
    for _ in range(3):
        X = rng.normal(size=(n+6, n+6))
        X = X+X.T
        perturbations.append(size*X/np.linalg.norm(X, 2)/(1+1e-9))
    for E in perturbations:
        positive, negative, zero = _exact_inertia(B+E)
        assert negative >= 7, (seed, negative)


def test_b_formation_bound_covers_the_exact_formation_error():
    """Lemma A: ||A - sym(D K D)/N||_inf (exact rationals) <= delta_A, near both range ends."""
    from fractions import Fraction
    rng = np.random.default_rng(3)
    for magnitude in (1e-199, 1., 1e198):
        n = 12
        M = rng.normal(size=(n, n))*(rng.uniform(size=(n, n)) < .5)*np.logspace(0, -120, n)[None, :]
        K = sparse.csr_matrix(magnitude*(M+.3*M.T))
        scale = rng.uniform(.2, 5., n)
        A, formed = ir._formed_scaled_stiffness(K, scale)
        assert A is not None, formed
        N = Fraction(formed["stiffness_scale"])
        Kd, Ad = K.toarray(), A.toarray()
        d = [Fraction(float(x)) for x in scale]
        worst = 0.
        for i in range(n):
            row = sum(abs(Fraction(float(Ad[i, j])) - (d[i]*Fraction(float(Kd[i, j]))*d[j]
                                                       + d[j]*Fraction(float(Kd[j, i]))*d[i])/2/N)
                      for j in range(n))
            worst = max(worst, float(row))
        assert worst <= formed["delta_A"], (magnitude, worst, formed["delta_A"])


# --- design B review round (Codex astra on 7d3e33f46) --------------------------------

def test_rb_h1_underflow_before_rescaling_is_never_certified():
    """H1: d_i k_ij underflows before the large d_j; the exact compression is zero."""
    K = sparse.csr_matrix(block_diag(np.zeros((5, 5)), np.array([[2.**-651, 2.**-1074], [2.**-1074, 0.]])))
    scale = np.r_[np.ones(5), .25, 2.**420]
    R = np.zeros((7, 6))
    R[:5, :5] = np.eye(5)
    R[5:, 5] = scale[5:]  # scaled rigid direction (1, 1)
    assert certify(K, R, scale, None)["status"] != "resolved"


def test_rb_h2_noncanonical_duplicates_are_not_coalesced_or_certified():
    """H2: duplicates summing exactly to zero must not be rounded to a stiffness."""
    data = np.r_[2.**56, -1., -2.**56, 1., 1.]
    indices = np.r_[6, 6, 6, 6, 7]
    indptr = np.r_[np.zeros(7, dtype=int), 4, 5]
    K = sparse.csr_matrix((data, indices, indptr), shape=(8, 8))
    before = (K.data.copy(), K.indices.copy(), K.indptr.copy())
    assert certify(K, np.eye(8, 6), np.ones(8), None)["status"] != "resolved"
    for kept, now in zip(before, (K.data, K.indices, K.indptr)):
        np.testing.assert_array_equal(kept, now)


def test_rb_h3_backward_error_never_hides_an_overflow():
    B = sparse.diags([2., 1.], format="csr")
    value = ir._solve_backward_error(B, lambda rhs: np.array([1e307, 1e308]))
    assert not value < .4, value


@pytest.mark.parametrize("setting", ["ILP64", "GNU,ILP64", "gnu,ilp64"])
def test_rb_h4_ilp64_environment_settings_are_refused(monkeypatch, setting):
    monkeypatch.setenv("MKL_INTERFACE_LAYER", setting)
    assert not ir._pardiso_available()[0]


def test_rb_h4_programmatic_ilp64_interface_is_refused(monkeypatch):
    if not linalg._HAS_PYPARDISO:
        pytest.skip("PyPardiso is not installed")
    monkeypatch.delenv("MKL_INTERFACE_LAYER", raising=False)
    monkeypatch.setattr(ir, "_mkl_interface_layer", lambda *a: 1)
    assert not ir._pardiso_available()[0]


def _exact_leading_minors_positive(M):
    """Sylvester's criterion with exact rational determinants (fraction-free elimination)."""
    from fractions import Fraction
    order = len(M)
    for k in range(1, order+1):
        a = [list(row[:k]) for row in M[:k]]
        det = Fraction(1)
        for c in range(k):
            pivot = next((r for r in range(c, k) if a[r][c] != 0), None)
            if pivot is None:
                return False
            if pivot != c:
                a[c], a[pivot] = a[pivot], a[c]
                det = -det
            det *= a[c][c]
            for r in range(c+1, k):
                f = a[r][c]/a[c][c]
                a[r] = [x-f*y for x, y in zip(a[r], a[c])]
        if det <= 0:
            return False
    return True


def test_rb_m2_positive_definiteness_uses_the_exact_shift():
    """M2: the test is of G - tau I in exact arithmetic, not of its rounded value."""
    from fractions import Fraction
    u = 2.**-53
    H = np.array([[0, -8, -8], [-8, -3, -5], [-8, -5, 0]])
    G = np.eye(6)
    G[:3, :3] = 1.+u*H
    disagreed_with_rounded = False
    for fraction in (.999, .5, .1, 1e-3):
        tau = fraction*float(np.linalg.eigvalsh(G)[0])
        exact = _exact_leading_minors_positive(
            [[Fraction(float(G[i, j]))-(Fraction(tau) if i == j else 0) for j in range(6)] for i in range(6)])
        rounded = _exact_leading_minors_positive([[Fraction(float(x)) for x in row] for row in G-tau*np.eye(6)])
        disagreed_with_rounded |= exact != rounded
        assert ir._exactly_positive_definite(G, tau) == exact, fraction
    assert disagreed_with_rounded  # the case exercises the rounding of the shift


def test_rb_m4_six_dof_is_settled_by_stage1(monkeypatch):
    """Stage 1 decides n == 6 before any handover (main's verdict); the
    certificate itself never resolves an empty elastic complement."""
    _stage2_only(monkeypatch)
    assert certify(sparse.csr_matrix((6, 6)), np.eye(6), np.ones(6), None)["status"] != "resolved"
    mechanism = ir._mechanism_check(sparse.csr_matrix((6, 6)), np.eye(6), np.ones(6), None)
    assert mechanism["decided_by"] == "stage1_lanczos" and mechanism["status"] == "resolved"


def test_rb_without_pardiso_stage1_runs_as_on_main(monkeypatch):
    """Coordinator: no new refusal without PARDISO; stage 1 without a budget, as on main."""
    _no_pardiso(monkeypatch)
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", 50)
    inputs = _mechanism_inputs(folded_thin_plate(4))
    mechanism = ir._mechanism_check(*inputs, None)
    main = ir._lanczos_mechanism_check(*inputs, None, float("inf"))
    # main's stage 1 is not bit-reproducible run to run (ARPACK/BLAS): compare
    # the route, fields and verdict, not the iteration count.
    assert mechanism["decided_by"] == "stage1_lanczos"
    assert mechanism["operator_applications"] > 50  # no budget
    assert set(mechanism) == set(main) | {"decided_by", "stage2_unavailable", "stage1_application_budget"}
    assert mechanism["status"] == main["status"] == "resolved"
    assert mechanism["method"] == main["method"] == "scaled_projected_lanczos"


# --- final fix round (Codex astra verification of 8fb1792f2) -----------------------

def _duplicate_mechanism():
    data = np.r_[2.**56, -1., -2.**56, 1., 1.]
    indices = np.r_[6, 6, 6, 6, 7]
    indptr = np.r_[np.zeros(7, dtype=int), 4, 5]
    return sparse.csr_matrix((data, indices, indptr), shape=(8, 8))


def test_rf_caller_matrix_is_never_mutated_by_either_stage(monkeypatch):
    """High: stage 1's abs(K) coalesced the caller's duplicates (main 4f15493 does too).

    Exact entry (6, 6) is 0 (a mechanism) while floating summation gives 1, so
    the verdict is the typed duplicate refusal, never ``resolved``.
    """
    _stage2_only(monkeypatch)
    K = _duplicate_mechanism()
    before = (K.data.copy(), K.indices.copy(), K.indptr.copy())
    results = [ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None) for _ in range(2)]
    for kept, now in zip(before, (K.data, K.indices, K.indptr)):
        np.testing.assert_array_equal(kept, now)
    for result in results:
        if linalg._HAS_PYPARDISO:
            assert result["status"] == "unresolved", result
            assert result["refusal"] == "duplicate_cancellation", result
        else:  # no usable PARDISO at the handover: main's verdict
            assert result["decided_by"] == "stage1_lanczos" and "refusal" not in result, result


@pytest.mark.parametrize("pardiso", [True, False])
@pytest.mark.parametrize("budget", [0, 8000])
def test_dup_cancelling_duplicates_are_refused_after_handover(monkeypatch, pardiso, budget):
    """Owner contract 2026-12-05: the duplicate refusal applies only after the
    handover with a usable PARDISO; a case stage 1 decides within its budget,
    or any case without PARDISO, keeps main's verdict (here main resolves)."""
    if not pardiso:
        _no_pardiso(monkeypatch)
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", budget)
    K = _duplicate_mechanism()
    before = K.data.copy()
    result = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    np.testing.assert_array_equal(K.data, before)
    if budget == 0 and pardiso and linalg._HAS_PYPARDISO:
        assert (result["status"], result.get("refusal")) == ("unresolved", "duplicate_cancellation")
    else:
        assert result["decided_by"] == "stage1_lanczos" and "refusal" not in result
        assert result["status"] == _stage1_main(K, np.eye(8, 6), np.ones(8))["status"]


def _split_diagonal(first, second):
    """8-DOF springs with entries (6, 6) and (7, 7) stored as the given duplicates."""
    data = np.r_[first, second]
    indices = np.r_[[6]*len(first), [7]*len(second)]
    indptr = np.r_[np.zeros(7, dtype=int), len(first), len(data)]
    return sparse.csr_matrix((data, indices, indptr), shape=(8, 8))


@pytest.mark.parametrize("pardiso", [True, False])
@pytest.mark.parametrize("K", [
    sparse.diags([0.]*6+[1., 1.], format="csr"),       # canonical
    _split_diagonal([.25, .5, .25], [1.]),             # ordinary assembly
    _split_diagonal([.1, .2, .7], [.3, .3, .4]),       # rounded, not cancelling
    _split_diagonal([.1, .2, -.3, 1.], [1.]),          # roundoff-level cancellation
    _split_diagonal([2.**30, 1., -2.**30], [1.]),      # cancelling but summed exactly
], ids=["canonical", "assembled", "rounded", "roundoff", "exact"])
def test_dup_ordinary_matrices_are_not_refused(monkeypatch, pardiso, K):
    if not pardiso:
        _no_pardiso(monkeypatch)
    result = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == "resolved" and "refusal" not in result, result
    assert result["decided_by"] == "stage1_lanczos"
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", 0)  # after a handover too
    result = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert result["status"] == "resolved" and "refusal" not in result, result


def test_rf_broken_pardiso_wrapper_falls_back_to_mains_classifier(monkeypatch):
    """Medium: a wrapper failure (not a numerical one) means stage 2 is unavailable."""
    if not linalg._HAS_PYPARDISO:
        pytest.skip("PyPardiso is not installed")
    _stage2_only(monkeypatch)

    class Broken:
        def __init__(self, matrix):
            raise ImportError("injected wrapper failure")
    monkeypatch.setattr(ir, "_PardisoLDLT", Broken)
    K = sparse.diags([0.]*6+[1.5e-12, 1.], format="csr")
    mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    main = ir._lanczos_mechanism_check(K, np.eye(8, 6), np.ones(8), None, float("inf"))
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == main["status"]


def test_rf_availability_check_has_no_process_wide_mkl_effect_when_stage1_decides(monkeypatch):
    """Medium: MKL_Set_Interface_Layer is only called right before PARDISO is used."""
    calls = []
    monkeypatch.setattr(ir, "_mkl_interface_layer", lambda *a: calls.append(1) or 0)
    mechanism = ir._mechanism_check(*_mechanism_inputs(bar()), None)
    assert mechanism["decided_by"] == "stage1_lanczos"
    assert not calls


def test_rf_programmatic_ilp64_before_pardiso_falls_back_to_stage1(monkeypatch):
    if not linalg._HAS_PYPARDISO:
        pytest.skip("PyPardiso is not installed")
    _stage2_only(monkeypatch)
    monkeypatch.setattr(ir, "_mkl_interface_layer", lambda *a: 1)
    reached = []
    monkeypatch.setattr(linalg, "_new_mkl_owner", lambda *a, **k: reached.append(1))
    mechanism = ir._mechanism_check(*_mechanism_inputs(bar()), None)
    assert mechanism["decided_by"] == "stage1_lanczos" and not reached


def test_rf_six_dof_shortcut_checks_finite_inputs():
    K = sparse.csr_matrix(np.full((6, 6), np.nan))
    assert certify(K, np.eye(6), np.ones(6), None)["status"] != "resolved"
    assert certify(sparse.csr_matrix((6, 6)), np.eye(6), -np.ones(6), None)["status"] != "resolved"


# --- class rule (Codex verification of 8567346f0): stage 2 only upgrades ----------

def _stage1_main(K, R, scale):
    return ir._lanczos_mechanism_check(K.copy(), R, scale, None, float("inf"))


def test_rc_allowance_refusal_before_the_count_falls_back_to_mains_classifier(monkeypatch):
    """Medium 1: cancelling (exactly summed) duplicates: stage 2 never sums duplicates."""
    _stage2_only(monkeypatch)
    data = np.r_[[0.]*6, 2.**30, 1., -2.**30, 1.]
    K = sparse.csr_matrix((data, np.r_[np.arange(6), 6, 6, 6, 7], np.r_[np.arange(7), 9, 10]), shape=(8, 8))
    R, scale = np.eye(8, 6), np.ones(8)
    assert "canonical" in certify(K, R, scale, None)["error"]
    mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == _stage1_main(K, R, scale)["status"] == "resolved"


def test_rc_overflowing_formation_bound_falls_back_to_mains_classifier(monkeypatch):
    """Medium 3: an in-range norm with a large split duplicate overflows delta_A."""
    _stage2_only(monkeypatch)
    data = np.r_[[0.]*6, 5e149, 5e149, 1e150]
    K = sparse.csr_matrix((data, np.r_[np.arange(6), 6, 6, 7], np.r_[np.arange(7), 8, 9]), shape=(8, 8))
    R, scale = np.eye(8, 6), np.ones(8)
    assert certify(K, R, scale, None)["status"] == "unresolved"
    mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == _stage1_main(K, R, scale)["status"] == "resolved"


def test_rc_release_failure_after_a_count_falls_back_to_mains_classifier(monkeypatch):
    """Medium 4: a recorded release error is not a clean stage-2 verdict."""
    if not linalg._HAS_PYPARDISO:
        pytest.skip("PyPardiso is not installed")
    _stage2_only(monkeypatch)
    monkeypatch.setattr(linalg._MklSolverOwner, "release", lambda self: (True, OSError("injected release")))
    K = sparse.diags([0.]*6+[1., 1.], format="csr")
    mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert "injected release" in mechanism["stage2_unavailable"]
    assert mechanism["status"] == "resolved"


def test_rc_missing_wrapper_on_handover_gives_mains_verdict(monkeypatch):
    """After the handover side effects of loading PARDISO are accepted (owner
    2026-12-05); a missing wrapper must give main's verdict."""
    if not linalg._HAS_PYPARDISO:
        pytest.skip("PyPardiso is not installed")
    _stage2_only(monkeypatch)
    monkeypatch.setitem(sys.modules, "pypardiso", None)  # import raises ImportError
    monkeypatch.setattr(linalg, "_PYPARDISO_SOLVER_CLASS", None)
    K = sparse.diags([0.]*6+[1., 1.], format="csr")
    mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == _stage1_main(K, np.eye(8, 6), np.ones(8))["status"] == "resolved"


def test_rc_d1_and_d2_refusals_stand(monkeypatch):
    _stage2_only(monkeypatch)
    K, R, scale = _spring_mechanism(1e-300)
    assert certify(K, R, scale, None)["refusal"] == "D2_magnitude_range"
    if linalg._HAS_PYPARDISO:  # without PARDISO main's classifier decides (no stage 2)
        assert ir._mechanism_check(K, R, scale, None)["refusal"] == "D2_magnitude_range"
        K = sparse.diags([0.]*6+[1.5e-12, 1.], format="csr")
        mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
        assert mechanism["decided_by"] == "stage2_certificate"
        assert mechanism["refusal"] == "D1_refused_band" and mechanism["status"] == "unresolved"


# --- simplification by class (Astra verification of f912e418a) ----------------------

def _forced_handover(monkeypatch):
    _stage2_only(monkeypatch)
    return np.eye(8, 6), np.ones(8)


@needs_pardiso
def test_sc_unusable_wrapper_is_checked_before_any_stage2_verdict(monkeypatch):
    """Medium 1: a blocked wrapper (import fails) made stage 2 return D2 before the count."""
    R, scale = _forced_handover(monkeypatch)
    monkeypatch.setitem(sys.modules, "pypardiso", None)
    monkeypatch.setattr(linalg, "_PYPARDISO_SOLVER_CLASS", None)
    K = sparse.diags([0.]*6+[1e250, 1e250], format="csr")
    mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == _stage1_main(K, R, scale)["status"] == "resolved"


@needs_pardiso
def test_sc_wrapper_without_solver_class_gives_mains_verdict(monkeypatch):
    """An importable pypardiso without PyPardisoSolver: main's verdict (the
    environment it leaves after the handover is accepted, owner 2026-12-05)."""
    import types
    R, scale = _forced_handover(monkeypatch)
    monkeypatch.setitem(sys.modules, "pypardiso", types.ModuleType("pypardiso"))
    monkeypatch.setattr(linalg, "_PYPARDISO_SOLVER_CLASS", None)
    K = sparse.diags([0.]*6+[1., 1.], format="csr")
    mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == _stage1_main(K, R, scale)["status"] == "resolved"


@needs_pardiso
def test_sc_failed_count_and_release_never_give_a_stage2_verdict(monkeypatch):
    """Medium 4: zero solve + release failure; the retry used to accept a dense D1."""
    R, scale = _forced_handover(monkeypatch)
    monkeypatch.setattr(ir._PardisoLDLT, "solve", lambda self, rhs: np.zeros_like(rhs))
    monkeypatch.setattr(linalg._MklSolverOwner, "release", lambda self: (True, OSError("injected release")))
    K = sparse.diags([0.]*6+[1.5e-12, 1.], format="csr")
    mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == _stage1_main(K, R, scale)["status"]


def _overflowing_exact_zero():
    """K[6, 6] stored as (-F, -h, -h, F, 2h): exactly zero, floating sum 2h; fsum overflows."""
    F, h = float(np.finfo(float).max), 2.**969
    data = np.r_[-F, -h, -h, F, 2*h, 2*h]
    return sparse.csr_matrix((data, np.r_[[6]*5, 7], np.r_[[0]*7, 5, 6]), shape=(8, 8))


@pytest.mark.parametrize("pardiso", [True, False])
@pytest.mark.parametrize("budget", [0, 8000])
def test_sc_unestablished_exact_duplicate_sum_is_refused(monkeypatch, pardiso, budget):
    """High: fsum overflowed, admission compared inf <= inf and stage 1 resolved a mechanism."""
    if not pardiso:
        _no_pardiso(monkeypatch)
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", budget)
    K = _overflowing_exact_zero()
    before = K.data.copy()
    scale = np.r_[np.ones(6), 2.**-485, 2.**-485]
    result = ir._mechanism_check(K, np.eye(8, 6), scale, None)
    np.testing.assert_array_equal(K.data, before)
    if budget == 0 and pardiso and linalg._HAS_PYPARDISO:
        assert (result["status"], result.get("refusal")) == ("unresolved", "duplicate_cancellation"), result
    else:  # stage 1 decided within its budget, or no PARDISO: main's verdict
        assert result["decided_by"] == "stage1_lanczos" and "refusal" not in result, result
        assert result["status"] == _stage1_main(K, np.eye(8, 6), scale)["status"]


def test_sc_overflowing_floating_duplicate_sum_is_never_resolved(monkeypatch):
    """Stage 1 refuses it before any operator application (main's verdict);
    the admission's own refusal is checked directly."""
    _stage2_only(monkeypatch)
    K = _split_diagonal([1e308, 1e308], [1.])
    result = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert (result["decided_by"], result["status"]) == ("stage1_lanczos", "unresolved"), result
    assert "overflows" in ir._duplicate_cancellation(K, np.ones(8))


@needs_pardiso
def test_sc_forged_canonical_flag_does_not_skip_admission(monkeypatch):
    _stage2_only(monkeypatch)
    K = _duplicate_mechanism()
    K.has_canonical_format = True  # scipy trusts the flag; the admission must not
    result = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert result.get("refusal") == "duplicate_cancellation", result


def test_sc_exactly_summed_duplicates_never_reach_stage2(monkeypatch):
    """Medium 5: stage 2's reduceat summed (2^56, -2^56, 1) to 0 and refused D2."""
    _stage2_only(monkeypatch)
    data = np.r_[[0.]*6, 2.**56, -2.**56, 1.]
    K = sparse.csr_matrix((data, np.r_[np.arange(6), 6, 6, 6], np.r_[np.arange(7), 9]), shape=(7, 7))
    R, scale = np.eye(7, 6), np.ones(7)
    mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert ("canonical" if linalg._HAS_PYPARDISO else "pypardiso") in mechanism["stage2_unavailable"]
    assert mechanism["status"] == _stage1_main(K, R, scale)["status"] == "resolved"


def test_sc_overflow_traps_do_not_escape_the_check(monkeypatch):
    """Medium 6: under errstate(over='raise') stage 2's duplicate sums raised FloatingPointError."""
    R, scale = _forced_handover(monkeypatch)
    K = _split_diagonal([2.**1023, -2.**1023, 1.], [1.])
    with np.errstate(over="raise"):
        mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == _stage1_main(K, R, scale)["status"] == "resolved"


@needs_pardiso
def test_sc_budgeted_stage1_never_decides_after_the_budget(monkeypatch):
    """Medium 7: the final residual application (budget + 1) bypassed the budget."""
    budget = 40
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", budget)
    def exact_after_budget(operator, **kwargs):
        n = operator.shape[0]
        for _ in range(budget):
            operator.matvec(np.ones(n))
        vector = np.zeros((n, 1))
        vector[6] = 1.
        return np.array([1.5e-12]), vector
    monkeypatch.setattr(ir, "eigsh", exact_after_budget)
    K = sparse.diags([0.]*6+[1.5e-12, 1.], format="csr")
    mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert mechanism["decided_by"] == "stage2_certificate", mechanism
    assert mechanism["refusal"] == "D1_refused_band"


# --- stage 1 first (owner contract 2026-12-05; Astra verification of d431df0c0) ---------

def _unusable_solver_class(monkeypatch):
    import types
    module = types.ModuleType("pypardiso")
    module.PyPardisoSolver = object
    monkeypatch.setitem(sys.modules, "pypardiso", module)
    monkeypatch.setattr(linalg, "_PYPARDISO_SOLVER_CLASS", None)


def _ilp64_layer(monkeypatch):
    monkeypatch.setattr(ir, "_mkl_interface_layer", lambda *a: 1)


@needs_pardiso
@pytest.mark.parametrize("unusable", [_unusable_solver_class, _ilp64_layer], ids=["object_solver", "ilp64"])
def test_sf_unusable_pardiso_at_handover_gives_mains_verdict_not_d2(monkeypatch, unusable):
    """Medium: PyPardisoSolver=object (or an ILP64 layer) gave D2 before any usability check."""
    R, scale = _forced_handover(monkeypatch)
    unusable(monkeypatch)
    K = sparse.diags([0.]*6+[1e250, 1e250], format="csr")
    mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos" and "refusal" not in mechanism, mechanism
    assert mechanism["status"] == _stage1_main(K, R, scale)["status"] == "resolved"


class _RaisingModule:
    def __getattr__(self, name):
        if name == "PyPardisoSolver":
            raise OSError("injected wrapper failure")
        raise AttributeError(name)


@pytest.mark.parametrize("budget", [0, 8000])
def test_sf_wrapper_raising_on_attribute_access_never_escapes(monkeypatch, budget):
    """Medium: a pypardiso whose attribute access raises OSError escaped the classifier."""
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", budget)
    monkeypatch.setitem(sys.modules, "pypardiso", _RaisingModule())
    monkeypatch.setattr(linalg, "_PYPARDISO_SOLVER_CLASS", None)
    K = sparse.diags([0.]*6+[1., 1.], format="csr")
    mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert mechanism["decided_by"] == "stage1_lanczos", mechanism
    assert mechanism["status"] == _stage1_main(K, np.eye(8, 6), np.ones(8))["status"] == "resolved"


def test_sf_nothing_of_stage2_runs_when_stage1_decides(monkeypatch):
    """Medium: the eligibility check imported pypardiso (loading MKL) and the
    admission ran on cases stage 1 decides. Main's result, no environment
    write and the same warnings as main."""
    import os
    import warnings

    def forbidden(*args, **kwargs):
        raise AssertionError("stage-2 code ran before the budget was exhausted")
    for name in ("_pardiso_available", "_pardiso_unusable", "_duplicate_cancellation",
                 "_stage2_ineligibility", "_mkl_interface_layer", "_certified_mechanism_check"):
        if hasattr(ir, name):
            monkeypatch.setattr(ir, name, forbidden)
    K, R, scale = sparse.diags([0.]*6+[1., 1.], format="csr"), np.eye(8, 6), np.ones(8)
    environment = dict(os.environ)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mechanism = ir._mechanism_check(K, R, scale, None)
    assert dict(os.environ) == environment and not caught
    main = _stage1_main(K, R, scale)
    assert {**main, "decided_by": "stage1_lanczos"} == mechanism


def test_sf_tiny_positive_duplicates_are_not_refused(monkeypatch):
    """Medium: all-positive (1, 2^-1074, 2^-1074) with scale 0.5 was refused as
    unestablished (the scaled discrepancy 2^-1075 underflowed); main resolves."""
    data = np.r_[1., 2.**-1074, 2.**-1074, 1.]
    K = sparse.csr_matrix((data, np.r_[6, 6, 6, 7], np.r_[[0]*7, 3, 4]), shape=(8, 8))
    R, scale = np.eye(8, 6), np.r_[np.ones(6), .5, 1.]
    assert ir._duplicate_cancellation(K, scale) is None
    for budget in ([0, 8000] if linalg._HAS_PYPARDISO else [8000]):
        monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", budget)
        mechanism = ir._mechanism_check(K, R, scale, None)
        assert mechanism["status"] == "resolved" and "refusal" not in mechanism, (budget, mechanism)


def _coo_cancelling():
    """(6, 6) stored in COO as (1, 2^56, -1, -2^56): exactly 0, COO's floating sum 1."""
    rows = np.r_[6, 6, 6, 6, 7]
    data = np.r_[1., 2.**56, -1., -2.**56, 1.]
    return sparse.coo_matrix((data, (rows, rows)), shape=(8, 8))


def test_sf_coo_duplicates_are_admitted_from_the_stored_entries(monkeypatch):
    """Medium: conversion to CSR summed the COO duplicates before the admission saw them."""
    K = _coo_cancelling()
    assert "cancel" in ir._duplicate_cancellation(K, np.ones(8))
    mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)  # stage 1 decides: main's
    assert mechanism["decided_by"] == "stage1_lanczos" and "refusal" not in mechanism
    if linalg._HAS_PYPARDISO:
        _stage2_only(monkeypatch)
        K = _coo_cancelling()
        mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
        assert (mechanism["status"], mechanism.get("refusal")) == ("unresolved", "duplicate_cancellation")


@pytest.mark.parametrize("budget", [0, 8000])
def test_sf_caller_arrays_are_kept_when_scipy_would_coalesce(monkeypatch, budget):
    """Medium: with has_canonical_format=False on sorted data stage 1's abs(K)
    replaced the caller's data and indices arrays; stage 1 now gets a copy."""
    monkeypatch.setattr(ir, "_STAGE1_APPLICATION_BUDGET", budget)
    K = sparse.diags([0.]*6+[1., 1.], format="csr")
    K.has_canonical_format = False
    arrays = (K.data, K.indices, K.indptr)
    mechanism = ir._mechanism_check(K, np.eye(8, 6), np.ones(8), None)
    assert all(a is b for a, b in zip(arrays, (K.data, K.indices, K.indptr)))
    assert mechanism["status"] == "resolved"


# --- final review (Astra on 0b0eefbab): copies, non-finite acceptance, pair rounding ----

def _main_stage1(K, R, scale):
    """Main 4f15493 runs the unchanged classifier on the caller's K itself."""
    return ir._lanczos_mechanism_check(K, R, scale, None, float("inf"))


def _stale_sorted_flag():
    """Unsorted duplicates with a stale has_sorted_indices=True (scipy trusts it)."""
    K = sparse.csr_matrix((np.array([2.**56, 0., -1., -2.**56, 1., 0., 1.]), [6, 7, 6, 6, 6, 7, 7],
                           [0]*7+[6, 7]), shape=(8, 8))
    K.has_sorted_indices = True
    K.has_canonical_format = False
    return K


def test_fr_stale_sorted_flag_keeps_mains_stage1_verdict():
    """Medium: K.copy() dropped the stale flag, so scipy summed the duplicates
    differently: main unresolved, 0b0eefbab resolved (within the budget)."""
    R, scale = np.eye(8, 6), np.ones(8)
    main = _main_stage1(_stale_sorted_flag(), R, scale)
    mechanism = ir._mechanism_check(_stale_sorted_flag(), R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos"
    assert mechanism["status"] == main["status"] == "unresolved", (main, mechanism)


def test_fr_duplicate_admission_sums_with_the_callers_flags():
    """Same class: the admission compares the exact sums with main's floating
    sums; with the stale flag main keeps several entries per position."""
    assert "one entry per position" in ir._duplicate_cancellation(_stale_sorted_flag(), np.ones(8))


def test_fr_read_only_noncanonical_arrays_behave_as_on_main():
    """Same class: main's in-place coalescing raises on read-only arrays; a
    writeable copy must not turn that into a verdict."""
    def make():
        K = sparse.csr_matrix(([1., 1.], [6, 7], [0]*7+[1, 2]), shape=(8, 8))
        K.has_canonical_format = False
        for array in (K.data, K.indices, K.indptr):
            array.flags.writeable = False
        return K
    R, scale = np.eye(8, 6), np.ones(8)
    with pytest.raises(ValueError) as main:
        _main_stage1(make(), R, scale)
    with pytest.raises(ValueError) as head:
        ir._mechanism_check(make(), R, scale, None)
    assert str(head.value) == str(main.value)


class _NanReferenceSolve:
    def __init__(self, B):
        self.positive = self.negative = 1
        self.release_error = None

    def solve(self, rhs):
        return np.full_like(rhs, np.nan)

    def release(self):
        pass


def test_fr_reference_count_with_a_failed_solve_is_unusable(monkeypatch):
    """Medium: count (1, 1) with a NaN reference solve (infinite error bound)
    passed the usability check and gave D2; unbudgeted stage 1 resolves."""
    _stage2_only(monkeypatch)
    monkeypatch.setattr(ir, "_PardisoLDLT", _NanReferenceSolve)
    monkeypatch.setattr(ir, "_pardiso_available", lambda: (True, ""))
    assert "reference" in ir._pardiso_unusable()
    K, R, scale = sparse.diags([0.]*6+[1e250, 1e250], format="csr"), np.eye(8, 6), np.ones(8)
    mechanism = ir._mechanism_check(K, R, scale, None)
    assert mechanism["decided_by"] == "stage1_lanczos" and "refusal" not in mechanism, mechanism
    assert mechanism["status"] == _main_stage1(K.copy(), R, scale)["status"] == "resolved"


def test_fr_pair_rounding_counts_toward_the_duplicate_gate():
    """Medium: a pair (1, 2^-54) rounds by 2^-54; with a triple in the same
    row the exact relative discrepancy is 1.00004e-12 > 1e-12 but was ignored."""
    x, pair, H = 1e-12-2.**-56, 2.**-54, 2.**56
    K = sparse.csr_matrix(([1., pair, H, x, -H, H, x, -H, 1.], [6, 6, 7, 7, 7, 6, 6, 6, 7],
                           [0]*7+[5, 9]), shape=(8, 8))
    assert "cancel" in ir._duplicate_cancellation(K, np.ones(8))


def test_fr_pairs_alone_are_never_refused():
    """A pair is one rounding (relative u/2): pairs alone never reach the gate."""
    rng = np.random.default_rng(5)
    n = 40
    rows = np.repeat(np.arange(n), 4)
    columns = np.tile(np.arange(4), n) % n
    data = rng.normal(size=rows.size)
    K = sparse.coo_matrix((np.r_[data, data/3], (np.r_[rows, rows], np.r_[columns, columns])), shape=(n, n))
    assert ir._duplicate_cancellation(K, rng.uniform(.5, 2., n)) is None


def test_fr_underflowed_norm_term_is_amplified_by_the_column_scale():
    """Same class: fl(s_r k) rounding up to the smallest subnormal and then
    multiplied by s_c = 2^600 inflated the norm; the lower bound ignored the
    amplification, so an exact relative discrepancy of 1.19e-12 passed."""
    a = 2.**-461
    v = .75*2.**-474 + 2.**-514 + 2.**-520
    K = sparse.csr_matrix(([a, v, -a], [7, 7, 7], [0]*7+[3, 3]), shape=(8, 8))
    scale = np.r_[np.ones(6), 2.**-600, 2.**600]
    floating = (a+v)-a
    assert floating != v and abs(floating-v)/v > 1.1e-12  # exact relative discrepancy
    assert ir._duplicate_cancellation(K, scale) is not None

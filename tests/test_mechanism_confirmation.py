"""The mechanism check against exact zero modes and contradicting evidence.

Reference verdicts come from the construction (known eigenvalues) or from a dense
eigenvalue solution of the elastic complement, never from the Lanczos search.
"""
import numpy as np
import pytest
from scipy import sparse

from anyfesolver import inertia_relief as relief
from anyfesolver.control import CancellationToken, SolveCancelled

_PAIR = .5*np.array([[1., -1.], [-1., 1.]])
_GATE = 1.e-12


def _body(n, elastic=(), low=.4):
    """Six rigid 2-by-2 blocks, one block per (value, 1 + value) in ``elastic``, and a diagonal in [low, 1]."""
    blocks = [_PAIR]*6+[_PAIR+value*np.eye(2) for value in elastic]
    K = sparse.csr_matrix(sparse.block_diag([*blocks, sparse.diags(np.linspace(low, 1., n-2*len(blocks)))], format="csr"))
    K.sort_indices()
    R = np.zeros((n, 6))
    for i in range(6):
        R[2*i:2*i+2, i] = 1.
    return K, R, np.ones(n)


def _check(*body):
    return relief._mechanism_check(*body, None)


@pytest.fixture
def no_pardiso(monkeypatch):
    monkeypatch.setattr(relief, "_stage2", lambda *args: {"status": "unresolved", "error": "PARDISO is not installed"})


@pytest.mark.parametrize("n", [40, 200, 2000, 19_999, 20_000])
@pytest.mark.parametrize("elastic", [(), (0.,), (0., 0., 0.)])
def test_an_exact_zero_mode_beyond_the_six_is_refused_at_every_size(n, elastic):
    made = _check(*_body(n, elastic))
    assert made["status"] == ("unresolved" if elastic else "resolved"), made
    if elastic and made["decided_by"] == "stage1_lanczos":
        assert made["minimum_eigenvalue"] <= _GATE


@pytest.mark.parametrize("n", [200, 20_000])
def test_the_zero_mode_is_refused_without_pardiso(n, no_pardiso):
    assert _check(*_body(n))["status"] == "resolved"
    assert _check(*_body(n, (0.,)))["status"] == "unresolved"


@pytest.mark.parametrize("value,sound", [
    (-1.e-3, False), (-1.e-15, False), (1.e-18, False), (1.e-17, False), (1.e-15, False), (1.e-13, False),
    (.5e-12, False), (1.5e-12, True), (3.e-12, True), (1.e-9, True), (1.e-4, True)])
@pytest.mark.parametrize("n", [200, 20_000])
def test_small_and_negative_modes_are_judged_by_the_same_gate(n, value, sound):
    """1.5e-12 lies in the certificate's refused band: stage 1 decides it, as before."""
    made = _check(*_body(n, (value,)))
    assert made["status"] == ("resolved" if sound else "unresolved"), made


@pytest.mark.parametrize("seed", range(25))
def test_random_bodies_agree_with_a_dense_solution(seed):
    rng = np.random.default_rng(seed)
    blocks, sizes = [], [int(rng.integers(2, 7)) for _ in range(int(rng.integers(6, 9)))]
    for size in sizes:
        k = float(rng.choice([.1, .5, 1., 2., 3.]))
        blocks.append(sparse.diags([np.r_[k, np.full(size-2, 2*k), k], np.full(size-1, -k), np.full(size-1, -k)], [0, 1, -1]))
    values = np.repeat(10**rng.uniform(-2., 0., 12), rng.integers(1, 9, 12))  # repeated and clustered
    K = sparse.csr_matrix(sparse.block_diag([*blocks, sparse.diags(values*(1+1.e-9*rng.normal(size=len(values))))]))
    K.eliminate_zeros()
    K.sort_indices()
    n = K.shape[0]
    R = np.zeros((n, 6))
    for i, start in enumerate(np.cumsum([0, *sizes])[:6]):
        R[start:start+sizes[i], i] = 1.
    dense = K.toarray()/np.abs(K).sum(axis=1).max()
    complement = np.linalg.svd(R, full_matrices=True)[0][:, 6:]
    smallest = np.linalg.eigvalsh(complement.T @ dense @ complement)[0]
    assert (smallest > 1.e-6) == (len(sizes) == 6)
    made = _check(K, R, np.ones(n))
    assert (made["status"] == "resolved") == (len(sizes) == 6), made


def test_a_search_that_the_certificate_contradicts_is_not_accepted(monkeypatch):
    pytest.importorskip("pypardiso")
    # Without the second search: the first one alone reports .4 for this body.
    monkeypatch.setattr(relief, "_confirmed_stage1", relief._lanczos_mechanism_check)
    made = _check(*_body(20_000, (0.,)))
    assert made["status"] == "unresolved" and made["decided_by"] == "stage2_certificate"
    assert made["refusal"] == "D1_refused_band" and made["inertia_eigenvalues_below_shift"] == 1
    assert made["contradicted_search_eigenvalue"] == pytest.approx(.4)


def test_the_certificate_outcome_is_kept_when_the_search_decides():
    pytest.importorskip("pypardiso")
    made = _check(*_body(20_000, (1.5e-12,)))
    assert made["status"] == "resolved" and made["decided_by"] == "stage1_lanczos"
    assert made["certificate_outcome"]["refusal"] == "D1_refused_band"
    assert made["certificate_outcome"]["inertia_eigenvalues_below_shift"] == 1
    assert made["second_search_eigenvalue"] == pytest.approx(1.5e-12, abs=1.e-14)


def test_an_unfinished_second_search_hands_over_or_refuses(monkeypatch, no_pardiso):
    real, calls = relief._lanczos_mechanism_check, []

    def search(K, R, scale, token, budget, lift=0.):
        calls.append((budget, lift))
        if lift:
            return None if budget < float("inf") else {"status": "unresolved", "error": "Lanczos did not converge"}
        return real(K, R, scale, token, budget)

    monkeypatch.setattr(relief, "_lanczos_mechanism_check", search)
    made = _check(*_body(200))
    assert made["status"] == "unresolved" and made["error"] == "Lanczos did not converge"
    lift = relief._SECOND_SEARCH_LIFT
    assert calls == [(8000, 0.), (8000, lift), (float("inf"), 0.), (float("inf"), lift)]


def test_cancellation_is_observed_in_the_second_search(monkeypatch):
    token, real = CancellationToken(), relief._lanczos_mechanism_check

    def search(K, R, scale, token, budget, lift=0.):
        if lift:
            token.cancel()
        return real(K, R, scale, token, budget, lift)

    monkeypatch.setattr(relief, "_lanczos_mechanism_check", search)
    with pytest.raises(SolveCancelled):
        relief._mechanism_check(*_body(200), token)


def test_the_first_search_is_unchanged():
    K, R, scale = _body(200, (1.e-6,))
    first = relief._lanczos_mechanism_check(K, R, scale, None, float("inf"))
    made = _check(K, R, scale)
    assert {key: made[key] for key in first} == first
    assert 0 < made["second_search_applications"] <= relief._STAGE1_APPLICATION_BUDGET


@pytest.mark.parametrize("n, low, loose, admitted", [
    (500, .01, 5.e-12, True), (500, .0105, 3.4e-12, True), (500, .009000000000000001, 2.5e-12, False)])
def test_a_mode_nearly_orthogonal_to_the_first_start_vector_is_refused(n, low, loose, admitted):
    """Constructed in review: an exact zero mode that both searches missed from one shared start."""
    from fractions import Fraction
    K, R, scale = _body(n, (0.,), low=low)
    x, y = -5588123/2**25, 41959260/2**25
    K[12, 12], K[13, 13], K[12, 13], K[13, 12], K[14, 14] = x*x, y*y, x*y, x*y, loose
    a, b, c = (Fraction(float(K[i, j])) for i, j in ((12, 12), (13, 13), (12, 13)))
    assert a*b == c*c
    K.sort_indices()
    if not admitted:
        K.data.flags.writeable = False
    made = _check(K, R, scale)
    assert ("stage2_inadmissible" in made) == (not admitted)
    assert made["status"] == "unresolved", made


@pytest.mark.parametrize("n, low, value", [(25, 1.e-3, 1.0003e-12), (40, 1.e-2, 1.00055e-12)])
def test_a_sound_body_at_the_gate_is_not_said_to_have_a_missed_mode(n, low, value):
    """Found in review: rounding can put the second estimate of the same mode at the gate."""
    made = _check(*_body(n, (value,), low=low))
    if made["status"] == "unresolved":  # either verdict is right this close to the gate
        assert "missed" not in made.get("error", "")
        if "first_search_eigenvalue" in made:
            assert made["first_search_eigenvalue"] == pytest.approx(value, abs=2.e-15)


@pytest.mark.parametrize("second", [(1.0005e-12, 7.e-16), (9.999512e-13, 3.729052e-16)])
def test_a_body_at_the_gate_is_refused_with_the_true_reason(monkeypatch, second):
    """The first search passes by 1e-16; the second, by the same limits, does not."""
    real = relief._lanczos_mechanism_check

    def search(K, R, scale, token, budget, lift=0.):
        value, residual = second if lift else (1.0012e-12, 1.1e-15)
        return {**real(K, R, scale, token, budget, lift), "minimum_eigenvalue": value, "eigenpair_residual": residual,
                "eigenvalue_lower_margin": value-residual, "status": "unresolved" if lift else "resolved"}

    monkeypatch.setattr(relief, "_lanczos_mechanism_check", search)
    made = _check(*_body(40))
    assert made["status"] == "unresolved" and "not above the gate by more than its residual" in made["error"]
    assert "missed" not in made["error"]
    assert made["first_search_eigenvalue"] == 1.0012e-12 and made["first_search_applications"] > 0

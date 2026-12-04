"""Mass-based linear inertia relief for a single free-free beam/shell body.

Rigid accelerations use physical translations/rotations; the orthonormal
nullspace basis fixes only the elastic displacement gauge. All loads retain
the model's canonical mass and load assembly conventions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import hashlib
import threading
from types import SimpleNamespace
from typing import Any, Optional
import weakref

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh

from .assembly import (
    _backward_error, _compute_constraint_force_diagnostics_under_lease,
    _node_components, _solve_nullspace_augmented_system,
    assemble_system, build_constraint_transformation, build_reduced_rigid_body_modes,
)
from .boundary import LoadCase
from .linalg import RELATIVE_FORWARD_ERROR_ESTIMATE_LIMIT, relative_forward_error_estimates
from .cases import make_result_case
from .constraint_audit import require_valid_constraints
from .control import cancellation_safe_point, emit_progress
from .elements import BeamElement, CoupledBeamShellElement, QuadraticBeamElement, ShellElement
from .element_capabilities import require_model_element_capabilities
from .fe_core import FEModel
from .mass_properties import (
    _project_rigid_inertia, _rigid_body_modes, _spatial_inertia_components,
    _validated_point_masses,
)
from .matrix_assembly import assemble_mass_matrix
from .nonlinear_state import require_no_native_total_lagrangian_elements
from .recovery_batches import _run_with_qualified_recovery_runtime_lease
from .threading_policy import resource_threaded

_ERROR_LIMIT = 1.0e-10
_ELASTIC_MARGIN = 1.0e-12
_EIGENPAIR_LIMIT = 1.0e-13
_METHOD = "linear_mass_based_inertia_relief_v1"


class InertiaReliefError(ValueError):
    """Invalid/unsupported relief input; no accepted solution was produced."""

    def __init__(self, message: str, *, code: str = "invalid_input", **details: Any):
        super().__init__(message)
        self.code = code
        self.details = details


def _readonly(values: Any) -> np.ndarray:
    made = np.array(values, dtype=float, copy=True)
    return np.frombuffer(made.tobytes(), dtype=float).reshape(made.shape)


def _mass_identity(model: FEModel) -> tuple:
    from .concentrated_mass import identity
    points = tuple((int(k), float(v)) for k, v in sorted(model.mesh.point_masses.items()))
    concentrated = identity(model.mesh)
    # Without concentrated masses keep the legacy point-mass-only identity token.
    return points if not concentrated else (points, ("concentrated_masses", concentrated))


def _constraint_identity(model: FEModel) -> tuple:
    return tuple((e.dependent_dof, e.coefficients, e.value, e.kind, e.origin)
                 for e in require_valid_constraints(model).equations)


def _identity_token(identity: Any) -> str:
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()


def _json_summary(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_summary(value.tolist())
    if isinstance(value, dict):
        return {key: _json_summary(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_summary(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


@dataclass(frozen=True)
class InertiaReliefResult:
    """Gauge-fixed elastic response and the physical loads that produced it.

    Accelerations are global Cartesian components in m/s² and rad/s². Large
    vectors are read-only result data, deliberately excluded from ``to_dict``.
    Stress/strain recovery is available through ``recover`` on a current model.
    """

    status: str
    displacements: Optional[np.ndarray] = None
    acceleration_at_reference: Optional[np.ndarray] = None
    acceleration_at_center_of_mass: Optional[np.ndarray] = None
    angular_acceleration: Optional[np.ndarray] = None
    rigid_acceleration: Optional[np.ndarray] = None
    applied_loads: Optional[np.ndarray] = None
    inertial_loads: Optional[np.ndarray] = None
    effective_loads: Optional[np.ndarray] = None
    total_mass: Optional[float] = None
    center_of_mass: Optional[np.ndarray] = None
    reference_point: Optional[np.ndarray] = None
    inertia_tensor_center_of_mass: Optional[np.ndarray] = None
    rigid_body_mass_matrix: Optional[np.ndarray] = None
    load_resultants: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    constraint_forces: dict[str, Any] = field(default_factory=dict)
    solver_info: dict[str, Any] = field(default_factory=dict)
    result_case: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    _model_ref: Any = field(default=None, repr=False, compare=False)
    _revision: Any = field(default=None, repr=False, compare=False)
    _point_masses: Any = field(default=None, repr=False, compare=False)
    _constraints: Any = field(default=None, repr=False, compare=False)

    @property
    def converged(self) -> bool:
        return self.status == "converged"

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible summary; no DOF-sized vectors or live model objects."""
        arrays = ("acceleration_at_reference", "acceleration_at_center_of_mass",
                  "angular_acceleration", "center_of_mass", "reference_point",
                  "inertia_tensor_center_of_mass", "rigid_body_mass_matrix")
        return _json_summary({
            "status": self.status, "converged": self.converged, "error": self.error,
            "method": _METHOD, "total_mass": self.total_mass,
            **{name: None if getattr(self, name) is None else getattr(self, name).tolist()
               for name in arrays},
            "units": {"length": "m", "mass": "kg", "force": "N", "moment": "N m",
                      "linear_acceleration": "m/s^2", "angular_acceleration": "rad/s^2"},
            "load_resultants": self.load_resultants, "diagnostics": self.diagnostics,
            "result_case": self.result_case,
        })

    def summary(self) -> str:
        return (f"Inertia relief: {self.status}\n"
                f"Acceleration at reference [m/s^2]: {self.acceleration_at_reference}\n"
                f"Angular acceleration [rad/s^2]: {self.angular_acceleration}\n"
                f"Force balance error: {self.diagnostics.get('force_balance_error')}\n"
                f"Moment balance error: {self.diagnostics.get('moment_balance_error')}")

    def recover(self, model: Optional[FEModel] = None, *, recovery_config: Any = None,
                resource_config: Any = None) -> Any:
        """Recover physical elastic stresses using the solved, unchanged model.

        This free-free profile has no support reactions. Internal MPC forces
        are in ``constraint_forces``, evaluated against ``effective_loads``.
        """
        owned = None if self._model_ref is None else self._model_ref()
        model = owned if model is None else model
        if not self.converged or self.displacements is None:
            raise InertiaReliefError("Cannot recover a non-successful inertia-relief result",
                                     code="unaccepted_result")
        if model is None or model is not owned or model.revision_signature() != self._revision or _mass_identity(model) != self._point_masses:
            raise InertiaReliefError("Recovery requires the unchanged model used by the solve",
                                     code="stale_model")
        try:
            constraints_match = _constraint_identity(model) == self._constraints
        except (ValueError, TypeError, RuntimeError):
            constraints_match = False
        if not constraints_match:
            raise InertiaReliefError("Recovery requires unchanged model constraints", code="stale_model")
        from .results import create_fe_result
        # No load_case key: generic recovery must never reconstruct reactions
        # from the original, unbalanced external load.
        info = dict(self.solver_info)
        info.pop("load_case", None)
        return create_fe_result(model, self.displacements, info,
                                assembly_info=info.get("assembly", {}),
                                recovery_config=recovery_config,
                                resource_config=resource_config)


def _admit_load(load_case: Any) -> None:
    if load_case is not None and type(load_case) is not LoadCase:
        raise InertiaReliefError("Inertia relief accepts a single built-in LoadCase", code="unsupported_load")
    if load_case is not None and (load_case.follower_pressure or load_case.added_node_masses):
        raise InertiaReliefError("Follower pressure and load-case-only added masses are unsupported; attach physical masses to the model",
                                 code="unsupported_load")


def _admit(model: Any, load_case: Any) -> None:
    if getattr(type(model), "_solid_model_protocol", False) or not isinstance(model, FEModel):
        raise InertiaReliefError("Inertia relief requires a beam/shell FEModel", code="unsupported_model")
    _admit_load(load_case)
    try:
        require_no_native_total_lagrangian_elements(model, context="linear inertia relief")
        require_model_element_capabilities(model, ("linear_static", "mass"), context="linear inertia relief")
        _validated_point_masses(model)
        audit = require_valid_constraints(model)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise InertiaReliefError(str(exc), code="invalid_model") from exc
    if audit.fixed_dofs or not audit.homogeneous:
        raise InertiaReliefError("Inertia relief requires no physical supports and homogeneous MPCs",
                                 code="unsupported_constraints")
    if not model.mesh.nodes or not model.mesh.elements:
        raise InertiaReliefError("An inertia-relief body requires nodes and elastic elements", code="empty_model")
    components = _node_components(model)
    if len(components) != 1:
        raise InertiaReliefError("Inertia relief requires one connected body; disconnected node groups found",
                                 code="disconnected_body", node_groups=components)
    for eid, element in model.mesh.elements.items():
        if not isinstance(element, (BeamElement, ShellElement, CoupledBeamShellElement)):
            raise InertiaReliefError(f"Element {eid} has no admitted linear beam/shell profile", code="unsupported_element")
    for node in model.mesh.nodes.values():
        if (len(node.dofs) != 6 or len(set(node.dofs)) != 6
                or not all(isinstance(dof, (int, np.integer)) and not isinstance(dof, (bool, np.bool_)) for dof in node.dofs)
                or any(dof < 0 or dof >= model.mesh.dof_manager.total_dofs for dof in node.dofs)
                or not np.all(np.isfinite(node.coords()))):
            raise InertiaReliefError(f"Node {node.id} requires six DOFs and finite coordinates", code="invalid_node")
    dofs = [dof for node in model.mesh.nodes.values() for dof in node.dofs]
    if len(dofs) != model.mesh.dof_manager.total_dofs or len(set(dofs)) != len(dofs):
        raise InertiaReliefError("Node DOF mappings must cover the full system without aliases", code="invalid_node")


def _finite_symmetric(matrix: sparse.spmatrix, name: str) -> None:
    if not np.all(np.isfinite(matrix.data)):
        raise InertiaReliefError(f"{name} contains nonfinite values", code="invalid_matrix")
    difference = matrix - matrix.T
    scale = float(np.max(np.abs(matrix.data), initial=0.))
    error = float(np.max(np.abs(difference.data), initial=0.))
    if error > _ERROR_LIMIT * scale:
        raise InertiaReliefError(f"{name} is nonsymmetric", code="invalid_matrix")


def _relative(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else (0. if numerator == 0 else float("inf"))


def _balance(R: np.ndarray, applied: np.ndarray, inertial: np.ndarray) -> tuple[dict, dict]:
    external = R.T @ applied
    inertia = R.T @ inertial
    residual = R.T @ (applied + inertial)
    # Absolute virtual-work contributions remain meaningful when resultants
    # themselves cancel, including already self-equilibrated applied loads.
    contributions = np.abs(R).T @ (np.abs(applied) + np.abs(inertial))
    errors = {}
    for name, block in (("force", slice(0, 3)), ("moment", slice(3, 6))):
        errors[name+"_balance_error"] = _relative(
            float(np.linalg.norm(residual[block])), float(np.linalg.norm(contributions[block])))
        errors[name+"_balance_absolute"] = float(np.linalg.norm(residual[block]))
        errors[name+"_balance_scale"] = float(np.linalg.norm(contributions[block]))
    resultants = {name: {"force": value[:3].tolist(), "moment": value[3:].tolist()}
                  for name, value in (("applied", external), ("inertial", inertia), ("effective", residual))}
    return resultants, errors


def _mechanism_krylov_dimension(n: int) -> int:
    return min(n, max(128, min(256, 8*int(np.sqrt(n)))))


def _mechanism_workspace_bytes(n: int) -> int:
    """Conservative dense ARPACK basis, work arrays and projection temporaries.

    The batch preflight uses full DOFs as an upper bound for reduced DOFs and
    separately accounts for sparse copies and retained physical rigid columns.
    """
    if n <= 6:
        return 0
    ncv = _mechanism_krylov_dimension(n)
    return 8*(n*(ncv+16)+ncv*(ncv+8))


class _InertiaUnavailable(RuntimeError):
    """No trustworthy symmetric inertia; the certificate fails closed."""


# Stage-2 floating-point model (docs/INERTIA_RELIEF.md, "Stage 2 lemmas"):
# IEEE double, round to nearest, fl(x op y) = (x op y)(1 + d) + e with
# |d| <= u, |e| <= _ETA (gradual underflow), d e = 0, in any summation order.
_EPS = float(np.finfo(float).eps)
_U = _EPS/2.
_ETA = 2.**-1075
# Stage-2 magnitude range (owner D2): the largest absolute row sum of the
# scaled stiffness D K D must lie in it, so underflow in forming the
# certified matrix is negligible against its norm.
_STAGE2_MAGNITUDE_RANGE = (1.0e-200, 1.0e200)
# Total of the three allowances (formation, rigid span, factor error) above
# the gate (owner D1): eigenvalues in (gate, gate + cap] may be refused.
_CERTIFICATE_ALLOWANCE_CAP = 1.0e-12
# Largest bordered order for the dense Bunch-Kaufman count used without an
# unperturbed PARDISO factor; larger models then refuse (typed).
_DENSE_INERTIA_LIMIT = 4000
_MECHANISM_METHOD = "bordered_inertia_count_at_gate"


def _up(value: float) -> float:
    """Upper bound of an exact nonnegative quantity from its round-to-nearest evaluation.

    Lemma U: a formula of at most 10^6 operations on nonnegative operands
    (sums, products, square roots, quotients by numbers >= 1e-200), evaluated
    without overflow, is at least its exact value times (1 - u)^(10^6)
    > 1 - 2^-20/(1 + 2^-20), less at most 10^6 underflow terms each amplified
    by at most 1e200 * 1e10 (< 1e-100 in total). Padding covers both.
    """
    return float(value)*(1.+2.**-20) + 1e-100


def _down(value: float) -> float:
    """A value at most ``value`` - |value| 2^-40, for reporting lower bounds."""
    value = float(value)
    return value - abs(value)*2.**-40 - 1e-100


def _bordered(A: sparse.csr_matrix, U: np.ndarray, shift: float) -> sparse.csr_matrix:
    """[[A - shift I, U], [U.T, 0]]: its inertia is In(C - shift I) + (6, 6, 0)."""
    n = A.shape[0]
    block = A if shift == 0. else A - shift*sparse.identity(n, format="csr")
    border = sparse.csr_matrix(U)
    return sparse.bmat([[block, border], [border.T, sparse.csr_matrix((6, 6))]], format="csr")


def _pardiso_available() -> tuple[bool, str]:
    import os
    from . import linalg
    if not linalg._HAS_PYPARDISO:
        return False, "pypardiso is not installed"
    if os.environ.get("MKL_INTERFACE_LAYER", "").upper().startswith("ILP64"):
        # PyPardiso passes 32-bit integers; an ILP64 mkl_rt would misread them.
        return False, "MKL_INTERFACE_LAYER selects ILP64; PyPardiso uses 32-bit integers"
    return True, ""


class _PardisoLDLT:
    """Bunch-Kaufman LDL^T of a symmetric matrix (MKL PARDISO mtype -2).

    Explicit iparm (0-based): METIS ordering, pivot perturbation threshold
    1e-13, symmetric scaling and weighted matching for the saddle point,
    Bunch-Kaufman pivoting. A perturbed pivot (iparm[13] > 0) raises, so the
    factor is that of B itself; scaling and matching are congruences, so the
    reported inertia (iparm[21]/[22]) is that of B. The library defaults
    (perturbation 1e-8) perturb pivots of thin-shell operators.
    The full upper triangle is factorized: B must be exactly symmetric.
    """

    def __init__(self, B: sparse.csr_matrix):
        from . import linalg
        from .threading_policy import current_solver_threads, native_thread_scope
        available, reason = _pardiso_available()
        if not available:
            raise _InertiaUnavailable(reason)
        if (B != B.T).nnz:
            raise _InertiaUnavailable("matrix is not exactly symmetric")
        self._linalg, self._scope, self._threads = linalg, native_thread_scope, current_solver_threads()
        self.release_error: Optional[str] = None
        linalg._ensure_mkl_rt_env()
        self.prepared = linalg._pardiso_prepared_matrix(linalg._owned_plain_csr(B), -2)
        with native_thread_scope(self._threads, phase="factorization"):
            self.owner = linalg._new_mkl_owner(-2)
            try:
                iparm = self.owner.solver.iparm
                iparm[:] = 0
                iparm[0], iparm[1], iparm[9], iparm[10], iparm[12], iparm[20] = 1, 2, 13, 1, 1, 1
                linalg._pardiso_full_factorize(self.owner.solver, self.prepared, mtype=-2, owner=self.owner)
                iparm = np.asarray(self.owner.solver.iparm)
                self.positive, self.negative = int(iparm[21]), int(iparm[22])
            except BaseException as failure:
                self.release()
                if self.release_error and isinstance(failure, Exception):
                    raise _InertiaUnavailable(f"{type(failure).__name__}: {failure}; "
                                              f"release also failed: {self.release_error}") from failure
                raise

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        with self._linalg._PYPARDISO_PROCESS_LOCK, self._scope(self._threads, phase="linear_solve"):
            solver = self.owner.solver
            solver.set_phase(33)
            column = np.asfortranarray(np.asarray(rhs, dtype=float).reshape(-1, 1))
            return np.asarray(solver._call_pardiso(self.prepared, column)).ravel()

    def release(self) -> None:
        """Free native memory once; a failure is recorded, an interrupt re-raised."""
        ran, error = self.owner.release()
        if error is not None:
            if not isinstance(error, Exception):
                raise error
            self.release_error = f"{type(error).__name__}: {error}"


def _infinity_norm(B: sparse.spmatrix) -> float:
    return float(np.max(np.asarray(abs(B).sum(axis=1)).ravel(), initial=0.))


def _solve_backward_error(B: sparse.csr_matrix, solve: Any) -> float:
    """Normwise backward error of one solve with a fixed right-hand side."""
    rhs = np.random.default_rng(31337).normal(size=B.shape[0])
    x = np.asarray(solve(rhs), dtype=float).ravel()
    denominator = _infinity_norm(B)*float(np.max(np.abs(x)))+float(np.max(np.abs(rhs)))
    value = float(np.max(np.abs(B @ x-rhs)))/denominator
    return value if np.isfinite(value) else float("inf")


def _pardiso_inertia(B: sparse.csr_matrix) -> dict[str, Any]:
    """PARDISO count; the factor's backward error is ASSUMED (owner D4) to be at
    most one solve's normwise backward error times ||B||_inf."""
    factor = _PardisoLDLT(B)
    try:
        error = _solve_backward_error(B, factor.solve)
    finally:
        factor.release()
    return {"positive": factor.positive, "negative": factor.negative, "solve_backward_error": error,
            "factor_error_bound": _up(error*_infinity_norm(B)) if np.isfinite(error) else float("inf"),
            "factor_error_bound_kind": "assumed_from_solve_backward_error",
            "release_error": factor.release_error}


def _block_inertia(d: np.ndarray) -> tuple[int, int]:
    """Exact inertia of a block-diagonal (1x1/2x2) float matrix; zero pivots refuse."""
    from fractions import Fraction
    positive = negative = 0
    i, order = 0, d.shape[0]
    while i < order:
        if i+1 < order and (d[i+1, i] != 0. or d[i, i+1] != 0.):
            if d[i+1, i] != d[i, i+1]:
                raise _InertiaUnavailable("dense LDL^T returned a nonsymmetric 2x2 pivot")
            a, b, c = (Fraction(float(x)) for x in (d[i, i], d[i+1, i], d[i+1, i+1]))
            determinant = a*c-b*b
            if determinant < 0:
                positive, negative = positive+1, negative+1
            elif determinant > 0:
                if a > 0:
                    positive += 2
                else:
                    negative += 2
            else:
                raise _InertiaUnavailable("dense LDL^T has a singular 2x2 pivot")
            i += 2
        else:
            if d[i, i] > 0.:
                positive += 1
            elif d[i, i] < 0.:
                negative += 1
            else:
                raise _InertiaUnavailable("dense LDL^T has a zero pivot")
            i += 1
    return positive, negative


def _dense_inertia(B: sparse.csr_matrix) -> dict[str, Any]:
    """Dense Bunch-Kaufman LDL^T (LAPACK sytrf) with a proved bound of its backward error.

    Lemma F: for the returned floats L (row-permuted unit lower triangular,
    checked) and block-diagonal d, In(L d L.T) = In(d) exactly (Sylvester), and
    E = L d L.T - B satisfies, entrywise, |E| <= F with
    F_ij = 1.01 gamma_{k_ij} (|L| |d| |L.T|)_ij + 1.01 (|fl(fl(L d) L.T) - B|_ij + eta)
           + 1.01 n eta (2 + 2 max col sum |L|),
    k_ij = 2 + the number of structurally nonzero terms of entry ij of
    (L d) L.T (exactly zero products add exactly; d has at most two nonzeros
    per column, so L d has at most two terms; Higham Thm 3.5 for the two
    products, plus the subtraction's rounding). With F symmetrized by max,
    ||E||_2 <= || |E| ||_2 <= ||F||_2 = rho(F) <= max_i (F x)_i / x_i for any
    positive x (Collatz-Wielandt); x is a few power steps, floored at 1e-30.
    """
    order = B.shape[0]
    if order > _DENSE_INERTIA_LIMIT:
        raise _InertiaUnavailable(f"order {order} exceeds the dense limit {_DENSE_INERTIA_LIMIT}")
    dense = B.toarray()
    if not (np.array_equal(dense, dense.T) and np.all(np.isfinite(dense))):
        raise _InertiaUnavailable("matrix is not finite and exactly symmetric")
    lower, d, perm = linalg.ldl(dense, lower=True, hermitian=True)
    triangular = lower[perm]
    if not (np.all(np.diag(triangular) == 1.) and not np.any(np.triu(triangular, 1))
            and np.array_equal(d, d.T) and np.all(np.isfinite(lower)) and np.all(np.isfinite(d))):
        raise _InertiaUnavailable("dense LDL^T factor is not a finite unit triangular congruence")
    positive, negative = _block_inertia(d)
    product = (lower @ d) @ lower.T
    pattern = (lower != 0.).astype(float)
    terms = (((pattern @ (d != 0.).astype(float)) > 0.).astype(float) @ pattern.T) + 2.
    gamma = terms*_U/(1.-terms*_U)
    del pattern, terms
    absL = np.abs(lower)
    bound = 1.01*gamma*((absL @ np.abs(d)) @ absL.T)
    del gamma
    bound += 1.01*(np.abs(product-dense)+_ETA) + 1.01*order*_ETA*(2.+2.*float(np.max(absL.sum(axis=0))))
    del product, absL
    bound = np.maximum(bound, bound.T)
    vector = np.ones(order)
    for _ in range(20):
        vector = bound @ vector
        vector = vector/np.max(vector) + 1e-30
    factor_error = _up(float(np.max((bound @ vector)/vector)))
    if not np.isfinite(factor_error):
        factor_error = float("inf")
    return {"positive": positive, "negative": negative, "factor_error_bound": factor_error,
            "factor_error_bound_kind": "proved_dense_ldlt", "release_error": None}


def _symmetric_inertia(B: sparse.csr_matrix, backends: tuple = ("pardiso", "dense"),
                       factor_error_limit: Optional[float] = None) -> dict[str, Any]:
    """Sylvester inertia of a symmetric matrix from an LDL^T factor.

    The count is exact for B + E with E the factor's backward error; each
    backend reports a bound of ||E||_2 (dense: proved; PARDISO: assumed from
    one solve, owner D4). A bound above ``factor_error_limit`` (when given)
    or a nonfinite one rejects that backend; the next one is tried.
    """
    failures = []
    for name in backends:
        try:
            counted = (_pardiso_inertia if name == "pardiso" else _dense_inertia)(B)
        except Exception as exc:  # fail closed: try the next backend, never guess
            from .control import SolveCancelled
            if isinstance(exc, SolveCancelled):
                raise
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        positive, negative = counted["positive"], counted["negative"]
        if positive < 0 or negative < 0 or positive+negative != B.shape[0]:
            failures.append(f"{name}: inertia ({positive}, {negative}) does not cover {B.shape[0]} pivots")
            continue
        bound = counted["factor_error_bound"]
        if not np.isfinite(bound) or (factor_error_limit is not None and not bound <= factor_error_limit):
            failures.append(f"{name}: factor backward error bound {bound:.3e} exceeds the limit "
                            f"{factor_error_limit if factor_error_limit is not None else float('nan'):.3e}")
            continue
        return {**counted, "backend": name, "failures": failures}
    raise _InertiaUnavailable("; ".join(failures) or "no inertia backend")


def _accurate_dot(U: np.ndarray, X: np.ndarray) -> np.ndarray:
    """U.T @ X with each entry an exactly rounded sum of the rounded products."""
    import math
    return np.array([[math.fsum((U[:, i]*X[:, j]).tolist()) for j in range(X.shape[1])]
                     for i in range(U.shape[1])], dtype=float).reshape(U.shape[1], X.shape[1])


def _exactly_positive_definite(M: np.ndarray) -> bool:
    """Exact (rational) test that a small float matrix is symmetric positive definite."""
    from fractions import Fraction
    if not np.array_equal(M, M.T) or not np.all(np.isfinite(M)):
        return False
    rows = [[Fraction(float(x)) for x in row] for row in M]
    order = len(rows)
    for k in range(order):
        pivot = rows[k][k]
        if pivot <= 0:
            return False
        for i in range(k+1, order):
            factor = rows[i][k]/pivot
            for j in range(k+1, order):
                rows[i][j] -= factor*rows[k][j]
    return True


def _formed_scaled_stiffness(K: sparse.csr_matrix, scale: np.ndarray) -> tuple[Optional[sparse.csr_matrix], dict]:
    """The certified matrix A and the bound delta_A of its formation (Lemma A).

    A* = sym(D K D)/N in exact arithmetic, with N the computed (float) largest
    absolute row sum of the formed symmetric matrix; the gate is relative to
    that N. Formed here entry by entry: p_ij = fl(fl(d_i k_ij) d_j); s = p when
    exactly symmetric, else fl(fl(p/2) + fl(p.T/2)); a = fl(s/N). Then
    |a_ij - a*_ij| <= 5u h_ij/N + (eta (10 + 2 max d))/N + eta with
    h_ij = (|p_ij| + |p_ji|)/2, nonzero only on the pattern of K + K.T, and
    ||A - A*||_2 <= max_i sum_j of that bound (A - A* is symmetric).
    """
    K = sparse.csr_matrix(K, dtype=float, copy=True)
    K.sum_duplicates()
    K.sort_indices()
    n = K.shape[0]
    if not (np.all(np.isfinite(K.data)) and np.all(np.isfinite(scale)) and np.all(scale > 0.)):
        return None, {"error": "Nonfinite stiffness or nonpositive length scale"}
    rows = np.repeat(np.arange(n), np.diff(K.indptr))
    P = K.copy()
    with np.errstate(over="ignore", under="ignore"):
        P.data = (scale[rows]*K.data)*scale[K.indices]
    raw = _infinity_norm(P)
    low, high = _STAGE2_MAGNITUDE_RANGE
    if not (np.all(np.isfinite(P.data)) and low <= raw <= high):
        return None, {"scaled_stiffness_norm": raw,
                      "error": f"Stiffness magnitude out of certified range: ||D K D||_inf = {raw:.3e} "
                               f"is outside [{low:.0e}, {high:.0e}]"}
    S = P if not (P != P.T).nnz else sparse.csr_matrix(P*.5 + P.T*.5)
    norm = _infinity_norm(S)
    if not low <= norm <= high:
        return None, {"scaled_stiffness_norm": norm,
                      "error": f"Stiffness magnitude out of certified range: symmetric part norm {norm:.3e}"}
    A = sparse.csr_matrix(S, copy=True)
    A.data = A.data/norm
    A.sort_indices()
    if (A != A.T).nnz:
        return None, {"error": "Formed stiffness is not exactly symmetric"}
    absP = abs(P)
    h = .5*(np.asarray(absP.sum(axis=1)).ravel()+np.asarray(absP.sum(axis=0)).ravel())
    pattern = K.copy()
    pattern.data = np.ones_like(pattern.data)
    pattern = sparse.csr_matrix(pattern+pattern.T)
    count = np.diff(pattern.indptr).astype(float)
    absolute = _ETA*(10.+2.*float(np.max(scale)))/norm + _ETA
    delta_A = _up(float(np.max(5.*_U*h/norm + count*absolute, initial=0.)))
    alpha = _up(_infinity_norm(A))  # ||A||_2 <= ||A||_inf for symmetric A
    return A, {"stiffness_scale": norm, "delta_A": delta_A, "alpha": alpha}


def _rigid_border(R: np.ndarray, scale: np.ndarray) -> tuple[Optional[np.ndarray], dict]:
    """Border V (normalized R/scale columns) and the rigid-span allowance inputs (Lemma R).

    W = D^-1 R diag(c) exactly, V = fl(fl(R/d) c): ||V - W||_2 <= f with
    f = 2.01u ||V||_F + sqrt(6n) 1.01 eta (2 + max c). sigma_min(V) >= sigma_V
    from an exact rational positive-definiteness check of G_c - tau I (G_c the
    exactly rounded Gram matrix) less the Gram rounding
    |G_c - V.T V| <= 1.01u (1.01 sqrt(G_ii G_jj) + |G_c|) + 2n eta.
    sin(span W, span V) <= s = f/(sigma_V - f).
    """
    n = R.shape[0]
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        v = R/scale[:, None]
        norms = np.linalg.norm(v, axis=0)
        c = 1./norms
        V = v*c[None, :]
    if not (np.all(np.isfinite(V)) and np.all(np.isfinite(c)) and np.all(norms > 0.)):
        return None, {"error": "Nonfinite rigid modes"}
    f = _up(2.01*_U*float(np.linalg.norm(V)) + np.sqrt(6.*n)*1.01*_ETA*(2.+float(np.max(c))))
    G = _accurate_dot(V, V)
    diagonal = np.sqrt(np.abs(np.diag(G)))
    gram_error = _up(float(np.linalg.norm(1.01*_U*(1.01*np.outer(diagonal, diagonal)+np.abs(G)) + 2.*n*_ETA)))
    estimate = float(np.linalg.eigvalsh(G)[0])
    tau = None
    for fraction in (.999, .5, .1):
        trial = fraction*estimate
        if trial > 0. and _exactly_positive_definite(G - trial*np.eye(6)):
            tau = trial
            break
    sigma = _down(np.sqrt(max(_down(tau - gram_error), 0.))) if tau is not None else 0.
    info = {"rigid_sigma_min_bound": max(sigma, 0.), "rigid_perturbation_bound": f}
    if not sigma > 2.*f:
        return None, {**info, "error": "Rigid modes are numerically dependent; their span is not determined"}
    s = _up(f/_down(sigma-f))
    if not s < .5:
        return None, {**info, "rigid_subspace_sine_bound": s,
                      "error": "Rigid modes are numerically dependent; their span is not determined"}
    return V, {**info, "rigid_subspace_sine_bound": s}


def _certified_mechanism_check(K: sparse.csr_matrix, R: np.ndarray, scale: np.ndarray,
                               token: Any) -> dict[str, Any]:
    """Stage 2: certified lambda_min(C) > gate by one bordered inertia count.

    C is A* compressed to the complement of the rigid span W = D^-1 R. With
    the border V and the formed A, one LDL^T count of
    B = [[A - t I, V], [V.T, 0]] at t = gate (1 + 2^-20) + delta_A + delta_R
    + delta_E_allowed proves lambda_min(C) >= t - delta_E - delta_R - delta_A
    > gate when its negative count is exactly 6 (Lemmas A, R, E in
    docs/INERTIA_RELIEF.md). Any other outcome is unresolved. No Lanczos, no
    Ritz pair, no eigenvalue is computed; only the certified lower bound.
    """
    n = K.shape[0]
    if n == 6:
        return {"status": "resolved", "elastic_dimension": 0, "minimum_eigenvalue": None,
                "eigenpair_residual": 0., "iterations": 0}
    modes = R / scale[:, None]
    modes /= np.linalg.norm(modes, axis=0)
    U, _ = np.linalg.qr(modes, mode="reduced")
    rows = np.asarray(abs(K).sum(axis=1)).ravel()
    empty = np.flatnonzero(rows == 0.)
    if empty.size:
        # An MPC can make a single independent coordinate an entire rigid
        # translation. A zero row is an extra mechanism only outside span(U).
        # More than six independent zero rows cannot fit a rank-six space.
        extra = empty.tolist() if empty.size > 6 else []
        if empty.size <= 6:
            for index in empty:
                residual = -U @ U[index, :]
                residual[index] += 1.
                if np.linalg.norm(residual) > _ERROR_LIMIT:
                    extra.append(int(index))
        if extra:
            return {"status": "mechanism", "zero_stiffness_reduced_dofs": extra}
    common: dict[str, Any] = {"elastic_dimension": n-6, "method": _MECHANISM_METHOD,
                              "eigenvalue_gate": _ELASTIC_MARGIN, "operator_applications": 0,
                              "allowance_cap": _CERTIFICATE_ALLOWANCE_CAP}

    def refuse(error: str, **extra: Any) -> dict[str, Any]:
        return {"status": "unresolved", **common, **extra, "error": error}

    cancellation_safe_point(token, "inertia_relief.mechanism_factorization")
    A, formed = _formed_scaled_stiffness(K, np.asarray(scale, dtype=float))
    if A is None:
        return refuse(formed.pop("error"), **formed)
    common.update(stiffness_scale=formed["stiffness_scale"])
    V, rigid = _rigid_border(np.asarray(R, dtype=float), np.asarray(scale, dtype=float))
    common.update({key: value for key, value in rigid.items() if key != "error"})
    if V is None:
        return refuse(rigid["error"])
    alpha, s = formed["alpha"], rigid["rigid_subspace_sine_bound"]
    delta_A = formed["delta_A"]
    delta_R = _up(2.*alpha*s/_down(1.-s))
    allowed = _down(_CERTIFICATE_ALLOWANCE_CAP - delta_A - delta_R)
    common["allowances"] = {"formation": delta_A, "rigid_span": delta_R}
    if not allowed > 0.:
        return refuse("Formation and rigid-span allowances exceed the allowance cap")
    shift = _up(_ELASTIC_MARGIN*(1.+2.**-20) + delta_A + delta_R + allowed)
    # Lemma E: kappa = phi(alpha)^2 / min(1, sigma_V)^2 with
    # phi(a) = (a + sqrt(a^2 + 4))/2 = ||[[I, 0], [X, I]]||_2 for ||X||_2 = a;
    # the shifted diagonal is rounded once (1.01 u (alpha + t)).
    sigma = min(1., rigid["rigid_sigma_min_bound"])
    phi = _up(.5*(alpha+np.sqrt(_up(alpha*alpha+4.))))
    kappa = _up(phi*phi/_down(sigma*sigma))
    diagonal = _up(1.01*_U*(alpha+shift))
    factor_limit = _down(allowed/kappa - diagonal)
    common.update(inertia_shift=shift, congruence_constant=kappa, factor_error_limit=factor_limit)
    if not factor_limit > 0.:
        return refuse("No factor-error allowance left under the allowance cap")
    cancellation_safe_point(token, "inertia_relief.mechanism_inertia")
    bordered = _bordered(A, V, shift)
    del A
    try:
        inertia = _symmetric_inertia(bordered, factor_error_limit=factor_limit)
    except _InertiaUnavailable as exc:
        return refuse(f"Inertia count unavailable: {exc}")
    finally:
        del bordered
    cancellation_safe_point(token, "inertia_relief.mechanism_inertia_done")
    delta_E = _up(kappa*(inertia["factor_error_bound"]+diagonal))
    # Lemma E needs delta_E below the 6 rigid pivots' gap nu of Gamma.
    g = alpha+shift
    nu = _down(2./_up(g+np.sqrt(g*g+4.)))
    below = inertia["negative"]-6
    common["allowances"]["factor"] = delta_E
    common.update(inertia_negative=inertia["negative"], inertia_positive=inertia["positive"],
                  inertia_eigenvalues_below_shift=below, inertia_backend=inertia["backend"],
                  inertia_backend_failures=inertia["failures"],
                  factor_error_bound=inertia["factor_error_bound"],
                  factor_error_bound_kind=inertia["factor_error_bound_kind"])
    if "solve_backward_error" in inertia:
        common["inertia_solve_backward_error"] = inertia["solve_backward_error"]
    if inertia.get("release_error"):
        common["inertia_release_error"] = inertia["release_error"]
    if not (delta_E <= allowed and delta_E < nu):
        return refuse(f"Factor error allowance {delta_E:.3e} exceeds {allowed:.3e}")
    if below < 0:
        return refuse(f"Inertia count {inertia['negative']} is below the six rigid border pivots")
    if below != 0:
        return refuse(f"Inertia count: {below} elastic eigenvalue(s) at or below the shift {shift:.3e}; "
                      f"the smallest is not proven above the gate {_ELASTIC_MARGIN:.0e} "
                      f"(refused band ({_ELASTIC_MARGIN:.0e}, {shift:.3e}] or lower)")
    lower = _down(shift - delta_A - delta_R - delta_E)
    # Main's two gate fields keep their meaning: the lower margin is a proven
    # lower bound of the smallest elastic eigenvalue, and nothing further is
    # to be subtracted from it (no eigenpair is computed: residual 0.0).
    common.update(certified_lower_bound=lower, eigenvalue_lower_margin=lower, eigenpair_residual=0.)
    if not lower > _ELASTIC_MARGIN:
        return refuse("Certified lower bound does not exceed the gate")
    return {"status": "resolved", **common}


class _Stage1BudgetExhausted(Exception):
    """Stage 1 used its operator-application budget without a verdict."""


# Stage 1 (main's classifier) runs until this many operator applications.
# Measured on main 4f15493: every inertia-relief test model except the two
# 3,078-DOF refined bars needs <= 898; the 150-DOF thin shell panels need
# 338-7,325; the refined bars need 25,474 (resolved) and 27,138 (refused);
# folded or flat S355 plates of 294 DOFs and more did not finish within 40,000.
_STAGE1_APPLICATION_BUDGET = 8000


def _lanczos_mechanism_check(K: sparse.csr_matrix, R: np.ndarray, scale: np.ndarray,
                             token: Any, budget: int) -> Optional[dict[str, Any]]:
    """Stage 1: main's classifier, unchanged, under an operator-application budget.

    Converged extremal Ritz pair on the scaled elastic complement.
    H=P A P+U U.T has the elastic spectrum of A and six unit eigenvalues.
    U is n-by-six; no full complement or full dense stiffness is formed.
    The lift belongs solely to this numerical classification, not the solve.
    Returns None when the budget is exhausted inside Lanczos.
    """
    n = K.shape[0]
    if n == 6:
        return {"status": "resolved", "elastic_dimension": 0, "minimum_eigenvalue": None,
                "eigenpair_residual": 0., "iterations": 0}
    modes = R / scale[:, None]
    modes /= np.linalg.norm(modes, axis=0)
    U, _ = np.linalg.qr(modes, mode="reduced")
    rows = np.asarray(abs(K).sum(axis=1)).ravel()
    empty = np.flatnonzero(rows == 0.)
    if empty.size:
        # An MPC can make a single independent coordinate an entire rigid
        # translation. A zero row is an extra mechanism only outside span(U).
        # More than six independent zero rows cannot fit a rank-six space.
        extra = empty.tolist() if empty.size > 6 else []
        if empty.size <= 6:
            for index in empty:
                residual = -U @ U[index, :]
                residual[index] += 1.
                if np.linalg.norm(residual) > _ERROR_LIMIT:
                    extra.append(int(index))
        if extra:
            return {"status": "mechanism", "zero_stiffness_reduced_dofs": extra}
    A = sparse.diags(scale) @ K @ sparse.diags(scale)
    norm = float(np.max(np.asarray(abs(A).sum(axis=1)).ravel()))
    if not np.isfinite(norm) or norm <= 0:
        return {"status": "unresolved", "error": "No finite positive stiffness scale"}
    A = sparse.csr_matrix(A / norm)
    calls = 0
    lanczos = True

    def multiply(vector: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        # A pending cancellation is observed before the budget hands over.
        cancellation_safe_point(token, "inertia_relief.mechanism_iteration")
        if lanczos and calls > budget:
            raise _Stage1BudgetExhausted
        projected = vector - U @ (U.T @ vector)
        action = A @ projected
        return action - U @ (U.T @ action) + U @ (U.T @ vector)

    operator = LinearOperator((n, n), matvec=multiply, dtype=float)
    # Refined bodies need a larger Krylov space for clustered elastic modes.
    # This changes neither physical stiffness nor numerical acceptance gates.
    ncv = _mechanism_krylov_dimension(n)
    try:
        values, vectors = eigsh(operator, k=1, which="SA", tol=1.e-15,
                               maxiter=2000, ncv=ncv,
                               v0=np.random.default_rng(80613).normal(size=n))
    except _Stage1BudgetExhausted:
        return None
    except ArpackNoConvergence:
        return {"status": "unresolved", "operator_applications": calls,
                "max_iterations": 2000, "krylov_dimension": ncv,
                "error": "Lanczos did not converge"}
    except ArpackError as exc:
        return {"status": "unresolved", "operator_applications": calls, "error": str(exc)}
    lanczos = False
    value = float(values[0])
    residual = float(np.linalg.norm(multiply(vectors[:, 0]) - value * vectors[:, 0]))
    resolved = np.isfinite(value) and residual <= _EIGENPAIR_LIMIT and value-residual > _ELASTIC_MARGIN
    return {"status": "resolved" if resolved else "unresolved", "elastic_dimension": n-6,
            "minimum_eigenvalue": value, "eigenpair_residual": residual,
            "eigenvalue_lower_margin": value-residual, "operator_applications": calls,
            "max_iterations": 2000, "krylov_dimension": ncv,
            "stiffness_scale": norm, "eigenvalue_gate": _ELASTIC_MARGIN,
            "residual_gate": _EIGENPAIR_LIMIT, "method": "scaled_projected_lanczos"}


def _mechanism_check(K: sparse.csr_matrix, R: np.ndarray, scale: np.ndarray,
                     token: Any) -> dict[str, Any]:
    """Two stages: main's classifier under a budget, then the certificate.

    Any stage-1 verdict (pass or refusal) stands; only an exhausted budget
    reaches stage 2. ``decided_by`` names the deciding stage.
    """
    budget = int(_STAGE1_APPLICATION_BUDGET)
    first = _lanczos_mechanism_check(K, R, scale, token, budget)
    if first is not None:
        return {**first, "decided_by": "stage1_lanczos"}
    second = _certified_mechanism_check(K, R, scale, token)
    return {**second, "decided_by": "stage2_certificate", "stage1_application_budget": budget}


@dataclass
class _InertiaReliefPlan:
    """Load-independent physical operator; retained only by its owning session."""
    K: Any
    M: Any
    constraint: Any
    Q: np.ndarray
    mode_info: dict
    R: np.ndarray
    MR: np.ndarray
    mass: float
    center: np.ndarray
    inertia: np.ndarray
    D: np.ndarray
    Gs: np.ndarray
    factor: Any
    scale: np.ndarray
    scaled_K: Any
    scaled_K_norm: float
    augmented: Any
    diagnostics: dict
    _mechanism: Optional[dict] = None
    _lock: Any = field(default_factory=threading.RLock, repr=False)

    def mechanism(self, token: Any = None) -> dict:
        with self._lock:
            cancellation_safe_point(token, "inertia_relief.before_mechanism")
            if self._mechanism is None:
                self._mechanism = _mechanism_check(self.constraint.K_red,
                    self.R[self.constraint.independent_dofs, :], self.scale, token)
            cancellation_safe_point(token, "inertia_relief.after_mechanism")
            return deepcopy(self._mechanism)

    @property
    def retained_bytes(self) -> int:
        arrays = (self.R, self.MR, self.center, self.inertia, self.D, self.Gs,
                  self.factor[0], self.scale)
        matrices = (self.scaled_K, self.augmented)
        return sum(a.nbytes for a in arrays) + sum(
            m.data.nbytes+m.indices.nbytes+m.indptr.nbytes for m in matrices)


def _validate_reference(reference_point: Any) -> Optional[np.ndarray]:
    if reference_point is None:
        return None
    try:
        requested = np.asarray(reference_point, dtype=float)
        if requested.shape != (3,) or not np.all(np.isfinite(requested)):
            raise ValueError("expected three finite coordinates")
    except (ValueError, TypeError) as exc:
        raise InertiaReliefError("reference_point requires three finite coordinates", code="invalid_reference") from exc
    return _readonly(requested)


def _prepare_inertia_relief(model: FEModel, K: Any, M: Any, constraint: Any,
                            Q: np.ndarray, qi: dict) -> _InertiaReliefPlan:
    """Shared scalar/batch preparation; never examines or caches a load."""
    for name, matrix in (("stiffness", K), ("mass", M)):
        _finite_symmetric(matrix, name)
    Kr, T, independent = constraint.K_red, constraint.T, constraint.independent_dofs
    ci = constraint.info
    if ci["num_fixed_dofs"] or np.any(constraint.u0 != 0) or Q.shape[1] != 6 or qi["constraint_compatibility_rank"] != 6:
        raise InertiaReliefError("MPCs must preserve all six free rigid-body directions", code="incompatible_constraints")
    coords = np.array([node.coords() for node in model.mesh.nodes.values()])
    centroid = coords[0] + np.mean(coords-coords[0], axis=0)
    geometric_length = float(np.sqrt(np.mean(np.sum((coords-centroid)**2, axis=1))))
    _, Gseed = _project_rigid_inertia(model, M, centroid)
    try:
        mass, first, _ = _spatial_inertia_components(
            Gseed, label="Rigid-body inertia", reference_length=geometric_length)
        if mass <= 0:
            raise ValueError("Inertia relief requires strictly positive total mass")
        center = centroid + first/mass
        R, G = _project_rigid_inertia(model, M, center)
        _, _, inertia = _spatial_inertia_components(
            G, label="Central rigid-body inertia", reference_length=geometric_length)
        length = float(np.sqrt(np.trace(inertia)/mass))
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Rigid-body inertia has no positive radius of gyration")
        D = np.diag([1., 1., 1., 1./length, 1./length, 1./length])
        Gs = D.T @ G @ D / mass
        spectrum = np.linalg.eigvalsh(Gs)
        if spectrum[0] <= 6*np.finfo(float).eps*spectrum[-1]:
            raise ValueError("Rigid-body inertia is singular or numerically unresolved")
        factor = linalg.cho_factor(Gs, lower=True)
    except (ValueError, linalg.LinAlgError) as exc:
        raise InertiaReliefError(str(exc), code="invalid_rigid_inertia") from exc
    Rr = R[np.asarray(independent), :]
    physical_scale = np.ones(K.shape[0])
    for node in model.mesh.nodes.values():
        physical_scale[node.dofs[:3]] = length
    scale = physical_scale[independent]
    columns = np.array([length, length, length, 1., 1., 1.])
    compat = np.linalg.norm((T @ Rr-R)/physical_scale[:, None]*columns) / np.linalg.norm(R/physical_scale[:, None]*columns)
    scaled_K = sparse.csr_matrix(sparse.diags(scale) @ Kr @ sparse.diags(scale))
    scaled_K_norm = float(np.max(np.asarray(abs(scaled_K).sum(axis=1)).ravel()))
    scaled_R = Rr/scale[:, None]*columns
    stiffness_error = _relative(float(np.linalg.norm(scaled_K @ scaled_R)), scaled_K_norm*float(np.linalg.norm(scaled_R)))
    diagnostics = {"rigid_inertia_condition": float(spectrum[-1]/spectrum[0]),
                   "rigid_mode_stiffness_error": stiffness_error,
                   "mpc_compatibility_error": float(compat), "rigid_mode_count": 6,
                   "length_scale": length, "error_gate": _ERROR_LIMIT,
                   "element_formulations": sorted({str(getattr(e, "formulation_id", type(e).__name__))
                                                   for e in model.mesh.elements.values()}),
                   "mass_formulations": sorted({("consistent" if isinstance(e, (ShellElement, QuadraticBeamElement))
                                                 or (isinstance(e, BeamElement) and (e.generalized_section is not None or e.cross_section.get("consistent_mass", False)))
                                                 else "lumped" if isinstance(e, BeamElement) else "massless_coupling")
                                                for e in model.mesh.elements.values()}),
                   "beam_mass_selection": {str(i): ("consistent" if isinstance(e, QuadraticBeamElement) or e.generalized_section is not None or e.cross_section.get("consistent_mass", False) else "lumped")
                                           for i, e in model.mesh.elements.items() if isinstance(e, BeamElement)}}
    q_sparse = sparse.csr_matrix(Q)
    augmented = sparse.bmat([[Kr, q_sparse], [q_sparse.T, sparse.csr_matrix((6, 6))]], format="csr")
    return _InertiaReliefPlan(K, M, constraint, Q, dict(qi), _readonly(R),
        _readonly(M @ R), mass, _readonly(center), _readonly(inertia), _readonly(D),
        _readonly(Gs), factor, _readonly(scale), scaled_K, scaled_K_norm, augmented, diagnostics)


def _relief_reference(model: FEModel, plan: _InertiaReliefPlan,
                      reference_point: Any = None) -> tuple:
    requested = _validate_reference(reference_point)
    reference = plan.center if requested is None else requested
    Rref = _rigid_body_modes(model, reference)
    _, Gref = _project_rigid_inertia(model, plan.M, reference)
    return reference, Rref, Gref


def _balance_inertia_relief(plan: _InertiaReliefPlan, loads: np.ndarray,
                            reference: tuple, token: Any = None) -> tuple:
    """One six-by-many solve; returned full arrays live only for the active block."""
    F = np.asarray(loads, dtype=float)
    if F.ndim != 2 or F.shape[0] != plan.K.shape[0] or not np.all(np.isfinite(F)):
        raise InertiaReliefError("Applied loads must be a finite full-DOF matrix", code="invalid_load")
    point, Rref, Gref = reference
    rhs = plan.D.T @ (plan.R.T @ F) / plan.mass
    scaled_acceleration = linalg.cho_solve(plan.factor, rhs)
    acceleration = plan.D @ scaled_acceleration
    inertial = -(plan.MR @ acceleration)
    effective = F+inertial
    summaries = []
    # Rule B for the 6x6 rigid-inertia solve (dense Cholesky factor).
    acceleration_forward_errors = relative_forward_error_estimates(
        plan.Gs, scaled_acceleration, rhs, solve=lambda r: linalg.cho_solve(plan.factor, r))
    for j in range(F.shape[1]):
        cancellation_safe_point(token, "inertia_relief.balance_column")
        resultants, balance = _balance(Rref, F[:, j], inertial[:, j])
        central_resultants, central_balance = _balance(plan.R, F[:, j], inertial[:, j])
        acceleration_error = _backward_error(sparse.csr_matrix(plan.Gs), scaled_acceleration[:, j], rhs[:, j])
        diagnostics = {**deepcopy(plan.diagnostics), **balance, "central_balance": central_balance,
            "central_resultants": central_resultants, "acceleration_backward_error": acceleration_error,
            "acceleration_forward_error_estimate": float(acceleration_forward_errors[j]),
            "acceleration_forward_error_estimate_limit": RELATIVE_FORWARD_ERROR_ESTIMATE_LIMIT}
        checks = [acceleration_error, diagnostics["mpc_compatibility_error"],
            diagnostics["rigid_mode_stiffness_error"], balance["force_balance_error"],
            balance["moment_balance_error"], central_balance["force_balance_error"],
            central_balance["moment_balance_error"]]
        ok = all(np.isfinite(v) and v <= _ERROR_LIMIT for v in checks) and bool(
            np.isfinite(acceleration_forward_errors[j])
            and acceleration_forward_errors[j] <= RELATIVE_FORWARD_ERROR_ESTIMATE_LIMIT)
        a = acceleration[:, j]
        summaries.append({"analysis_type": "inertia_relief", "method": _METHOD,
            "status": "balanced" if ok else "numerical_failure", "total_mass": plan.mass,
            "acceleration_at_reference": a[:3]+np.cross(a[3:], point-plan.center),
            "acceleration_at_center_of_mass": a[:3], "angular_acceleration": a[3:],
            "center_of_mass": plan.center, "reference_point": point,
            "inertia_tensor_center_of_mass": plan.inertia, "rigid_body_mass_matrix": Gref,
            "load_resultants": resultants, "diagnostics": diagnostics})
    return inertial, effective, acceleration, summaries


def _relief_compatibility(plan: _InertiaReliefPlan, applied: np.ndarray,
                          inertial: np.ndarray, rhs: np.ndarray) -> dict:
    components = np.asarray(plan.Q.T @ rhs).ravel()
    scale = (float(np.linalg.norm(np.asarray(plan.constraint.T.T @ applied)))
             +float(np.linalg.norm(np.asarray(plan.constraint.T.T @ inertial))))
    error = _relative(float(np.linalg.norm(components)), scale)
    return {"rigid_body_load_components": components.tolist(),
            "rigid_body_load_imbalance_norm": float(np.linalg.norm(components)),
            "relative_rigid_body_load_imbalance": error, "warnings": []}


def _relief_elastic_diagnostics(plan: _InertiaReliefPlan, q: np.ndarray,
        multipliers: np.ndarray, applied: np.ndarray, inertial: np.ndarray,
        rhs: np.ndarray) -> dict:
    """Certify gauged reduced equilibrium against the original physical loads."""
    scale, Kr, T = plan.scale, plan.constraint.K_red, plan.constraint.T
    scaled_q = q/scale
    scaled_rhs = scale*rhs
    scaled_residual = scale*np.asarray(Kr @ q-rhs)
    physical_load_scale = (float(np.linalg.norm(scale*np.asarray(T.T @ applied).ravel(), ord=np.inf))
                           +float(np.linalg.norm(scale*np.asarray(T.T @ inertial).ravel(), ord=np.inf)))
    elastic_error = _relative(float(np.linalg.norm(scaled_residual, ord=np.inf)),
        plan.scaled_K_norm*float(np.linalg.norm(scaled_q, ord=np.inf))+physical_load_scale)
    return dict(elastic_backward_error=elastic_error,
        augmented_backward_error=_backward_error(plan.augmented, np.r_[q, multipliers], np.r_[rhs, np.zeros(6)]),
        effective_load_relative_backward_error=_backward_error(plan.scaled_K, scaled_q, scaled_rhs),
        elastic_backward_error_normalization="scaled_K_u_applied_plus_inertial",
        elastic_load_cancellation_ratio=_relative(float(np.linalg.norm(scaled_rhs, ord=np.inf)), physical_load_scale),
        elastic_accuracy_reference="applied_plus_inertial_loads",
        gauge_error=_relative(float(np.linalg.norm(plan.Q.T @ q)), float(np.linalg.norm(q))),
        reduced_equilibrium_residual_norm=float(np.linalg.norm(Kr @ q-rhs)))


def _relief_elastic_accepted(diagnostics: dict) -> bool:
    return all(np.isfinite(diagnostics[k]) and diagnostics[k] <= _ERROR_LIMIT
               for k in ("elastic_backward_error", "augmented_backward_error", "gauge_error"))


def _relief_backend_diagnostics(plan: _InertiaReliefPlan, q: np.ndarray,
        multipliers: np.ndarray, rhs: np.ndarray) -> dict:
    """Expose backend quality before the permitted displacement gauge cleanup."""
    return {"backend_gauge_error": _relative(float(np.linalg.norm(plan.Q.T @ q)),
                                            float(np.linalg.norm(q))),
            "backend_augmented_backward_error": _backward_error(plan.augmented,
                np.r_[q, multipliers], np.r_[rhs, np.zeros(6)])}


@resource_threaded
def solve_inertia_relief(
    model: FEModel, load_case: Optional[LoadCase] = None, *, reference_point: Any = None,
    session: Any = None, resource_config: Any = None, cancellation_token: Any = None,
    progress_callback: Any = None,
) -> InertiaReliefResult:
    """Solve mass-balanced linear elasticity in a freely accelerating frame.

    Supports one connected free-free beam/shell assembly and homogeneous MPCs.
    Invalid input raises InertiaReliefError; numerical non-success has no accepted
    displacement. No time integration, centrifugal or gyroscopic terms are used.
    """
    cancellation_safe_point(cancellation_token, "inertia_relief.start")
    _admit(model, load_case)
    requested = _validate_reference(reference_point)
    emit_progress(progress_callback, "inertia_relief_started", "inertia_relief.assembly")
    try:
        if session is None:
            K, F, assembly_info = assemble_system(model, load_case)
            M, mass_info = assemble_mass_matrix(model)
            Kr, _, T, u0, independent, ci = build_constraint_transformation(K, F, model)
            constraint = SimpleNamespace(T=T, info=ci, K_red=Kr, u0=u0, independent_dofs=independent)
            Q, qi = build_reduced_rigid_body_modes(model, independent, K.shape[0], transformation=T)
        else:
            # Refresh mass first: mass invalidation may clear the operator.
            mass = session.mass_plan(model)
            M, mass_info = mass.matrix, dict(mass.info)
            K, F, assembly_info, constraint, _ = session.linear_system(load_case, model)
            Kr, T, u0, independent, ci = (constraint.K_red, constraint.T, constraint.u0,
                                         constraint.independent_dofs, dict(constraint.info))
            Q, qi = session.rigid_body_modes(constraint, model)
    except (ValueError, TypeError, NotImplementedError) as exc:
        raise InertiaReliefError(str(exc), code="assembly_input") from exc
    cancellation_safe_point(cancellation_token, "inertia_relief.after_assembly")
    F = np.asarray(F, dtype=float)
    if F.shape != (K.shape[0],) or not np.all(np.isfinite(F)):
        raise InertiaReliefError("Applied load must be a finite full-DOF vector", code="invalid_load")
    plan = (_prepare_inertia_relief(model, K, M, constraint, Q, qi) if session is None
            else session.inertia_relief_plan(model=model))
    reference_data = _relief_reference(model, plan, requested)
    reference, _, Gref = reference_data
    Fi_block, effective_block, acceleration_block, summaries = _balance_inertia_relief(
        plan, F[:, None], reference_data, cancellation_token)
    Fi, effective, acceleration = Fi_block[:, 0], effective_block[:, 0], acceleration_block[:, 0]
    summary = summaries[0]
    diagnostics = summary["diagnostics"]
    ar = summary["acceleration_at_reference"]
    rigid_acceleration = plan.R @ acceleration
    mass, center, inertia = plan.mass, plan.center, plan.inertia
    resultants = summary["load_resultants"]
    assembly_info = {**assembly_info, "mass": mass_info}
    common = dict(acceleration_at_reference=_readonly(ar),
                  acceleration_at_center_of_mass=_readonly(acceleration[:3]),
                  angular_acceleration=_readonly(acceleration[3:]),
                  rigid_acceleration=_readonly(rigid_acceleration), applied_loads=_readonly(F),
                  inertial_loads=_readonly(Fi), effective_loads=_readonly(effective),
                  total_mass=mass, center_of_mass=_readonly(center), reference_point=_readonly(reference),
                  inertia_tensor_center_of_mass=_readonly(inertia), rigid_body_mass_matrix=_readonly(Gref),
                  load_resultants=resultants, diagnostics=diagnostics,
                  _model_ref=weakref.ref(model), _revision=model.revision_signature().copy(),
                  _point_masses=_mass_identity(model), _constraints=_constraint_identity(model))

    def finish(status: str, error: Optional[str] = None, **extra: Any) -> InertiaReliefResult:
        info = {"solver_type": "direct", "assembly": assembly_info,
                "convergence_info": {"status": status, "error": error},
                "inertia_relief": {"method": _METHOD, "diagnostics": diagnostics},
                "nullspace_info": deepcopy(qi), "constraint_info": deepcopy(ci)}
        if "convergence_info" in extra:
            info["convergence_info"].update(extra.pop("convergence_info"))
            info["convergence_info"]["status"] = status
        case = make_result_case(name="inertia_relief:"+getattr(load_case, "name", "none"),
            analysis_type="inertia_relief", load_cases=() if load_case is None else (load_case,),
            assembly_info=assembly_info, solver_info=info,
            recovery={"displacements": status == "converged", "stresses": "on_demand", "reactions": "no_supports"},
            settings={"method": _METHOD, "reference_point": reference.tolist(), "error_gate": _ERROR_LIMIT},
            metadata={"status": status, "mass_formulations": diagnostics["mass_formulations"],
                      "model_revisions": common["_revision"],
                      "point_mass_identity": _identity_token(common["_point_masses"]),
                      "constraint_identity": _identity_token(common["_constraints"])})
        info["result_case"] = case.to_dict()
        cancellation_safe_point(cancellation_token, "inertia_relief.before_result")
        emit_progress(progress_callback, "inertia_relief_complete", "inertia_relief.complete", status=status)
        return InertiaReliefResult(status=status, error=error, solver_info=info,
                                   result_case=info["result_case"], **common, **extra)

    if summary["status"] != "balanced":
        return finish("numerical_failure", "Rigid inertia, compatibility or load-balance accuracy gate failed")
    emit_progress(progress_callback, "inertia_relief_balanced", "inertia_relief.mechanism_check")
    mechanism = plan.mechanism(cancellation_token)
    diagnostics["mechanism"] = mechanism
    if mechanism["status"] != "resolved":
        return finish("unresolved_elastic_stiffness", "Elastic stiffness could not be resolved at the required spectral margin and eigenpair accuracy")
    cancellation_safe_point(cancellation_token, "inertia_relief.before_factorization")
    prepared = None if session is None else session.static_operator_plan(constraint_mode="nullspace", model=model)
    Fr = np.asarray(T.T @ effective).ravel()
    # Cancel the legacy unit-valued floor in this caller's tolerance. The
    # resulting test is ||Q.T Fr|| <= 1e-10 (||F_red||+||Fi_red||), retaining
    # the existing refusal path and the prior physical force/moment gates.
    original_reduced_scale = (float(np.linalg.norm(np.asarray(T.T @ F)))
                              +float(np.linalg.norm(np.asarray(T.T @ Fi))))
    imbalance_tolerance = _ERROR_LIMIT*original_reduced_scale/max(float(np.linalg.norm(Fr)), 1.)
    q, convergence = _solve_nullspace_augmented_system(Kr, Fr, Q,
        load_imbalance_tolerance=imbalance_tolerance, prepared_operator=prepared)
    cancellation_safe_point(cancellation_token, "inertia_relief.after_factorization")
    if convergence.get("status") != "converged":
        return finish("numerical_failure", "Balanced nullspace solve failed", convergence_info=convergence)
    multipliers = np.asarray(convergence["rigid_body_lagrange_multipliers"])
    diagnostics.update(_relief_backend_diagnostics(plan, q, multipliers, Fr))
    # Remove only roundoff in the permitted gauge; physical stiffness is unchanged.
    q = q-Q @ (Q.T @ q)
    displacement = np.asarray(T @ q).ravel()
    diagnostics.update(_relief_elastic_diagnostics(plan, q, multipliers, F, Fi, Fr),
                       backend=convergence.get("backend", {}))
    if not _relief_elastic_accepted(diagnostics):
        return finish("numerical_failure", "Elastic equilibrium or gauge accuracy gate failed", convergence_info=convergence)
    cancellation_safe_point(cancellation_token, "inertia_relief.before_recovery")
    constraint_forces = _run_with_qualified_recovery_runtime_lease(model,
        context="inertia-relief effective-load constraint diagnostics",
        operation=lambda guard: _compute_constraint_force_diagnostics_under_lease(
            model, displacement, qualified_runtime_guard=guard,
            prepared_system=(K, effective, constraint, Q, deepcopy(qi))))
    return finish("converged", displacements=_readonly(displacement),
                  constraint_forces=constraint_forces, convergence_info=convergence)

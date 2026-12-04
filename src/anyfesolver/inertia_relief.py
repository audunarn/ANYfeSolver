"""Mass-based linear inertia relief for a single free-free beam/shell body.

Rigid accelerations use physical translations/rotations; the orthonormal
nullspace basis fixes only the elastic displacement gauge. All loads retain
the model's canonical mass and load assembly conventions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import hashlib
import math
from fractions import Fraction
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
# IEEE binary64, round to nearest, fl(x op y) = (x op y)(1 + d) + e with
# |d| <= u, |e| <= 2^-1075 (gradual underflow), d e = 0, in any summation order.
_EPS = float(np.finfo(float).eps)
_U = _EPS/2.
# Absolute underflow allowance per rounding. 2^-1074 (the smallest subnormal)
# exceeds the model's 2^-1075, which itself rounds to 0.0 in binary64.
_ETA = 2.**-1074
# Stage-2 magnitude range (owner D2): the largest absolute row sum of the
# scaled stiffness D K D must lie in it.
_STAGE2_MAGNITUDE_RANGE = (1.0e-200, 1.0e200)
# Total of the three allowances (formation, rigid span, factor error) above
# the gate (owner D1): eigenvalues in (gate, gate + cap] may be refused.
_CERTIFICATE_ALLOWANCE_CAP = 1.0e-12
# Relative margin of the shift above gate + allowances, so that the certified
# lower bound stays above the gate after rounding it down to a float.
_GATE_MARGIN = 2.**-40
# Largest bordered order for the dense Bunch-Kaufman count used when PARDISO
# is available but its factor is perturbed or rejected.
_DENSE_INERTIA_LIMIT = 4000
_MECHANISM_METHOD = "bordered_inertia_count_at_gate"
# The only stage-2 refusals that stand (owner D1, D2); see _mechanism_check.
_STAGE2_REFUSALS = ("D1_refused_band", "D2_magnitude_range")


def _q(value: float) -> Fraction:
    """The exact rational value of a finite float."""
    return Fraction(float(value))


def _float_up(value: Fraction) -> float:
    """The smallest float >= value (inf when it does not fit)."""
    try:
        result = float(value)
    except OverflowError:
        return float("inf")
    if np.isfinite(result) and Fraction(result) < value:
        result = float(np.nextafter(result, np.inf))
    return result


def _float_down(value: Fraction) -> float:
    """The largest float <= value (-inf when it does not fit)."""
    try:
        result = float(value)
    except OverflowError:
        return float("-inf") if value < 0 else float(np.finfo(float).max)
    if np.isfinite(result) and Fraction(result) > value:
        result = float(np.nextafter(result, -np.inf))
    return result


def _sqrt_up(value: Fraction) -> float:
    """A float >= sqrt(value), checked exactly."""
    if value <= 0:
        return 0.
    start = math.sqrt(_float_up(value))
    if not np.isfinite(start):
        return float("inf")
    result = _float_up(Fraction(start))
    for _ in range(64):
        if not np.isfinite(result) or Fraction(result)**2 >= value:
            return result
        result = float(np.nextafter(result, np.inf)) if result > 0. else _ETA
    return float("inf")


def _sqrt_down(value: Fraction) -> float:
    """A float <= sqrt(value), checked exactly (0 for value <= 0)."""
    if value <= 0:
        return 0.
    result = math.sqrt(max(_float_down(value), 0.))
    while result > 0. and Fraction(result)**2 > value:
        result = float(np.nextafter(result, 0.))
    return result


def _upper(value: float, ops: int, roundings: Optional[int] = None, amplification: float = 1.) -> float:
    """Lemma U: an upper bound of the exact value of a computed nonnegative formula.

    The formula uses +, x, sqrt and division by exact floats on nonnegative
    operands; ``ops`` bounds the roundings on any input-to-result path counted
    with multiplicity (an intermediate used twice counts twice), ``roundings``
    the total roundings (default ``ops``), and ``amplification`` the factor by
    which later operations can scale an absolute error introduced at one
    rounding. Then computed >= exact (1-u)^ops - roundings eta amplification,
    so exact <= (computed + roundings eta amplification)/(1 - ops u).
    """
    if not (np.isfinite(value) and np.isfinite(amplification)) or value < 0.:
        return float("inf")
    roundings = ops if roundings is None else roundings
    numerator = _q(value) + Fraction(roundings)*_q(_ETA)*_q(amplification)
    return _float_up(numerator/(1-Fraction(ops)*_q(_U)))


def _lower(value: float, ops: int, roundings: Optional[int] = None, amplification: float = 1.) -> float:
    """Lemma U, other side: exact >= (computed - roundings eta amplification)(1 - ops u)."""
    if not np.isfinite(value) or value <= 0.:
        return 0.
    roundings = ops if roundings is None else roundings
    lower = (_q(value) - Fraction(roundings)*_q(_ETA)*_q(amplification))*(1-Fraction(ops)*_q(_U))
    return max(_float_down(lower), 0.)


def _bordered(A: sparse.csr_matrix, U: np.ndarray, shift: float) -> sparse.csr_matrix:
    """[[A - shift I, U], [U.T, 0]]: its inertia is In(C - shift I) + (6, 6, 0)."""
    n = A.shape[0]
    block = A if shift == 0. else A - shift*sparse.identity(n, format="csr")
    border = sparse.csr_matrix(U)
    return sparse.bmat([[block, border], [border.T, sparse.csr_matrix((6, 6))]], format="csr")


def _mkl_interface_layer(requested: int = 0) -> Optional[int]:
    """The mkl_rt integer interface layer (0 LP64, 1 ILP64, +2 GNU), or None.

    MKL has no side-effect-free query: MKL_Set_Interface_Layer(requested)
    fixes ``requested`` when the layer is still open and returns the layer in
    effect when it is already fixed (environment, an earlier programmatic
    selection, or an earlier MKL call). It is therefore called only
    immediately before PyPardiso's first MKL call of a stage-2 count, with
    the layer that call would fix from the environment (LP64, or GNU,LP64),
    so it adds no process-wide effect beyond using PARDISO itself.
    """
    import ctypes
    import os
    from ctypes.util import find_library
    from . import linalg as solver_linalg
    solver_linalg._ensure_mkl_rt_env()
    path = os.environ.get("PYPARDISO_MKL_RT") or find_library("mkl_rt") or find_library("mkl_rt.1")
    if not path:
        return None
    function = ctypes.CDLL(path).MKL_Set_Interface_Layer
    function.argtypes, function.restype = [ctypes.c_int], ctypes.c_int
    return int(function(int(requested)))


def _pardiso_available(query_layer: bool = False) -> tuple[bool, str]:
    """Whether PyPardiso can be used. Without ``query_layer`` the check has no
    side effect (installation and environment only); with it, the MKL layer in
    effect is read back (see _mkl_interface_layer), right before PARDISO runs."""
    import os
    from . import linalg as solver_linalg
    if not solver_linalg._HAS_PYPARDISO:
        return False, "pypardiso is not installed"
    setting = os.environ.get("MKL_INTERFACE_LAYER", "").upper()
    if "ILP64" in setting:
        # PyPardiso passes 32-bit integers; an ILP64 mkl_rt would misread them.
        return False, "MKL_INTERFACE_LAYER selects ILP64; PyPardiso uses 32-bit integers"
    if not query_layer:
        return True, ""
    try:
        layer = _mkl_interface_layer(2 if "GNU" in setting else 0)
    except Exception as exc:  # unverifiable interface: fail closed
        return False, f"MKL interface layer not verifiable: {type(exc).__name__}: {exc}"
    if layer is None or layer < 0 or layer & 1:
        return False, f"MKL interface layer {layer} is not LP64; PyPardiso uses 32-bit integers"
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
        if (B != B.T).nnz:
            raise _InertiaUnavailable("matrix is not exactly symmetric")
        # Import the wrapper before any MKL environment or interface-layer
        # step: a missing or broken wrapper then leaves no process-wide effect
        # (importing pypardiso loads no MKL library).
        import importlib
        if linalg._HAS_PYPARDISO:  # otherwise _pardiso_available reports it
            importlib.import_module("pypardiso")
        available, reason = _pardiso_available(query_layer=True)
        if not available:
            raise _InertiaUnavailable(reason)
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


def _row_terms(B: sparse.spmatrix) -> int:
    B = sparse.csr_matrix(B)
    return int(np.max(np.diff(B.indptr), initial=0))


def _infinity_norm(B: sparse.spmatrix) -> float:
    """Computed largest absolute row sum (no bound; see _infinity_norm_upper)."""
    return float(np.max(np.asarray(abs(B).sum(axis=1)).ravel(), initial=0.))


def _infinity_norm_upper(B: sparse.csr_matrix) -> float:
    """Upper bound of ||B||_inf (Lemma U: a row sum of k terms)."""
    return _upper(_infinity_norm(B), _row_terms(B)+1)


_LONG_ROW = 64


def _solve_backward_error(B: sparse.csr_matrix, solve: Any) -> float:
    """Upper bound of the exact normwise backward error of one computed solve.

    eta_BE(x) = ||B x - b||_inf / (||B||_inf ||x||_inf + ||b||_inf) for the
    returned x. Row i with k_i <= 64 terms: |(B x - b)_i| <= 1.01 (|r_i| +
    gamma_{k_i+1} m_i), r = fl(fl(B x) - b), m = fl(|B| |x|). Longer rows (the
    dense rigid border) are summed exactly rounded (math.fsum of the rounded
    products and -b_i): |(B x - b)_i| <= |r_i| + 1.01 u (m_i + |r_i|), m_i the
    fsum of the absolute products. Underflow adds at most (4 k + 8) eta per
    row. The denominator uses a lower bound of ||B||_inf. Any overflow,
    nonfinite value or zero denominator gives inf.
    """
    B = sparse.csr_matrix(B)
    rhs = np.random.default_rng(31337).normal(size=B.shape[0])
    x = np.asarray(solve(rhs), dtype=float).ravel()
    if x.shape != rhs.shape or not np.all(np.isfinite(x)):
        return float("inf")
    lengths = np.diff(B.indptr)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = np.abs(B @ x - rhs)
        magnitude = np.asarray(abs(B) @ np.abs(x)).ravel()
        k = lengths+1.
        row = residual + 1.01*(k*_U/(1.-k*_U))*magnitude
        for i in np.flatnonzero(lengths > _LONG_ROW):
            start, stop = B.indptr[i], B.indptr[i+1]
            products = B.data[start:stop]*x[B.indices[start:stop]]
            exact_rounded = abs(math.fsum(np.r_[products, -rhs[i]].tolist()))
            absolute = math.fsum(np.abs(products).tolist())
            row[i] = exact_rounded + 1.01*_U*(absolute+exact_rounded)
    if not (np.all(np.isfinite(residual)) and np.all(np.isfinite(row))):
        return float("inf")
    terms = int(np.max(lengths, initial=0))
    numerator = _upper(float(np.max(row)), _LONG_ROW+6, roundings=4*terms+8)
    norm = _lower(_infinity_norm(B), terms+1)
    denominator = _q(norm)*_q(float(np.max(np.abs(x)))) + _q(float(np.max(np.abs(rhs))))
    if not (np.isfinite(numerator) and denominator > 0):
        return float("inf")
    return _float_up(_q(numerator)/denominator)


def _pardiso_inertia(B: sparse.csr_matrix) -> dict[str, Any]:
    """PARDISO count; the factor's backward error is ASSUMED (owner D4) to be at
    most one solve's normwise backward error times ||B||_inf."""
    factor = _PardisoLDLT(B)
    try:
        error = _solve_backward_error(B, factor.solve)
    finally:
        factor.release()
    bound = _float_up(_q(error)*_q(_infinity_norm_upper(B))) if np.isfinite(error) else float("inf")
    return {"positive": factor.positive, "negative": factor.negative, "solve_backward_error": error,
            "factor_error_bound": bound, "factor_error_bound_kind": "assumed_from_solve_backward_error",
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
    The evaluated F and the quotient are bounded by Lemma U (paths of at most
    2 n + 40 roundings, absolute errors amplified by at most 1e30 n).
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
    quotient = float(np.max((bound @ vector)/vector))
    factor_error = _upper(quotient, 2*order+40, roundings=4*order*order+40, amplification=1e30)
    return {"positive": positive, "negative": negative, "factor_error_bound": factor_error,
            "factor_error_bound_kind": "proved_dense_ldlt", "release_error": None}


def _symmetric_inertia(B: sparse.csr_matrix, backends: tuple = ("pardiso", "dense"),
                       factor_error_limit: Optional[float] = None, token: Any = None) -> dict[str, Any]:
    """Sylvester inertia of a symmetric matrix from an LDL^T factor.

    The count is exact for B + E with E the factor's backward error; each
    backend reports a bound of ||E||_2 (dense: proved; PARDISO: assumed from
    one solve, owner D4). A bound above ``factor_error_limit`` (when given)
    or a nonfinite one rejects that backend; the next one is tried after a
    cancellation safe point. A PARDISO failure that is not a perturbed pivot
    is reported as ``pardiso_unavailable`` (the dispatcher then treats stage
    2 as unavailable).
    """
    failures = []
    pardiso_unavailable = False
    for name in backends:
        cancellation_safe_point(token, "inertia_relief.mechanism_inertia")
        try:
            counted = (_pardiso_inertia if name == "pardiso" else _dense_inertia)(B)
        except Exception as exc:  # fail closed: try the next backend, never guess
            from .control import SolveCancelled
            from . import linalg as solver_linalg
            if isinstance(exc, SolveCancelled):
                raise
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            if name == "pardiso" and not isinstance(exc, solver_linalg.PardisoPerturbedPivotError):
                # Not a numerical outcome (missing or broken wrapper, interface,
                # release): PARDISO is unavailable, so stage 2 is.
                pardiso_unavailable = True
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
        return {**counted, "backend": name, "failures": failures,
                "pardiso_unavailable": pardiso_unavailable}
    error = _InertiaUnavailable("; ".join(failures) or "no inertia backend")
    error.pardiso_unavailable = pardiso_unavailable
    raise error


def _accurate_dot(U: np.ndarray, X: np.ndarray) -> np.ndarray:
    """U.T @ X with each entry an exactly rounded sum of the rounded products."""
    return np.array([[math.fsum((U[:, i]*X[:, j]).tolist()) for j in range(X.shape[1])]
                     for i in range(U.shape[1])], dtype=float).reshape(U.shape[1], X.shape[1])


def _exactly_positive_definite(G: np.ndarray, shift: float) -> bool:
    """Exact (rational) test that G - shift I is positive definite, G and shift floats."""
    G = np.asarray(G, dtype=float)
    if not np.array_equal(G, G.T) or not np.all(np.isfinite(G)) or not np.isfinite(shift):
        return False
    order = G.shape[0]
    rows = [[_q(G[i, j]) - (_q(shift) if i == j else 0) for j in range(order)] for i in range(order)]
    for k in range(order):
        pivot = rows[k][k]
        if pivot <= 0:
            return False
        for i in range(k+1, order):
            factor = rows[i][k]/pivot
            for j in range(k+1, order):
                rows[i][j] -= factor*rows[k][j]
    return True


def _canonical_parts(K: sparse.spmatrix) -> tuple[sparse.csr_matrix, sparse.csr_matrix, Optional[sparse.csr_matrix]]:
    """Canonical copies of K, without touching the caller's matrix.

    Returns (values, absolute sums, duplicate bound or None): a stored entry
    with m > 1 duplicates is their computed sum, which differs from the exact
    sum by at most gamma_{m-1} sum |duplicates| <= 1.01 (m - 1) u sum |.|.
    """
    K = sparse.csr_matrix(K)
    n = K.shape[0]
    rows = np.repeat(np.arange(n), np.diff(K.indptr))
    columns = np.asarray(K.indices).copy()
    data = np.asarray(K.data, dtype=float).copy()
    order = np.lexsort((columns, rows))
    rows, columns, data = rows[order], columns[order], data[order]
    first = np.r_[True, (rows[1:] != rows[:-1]) | (columns[1:] != columns[:-1])] if data.size else np.ones(0, bool)
    starts = np.flatnonzero(first)
    if starts.size == data.size:
        values, absolute, duplicates = data, np.abs(data), None
    else:
        values = np.add.reduceat(data, starts)
        absolute = np.add.reduceat(np.abs(data), starts)
        multiplicity = np.diff(np.r_[starts, data.size])
        # Rounded up: 1.02 covers the computed absolute sum's gamma_m deficit
        # and the products' rounding; 2 eta covers underflow in both.
        duplicates = np.where(multiplicity > 1, 1.02*(multiplicity-1)*_U*absolute + 2.*_ETA, 0.)
    r, c = rows[starts], columns[starts]

    def build(entries: np.ndarray) -> sparse.csr_matrix:
        indptr = np.r_[0, np.cumsum(np.bincount(r, minlength=n))]
        return sparse.csr_matrix((entries, c, indptr), shape=K.shape)
    return build(values), build(absolute), None if duplicates is None else build(duplicates)


def _formed_scaled_stiffness(K: sparse.csr_matrix, scale: np.ndarray,
                             duplicates: Optional[sparse.csr_matrix] = None
                             ) -> tuple[Optional[sparse.csr_matrix], dict]:
    """The certified matrix A and the bound delta_A of its formation (Lemma A).

    A* = sym(D K_exact D)/N in exact arithmetic (K_exact: the stored matrix,
    duplicates summed exactly), with N the computed (float) largest absolute
    row sum of the formed symmetric matrix; the gate is relative to that N.
    K is canonical here (``_canonical_parts``). Formed entry by entry:
    p_ij = fl(fl(d_i k_ij) d_j); s = p when exactly symmetric, else
    fl(fl(p/2) + fl(p.T/2)); a = fl(s/N). Then
    |a_ij - a*_ij| <= 5u h_ij/N + 1.02 g_ij/N + eta (10 + 2 max d)/N + eta,
    h_ij = (|p_ij| + |p_ji|)/2, g_ij = d_i d_j (e_ij + e_ji)/2 with e the
    duplicate-summation bound, nonzero only on the pattern of K + K.T; the
    underflow terms use eta = 2^-1074 (one product can underflow before
    multiplication by the other scale: the max d factor). A - A* is
    symmetric, so ||A - A*||_2 <= its largest row sum of that bound.
    """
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
        return None, {"scaled_stiffness_norm": raw, "refusal": "D2_magnitude_range",
                      "error": f"Stiffness magnitude out of certified range: ||D K D||_inf = {raw:.3e} "
                               f"is outside [{low:.0e}, {high:.0e}]"}
    S = P if not (P != P.T).nnz else sparse.csr_matrix(P*.5 + P.T*.5)
    norm = _infinity_norm(S)
    if not low <= norm <= high:
        return None, {"scaled_stiffness_norm": norm, "refusal": "D2_magnitude_range",
                      "error": f"Stiffness magnitude out of certified range: symmetric part norm {norm:.3e}"}
    A = sparse.csr_matrix(S, copy=True)
    A.data = A.data/norm
    A.sort_indices()
    if (A != A.T).nnz:
        return None, {"error": "Formed stiffness is not exactly symmetric"}
    absP = abs(P)
    h = .5*(np.asarray(absP.sum(axis=1)).ravel()+np.asarray(absP.sum(axis=0)).ravel())
    if duplicates is not None:
        G = duplicates.copy()
        with np.errstate(over="ignore", under="ignore"):
            # d_i d_j first: an underflow of the last product is not rescaled.
            G.data = (scale[rows]*scale[duplicates.indices])*duplicates.data
        h = h + (1.02/5./_U)*.5*(np.asarray(G.sum(axis=1)).ravel()+np.asarray(G.sum(axis=0)).ravel())
    pattern = K.copy()
    pattern.data = np.ones_like(pattern.data)
    pattern = sparse.csr_matrix(pattern+pattern.T)
    count = np.diff(pattern.indptr).astype(float)
    terms = int(np.max(count, initial=1.))
    absolute = _ETA*(10.+2.*float(np.max(scale)))/norm + _ETA
    with np.errstate(over="ignore"):
        row = 5.*_U*h/norm + count*absolute
    # Amplification of one rounding's absolute error: at most 1/N (<= 1e200)
    # through h, times the largest duplicate allowance (rounding of d_i d_j),
    # times terms through count*absolute.
    largest = float(np.max(duplicates.data, initial=0.)) if duplicates is not None else 0.
    delta_A = _upper(float(np.max(row, initial=0.)), terms+12, roundings=12*terms+40,
                     amplification=2e200*terms*max(1., largest))
    alpha = _infinity_norm_upper(A)  # ||A||_2 <= ||A||_inf for symmetric A
    return A, {"stiffness_scale": norm, "delta_A": delta_A, "alpha": alpha}


def _rigid_border(R: np.ndarray, scale: np.ndarray) -> tuple[Optional[np.ndarray], dict]:
    """Border V (normalized R/scale columns) and the rigid-span allowance inputs (Lemma R).

    W = D^-1 R diag(c) exactly, V = fl(fl(R/d) c): ||V - W||_2 <= f with
    f = 2.01u ||V||_F + sqrt(6n) 1.01 eta (2 + max c). sigma_min(V) >= sigma_V
    from an exact rational positive-definiteness test of G - tau I (G the
    exactly rounded Gram matrix, tau a float) less the Gram rounding
    |G - V.T V| <= 1.01u (1.01 sqrt(G_ii G_jj) + |G|) + 2n eta (Frobenius).
    sin(span W, span V) <= s = f/(sigma_V - f). All scalar steps are rational
    with outward rounding.
    """
    n = R.shape[0]
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        v = R/scale[:, None]
        norms = np.linalg.norm(v, axis=0)
        c = 1./norms
        V = v*c[None, :]
        frobenius2 = float(np.sum(V*V))
    if not (np.all(np.isfinite(V)) and np.all(np.isfinite(c)) and np.all(norms > 0.)
            and np.isfinite(frobenius2)):
        return None, {"error": "Nonfinite or zero rigid modes"}
    frobenius = _sqrt_up(_q(_upper(frobenius2, 6*n+1, roundings=12*n+2)))
    f = _float_up(Fraction(201, 100)*_q(_U)*_q(frobenius)
                  + _q(_sqrt_up(Fraction(6*n)))*Fraction(101, 100)*_q(_ETA)*(2+_q(float(np.max(c)))))
    G = _accurate_dot(V, V)
    if not np.all(np.isfinite(G)):
        return None, {"error": "Nonfinite rigid Gram matrix"}
    squared = Fraction(0)
    for i in range(6):
        for j in range(6):
            entry = (Fraction(101, 100)*_q(_U)*(Fraction(101, 100)*_q(_sqrt_up(_q(G[i, i])*_q(G[j, j])))
                                                + abs(_q(G[i, j]))) + 2*n*_q(_ETA))
            squared += entry*entry
    gram_error = _sqrt_up(squared)
    estimate = float(np.linalg.eigvalsh(G)[0])
    tau = None
    for fraction in (.999, .5, .1):
        trial = fraction*estimate
        if trial > 0. and _exactly_positive_definite(G, trial):
            tau = trial
            break
    sigma = _sqrt_down(_q(tau) - _q(gram_error)) if tau is not None else 0.
    info = {"rigid_sigma_min_bound": sigma, "rigid_perturbation_bound": f}
    if not sigma > 2.*f:
        return None, {**info, "error": "Rigid modes are numerically dependent; their span is not determined"}
    s = _float_up(_q(f)/(_q(sigma)-_q(f)))
    if not s < .5:
        return None, {**info, "rigid_subspace_sine_bound": s,
                      "error": "Rigid modes are numerically dependent; their span is not determined"}
    return V, {**info, "rigid_subspace_sine_bound": s}


def _certified_mechanism_check(K: sparse.csr_matrix, R: np.ndarray, scale: np.ndarray,
                               token: Any) -> dict[str, Any]:
    """Stage 2: certified lambda_min(C) > gate by one bordered inertia count.

    C is A* compressed to the complement of the rigid span W = D^-1 R. With
    the border V and the formed A, one LDL^T count of
    B = [[A - t I, V], [V.T, 0]] at t = gate (1 + 2^-40) + delta_A + delta_R
    + delta_E_allowed proves lambda_min(C) >= t - delta_E - delta_R - delta_A
    > gate when its negative count is exactly 6 (Lemmas A, R, E in
    docs/INERTIA_RELIEF.md). Any other outcome is unresolved; an unavailable
    count is marked ``inertia_count_unavailable``. No Lanczos, no Ritz pair,
    no eigenvalue is computed; only the certified lower bound.
    The caller's K is never modified.
    """
    n = K.shape[0]
    R = np.asarray(R, dtype=float)
    scale = np.asarray(scale, dtype=float)
    common: dict[str, Any] = {"elastic_dimension": n-6, "method": _MECHANISM_METHOD,
                              "eigenvalue_gate": _ELASTIC_MARGIN, "operator_applications": 0,
                              "allowance_cap": _CERTIFICATE_ALLOWANCE_CAP}

    def refuse(error: str, **extra: Any) -> dict[str, Any]:
        return {"status": "unresolved", **common, **extra, "error": error}

    if R.shape != (n, 6) or scale.shape != (n,):
        return refuse("Rigid columns or scales do not match the stiffness")
    if n == 6:
        # The elastic complement is {0}: resolved iff the rigid columns are
        # proven to span the whole space (finite inputs only).
        if not (np.all(np.isfinite(sparse.csr_matrix(K).data)) and np.all(np.isfinite(scale))
                and np.all(scale > 0.) and np.all(np.isfinite(R))):
            return refuse("Nonfinite stiffness, rigid columns or nonpositive length scale")
        V, rigid = _rigid_border(R, scale)
        common.update({key: value for key, value in rigid.items() if key != "error"})
        if V is None:
            return refuse(rigid["error"])
        return {"status": "resolved", **common}
    values, absolute, duplicates = _canonical_parts(K)
    modes = R / scale[:, None]
    modes /= np.linalg.norm(modes, axis=0)
    U, _ = np.linalg.qr(modes, mode="reduced")
    rows = np.asarray(absolute.sum(axis=1)).ravel()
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
    del absolute

    cancellation_safe_point(token, "inertia_relief.mechanism_factorization")
    A, formed = _formed_scaled_stiffness(values, scale, duplicates)
    del values, duplicates
    if A is None:
        return refuse(formed.pop("error"), **formed)
    common.update(stiffness_scale=formed["stiffness_scale"])
    V, rigid = _rigid_border(R, scale)
    common.update({key: value for key, value in rigid.items() if key != "error"})
    if V is None:
        return refuse(rigid["error"])
    alpha, s, delta_A = _q(formed["alpha"]), _q(rigid["rigid_subspace_sine_bound"]), formed["delta_A"]
    if not np.isfinite(delta_A):
        return refuse("Formation allowance is not finite")
    delta_R = _float_up(2*alpha*s/(1-s))
    allowed = _float_down(_q(_CERTIFICATE_ALLOWANCE_CAP) - _q(delta_A) - _q(delta_R))
    common["allowances"] = {"formation": delta_A, "rigid_span": delta_R}
    if not allowed > 0.:
        return refuse("Formation and rigid-span allowances exceed the allowance cap")
    gate = _q(_ELASTIC_MARGIN)
    shift = _float_up(gate*(1+_q(_GATE_MARGIN)) + _q(delta_A) + _q(delta_R) + _q(allowed))
    # Lemma E: kappa = phi(alpha)^2 / min(1, sigma_V)^2 with
    # phi(a) = (a + sqrt(a^2 + 4))/2 = ||[[I, 0], [X, I]]||_2 for ||X||_2 = a;
    # the shifted diagonal is rounded once (u (alpha + t) + eta).
    sigma = _q(min(1., rigid["rigid_sigma_min_bound"]))
    phi = (alpha + _q(_sqrt_up(alpha*alpha+4)))/2
    kappa = _float_up(phi*phi/(sigma*sigma))
    diagonal = _float_up(_q(_U)*(alpha+_q(shift)) + _q(_ETA))
    factor_limit = _float_down(_q(allowed)/_q(kappa) - _q(diagonal))
    common.update(inertia_shift=shift, congruence_constant=kappa, factor_error_limit=factor_limit)
    if not factor_limit > 0.:
        return refuse("No factor-error allowance left under the allowance cap")
    cancellation_safe_point(token, "inertia_relief.mechanism_inertia")
    bordered = _bordered(A, V, shift)
    del A
    try:
        inertia = _symmetric_inertia(bordered, factor_error_limit=factor_limit, token=token)
    except _InertiaUnavailable as exc:
        return refuse(f"Inertia count unavailable: {exc}", inertia_count_unavailable=True,
                      pardiso_unavailable=bool(getattr(exc, "pardiso_unavailable", False)))
    finally:
        del bordered
    cancellation_safe_point(token, "inertia_relief.mechanism_inertia_done")
    delta_E = _float_up(_q(kappa)*(_q(inertia["factor_error_bound"])+_q(diagonal)))
    # Lemma E needs delta_E below the modulus nu of Gamma's six negative eigenvalues.
    g = alpha+_q(shift)
    nu = _float_down(2/(g+_q(_sqrt_up(g*g+4))))
    below = inertia["negative"]-6
    common["allowances"]["factor"] = delta_E
    common.update(inertia_negative=inertia["negative"], inertia_positive=inertia["positive"],
                  inertia_eigenvalues_below_shift=below, inertia_backend=inertia["backend"],
                  inertia_backend_failures=inertia["failures"],
                  pardiso_unavailable=inertia["pardiso_unavailable"],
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
        return refuse(refusal="D1_refused_band", error=f"Inertia count: the factored bordered matrix has {below} more negative pivot(s) "
                      f"than the six rigid ones at the shift {shift:.3e}; the smallest elastic "
                      f"eigenvalue is not proven above the gate {_ELASTIC_MARGIN:.0e} (it may lie in "
                      f"the refused band ({_ELASTIC_MARGIN:.0e}, {shift:.3e}] or lower, within the allowances)")
    lower = _float_down(_q(shift) - _q(delta_A) - _q(delta_R) - _q(delta_E))
    common["certified_lower_bound"] = lower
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


def _duplicate_cancellation(K: sparse.spmatrix, scale: np.ndarray) -> Optional[str]:
    """Reason to refuse a noncanonical K whose duplicate summation is not trustworthy.

    Compares the floating sums (scipy ``sum_duplicates`` on a copy, the values
    stage 1 classifies) with the exactly rounded sums. Refused only when the
    scaled summation error exceeds the gate relative to the scaled norm of the
    exact matrix, ``max row or column sum of D |float - exact| D > 1e-12 N``.
    Two duplicates are one rounding and cannot reach that, so only entries
    stored three or more times are examined. Never modifies K.
    """
    K = sparse.csr_matrix(K)
    scale = np.asarray(scale, dtype=float)
    n = K.shape[0]
    if K.has_canonical_format or scale.shape != (n,) or not (
            np.all(np.isfinite(K.data)) and np.all(np.isfinite(scale)) and np.all(scale > 0.)):
        return None  # other inputs keep their existing handling
    rows = np.repeat(np.arange(n), np.diff(K.indptr))
    columns = np.asarray(K.indices)[:rows.size]
    order = np.lexsort((columns, rows))
    rows, columns, data = rows[order], columns[order], np.asarray(K.data, dtype=float)[:order.size][order]
    starts = np.flatnonzero(np.r_[True, (rows[1:] != rows[:-1]) | (columns[1:] != columns[:-1])])
    ends = np.r_[starts[1:], rows.size]
    repeated = np.flatnonzero(ends-starts > 2)
    if not repeated.size:
        return None
    summed = K.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        summed.sum_duplicates()
    # Both orderings are by (row, column), one entry per group.
    values = np.asarray(summed.data, dtype=float)
    error = np.zeros(values.size)
    for group in repeated:
        terms = data[starts[group]:ends[group]].tolist()
        terms.append(-float(values[group]))
        try:
            error[group] = -math.fsum(terms)  # float sum minus exact sum
        except (OverflowError, ValueError):
            error[group] = np.inf
    if not np.any(error):
        return None
    r, c = rows[starts], columns[starts]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        def largest_sum(entries: np.ndarray) -> float:
            scaled = np.abs((scale[r]*entries)*scale[c])
            return float(max(np.max(np.bincount(r, scaled, n)), np.max(np.bincount(c, scaled, n))))
        discrepancy = largest_sum(error)
        norm = largest_sum(values-error)
    if discrepancy <= _ELASTIC_MARGIN*norm:
        return None
    return (f"Noncanonical stiffness: duplicate entries cancel so that floating summation differs from the "
            f"exact sum by {discrepancy:.3e} in the scaled norm (exact norm {norm:.3e}, gate "
            f"{_ELASTIC_MARGIN:.0e} relative); pass a matrix with summed duplicates")


def _mechanism_check(K: sparse.csr_matrix, R: np.ndarray, scale: np.ndarray,
                     token: Any) -> dict[str, Any]:
    """Two stages: main's classifier under a budget, then the certificate.

    Any stage-1 verdict (pass or refusal) stands; only an exhausted budget
    reaches stage 2. Without a usable PARDISO (not installed, or a non-LP64
    MKL interface) stage 2 is unavailable and stage 1 runs without a budget,
    exactly as on main; the same happens whenever stage 2 does not decide:
    only ``resolved`` and the D1/D2 refusals (``refusal``) from a clean stage
    2 stand (a recorded PARDISO release failure is not clean). ``decided_by``
    names the deciding stage.
    Before either stage, on every route, a noncanonical K whose duplicate
    summation is materially wrong is refused (``_duplicate_cancellation``;
    ``refusal`` ``duplicate_cancellation``, ``decided_by``
    ``input_admission``); main reports such a mechanism as resolved.
    The caller's K is never modified: stage 1's abs(K) coalesces duplicate
    entries in place (main 4f15493 does the same), so a noncanonical K is
    copied for stage 1 (main's coalesced values, in a private copy) and
    stage 2 gets its own untouched copy. A stage 2 whose PARDISO failed for a
    non-numerical reason (``pardiso_unavailable``) is unavailable too.
    """
    cancellation = _duplicate_cancellation(K, scale)
    if cancellation is not None:
        return {"status": "unresolved", "refusal": "duplicate_cancellation", "error": cancellation,
                "elastic_dimension": K.shape[0]-6, "eigenvalue_gate": _ELASTIC_MARGIN,
                "operator_applications": 0, "decided_by": "input_admission"}
    canonical = sparse.csr_matrix(K).has_canonical_format
    preserved = K if canonical else K.copy()
    K = K if canonical else K.copy()
    available, reason = _pardiso_available()
    if not available:
        first = _lanczos_mechanism_check(K, R, scale, token, float("inf"))
        return {**first, "decided_by": "stage1_lanczos", "stage2_unavailable": reason}
    budget = int(_STAGE1_APPLICATION_BUDGET)
    first = _lanczos_mechanism_check(K, R, scale, token, budget)
    if first is not None:
        return {**first, "decided_by": "stage1_lanczos"}
    second = _certified_mechanism_check(preserved, R, scale, token)
    del preserved
    # Stage 2 only ever upgrades to "resolved"; its only own refusals are the
    # owner's D1 (refused band) and D2 (magnitude range). Every other outcome
    # (an allowance, overflow or count it could not settle, an unavailable or
    # unreleased PARDISO) is technical: main's classifier decides, unbudgeted.
    clean = not (second.get("pardiso_unavailable") or second.get("inertia_release_error"))
    if clean and (second["status"] == "resolved" or second.get("refusal") in _STAGE2_REFUSALS):
        return {**second, "decided_by": "stage2_certificate", "stage1_application_budget": budget}
    third = _lanczos_mechanism_check(K, R, scale, token, float("inf"))
    reason = (second.get("error") or second.get("inertia_release_error")
              or "; ".join(second.get("inertia_backend_failures", [])) or f"stage 2 status {second['status']}")
    return {**third, "decided_by": "stage1_lanczos", "stage1_application_budget": budget,
            "stage2_unavailable": reason}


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

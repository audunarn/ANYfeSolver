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
    # Both beam/shell couplings are massless and carry only homogeneous MPCs. An
    # interpolated coupling whose stored offset disagrees with the geometry strains
    # the body under rigid motion; the rigid-mode gates of the solve refuse that.
    from .mesh_gen import InterpolatedBeamShellMPCElement
    for eid, element in model.mesh.elements.items():
        if not isinstance(element, (BeamElement, ShellElement, CoupledBeamShellElement,
                                    InterpolatedBeamShellMPCElement)):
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


def _pardiso_available() -> tuple[bool, str]:
    """Whether PyPardiso can be used: installed, not ILP64 by environment and
    the MKL layer in effect LP64 (read back by _mkl_interface_layer). Called
    only after stage 1 handed over."""
    import os
    from . import linalg as solver_linalg
    if not solver_linalg._HAS_PYPARDISO:
        return False, "pypardiso is not installed"
    setting = os.environ.get("MKL_INTERFACE_LAYER", "").upper()
    if "ILP64" in setting:
        # PyPardiso passes 32-bit integers; an ILP64 mkl_rt would misread them.
        return False, "MKL_INTERFACE_LAYER selects ILP64; PyPardiso uses 32-bit integers"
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
        available, reason = _pardiso_available()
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
    most one solve's normwise backward error times ||B||_inf. A failed release
    of the native memory raises (the run is not clean)."""
    factor = _PardisoLDLT(B)
    try:
        error = _solve_backward_error(B, factor.solve)
    finally:
        factor.release()
    if factor.release_error:
        raise _InertiaUnavailable(f"PARDISO release failed: {factor.release_error}")
    bound = _float_up(_q(error)*_q(_infinity_norm_upper(B))) if np.isfinite(error) else float("inf")
    return {"positive": factor.positive, "negative": factor.negative, "solve_backward_error": error,
            "factor_error_bound": bound, "factor_error_bound_kind": "assumed_from_solve_backward_error"}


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


def _plain_array(array: Any, kinds: tuple) -> bool:
    """A writeable, aligned, contiguous 1-D plain ndarray of a native admitted
    dtype that owns its memory or is a slice of a plain ndarray that does
    (scipy's prune leaves such slices in every assembled matrix)."""
    if type(array) is not np.ndarray or array.ndim != 1:
        return False
    dtype = array.dtype
    # Floats by exact scalar type (on Windows longdouble == float64 as dtypes);
    # integers by dtype equality (intc and long are both int32 on Windows).
    exact = any(dtype.type is kind.type for kind in kinds)
    integer = dtype.kind == "i" and any(kind.kind == "i" and dtype == kind for kind in kinds)
    if not (exact or integer):
        return False
    if not (dtype.isnative and dtype.metadata is None):
        return False
    flags = array.flags
    if not (flags.c_contiguous and flags.aligned and flags.writeable and array.strides == (array.itemsize,)):
        return False
    return _owned_or_plain_view(array)


def _owned_or_plain_view(array: Any) -> bool:
    """``array`` owns its memory, or is a view whose base is an exact plain
    ndarray of the same dtype that owns its memory (a base-less array that
    does not own its memory is refused)."""
    base = array.base
    if base is None:
        return bool(array.flags.owndata)
    return (type(base) is np.ndarray and base.base is None and bool(base.flags.owndata)
            and base.dtype == array.dtype and base.dtype.type is array.dtype.type
            and base.dtype.metadata is None)


def _stage2_admission(K: Any) -> tuple[Optional[Any], str]:
    """(read-only twin of K, "") when K is admitted to the two-stage path, else (None, reason).

    Admitted: exactly ``csr_matrix`` or ``csr_array`` (no subclass), square,
    float64 data and int32/int64 indices (see ``_plain_array``), three
    non-overlapping arrays of consistent lengths, indptr from 0 and monotone,
    column indices in range and strictly increasing in every row (sorted, no
    duplicates) and finite data, all verified from the arrays (scipy's
    cached flags are never read). Nothing is written to K. The twin is a new
    object of K's type over read-only views of K's arrays (or private copies
    made by scipy's constructor), marked canonical; stage 1 on it computes
    exactly what main's classifier computes on K.
    """
    if type(K) not in (sparse.csr_matrix, sparse.csr_array):
        return None, "stiffness is not exactly a scipy csr_matrix or csr_array"
    state = vars(K)
    data, indices, indptr = (state.get(name) for name in ("data", "indices", "indptr"))
    shape = state.get("_shape")
    floats, integers = (np.dtype(np.float64),), (np.dtype(np.int32), np.dtype(np.int64))
    if not (_plain_array(data, floats) and _plain_array(indices, integers) and _plain_array(indptr, integers)):
        return None, "stiffness arrays are not plain writeable contiguous float64/int32/int64 arrays"
    if any(np.may_share_memory(a, b) for a, b in ((data, indices), (data, indptr), (indices, indptr))):
        return None, "stiffness arrays overlap"
    if not (type(shape) is tuple and len(shape) == 2 and all(type(s) is int for s in shape)
            and shape[0] == shape[1] and shape[0] > 0):
        return None, "stiffness is not a nonempty square matrix"
    n = shape[0]
    # Adjacent values compared directly: np.diff wraps around for corrupt
    # pointers (e.g. [0, max, -max, ...]) and would let a decreasing one pass.
    if not (indptr.size == n+1 and indptr[0] == 0 and np.all(indptr[1:] >= indptr[:-1])
            and indptr[-1] == indices.size == data.size):
        return None, "stiffness index pointer is inconsistent"
    if indices.size and not (indices.min() >= 0 and indices.max() < n):
        return None, "stiffness column indices are out of range"
    # indptr is now monotone from 0 to nnz, so every row start below is < nnz.
    new_row = np.zeros(indices.size, dtype=bool)
    new_row[indptr[:-1][indptr[1:] > indptr[:-1]]] = True
    if not np.all((indices[1:] > indices[:-1]) | new_row[1:]):
        return None, "stiffness is not canonical (unsorted or duplicate entries)"
    if not np.all(np.isfinite(data)):
        return None, "stiffness is not finite"
    views = []
    for array in (data, indices, indptr):
        view = array.view()
        view.flags.writeable = False
        views.append(view)
    twin = type(K)(tuple(views), shape=shape, copy=False)
    for array in (twin.data, twin.indices, twin.indptr):
        if array.flags.writeable and any(np.may_share_memory(array, a) for a in (data, indices, indptr)):
            return None, "a writeable twin would share the caller's arrays"
    twin.has_canonical_format = True
    return twin, ""


# Inertia (1, 1); stage 2 runs only when PARDISO counts it exactly.
_PARDISO_REFERENCE = ((2., 1.), (1., -2.))


def _pardiso_unusable() -> Optional[str]:
    """Why PARDISO cannot be used (None when it can), decided at handover by
    one count of a 2-by-2 reference: wrapper, MKL layer, factorization and
    release must all work before any stage-2 verdict (D1, D2) can stand. An exception propagates (the caller falls back)."""
    available, reason = _pardiso_available()
    if not available:
        return reason
    count = _pardiso_inertia(sparse.csr_matrix(np.array(_PARDISO_REFERENCE)))
    if (count["positive"], count["negative"]) != (1, 1):
        return f"PARDISO counts the reference as ({count['positive']}, {count['negative']}), not (1, 1)"
    # The count alone is not enough: its check solve must be finite and
    # accurate (a NaN solve gives an infinite bound).
    bound = count["factor_error_bound"]
    if not (np.isfinite(bound) and bound <= _CERTIFICATE_ALLOWANCE_CAP):
        return f"PARDISO reference solve is not accurate: factor error bound {bound:.3e}"
    return None


def _formed_scaled_stiffness(K: sparse.csr_matrix, scale: np.ndarray
                             ) -> tuple[Optional[sparse.csr_matrix], dict]:
    """The certified matrix A and the bound delta_A of its formation (Lemma A).

    A* = sym(D K D)/N in exact arithmetic (K: the stored canonical matrix),
    with N the computed (float) largest absolute row sum of the formed
    symmetric matrix; the gate is relative to that N. Formed entry by entry:
    p_ij = fl(fl(d_i k_ij) d_j); s = p when exactly symmetric, else
    fl(fl(p/2) + fl(p.T/2)); a = fl(s/N). Then
    |a_ij - a*_ij| <= 5u h_ij/N + eta (10 + 2 max d)/N + eta,
    h_ij = (|p_ij| + |p_ji|)/2, nonzero only on the pattern of K + K.T; the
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
    pattern = K.copy()
    pattern.data = np.ones_like(pattern.data)
    pattern = sparse.csr_matrix(pattern+pattern.T)
    count = np.diff(pattern.indptr).astype(float)
    terms = int(np.max(count, initial=1.))
    absolute = _ETA*(10.+2.*float(np.max(scale)))/norm + _ETA
    with np.errstate(over="ignore"):
        row = 5.*_U*h/norm + count*absolute
    # Amplification of one rounding's absolute error: at most 1/N (<= 1e200)
    # through h, times terms through count*absolute.
    delta_A = _upper(float(np.max(row, initial=0.)), terms+12, roundings=12*terms+40,
                     amplification=2e200*terms)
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
    if n <= 6:  # stage 1 settles n == 6 before any handover
        return refuse("No elastic complement")
    # K is the read-only twin of an admitted stiffness (_stage2_admission).
    # Zero rows outside the rigid span are reported by stage 1 before any handover.
    cancellation_safe_point(token, "inertia_relief.mechanism_factorization")
    A, formed = _formed_scaled_stiffness(K, scale)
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
    order = bordered.shape[0]
    try:
        # One PARDISO count, no retry: any failure (wrapper, interface layer,
        # perturbed pivot, release) leaves the decision to main's classifier.
        inertia = _pardiso_inertia(bordered)
    except Exception as exc:
        from .control import SolveCancelled
        if isinstance(exc, SolveCancelled):
            raise
        return refuse(f"Inertia count unavailable: {type(exc).__name__}: {exc}", inertia_count_unavailable=True)
    finally:
        del bordered
    cancellation_safe_point(token, "inertia_relief.mechanism_inertia_done")
    common.update(factor_error_bound=inertia["factor_error_bound"],
                  factor_error_bound_kind=inertia["factor_error_bound_kind"],
                  inertia_solve_backward_error=inertia["solve_backward_error"])
    if min(inertia["positive"], inertia["negative"]) < 0 or inertia["positive"]+inertia["negative"] != order:
        return refuse(f"Inertia ({inertia['positive']}, {inertia['negative']}) does not cover {order} pivots")
    if not inertia["factor_error_bound"] <= factor_limit:
        return refuse(f"PARDISO factor backward error bound {inertia['factor_error_bound']:.3e} exceeds the limit "
                      f"{factor_limit:.3e}")
    delta_E = _float_up(_q(kappa)*(_q(inertia["factor_error_bound"])+_q(diagonal)))
    # Lemma E needs delta_E below the modulus nu of Gamma's six negative eigenvalues.
    g = alpha+_q(shift)
    nu = _float_down(2/(g+_q(_sqrt_up(g*g+4))))
    below = inertia["negative"]-6
    common["allowances"]["factor"] = delta_E
    common.update(inertia_negative=inertia["negative"], inertia_positive=inertia["positive"],
                  inertia_eigenvalues_below_shift=below, inertia_backend="pardiso")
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
# From this many free DOFs the certificate runs first (see _mechanism_check).
# Measured on the 385,992-DOF tripod: stage 1 used its whole budget in 512 s
# without a verdict; the certificate then decided in 11 s.
_CERTIFICATE_FIRST_DOFS = 20_000


def _rigid_basis_and_zero_rows(K: sparse.csr_matrix, R: np.ndarray,
                               scale: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Orthonormal scaled rigid basis, and zero-stiffness DOFs that are not rigid motion."""
    modes = R / scale[:, None]
    modes /= np.linalg.norm(modes, axis=0)
    U, _ = np.linalg.qr(modes, mode="reduced")
    rows = np.asarray(abs(K).sum(axis=1)).ravel()
    empty = np.flatnonzero(rows == 0.)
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
    return U, extra


def _lanczos_mechanism_check(K: sparse.csr_matrix, R: np.ndarray, scale: np.ndarray,
                             token: Any, budget: float, lift: float = 0.) -> Optional[dict[str, Any]]:
    """Stage 1: main's classifier, unchanged, under an operator-application budget.

    Converged extremal Ritz pair on the scaled elastic complement.
    H=P A P+U U.T has the elastic spectrum of A and six unit eigenvalues.
    U is n-by-six; no full complement or full dense stiffness is formed.
    The lift belongs solely to this numerical classification, not the solve.
    ``lift`` adds that multiple of the identity to the operator ARPACK sees and
    is taken off its eigenvalue again. A lifted search also starts from another
    vector; see ``_confirmed_stage1``.
    Returns None when the budget is exhausted inside Lanczos.
    """
    n = K.shape[0]
    if n == 6:
        return {"status": "resolved", "elastic_dimension": 0, "minimum_eigenvalue": None,
                "eigenpair_residual": 0., "iterations": 0}
    U, extra = _rigid_basis_and_zero_rows(K, R, scale)
    if extra:
        return {"status": "mechanism", "zero_stiffness_reduced_dofs": extra}
    A = sparse.diags(scale) @ K @ sparse.diags(scale)
    norm = float(np.max(np.asarray(abs(A).sum(axis=1)).ravel()))
    if not np.isfinite(norm) or norm <= 0:
        return {"status": "unresolved", "error": "No finite positive stiffness scale"}
    A = sparse.csr_matrix(A / norm)
    calls = 0

    def multiply(vector: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        # A pending cancellation is observed before the budget hands over.
        # The final residual application counts too: no budgeted verdict
        # uses more than ``budget`` applications.
        cancellation_safe_point(token, "inertia_relief.mechanism_iteration")
        if calls > budget:
            raise _Stage1BudgetExhausted
        projected = vector - U @ (U.T @ vector)
        action = A @ projected
        action = action - U @ (U.T @ action) + U @ (U.T @ vector)
        return action + lift * vector if lift else action

    operator = LinearOperator((n, n), matvec=multiply, dtype=float)
    # Refined bodies need a larger Krylov space for clustered elastic modes.
    # This changes neither physical stiffness nor numerical acceptance gates.
    ncv = _mechanism_krylov_dimension(n)
    try:
        values, vectors = eigsh(operator, k=1, which="SA", tol=1.e-15,
                               maxiter=2000, ncv=ncv,
                               v0=np.random.default_rng(31415926 if lift else 80613).normal(size=n))
    except _Stage1BudgetExhausted:
        return None
    except ArpackNoConvergence:
        return {"status": "unresolved", "operator_applications": calls,
                "max_iterations": 2000, "krylov_dimension": ncv,
                "error": "Lanczos did not converge"}
    except ArpackError as exc:
        return {"status": "unresolved", "operator_applications": calls, "error": str(exc)}
    value = float(values[0])
    try:
        applied = multiply(vectors[:, 0])
    except _Stage1BudgetExhausted:
        return None
    residual = float(np.linalg.norm(applied - value * vectors[:, 0]))
    value -= lift
    resolved = np.isfinite(value) and residual <= _EIGENPAIR_LIMIT and value-residual > _ELASTIC_MARGIN
    return {"status": "resolved" if resolved else "unresolved", "elastic_dimension": n-6,
            "minimum_eigenvalue": value, "eigenpair_residual": residual,
            "eigenvalue_lower_margin": value-residual, "operator_applications": calls,
            "max_iterations": 2000, "krylov_dimension": ncv,
            "stiffness_scale": norm, "eigenvalue_gate": _ELASTIC_MARGIN,
            "residual_gate": _EIGENPAIR_LIMIT, "method": "scaled_projected_lanczos"}


def _stage2(K: Any, R: np.ndarray, scale: np.ndarray, token: Any) -> dict[str, Any]:
    """Everything after the handover of an admitted K: PARDISO usability, then the certificate."""
    unusable = _pardiso_unusable()
    if unusable is not None:
        return {"status": "unresolved", "error": unusable}
    return _certified_mechanism_check(K, R, scale, token)


def _guarded_stage2(K: Any, R: np.ndarray, scale: np.ndarray, token: Any) -> dict[str, Any]:
    """Stage 2 where any exception but a cancellation is an unresolved outcome."""
    try:
        return _stage2(K, R, scale, token)
    except Exception as exc:
        from .control import SolveCancelled
        if isinstance(exc, SolveCancelled):
            raise
        return {"status": "unresolved", "error": f"stage 2 raised {type(exc).__name__}: {exc}"}


# Large enough for ARPACK's relative test at a zero eigenvalue, small enough to
# keep the rounding of the lifted eigenvalue far below ``_EIGENPAIR_LIMIT`` (with
# a lift of one, sound slender models reached that limit).
_SECOND_SEARCH_LIFT = 2.**-10


def _confirmed_stage1(K: sparse.csr_matrix, R: np.ndarray, scale: np.ndarray, token: Any,
                      budget: float) -> Optional[dict[str, Any]]:
    """Main's classifier, whose ``resolved`` needs a second search to agree.

    ARPACK can lose an eigenvalue that is exactly zero: its convergence test is
    relative to the eigenvalue, so the mode never counts as converged and drops
    out at a restart. The first search then reports the next mode, and a body
    with a mechanism passes. The second search sees the same operator plus
    ``_SECOND_SEARCH_LIFT`` times the identity, where that eigenvalue is not
    zero, and starts from an independent vector, so that a mode has to be
    nearly orthogonal to both to escape. It passes by the same two limits as
    the first; an eigenvalue at or below the gate is a Rayleigh quotient of the
    stiffness, and the body is refused.
    A second search that settles nothing is an exhausted budget (None), or
    unresolved when there is no budget left to hand over from.
    """
    first = _lanczos_mechanism_check(K, R, scale, token, budget)
    if first is None or first["status"] != "resolved" or K.shape[0] == 6:
        return first
    second = _lanczos_mechanism_check(K, R, scale, token, budget, lift=_SECOND_SEARCH_LIFT)
    margin = None if second is None else second.get("eigenvalue_lower_margin")
    if margin is None or not second["eigenpair_residual"] <= _EIGENPAIR_LIMIT:
        if budget != float("inf"):
            return None
        return {**second, "status": "unresolved", "error": second.get("error", "The second search did not converge"),
                **_first_search(first)}
    if second["status"] != "resolved":
        found = second["minimum_eigenvalue"] <= _ELASTIC_MARGIN
        return {**second, "error": "A second search found an elastic mode at or below the gate that the first one missed"
                if found else "The eigenvalue of the second search is not above the gate by more than its residual",
                **_first_search(first)}
    return {**first, "second_search_eigenvalue": second["minimum_eigenvalue"],
            "second_search_applications": second["operator_applications"]}


def _first_search(first: dict[str, Any]) -> dict[str, Any]:
    return {"first_search_eigenvalue": first["minimum_eigenvalue"],
            "first_search_applications": first["operator_applications"]}


def _contradicts(certificate: dict[str, Any], first: dict[str, Any]) -> bool:
    """Whether the counted eigenvalue lies below everything stage 1 allows.

    A D1 count proves an elastic eigenvalue at or below the shift plus the
    allowances (the lemmas behind the certificate are two-sided). Stage 1 may
    still be right when its eigenvalue is that one, inside the refused band.
    """
    if certificate.get("refusal") != "D1_refused_band":
        return False
    ceiling = _q(certificate["inertia_shift"]) + sum(map(_q, certificate["allowances"].values()))
    return _q(first["minimum_eigenvalue"]) - _q(first["eigenpair_residual"]) > ceiling


def _certificate_outcome(second: dict[str, Any]) -> dict[str, Any]:
    keys = ("status", "refusal", "error", "inertia_eigenvalues_below_shift", "inertia_shift", "allowances")
    return {key: second[key] for key in keys if key in second}


def _mechanism_check(K: sparse.csr_matrix, R: np.ndarray, scale: np.ndarray,
                     token: Any) -> dict[str, Any]:
    """Main's classifier, with a budget and a certificate for admitted input only.

    0. Admission first (``_stage2_admission``): anything other than a
       canonical, finite, plain float64 CSR stiffness gets main's classifier
       without a budget, on the caller's K itself, exactly as main runs it.
       Admission writes nothing to K.
       From ``_CERTIFICATE_FIRST_DOFS`` free DOFs the certificate runs before
       stage 1, and its ``resolved`` is used: a proof of the bound that
       stage 1 estimates. Every other outcome continues below, with that
       stage-2 outcome reused instead of computed again, and reported in
       ``certificate_outcome`` if stage 1 decides. A stage-1 ``resolved`` that
       a D1 count contradicts is ``unresolved``.
    1. Stage 1 (main's classifier) on the read-only twin of an admitted K,
       under the operator-application budget: a verdict within it is main's,
       with no import, environment write or warning added, except that its
       ``resolved`` must survive a second search (``_confirmed_stage1``).
    2. After the handover (``_stage2``): PARDISO must count a reference
       exactly; then the certificate. Only ``resolved`` and the D1/D2
       refusals stand, and only from a run that raised nothing.
    3. Every other outcome (PARDISO unavailable or unusable, an exception, a
       count or allowance stage 2 could not settle) reruns stage 1 on the
       twin without a budget: main's result.
    ``decided_by`` names the deciding stage.
    """
    twin, reason = _stage2_admission(K)
    if twin is None:
        main = _confirmed_stage1(K, R, scale, token, float("inf"))
        return {**main, "decided_by": "stage1_lanczos", "stage2_inadmissible": reason}
    budget = int(_STAGE1_APPLICATION_BUDGET)
    second = None
    # The count bounds only the elastic complement: with a rigid-mode stiffness
    # error above the gate it could pass a loose DOF, so zero rows go to stage 1.
    if twin.shape[0] >= _CERTIFICATE_FIRST_DOFS and not _rigid_basis_and_zero_rows(twin, R, scale)[1]:
        second = _guarded_stage2(twin, R, scale, token)
        if second["status"] == "resolved":
            return {"decided_by": "stage2_certificate", **second, "stage1_application_budget": 0,
                    "certificate_first": True}
    first = _confirmed_stage1(twin, R, scale, token, budget)
    if first is not None:
        if second is None:
            return {**first, "decided_by": "stage1_lanczos"}
        if first["status"] == "resolved" and _contradicts(second, first):
            return {"decided_by": "stage2_certificate", **second, "stage1_application_budget": budget,
                    "certificate_first": True, "contradicted_search_eigenvalue": first["minimum_eigenvalue"]}
        return {**first, "decided_by": "stage1_lanczos", "certificate_outcome": _certificate_outcome(second)}
    if second is None:
        second = _guarded_stage2(twin, R, scale, token)
    if second["status"] == "resolved" or second.get("refusal") in _STAGE2_REFUSALS:
        return {"decided_by": "stage2_certificate", **second, "stage1_application_budget": budget}
    third = _confirmed_stage1(twin, R, scale, token, float("inf"))
    return {**third, "decided_by": "stage1_lanczos", "stage1_application_budget": budget,
            "stage2_unavailable": second.get("error") or f"stage 2 status {second['status']}"}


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

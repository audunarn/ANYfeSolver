"""Sparse linear algebra backends for FE analyses.

SciPy SuperLU is the universal fallback. ``AutoSparseSolverBackend`` can select
PyPardiso for sufficiently large systems, with matrix-class-aware mtypes,
pattern-slot symbolic reuse, bounded cache size, and general-matrix fallback.
All paths report backend, ordering, timings, reuse, and failure diagnostics
through the same factorization-handle API.

PARDISO notes (leases, D2): Interrupts (KeyboardInterrupt/SystemExit) during native cleanup and
concurrent cross-thread invalidation fail closed with typed errors; there is no
promise beyond the tested precedence
(tests/test_pardiso_lease_cleanup_precedence.py).  Known P3: when two cleanups
fail during GeneratorExit, a later cleanup interrupt can drop the earlier
cleanup failure from the exception chain.
"""

from __future__ import annotations

import ctypes
from functools import wraps
import importlib.util
import site
import sys
import time
import warnings
import weakref
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse import SparseEfficiencyWarning
from scipy.sparse.linalg import LinearOperator, splu

from .threading_policy import (
    current_solver_threads,
    _inherited_native_thread_policy,
    native_thread_scope,
)

_NUMERIC_OPERATION_LOCK = threading.Lock()
_NUMERIC_OPERATIONS = {
    "scipy_factorization_attempts": 0,
    "pardiso_factorization_attempts": 0,
    "pardiso_stale_rebuilds": 0,
    "pardiso_lease_conflicts": 0,
    "pardiso_lease_detachments": 0,
}


def backend_operation_counts() -> Dict[str, int]:
    """Process-wide monotonic counts of actual numerical backend operations.

    Differences across an isolated run include failed attempts and PARDISO
    phase 22 refreshes. These are operations, not cache misses; concurrent
    analyses are intentionally not attributed to an individual session.
    ``pardiso_stale_rebuilds`` is retained for comparability with earlier
    releases and stays 0: a stale PARDISO handle is never rebuilt (it raises
    :class:`PardisoStaleHandleError`).

    ``pardiso_lease_conflicts`` counts factorizations whose pattern slot was
    pinned by a :class:`FactorizationLease`: the newcomer took a fresh
    analysis (phase 12) in a new slot where an unleased run would have reused
    the pinned slot's analysis (phase 22).  While it stays 0, every
    factorization takes the same phase 12/22 path as without leases.
    ``pardiso_lease_detachments`` counts pinned slots that were evicted,
    released or refactorized while leased; they stay valid for their leases
    and are freed when the last lease ends.
    """
    with _NUMERIC_OPERATION_LOCK:
        return dict(_NUMERIC_OPERATIONS)


def _count_numeric_operation(name: str) -> None:
    with _NUMERIC_OPERATION_LOCK:
        _NUMERIC_OPERATIONS[name] += 1

try:
    _HAS_PYPARDISO = importlib.util.find_spec("pypardiso") is not None
except (ImportError, ModuleNotFoundError, ValueError):
    _HAS_PYPARDISO = False

_PYPARDISO_SOLVER_CLASS: Any = None
_PYPARDISO_PROCESS_LOCK = threading.RLock()


def _serialized_pypardiso_call(function):
    """Serialize access to process-global PyPardiso/MKL solver state."""

    @wraps(function)
    def serialized(*args, **kwargs):
        with _PYPARDISO_PROCESS_LOCK:
            return function(*args, **kwargs)

    return serialized


@_serialized_pypardiso_call
def _new_pypardiso_solver(*, mtype: int) -> Any:
    """Construct PyPardiso only after the backend has actually been selected."""

    global _PYPARDISO_SOLVER_CLASS
    if not _HAS_PYPARDISO:
        raise ImportError("pypardiso is not installed")
    if _PYPARDISO_SOLVER_CLASS is None:
        from pypardiso import PyPardisoSolver as solver_class

        _PYPARDISO_SOLVER_CLASS = solver_class
    return _PYPARDISO_SOLVER_CLASS(mtype=int(mtype))

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:
    def njit(*args, **kwargs):
        def wrapper(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return wrapper
    prange = range
    _HAS_NUMBA = False


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return int(default)
    try:
        parsed = int(value)
    except ValueError:
        return int(default)
    return parsed if parsed > 0 else int(default)


class MatrixClass(str, Enum):
    """Declared numerical class of a sparse matrix."""

    SPD = "spd"
    SYMMETRIC_SEMIDEFINITE = "symmetric_semidefinite"
    SYMMETRIC_INDEFINITE = "symmetric_indefinite"
    GENERAL = "general"


@dataclass
class FactorizationHandle:
    """Reusable sparse factorization and solve diagnostics."""

    matrix_shape: tuple[int, int]
    matrix_class: MatrixClass
    backend_name: str
    ordering: str
    signature: Optional[str]
    factorization_time: float
    factorization_count: int = 1
    solve_count: int = 0
    solve_time: float = 0.0
    status: str = "ok"
    failure_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    solver_threads: Optional[int] = field(default=None, repr=False)
    _solver: Any = field(default=None, repr=False)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        return solve(self, rhs)

    def solve_many(self, rhs_matrix: np.ndarray) -> np.ndarray:
        return solve_many(self, rhs_matrix)

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "matrix_class": self.matrix_class.value,
            "ordering": self.ordering,
            "signature": self.signature,
            "shape": list(self.matrix_shape),
            "status": self.status,
            "failure_reason": self.failure_reason,
            "factorization_time": self.factorization_time,
            "factorization_count": self.factorization_count,
            "solve_count": self.solve_count,
            "solve_time": self.solve_time,
            **self.metadata,
        }


# Rule A: factorization-level known-solution check ("forward-error probe").
# After every successful numerical factorization the backend solves A z for a
# fixed deterministic z and measures kfe = max|x - z| / max|z| with
# x = solve(A z).  A static backward error alone certifies huge wrong solutions
# of (rounding-)singular systems (it is tiny exactly when |x| is huge); the
# probe measures the factorization's own forward accuracy instead.  Measured
# 2026-11-25: ordinary maximum 2.8e-6 (stiff_1600 of the 40-model set), singular
# minimum 2.3e-2 (adversarial set of 573 singular solves, SuperLU and PARDISO
# mtypes 2/-2/11); the limit 1e-3 leaves ~360x margin above the ordinary
# maximum.  Cost: one matvec and one solve per factorization.
FORWARD_ERROR_PROBE_EXCEEDED = "FORWARD_ERROR_PROBE_EXCEEDED"
# The probe could not execute (its matvec or raw solve raised an ordinary
# Exception): the factorization is discarded and a failed handle returned, as
# for a failed numerical factorization (never an ``ok`` handle, in either mode).
FORWARD_ERROR_PROBE_FAILED = "FORWARD_ERROR_PROBE_FAILED"
_FORWARD_ERROR_PROBE_LIMIT = 1.0e-3
_FORWARD_ERROR_PROBE_SEED = 12345
_FORWARD_ERROR_PROBE_MODES = ("refuse", "report")
# Rule B: per-RHS refinement correction refine = max|solve(A y - b)| / max|y|
# in the factorized variables.  Measured 2026-11-25: ordinary maximum 3.4e-5
# (free-free nullspace route), 3.9e-6 elsewhere; singular inconsistent loads
# >= 0.13.
RELATIVE_FORWARD_ERROR_ESTIMATE_LIMIT = 1.0e-3
FORWARD_ERROR_ESTIMATE_EXCEEDED = "FORWARD_ERROR_ESTIMATE_EXCEEDED"


def _forward_error_probe_settings(
    options: Mapping[str, Any], n: int
) -> Tuple[str, Optional[np.ndarray]]:
    """Validated (mode, measured index array or None) from factorization options."""

    mode = _forward_error_probe_mode(options.get("forward_error_probe", "refuse"))
    mask = options.get("forward_error_probe_mask")
    if mask is None:
        return mode, None
    index = _forward_error_probe_index(mask)
    if index.dtype == bool:
        if index.shape != (int(n),):
            raise ValueError(
                f"forward_error_probe_mask boolean mask has shape {index.shape}, expected ({int(n)},)"
            )
        index = np.flatnonzero(index)
    elif index.size and (int(index.min()) < 0 or int(index.max()) >= int(n)):
        raise ValueError("forward_error_probe_mask index outside the matrix dimension")
    if int(n) > 0 and index.size == 0:
        raise ValueError("forward_error_probe_mask selects no entries")
    return mode, index


def _forward_error_probe_mode(raw: Any) -> str:
    """The built-in literal "refuse" or "report" (None means "refuse").

    A ``str`` subclass is accepted only when its underlying string value
    equals a literal (compared with ``str.__eq__``, so an overridden
    ``__eq__``/``__str__`` cannot alias the modes); the literal itself is
    returned, and that one value keys the cache and drives execution.
    """

    if raw is None:
        return "refuse"
    if isinstance(raw, str):
        for literal in _FORWARD_ERROR_PROBE_MODES:
            if str.__eq__(raw, literal) is True:
                return literal
    raise ValueError(
        f"forward_error_probe must be one of {_FORWARD_ERROR_PROBE_MODES}, got {raw!r}"
    )


def _forward_error_probe_index(mask: Any) -> np.ndarray:
    try:
        index = np.asarray(mask)
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(f"forward_error_probe_mask is not array-like: {exc}") from exc
    if index.ndim != 1:
        raise ValueError("forward_error_probe_mask must be one-dimensional")
    if index.dtype == bool:
        return index
    if index.size == 0:
        return np.zeros(0, dtype=np.int64)
    if not np.issubdtype(index.dtype, np.integer):
        raise ValueError("forward_error_probe_mask must be a boolean mask or an integer index array")
    return np.asarray(index, dtype=np.int64)


class _ForwardErrorProbeExecutionError(RuntimeError):
    """The known-solution probe could not execute (its matvec or solve raised).

    Distinct from a probe that completed with a bad (large or non-finite)
    value: an execution failure never publishes an ``ok`` handle, in either
    mode.  The original exception is the ``__cause__``.
    """


def _forward_error_probe_value(
    n: int,
    matvec: Any,
    raw_solve: Any,
    index: Optional[np.ndarray],
    solve_dtype: Any = np.float64,
) -> Optional[float]:
    """kfe = max|x - z| / max|z| over the measured entries; None if non-finite.

    ``solve_dtype`` is the dtype the raw solve accepts (a single-precision
    SuperLU factor takes ``float32``); the error is evaluated in double
    precision.  The probe either completes with a value (finite, or ``None``
    for a non-finite one) or fails to execute: any ordinary ``Exception``
    anywhere in the measurement (allocating ``z``, the matvec, the raw solve,
    the temporaries) and any malformed matvec or solve result (not a real
    floating-point ``ndarray`` of shape ``(n,)``) is an execution failure
    (:class:`_ForwardErrorProbeExecutionError`, never a value).  An interrupt
    propagates unchanged.
    """

    try:
        with np.errstate(all="ignore"):
            z = np.random.default_rng(_FORWARD_ERROR_PROBE_SEED).uniform(1.0, 2.0, int(n))
            rhs = _probe_vector(matvec(z), int(n), "matvec")
            solved = _probe_vector(
                raw_solve(rhs.astype(solve_dtype, copy=False)), int(n), "raw solve"
            )
            x = solved.astype(np.float64, copy=False)
            if index is not None:
                x, z = x[index], z[index]
            value = float(np.max(np.abs(x - z)) / np.max(np.abs(z)))
    except _ForwardErrorProbeExecutionError:
        raise
    except Exception as exc:
        raise _ForwardErrorProbeExecutionError(
            f"forward-error probe could not execute ({type(exc).__name__}: {exc})"
        ) from exc
    return value if np.isfinite(value) else None


def _probe_vector(result: Any, n: int, stage: str) -> np.ndarray:
    """``result`` if it is a real floating-point ndarray of shape (n,); else an execution failure."""

    if (
        not isinstance(result, np.ndarray)
        or isinstance(result, np.ma.MaskedArray)  # masked entries would escape np.max
        or result.dtype.kind != "f"
        or result.shape != (n,)
    ):
        shown = (
            f"{type(result).__name__} {getattr(result, 'dtype', None)} {getattr(result, 'shape', None)}"
        )
        raise _ForwardErrorProbeExecutionError(
            f"forward-error probe {stage} returned a malformed result "
            f"({shown}; expected a float ndarray of shape ({n},))"
        )
    return result


def _record_forward_error_probe(
    metadata: Dict[str, Any], value: Optional[float], mode: str, *, measured: int, skipped: bool = False
) -> bool:
    """Record the probe metadata; return whether the factorization is refused."""

    metadata["forward_error_probe"] = value
    metadata["forward_error_probe_limit"] = _FORWARD_ERROR_PROBE_LIMIT
    metadata["forward_error_probe_mode"] = mode
    metadata["forward_error_probe_measured_entries"] = int(measured)
    if skipped:
        metadata["forward_error_probe_disposition"] = "SKIPPED_EMPTY"
        return False
    exceeded = value is None or not value <= _FORWARD_ERROR_PROBE_LIMIT
    if not exceeded:
        metadata["forward_error_probe_disposition"] = "PASSED"
        return False
    metadata["forward_error_probe_disposition"] = (
        ("NONFINITE" if value is None else "EXCEEDED")
        + ("_REPORTED" if mode == "report" else "")
    )
    return mode == "refuse"


def _forward_error_probe_reason(value: Optional[float], backend: str, *, stage: str = "factorization") -> str:
    shown = "non-finite or failed" if value is None else f"{value:.3e}"
    return (
        f"{FORWARD_ERROR_PROBE_EXCEEDED}: {backend} {stage} known-solution check "
        f"max|x-z|/max|z| = {shown} exceeds {_FORWARD_ERROR_PROBE_LIMIT:.1e}; the "
        "factorization is refused (rounding-singular or numerically unresolved matrix)"
    )


def _forward_error_probe_failure_reason(exc: BaseException, backend: str) -> str:
    return (
        f"{FORWARD_ERROR_PROBE_FAILED}: {backend} factorization known-solution check "
        f"could not execute ({exc}); the factorization is discarded"
    )


def _run_forward_error_probe(
    metadata: Dict[str, Any],
    options: Mapping[str, Any],
    n: int,
    matvec: Any,
    raw_solve: Any,
    solve_dtype: Any = np.float64,
) -> bool:
    """Validate options, run and record the probe; return whether it refuses.

    Raises :class:`_ForwardErrorProbeExecutionError` (after recording the
    ``EXECUTION_FAILED`` disposition) when the probe could not execute.
    """

    # The settings were validated before the factorization; preparing them
    # again here can only fail by resource exhaustion (or a concurrently
    # mutated mapping), which is an execution failure, never a raw error.
    try:
        mode, index = _forward_error_probe_settings(options, n)
    except Exception as exc:
        metadata["forward_error_probe"] = None
        metadata["forward_error_probe_limit"] = _FORWARD_ERROR_PROBE_LIMIT
        metadata["forward_error_probe_disposition"] = "EXECUTION_FAILED"
        raise _ForwardErrorProbeExecutionError(
            f"forward-error probe settings could not be prepared ({type(exc).__name__}: {exc})"
        ) from exc
    if int(n) == 0:
        return _record_forward_error_probe(metadata, None, mode, measured=0, skipped=True)
    started = time.perf_counter()
    try:
        try:
            value = _forward_error_probe_value(n, matvec, raw_solve, index, solve_dtype)
            metadata["forward_error_probe_seconds"] = time.perf_counter() - started
            measured = int(n) if index is None else int(index.size)
            return _record_forward_error_probe(metadata, value, mode, measured=measured)
        except _ForwardErrorProbeExecutionError:
            raise
        except Exception as exc:
            raise _ForwardErrorProbeExecutionError(
                f"forward-error probe could not execute ({type(exc).__name__}: {exc})"
            ) from exc
    except _ForwardErrorProbeExecutionError:
        metadata["forward_error_probe"] = None
        metadata["forward_error_probe_limit"] = _FORWARD_ERROR_PROBE_LIMIT
        metadata["forward_error_probe_mode"] = mode
        metadata["forward_error_probe_disposition"] = "EXECUTION_FAILED"
        metadata["forward_error_probe_seconds"] = time.perf_counter() - started
        metadata.pop("forward_error_probe_measured_entries", None)
        raise


def _superlu_solve_dtype(csc: sparse.csc_matrix) -> Any:
    """The dtype SuperLU's raw solve takes for a factor of ``csc``.

    ``splu`` keeps single precision (an integer matrix is promoted as by
    ``asfptype``: small integers to ``float32``, others to ``float64``).
    """

    dtype = np.result_type(csc.dtype, np.float32)
    return dtype if dtype in (np.float32, np.float64) else np.float64


def _probe_matvec(csr: sparse.csr_matrix, prepared: sparse.csr_matrix, mtype: int) -> Any:
    """A z for exactly the operator PARDISO factorized.

    mtype 11 factorizes ``prepared`` (``csr`` itself, or for a symmetric
    class stored upper-only or partly lower its mirrored operator, F2).
    Symmetric mtypes 2/-2 factorize the symmetric operator of the prepared
    upper triangle (whatever :func:`_pardiso_prepared_matrix` passed to
    MKL), for every storage layout of the input: full, upper or partly
    lower.  MKL ignores any stored lower entry, so the probe ignores it
    too.  (On full-storage matrices that are symmetric only to rounding the
    probe value can move at rounding level; it is metadata, not a result.)
    """

    if int(mtype) == 11:
        return lambda z: prepared @ z
    return _symmetric_upper_matvec(prepared)


def _symmetric_upper_matvec(upper: sparse.csr_matrix) -> Any:
    """A z for a symmetric matrix stored as its upper triangle.

    (U + strict(U)^T) z: the diagonal is counted once, so no intermediate
    ``2 * diag`` term can overflow where the operator itself is finite.
    """

    strict_lower = sparse.triu(upper, k=1, format="csr").T.tocsr()

    def matvec(z: np.ndarray) -> np.ndarray:
        return upper @ z + strict_lower @ z

    return matvec


class SparseSolverBackend:
    """SciPy/SuperLU sparse backend with a stable FE-facing interface."""

    name = "scipy_superlu"

    def factorize(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass,
        *,
        signature: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> FactorizationHandle:
        options = dict(options or {})
        ordering = str(options.get("ordering", "COLAMD"))
        # Invalid probe options are a caller error, raised before factorizing.
        _forward_error_probe_settings(options, int(matrix.shape[0]))
        start = time.time()
        try:
            csc = sparse.csc_matrix(matrix)
            _count_numeric_operation("scipy_factorization_attempts")
            solver = splu(csc, permc_spec=ordering)
        except Exception as exc:
            return FactorizationHandle(
                matrix_shape=tuple(int(v) for v in matrix.shape),
                matrix_class=matrix_class,
                backend_name=self.name,
                ordering=ordering,
                signature=signature,
                factorization_time=time.time() - start,
                status="failed",
                failure_reason=str(exc),
            )
        factorization_time = time.time() - start
        probe: Dict[str, Any] = {}
        try:
            refused = _run_forward_error_probe(
                probe, options, int(csc.shape[0]), lambda z: csc @ z, solver.solve,
                _superlu_solve_dtype(csc),
            )
        except _ForwardErrorProbeExecutionError as exc:
            # As a failed splu: a typed failed handle, never an ok one.
            del solver
            failed = FactorizationHandle(
                matrix_shape=tuple(int(v) for v in matrix.shape),
                matrix_class=matrix_class,
                backend_name=self.name,
                ordering=ordering,
                signature=signature,
                factorization_time=factorization_time,
                status="failed",
                failure_reason=_forward_error_probe_failure_reason(exc, self.name),
                metadata=probe,
            )
            failed.metadata["failure_kind"] = FORWARD_ERROR_PROBE_FAILED
            return failed
        if refused:
            del solver
            failed = FactorizationHandle(
                matrix_shape=tuple(int(v) for v in matrix.shape),
                matrix_class=matrix_class,
                backend_name=self.name,
                ordering=ordering,
                signature=signature,
                factorization_time=factorization_time,
                status="failed",
                failure_reason=_forward_error_probe_reason(probe["forward_error_probe"], self.name),
                metadata=probe,
            )
            failed.metadata["failure_kind"] = FORWARD_ERROR_PROBE_EXCEEDED
            return failed
        return FactorizationHandle(
            matrix_shape=tuple(int(v) for v in matrix.shape),
            matrix_class=matrix_class,
            backend_name=self.name,
            ordering=ordering,
            signature=signature,
            factorization_time=factorization_time,
            metadata={
                **probe,
                "matrix_nnz": int(csc.nnz),
                "factor_nnz": int(solver.L.nnz + solver.U.nnz),
                "factor_fill_ratio": float(
                    (solver.L.nnz + solver.U.nnz) / max(int(csc.nnz), 1)
                ),
                "factor_storage_bytes": int(
                    solver.L.data.nbytes
                    + solver.L.indices.nbytes
                    + solver.L.indptr.nbytes
                    + solver.U.data.nbytes
                    + solver.U.indices.nbytes
                    + solver.U.indptr.nbytes
                ),
                "matrix_storage_bytes": int(
                    csc.data.nbytes + csc.indices.nbytes + csc.indptr.nbytes
                ),
            },
            _solver=solver,
        )


_MKL_RT_ENV_READY = False


def _ensure_mkl_rt_env() -> None:
    """Locate mkl_rt once before importing PyPardiso.

    Windows MKL wheels normally place the runtime directly in
    ``<python>/Library/bin``.  Probe a small set of standard locations
    non-recursively; pypardiso's recursive fallback can otherwise dominate
    first-use time.
    """

    global _MKL_RT_ENV_READY
    if _MKL_RT_ENV_READY or not _HAS_PYPARDISO:
        return
    if os.environ.get("PYPARDISO_MKL_RT"):
        _MKL_RT_ENV_READY = True
        return
    from ctypes.util import find_library

    path = find_library("mkl_rt") or find_library("mkl_rt.1")
    if path is None:
        prefixes = [
            os.environ.get("CONDA_PREFIX"), sys.prefix,
            sys.base_prefix, sys.base_exec_prefix, site.USER_BASE,
        ]
        directories: List[Path] = []
        seen_prefixes = set()
        for prefix in prefixes:
            if not prefix:
                continue
            normalized = os.path.normcase(os.path.abspath(str(prefix)))
            if normalized in seen_prefixes:
                continue
            seen_prefixes.add(normalized)
            base = Path(prefix)
            directories.extend((base / "Library" / "bin", base / "DLLs", base / "lib"))
        candidates: List[Path] = []
        for directory in directories:
            try:
                candidates.extend(directory.glob("mkl_rt*"))
            except OSError:
                continue
        unique_candidates = {
            os.path.normcase(os.path.abspath(str(candidate)))
            for candidate in candidates
        }
        for candidate_text in sorted(unique_candidates, key=len):
            try:
                ctypes.CDLL(candidate_text)
            except OSError:
                continue
            path = candidate_text
            break
    if path:
        os.environ["PYPARDISO_MKL_RT"] = path
    _MKL_RT_ENV_READY = True


def _pardiso_mtype_candidates(matrix_class: MatrixClass) -> Tuple[int, ...]:
    """PARDISO mtypes to try for a declared matrix class, best first.

    Symmetric classes factorize the upper triangle (mtype 2 Cholesky for SPD,
    mtype -2 Bunch-Kaufman otherwise) with the general real path (mtype 11) as
    the final fallback.
    """

    if matrix_class == MatrixClass.SPD:
        return (2, -2, 11)
    if matrix_class in (MatrixClass.SYMMETRIC_SEMIDEFINITE, MatrixClass.SYMMETRIC_INDEFINITE):
        return (-2, 11)
    return (11,)


def _owned_plain_csr(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    """Return an owned, exact-type CSR snapshot whose arrays are plain ndarrays.

    PARDISO reads ``data``/``indices``/``indptr`` as raw C-contiguous memory,
    and every check on the way there (dtype, empty rows, pattern equality)
    reads Python attributes.  A scipy copy goes through
    the caller's ``copy()`` and can keep caller-chosen ndarray subclasses or
    strided views; rebuilding from base-class C-contiguous arrays makes the
    checks see the memory MKL will read (F6).  float64 data is copied
    unchanged; any other dtype is kept so the float64 check still refuses it.
    """

    # An exact csr_matrix is read directly, so its arrays are copied once (by
    # the rebuild below); other input is first converted by scipy.
    csr = matrix if type(matrix) is sparse.csr_matrix else sparse.csr_matrix(matrix, copy=True)
    data = np.array(np.asarray(csr.data), copy=True, order="C")
    indices = np.array(np.asarray(csr.indices), copy=True, order="C")
    indptr = np.array(np.asarray(csr.indptr), copy=True, order="C")
    plain = sparse.csr_matrix((data, indices, indptr), shape=tuple(int(v) for v in csr.shape), copy=False)
    if type(plain) is not sparse.csr_matrix or not all(
        type(array) is np.ndarray and array.flags.c_contiguous
        for array in (plain.data, plain.indices, plain.indptr)
    ):
        raise TypeError("PARDISO input could not be snapshotted as a plain CSR matrix")
    _check_pardiso_csr_structure(plain)
    # PARDISO requires strictly increasing columns within a row.  Duplicate
    # entries are summed (scipy's convention, as SuperLU sees them); a
    # canonical matrix (sorted, no duplicates) is left exactly as it is.
    plain.sum_duplicates()
    return plain


# MKL PARDISO reads signed 32-bit one-based indices (pypardiso narrows with
# ``astype(np.int32) + 1``), so every index, row pointer and size must fit.
_PARDISO_INDEX_LIMIT = int(np.iinfo(np.int32).max) - 1


def _check_pardiso_csr_structure(csr: sparse.csr_matrix) -> None:
    """Refuse a CSR whose arrays MKL would read differently from the checks (F6).

    Validates what scipy's O(1) constructor check does not: row pointers
    in range and non-decreasing, column indices in range, and every index,
    pointer and size representable as a one-based int32.  Values are never
    changed; an ordinary matrix passes untouched.
    """

    rows, cols = (int(v) for v in csr.shape)
    indptr, indices, data = csr.indptr, csr.indices, csr.data
    if indptr.dtype.kind != "i" or indices.dtype.kind != "i":
        raise TypeError("PARDISO requires integer CSR index arrays")
    if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1:
        raise ValueError("PARDISO requires one-dimensional CSR arrays")
    nnz = int(indices.size)
    if max(rows, cols, nnz) > _PARDISO_INDEX_LIMIT:
        raise ValueError("PARDISO requires sizes and indices representable as one-based int32")
    if indptr.size != rows + 1 or data.size != nnz:
        raise ValueError("CSR array sizes are inconsistent")
    if int(indptr[0]) != 0 or int(indptr[-1]) != nnz:
        raise ValueError("CSR row pointers must start at 0 and end at nnz")
    if rows == 0 or cols == 0:
        raise ValueError("PARDISO requires a non-empty matrix")
    # compared, not subtracted: a difference of extreme pointers can wrap
    if bool(np.any(indptr[1:] < indptr[:-1])):
        raise ValueError("CSR row pointers must be non-decreasing")
    if nnz and (int(indices.min()) < 0 or int(indices.max()) >= cols):
        raise ValueError("CSR column indices are out of range")


def _pardiso_rhs(rhs: np.ndarray, rows: int) -> np.ndarray:
    """Admit a right-hand side for phase 33: rank 1 or 2, ``rows`` long.

    pypardiso takes ``nrhs`` from the second axis and checks only the first,
    so a higher rank could declare more right-hand sides than the buffer holds.
    """

    if rhs.ndim not in (1, 2) or rhs.shape[0] != rows:
        raise ValueError(f"PARDISO right-hand side must be ({rows},) or ({rows}, k), got {rhs.shape}")
    if rhs.ndim == 2 and rhs.shape[1] > _PARDISO_INDEX_LIMIT:
        raise ValueError("PARDISO right-hand side count is not representable as int32")
    return rhs


def _pardiso_prepared_matrix(csr: sparse.csr_matrix, mtype: int) -> sparse.csr_matrix:
    """Return the CSR matrix PARDISO should factorize for the given mtype.

    Symmetric mtypes take the upper triangle only; MKL additionally requires
    every diagonal entry to be structurally present, so missing diagonals are
    inserted as explicit zeros.
    """

    if mtype == 11:
        # The mirrored operator (F2) is larger than the checked snapshot.
        if int(csr.nnz) > _PARDISO_INDEX_LIMIT:
            raise ValueError("PARDISO requires sizes and indices representable as one-based int32")
        return csr
    upper = sparse.triu(csr, format="csr")
    diagonal = upper.diagonal()
    if np.any(diagonal == 0.0):
        # Count the structurally missing diagonals in wide arithmetic before
        # setdiag inserts them: scipy could overflow int32 row pointers.
        rows = int(upper.shape[0])
        row_of_entry = np.repeat(np.arange(rows, dtype=np.int64), np.diff(upper.indptr).astype(np.int64))
        stored = int(np.count_nonzero(np.asarray(upper.indices, dtype=np.int64) == row_of_entry))
        if int(upper.nnz) + (min(upper.shape) - stored) > _PARDISO_INDEX_LIMIT:
            raise ValueError("PARDISO requires sizes and indices representable as one-based int32")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SparseEfficiencyWarning)
            upper.setdiag(diagonal)
        upper = sparse.csr_matrix(upper)
    upper.sort_indices()
    if int(upper.nnz) > _PARDISO_INDEX_LIMIT:
        raise ValueError("PARDISO requires sizes and indices representable as one-based int32")
    return upper


def _free_mkl_solver(solver: Any) -> Optional[BaseException]:
    """Run PARDISO phase -1 once; return the raised exception, or ``None`` if freed."""

    with _PYPARDISO_PROCESS_LOCK:
        try:
            solver.free_memory(everything=True)
        except BaseException as exc:  # reported to the caller, never swallowed silently
            return exc
    return None


@_serialized_pypardiso_call
def _release_mkl_solver(solver: Any) -> None:
    """Release MKL's internal factorization memory (PARDISO phase -1)."""
    _free_mkl_solver(solver)


class _MklSolverOwner:
    """Sole owner of one MKL PARDISO instance's native memory.

    Created right after the instance, before any numerical phase.  Its
    finalizer runs phase -1 exactly once: on the first explicit
    :meth:`release` or, for an owner dropped without release, at garbage
    collection, so native memory can be delayed but never leaked.  The
    release is reported as done only if ``free_memory`` returned normally.
    """

    __slots__ = ("solver", "_finalizer", "__weakref__")

    def __init__(self, solver: Any) -> None:
        self.solver = solver
        finalizer = weakref.finalize(self, _free_mkl_solver, solver)
        finalizer.atexit = False
        self._finalizer = finalizer

    @property
    def alive(self) -> bool:
        return self._finalizer.alive

    def release(self) -> Tuple[bool, Optional[BaseException]]:
        """Free the instance once; return ``(ran_now, error_from_free_memory)``."""

        with _PYPARDISO_PROCESS_LOCK:
            if not self._finalizer.alive:
                return False, None
            return True, self._finalizer()


def _new_mkl_owner(mtype: int) -> _MklSolverOwner:
    solver = _new_pypardiso_solver(mtype=int(mtype))
    try:
        return _MklSolverOwner(solver)
    except BaseException:
        _free_mkl_solver(solver)
        raise


def _release_note(error: Optional[BaseException], ran: bool = True) -> str:
    if error is None:
        return "its native memory was released (phase -1)" if ran else "its native memory was already released"
    return f"releasing its native memory failed ({type(error).__name__}: {error})"


def _add_note(exc: BaseException, note: str) -> None:
    try:
        exc.add_note(note)
    except Exception:
        pass


def _raise_interrupt(
    error: Optional[BaseException],
    context: str,
    primary: Optional[BaseException] = None,
) -> None:
    """Re-raise a non-``Exception`` cleanup error (an interrupt); never swallow it.

    ``Exception`` failures of ``free_memory`` are tolerated as before (the
    instance is never used again).  ``primary`` is the exception the caller
    is propagating, passed explicitly; it is never inferred from
    ``sys.exc_info()``, which inside an unrelated ``except`` block names an
    exception that is already handled.  An interrupt never replaces a
    propagating interrupt (it is attached to it as a note), but it does
    replace an ordinary ``Exception``, which a caller may catch and recover
    from (the interrupt is chained to it as ``__context__``).
    """

    if error is None or isinstance(error, Exception):
        return
    if _cleanup_outcome(primary, error, context) is error:
        raise error


def _cleanup_outcome(
    primary: Optional[BaseException],
    error: Optional[BaseException],
    context: str,
) -> Optional[BaseException]:
    """The one cleanup precedence rule: which exception propagates.

    ``primary`` is the exception actually propagating (``None`` on a normal
    exit) and ``error`` the one a cleanup raised.  A cleanup interrupt (a
    non-``Exception``) never replaces a propagating interrupt (it is noted
    on it) but replaces a propagating ordinary ``Exception`` (chained as
    ``__context__``), which a caller could otherwise catch and recover from.
    A cleanup ``Exception`` never replaces a propagating exception (it is
    noted on it).  With nothing propagating, the cleanup error propagates;
    ``GeneratorExit`` (an ordinary ``close()`` request, not a failure) counts
    as nothing propagating, so the cleanup error replaces it (chained).
    """

    if error is None or error is primary:
        return primary
    if primary is None or isinstance(primary, GeneratorExit):
        if primary is not None and error.__context__ is None:
            error.__context__ = primary
        return error
    if isinstance(error, Exception) or not isinstance(primary, Exception):
        _add_note(primary, f"{context} raised {type(error).__name__}: {error}")
        return primary
    if error.__context__ is None:
        error.__context__ = primary
    return error


def close_propagating(
    close: Callable[[], Any],
    primary: Optional[BaseException],
    context: str = "cleanup",
) -> None:
    """Run ``close()`` while ``primary`` propagates (``None``: normal exit).

    Applies :func:`_cleanup_outcome`: raises the cleanup error only when it
    must replace ``primary`` (or nothing propagates); otherwise it is noted
    on ``primary`` and the caller's propagation continues.
    """

    try:
        close()
    except BaseException as error:
        if _cleanup_outcome(primary, error, context) is error:
            raise


class CleanupScope:
    """``with`` scope that ends leases and closes holders at its exit.

    Every cleanup registered with :meth:`push` (an object with ``__exit__``),
    :meth:`callback` or held with :meth:`hold` runs at the scope's exit,
    last registered first, and receives as its primary the exception
    actually propagating - the body's, or one a previous cleanup raised -
    and ``None`` on a normal exit, independent of any surrounding ``except``
    block.  Errors are combined by :func:`_cleanup_outcome`, the rule of
    :meth:`FactorizationLease.__exit__`.  :meth:`hold` keeps at most one
    replaceable lease (a cached factorization); :meth:`release` ends it on
    the normal path, where nothing propagates.  Exit return values are
    ignored: a scope never suppresses an exception.

    Interrupts (KeyboardInterrupt/SystemExit) during native cleanup and
    concurrent cross-thread invalidation fail closed with typed errors; there is no
    promise beyond the tested precedence
    (tests/test_pardiso_lease_cleanup_precedence.py).  Known P3: when two cleanups
    fail during GeneratorExit, a later cleanup interrupt can drop the earlier
    cleanup failure from the exception chain.
    """

    __slots__ = ("_exits", "_held")

    def __init__(self) -> None:
        self._exits: List[Tuple[Callable[..., Any], str]] = []
        self._held: Optional["FactorizationLease"] = None

    @property
    def held(self) -> Optional["FactorizationLease"]:
        return self._held

    def hold(self, lease: "FactorizationLease") -> "FactorizationLease":
        """Hold ``lease`` in place of the previous one (which ends first)."""

        self.release()
        self._held = lease
        return lease

    def release(self) -> None:
        """End the held lease on the normal path (idempotent)."""

        lease, self._held = self._held, None
        if lease is not None:
            lease.close()

    def push(self, resource: Any, context: str = "closing a resource") -> Any:
        self._exits.append((resource.__exit__, context))
        return resource

    def callback(self, function: Callable[[], Any], context: str = "cleanup") -> None:
        self._exits.append((lambda _t, _e, _tb: function(), context))

    def __enter__(self) -> "CleanupScope":
        return self

    def __exit__(self, _exc_type, exc, _traceback) -> None:
        exits = self._exits[::-1]
        self._exits = []
        held, self._held = self._held, None
        if held is not None:
            exits.insert(0, (held.__exit__, "ending a factorization lease"))
        current = exc
        for exit_function, context in exits:
            try:
                exit_function(
                    None if current is None else type(current),
                    current,
                    None if current is None else current.__traceback__,
                )
            except BaseException as error:
                current = _cleanup_outcome(current, error, context)
        if current is not exc:
            raise current


PARDISO_PERTURBED_PIVOTS = "perturbed_pivots"
# Metadata value for mtypes whose iparm[13] is not a documented pivot count.
# Intel oneMKL documents output iparm(14) (perturbed pivots) for the symmetric
# indefinite (-2) and general (11) paths only; for mtype 2 (Cholesky) a read
# value is never reported as a measured count.  A positive read value is still
# refused (fail closed).
PARDISO_PIVOT_COUNT_UNSUPPORTED = "unsupported"
_PARDISO_PIVOT_COUNT_DOCUMENTED_MTYPES = frozenset({-2, 11})


def _reported_pivot_count(mtype: int, count: Optional[int]) -> Any:
    if int(mtype) in _PARDISO_PIVOT_COUNT_DOCUMENTED_MTYPES:
        return count
    return PARDISO_PIVOT_COUNT_UNSUPPORTED


class PardisoPerturbedPivotError(RuntimeError):
    """A PARDISO numerical factorization perturbed (near-)zero pivots.

    MKL PARDISO does not fail on a (near-)singular pivot for the symmetric
    indefinite and general mtypes: it replaces the pivot by a small value and
    reports the count in output ``iparm(14)`` (0-based ``iparm[13]``).  The
    resulting factorization belongs to a different matrix, so it is refused.
    ``count`` is ``None`` when the count could not be read (also refused).
    ``mtype`` (when known) selects the wording: for an mtype whose
    ``iparm[13]`` is not a documented pivot count (mtype 2) a positive raw
    value is reported as such, never as a number of perturbed pivots.
    """

    def __init__(
        self,
        count: Optional[int],
        *,
        phase: int,
        detail: str = "",
        mtype: Optional[int] = None,
    ) -> None:
        self.count = count
        self.phase = int(phase)
        self.detail = str(detail)
        self.mtype = None if mtype is None else int(mtype)
        if count is None:
            body = f"perturbed-pivot count iparm[13] is unreadable ({detail})"
        elif self.mtype is not None and self.mtype not in _PARDISO_PIVOT_COUNT_DOCUMENTED_MTYPES:
            body = (
                f"(mtype {self.mtype}) returned raw iparm[13]={int(count)}, which is not "
                f"a documented perturbed-pivot count for mtype {self.mtype}; refused "
                "fail closed"
            )
        else:
            body = f"perturbed {int(count)} pivot(s) (iparm[13])"
        super().__init__(f"{PARDISO_PERTURBED_PIVOTS}: PARDISO phase {int(phase)} {body}")

    def for_mtype(self, mtype: int) -> "PardisoPerturbedPivotError":
        """The same rejection, worded for ``mtype`` (chained to this one)."""

        error = PardisoPerturbedPivotError(
            self.count, phase=self.phase, detail=self.detail, mtype=mtype
        )
        error.__cause__ = self
        return error


PARDISO_STALE_HANDLE = "pardiso_stale_handle"


class PardisoStaleHandleError(RuntimeError):
    """A PARDISO handle whose factorization no longer exists was solved.

    PARDISO handles are bound to a retained pattern slot of their backend.
    The slot holds the factorization of the *most recent* matrix with that
    sparsity pattern: once it is refactorized by another matrix, evicted from
    the backend's LRU, released (``release_pattern_slots``) or retired after
    an interrupted factorization, every handle created earlier is stale.  A
    stale handle is never rebuilt: each solve (sequential or concurrent)
    raises this error with the same message, without any native call and
    without returning a solution.  Factorize again to continue;
    :class:`FactorizationCache` treats a stale cached handle as a miss.
    Holders that solve one factorization across other work pin it with a
    :class:`FactorizationLease` (:func:`leased_factorization`,
    :func:`lease_handle`), which keeps it from ever becoming stale.
    """

    MESSAGE = (
        f"{PARDISO_STALE_HANDLE}: the PARDISO factorization behind this handle no "
        "longer exists (its pattern slot was refactorized by another matrix, evicted, "
        "released or retired after an interrupted factorization); stale handles are "
        "never rebuilt - factorize the matrix again (FactorizationCache treats a "
        "stale handle as a miss)"
    )

    def __init__(self) -> None:
        super().__init__(self.MESSAGE)


def _pardiso_perturbed_pivot_count(solver: Any) -> Tuple[Optional[int], str]:
    try:
        iparm = np.asarray(solver.iparm)
        if iparm.ndim != 1 or iparm.size < 14:
            return None, f"iparm has shape {iparm.shape}"
        count = int(iparm[13])
    except Exception as exc:  # fail closed: no readable count is no accepted factor
        return None, f"{type(exc).__name__}: {exc}"
    if count < 0:
        return None, f"negative count {count}"
    return count, ""


@_serialized_pypardiso_call
def _pardiso_numeric_factorize(
    solver: Any,
    prepared: sparse.csr_matrix,
    phase: int,
    *,
    mtype: Optional[int] = None,
    retire: Optional[Callable[[], None]] = None,
    owner: Optional["_MklSolverOwner"] = None,
) -> int:
    """Run one PARDISO numerical factorization phase; the only such native call.

    Every PARDISO numerical factorization (fresh phase 12, reused-pattern
    phase 22 and the phase 12 re-analysis retry) goes through this function,
    so ``iparm[13]`` is read for the factorization just performed and a
    perturbed or unreadable report raises :class:`PardisoPerturbedPivotError`
    worded for ``mtype``.  Callers must never retry that error into an
    accepted factorization.

    Interrupt safety: on a ``BaseException`` that is not an ``Exception``
    (``KeyboardInterrupt``, ``SystemExit``, ...) raised by the native call,
    ``retire`` (the owning slot's retirement, if any) runs first so that the
    slot can never be reused, then the pivot report is read, the solver's
    native memory is released (phase -1) and the original exception is
    re-raised unchanged (with a note recording the report).  A fresh
    factorization passes no ``retire``: its solver is released here, so no
    native memory leaks.  ``owner`` (the instance's :class:`_MklSolverOwner`)
    makes that release the single phase -1 of the instance.  Each cleanup
    step runs even if an earlier one raises; nested cleanup errors and a
    failed ``free_memory`` are attached as notes and never replace the
    original exception (the note says "released" only when phase -1
    returned normally).  The same cleanup covers an interrupt raised while
    the report is read after a completed native call.
    """

    solver.set_phase(int(phase))
    _count_numeric_operation("pardiso_factorization_attempts")
    try:
        try:
            solver._call_pardiso(prepared, np.zeros((prepared.shape[0], 1)))
        except Exception as exc:
            # A native error does not hide a perturbation report: a positive or
            # unreadable count after a raised call is a perturbation failure (no
            # retry, no mtype advance).  Only a verified zero count lets the
            # original error propagate, so that a caller may retry or advance.
            count, detail = _pardiso_perturbed_pivot_count(solver)
            if count is None or count > 0:
                raise PardisoPerturbedPivotError(
                    count,
                    phase=int(phase),
                    detail=f"{detail}; after native error {type(exc).__name__}: {exc}",
                    mtype=mtype,
                ) from exc
            raise
        count, detail = _pardiso_perturbed_pivot_count(solver)
    except Exception:
        raise
    except BaseException as exc:
        notes: List[str] = []
        if retire is not None:
            try:
                retire()
            except BaseException as nested:
                notes.append(f"retiring the slot raised {type(nested).__name__}: {nested}")
        try:
            count, detail = _pardiso_perturbed_pivot_count(solver)
        except BaseException as nested:
            count, detail = None, f"reading it raised {type(nested).__name__}: {nested}"
        if owner is not None:
            ran, error = owner.release()
        else:
            ran, error = True, _free_mkl_solver(solver)
        report = f"iparm[13]={count}" if count is not None else f"iparm[13] unreadable ({detail})"
        _add_note(
            exc,
            f"PARDISO phase {int(phase)} interrupted by {type(exc).__name__}: "
            f"{report}; {_release_note(error, ran)} and its pattern slot retired",
        )
        for note in notes:
            _add_note(exc, note)
        raise
    if count is None or count > 0:
        raise PardisoPerturbedPivotError(count, phase=int(phase), detail=detail, mtype=mtype)
    return count


@_serialized_pypardiso_call
def _pardiso_full_factorize(
    solver: Any,
    prepared: sparse.csr_matrix,
    *,
    mtype: Optional[int] = None,
    retire: Optional[Callable[[], None]] = None,
    owner: Optional["_MklSolverOwner"] = None,
) -> int:
    solver._check_A(prepared)
    return _pardiso_numeric_factorize(solver, prepared, 12, mtype=mtype, retire=retire, owner=owner)


class _PardisoPatternSlot:
    """One retained PARDISO instance per sparsity pattern for analysis reuse.

    ``generation`` changes whenever the slot's factorization is replaced or
    dropped; handles bound to an older generation are stale.  ``bound``
    holds the live handle wrappers of the current generation so that an
    invalidation reports their stale status immediately.

    ``leases`` counts the live :class:`FactorizationLease` objects pinning the
    slot's factorization.  A pinned slot is never refactorized; where an
    unpinned slot would be refactorized, evicted or released, a pinned slot
    is ``detached`` instead (removed from its backend's LRU, never matched
    again) and released when its last lease ends.  The native instance is
    owned by ``owner`` (:class:`_MklSolverOwner`).
    """

    __slots__ = (
        "owner", "mtype", "shape", "indptr", "indices", "generation", "bound",
        "leases", "detached", "detach_cause", "__weakref__",
    )

    def __init__(self, solver: Any, mtype: int, prepared: sparse.csr_matrix):
        self.owner: Optional[_MklSolverOwner] = (
            solver if isinstance(solver, _MklSolverOwner) else _MklSolverOwner(solver)
        )
        self.mtype = int(mtype)
        self.shape = tuple(int(v) for v in prepared.shape)
        self.indptr = prepared.indptr.copy()
        self.indices = prepared.indices.copy()
        self.generation = 0
        self.bound: "weakref.WeakSet[_PardisoFactorization]" = weakref.WeakSet()
        self.leases = 0
        self.detached = False
        self.detach_cause: Optional[str] = None

    @property
    def solver(self) -> Any:
        owner = self.owner
        return None if owner is None else owner.solver

    @_serialized_pypardiso_call
    def matches(self, prepared: sparse.csr_matrix, mtype: int) -> bool:
        # The phase-22 reuse skips pypardiso's ``_check_A`` (its only float64
        # check) and hands ``prepared.data`` to MKL as ``double*``; slots are
        # only ever created from checked float64 data, so any other dtype
        # never matches and takes the checked fresh route (F6).
        return (
            self.solver is not None
            and prepared.dtype == np.float64
            and self.mtype == int(mtype)
            and self.shape == tuple(int(v) for v in prepared.shape)
            and self.indptr.size == prepared.indptr.size
            and self.indices.size == prepared.indices.size
            and np.array_equal(self.indptr, prepared.indptr)
            and np.array_equal(self.indices, prepared.indices)
        )

    @_serialized_pypardiso_call
    def invalidate(self, cause: str) -> None:
        """Make every handle bound to the current factorization stale."""

        self.generation += 1
        bound, self.bound = list(self.bound), weakref.WeakSet()
        for wrapper in bound:
            wrapper._mark_stale(cause)

    @_serialized_pypardiso_call
    def retire(self, cause: str) -> None:
        """Invalidate and drop the solver without a native call (its owner releases it)."""

        self.owner = None
        self.invalidate(cause)

    @_serialized_pypardiso_call
    def release(self, cause: str = "released") -> Optional[BaseException]:
        """Invalidate and free the instance once; return a ``free_memory`` error."""

        owner, self.owner = self.owner, None
        self.invalidate(cause)
        if owner is None:
            return None
        return owner.release()[1]


def _end_slot_lease(slot: _PardisoPatternSlot) -> Optional[BaseException]:
    """One lease of ``slot`` ended (explicit close or finalizer); never raises."""

    with _PYPARDISO_PROCESS_LOCK:
        slot.leases = max(int(slot.leases) - 1, 0)
        if slot.leases == 0 and slot.detached and slot.owner is not None:
            return slot.release(slot.detach_cause or "released")
    return None


class FactorizationLease:
    """Explicit, program-ordered pin of one factorization (context manager).

    While a lease is open, the PARDISO pattern slot behind ``handle`` is
    never refactorized, evicted or released: its handle stays valid and
    solves exactly as before.  A newcomer with the same pattern gets a new
    slot (counted in ``pardiso_lease_conflicts``); eviction and
    ``release_pattern_slots`` detach the pinned slot, which is freed when its
    last lease ends.  Closing is explicit (``close`` / ``with``); a lease
    dropped without closing is ended by its finalizer.  SuperLU handles and
    failed or refused handles are never pinned (``pinned`` is False): the
    lease then only carries the handle, whose status the caller checks as
    before.  ``operator`` is set by :func:`leased_inverse_operator`.

    Interrupts (KeyboardInterrupt/SystemExit) during native cleanup and
    concurrent cross-thread invalidation fail closed with typed errors; there is no
    promise beyond the tested precedence
    (tests/test_pardiso_lease_cleanup_precedence.py).  Known P3: when two cleanups
    fail during GeneratorExit, a later cleanup interrupt can drop the earlier
    cleanup failure from the exception chain.
    """

    __slots__ = ("handle", "operator", "_finalizer", "__weakref__")

    def __init__(self, handle: Any, slot: Optional[_PardisoPatternSlot] = None) -> None:
        self.handle = handle
        self.operator: Optional[LinearOperator] = None
        self._finalizer: Optional[weakref.finalize] = None
        if slot is not None:
            finalizer = weakref.finalize(self, _end_slot_lease, slot)
            finalizer.atexit = False
            self._finalizer = finalizer

    @property
    def pinned(self) -> bool:
        return self._finalizer is not None and self._finalizer.alive

    def close(self) -> None:
        """End the lease (idempotent).  A detached slot is released here."""

        self._close(None)

    def _close(self, active: Optional[BaseException]) -> None:
        finalizer = self._finalizer
        if finalizer is None:
            return
        with _PYPARDISO_PROCESS_LOCK:
            if not finalizer.alive:
                return
            error = finalizer()
        _raise_interrupt(error, "releasing a detached PARDISO slot at lease end", active)

    def __enter__(self) -> "FactorizationLease":
        return self

    def __exit__(self, _exc_type, exc, _traceback) -> None:
        self._close(exc)


class _PardisoFactorization:
    """Solve interface bound to the current factorization of a pattern slot.

    The slot's PARDISO instance holds the factorization of the *most recent*
    matrix with that sparsity pattern.  A handle created earlier checks the
    slot's generation token inside the process lock before solving; if the
    slot has moved on (refactorized, evicted, released or retired), the
    handle is stale and every solve raises :class:`PardisoStaleHandleError`
    - one type and message for sequential and concurrent callers, with no
    native call, no rebuild and no solution.  The owning handle reports
    ``status "failed"`` with ``pardiso_failure_kind "pardiso_stale_handle"``
    as soon as the slot is invalidated.
    """

    def __init__(self, slot: _PardisoPatternSlot, prepared: sparse.csr_matrix, mtype: int):
        self._slot = slot
        self._generation = slot.generation
        self._matrix = prepared
        self._mtype = int(mtype)
        self._handle_ref: Optional["weakref.ReferenceType[FactorizationHandle]"] = None
        # True when this factorization took a new slot because a leased slot
        # with the same pattern could not be refactorized.
        self.lease_conflict = False
        slot.bound.add(self)

    def is_stale(self) -> bool:
        slot = self._slot
        return slot.solver is None or slot.generation != self._generation

    def _mark_stale(self, cause: str) -> None:
        """Report the stale status on the owning handle (process lock held)."""

        handle = self._handle_ref() if self._handle_ref is not None else None
        if handle is None or handle.metadata.get("pardiso_failure_kind") == PARDISO_STALE_HANDLE:
            return
        handle.status = "failed"
        handle.failure_reason = PardisoStaleHandleError.MESSAGE
        handle.metadata["pardiso_failure_kind"] = PARDISO_STALE_HANDLE
        handle.metadata["pardiso_failure_stage"] = "stale_handle"
        handle.metadata["pardiso_stale_cause"] = str(cause)

    @_serialized_pypardiso_call
    def solve(self, rhs: np.ndarray) -> np.ndarray:
        # Inside the process lock: a solve admitted before a concurrent
        # invalidation sees it here and raises the same typed error.
        if self.is_stale():
            self._mark_stale("stale")
            raise PardisoStaleHandleError()
        solver = self._slot.solver
        b = _pardiso_rhs(np.asarray(rhs, dtype=np.float64), int(self._matrix.shape[0]))
        if b.ndim == 2 and b.shape[1] == 0:
            # No right-hand sides: nothing to solve (MKL would get nrhs >= 1).
            return np.zeros(b.shape, dtype=np.float64)
        b = solver._check_b(self._matrix, b)
        solver.set_phase(33)
        return solver._call_pardiso(self._matrix, b)


class PyPardisoSolverBackend:
    """Intel MKL PARDISO backend using pypardiso.

    Optimizations over naive pypardiso usage:

    - mkl_rt is resolved once per process (``PYPARDISO_MKL_RT``) instead of
      re-searching the filesystem on every ``PyPardisoSolver`` construction;
    - symmetric matrix classes factorize the upper triangle with symmetric
      mtypes (2 / -2), falling back to the general path on numerical failure;
    - refactorizations with an unchanged sparsity pattern reuse the symbolic
      analysis (PARDISO phase 22) through a small LRU of pattern slots;
    - MKL internal memory is bounded and released: evicted, released, failed
      and interrupted factorizations free their memory (phase -1).

    A handle is valid only while its slot holds its factorization.  After the
    slot is refactorized by another matrix, evicted, released or retired, the
    handle is stale and raises :class:`PardisoStaleHandleError`; it is never
    rebuilt.  A slot pinned by a :class:`FactorizationLease` is never
    refactorized, evicted or released while leased (see
    :meth:`_factorize_prepared`); ``pardiso_lease_conflicts`` counts the
    factorizations whose slot choice this changed.

    PyPardiso/MKL solver state is serialized process-wide.  This includes
    independent backend instances and handles owned by separate analysis
    caches; SciPy/SuperLU operations do not acquire this lock.
    """

    name = "pypardiso"

    def __init__(self, *, max_pattern_slots: int = 4):
        self.max_pattern_slots = _env_int("FE_SOLVER_PYPARDISO_MAX_PATTERN_SLOTS", int(max_pattern_slots))
        self._slots: List[_PardisoPatternSlot] = []
        self._detached: "weakref.WeakSet[_PardisoPatternSlot]" = weakref.WeakSet()

    def _detach_slot(self, slot: _PardisoPatternSlot, cause: str) -> None:
        """Take a leased slot out of the LRU; it is released at its last lease end."""

        if slot in self._slots:
            self._slots.remove(slot)
        slot.detached = True
        slot.detach_cause = str(cause)
        self._detached.add(slot)
        _count_numeric_operation("pardiso_lease_detachments")

    def _discard_slot(self, slot: _PardisoPatternSlot, cause: str) -> Optional[BaseException]:
        """Evict or release an LRU slot: leased slots are detached, others freed."""

        if slot.leases > 0:
            self._detach_slot(slot, cause)
            return None
        if slot in self._slots:
            self._slots.remove(slot)
        return slot.release(cause)

    @_serialized_pypardiso_call
    def release_pattern_slots(self) -> None:
        """Release all retained MKL factorization memory.

        Every handle bound to a released slot becomes stale
        (:class:`PardisoStaleHandleError` on solve).  A slot pinned by a
        :class:`FactorizationLease` is detached instead: its handle keeps
        solving and the slot is released when its last lease ends.
        """
        interrupt: Optional[BaseException] = None
        while self._slots:
            error = self._discard_slot(self._slots[-1], "released")
            if interrupt is None and error is not None and not isinstance(error, Exception):
                interrupt = error
        _raise_interrupt(interrupt, "releasing PARDISO pattern slots")

    @property
    @_serialized_pypardiso_call
    def leased_pattern_slots(self) -> int:
        """Number of live slots (in the LRU or detached) pinned by leases."""

        return sum(1 for slot in self._slots if slot.leases > 0) + self.detached_pattern_slots

    @property
    @_serialized_pypardiso_call
    def detached_pattern_slots(self) -> int:
        """Number of detached slots still alive for their leases."""

        return sum(1 for slot in list(self._detached) if slot.owner is not None)

    @property
    @_serialized_pypardiso_call
    def initialized(self) -> bool:
        """Whether this backend has completed a retained factorization."""

        return bool(self._slots)

    @property
    @_serialized_pypardiso_call
    def retained_pattern_slots(self) -> int:
        """Number of live symbolic-analysis slots retained by the backend."""

        return len(self._slots)

    def _has_compatible_pattern_unlocked(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass,
    ) -> bool:
        if not self._slots:
            return False
        try:
            csr = _owned_plain_csr(matrix)
            csr.sort_indices()
        except Exception:
            return False
        for mtype in _pardiso_mtype_candidates(matrix_class):
            # Per mtype, as factorize tries them: a refusal of one mtype's
            # preparation does not hide a reusable slot of a later mtype.
            try:
                source = _pardiso_general_source(csr, matrix_class) if mtype == 11 else csr
                prepared = _pardiso_prepared_matrix(source, mtype)
            except Exception:
                continue
            if any(slot.matches(prepared, mtype) for slot in self._slots):
                return True
        return False

    @_serialized_pypardiso_call
    def has_compatible_pattern(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass,
    ) -> bool:
        """Return whether a retained slot can reuse this matrix's analysis.

        A prior PARDISO solve alone is not enough to justify the lower warm
        thresholds: reuse requires the same prepared sparsity pattern and a
        PARDISO mtype compatible with the incoming matrix class.
        """

        return self._has_compatible_pattern_unlocked(matrix, matrix_class)

    @_serialized_pypardiso_call
    def selection_state(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass,
    ) -> Tuple[bool, int, bool]:
        """Return one coherent auto-selection snapshot under the process lock."""

        return (
            bool(self._slots),
            len(self._slots),
            self._has_compatible_pattern_unlocked(matrix, matrix_class),
        )

    @_serialized_pypardiso_call
    def _factorize_prepared(
        self, prepared: sparse.csr_matrix, mtype: int
    ) -> Tuple[_PardisoFactorization, bool, int]:
        """Factorize into a retained slot; return (wrapper, symbolic_reused, count).

        A perturbed-pivot rejection is final: it is never retried (neither by
        a phase 12 re-analysis nor by another mtype), and a slot whose
        numerical factorization failed is released and dropped.  An
        interrupted numerical phase (``BaseException``) retires the slot (it
        can never be reused) and releases its native memory; an interrupted
        fresh factorization releases its new solver.  The original exception
        is re-raised.

        Leases: a matching slot pinned by a lease is never refactorized.  It
        is detached (an unleased run would have refactorized it in place) and
        the newcomer takes a fresh analysis in a new slot at the front of the
        LRU, counted in ``pardiso_lease_conflicts``.  Eviction detaches a
        pinned victim instead of freeing it.  The LRU list therefore holds
        the same patterns in the same order as without leases.
        """

        lease_conflict = False
        for slot in self._slots:
            if slot.matches(prepared, mtype):
                if slot.leases > 0:
                    self._detach_slot(slot, "refactorized")
                    _count_numeric_operation("pardiso_lease_conflicts")
                    lease_conflict = True
                    break
                # Invalidate handles bound to the slot's previous values before
                # any numerical phase overwrites the slot's factorization.
                slot.invalidate("refactorized")

                def retire(slot: _PardisoPatternSlot = slot) -> None:
                    if slot in self._slots:
                        self._slots.remove(slot)
                    slot.retire("retired after an interrupted factorization")

                symbolic_reused = True
                owner = slot.owner
                solver = slot.solver
                try:
                    try:
                        count = _pardiso_numeric_factorize(
                            solver, prepared, 22, mtype=mtype, retire=retire, owner=owner
                        )
                    except PardisoPerturbedPivotError:
                        raise
                    except Exception:
                        # A PARDISO error other than a perturbation: re-analyse
                        # the current values (phase 12, checked again).
                        count = _pardiso_full_factorize(
                            solver, prepared, mtype=mtype, retire=retire, owner=owner
                        )
                        symbolic_reused = False
                except Exception as failure:
                    if slot in self._slots:
                        self._slots.remove(slot)
                    _raise_interrupt(
                        slot.release("released after a failed factorization"),
                        "releasing a failed PARDISO slot",
                        failure,
                    )
                    raise
                except BaseException as exc:
                    # Interrupted outside the native call (e.g. the analysis
                    # check of the retry): retire and release exactly once.
                    if slot in self._slots:
                        self._slots.remove(slot)
                    ran, error = (False, None) if owner is None else owner.release()
                    slot.retire("retired after an interrupted factorization")
                    if ran:
                        _add_note(exc, f"PARDISO slot retired after {type(exc).__name__}; "
                                  f"{_release_note(error, ran)}")
                    raise
                self._slots.remove(slot)
                self._slots.insert(0, slot)
                return _PardisoFactorization(slot, prepared, mtype), symbolic_reused, count
        owner = _new_mkl_owner(int(mtype))
        try:
            count = _pardiso_full_factorize(owner.solver, prepared, mtype=mtype, owner=owner)
            slot = _PardisoPatternSlot(owner, mtype, prepared)
        except Exception as failure:
            _raise_interrupt(owner.release()[1], "releasing a failed PARDISO instance", failure)
            raise
        except BaseException as exc:
            ran, error = owner.release()
            if ran:
                _add_note(exc, f"PARDISO instance released after {type(exc).__name__}: "
                          f"{_release_note(error, ran)}")
            raise
        self._slots.insert(0, slot)
        wrapper = _PardisoFactorization(slot, prepared, mtype)
        wrapper.lease_conflict = lease_conflict
        interrupt: Optional[BaseException] = None
        while len(self._slots) > max(int(self.max_pattern_slots), 1):
            error = self._discard_slot(self._slots[-1], "evicted")
            if interrupt is None and error is not None and not isinstance(error, Exception):
                interrupt = error
        _raise_interrupt(interrupt, "evicting a PARDISO pattern slot")
        return wrapper, False, count

    @_serialized_pypardiso_call
    def _discard_wrapper_slot(self, wrapper: _PardisoFactorization) -> Optional[BaseException]:
        """Drop and release the pattern slot holding a refused factorization.

        Returns the ``free_memory`` error (``None`` if freed); the caller
        passes it through the cleanup precedence rule (:func:`_raise_interrupt`).
        """

        slot = wrapper._slot
        wrapper._slot = None
        if slot is None:
            return None
        if slot in self._slots:
            self._slots.remove(slot)
        return slot.release("released after a refused or failed forward-error probe")

    @_serialized_pypardiso_call
    def factorize(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass,
        *,
        signature: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> FactorizationHandle:
        options = dict(options or {})
        # Invalid probe options are a caller error, raised before factorizing.
        _forward_error_probe_settings(options, int(matrix.shape[0]))
        start = time.time()
        _ensure_mkl_rt_env()
        failure_reasons: List[str] = []
        try:
            # Snapshot the caller's arrays: ``csr_matrix(csr)`` shares
            # ``data``/``indices``/``indptr`` with the input, so the handle
            # (which solves against its own matrix, possibly for a long time
            # under a lease) would otherwise see the caller's in-place edits,
            # and ``sort_indices`` would reorder the caller's arrays.
            csr = _owned_plain_csr(matrix)
            csr.sort_indices()
        except Exception as exc:
            failure_reasons.append(str(exc))
            csr = None
        wrapper: Optional[_PardisoFactorization] = None
        used_mtype: Optional[int] = None
        symbolic_reused = False
        # Perturbed-pivot count (iparm[13]) per attempted mtype; None =
        # unreadable, PARDISO_PIVOT_COUNT_UNSUPPORTED = not documented (mtype 2).
        perturbed_pivots: Dict[str, Any] = {}
        raw_iparm13: Dict[str, int] = {}
        if csr is not None:
            for mtype in _pardiso_mtype_candidates(matrix_class):
                try:
                    # The general retry reads the whole matrix: give it the
                    # operator the symmetric mtypes read (F2).
                    source = _pardiso_general_source(csr, matrix_class) if mtype == 11 else csr
                    prepared = _pardiso_prepared_matrix(source, mtype)
                    wrapper, symbolic_reused, count = self._factorize_prepared(prepared, mtype)
                    used_mtype = int(mtype)
                    perturbed_pivots[str(int(mtype))] = _reported_pivot_count(mtype, count)
                    break
                except PardisoPerturbedPivotError as exc:
                    # Perturbed pivots are evidence of a (near-)singular
                    # matrix, not of an unsuitable mtype: a later mtype can
                    # factorize the same matrix through a rounding-level pivot
                    # without reporting it.  Stop and fail this backend.
                    perturbed_pivots[str(int(mtype))] = _reported_pivot_count(mtype, exc.count)
                    if (
                        int(mtype) not in _PARDISO_PIVOT_COUNT_DOCUMENTED_MTYPES
                        and exc.count is not None
                    ):
                        # Refused fail closed, but not a documented count.
                        raw_iparm13[str(int(mtype))] = exc.count
                    # ``exc`` is already worded for ``mtype`` (no chained
                    # cause makes a count claim for mtype 2).
                    failure_reasons.append(f"mtype={mtype}: {exc}")
                    break
                except Exception as exc:
                    failure_reasons.append(f"mtype={mtype}: {exc}")
        if wrapper is None:
            # Only a perturbation rejection records a count on the failure path.
            rejected_perturbed = bool(perturbed_pivots)
            reason = "; ".join(failure_reasons) or "unknown pypardiso failure"
            failed = FactorizationHandle(
                matrix_shape=tuple(int(v) for v in matrix.shape),
                matrix_class=matrix_class,
                backend_name=self.name,
                ordering="MKL PARDISO",
                signature=signature,
                factorization_time=time.time() - start,
                status="failed",
                failure_reason=(
                    f"{PARDISO_PERTURBED_PIVOTS}: {reason}" if rejected_perturbed else reason
                ),
            )
            failed.metadata["pardiso_failure_kind"] = (
                PARDISO_PERTURBED_PIVOTS if rejected_perturbed else "pardiso_error"
            )
            failed.metadata["pardiso_perturbed_pivots"] = dict(perturbed_pivots)
            if raw_iparm13:
                failed.metadata["pardiso_iparm13_raw"] = dict(raw_iparm13)
            return failed
        factorization_time = time.time() - start
        probe: Dict[str, Any] = {}
        probe_failure: Optional[_ForwardErrorProbeExecutionError] = None
        try:
            refused = _run_forward_error_probe(
                probe, options, int(csr.shape[0]),
                # Built inside the probe: a failure here is an execution failure.
                lambda z: _probe_matvec(csr, wrapper._matrix, int(used_mtype))(z), wrapper.solve,
            )
        except _ForwardErrorProbeExecutionError as exc:
            # The probe could not execute (e.g. MemoryError or a native
            # phase-33 error): as for a failed numerical factorization, the
            # slot is discarded and a typed failed handle returned.  A
            # cleanup interrupt still reaches the caller.
            probe_failure = exc
            _raise_interrupt(
                self._discard_wrapper_slot(wrapper),
                "releasing a PARDISO slot after a failed forward-error probe",
                exc,
            )
        except BaseException as exc:
            # An interrupt during the probe: discard the slot; the cleanup
            # outcome follows the one precedence rule, the probe's interrupt
            # being primary.
            _raise_interrupt(
                self._discard_wrapper_slot(wrapper),
                "releasing a PARDISO slot after an interrupted forward-error probe",
                exc,
            )
            raise
        if probe_failure is not None:
            failed = FactorizationHandle(
                matrix_shape=tuple(int(v) for v in matrix.shape),
                matrix_class=matrix_class,
                backend_name=self.name,
                ordering="MKL PARDISO",
                signature=signature,
                factorization_time=factorization_time,
                status="failed",
                failure_reason=_forward_error_probe_failure_reason(probe_failure, self.name),
                metadata=probe,
            )
            failed.metadata["failure_kind"] = FORWARD_ERROR_PROBE_FAILED
            failed.metadata["pardiso_failure_kind"] = FORWARD_ERROR_PROBE_FAILED
            failed.metadata["pardiso_mtype"] = used_mtype
            failed.metadata["pardiso_perturbed_pivots"] = dict(perturbed_pivots)
            if failure_reasons:
                failed.metadata["pardiso_fallback_attempts"] = list(failure_reasons)
            return failed
        if refused:
            # Never retain or reuse the refused factorization: drop and release
            # its pattern slot (the slot generation moves on, so no handle can
            # bind to it).  A cleanup interrupt reaches the caller (nothing
            # else propagates here), so Auto never starts a fallback after it.
            _raise_interrupt(
                self._discard_wrapper_slot(wrapper),
                "releasing a PARDISO slot after a refused forward-error probe",
            )
            failed = FactorizationHandle(
                matrix_shape=tuple(int(v) for v in matrix.shape),
                matrix_class=matrix_class,
                backend_name=self.name,
                ordering="MKL PARDISO",
                signature=signature,
                factorization_time=factorization_time,
                status="failed",
                failure_reason=_forward_error_probe_reason(probe["forward_error_probe"], self.name),
                metadata=probe,
            )
            failed.metadata["failure_kind"] = FORWARD_ERROR_PROBE_EXCEEDED
            failed.metadata["pardiso_failure_kind"] = FORWARD_ERROR_PROBE_EXCEEDED
            failed.metadata["pardiso_mtype"] = used_mtype
            failed.metadata["pardiso_perturbed_pivots"] = dict(perturbed_pivots)
            if failure_reasons:
                failed.metadata["pardiso_fallback_attempts"] = list(failure_reasons)
            return failed
        handle = FactorizationHandle(
            matrix_shape=tuple(int(v) for v in matrix.shape),
            matrix_class=matrix_class,
            backend_name=self.name,
            ordering="MKL PARDISO",
            signature=signature,
            factorization_time=factorization_time,
            metadata=probe,
            _solver=wrapper,
        )
        wrapper._handle_ref = weakref.ref(handle)
        handle.metadata["pardiso_mtype"] = used_mtype
        handle.metadata["pardiso_symbolic_reused"] = bool(symbolic_reused)
        handle.metadata["pardiso_pattern_slots"] = len(self._slots)
        handle.metadata["pardiso_perturbed_pivots"] = dict(perturbed_pivots)
        if wrapper.lease_conflict:
            handle.metadata["pardiso_lease_conflict"] = True
        if failure_reasons:
            handle.metadata["pardiso_fallback_attempts"] = list(failure_reasons)
        return handle


_SYMMETRIC_STORAGE_CLASSES = (
    MatrixClass.SPD,
    MatrixClass.SYMMETRIC_SEMIDEFINITE,
    MatrixClass.SYMMETRIC_INDEFINITE,
)


def _pardiso_general_source(csr: sparse.csr_matrix, matrix_class: MatrixClass) -> sparse.csr_matrix:
    """The matrix PARDISO's general mtype 11 reads for this class (F2).

    Only float64 data is mirrored: the mirror converts other dtypes (including
    non-native byte order), which the float64 check must keep refusing for
    every storage layout.
    """

    if csr.dtype != np.float64:
        return csr
    return _symmetric_storage_operator(csr, matrix_class)


def _symmetric_storage_operator(matrix: Any, matrix_class: MatrixClass) -> Any:
    """The operator a backend that reads the whole matrix must factorize (F2).

    For symmetric classes PARDISO's symmetric mtypes factorize the upper
    triangle mirrored (:func:`_pardiso_prepared_matrix`), so upper-only or
    partly-lower storage is a valid way to pass a symmetric matrix.  Routes
    that read the stored matrix as a whole -- SuperLU (Auto's small-matrix
    path and its fallback after a PARDISO failure) and PARDISO's general
    mtype 11 retry -- must then factorize the mirrored operator, or they
    silently solve the triangular system.

    Decided on distinct coordinates (duplicates summed; stored explicit
    zeros count as stored): the mirror is used only when the strictly-lower
    triangle is a strict subset of the transposed upper one, every stored
    lower value equals its upper partner exactly (NaN equal to NaN), and
    some upper entry without a lower partner is nonzero.  Every other input
    -- full storage including rounding-level asymmetric assemblies, general
    classes, non-sparse input -- is returned as the caller's own object, so
    its factorization is bit-identical.  Inconsistent partly-lower input is
    returned unchanged, as before.  Formats whose conversion drops stored
    zeros (e.g. DIA) are judged on what PARDISO also reads after conversion.

    A successful mtype 11 retry retains the mirrored pattern, like any other
    factorization of that pattern; a later matrix with the same pattern may
    then take Auto's warm (history-dependent, by design) PARDISO selection.
    """

    if matrix_class not in _SYMMETRIC_STORAGE_CLASSES or not sparse.issparse(matrix):
        return matrix
    n = int(matrix.shape[0])
    if n != int(matrix.shape[1]) or n < 2:
        return matrix
    if matrix.format in ("csr", "csc"):
        # Fast exact pre-check without copying values: a strict subset needs
        # fewer distinct lower than upper coordinates.  Canonical form is
        # computed here, not taken from scipy's cached flag, and only the
        # active entries (``indptr[-1]``) are read (spare capacity ignored).
        indptr = np.asarray(matrix.indptr)
        active = int(indptr[-1])
        indices = np.asarray(matrix.indices)[:active]
        counts = np.diff(indptr).astype(np.int64)
        major = np.repeat(np.arange(n, dtype=np.int64), counts)
        step = np.diff(indices.astype(np.int64))
        row_start = np.zeros(max(active - 1, 0), dtype=bool)
        starts = np.cumsum(counts)[:-1]
        starts = starts[(starts > 0) & (starts < active)]
        row_start[starts - 1] = True
        if bool(np.all((step > 0) | row_start)):
            below = int(np.count_nonzero(indices < major))
            above = int(np.count_nonzero(indices > major))
            n_lower, n_upper = (below, above) if matrix.format == "csr" else (above, below)
            if n_upper == 0 or n_lower >= n_upper:
                return matrix
    source = matrix
    if not source.dtype.isnative:
        # Classification only: scipy's CSR copy rejects non-native byte order.
        source = source.astype(source.dtype.newbyteorder("="))
    canonical = sparse.csr_matrix(source, copy=True)
    canonical.sum_duplicates()
    coo = canonical.tocoo()
    lower = coo.row > coo.col
    upper = coo.row < coo.col
    n_lower = int(np.count_nonzero(lower))
    n_upper = int(np.count_nonzero(upper))
    if n_upper == 0 or n_lower >= n_upper:
        return matrix
    upper_part = sparse.csr_matrix((coo.data[upper], (coo.row[upper], coo.col[upper])), shape=(n, n))
    upper_mask = sparse.csr_matrix((np.ones(n_upper), (coo.col[upper], coo.row[upper])), shape=(n, n))
    if n_lower:
        lower_rows, lower_cols = coo.row[lower], coo.col[lower]
        lower_mask = sparse.csr_matrix((np.ones(n_lower), (lower_rows, lower_cols)), shape=(n, n))
        if lower_mask.multiply(upper_mask).nnz != n_lower:
            return matrix  # a lower entry without an upper partner: not this storage form
        partners = np.asarray(upper_part.T.tocsr()[lower_rows, lower_cols]).ravel()
        if not np.array_equal(coo.data[lower], partners, equal_nan=True):
            return matrix  # disagreeing halves: passed through as before
        unpaired = upper_mask - lower_mask
        unpaired.eliminate_zeros()
        unpaired_values = np.asarray(upper_part.T.tocsr()[unpaired.nonzero()]).ravel()
    else:
        unpaired_values = coo.data[upper]
    if not np.any(unpaired_values != 0.0):
        # Only explicit zeros lack a lower partner: already the symmetric operator.
        return matrix
    diagonal = coo.row == coo.col
    diag_part = sparse.csr_matrix((coo.data[diagonal], (coo.row[diagonal], coo.col[diagonal])), shape=(n, n))
    return sparse.csr_matrix(diag_part + upper_part + upper_part.T)


class AutoSparseSolverBackend:
    """Size-aware backend selector with SciPy fallback.

    PyPardiso has substantial setup overhead on tiny systems.  The auto backend
    keeps SuperLU as the fast small-matrix path and uses PyPardiso only once the
    matrix is large enough to amortize that overhead.  Callers may force a
    backend with ``options={"backend": "pypardiso"}`` or
    ``options={"backend": "scipy_superlu"}``.
    """

    name = "auto"

    def __init__(
        self,
        *,
        scipy_backend: Optional[SparseSolverBackend] = None,
        pardiso_backend: Optional[PyPardisoSolverBackend] = None,
        pypardiso_min_dimension: int = 10_000,
        pypardiso_min_nnz: int = 250_000,
        pypardiso_warm_min_dimension: int = 1_000,
        pypardiso_warm_min_nnz: int = 25_000,
    ):
        self.scipy_backend = scipy_backend or SparseSolverBackend()
        self.pardiso_backend = (pardiso_backend or PyPardisoSolverBackend()) if _HAS_PYPARDISO else None
        self.pypardiso_min_dimension = _env_int("FE_SOLVER_PYPARDISO_MIN_DIMENSION", int(pypardiso_min_dimension))
        self.pypardiso_min_nnz = _env_int("FE_SOLVER_PYPARDISO_MIN_NNZ", int(pypardiso_min_nnz))
        self.pypardiso_warm_min_dimension = _env_int(
            "FE_SOLVER_PYPARDISO_WARM_MIN_DIMENSION",
            int(pypardiso_warm_min_dimension),
        )
        self.pypardiso_warm_min_nnz = _env_int(
            "FE_SOLVER_PYPARDISO_WARM_MIN_NNZ",
            int(pypardiso_warm_min_nnz),
        )

    def release_pattern_slots(self) -> None:
        """Release MKL factorization memory retained for pattern reuse."""
        if self.pardiso_backend is not None:
            self.pardiso_backend.release_pattern_slots()

    def _selection_thresholds(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass,
        options: Mapping[str, Any],
        *,
        compatible_pattern: Optional[bool] = None,
    ) -> Tuple[int, int, bool]:
        if compatible_pattern is None:
            compatible_pattern = bool(
                self.pardiso_backend
                and self.pardiso_backend.has_compatible_pattern(
                    matrix, matrix_class
                )
            )
        default_dimension = (
            self.pypardiso_warm_min_dimension
            if compatible_pattern
            else self.pypardiso_min_dimension
        )
        default_nnz = self.pypardiso_warm_min_nnz if compatible_pattern else self.pypardiso_min_nnz
        min_dimension = int(options.get("pypardiso_min_dimension", default_dimension))
        min_nnz = int(options.get("pypardiso_min_nnz", default_nnz))
        return min_dimension, min_nnz, compatible_pattern

    def _use_pypardiso(
        self,
        matrix: sparse.spmatrix,
        options: Mapping[str, Any],
        min_dimension: int,
        min_nnz: int,
    ) -> bool:
        requested = str(options.get("backend", options.get("solver", "auto"))).lower()
        if requested in {"scipy", "scipy_superlu", "superlu"}:
            return False
        if requested in {"pypardiso", "pardiso", "mkl_pardiso"}:
            return self.pardiso_backend is not None
        if self.pardiso_backend is None:
            return False
        return max(int(matrix.shape[0]), int(matrix.shape[1])) >= min_dimension and int(matrix.nnz) >= min_nnz

    def factorize(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass,
        *,
        signature: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> FactorizationHandle:
        options_dict = dict(options or {})
        if self.pardiso_backend is None:
            was_initialized = False
            retained_pattern_slots = 0
            compatible_pattern = False
        else:
            (
                was_initialized,
                retained_pattern_slots,
                compatible_pattern,
            ) = self.pardiso_backend.selection_state(matrix, matrix_class)
        active_dimension, active_nnz, compatible_pattern = self._selection_thresholds(
            matrix,
            matrix_class,
            options_dict,
            compatible_pattern=compatible_pattern,
        )
        selection_metadata = {
            "pypardiso_active_min_dimension": active_dimension,
            "pypardiso_active_min_nnz": active_nnz,
            "pypardiso_initialized_before_selection": was_initialized,
            "pypardiso_compatible_pattern_before_selection": compatible_pattern,
            "pypardiso_warm_thresholds_active": compatible_pattern,
            "pypardiso_retained_pattern_slots_before_selection": retained_pattern_slots,
        }
        if not self._use_pypardiso(matrix, options_dict, active_dimension, active_nnz):
            handle = self.scipy_backend.factorize(
                _symmetric_storage_operator(matrix, matrix_class),
                matrix_class,
                signature=signature,
                options=options_dict,
            )
            handle.metadata.setdefault("auto_backend_policy", "scipy_small_matrix")
            handle.metadata.setdefault("pypardiso_min_dimension", self.pypardiso_min_dimension)
            handle.metadata.setdefault("pypardiso_min_nnz", self.pypardiso_min_nnz)
            for key, value in selection_metadata.items():
                handle.metadata.setdefault(key, value)
            handle.metadata.setdefault(
                "pypardiso_initialized",
                was_initialized,
            )
            return handle

        assert self.pardiso_backend is not None
        handle = self.pardiso_backend.factorize(matrix, matrix_class, signature=signature, options=options_dict)
        requested = str(options_dict.get("backend", options_dict.get("solver", "auto"))).lower()
        if requested in {"pypardiso", "pardiso", "mkl_pardiso"}:
            selection_policy = "pypardiso_forced"
        elif compatible_pattern:
            selection_policy = "pypardiso_compatible_pattern"
        else:
            selection_policy = "pypardiso_large_matrix"
        handle.metadata.setdefault("auto_backend_policy", selection_policy)
        handle.metadata.setdefault("pypardiso_min_dimension", self.pypardiso_min_dimension)
        handle.metadata.setdefault("pypardiso_min_nnz", self.pypardiso_min_nnz)
        for key, value in selection_metadata.items():
            handle.metadata.setdefault(key, value)
        handle.metadata.setdefault("pypardiso_initialized", bool(self.pardiso_backend.initialized))
        if _handle_state(handle) != "failed":
            # "ok", or "stale": the factorization succeeded and another thread
            # invalidated it before this read.  Stale is an ownership event,
            # not a numerical failure, so it never selects another backend:
            # the PARDISO handle is returned and raises PardisoStaleHandleError
            # on solve (lease_from refactorizes once; FactorizationCache treats
            # it as a miss).  No rebuild, no solve-time fallback.
            return handle
        failure_kind = handle.metadata.get("pardiso_failure_kind")
        if selection_policy == "pypardiso_forced" and failure_kind in (
            PARDISO_PERTURBED_PIVOTS,
            FORWARD_ERROR_PROBE_EXCEEDED,
        ):
            # An explicitly requested PARDISO factorization whose pivots were
            # perturbed fails closed with the typed PARDISO failure; it is not
            # silently replaced by another backend's answer.
            return handle

        fallback = self.scipy_backend.factorize(
            _symmetric_storage_operator(matrix, matrix_class),
            matrix_class,
            signature=signature,
            options=options_dict,
        )
        fallback.metadata["auto_backend_policy"] = "scipy_after_pypardiso_failure"
        fallback.metadata["pypardiso_min_dimension"] = self.pypardiso_min_dimension
        fallback.metadata["pypardiso_min_nnz"] = self.pypardiso_min_nnz
        fallback.metadata.update(selection_metadata)
        fallback.metadata["fallback_from_backend"] = handle.backend_name
        fallback.metadata["fallback_failure_reason"] = handle.failure_reason
        if failure_kind is not None:
            fallback.metadata["fallback_failure_kind"] = failure_kind
        if "pardiso_perturbed_pivots" in handle.metadata:
            fallback.metadata["fallback_pardiso_perturbed_pivots"] = dict(
                handle.metadata["pardiso_perturbed_pivots"]
            )
        return fallback


# One size-aware policy in every environment (it falls back to SuperLU without
# PyPardiso). Choosing it here, not later on import of the nonlinear bootstrap,
# keeps the default fixed for the whole process, which the prepared static
# evaluator's binding checks rely on.
DEFAULT_BACKEND = AutoSparseSolverBackend()


def _normalized_probe_options(options: Optional[Mapping[str, Any]], n: int) -> Optional[Mapping[str, Any]]:
    """Validate the probe settings (ValueError) and key a given mode by its plain string."""

    if options is None:
        return None
    # An owned snapshot: the key and the factorization see the same probe
    # settings even if the caller changes its mapping (or mask array) while
    # a cache miss waits for the lock.
    made = dict(options)
    mask = made.get("forward_error_probe_mask")
    if mask is not None:
        made["forward_error_probe_mask"] = np.array(mask, copy=True)
    mode, _index = _forward_error_probe_settings(made, n)
    if made.get("forward_error_probe") is not None:
        # The built-in literal from validation: the same value keys the cache
        # and drives execution (never ``str(mode)`` of a subclass).
        made["forward_error_probe"] = mode
    return made


def _options_signature(options: Optional[Mapping[str, Any]]) -> str:
    made = dict(options or {})
    if made.get("forward_error_probe_mask") is not None:
        # str() of a large array is abbreviated ("..."): key the mask by a
        # digest of its full normalized content instead.
        index = _forward_error_probe_index(made["forward_error_probe_mask"])
        digest = hashlib.sha256(f"{index.dtype}:{index.shape}".encode("ascii"))
        digest.update(np.ascontiguousarray(index).tobytes())
        made["forward_error_probe_mask"] = f"sha256:{digest.hexdigest()}"
    return json.dumps(made, sort_keys=True, default=str, separators=(",", ":"))


def sparse_matrix_signature(matrix: sparse.spmatrix) -> str:
    """Content signature for a sparse matrix used in local factorization caches."""

    csr = sparse.csr_matrix(matrix)
    digest = hashlib.sha256()
    digest.update(str(tuple(int(v) for v in csr.shape)).encode("ascii"))
    digest.update(str(int(csr.nnz)).encode("ascii"))
    digest.update(np.asarray(csr.indptr, dtype=np.int64).tobytes())
    digest.update(np.asarray(csr.indices, dtype=np.int64).tobytes())
    digest.update(np.asarray(csr.data, dtype=np.float64).tobytes())
    return digest.hexdigest()


@dataclass
class FactorizationCache:
    """Explicit local cache for sparse factorizations.

    The cache is intentionally not global.  Analyses that can safely reuse a
    matrix factorization own the cache and therefore own its lifetime.
    Without an explicit ``signature`` the key is a content digest of the
    matrix, and every backend factorizes a private snapshot of its values, so
    a caller that edits a matrix in place after factorizing gets a fresh
    factorization for the edited values and the original one for the
    original values.  An explicit ``signature`` is a caller-owned revision
    stamp and is trusted: the caller must change it whenever the values change.
    Cache lookup, insertion, eviction and counters are protected for concurrent
    callers.  Returned handles retain the concurrency semantics of their
    numerical backend; the cache does not serialize subsequent ``solve`` calls.
    """

    name: str = "factorization_cache"
    max_entries: int = 8
    backend: Optional[SparseSolverBackend] = None
    _handles: Dict[Tuple[str, str, str, str], FactorizationHandle] = field(default_factory=dict, init=False, repr=False)
    _lock: Any = field(default_factory=threading.RLock, init=False, repr=False)
    hits: int = 0
    misses: int = 0
    factorization_failures: int = 0

    def key(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass | str,
        *,
        signature: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[str, str, str, str]:
        # Validate the probe settings before any lookup: an invalid mode or
        # mask raises ValueError on a hit exactly as on a miss.
        options = _normalized_probe_options(options, int(matrix.shape[0]))
        matrix_key = str(signature) if signature is not None else sparse_matrix_signature(matrix)
        return (
            matrix_key,
            _coerce_matrix_class(matrix_class).value,
            _options_signature(options),
            tuple(int(v) for v in matrix.shape).__repr__(),
        )

    def factorize(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass | str,
        *,
        signature: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> FactorizationHandle:
        # One normalization: the key and the factorization use the same
        # validated literal mode.
        options = _normalized_probe_options(options, int(matrix.shape[0]))
        cache_key = self.key(matrix, matrix_class, signature=signature, options=options)
        with self._lock:
            cached = self._handles.get(cache_key)
            state = None if cached is None else _handle_state(cached)
            if state == "stale":
                # A stale PARDISO handle (its slot was refactorized, evicted
                # or released) is never rebuilt: evict it and factorize afresh
                # (a miss, not a failure).  Stale and failed are decided in
                # one process-lock section, so a concurrent invalidation is
                # never counted as a failure.
                self._handles.pop(cache_key, None)
            elif state == "failed":
                # Failed after insertion: evict it, count the failure and
                # factorize afresh (a miss).
                self._handles.pop(cache_key, None)
                self.factorization_failures += 1
            if cache_key in self._handles:
                self.hits += 1
                handle = self._handles[cache_key]
                options_dict = dict(options or {})
                handle.solver_threads = options_dict.get("solver_threads", current_solver_threads())
                handle.metadata["cache_name"] = self.name
                handle.metadata["cache_hit"] = True
                return handle
            self.misses += 1
            handle = factorize(
                matrix,
                matrix_class,
                signature=signature or cache_key[0],
                options=options,
                backend=self.backend,
            )
            handle.metadata["cache_name"] = self.name
            handle.metadata["cache_hit"] = False
            # One snapshot (as on the hit path): status and stale kind are
            # never read across a concurrent invalidation's two writes.  A
            # fresh handle invalidated by another thread before this read is
            # stale, not failed: not cached, not a failure.
            fresh_state = _handle_state(handle)
            if fresh_state == "ok":
                if self.max_entries > 0 and len(self._handles) >= self.max_entries:
                    oldest = next(iter(self._handles))
                    self._handles.pop(oldest, None)
                if self.max_entries != 0:
                    self._handles[cache_key] = handle
            elif fresh_state == "failed":
                self.factorization_failures += 1
            return handle

    def set_backend_if_absent(self, backend: SparseSolverBackend) -> None:
        """Select a backend once without racing concurrent cache users."""

        with self._lock:
            if self.backend is None:
                self.backend = backend

    def linear_operator(
        self,
        matrix: sparse.spmatrix,
        matrix_class: MatrixClass | str,
        *,
        signature: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> tuple[LinearOperator, FactorizationHandle]:
        """Return a LinearOperator that applies the cached inverse."""

        handle = self.factorize(matrix, matrix_class, signature=signature, options=options)
        if handle.status != "ok":
            raise RuntimeError(f"Cannot create inverse operator from failed factorization: {handle.failure_reason}")

        def matvec(rhs: np.ndarray) -> np.ndarray:
            return handle.solve(rhs)

        operator = LinearOperator(matrix.shape, matvec=matvec, dtype=float)
        return operator, handle

    def diagnostics(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "max_entries": int(self.max_entries),
                "entries": int(len(self._handles)),
                "hits": int(self.hits),
                "misses": int(self.misses),
                "factorization_failures": int(self.factorization_failures),
                "backend": (self.backend or DEFAULT_BACKEND).name,
            }

    def clear(self) -> None:
        with self._lock:
            self._handles.clear()


def _coerce_matrix_class(matrix_class: MatrixClass | str) -> MatrixClass:
    if isinstance(matrix_class, MatrixClass):
        return matrix_class
    return MatrixClass(str(matrix_class))


def factorize(
    matrix: sparse.spmatrix,
    matrix_class: MatrixClass | str,
    *,
    signature: Optional[str] = None,
    options: Optional[Mapping[str, Any]] = None,
    backend: Optional[SparseSolverBackend] = None,
) -> FactorizationHandle:
    """Factorize a sparse matrix and return a reusable handle."""
    backend = backend or DEFAULT_BACKEND
    options_dict = dict(options or {})
    requested_threads = options_dict.pop("solver_threads", current_solver_threads())
    policy = _inherited_native_thread_policy(
        requested_threads, phase="factorization"
    )
    if policy is None:
        with native_thread_scope(
            requested_threads, phase="factorization"
        ) as scoped_policy:
            handle = backend.factorize(
                matrix,
                _coerce_matrix_class(matrix_class),
                signature=signature,
                options=options_dict,
            )
        policy = scoped_policy
    else:
        handle = backend.factorize(
            matrix,
            _coerce_matrix_class(matrix_class),
            signature=signature,
            options=options_dict,
        )
    handle.solver_threads = requested_threads
    handle.metadata["thread_policy"] = dict(policy)
    return handle


def factorization_is_stale(handle: Any) -> bool:
    """Whether ``handle`` is a PARDISO handle whose factorization no longer exists.

    True after its pattern slot was refactorized by another matrix, evicted,
    released or retired; solving it raises :class:`PardisoStaleHandleError`.
    SuperLU and failed handles are never stale.
    """

    solver = getattr(handle, "_solver", None)
    return isinstance(solver, _PardisoFactorization) and solver.is_stale()


def _handle_state(handle: Any) -> str:
    """``"ok"``, ``"stale"`` or ``"failed"``, decided once under the process lock.

    The PARDISO wrapper's slot generation is the only stale authority; a
    PARDISO handle with a wrapper is failed only because it is stale.
    """

    solver = getattr(handle, "_solver", None)
    if isinstance(solver, _PardisoFactorization):
        with _PYPARDISO_PROCESS_LOCK:
            if solver.is_stale() or handle.metadata.get("pardiso_failure_kind") == PARDISO_STALE_HANDLE:
                solver._mark_stale("stale")
                return "stale"
            return "ok" if handle.status == "ok" else "failed"
    return "ok" if handle.status == "ok" and solver is not None else "failed"


def lease_handle(handle: Any) -> FactorizationLease:
    """Pin the factorization behind an existing handle (see :class:`FactorizationLease`).

    A current PARDISO handle is pinned in one process-lock section; a stale
    one raises :class:`PardisoStaleHandleError`.  SuperLU, failed and refused
    handles return an unpinned lease that only carries the handle.
    """

    solver = getattr(handle, "_solver", None)
    if not isinstance(solver, _PardisoFactorization):
        return FactorizationLease(handle)
    with _PYPARDISO_PROCESS_LOCK:
        state = _handle_state(handle)
        if state == "stale":
            raise PardisoStaleHandleError()
        if state != "ok":
            return FactorizationLease(handle)
        slot = solver._slot
        slot.leases += 1
        try:
            return FactorizationLease(handle, slot)
        except BaseException:
            slot.leases -= 1
            raise


def leased_factorization(
    matrix: sparse.spmatrix,
    matrix_class: MatrixClass | str,
    *,
    cache: Optional[FactorizationCache] = None,
    signature: Optional[str] = None,
    options: Optional[Mapping[str, Any]] = None,
    backend: Optional[SparseSolverBackend] = None,
) -> FactorizationLease:
    """Factorize like :func:`factorize_cached` and pin the result for a holder.

    For holders that solve one factorization across other work (callbacks,
    iterations, other factorizations): the returned lease keeps ``handle``
    valid until ``close`` (or the end of a ``with`` block).  If another
    thread invalidates the new handle before it is pinned, it is factorized
    once more through the same route (a stale cache entry is a miss); a
    second stale result raises :class:`PardisoStaleHandleError`.  A failed
    factorization is returned unpinned with its failed handle.
    """

    return lease_from(
        factorize_cached,
        matrix, matrix_class, cache=cache, signature=signature, options=options, backend=backend,
    )


def lease_from(factorize_function: Callable[..., Any], *args: Any, **kwargs: Any) -> FactorizationLease:
    """Call ``factorize_function(*args, **kwargs)`` and pin its handle.

    The holder's own factorization route (and any seam around it) is kept;
    a handle that went stale before it could be pinned is factorized once
    more through the same call, then a second stale result raises
    :class:`PardisoStaleHandleError`.
    """

    try:
        return lease_handle(factorize_function(*args, **kwargs))
    except PardisoStaleHandleError:
        pass
    return lease_handle(factorize_function(*args, **kwargs))


def leased_inverse_operator(
    matrix: sparse.spmatrix,
    matrix_class: MatrixClass | str,
    *,
    cache: Optional[FactorizationCache] = None,
    signature: Optional[str] = None,
    options: Optional[Mapping[str, Any]] = None,
) -> FactorizationLease:
    """:func:`cached_inverse_operator` under a lease (``lease.operator``, ``lease.handle``)."""

    local_cache = cache or FactorizationCache(name="single_inverse_operator", max_entries=1)
    lease = leased_factorization(
        matrix, matrix_class, cache=local_cache, signature=signature, options=options
    )
    handle = lease.handle
    if handle.status != "ok":
        lease.close()
        raise RuntimeError(f"Cannot create inverse operator from failed factorization: {handle.failure_reason}")

    def matvec(rhs: np.ndarray) -> np.ndarray:
        return handle.solve(rhs)

    lease.operator = LinearOperator(matrix.shape, matvec=matvec, dtype=float)
    return lease


def refactorize_if_stale(
    handle: Any,
    matrix: sparse.spmatrix,
    matrix_class: MatrixClass | str,
    *,
    cache: Optional[FactorizationCache] = None,
    signature: Optional[str] = None,
    options: Optional[Mapping[str, Any]] = None,
    backend: Optional[SparseSolverBackend] = None,
) -> Any:
    """Return ``handle``, or a fresh factorization of ``matrix`` if it is stale.

    For holders that keep a handle across other factorizations: the fresh
    factorization goes through ``cache`` (where a stale entry is a miss) or
    the backend, exactly like the original ``factorize_cached`` call.
    """

    if handle is None or not factorization_is_stale(handle):
        return handle
    return factorize_cached(
        matrix, matrix_class, cache=cache, signature=signature, options=options, backend=backend
    )


def factorize_cached(
    matrix: sparse.spmatrix,
    matrix_class: MatrixClass | str,
    *,
    cache: Optional[FactorizationCache] = None,
    signature: Optional[str] = None,
    options: Optional[Mapping[str, Any]] = None,
    backend: Optional[SparseSolverBackend] = None,
) -> FactorizationHandle:
    """Factorize through a local cache when supplied."""

    if cache is None:
        return factorize(matrix, matrix_class, signature=signature, options=options, backend=backend)
    if backend is not None:
        cache.set_backend_if_absent(backend)
    return cache.factorize(matrix, matrix_class, signature=signature, options=options)


def cached_inverse_operator(
    matrix: sparse.spmatrix,
    matrix_class: MatrixClass | str,
    *,
    cache: Optional[FactorizationCache] = None,
    signature: Optional[str] = None,
    options: Optional[Mapping[str, Any]] = None,
) -> tuple[LinearOperator, FactorizationHandle]:
    """Build a sparse inverse operator, using a local cache if supplied."""

    local_cache = cache or FactorizationCache(name="single_inverse_operator", max_entries=1)
    return local_cache.linear_operator(matrix, matrix_class, signature=signature, options=options)


def _require_solvable(handle: FactorizationHandle) -> None:
    """Raise the typed stale error first, then the failed-factorization error.

    Both are decided in one process-lock section (:func:`_handle_state`); a
    later concurrent invalidation is caught by the wrapper's own check inside
    the lock, with the same stale type.
    """

    state = _handle_state(handle)
    if state == "stale":
        raise PardisoStaleHandleError()
    if state != "ok":
        raise RuntimeError(f"Cannot solve with failed factorization: {handle.failure_reason}")


def solve(handle: FactorizationHandle, rhs: np.ndarray) -> np.ndarray:
    """Solve one right-hand side using an existing factorization."""
    _require_solvable(handle)
    rhs = np.asarray(rhs, dtype=float)
    start = time.time()
    policy = _inherited_native_thread_policy(
        handle.solver_threads, phase="linear_solve"
    )
    if policy is None:
        with native_thread_scope(
            handle.solver_threads, phase="linear_solve"
        ) as scoped_policy:
            result = np.asarray(handle._solver.solve(rhs), dtype=float)
        policy = scoped_policy
    else:
        result = np.asarray(handle._solver.solve(rhs), dtype=float)
    handle.metadata["last_solve_thread_policy"] = dict(policy)
    handle.solve_time += time.time() - start
    handle.solve_count += 1 if rhs.ndim == 1 else int(rhs.shape[1])
    if np.any(~np.isfinite(result)):
        raise RuntimeError("Sparse solve produced NaN/Inf values")
    return result


def solve_many(handle: FactorizationHandle, rhs_matrix: np.ndarray) -> np.ndarray:
    """Solve one or more right-hand sides with one numerical factorization."""
    _require_solvable(handle)
    rhs = np.asarray(rhs_matrix, dtype=float)
    if rhs.ndim == 1:
        return solve(handle, rhs)
    if rhs.ndim != 2:
        raise ValueError("rhs_matrix must be one- or two-dimensional")
    return solve(handle, rhs)


def _uncounted_solve(handle: FactorizationHandle, rhs: np.ndarray) -> np.ndarray:
    """A certification solve: same backend and thread policy, no solve counters."""

    # Typed stale error first, as in solve(); "ok" there implies a solver
    # (``_handle_state``), and a later concurrent invalidation is caught by the
    # PARDISO wrapper inside the process lock with the same stale type.
    _require_solvable(handle)
    rhs = np.asarray(rhs, dtype=float)
    policy = _inherited_native_thread_policy(handle.solver_threads, phase="linear_solve")
    if policy is None:
        with native_thread_scope(handle.solver_threads, phase="linear_solve"):
            return np.asarray(handle._solver.solve(rhs), dtype=float)
    return np.asarray(handle._solver.solve(rhs), dtype=float)


def relative_forward_error_estimates(
    matrix: Any,
    solution: np.ndarray,
    rhs: np.ndarray,
    *,
    handle: Optional[FactorizationHandle] = None,
    solve: Any = None,
    rows: Any = None,
    scaling: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rule B per RHS column: max|solve(A y - b)| / max|y| (1-D array).

    ``matrix`` is the factorized matrix (for example the equilibrated one) and
    ``handle`` (or the callable ``solve``) its factorization.  ``solution`` and
    ``rhs`` are in the factorized variables, or, with ``scaling`` s, in the
    original variables of ``matrix = diag(s) K diag(s)`` (then y = x / s and
    b = s * f).  ``rows`` restricts the measured entries of the correction and
    of ``y`` (for example the displacement block of a nullspace-augmented
    system).  A non-finite value or a failed correction solve gives ``inf``
    (fail closed); a stale PARDISO handle raises
    :class:`PardisoStaleHandleError` (no correction was measured).  The solution is never modified.  Limit:
    :data:`RELATIVE_FORWARD_ERROR_ESTIMATE_LIMIT`.
    """

    if (handle is None) == (solve is None):
        raise ValueError("relative_forward_error_estimate needs exactly one of handle or solve")
    y = np.asarray(solution, dtype=float)
    b = np.asarray(rhs, dtype=float)
    columns = 1 if y.ndim == 1 else int(y.shape[1])
    if y.size == 0:
        return np.zeros(columns)
    failed = np.full(columns, np.inf)
    try:
        with np.errstate(all="ignore"):
            if scaling is not None:
                s = np.asarray(scaling, dtype=float)
                s = s if y.ndim == 1 else s[:, None]
                y = y / s
                b = s * b
            residual = np.asarray(matrix @ y - b, dtype=float).reshape(y.shape)
            R = residual.reshape(residual.shape[0], -1)
            # A non-finite column fails alone; the others are still measured.
            finite = np.all(np.isfinite(R), axis=0) & np.all(
                np.isfinite(y.reshape(y.shape[0], -1)), axis=0)
            if not np.any(finite):
                return failed
            R = np.where(finite[None, :], R, 0.0)
            correction = (
                _uncounted_solve(handle, R.reshape(residual.shape))
                if handle is not None else solve(R.reshape(residual.shape))
            )
            correction = np.asarray(correction, dtype=float).reshape(y.shape)
            Y = y.reshape(y.shape[0], -1)
            C = correction.reshape(correction.shape[0], -1)
            if rows is not None:
                Y, C = Y[rows], C[rows]
            if Y.shape[0] == 0:
                return np.where(finite, 0.0, np.inf)
            y_norm = np.max(np.abs(Y), axis=0)
            c_norm = np.max(np.abs(C), axis=0)
            values = np.where(
                y_norm > 0.0,
                c_norm / np.where(y_norm > 0.0, y_norm, 1.0),
                np.where(c_norm == 0.0, 0.0, np.inf),
            )
            values = np.where(finite, values, np.inf)
    except PardisoStaleHandleError:
        # D4: a stale handle is an ownership event, not a measured correction;
        # it keeps its typed error instead of becoming a threshold failure.
        raise
    except Exception:
        return failed
    return np.where(np.isfinite(values), values, np.inf).astype(float)


def relative_forward_error_estimate(matrix: Any, solution: np.ndarray, rhs: np.ndarray, **kwargs: Any) -> float:
    """Rule B over all RHS columns (maximum of :func:`relative_forward_error_estimates`)."""

    values = relative_forward_error_estimates(matrix, solution, rhs, **kwargs)
    return float(np.max(values)) if values.size else 0.0


def forward_error_estimate_accepted(value: float) -> bool:
    return bool(np.isfinite(value) and value <= RELATIVE_FORWARD_ERROR_ESTIMATE_LIMIT)

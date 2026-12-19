"""Benchmark public stress recovery against the native element path.

The default case is the generated planar qualified Q4 panel, whose public
recovery uses native element physics (optionally the guarded planar batch);
``--warped-compiled-s4`` selects the compiled warped-facet route instead.
The timed "compiled" label below is the public recovery call, whatever
backend the reported metadata names.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Callable, Dict, Mapping

import numpy as np

from anyfesolver import RecoveryConfig, ResourceConfig, generate_simple_panel_mesh
from anyfesolver.recovery import (
    _compute_one_element_stress,
    recover_element_stresses_with_report,
)


def _timings(call: Callable[[], object], repeats: int) -> list[float]:
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        values.append(float(time.perf_counter() - start))
    return values


_WARPED_RTOL = 2.0e-13
_WARPED_ATOL = 1.0e-7


def _compare_recoveries(
    reference: Mapping[int, Mapping[str, object]],
    candidate: Mapping[int, Mapping[str, object]],
    *,
    exact: bool,
) -> Dict[str, object]:
    """Compare two recovery results; never returns a non-finite number.

    Element order (ids), the field-key *set*, metadata, dtype and shape must
    match exactly (field presentation order is not a contract).  Numeric
    arrays must be finite and, when ``exact``, bitwise identical; otherwise
    componentwise ``|a-e| <= atol + rtol*|e|``.  The result holds ``ok``,
    an actionable ``reason`` on failure and the finite maximum absolute
    error seen so far.
    """

    maximum = 0.0

    def fail(reason: str) -> Dict[str, object]:
        return {"ok": False, "reason": reason, "maximum_absolute_error": maximum}

    if list(reference) != list(candidate):
        return fail("element id order or set differs")
    for element_id, expected_fields in reference.items():
        actual_fields = candidate[element_id]
        if set(actual_fields) != set(expected_fields):
            return fail(f"element {element_id}: field keys differ")
        for field, expected in expected_fields.items():
            actual = actual_fields[field]
            where = f"element {element_id} field {field!r}"
            if (
                isinstance(expected, (np.ndarray, np.generic))
                and expected.dtype.kind in "fiu"
            ):
                expected_array = np.asarray(expected)
                if not isinstance(actual, (np.ndarray, np.generic)):
                    return fail(f"{where}: type {type(actual).__name__}")
                actual_array = np.asarray(actual)
                if (
                    actual_array.shape != expected_array.shape
                    or actual_array.dtype != expected_array.dtype
                ):
                    return fail(f"{where}: dtype or shape differs")
                if expected_array.dtype.kind == "f" and not (
                    np.all(np.isfinite(actual_array))
                    and np.all(np.isfinite(expected_array))
                ):
                    return fail(f"{where}: non-finite value")
                if expected_array.dtype.kind == "f":
                    with np.errstate(over="ignore"):
                        difference = np.abs(actual_array - expected_array)
                    largest = float(np.max(difference, initial=0.0))
                    if not np.isfinite(largest):
                        return fail(f"{where}: error overflow")
                    maximum = max(maximum, largest)
                    if exact:
                        within = actual_array.tobytes() == expected_array.tobytes()
                    else:
                        within = bool(
                            np.all(
                                difference
                                <= _WARPED_ATOL
                                + _WARPED_RTOL * np.abs(expected_array)
                            )
                        )
                    if not within:
                        return fail(f"{where}: outside tolerance")
                elif not np.array_equal(actual_array, expected_array):
                    return fail(f"{where}: integer values differ")
                continue
            if type(actual) is not type(expected):
                return fail(f"{where}: type differs")
            try:
                np.testing.assert_equal(actual, expected)
            except AssertionError:
                return fail(f"{where}: metadata differs")
    return {"ok": True, "reason": "", "maximum_absolute_error": maximum}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=20)
    parser.add_argument("--ny", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--return-global", action="store_true")
    parser.add_argument(
        "--warped-compiled-s4",
        action="store_true",
        help=(
            "benchmark the legitimately compiled warped-facet route instead "
            "of the default planar Q4 case (the geometry is perturbed)"
        ),
    )
    args = parser.parse_args()
    if min(args.nx, args.ny, args.repeats, args.threads) <= 0:
        parser.error("nx, ny, repeats, and threads must be positive")

    model = generate_simple_panel_mesh(
        float(args.nx),
        float(args.ny),
        0.01,
        num_divisions_x=args.nx,
        num_divisions_y=args.ny,
    )
    if args.warped_compiled_s4:
        for node_id, node in tuple(model.mesh.nodes.items()):
            model.set_node_coordinates(
                node_id,
                node.x,
                node.y,
                2.0e-3 * np.sin(0.7 * node.x + 0.4 * node.y),
            )
    total_dofs = model.mesh.dof_manager.total_dofs
    if args.warped_compiled_s4:
        displacements = np.random.default_rng(81).normal(
            scale=2.0e-5, size=total_dofs
        )
    else:
        displacements = np.linspace(0.0, 1.0e-5, total_dofs)
    recovery = RecoveryConfig(components=None)
    resources = ResourceConfig(recovery_threads=args.threads)

    def scalar() -> Dict[int, Mapping[str, object]]:
        result: Dict[int, Mapping[str, object]] = {}
        for element_id in model.mesh.elements:
            item = _compute_one_element_stress(
                model,
                displacements,
                element_id,
                return_global=args.return_global,
            )
            if item is not None:
                result[item[0]] = item[1]
        return result

    def compiled():
        return recover_element_stresses_with_report(
            model,
            displacements,
            recovery,
            return_global=args.return_global,
            resource_config=resources,
        )

    # Warm JIT compilation and the bounded plan outside measured samples.
    compiled()
    scalar_reference = scalar()
    compiled_reference, report = compiled()
    # Planar Q4 recovery must be bit-identical to the native element path;
    # the compiled warped route is compared at its qualified tolerance.
    comparison = _compare_recoveries(
        scalar_reference,
        compiled_reference,
        exact=not args.warped_compiled_s4,
    )
    error = float(comparison["maximum_absolute_error"])
    passed = bool(comparison["ok"])
    # Check the warmed native and public results before collecting repeats.
    scalar_seconds = _timings(scalar, args.repeats) if passed else []
    compiled_seconds = _timings(compiled, args.repeats) if passed else []
    scalar_median = float(statistics.median(scalar_seconds)) if passed else None
    compiled_median = float(statistics.median(compiled_seconds)) if passed else None
    payload = {
        "status": "completed" if passed else "failed_comparison",
        "comparison_failure": None if passed else comparison["reason"],
        "case": (
            "warped_facet_compiled_isotropic_s4"
            if args.warped_compiled_s4
            else "default_planar_qualified_q4"
        ),
        "recovery_backend": report.metadata["recovery_backend"],
        "elements": len(model.mesh.elements),
        "return_global": bool(args.return_global),
        "threads": int(args.threads),
        "requested_repeats": int(args.repeats),
        "repeats": len(compiled_seconds),
        "scalar_seconds": scalar_seconds,
        "compiled_seconds": compiled_seconds,
        "scalar_median_seconds": scalar_median,
        "compiled_median_seconds": compiled_median,
        # No speedup is claimed for a result that failed the comparison.
        "speedup": (
            scalar_median / max(compiled_median, np.finfo(float).tiny)
            if passed
            else None
        ),
        "maximum_absolute_error": error,
        "diagnostics": report.to_dict()["metadata"],
    }
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0 if payload["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

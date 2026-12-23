"""Recovery of selections that mix element types, legacy shells included.

Separate from ``test_recovery_batches.py``: that file is in the burn-in
performance lane, where building a legacy ``ShellElement`` is not allowed.
"""

from __future__ import annotations

import pytest

from anyfesolver import RecoveryConfig, ResourceConfig
from anyfesolver.recovery import recover_element_stresses_with_report
from test_recovery_batches import (
    _assert_identical,
    _benchmark_module,
    _q4_serial_inputs,
    _scalar_rows,
)


def test_mixed_selection_never_enters_guarded_assembly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anyfesolver.assembly as assembly

    model, displacement = _q4_serial_inputs()
    ids = list(model.mesh.elements)

    def forbidden(*args, **kwargs):
        raise AssertionError("native-order recovery must not enter assembly")

    monkeypatch.setattr(assembly, "_compute_stresses_under_lease", forbidden)
    # Global output and small selections keep the native per-element order.
    rows, report = recover_element_stresses_with_report(
        model,
        displacement,
        return_global=True,
        resource_config=ResourceConfig(recovery_threads=1),
    )
    assert report.metadata["q4_planar_batch_route"] == "not_attempted"
    _assert_identical(rows, _scalar_rows(model, displacement, ids, True))
    small, small_report = recover_element_stresses_with_report(
        model,
        displacement,
        RecoveryConfig(element_ids=ids[:127]),
        resource_config=ResourceConfig(recovery_threads=1),
    )
    assert small_report.metadata.get("q4_planar_batch_route", "not_attempted") == (
        "not_attempted"
    )
    _assert_identical(small, _scalar_rows(model, displacement, ids[:127], False))

    from anyfesolver.elements import ShellElement

    first = model.mesh.elements[ids[0]]
    extra = max(ids) + 1
    model.add_element(
        extra,
        ShellElement(extra, list(first.node_ids[:3]), first.material_name),
    )
    mixed, report = recover_element_stresses_with_report(model, displacement)
    assert report.metadata["recovery_backend"] == "scalar_serial"
    assert report.metadata["q4_planar_batch_route"] == "not_attempted"
    _assert_identical(mixed, _scalar_rows(model, displacement, [*ids, extra], False))


def test_hybrid_s4_and_q4_selection_preserves_order_and_native_q4_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anyfesolver import assembly
    from anyfesolver.elements import LegacyQ4DeprecationWarning, ShellElement

    model, u = _q4_serial_inputs()
    ids = list(model.mesh.elements)
    with pytest.warns(LegacyQ4DeprecationWarning):
        for element_id in ids[:100]:
            q4 = model.mesh.elements[element_id]
            new_id = element_id + max(ids)
            model.add_element(
                new_id,
                ShellElement(
                    new_id,
                    list(q4.node_ids),
                    q4.material_name,
                    thickness=q4.thickness,
                ),
            )

    def forbidden(*args, **kwargs):
        raise AssertionError("hybrid recovery entered the pure Q4 path")

    monkeypatch.setattr(assembly, "_compute_stresses_under_lease", forbidden)
    rows, report = recover_element_stresses_with_report(model, u)
    assert report.metadata["eligible_element_count"] == 100
    assert report.metadata["fallback_element_count"] == len(ids)
    assert report.metadata["q4_planar_batch_route"] == "not_attempted"
    assert list(rows) == list(model.mesh.elements)
    _assert_identical(
        {i: rows[i] for i in ids}, _scalar_rows(model, u, ids, False)
    )
    legacy_ids = list(rows)[len(ids):]
    comparison = _benchmark_module()._compare_recoveries(
        _scalar_rows(model, u, legacy_ids, False),
        {i: rows[i] for i in legacy_ids},
        exact=False,
    )
    assert comparison["ok"], comparison

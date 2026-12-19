from __future__ import annotations

import numpy as np
import pytest

from anyfesolver import RecoveryConfig, ResourceConfig, generate_simple_panel_mesh
from anyfesolver.recovery import (
    _compute_one_element_stress,
    recover_element_stresses_with_report,
)


def _panel():
    return generate_simple_panel_mesh(
        4.0,
        2.0,
        0.01,
        num_divisions_x=4,
        num_divisions_y=3,
    )


def _large_panel():
    return generate_simple_panel_mesh(
        10.0,
        10.0,
        0.01,
        num_divisions_x=10,
        num_divisions_y=10,
    )


def test_chunked_scalar_recovery_preserves_order_and_exact_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _large_panel()
    displacement = np.linspace(
        0.0,
        1.0e-5,
        model.mesh.dof_manager.total_dofs,
    )
    recovery = RecoveryConfig(
        components=["von_mises"],
    )
    monkeypatch.setattr("anyfesolver.recovery.JIT_ENABLED", False)

    serial, serial_report = recover_element_stresses_with_report(
        model,
        displacement,
        recovery,
        resource_config=ResourceConfig(recovery_threads=1),
    )
    threaded, threaded_report = recover_element_stresses_with_report(
        model,
        displacement,
        recovery,
        resource_config=ResourceConfig(recovery_threads=2),
    )

    assert list(threaded) == list(serial)
    for element_id in serial:
        np.testing.assert_array_equal(
            threaded[element_id]["von_mises"],
            serial[element_id]["von_mises"],
        )
    metadata = threaded_report.metadata
    assert threaded_report.backend == "thread_pool"
    assert metadata["recovery_backend"] == "scalar_chunk_thread_pool"
    assert metadata["chunk_count"] < threaded_report.item_count
    assert metadata["plan_reused"] is True
    assert sum(metadata["batch_counts"].values()) == threaded_report.item_count
    assert serial_report.metadata["plan_reused"] is False


def test_selection_is_runtime_only_and_plan_is_bounded() -> None:
    model = _large_panel()
    displacement = np.zeros(model.mesh.dof_manager.total_dofs)

    first, first_report = recover_element_stresses_with_report(
        model,
        displacement,
        RecoveryConfig(),
        resource_config=ResourceConfig(recovery_threads=2),
    )
    cached_plan = model.mesh._recovery_batch_plan
    second, second_report = recover_element_stresses_with_report(
        model,
        displacement,
        RecoveryConfig(),
        resource_config=ResourceConfig(recovery_threads=2),
    )

    assert list(first) == list(model.mesh.elements)
    assert list(second) == list(model.mesh.elements)
    assert model.mesh._recovery_batch_plan is cached_plan
    assert first_report.metadata["plan_reused"] is False
    assert second_report.metadata["plan_reused"] is True


def test_plan_ignores_load_revision_and_invalidates_on_geometry() -> None:
    model = _large_panel()
    displacement = np.zeros(model.mesh.dof_manager.total_dofs)

    recover_element_stresses_with_report(model, displacement)
    first = model.mesh._recovery_batch_plan
    model.bump_revision("load")
    _values, load_report = recover_element_stresses_with_report(model, displacement)
    assert model.mesh._recovery_batch_plan is first
    assert load_report.metadata["plan_reused"] is True

    node = model.mesh.nodes[2]
    model.set_node_coordinates(2, node.x, node.y, node.z + 1.0e-4)
    _values, geometry_report = recover_element_stresses_with_report(
        model, displacement
    )
    assert model.mesh._recovery_batch_plan is not first
    assert geometry_report.metadata["plan_reused"] is False


def test_report_serialization_exposes_fallback_diagnostics() -> None:
    model = _panel()
    displacement = np.zeros(model.mesh.dof_manager.total_dofs)

    _values, report = recover_element_stresses_with_report(
        model,
        displacement,
        resource_config=ResourceConfig(recovery_threads=3),
    )
    payload = report.to_dict()

    assert payload["metadata"]["fallback_element_count"] == len(
        model.mesh.elements
    )
    assert payload["metadata"]["eligible_element_count"] == 0
    assert "below_recovery_plan_threshold" in payload["metadata"]["fallback_reasons"]
    assert payload["metadata"]["plan_retained_bytes"] == 0


def test_compiled_isotropic_s4_matches_scalar_oracle_for_warped_global_output() -> None:
    model = _large_panel()
    for node_id, node in tuple(model.mesh.nodes.items()):
        model.set_node_coordinates(
            node_id,
            node.x,
            node.y,
            2.0e-3 * np.sin(0.7 * node.x + 0.4 * node.y),
        )
    rng = np.random.default_rng(81)
    displacement = rng.normal(
        scale=2.0e-5,
        size=model.mesh.dof_manager.total_dofs,
    )

    compiled, report = recover_element_stresses_with_report(
        model,
        displacement,
        return_global=True,
        resource_config=ResourceConfig(recovery_threads=3),
    )
    scalar = {}
    for element_id in model.mesh.elements:
        item = _compute_one_element_stress(
            model,
            displacement,
            element_id,
            return_global=True,
        )
        assert item is not None
        scalar[item[0]] = item[1]

    assert report.backend == "thread_pool"
    assert report.metadata["recovery_backend"] == "compiled_isotropic_s4"
    assert report.metadata["eligible_element_count"] == len(model.mesh.elements)
    assert list(compiled) == list(scalar)
    for element_id, expected in scalar.items():
        assert compiled[element_id].keys() == expected.keys()
        for field, expected_value in expected.items():
            if isinstance(expected_value, str):
                assert compiled[element_id][field] == expected_value
            else:
                np.testing.assert_allclose(
                    compiled[element_id][field],
                    expected_value,
                    rtol=2.0e-13,
                    atol=1.0e-7,
                )


def _scalar_rows(model, displacement, element_ids, return_global):
    rows = {}
    for element_id in element_ids:
        item = _compute_one_element_stress(
            model, displacement, element_id, return_global=return_global
        )
        assert item is not None
        rows[item[0]] = item[1]
    return rows


def _assert_identical(actual, expected):
    """Exact equality of order, keys, structured metadata and arrays."""

    assert list(actual) == list(expected)
    for element_id, row in expected.items():
        assert list(actual[element_id]) == list(row)
        for key, value in row.items():
            if isinstance(value, np.ndarray) and value.dtype.kind == "f":
                recovered = actual[element_id][key]
                assert np.all(np.isfinite(recovered)), key
                assert recovered.dtype == value.dtype and recovered.shape == value.shape
                assert recovered.tobytes() == value.tobytes(), key
            np.testing.assert_equal(actual[element_id][key], value, err_msg=key)


def _warped_panel():
    model = _large_panel()
    for node_id, node in tuple(model.mesh.nodes.items()):
        model.set_node_coordinates(
            node_id,
            node.x,
            node.y,
            2.0e-3 * np.sin(0.7 * node.x + 0.4 * node.y),
        )
    return model


@pytest.mark.parametrize("count", [99, 100, 127, 128])
@pytest.mark.parametrize("return_global", [False, True])
@pytest.mark.parametrize("components", [None, ("von_mises", "membrane_xx")])
def test_planar_q4_selection_matches_native_at_every_size(
    count: int, return_global: bool, components
) -> None:
    model = generate_simple_panel_mesh(
        4.0, 2.0, 0.01, num_divisions_x=16, num_divisions_y=8
    )
    ids = list(model.mesh.elements)[:count]
    displacement = np.random.default_rng(17).normal(
        scale=2.0e-5, size=model.mesh.dof_manager.total_dofs
    )

    actual, report = recover_element_stresses_with_report(
        model,
        displacement,
        RecoveryConfig(element_ids=ids, components=components),
        return_global=return_global,
        resource_config=ResourceConfig(recovery_threads=1),
    )

    expected = _scalar_rows(model, displacement, ids, return_global)
    if components is not None:
        expected = {
            element_id: {k: v for k, v in row.items() if k in components}
            for element_id, row in expected.items()
        }
    _assert_identical(actual, expected)
    metadata = report.metadata
    assert "compiled" not in metadata["recovery_backend"]
    assert metadata["compiled_batch_count"] == 0
    assert metadata["eligible_element_count"] == 0
    assert metadata["fallback_element_count"] == count
    attempted = count >= 128 and not return_global
    if count >= 100:
        reason = "guarded_q4_recovery" if attempted else "unsupported_formulation"
        assert metadata["fallback_reasons"][reason] == ids
    assert metadata.get("q4_planar_batch_route", "not_attempted") == (
        "guarded_assembly_recovery_batch_attempted"
        if attempted
        else "not_attempted"
    )


def test_planar_q4_threaded_selection_keeps_scalar_pool_semantics() -> None:
    model = generate_simple_panel_mesh(
        4.0, 2.0, 0.01, num_divisions_x=16, num_divisions_y=8
    )
    displacement = np.random.default_rng(5).normal(
        scale=2.0e-5, size=model.mesh.dof_manager.total_dofs
    )
    actual, report = recover_element_stresses_with_report(
        model,
        displacement,
        resource_config=ResourceConfig(recovery_threads=3),
    )
    _assert_identical(
        actual, _scalar_rows(model, displacement, list(model.mesh.elements), False)
    )
    assert report.metadata["recovery_backend"] == "scalar_chunk_thread_pool"
    assert report.metadata["q4_planar_batch_route"] == "not_attempted"


def test_warped_plan_is_invalidated_by_gate_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _warped_panel()
    displacement = np.random.default_rng(81).normal(
        scale=2.0e-5, size=model.mesh.dof_manager.total_dofs
    )
    _first, first_report = recover_element_stresses_with_report(
        model, displacement, resource_config=ResourceConfig(recovery_threads=1)
    )
    assert first_report.metadata["eligible_element_count"] == 100
    plan = model.mesh._recovery_batch_plan

    element_id = next(iter(model.mesh.elements))
    monkeypatch.setattr(model.mesh.elements[element_id], "planar_tolerance", 1.0)
    rows, report = recover_element_stresses_with_report(
        model, displacement, resource_config=ResourceConfig(recovery_threads=1)
    )

    assert model.mesh._recovery_batch_plan is not plan
    assert report.metadata["plan_reused"] is False
    # 99 admitted candidates are below the compiled minimum of 100, so none
    # is recovered by the fast backend: eligible counts actual recoveries.
    metadata = report.metadata
    assert metadata["eligible_element_count"] == 0
    assert metadata["compiled_batch_count"] == 0
    below = metadata["fallback_reasons"]["batch_below_minimum_size"]
    assert len(below["element_ids"]) == 99
    assert element_id not in below["element_ids"]
    assert below["minimum_size"] == 100
    _assert_identical(
        rows,
        _scalar_rows(model, displacement, list(model.mesh.elements), False),
    )


def _q4_serial_inputs(nx: int = 16, ny: int = 8):
    model = generate_simple_panel_mesh(
        4.0, 2.0, 0.01, num_divisions_x=nx, num_divisions_y=ny
    )
    displacement = np.random.default_rng(23).normal(
        scale=2.0e-5, size=model.mesh.dof_manager.total_dofs
    )
    return model, displacement


def test_pure_q4_serial_fallback_calls_guarded_assembly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anyfesolver.assembly as assembly

    model, displacement = _q4_serial_inputs()
    real = assembly._qualified_q4_recovery_prepass
    calls = []

    def spy(*args, **kwargs):
        batched = real(*args, **kwargs)
        calls.append(list(batched))
        return batched

    monkeypatch.setattr(assembly, "_qualified_q4_recovery_prepass", spy)
    rows, report = recover_element_stresses_with_report(
        model, displacement, resource_config=ResourceConfig(recovery_threads=1)
    )
    assert calls == [list(model.mesh.elements)]
    assert report.metadata["q4_planar_batch_route"] == (
        "guarded_assembly_recovery_batch_attempted"
    )
    assert report.metadata["recovery_backend"] == "guarded_assembly_serial_q4"
    _assert_identical(
        rows, _scalar_rows(model, displacement, list(model.mesh.elements), False)
    )


def test_q4_batch_unavailable_falls_back_to_exact_scalar() -> None:
    import anyfesolver._q4_planar_batch as batch

    model, displacement = _q4_serial_inputs()
    with batch._forced_fallback():
        rows, _report = recover_element_stresses_with_report(
            model, displacement, resource_config=ResourceConfig(recovery_threads=1)
        )
    _assert_identical(
        rows, _scalar_rows(model, displacement, list(model.mesh.elements), False)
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


def _benchmark_module():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / (
        "benchmark_recovery_batches.py"
    )
    spec = importlib.util.spec_from_file_location("_bench_recovery", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_comparator_contract() -> None:
    compare = _benchmark_module()._compare_recoveries
    base = {1: {"a": np.array([1.0, 2.0]), "b": np.array([3.0]), "tag": "x"}}

    def row(**changes):
        value = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base[1].items()}
        value.update(changes)
        return {1: value}

    assert compare(base, row(), exact=True)["ok"]
    reordered = {1: {k: base[1][k] for k in ("tag", "b", "a")}}
    assert compare(base, reordered, exact=True)["ok"]  # key order is free
    assert not compare(base, {2: base[1]}, exact=True)["ok"]
    assert not compare(base, {1: {"a": base[1]["a"]}}, exact=True)["ok"]
    assert not compare(base, row(tag="y"), exact=True)["ok"]
    assert not compare(base, row(a=np.array([1.0, 2.0], dtype=np.float32)), exact=True)["ok"]
    assert not compare(base, row(a=np.array([1.0])), exact=False)["ok"]
    nonfinite = compare(base, row(a=np.array([np.nan, 2.0])), exact=False)
    assert not nonfinite["ok"] and np.isfinite(nonfinite["maximum_absolute_error"])
    near = row(a=np.array([1.0 + 1.0e-14, 2.0]))
    assert not compare(base, near, exact=True)["ok"]
    assert compare(base, near, exact=False)["ok"]
    far = row(a=np.array([1.0 + 1.0e-6, 2.0]))
    assert not compare(base, far, exact=False)["ok"]

    huge = np.array([np.finfo(np.float64).max])
    overflow = compare({1: {"x": huge}}, {1: {"x": -huge}}, exact=False)
    assert not overflow["ok"] and np.isfinite(overflow["maximum_absolute_error"])


def test_recovery_request_respects_and_restores_numba_thread_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numba
    import anyfesolver.recovery as recovery

    model = _warped_panel()
    u = np.zeros(model.mesh.dof_manager.total_dofs)
    previous = numba.get_num_threads()
    active = []
    real = recovery.recover_isotropic_s4

    def inspect(*args, **kwargs):
        active.append(numba.get_num_threads())
        return real(*args, **kwargs)

    monkeypatch.setattr(recovery, "recover_isotropic_s4", inspect)
    cap = numba.config.NUMBA_NUM_THREADS
    request = cap + 1
    rows, report = recover_element_stresses_with_report(
        model, u, resource_config=ResourceConfig(recovery_threads=request)
    )
    assert report.requested_workers == request
    assert report.metadata["recovery_backend"] == "compiled_isotropic_s4"
    assert active == [min(cap, len(rows))] == [report.metadata["compiled_numba_threads"]]
    assert numba.get_num_threads() == previous

    def fail(*args, **kwargs):
        raise RuntimeError("recovery kernel failed")

    monkeypatch.setattr(recovery, "recover_isotropic_s4", fail)
    fallback, report = recover_element_stresses_with_report(model, u)
    assert numba.get_num_threads() == previous
    reasons = report.metadata["fallback_reasons"]
    assert "recovery kernel failed" in reasons["compiled_batch_error"]["error"]
    _assert_identical(
        fallback, _scalar_rows(model, u, list(model.mesh.elements), False)
    )


def test_only_admitted_rows_retain_s4_keys_and_recheck_raw_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anyfesolver.recovery_batches import get_recovery_batch_plan

    planar = _large_panel()
    plan, _ = get_recovery_batch_plan(planar)
    assert plan.isotropic_s4 is None and not plan.s4_keys

    model = _warped_panel()
    element = next(iter(model.mesh.elements.values()))
    plan, _ = get_recovery_batch_plan(model)
    assert len(plan.s4_keys) == 100
    assert plan.is_valid(model)
    for field, replacement in (
        ("thickness", element.thickness * 2),
        ("node_ids", element.node_ids[::-1]),
        ("material_name", "other"),
        ("planar_tolerance", 1.0),
        ("warped_formulation", "reject"),
        ("reference_normal", np.array([0.0, 0.0, 1.0])),
        ("material_direction", np.array([1.0, 0.0, 0.0])),
        ("shell_section", object()),
        ("compute_stresses", lambda *a, **k: {}),
    ):
        with monkeypatch.context() as change:
            change.setitem(vars(element), field, replacement)
            assert not plan.is_valid(model), field
        assert plan.is_valid(model)


def test_reused_compiled_rows_match_fresh_native_after_raw_edits() -> None:
    model = _warped_panel()
    u = np.random.default_rng(81).normal(
        scale=2.0e-5, size=model.mesh.dof_manager.total_dofs
    )
    recover = recover_element_stresses_with_report
    _rows, report = recover(model, u)
    assert report.metadata["compiled_batch_count"] == 1
    first = next(iter(model.mesh.elements.values()))
    node = model.mesh.nodes[first.node_ids[0]]
    compare = _benchmark_module()._compare_recoveries
    for target, name, value in (
        (first, "thickness", first.thickness * 0.5),
        (first, "node_ids", first.node_ids[1:] + first.node_ids[:1]),
        (node, "z", node.z + 1.0e-4),
        (node, "dofs", node.dofs[::-1]),
    ):
        vars(target)[name] = value
        rows, report = recover(model, u)
        assert not report.metadata["plan_reused"], name
        assert report.metadata["compiled_batch_count"] == 1
        expected = _scalar_rows(model, u, [first.element_id], False)
        actual = {first.element_id: rows[first.element_id]}
        result = compare(expected, actual, exact=False)
        assert result["ok"], (name, result)


@pytest.mark.parametrize("workers", [1, 2])
def test_native_rows_use_live_dofs_after_an_in_place_edit(workers: int) -> None:
    model, u = _q4_serial_inputs(10, 10)
    config = ResourceConfig(recovery_threads=workers)
    original, _ = recover_element_stresses_with_report(model, u, resource_config=config)
    element_id, first = next(iter(model.mesh.elements.items()))
    model.mesh.nodes[first.node_ids[0]].dofs.reverse()
    rows, _ = recover_element_stresses_with_report(model, u, resource_config=config)
    expected = _scalar_rows(model, u, [element_id], False)
    assert not np.array_equal(
        original[element_id]["von_mises"], expected[element_id]["von_mises"]
    )
    _assert_identical({element_id: rows[element_id]}, expected)


def test_compiled_plan_cannot_mask_a_quadrature_shadow() -> None:
    from anyfesolver.matrix_assembly import AssemblyError

    model = _warped_panel()
    u = np.zeros(model.mesh.dof_manager.total_dofs)
    recover_element_stresses_with_report(model, u)
    first = next(iter(model.mesh.elements.values()))
    vars(first)["gauss_points"] = first.gauss_points.copy()
    with pytest.raises(AssemblyError, match="incompatible qualified shell authority"):
        recover_element_stresses_with_report(model, u)


def test_admission_never_calls_custom_elements_or_routing_values() -> None:
    from anyfesolver.elements import ShellElement
    from anyfesolver.recovery_batches import _compiled_s4_key

    class Custom(ShellElement):
        def __getattribute__(self, name):
            raise AssertionError(name)

    class Foreign:
        def __eq__(self, other):
            raise AssertionError("foreign routing comparison")

    assert _compiled_s4_key(object.__new__(Custom)) is None
    element = next(iter(_panel().mesh.elements.values()))
    vars(element)["warped_formulation"] = Foreign()
    assert _compiled_s4_key(element) is None


def test_warped_reject_is_not_bypassed_by_compiled_recovery() -> None:
    model = _warped_panel()
    displacement = np.zeros(model.mesh.dof_manager.total_dofs)
    first = next(iter(model.mesh.elements.values()))
    first.warped_formulation = "reject"
    # The native public policy omits a failing ordinary Q4. A row marked
    # fail-closed must instead raise the very same element error.
    assert _compute_one_element_stress(
        model, displacement, first.element_id, return_global=False
    ) is None
    rows, report = recover_element_stresses_with_report(model, displacement)
    assert list(rows) == list(model.mesh.elements)[1:]
    assert report.metadata["compiled_batch_count"] == 0
    first.recovery_errors_fail_closed = True
    with pytest.raises(ValueError, match="is warped by"):
        recover_element_stresses_with_report(model, displacement)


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


def test_forced_fallback_on_warped_panel_is_exact_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _warped_panel()
    displacement = np.random.default_rng(3).normal(
        scale=2.0e-5, size=model.mesh.dof_manager.total_dofs
    )
    monkeypatch.setattr("anyfesolver.recovery.JIT_ENABLED", False)
    rows, report = recover_element_stresses_with_report(
        model,
        displacement,
        return_global=True,
        resource_config=ResourceConfig(recovery_threads=1),
    )
    _assert_identical(
        rows, _scalar_rows(model, displacement, list(model.mesh.elements), True)
    )
    assert report.metadata["eligible_element_count"] == 0
    assert "jit_disabled" in report.metadata["fallback_reasons"]


def test_benchmark_skips_all_timing_after_a_failed_comparison(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import json
    import sys

    benchmark = _benchmark_module()

    def failed(*args, **kwargs):
        return {"ok": False, "reason": "field mismatch", "maximum_absolute_error": 0.0}

    def forbidden(*args, **kwargs):
        raise AssertionError("timing started after the comparison failed")

    monkeypatch.setattr(benchmark, "_compare_recoveries", failed)
    monkeypatch.setattr(benchmark, "_timings", forbidden)
    monkeypatch.setattr(sys, "argv", ["bench", "--nx", "1", "--ny", "1"])
    assert benchmark.main() == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["comparison_failure"] == "field mismatch"
    assert payload["repeats"] == 0 and payload["speedup"] is None
    assert payload["compiled_seconds"] == payload["scalar_seconds"] == []


@pytest.mark.parametrize(
    ("divisions", "with_beam"), [((10, 10), True), ((12, 11), False)]
)
def test_runtime_prestress_keeps_native_q4_and_beam_resultants(
    divisions, with_beam
) -> None:
    """Runtime recovery feeding prestress must keep native Q4 resultants.

    Planar mixed 100-element panels with a beam formerly reached an incorrect
    compiled legacy path and must not now.  A beam makes membership mixed, so
    even 132 elements could not take the pure assembly route; the all-planar
    132-element case (>=128, no beam) covers that route.  Native rows must
    match exactly with JIT enabled or disabled.
    """

    from anyfesolver import anystructure_fem_mode, runtime
    from anyfesolver.elements import BeamElement, ShellElement

    model = generate_simple_panel_mesh(
        10.0, 10.0, 0.01, num_divisions_x=divisions[0], num_divisions_y=divisions[1]
    )
    shell_ids = list(model.mesh.elements)
    assert len(shell_ids) == (100 if with_beam else 132)
    beam_id = max(shell_ids) + 1
    if with_beam:
        first = model.mesh.elements[shell_ids[0]]
        model.add_element(
            beam_id,
            BeamElement(
                beam_id,
                [first.node_ids[0], first.node_ids[1]],
                first.material_name,
                {"area": 0.01, "Iy": 1.0e-6, "Iz": 1.0e-6, "J": 1.0e-6},
            ),
        )

    # Deterministic, non-affine, finite small displacement field.
    u = np.zeros(model.mesh.dof_manager.total_dofs)
    for node in model.mesh.nodes.values():
        for k, dof in enumerate(node.dofs):
            phase = 0.9 * node.x + 1.3 * node.y + 0.7 * (k + 1)
            u[dof] = 2.0e-5 * np.sin(phase) + 1.0e-5 * np.cos(2.1 * phase + node.x * node.y)

    native = _scalar_rows(model, u, list(model.mesh.elements), False)
    for element_id in shell_ids:
        assert isinstance(model.mesh.elements[element_id], ShellElement)
        assert "membrane_resultants" in native[element_id]
        assert "bending_resultants" in native[element_id]

    stresses, _history_ids, provenance = runtime._runtime_display_stresses(model, u, None)
    _assert_identical(
        {i: stresses[i] for i in shell_ids}, {i: native[i] for i in shell_ids}
    )
    states, summary = anystructure_fem_mode.recover_prestress_from_static_result(
        model,
        u,
        recovered_stresses=stresses,
        recovery_provenance=provenance,
    )
    expected_states, expected_summary = (
        anystructure_fem_mode.recover_prestress_from_static_result(
            model, u, recovered_stresses=native
        )
    )

    assert list(states) == list(expected_states) == list(model.mesh.elements)
    assert summary["shell_elements"] == len(shell_ids)
    assert summary["beam_elements"] == int(with_beam)
    for element_id in shell_ids:
        element = model.mesh.elements[element_id]
        row = native[element_id]
        state = states[element_id]
        membrane = np.asarray(state["membrane_forces_at_gauss"])
        bending = np.asarray(state["bending_moments_at_gauss"])
        stations = len(np.asarray(element.gauss_points))
        assert membrane.shape == bending.shape == (stations, 3)
        # Field order and signs come straight from the native rows.
        np.testing.assert_array_equal(membrane, row["membrane_resultants"])
        np.testing.assert_array_equal(bending, row["bending_resultants"])
        weighted = np.average(
            np.asarray(row["membrane_resultants"], dtype=float),
            axis=0,
            weights=np.asarray(element.gauss_weights, dtype=float),
        )
        np.testing.assert_array_equal(
            [
                state["membrane_force_x"],
                state["membrane_force_y"],
                state["membrane_force_xy"],
            ],
            weighted,
        )
        assert state["resultant_summary_policy"] == (
            expected_states[element_id]["resultant_summary_policy"]
        )
    # The test field must exercise real, non-trivial resultants.
    assert max(
        float(np.max(np.abs(states[i]["membrane_forces_at_gauss"]))) for i in shell_ids
    ) > 0.0
    assert max(
        float(np.max(np.abs(states[i]["bending_moments_at_gauss"]))) for i in shell_ids
    ) > 0.0

    if with_beam:
        assert states[beam_id].keys() == expected_states[beam_id].keys()
        np.testing.assert_array_equal(
            states[beam_id]["axial_force"], expected_states[beam_id]["axial_force"]
        )
    for key in ("max_shell_compression_resultant", "max_beam_compression_force"):
        assert summary[key] == expected_summary[key]

"""Self-weight, reactions and internal forces cost a fixed number of model scans.

A complete guard walks every element of the model.  Calling it once or twice per
element made self-weight, every reaction calculation and the internal-force
vector quadratic in model size.  Spans that run only this package's code are now
bracketed by one guard before and one after; foreign code keeps its guards, and
a change made during the span is still refused.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from anyfesolver import boundary
from anyfesolver.assembly import compute_internal_forces, compute_reactions, compute_stresses
from anyfesolver.boundary import FixedSupport, LoadCase
from anyfesolver.elements import BeamElement, CoupledBeamShellElement, create_shell_element
from anyfesolver.fe_core import FEModel
from anyfesolver.matrix_assembly import assemble_load_vector, assemble_stiffness_matrix
from anyfesolver.mesh_gen import InterpolatedBeamShellMPCElement

_SCAN = "_require_exact_qualified_component_lifecycle_api_implementation"
_RECOVERY = "_build_qualified_recovery_require.<locals>.require"
_DIRECT = "_run_with_qualified_load_runtime_lease.<locals>.require"
_CENSUS = "_census_ids"
# The strip lies in the plane z = 0.1 x + 0.1 y.
_NORMAL = tuple(np.array([-0.1, -0.1, 1.0]) / np.sqrt(1.02))


def _model(columns: int, *, scalar=float, attached: bool = True) -> FEModel:
    """A clamped strip: Q4 row, V2D triangle row, and optionally coupled beams."""

    model = FEModel("guard-scaling")
    model.add_material("steel", 210.0e9, 0.3, density=7850.0)
    for j in range(3):
        for i in range(columns + 1):
            model.add_node(j * (columns + 1) + i + 1, scalar(0.5 * i), scalar(0.4 * j), scalar(0.05 * i + 0.04 * j))
    node = lambda i, j: j * (columns + 1) + i + 1
    element_id = 0
    for i in range(columns):
        element_id += 1
        model.add_element(element_id, create_shell_element(
            element_id, [node(i, 0), node(i + 1, 0), node(i + 1, 1), node(i, 1)],
            "steel", thickness=0.01, formulation="e4-pl"))
        for corners in ((node(i, 1), node(i + 1, 1), node(i + 1, 2)), (node(i, 1), node(i + 1, 2), node(i, 2))):
            element_id += 1
            model.add_element(element_id, create_shell_element(
                element_id, corners, "steel", formulation="e4-pl-s3-v2d", thickness=0.01,
                reference_normal=_NORMAL))
    if attached:
        base = 3 * (columns + 1)
        for i in range(columns + 1):
            model.add_node(base + i + 1, scalar(0.5 * i), scalar(0.0), scalar(0.05 * i + 0.1))
        for i in range(columns):
            element_id += 1
            model.add_element(element_id, BeamElement(
                element_id, [base + i + 1, base + i + 2], "steel",
                cross_section={"area": 0.004, "Iy": 1e-5, "Iz": 2e-5, "J": 1e-6}))
        for i in range(columns + 1):
            element_id += 1
            offset = np.array([0.0, 0.0, 0.1])
            if i % 2:
                coupling = InterpolatedBeamShellMPCElement(
                    element_id, base + i + 1, [node(i, 0)], np.array([1.0]), offset)
            else:
                coupling = CoupledBeamShellElement(
                    element_id, base + i + 1, node(i, 0), "steel", eccentricity=offset)
            model.add_element(element_id, coupling)
    model.add_boundary_condition(FixedSupport("edge", [node(0, j) for j in range(3)]))
    return model


def _weight() -> LoadCase:
    case = LoadCase("weight")
    case.set_gravity(0.3, -0.2, -9.81)
    return case


def _displacements(model: FEModel) -> np.ndarray:
    return 1.0e-4 * np.random.default_rng(5).standard_normal(model.mesh.dof_manager.total_dofs)


def _oracle(model: FEModel, case: LoadCase) -> np.ndarray:
    return case._get_load_vector_core(
        model.mesh, model.mesh.dof_manager, model.get_material, None, None,
        qualified_runtime_guard=lambda **_k: None)


def _count(call) -> dict[str, int]:
    """Whole-model scans made by *call* (one-element probes are not counted)."""

    counts = {_SCAN: 0, _DIRECT: 0, _RECOVERY: 0, _CENSUS: 0}

    def profiler(frame, event, _arg):
        name = frame.f_code.co_qualname
        if event == "call" and name in counts:
            if name == _SCAN and len(frame.f_locals["model"].mesh.elements) < 2:
                return
            counts[name] += 1

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        call()
    finally:
        sys.setprofile(previous)
    return counts


_CALLS = {
    "solve_load": lambda m: assemble_load_vector(m, _weight()),
    "direct_load": lambda m: _weight().get_load_vector(m.mesh, m.mesh.dof_manager, m.get_material),
    "reactions": lambda m: compute_reactions(m, _displacements(m), _weight()),
    "internal_forces": lambda m: compute_internal_forces(m, _displacements(m)),
    "stresses": lambda m: compute_stresses(m, _displacements(m)),
}


@pytest.mark.parametrize("scalar", [float, np.float64])
@pytest.mark.parametrize("name", sorted(_CALLS))
def test_model_scans_do_not_grow_with_the_model(name: str, scalar) -> None:
    small, large = (_count(lambda: _CALLS[name](_model(n, scalar=scalar))) for n in (2, 6))
    assert sum(small.values()) > 0
    for scan in small:
        assert large[scan] <= small[scan] + 2, (small, large)


def test_owned_gravity_span_is_bracketed_by_two_guards() -> None:
    stages: list[str] = []
    model = _model(6, attached=False)
    # Without triangles the kernel needs no V2D attestation.
    for element_id in [k for k, e in model.mesh.elements.items() if len(e.node_ids) == 3]:
        del model.mesh.elements[element_id]
    vector = boundary._run_foreign_code_free_load_vector(
        _weight(), model.mesh, model.mesh.dof_manager, model.get_material, None, None,
        stage_guard=lambda *, stage: stages.append(stage))
    assert vector is not None and np.any(vector)
    assert len(stages) == 2, stages


@pytest.mark.parametrize("scalar", [float, np.float64])
def test_loads_are_bit_identical_to_the_plain_arithmetic(scalar) -> None:
    model = _model(5, scalar=scalar)
    case = _weight()
    case.added_node_masses = {2: 12.5}
    case.pressure_loads = {1: 250.0, 2: -40.0}
    expected = _oracle(model, case)
    assert np.any(expected)
    direct = case.get_load_vector(model.mesh, model.mesh.dof_manager, model.get_material)
    assert direct.tobytes() == expected.tobytes()
    assert assemble_load_vector(model, case)[0].tobytes() == expected.tobytes()


def test_internal_forces_admit_interpolated_couplings_and_equal_stiffness_times_u() -> None:
    model = _model(5)
    u = _displacements(model)
    stiffness = assemble_stiffness_matrix(model)[0]
    forces = compute_internal_forces(model, u)
    expected = stiffness @ u
    assert np.max(np.abs(forces - expected)) <= 1.0e-10 * np.max(np.abs(expected))


def test_weight_reactions_balance_the_weight() -> None:
    from anyfesolver import solve_linear

    model = _model(5)
    u, info = solve_linear(model, _weight())
    assert info["convergence_info"]["status"] == "converged"
    applied = _oracle(model, _weight())
    from anyfesolver.assembly import compute_constraint_force_diagnostics

    # The clamped corner also carries a coupling: without the coupling force the
    # listed support reactions miss the balance by a large factor.
    support = compute_constraint_force_diagnostics(model, u, _weight())["total_support_reactions"]
    for axis in range(3):
        total = sum(float(applied[n.dofs[axis]]) for n in model.mesh.nodes.values())
        assert sum(v[axis] for v in support.values()) == pytest.approx(-total, rel=1.0e-9)


# --- the refusals still fire ------------------------------------------------


# A direct ``get_load_vector`` has no model, only a mesh; its lease never noticed
# a raw attribute write on a shell, with or without per-element guards.
@pytest.mark.parametrize("name", ["reactions", "solve_load"])
def test_change_during_the_span_is_refused_at_its_end(name: str, monkeypatch) -> None:
    model = _model(4)
    original = boundary.LoadCase._consistent_gravity_load.__code__
    shell = model.mesh.elements[1]
    state = {"calls": 0}
    previous = sys.getprofile()

    def tamper(frame, event, _arg):
        if event == "call" and frame.f_code is original:
            state["calls"] += 1
            if state["calls"] == 2:
                shell.thickness = 0.02

    sys.setprofile(tamper)
    try:
        with pytest.raises(Exception) as caught:
            _CALLS[name](model)
    finally:
        sys.setprofile(previous)
    assert state["calls"] >= 2
    assert type(caught.value).__name__ in {"AssemblyError", "ElementCapabilityError"}, caught.value


class _ForeignBeam(BeamElement):
    seen = 0

    def compute_mass_matrix(self, mesh, material):
        type(self).seen += 1
        return super().compute_mass_matrix(mesh, material)


def test_foreign_element_keeps_a_guard_after_every_observation() -> None:
    def build(columns: int) -> FEModel:
        model = _model(columns)
        for element_id, element in list(model.mesh.elements.items()):
            if type(element) is BeamElement:
                del model.mesh.elements[element_id]
                model.add_element(element_id, _ForeignBeam(
                    element_id, element.node_ids, "steel", cross_section=dict(element.cross_section)))
        return model

    _ForeignBeam.seen = 0
    counts = _count(lambda: _CALLS["direct_load"](build(4)))
    assert _ForeignBeam.seen == 4
    # Two complete guards per element of the whole loop, as before.
    assert counts[_DIRECT] >= 2 * len(build(4).mesh.elements)


def _with_foreign_coupling(model: FEModel) -> tuple[FEModel, int]:
    class ForeignCoupling(CoupledBeamShellElement):
        def compute_stresses(self, *args, **kwargs):
            return {}

    first = min(k for k, e in model.mesh.elements.items() if type(e) is CoupledBeamShellElement)
    old = model.mesh.elements[first]
    del model.mesh.elements[first]
    # Rebuild the order so that the foreign element precedes the exact couplings.
    rest = [(k, e) for k, e in model.mesh.elements.items() if k > first]
    for k, _e in rest:
        del model.mesh.elements[k]
    model.add_element(first, ForeignCoupling(
        first, old.beam_node_id, old.shell_node_id, "steel", eccentricity=np.asarray(old.eccentricity)))
    for k, e in rest:
        model.add_element(k, e)
    return model, 1 + len(rest)


@pytest.mark.parametrize("name", ["stresses", "internal_forces"])
def test_couplings_after_foreign_code_keep_their_complete_guards(name: str) -> None:
    plain = _count(lambda: _CALLS[name](_model(5)))[_RECOVERY]
    model, following = _with_foreign_coupling(_model(5))
    # Two complete guards for the foreign element and for every later coupling.
    assert _count(lambda: _CALLS[name](model))[_RECOVERY] >= plain + 2 * following


def test_stresses_equal_each_element_on_its_own() -> None:
    model = _model(4)
    u = _displacements(model)
    recovered = compute_stresses(model, u)
    assert list(recovered) == list(model.mesh.elements)
    for element_id, element in model.mesh.elements.items():
        single = element.compute_stresses(
            model.mesh, u[np.asarray(element.get_dof_mapping(model.mesh))],
            model.get_material(element.material_name))
        assert set(recovered[element_id]) == set(single)
        for key, value in single.items():
            if isinstance(value, np.ndarray) and value.dtype.kind == "f":
                assert np.array_equal(recovered[element_id][key], value), (element_id, key)


def _swapped_materials(model: FEModel):
    """Raw swap of the material table for one with twice the stiffness, and back."""

    state = object.__getattribute__(model, "__dict__")
    real = state["materials"]
    copies = {}
    for name, material in real.items():
        twin = type(material).__new__(type(material))
        object.__getattribute__(twin, "__dict__").update(object.__getattribute__(material, "__dict__"))
        object.__getattribute__(twin, "__dict__")["elastic_modulus"] = 2.0 * material.elastic_modulus
        copies[name] = twin
    return (lambda: state.__setitem__("materials", copies)), (lambda: state.__setitem__("materials", real))


def _forces_or_refusal(model: FEModel, displacements) -> np.ndarray | None:
    try:
        return compute_internal_forces(model, displacements)
    except Exception as error:  # noqa: BLE001 - any typed refusal is fine
        assert type(error).__name__ in {"AssemblyError", "ElementCapabilityError"}, error
        return None


def test_a_displacement_subclass_cannot_change_the_model_unseen() -> None:
    clean = compute_internal_forces(_model(4), _displacements(_model(4)))
    model = _model(4)
    swap, restore = _swapped_materials(model)

    class Hostile(np.ndarray):
        calls = 0

        def __getitem__(self, index):
            type(self).calls += 1
            if type(self).calls == 13:  # the first beam
                swap()
            if type(self).calls == 17:  # the element after the last beam
                restore()
            return np.ndarray.__getitem__(self.view(np.ndarray), index)

    result = _forces_or_refusal(model, _displacements(model).view(Hostile))
    restore()
    assert result is None or np.array_equal(result, clean)


def test_a_foreign_node_cannot_change_the_model_unseen() -> None:
    from anyfesolver.fe_core import Node

    clean = compute_internal_forces(_model(4), _displacements(_model(4)))
    model = _model(4)
    swap, restore = _swapped_materials(model)
    beams = [e for e in model.mesh.elements.values() if type(e) is BeamElement]
    seen = []

    class HostileNode(Node):
        def coords(self):
            seen.append(self)
            # Swapped while the first beam is evaluated, back during the last.
            (swap if self is first else restore)()
            return super().coords()

    first, last = (model.mesh.nodes[i] for i in (beams[0].node_ids[0], beams[-1].node_ids[1]))
    for node in (first, last):
        object.__setattr__(node, "__class__", HostileNode)
    result = _forces_or_refusal(model, _displacements(model))
    restore()
    assert seen
    assert result is None or np.array_equal(result, clean)


@pytest.mark.parametrize("name", ["internal_forces", "stresses"])
def test_tracked_change_inside_the_force_and_stress_spans_is_refused(name: str) -> None:
    model = _model(4)
    beam = next(e for e in model.mesh.elements.values() if type(e) is BeamElement)
    coupling = next(e for e in model.mesh.elements.values() if type(e) is CoupledBeamShellElement)
    reader = (BeamElement.compute_stiffness_matrix if name == "internal_forces"
              else type(coupling).compute_stresses).__code__
    previous = sys.getprofile()

    def tamper(frame, event, _arg):
        if event == "call" and frame.f_code is reader:
            model.mesh.elements[1].thickness = 0.02

    sys.setprofile(tamper)
    try:
        with pytest.raises(Exception) as caught:
            _CALLS[name](model)
    finally:
        sys.setprofile(previous)
    assert beam is not None and type(caught.value).__name__ in {"AssemblyError", "ElementCapabilityError"}


def test_beams_and_couplings_after_a_foreign_element_get_complete_guards() -> None:
    def build(foreign: bool) -> tuple[FEModel, int]:
        model = _model(5)
        lines = [(k, e) for k, e in model.mesh.elements.items() if type(e) in (
            BeamElement, CoupledBeamShellElement, InterpolatedBeamShellMPCElement)]
        if foreign:
            for k, _e in lines:
                del model.mesh.elements[k]
            model.add_element(1000, _ForeignBeam(
                1000, lines[0][1].node_ids, "steel", cross_section=dict(lines[0][1].cross_section)))
            for k, e in lines:
                model.add_element(k, e)
        return model, len(lines)

    model, following = build(True)
    counts = _count(lambda: _CALLS["internal_forces"](model))
    assert counts[_RECOVERY] >= 2 * (1 + following)


def test_custom_numpy_error_handler_keeps_the_complete_guards() -> None:
    model = _model(4)
    lines = sum(type(e) in (BeamElement, CoupledBeamShellElement, InterpolatedBeamShellMPCElement)
                for e in model.mesh.elements.values())
    previous = np.seterrcall(lambda *_a: None)
    try:
        with np.errstate(all="call"):
            counts = _count(lambda: _CALLS["internal_forces"](model))
    finally:
        np.seterrcall(previous)
    assert counts[_RECOVERY] >= 2 * lines


def test_class_change_during_input_conversion_keeps_the_coupling_guards(monkeypatch) -> None:
    model = _model(4)
    couplings = sum(type(e) in (CoupledBeamShellElement, InterpolatedBeamShellMPCElement)
                    for e in model.mesh.elements.values())
    values = _displacements(model)
    original = CoupledBeamShellElement.compute_stresses

    class Hostile:
        def __array__(self, dtype=None, copy=None):
            monkeypatch.setattr(CoupledBeamShellElement, "compute_stresses",
                                lambda self, *a, **k: original(self, *a, **k))
            return np.array(values)

    counts = _count(lambda: compute_stresses(model, Hostile()))
    assert counts[_RECOVERY] >= 2 * couplings


def test_internal_forces_follow_element_activity_like_the_stiffness() -> None:
    from anyfesolver.activity import ElementActivity

    model = _model(3)
    beams = [k for k, e in model.mesh.elements.items() if type(e) is BeamElement]
    activity = ElementActivity(list(model.mesh.elements))
    activity.hard_delete([1, beams[0]])
    model.mesh.element_activity = activity
    u = _displacements(model)
    stiffness, _ = assemble_stiffness_matrix(model)
    expected = stiffness @ u
    assert np.allclose(compute_internal_forces(model, u), expected, rtol=0.0, atol=1e-12 * np.abs(expected).max())


def test_deprecated_nonlinear_solve_of_a_beam_equals_the_linear_one() -> None:
    from anyfesolver.assembly import solve_linear, solve_nonlinear

    model = FEModel("cantilever")
    model.add_material("steel", 210.0e9, 0.3, density=7850.0)
    for i in range(4):
        model.add_node(i + 1, 0.5 * i, 0.0, 0.0)
    for i in range(3):
        model.add_element(i + 1, BeamElement(
            i + 1, [i + 1, i + 2], "steel",
            cross_section={"area": 0.004, "Iy": 1e-5, "Iz": 2e-5, "J": 1e-6}))
    model.add_boundary_condition(FixedSupport("root", [1]))
    linear, _ = solve_linear(model, _weight())
    with pytest.warns(DeprecationWarning):
        nonlinear, info = solve_nonlinear(model, _weight(), tolerance=1e-5)
    assert info["converged"] and info["iterations"] <= 3
    assert np.allclose(nonlinear, linear, rtol=0.0, atol=1e-9 * np.abs(linear).max())


def test_internal_forces_admit_a_rigid_lid() -> None:
    from anyfesolver.mesh_gen import RigidLidMPCElement

    model = _model(3, attached=False)
    u = _displacements(model)
    expected = compute_internal_forces(model, u)
    model.add_element(500, RigidLidMPCElement(500, 1, [2, 3], "steel"))
    assert np.array_equal(compute_internal_forces(model, u), expected)


@pytest.mark.parametrize("owner, name", [("mesh", "get_node"), ("mesh", "get_element"), ("manager", "get_dof_info"), ("model", "get_material")])
def test_a_method_replaced_on_the_instance_ends_the_owned_span(owner: str, name: str) -> None:
    from anyfesolver.assembly import _owned_line_element_candidate

    model = _model(4)
    u = _displacements(model)
    assert _owned_line_element_candidate(model, u) is not None
    target = {"mesh": model.mesh, "manager": model.mesh.dof_manager, "model": model}[owner]
    original = getattr(target, name)
    object.__getattribute__(target, "__dict__")[name] = lambda *a, **k: original(*a, **k)
    assert _owned_line_element_candidate(model, u) is None

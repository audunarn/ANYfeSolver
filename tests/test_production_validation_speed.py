"""Mesh-quality validation reads plain Q4 coordinates without the runtime guards."""
import sys

import numpy as np
import pytest

from anyfesolver import FEModel, create_shell_element, validate_production_model
from anyfesolver import validation as V


def _plate(n=3):
    """n x n slightly warped, irregular Q4 cells; one badly stretched row."""
    model = FEModel("validation-speed")
    model.add_material("steel", 210.0e9, 0.3, density=7850.0, yield_stress=355.0e6)
    rng = np.random.default_rng(5)
    for j in range(n+1):
        for i in range(n+1):
            x, y, z = rng.uniform(-.05, .05, 3)
            model.add_node(1+i+j*(n+1), i+x, (40.*j if j == n else j)+y, .4*z)
    for j in range(n):
        for i in range(n):
            a, eid = 1+i+j*(n+1), 1+i+j*n
            model.add_element(eid, create_shell_element(eid, [a, a+1, a+n+2, a+n+1], "steel", thickness=.01))
    return model


def _validated(model):
    """Guard runs outside the stiffness check that validation makes on small models."""
    calls = 0

    def profiler(frame, event, arg):
        nonlocal calls
        if event != "call" or frame.f_code.co_name != "boundary_guard":
            return
        caller = frame.f_back
        while caller is not None and caller.f_code.co_name != "assemble_stiffness_matrix":
            caller = caller.f_back
        calls += caller is None

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        report = validate_production_model(model, analysis_type="linear_static")
    finally:
        sys.setprofile(previous)
    return calls, repr(report)


def test_a_plain_mesh_is_measured_without_a_guard_per_coordinate():
    calls, report = _validated(_plate())
    assert calls == 0
    assert "MESH002" in report  # the stretched row is still reported


def _node_field(name, value):
    def change(model):
        object.__setattr__(model.mesh.nodes[1], name, value)
    return change


def _drop_node(model):
    dict.__delitem__(model.mesh.nodes, 1)


def _foreign_node(model):
    class Foreign:
        x = y = z = 0.
    dict.__setitem__(model.mesh.nodes, 1, Foreign())


def _node_subclass(model):
    node = model.mesh.nodes[1]
    node.__class__ = type("Derived", (type(node),), {})


def _provider_override(model):
    real = type(model.mesh).get_node
    model.mesh.get_node = lambda node_id: real(model.mesh, 2 if node_id == 1 else node_id)


def _collapsed(model):
    for node_id in model.mesh.elements[1].node_ids:
        node = model.mesh.nodes[node_id]
        node.x = node.y = node.z = 0.


CHANGES = {"plain": lambda model: None, "collapsed": _collapsed, "missing node": _drop_node,
           "foreign node": _foreign_node, "node subclass": _node_subclass, "get_node override": _provider_override,
           "nan": _node_field("x", float("nan")), "inf": _node_field("z", float("inf")),
           "text": _node_field("y", "1.0"), "integer": _node_field("x", 0), "bool": _node_field("x", True),
           "float64": _node_field("x", np.float64(.25)), "float32": _node_field("x", np.float32(.25)),
           "huge integer": _node_field("x", 10**400)}


@pytest.mark.parametrize("change", CHANGES)
def test_the_report_equals_the_guarded_read(change, monkeypatch):
    def report():
        model = _plate()
        CHANGES[change](model)
        try:
            return repr(validate_production_model(model, analysis_type="linear_static"))
        except Exception as exc:  # the same refusal on both routes
            return type(exc).__name__, str(exc)

    made = report()
    monkeypatch.setattr(V, "_plain_q4_coordinates", lambda element, mesh: None)
    assert made == report()

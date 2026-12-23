"""Stiffness key inputs: one authority check before plain reads, all of them otherwise."""

import sys

import numpy as np
import pytest
from anymaterial import IsotropicMaterial

from anyfesolver import FEModel, create_shell_element
from anyfesolver import matrix_assembly as A

E, NU = 210.0e9, 0.3
LEASE = 7  # around the assembly and the element's place in it
READER = 30  # the element's own guarded coordinate reader
PLAIN = LEASE + 2  # one for the cache key, one for the cache binding


class Derived(IsotropicMaterial):
    pass


def _plate(n=3):
    model = FEModel("plain-inputs")
    model.add_material("steel", E, NU, density=7850.0)
    for j in range(n + 1):
        for i in range(n + 1):
            model.add_node(1 + i + j * (n + 1), i * 1.0, j * 1.0 + 0.1 * (i == 1), 0.0)
    for j in range(n):
        for i in range(n):
            a, eid = 1 + i + j * (n + 1), 1 + i + j * n
            model.add_element(eid, create_shell_element(eid, [a, a + 1, a + n + 2, a + n + 1], "steel", thickness=0.01))
    return model


def _fields(owner):
    return object.__getattribute__(owner, "__dict__")


def _steel(model):
    return model.materials["steel"]


def _use(model, material):
    dict.__setitem__(model.materials, "steel", material)


def _checked(call):
    """(number of authority checks, result) of one call"""
    calls = 0

    def profiler(frame, event, arg):
        nonlocal calls
        calls += event == "call" and frame.f_code.co_name == "boundary_guard"

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        made = call()
    finally:
        sys.setprofile(previous)
    return calls, made


def _assembled(model):
    return A.assemble_stiffness_matrix(model)[0]


def _key(model):
    element = model.mesh.elements[5]
    points = element.get_node_coordinates(model.mesh)
    return element._qualified_stiffness_cache_key(model.mesh, _steel(model), points)


def _own_revision_reader(model):
    real = type(model.mesh).revision_signature
    _fields(model.mesh)["revision_signature"] = lambda: real(model.mesh)


# Reading one of these may run code that is not this package's.
UNUSUAL = {
    "derived material": lambda m: _use(m, Derived("steel", E, NU, 7850.0)),
    "numpy modulus": lambda m: _fields(_steel(m)).update(elastic_modulus=np.float64(E)),
    "numpy ratio": lambda m: _fields(_steel(m)).update(poisson_ratio=np.float64(NU)),
    "foreign material key": lambda m: _fields(_steel(m)).update({7: 1}),
    "foreign mesh key": lambda m: _fields(m.mesh).update({7: 1}),
    "own revision reader": _own_revision_reader,
    "derived revisions": lambda m: _fields(m.mesh).update(revisions=type("D", (dict,), {})(m.mesh.revisions)),
    "derived revision value": lambda m: m.mesh.revisions.update(extra=type("I", (int,), {})(1)),
    "derived mesh": lambda m: object.__setattr__(m.mesh, "__class__", type("Mesh", (type(m.mesh),), {})),
    "activity": lambda m: _fields(m.mesh).update(element_activity=type("Activity", (), {"sequence": 3})()),
}


def test_plain_inputs_are_checked_nine_times_per_element():
    model = _plate()
    checks, _ = _checked(lambda: _assembled(model))
    assert checks == PLAIN * len(model.mesh.elements)


def test_a_plain_key_needs_one_check():
    checks, _ = _checked(lambda: _key(_plate()))
    assert checks == READER + 1


@pytest.mark.parametrize("name", UNUSUAL)
def test_unusual_inputs_keep_every_check(name):
    model = _plate()
    UNUSUAL[name](model)
    checks, key = _checked(lambda: _key(model))
    assert checks >= READER + 10
    if name in {"derived material", "numpy modulus", "numpy ratio", "foreign material key"}:
        plain = _key(_plate())
        assert key[2:] == plain[2:]  # all but the ids of the mesh and material


def test_a_foreign_revision_key_is_refused():
    model = _plate()
    model.mesh.revisions[type("S", (str,), {})("extra")] = 1
    with pytest.raises(TypeError, match="exact string keys"):
        _key(model)


def _tamper(model, what):
    element = _fields(model.mesh.elements[5])
    if what == "nodes":
        element["node_ids"] = (1, 2, 2, 5)
    elif what == "method":
        element["compute_stiffness_matrix"] = lambda *args: np.zeros((24, 24))
    else:
        element["GAUSS_POINTS_2x2"] = 1


@pytest.mark.parametrize("what", ("nodes", "method", "shadow"))
@pytest.mark.parametrize("read", (0, 1, 2, 5, 9, 14))
def test_an_element_changed_before_or_during_a_read_is_refused(what, read):
    model = _plate()
    count = 0

    class Hook(IsotropicMaterial):
        @property
        def shear_modulus(self):
            nonlocal count
            count += 1
            if count == read:
                _tamper(model, what)
            return super().shear_modulus

    if read:
        _use(model, Hook("steel", E, NU, 7850.0))
    else:
        _tamper(model, what)
    with pytest.raises(Exception, match="authority|incompatible"):
        A.assemble_stiffness_matrix(model)


def test_an_edited_plain_material_is_not_served_from_the_cache():
    model = _plate()
    first = _assembled(model)
    _fields(_steel(model))["elastic_modulus"] = 2.0 * E
    second = _assembled(model)
    fresh = _plate()
    _fields(_steel(fresh))["elastic_modulus"] = 2.0 * E
    np.testing.assert_array_equal(second.toarray(), _assembled(fresh).toarray())
    assert abs(second - first).max() > 0.0


def test_a_missing_section_field_keeps_the_original_error_order():
    # The material is read before the section: its error comes first.
    model = _plate(1)
    element, material = model.mesh.elements[1], _steel(model)
    dict.pop(_fields(element), "shell_section")
    dict.__setitem__(_fields(material), "poisson_ratio", -1.0)
    with pytest.raises(ZeroDivisionError):
        element._qualified_stiffness_cache_key(model.mesh, material)

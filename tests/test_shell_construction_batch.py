"""Batch shell construction (``create_shell_elements``).

The batch runs the per-call constructions inside the qualified Q4 class
authority window (owner G2 cadence).  These tests pin that it builds the same
elements as one-by-one construction, that a persistent class change during the
batch is still refused, and the documented window limits.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from anyfesolver import (
    FEMesh,
    ShellElement,
    create_shell_element,
    create_shell_elements,
)
from anyfesolver.e4_pl_element import QualifiedE4PLShellElement, _q4_class_authority_window
from anyfesolver.elements import Element, LegacyQ4DeprecationWarning

PLANTED = "_batch_test_planted_attribute"


def _closure(function):
    return dict(
        zip(function.__code__.co_freevars, (cell.cell_contents for cell in function.__closure__ or ()))
    )


def _guarded_classes():
    """The classes whose namespaces the Q4 class guard checks (read from the guard)."""

    guarded_init = QualifiedE4PLShellElement.__dict__["__init__"]
    runtime_guard = _closure(guarded_init)["runtime_guard"]
    class_guard = _closure(runtime_guard)["formulation_class_guard"]
    return tuple(sweep[0] for sweep in _closure(class_guard)["namespace_sweeps"])


GUARDED_CLASSES = _guarded_classes()
assert {Element, ShellElement, FEMesh} <= set(GUARDED_CLASSES)


class HookFloat(float):
    """A real float whose conversion runs a caller hook (foreign code in the body)."""

    def __new__(cls, value, hook):
        self = super().__new__(cls, value)
        self.hook = hook
        return self

    def __float__(self):
        self.hook()
        return float.__float__(self)


def _plant(owner):
    type.__setattr__(owner, PLANTED, 1)


def _unplant(owner):
    if PLANTED in type.__getattribute__(owner, "__dict__"):
        type.__delattr__(owner, PLANTED)


@pytest.fixture(autouse=True)
def _clean_classes():
    yield
    for owner in GUARDED_CLASSES:
        _unplant(owner)


def _q4_specs(nx=4, ny=3, **extra):
    nid = lambda i, j: j * (nx + 1) + i + 1  # noqa: E731
    specs = []
    for j in range(ny):
        for i in range(nx):
            specs.append(
                {
                    "element_id": len(specs) + 1,
                    "node_ids": [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)],
                    "material_name": "steel",
                    "thickness": 0.01 + 0.001 * len(specs),
                    **extra,
                }
            )
    return specs


def _s3_specs(start=1):
    normal = np.array([0.0, 0.0, 1.0])
    specs = []
    for k in range(6):
        a = 3 * k + 1
        specs.append(
            {
                "element_id": start + k,
                "node_ids": [a, a + 1, a + 2],
                "material_name": "steel",
                "thickness": 0.02,
                "formulation": "e4-pl-s3-v2d",
                "reference_normal": normal,
            }
        )
    return specs


def _mixed_specs():
    q4 = _q4_specs(nx=3, ny=2)
    s3 = _s3_specs(start=100)
    legacy = [
        {"element_id": 200, "node_ids": [1, 2, 3, 4], "formulation": "legacy", "thickness": 0.03},
        {"element_id": 201, "node_ids": [1, 2, 3], "formulation": "legacy-s3"},
        {"element_id": 202, "node_ids": [1, 2, 3, 4, 5, 6, 7, 8], "thickness": 0.04},
        {
            "element_id": 203,
            "node_ids": [5, 6, 7, 8],
            "material_direction": [1.0, 0.0, 0.0],
            "reference_normal": [0.0, 0.0, 1.0],
            "drilling_stabilization": 0.05,
        },
    ]
    return q4 + s3[:3] + legacy + s3[3:]


def _one_by_one(specs):
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LegacyQ4DeprecationWarning)
        for spec in specs:
            out.append(create_shell_element(**dict(spec)))
    return out


def _batch(specs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LegacyQ4DeprecationWarning)
        return create_shell_elements(specs)


def _value_fingerprint(value):
    if type(value) is np.ndarray:
        return (
            "ndarray",
            value.dtype.str,
            value.shape,
            value.strides,
            bool(value.flags.writeable),
            bool(value.flags.c_contiguous),
            value.tobytes(),
        )
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_value_fingerprint(item) for item in value))
    if isinstance(value, dict):
        return (type(value), tuple((k, _value_fingerprint(v)) for k, v in value.items()))
    if isinstance(value, float):
        return (type(value), value.hex())
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return (type(value), value)
    return (type(value), "object")


def _element_fingerprint(element):
    state = object.__getattribute__(element, "__dict__")
    return (
        type(element),
        tuple((key, _value_fingerprint(value)) for key, value in state.items()),
    )


@pytest.mark.parametrize(
    "factory",
    [_q4_specs, _s3_specs, _mixed_specs],
    ids=["q4", "s3_v2d", "mixed"],
)
def test_batch_builds_bit_identical_elements(factory):
    specs = factory()
    expected = _one_by_one(specs)
    built = _batch(specs)
    assert type(built) is list
    assert len(built) == len(expected)
    for got, want in zip(built, expected):
        assert _element_fingerprint(got) == _element_fingerprint(want)
        assert got.to_dict() == want.to_dict()


def test_batch_returns_new_list_and_accepts_any_iterable():
    specs = _q4_specs(nx=2, ny=1)
    built = _batch(iter(specs))
    assert [element.element_id for element in built] == [1, 2]
    assert _batch([]) == []


@pytest.mark.parametrize("owner", GUARDED_CLASSES, ids=lambda c: c.__name__)
def test_persistent_class_change_during_batch_is_refused(owner):
    specs = _q4_specs(nx=4, ny=1)
    specs[1]["thickness"] = HookFloat(0.01, lambda: _plant(owner))
    with pytest.raises(ValueError, match=f"qualified Q4 {owner.__name__} class namespace changed"):
        _batch(specs)


@pytest.mark.parametrize("owner", GUARDED_CLASSES, ids=lambda c: c.__name__)
def test_persistent_class_change_is_refused_one_by_one_too(owner):
    # The per-call reference for the test above: same refusal, earlier.
    specs = _q4_specs(nx=4, ny=1)
    specs[1]["thickness"] = HookFloat(0.01, lambda: _plant(owner))
    with pytest.raises(ValueError, match=f"qualified Q4 {owner.__name__} class namespace changed"):
        _one_by_one(specs)


def test_class_mutable_mapping_change_during_batch_is_refused():
    owner, name, mapping = next(
        (owner, name, value)
        for owner in GUARDED_CLASSES
        for name, value in type.__getattribute__(owner, "__dict__").items()
        if type(value) is dict and value
    )
    key = "_batch_test_planted_key"
    specs = _q4_specs(nx=3, ny=1)
    specs[1]["thickness"] = HookFloat(0.01, lambda: mapping.__setitem__(key, None))
    try:
        with pytest.raises(ValueError, match="mutable class authority changed"):
            _batch(specs)
    finally:
        mapping.pop(key, None)
    assert len(_batch(_q4_specs(nx=1, ny=1))) == 1


def test_class_identity_change_during_batch_is_refused():
    original = type.__getattribute__(ShellElement, "__name__")

    def rename():
        type.__setattr__(ShellElement, "__name__", "RenamedShellElement")

    specs = _q4_specs(nx=3, ny=1)
    specs[1]["thickness"] = HookFloat(0.01, rename)
    try:
        with pytest.raises(ValueError, match="class identity changed"):
            _batch(specs)
    finally:
        type.__setattr__(ShellElement, "__name__", original)


def test_change_during_spec_iteration_is_refused():
    # Specs are read before the window opens; a change made while they are read
    # is seen by the first guard inside the window.
    def specs():
        yield from _q4_specs(nx=1, ny=1)
        _plant(ShellElement)
        yield from _q4_specs(nx=1, ny=1)

    with pytest.raises(ValueError, match="ShellElement class namespace changed"):
        _batch(specs())


def test_change_restored_within_batch_is_not_seen_documented_window_limit():
    # Documented G2 trust boundary: a class change made and reverted inside one
    # window is not detected.  One-by-one construction refuses the same input
    # because the change is still present when element 2's own call ends.
    def make_specs():
        specs = _q4_specs(nx=4, ny=1)
        specs[1]["thickness"] = HookFloat(0.01, lambda: _plant(ShellElement))
        specs[2]["thickness"] = HookFloat(0.01, lambda: _unplant(ShellElement))
        return specs

    with pytest.raises(ValueError, match="ShellElement class namespace changed"):
        _one_by_one(make_specs())
    _unplant(ShellElement)
    built = _batch(make_specs())
    assert len(built) == 4
    assert PLANTED not in type.__getattribute__(ShellElement, "__dict__")


def test_exception_mid_batch_propagates_unchanged_and_returns_nothing():
    specs = _q4_specs(nx=3, ny=1)
    specs[1]["node_ids"] = [1, 2, 3, 4, 5]  # a five-node shell is not a topology
    with pytest.raises(ValueError) as one_error:
        _one_by_one(specs)
    with pytest.raises(ValueError) as batch_error:
        _batch(specs)
    assert str(batch_error.value) == str(one_error.value)
    assert type(batch_error.value) is type(one_error.value)
    # The window closed: per-call refusal is immediate again.
    _plant(ShellElement)
    with pytest.raises(ValueError, match="ShellElement class namespace changed"):
        create_shell_element(1, [1, 2, 3, 4], "steel", formulation="e4-pl")


def test_exception_mid_batch_with_class_change_reports_class_change():
    def fail():
        _plant(FEMesh)
        raise RuntimeError("caller hook failed")

    specs = _q4_specs(nx=3, ny=1)
    specs[1]["thickness"] = HookFloat(0.01, fail)
    with pytest.raises(ValueError, match="FEMesh class namespace changed") as info:
        _batch(specs)
    cause = info.value.__cause__ or info.value.__context__
    assert isinstance(cause, RuntimeError)


def test_batch_inside_an_open_window_matches_and_still_refuses():
    specs = _q4_specs(nx=3, ny=2)
    expected = _one_by_one(specs)
    with _q4_class_authority_window():
        built = _batch(specs)
    assert [_element_fingerprint(e) for e in built] == [_element_fingerprint(e) for e in expected]

    refused = _q4_specs(nx=3, ny=1)
    refused[1]["thickness"] = HookFloat(0.01, lambda: _plant(Element))
    with pytest.raises(ValueError, match="Element class namespace changed"):
        with _q4_class_authority_window():
            _batch(refused)


def test_reentered_batch_from_caller_code():
    inner_result = []

    def reenter():
        # The constructor converts thickness more than once: re-enter once.
        if not inner_result:
            inner_result.extend(_batch(_q4_specs(nx=2, ny=1)))

    specs = _q4_specs(nx=3, ny=1)
    specs[1]["thickness"] = HookFloat(0.01, reenter)
    built = _batch(specs)
    assert len(built) == 3 and len(inner_result) == 2

    def reenter_and_plant():
        _batch(_q4_specs(nx=1, ny=1))
        _plant(ShellElement)

    specs = _q4_specs(nx=3, ny=1)
    specs[1]["thickness"] = HookFloat(0.01, reenter_and_plant)
    with pytest.raises(ValueError, match="ShellElement class namespace changed"):
        _batch(specs)


@pytest.mark.parametrize(
    "bad, error",
    [
        ([[1, [1, 2, 3, 4]]], TypeError),
        ([{"node_ids": [1, 2, 3, 4]}], TypeError),
        ([{"element_id": 1}], TypeError),
        ([{"element_id": 1, "node_ids": [1, 2, 3, 4], "unknown_option": 1}], TypeError),
    ],
    ids=["not_mapping", "no_element_id", "no_node_ids", "unknown_keyword"],
)
def test_malformed_specs_are_refused(bad, error):
    with pytest.raises(error):
        _batch(bad)


def test_spec_mappings_are_not_modified():
    specs = _q4_specs(nx=2, ny=1)
    before = [dict(spec) for spec in specs]
    _batch(specs)
    assert specs == before

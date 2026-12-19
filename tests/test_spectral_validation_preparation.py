from __future__ import annotations

import struct
from types import FunctionType, SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest

import anyfesolver.current_state_tangent as tangent
from anyfesolver import QualifiedE4PLShellElement
from anyfesolver.e4_pl_s3_element import QualifiedE4PLS3ShellElement
from anyfesolver.element_capabilities import ElementCapabilityError
from anyfesolver.elements import ShellElement, create_shell_element


def _q4(element_id: int) -> QualifiedE4PLShellElement:
    return QualifiedE4PLShellElement(
        element_id,
        (1, 2, 3, 4),
        "steel",
        thickness=0.02,
        reference_normal=(0.0, 0.0, 1.0),
    )


def _model(*elements: QualifiedE4PLShellElement) -> SimpleNamespace:
    return SimpleNamespace(
        mesh=SimpleNamespace(
            elements={element.element_id: element for element in elements}
        )
    )


def _delete_material_name(element: QualifiedE4PLShellElement) -> None:
    object.__delattr__(element, "material_name")


def _replace_connectivity(element: QualifiedE4PLShellElement) -> None:
    object.__setattr__(element, "node_ids", [1, 2, 3, 4])


def _shadow_formulation(element: QualifiedE4PLShellElement) -> None:
    object.__setattr__(
        element,
        "formulation_id",
        tangent.QUALIFIED_Q4_FORMULATION_ID,
    )


def _add_callable_override(element: QualifiedE4PLShellElement) -> None:
    object.__setattr__(element, "attacker_callback", lambda: None)


def test_captured_class_names_are_exact_for_every_immutable_profile() -> None:
    for formulation_id, profile in tangent._QUALIFIED_PROFILES.items():
        expected = frozenset().union(
            *(
                frozenset(namespace)
                for namespace in profile["class_namespace_authority"].values()
            )
        )
        assert (
            tangent._QUALIFIED_PROFILE_CAPTURED_CLASS_NAMES[formulation_id]
            == expected
        )


def test_live_namespace_lookup_observes_mutation_deletion_and_mro_change() -> None:
    class First:
        member = object()

    class Second:
        member = object()

    class Child(First):
        pass

    lookup = tangent._call_local_static_lookup()
    assert lookup(Child, "member") is First.member
    First.member = object()
    assert lookup(Child, "member") is First.member
    Child.member = object()
    assert lookup(Child, "member") is Child.member
    del Child.member
    assert lookup(Child, "member") is First.member
    Child.__bases__ = (Second,)
    assert lookup(Child, "member") is Second.member
    del Second.member
    assert lookup(Child, "member") is None


def test_live_namespace_lookup_does_not_invoke_descriptors() -> None:
    class Subject:
        @property
        def member(self):
            raise AssertionError("descriptor evaluated")

        @staticmethod
        def static():
            raise AssertionError("static method called")

        @classmethod
        def class_method(cls):
            raise AssertionError("class method called")

    lookup = tangent._call_local_static_lookup()
    assert lookup(Subject, "member") is vars(Subject)["member"]
    for name in ("static", "class_method"):
        assert lookup(Subject, name) is vars(Subject)[name].__func__


@pytest.mark.parametrize("mutate", [None, _delete_material_name, _replace_connectivity,
                                  _shadow_formulation, _add_callable_override])
def test_live_lookup_and_serializer_match_original_predicate(mutate) -> None:
    element = _q4(1)
    if mutate is not None:
        mutate(element)
    profile = tangent._QUALIFIED_PROFILES[tangent.QUALIFIED_Q4_FORMULATION_ID]
    lookup = tangent._call_local_static_lookup()
    assert tangent._qualified_profile_api_failure(
        element, profile, _static_lookup=lookup, _serialization_static_lookup=lookup,
    ) == tangent._qualified_profile_api_failure(element, profile)


@pytest.mark.parametrize(
    "mutate",
    (
        None,
        _delete_material_name,
        _replace_connectivity,
        _shadow_formulation,
        _add_callable_override,
    ),
    ids=(
        "clean",
        "missing-data",
        "bad-connectivity",
        "identity-shadow",
        "callable-shadow",
    ),
)
def test_prepared_class_names_preserve_standalone_instance_predicate(
    mutate: Callable[[QualifiedE4PLShellElement], None] | None,
) -> None:
    profile = tangent._QUALIFIED_PROFILES[
        tangent.QUALIFIED_Q4_FORMULATION_ID
    ]
    element = _q4(1)
    if mutate is not None:
        mutate(element)

    standalone = tangent._qualified_profile_api_failure(element, profile)
    prepared = tangent._qualified_profile_api_failure(
        element,
        profile,
        _captured_class_names=(
            tangent._QUALIFIED_PROFILE_CAPTURED_CLASS_NAMES[
                tangent.QUALIFIED_Q4_FORMULATION_ID
            ]
        ),
    )

    assert prepared == standalone


def test_prepared_class_names_preserve_standalone_class_mutation_predicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = tangent._QUALIFIED_PROFILES[
        tangent.QUALIFIED_Q4_FORMULATION_ID
    ]
    element = _q4(1)
    monkeypatch.setattr(
        QualifiedE4PLShellElement,
        "compute_mass_matrix",
        lambda self, mesh, material: None,
    )

    standalone = tangent._qualified_profile_api_failure(element, profile)
    prepared = tangent._qualified_profile_api_failure(
        element,
        profile,
        _captured_class_names=(
            tangent._QUALIFIED_PROFILE_CAPTURED_CLASS_NAMES[
                tangent.QUALIFIED_Q4_FORMULATION_ID
            ]
        ),
    )

    assert prepared == standalone
    assert standalone is not None
    assert "CRITICAL_API_MISMATCH=compute_mass_matrix" in standalone


# --- authority plans for descriptor, float and exact-ndarray leaves ---------

class _ArraySubclass(np.ndarray):
    pass


class _FailingArray(np.ndarray):
    def tobytes(self, *args: Any, **kwargs: Any) -> bytes:
        raise RuntimeError("callback ran")

    @property
    def dtype(self) -> Any:  # pragma: no cover - must never be read
        raise RuntimeError("callback ran")


_DESCRIPTORS = {
    "method": dict.get,
    "wrapper": object.__init__,
    "member": FunctionType.__dict__["__globals__"],
    "getset": FunctionType.__dict__["__code__"],
    "classmethod": dict.__dict__["fromkeys"],
}


def _leaf_data() -> dict[str, Any]:
    return {
        **_DESCRIPTORS,
        "zero": 0.0,
        "ratio": 1.5,
        "array": np.arange(6.0).reshape(2, 3),
    }


def _leaf_plan(data: dict[str, Any]):
    plan = tangent._build_authority_plan(data, 0)
    assert plan is not None
    return plan, tangent._DEFAULT_AUTHORITY_SIGNER(data)


def _assert_refused(candidate: Any, plan: Any, expected: Any) -> None:
    assert tangent._plan_matches(candidate, plan) is False
    assert tangent._DEFAULT_AUTHORITY_SIGNER(candidate) != expected


def test_descriptor_float_and_array_leaves_are_planned_and_match_signer() -> None:
    assert [type(value).__name__ for value in _DESCRIPTORS.values()] == [
        "method_descriptor",
        "wrapper_descriptor",
        "member_descriptor",
        "getset_descriptor",
        "classmethod_descriptor",
    ]
    data = _leaf_data()
    plan, expected = _leaf_plan(data)
    assert tangent._plan_matches(data, plan) is True
    assert tangent._DEFAULT_AUTHORITY_SIGNER(data) == expected
    # An equal array with different identity is proven by content, not trusted
    # by identity; equal-but-distinct floats are left to the original signer.
    copied = dict(data, array=data["array"].copy())
    assert tangent._plan_matches(copied, plan) is True
    assert tangent._DEFAULT_AUTHORITY_SIGNER(copied) == expected
    other = dict(data, ratio=float("1.5"))
    assert tangent._plan_matches(other, plan) is False
    assert tangent._DEFAULT_AUTHORITY_SIGNER(other) == expected


@pytest.mark.parametrize("name", sorted(_DESCRIPTORS))
def test_swapped_descriptor_is_refused(name: str) -> None:
    data = _leaf_data()
    plan, expected = _leaf_plan(data)
    replacement = {
        "method": list.append,
        "wrapper": object.__repr__,
        "member": FunctionType.__dict__["__closure__"],
        "getset": FunctionType.__dict__["__defaults__"],
        "classmethod": dict.__dict__["__class_getitem__"],
    }[name]
    candidate = dict(data, **{name: replacement})
    _assert_refused(candidate, plan, expected)
    _assert_refused(dict(data, **{name: object()}), plan, expected)


def test_float_sign_and_nan_payload_are_refused() -> None:
    data = _leaf_data()
    plan, expected = _leaf_plan(data)
    _assert_refused(dict(data, zero=-0.0), plan, expected)
    _assert_refused(dict(data, ratio=float(np.nextafter(1.5, 2.0))), plan, expected)
    quiet_nan = struct.unpack("=d", bytes.fromhex("010000000000f87f"))[0]
    other_nan = struct.unpack("=d", bytes.fromhex("020000000000f87f"))[0]
    nan_data = dict(data, ratio=quiet_nan)
    nan_plan, nan_expected = _leaf_plan(nan_data)
    assert tangent._plan_matches(nan_data, nan_plan) is True
    _assert_refused(dict(nan_data, ratio=other_nan), nan_plan, nan_expected)
    _assert_refused(dict(nan_data, ratio=np.float64(quiet_nan)), nan_plan, nan_expected)


_ARRAY_CHANGES = {
    "dtype": lambda a: a.view(np.int64),
    "shape": lambda a: a.reshape(3, 2),
    "strides": lambda a: np.asfortranarray(a),
    "value": lambda a: np.where(a == 3.0, 99.0, a),
    "negative-zero": lambda a: np.where(a == 0.0, -0.0, a),
    "subclass": lambda a: a.view(_ArraySubclass),
    "scalar-type": lambda a: np.float64(1.0),
}


@pytest.mark.parametrize("change", sorted(_ARRAY_CHANGES))
def test_array_replacement_is_refused_on_every_signed_field(change: str) -> None:
    data = _leaf_data()
    plan, expected = _leaf_plan(data)
    candidate = dict(data, array=_ARRAY_CHANGES[change](data["array"]))
    _assert_refused(candidate, plan, expected)


def test_array_mutation_in_place_is_never_trusted_stale() -> None:
    data = _leaf_data()
    plan, expected = _leaf_plan(data)
    array = data["array"]
    array[1, 2] = -5.0
    _assert_refused(data, plan, expected)
    array[1, 2] = 5.0
    assert tangent._plan_matches(data, plan) is True
    array.flags.writeable = False
    _assert_refused(data, plan, expected)
    array.flags.writeable = True
    base = np.arange(6.0)
    data["array"] = base.reshape(2, 3)
    assert tangent._plan_matches(data, plan) is True
    base[0] = 7.0  # a write through the base is seen by the live read
    _assert_refused(data, plan, expected)


def test_array_subclass_overrides_are_never_called_by_plan() -> None:
    data = _leaf_data()
    plan, expected = _leaf_plan(data)
    candidate = dict(data, array=data["array"].view(_FailingArray))
    assert tangent._plan_matches(candidate, plan) is False
    assert tangent._DEFAULT_AUTHORITY_SIGNER(candidate) != expected


@pytest.mark.parametrize(
    "leaf",
    (
        np.float64(1.0),
        1.0 + 2.0j,
        {1.0},
        object(),
        [1.0].__len__,
        np.zeros(1).view(_ArraySubclass),
        np.int64(3),
        type("FloatChild", (float,), {})(1.0),
    ),
    ids=lambda leaf: type(leaf).__name__,
)
def test_other_leaf_types_remain_unplanned(leaf: Any) -> None:
    assert tangent._build_authority_plan({"leaf": leaf}, 0) is None


def test_guard_rechecks_class_authority_between_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(_q4(1), _q4(2))
    assert tangent.require_exact_qualified_component_lifecycle_api(
        model,
        context="first validation",
    ) == {"qualified_element_ids": [1, 2], "guarded": True}

    monkeypatch.setattr(
        QualifiedE4PLShellElement,
        "compute_mass_matrix",
        lambda self, mesh, material: None,
    )

    with pytest.raises(
        ElementCapabilityError,
        match="CLASS_NAMESPACE_MISMATCH.*compute_mass_matrix",
    ):
        tangent.require_exact_qualified_component_lifecycle_api(
            model,
            context="class mutation revalidation",
        )


def test_guard_validates_elements_added_after_an_earlier_success() -> None:
    model = _model(_q4(1))
    assert tangent.require_exact_qualified_component_lifecycle_api(
        model,
        context="initial element",
    )["qualified_element_ids"] == [1]

    model.mesh.elements[2] = _q4(2)
    assert tangent.require_exact_qualified_component_lifecycle_api(
        model,
        context="late valid element",
    )["qualified_element_ids"] == [1, 2]

    object.__setattr__(model.mesh.elements[2], "element_id", 99)
    with pytest.raises(
        ElementCapabilityError,
        match="2 .*ELEMENT_MAPPING_ID_MISMATCH",
    ):
        tangent.require_exact_qualified_component_lifecycle_api(
            model,
            context="late mutated element",
        )


def test_guard_rejects_late_exact_class_substitution() -> None:
    class Q4Subclass(QualifiedE4PLShellElement):
        pass

    model = _model(_q4(1))
    substituted = _q4(2)
    object.__setattr__(substituted, "__class__", Q4Subclass)
    model.mesh.elements[2] = substituted

    with pytest.raises(
        ElementCapabilityError,
        match="2 .*FORMULATION_ID_CLASS_MISMATCH",
    ):
        tangent.require_exact_qualified_component_lifecycle_api(
            model,
            context="late subclass",
        )


def test_custom_profile_failure_callback_keeps_per_element_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(_q4(1), _q4(2))
    calls: list[int] = []

    def mutating_failure(element: Any, profile: Any) -> str | None:
        calls.append(element.element_id)
        failure = tangent._qualified_profile_api_failure(element, profile)
        if element.element_id == 1:
            monkeypatch.setattr(
                QualifiedE4PLShellElement,
                "compute_mass_matrix",
                lambda self, mesh, material: None,
            )
        return failure

    with pytest.raises(
        ElementCapabilityError,
        match="2 .*CRITICAL_API_MISMATCH=compute_mass_matrix",
    ):
        tangent._require_exact_qualified_component_lifecycle_api_implementation(
            model,
            context="callback boundary",
            _profile_failure=mutating_failure,
        )

    assert calls == [1, 2]


# ---------------------------------------------------------------------------
# per-call class snapshot (class-level facts read once per validation call)
# ---------------------------------------------------------------------------
def _shell(kind: str, element_id: int = 1) -> Any:
    if kind == "s3":
        return QualifiedE4PLS3ShellElement(
            element_id,
            (1, 2, 3),
            "steel",
            thickness=0.02,
            reference_normal=(0.0, 0.0, 1.0),
        )
    formulation, nodes = {
        "q4": ("e4-pl", (1, 2, 3, 4)),
        "v2d": ("e4-pl-s3-v2d", (1, 2, 3)),
    }[kind]
    return create_shell_element(
        element_id,
        nodes,
        "steel",
        formulation=formulation,
        thickness=0.02,
        reference_normal=(0.0, 0.0, 1.0),
    )


def _profile_of(element: Any) -> Any:
    return next(
        profile
        for profile in tangent._QUALIFIED_PROFILES.values()
        if profile["element_type"] is type(element)
    )


def _fresh_snapshot() -> Any:
    return tangent._ScanClassSnapshot(tangent._call_local_static_lookup())


def _guard_style_failure(element: Any, profile: Any, snapshot: Any) -> Any:
    """The profile check exactly as the lifecycle guard calls it by default."""

    return tangent._qualified_profile_api_failure(
        element,
        profile,
        _captured_class_names=(
            tangent._QUALIFIED_PROFILE_CAPTURED_CLASS_NAMES[
                str(profile["formulation_id"])
            ]
        ),
        _static_lookup=snapshot.lookup,
        _serialization_static_lookup=(
            snapshot.lookup
            if profile["family"] in {"qualified_q4", "qualified_s3"}
            else None
        ),
        _snapshot=snapshot,
    )


def _critical_name(profile: Any) -> str:
    names = profile["critical_apis"]
    return (
        "compute_stiffness_matrix"
        if "compute_stiffness_matrix" in names
        else next(iter(names))
    )


def _mutation_missing_data(element, profile, monkeypatch):
    object.__delattr__(element, "material_name")


def _mutation_bad_connectivity(element, profile, monkeypatch):
    object.__setattr__(element, "node_ids", list(element.node_ids))


def _mutation_identity_shadow(element, profile, monkeypatch):
    object.__setattr__(element, "formulation_id", profile["formulation_id"])


def _mutation_callable_shadow(element, profile, monkeypatch):
    object.__setattr__(element, "attacker_callback", lambda: None)


def _mutation_critical_shadow(element, profile, monkeypatch):
    object.__setattr__(
        element, _critical_name(profile), lambda *args, **kwargs: None
    )


def _mutation_offset_instance(element, profile, monkeypatch):
    bad = 0.5 if profile["family"] == "qualified_q4" else float("nan")
    object.__setattr__(element, "reference_surface_offset", bad)


def _mutation_class_critical(element, profile, monkeypatch):
    monkeypatch.setattr(
        type(element),
        _critical_name(profile),
        lambda *args, **kwargs: None,
    )


def _mutation_class_identity(element, profile, monkeypatch):
    name = next(iter(profile["class_identity"]))
    monkeypatch.setattr(type(element), name, "tampered")


def _mutation_base_critical(element, profile, monkeypatch):
    names = profile["base_critical_apis"]
    if not names:
        pytest.skip("this profile has no base critical APIs")
    monkeypatch.setattr(
        ShellElement, next(iter(names)), lambda *args, **kwargs: None
    )


def _mutation_class_substitution(element, profile, monkeypatch):
    substitute = type("Substitute", (type(element),), {})
    object.__setattr__(element, "__class__", substitute)


def _mutation_class_data_shadow(element, profile, monkeypatch):
    monkeypatch.setattr(type(element), "element_id", 0, raising=False)


def _mutation_class_offset_shadow(element, profile, monkeypatch):
    monkeypatch.setattr(
        type(element), "reference_surface_offset", 0.0, raising=False
    )


_SNAPSHOT_MUTATIONS = {
    "clean": None,
    "missing-data": _mutation_missing_data,
    "bad-connectivity": _mutation_bad_connectivity,
    "identity-shadow": _mutation_identity_shadow,
    "callable-shadow": _mutation_callable_shadow,
    "critical-shadow": _mutation_critical_shadow,
    "offset-instance": _mutation_offset_instance,
    "class-critical": _mutation_class_critical,
    "class-identity": _mutation_class_identity,
    "base-critical": _mutation_base_critical,
    "class-substitution": _mutation_class_substitution,
    "class-data-shadow": _mutation_class_data_shadow,
    "class-offset-shadow": _mutation_class_offset_shadow,
}


@pytest.mark.parametrize("name", tuple(_SNAPSHOT_MUTATIONS))
@pytest.mark.parametrize("kind", ("q4", "s3", "v2d"))
def test_snapshot_failure_matches_the_standalone_predicate(
    kind: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    element = _shell(kind)
    profile = _profile_of(element)
    mutate = _SNAPSHOT_MUTATIONS[name]
    if mutate is not None:
        mutate(element, profile, monkeypatch)

    standalone = tangent._qualified_profile_api_failure(element, profile)
    snapshotted = _guard_style_failure(element, profile, _fresh_snapshot())

    assert snapshotted == standalone
    assert (standalone is None) == (name == "clean")


def test_snapshot_critical_api_comparison_is_read_once_per_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _profile_of(_shell("q4"))
    snapshot = _fresh_snapshot()
    assert snapshot.changed_critical(QualifiedE4PLShellElement, profile) == ()

    monkeypatch.setattr(
        QualifiedE4PLShellElement,
        _critical_name(profile),
        lambda *args, **kwargs: None,
    )

    # The snapshot keeps what it read; a new call reads the class again.
    assert snapshot.changed_critical(QualifiedE4PLShellElement, profile) == ()
    fresh = _fresh_snapshot().changed_critical(
        QualifiedE4PLShellElement, profile
    )
    assert fresh == (_critical_name(profile),)


def test_snapshot_facts_are_kept_per_class() -> None:
    profile = _profile_of(_shell("q4"))
    name = _critical_name(profile)
    snapshot = _fresh_snapshot()
    assert snapshot.changed_critical(QualifiedE4PLShellElement, profile) == ()

    tampered = type(
        "Tampered",
        (QualifiedE4PLShellElement,),
        {name: lambda *args, **kwargs: None},
    )

    assert snapshot.changed_critical(tampered, profile) == (name,)
    assert snapshot.lookup(tampered, name) is not snapshot.lookup(
        QualifiedE4PLShellElement, name
    )


@pytest.mark.parametrize("memo", ("lookup", "changed_critical"))
def test_snapshot_memos_keep_the_keyed_class_alive(memo: str) -> None:
    """An ``id()`` key is safe only while the keyed class cannot be collected."""

    import gc
    import weakref

    # A stub lookup and a profile without critical APIs (no lookups at all)
    # pin nothing, so only the memo entry itself can hold the class.
    snapshot = tangent._ScanClassSnapshot(lambda owner, name: None)
    owner = type("Transient", (QualifiedE4PLShellElement,), {})
    if memo == "lookup":
        snapshot.lookup(owner, "formulation_id")
    else:
        snapshot.changed_critical(owner, {"critical_apis": {}})

    reference = weakref.ref(owner)
    del owner
    gc.collect()
    assert reference() is not None


@pytest.mark.parametrize("kind", ("q4", "s3"))
def test_change_to_the_class_itself_is_still_reported_by_the_remaining_elements(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Q4 and S3 validators re-read their own class authority per element."""

    profile = _profile_of(_shell(kind))
    first, second = _shell(kind, 1), _shell(kind, 2)
    snapshot = _fresh_snapshot()
    assert _guard_style_failure(first, profile, snapshot) is None

    monkeypatch.setattr(
        type(first), _critical_name(profile), lambda *args, **kwargs: None
    )

    failure = _guard_style_failure(second, profile, snapshot)
    assert failure is not None and "class authority" in failure


@pytest.mark.parametrize("kind", ("q4", "s3"))
def test_base_class_change_is_reported_by_the_next_call(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Documented relaxation: base-class facts are read once per call."""

    profile = _profile_of(_shell(kind))
    name = next(iter(profile["base_critical_apis"]))
    first, second = _shell(kind, 1), _shell(kind, 2)
    snapshot = _fresh_snapshot()
    assert _guard_style_failure(first, profile, snapshot) is None

    monkeypatch.setattr(ShellElement, name, lambda *args, **kwargs: None)

    assert _guard_style_failure(second, profile, snapshot) is None
    failure = _guard_style_failure(second, profile, _fresh_snapshot())
    assert failure is not None and "BASE_CRITICAL_API_MISMATCH" in failure


def test_class_change_made_while_a_v2d_element_is_checked_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Class facts of S3 V2D elements are read after the instance-level work.

    A key that collides with a class attribute name makes the guard call its
    ``__eq__`` while it intersects the instance namespace with the class
    names.  The class change made there must still be seen by the same
    element's check, not only by a later element or the next call.
    """

    elements = [_shell("v2d", element_id) for element_id in (1, 2, 3)]
    owner = type(elements[0])
    name = _critical_name(_profile_of(elements[0]))
    armed: list[bool] = []
    planted: list[int] = []

    class CollidingKey(str):
        def __hash__(self) -> int:
            return hash("formulation_id")

        def __eq__(self, other: object) -> bool:
            # Armed only for the guard: instance dicts share a key table per
            # class, so an unarmed comparison could run while inserting.
            if armed and not planted:
                planted.append(1)
                monkeypatch.setattr(owner, name, lambda *args, **kwargs: None)
            return False

        def __ne__(self, other: object) -> bool:
            return True

    elements[-1].__dict__[CollidingKey("marker")] = 1
    armed.append(True)

    with pytest.raises(ElementCapabilityError, match=r"3 \(.*CRITICAL_API_MISMATCH"):
        tangent.require_exact_qualified_component_lifecycle_api(
            _model(*elements), context="colliding key"
        )
    assert planted == [1]


def test_v2d_elements_never_take_a_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    families: list[str] = []
    real = tangent._ScanClassSnapshot.changed_critical

    def recording(self: Any, owner: type, profile: Any) -> Any:
        families.append(str(profile["family"]))
        return real(self, owner, profile)

    monkeypatch.setattr(
        tangent._ScanClassSnapshot, "changed_critical", recording
    )
    model = _model(_q4(1), _shell("v2d", 2), _shell("v2d", 3), _shell("s3", 4))
    tangent.require_exact_qualified_component_lifecycle_api(
        model, context="mixed families"
    )

    assert set(families) == {"qualified_q4", "qualified_s3"}


@pytest.mark.parametrize("kind", ("q4", "s3", "v2d"))
def test_snapshot_keeps_the_instance_checks_per_element(kind: str) -> None:
    profile = _profile_of(_shell(kind))
    first, second = _shell(kind, 1), _shell(kind, 2)
    snapshot = _fresh_snapshot()
    assert _guard_style_failure(first, profile, snapshot) is None

    object.__setattr__(second, "attacker_callback", lambda: None)

    failure = _guard_style_failure(second, profile, snapshot)
    assert failure is not None and "CALLABLE_INSTANCE_OVERRIDE" in failure


def test_class_level_lookups_do_not_grow_with_the_element_count() -> None:
    def underlying_lookups(count: int) -> int:
        calls: list[tuple[int, str]] = []

        def factory() -> Any:
            real = tangent._call_local_static_lookup()

            def counting(owner: type, name: str) -> Any:
                calls.append((id(owner), name))
                return real(owner, name)

            return counting

        model = _model(*(_q4(index) for index in range(1, count + 1)))
        tangent._require_exact_qualified_component_lifecycle_api_implementation(
            model, context="counted", _lookup_factory=factory
        )
        return len(calls)

    assert underlying_lookups(3) == underlying_lookups(30)


def test_serialization_module_guard_runs_once_per_validation_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = tangent._QUALIFIED_PROFILES[tangent.QUALIFIED_Q4_FORMULATION_ID]
    validator = profile["serialization_validator"]
    real = tangent._SERIALIZATION_MODULE_GUARDS[validator]
    calls: list[int] = []

    def counting(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        real(*args, **kwargs)

    monkeypatch.setattr(
        tangent, "_SERIALIZATION_MODULE_GUARDS", {validator: counting}
    )
    model = _model(_q4(1), _q4(2), _q4(3))
    tangent.require_exact_qualified_component_lifecycle_api(
        model, context="first call"
    )
    assert len(calls) == 1
    tangent.require_exact_qualified_component_lifecycle_api(
        model, context="second call"
    )
    assert len(calls) == 2


def test_failing_serialization_module_guard_is_reported_for_every_element(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = tangent._QUALIFIED_PROFILES[tangent.QUALIFIED_Q4_FORMULATION_ID]
    validator = profile["serialization_validator"]
    attempts: list[int] = []

    def failing(*args: Any, **kwargs: Any) -> None:
        attempts.append(1)
        raise ValueError("module authority is incompatible")

    monkeypatch.setattr(
        tangent, "_SERIALIZATION_MODULE_GUARDS", {validator: failing}
    )
    model = _model(_q4(1), _q4(2), _q4(3))

    with pytest.raises(ElementCapabilityError) as caught:
        tangent.require_exact_qualified_component_lifecycle_api(
            model, context="failing module guard"
        )

    message = str(caught.value)
    for element_id in (1, 2, 3):
        assert f"{element_id} (" in message
    assert "CONFIGURATION_AUTHORITY=module authority is incompatible" in message
    assert len(attempts) == 3  # a failed guard is never marked done


def test_custom_profile_failure_callbacks_never_receive_a_snapshot() -> None:
    model = _model(_q4(1), _q4(2))
    received: list[list[str]] = []

    def custom(element: Any, profile: Any, **kwargs: Any) -> str | None:
        received.append(sorted(kwargs))
        return None

    tangent._require_exact_qualified_component_lifecycle_api_implementation(
        model,
        context="custom callback",
        _profile_failure=custom,
        _preparable_profile_failure=custom,
    )

    assert len(received) == 2
    assert all("_snapshot" not in keywords for keywords in received)


# ---------------------------------------------------------------------------
# authority-signature equality proofs (fast path must equal the signer)
# ---------------------------------------------------------------------------
def _signer() -> Any:
    return tangent._DEFAULT_AUTHORITY_SIGNER


def _planned(value: Any) -> tuple[Any, dict[int, Any]]:
    """Plan *value* privately; return its signature and an isolated plan table."""

    expected = _signer()(value)
    plan = tangent._build_authority_plan(value, 0)
    assert plan is not None, type(value)
    return expected, {id(expected): (expected, plan)}


def _differs(value: Any, expected: Any, plans: Any, signer: Any = None) -> bool:
    return tangent._authority_signature_differs(
        value, expected, _signer() if signer is None else signer, _plans=plans
    )


_HOSTILE_EVENTS: list[str] = []


class _HostileMeta(type):
    def __hash__(cls) -> int:
        _HOSTILE_EVENTS.append("metaclass-hash")
        return type.__hash__(cls)

    def __eq__(cls, other: object) -> bool:
        _HOSTILE_EVENTS.append("metaclass-eq")
        return cls is other


class Hostile(metaclass=_HostileMeta):
    def __hash__(self) -> int:
        _HOSTILE_EVENTS.append("hash")
        return 1

    def __eq__(self, other: object) -> bool:
        _HOSTILE_EVENTS.append("eq")
        return self is other


def _frozen_tree() -> Any:
    from types import MappingProxyType

    def helper() -> None:
        return None

    class Owner:
        pass

    return {
        "table": {"a": 1, "b": "two", "c": (1, 2, ("x", None)), "d": b"raw"},
        "proxy": MappingProxyType({"fn": helper, "cls": Owner, "n": 3}),
        "list": [1, 2, {"k": "v"}],
        "frozen": frozenset({1, 2, 3}),
        "tuple_with_list": (1, [2, 3]),
        Owner: "class key",
    }


def _mutations() -> dict[str, Callable[[Any], Any]]:
    from types import MappingProxyType

    def nested(tree):
        tree["table"]["a"] = 2

    def nested_equal_new_str(tree):
        tree["table"]["b"] = "tw" + "o"

    def reorder(tree):
        tree["table"] = {k: tree["table"][k] for k in reversed(tree["table"])}

    def add_key(tree):
        tree["table"]["z"] = 0

    def del_key(tree):
        del tree["table"]["a"]

    def list_item(tree):
        tree["list"][2]["k"] = "w"

    def list_append(tree):
        tree["list"].append(0)

    def tuple_inner_list(tree):
        tree["tuple_with_list"][1][0] = 99

    def float_in_place_of_int(tree):
        tree["table"]["a"] = 1.5

    def hostile_set_in_place_of_tuple(tree):
        tree["table"]["c"] = {Hostile()}

    def replace_proxy(tree):
        tree["proxy"] = MappingProxyType(dict(tree["proxy"]))

    def int_to_bool(tree):
        tree["table"]["a"] = True

    def int_to_float(tree):
        tree["table"]["a"] = 1.0

    def replace_function(tree):
        tree["proxy"] = MappingProxyType(
            {**tree["proxy"], "fn": lambda: None}
        )

    def frozen_equal_new(tree):
        tree["frozen"] = frozenset({3, 2, 1})

    return {
        "clean": lambda tree: None,
        "nested": nested,
        "nested-equal-new-str": nested_equal_new_str,
        "reorder": reorder,
        "add-key": add_key,
        "del-key": del_key,
        "list-item": list_item,
        "list-append": list_append,
        "tuple-inner-list": tuple_inner_list,
        "float-in-place-of-int": float_in_place_of_int,
        "hostile-set": hostile_set_in_place_of_tuple,
        "replace-proxy": replace_proxy,
        "int-to-bool": int_to_bool,
        "int-to-float": int_to_float,
        "replace-function": replace_function,
        "frozen-equal-new": frozen_equal_new,
    }


@pytest.mark.parametrize("name", tuple(_mutations()))
def test_authority_fast_path_agrees_with_the_signer(name: str) -> None:
    tree = _frozen_tree()
    expected, plans = _planned(tree)
    _mutations()[name](tree)

    assert _differs(tree, expected, plans) is (_signer()(tree) != expected)
    if name == "clean":
        assert not _differs(tree, expected, plans)


def test_matching_runs_no_code_of_unknown_values() -> None:
    tree = _frozen_tree()
    expected, plans = _planned(tree)
    tree["table"]["c"] = {Hostile()}
    tree["table"]["z"] = Hostile()
    del tree["table"]["z"]
    tree["list"][0] = Hostile()
    _HOSTILE_EVENTS.clear()

    assert tangent._plan_matches(tree, plans[id(expected)][1]) is False
    assert _HOSTILE_EVENTS == []


def test_unknown_leaves_and_containers_are_never_planned() -> None:
    import numpy as np

    for value in (
        {Hostile(): 1},
        {"s": {1, 2}},
        {"n": np.float64(1.0)},
        [Hostile()],
    ):
        _HOSTILE_EVENTS.clear()
        assert tangent._build_authority_plan(value, 0) is None
        assert "eq" not in _HOSTILE_EVENTS


def test_floats_and_exact_arrays_are_planned_with_a_live_proof() -> None:
    import numpy as np

    # Equivalent-or-stronger than the signer: a float is proven only as the
    # very same object, an exact ndarray only by re-reading every signed field.
    for value in ({"f": 0.5}, {"a": np.arange(3.0)}):
        expected = _signer()(value)
        plan = tangent._build_authority_plan(value, 0)
        assert plan is not None
        plans = {id(expected): (expected, plan)}
        assert tangent._plan_matches(value, plan) is True
        assert _differs(value, expected, plans) is False

    floats = {"f": 0.5}
    expected, plans = _planned(floats)
    floats["f"] = 0.5 + 0.0  # an equal but not identical object never proves
    assert _differs(floats, expected, plans) is (_signer()(floats) != expected)
    floats["f"] = 0.25
    assert _differs(floats, expected, plans) is True

    arrays = {"a": np.arange(3.0)}
    expected, plans = _planned(arrays)
    arrays["a"][1] = 7.0
    assert tangent._plan_matches(arrays, plans[id(expected)][1]) is False
    assert _differs(arrays, expected, plans) is True
    arrays["a"] = np.arange(3.0).astype(np.float32)
    assert _differs(arrays, expected, plans) is True


def test_no_numpy_provider_runs_when_its_dependencies_changed(monkeypatch) -> None:
    import numpy as np

    value = {"f": 0.5, "a": np.arange(3.0)}
    expected, plans = _planned(value)
    calls: list[str] = []
    original = np.asarray

    def hostile_asarray(*args: Any, **kwargs: Any) -> Any:
        calls.append("asarray")
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "asarray", hostile_asarray)
    # Only the original signer (one call) runs; the fast path and the
    # import-time plan builder run no replaced provider.
    plans_before = tangent._build_default_authority_plans()
    assert calls == []
    assert plans_before == {}
    assert tangent._plan_numpy_is_original() is False
    # The fast path is bypassed: exactly the original signer decides.
    calls.clear()
    assert _differs(value, expected, plans) is False
    assert calls != []


def test_switched_numpy_module_class_defers_to_the_original_signer() -> None:
    from types import ModuleType

    sign = tangent._DEFAULT_AUTHORITY_SIGNER
    value = {"a": np.array([5.0])}
    plan = tangent._build_authority_plan(value, 0)
    assert plan is not None
    expected = sign(value)
    plans = {id(expected): (expected, plan)}
    stock_class = type(np)
    assert tangent._numpy_lookup_is_stock(np, stock_class) is True
    assert tangent._authority_signature_differs(
        value, expected, sign, _plans=plans
    ) is False

    class Adapted(stock_class):
        def __getattribute__(self, name: str) -> Any:
            if name == "asarray":
                return lambda a, *args, **kwargs: a + 1
            return super().__getattribute__(name)

    class Shadowed(stock_class):
        asarray = property(lambda self: (lambda a, *args, **kwargs: a + 1))

    for replacement in (Adapted, Shadowed):
        ModuleType.__setattr__(np, "__class__", replacement)
        try:
            assert tangent._numpy_lookup_is_stock(np, stock_class) is False
            assert tangent._plan_numpy_is_original() is False
            # Whatever the live signer now answers, the comparison is that
            # single original call.
            assert tangent._authority_signature_differs(
                value, expected, sign, _plans=plans
            ) is (sign(value) != expected)
            if replacement is Adapted:
                assert sign(value) != expected
        finally:
            ModuleType.__setattr__(np, "__class__", stock_class)
    assert type(np) is stock_class
    assert tangent._authority_signature_differs(
        value, expected, sign, _plans=plans
    ) is False


def test_plan_kind_metadata_accepts_only_exact_type_metaclass() -> None:
    import abc

    class Plain(abc.ABC):
        pass

    assert tangent._plan_kind_metadata(abc.ABCMeta) == (
        abc.ABCMeta.__module__,
        abc.ABCMeta.__qualname__,
    )
    # A class whose metaclass is not exactly ``type`` is left to the signer.
    assert tangent._plan_kind_metadata(Plain) is None


def test_authority_epoch_and_abc_type_leaves_recheck_live_metadata() -> None:
    import abc

    from anyfesolver._qualified_authority_epoch import AuthorityEpochMeta

    class Tracked(metaclass=AuthorityEpochMeta):
        pass

    class Plain(abc.ABC):
        pass

    for owner in (Tracked, Plain):
        tree = {owner: {"_abc_impl": vars(owner).get("_abc_impl"), "x": 1}}
        expected = _signer()(tree)
        plan = tangent._build_authority_plan(tree, 0)
        assert plan is not None
        assert tangent._plan_matches(tree, plan) is True
        plans = {id(expected): (expected, plan)}
        assert _differs(tree, expected, plans) is False
        # Any change to the owner's type identity or the leaf defers.
        tree[owner]["_abc_impl"] = object()
        assert tangent._plan_matches(tree, plan) is False
        assert _differs(tree, expected, plans) is True

    kind = type(Tracked)
    original_qualname = kind.__qualname__
    tree = {Tracked: 1}
    expected = _signer()(tree)
    plan = tangent._build_authority_plan(tree, 0)
    assert plan is not None
    try:
        type.__setattr__(kind, "__qualname__", "Changed")
        assert tangent._plan_matches(tree, plan) is False
        assert _differs(tree, expected, {id(expected): (expected, plan)}) is (
            _signer()(tree) != expected
        )
    finally:
        type.__setattr__(kind, "__qualname__", original_qualname)
    assert tangent._plan_matches(tree, plan) is True


def test_unplanned_value_runs_the_original_signer_once() -> None:
    value = {"f": 0.5, "s": {1, 2}}
    expected = _signer()(value)
    calls: list[Any] = []

    def counting(candidate: Any) -> Any:
        calls.append(candidate)
        return _signer()(candidate)

    assert tangent._authority_signature_differs(
        value, expected, counting, _plans={}
    ) is False
    assert len(calls) == 1
    value["s"].add(3)
    assert _differs(value, expected, {}) is True


def test_injected_signer_keeps_its_call_cadence() -> None:
    tree = _frozen_tree()
    expected, plans = _planned(tree)
    calls: list[Any] = []

    def counting(value: Any) -> Any:
        calls.append(value)
        return _signer()(value)

    assert _differs(tree, expected, plans, counting) is False
    assert len(calls) == 1 and calls[0] is tree


@pytest.mark.parametrize("change", ("replace", "delete"))
def test_numpy_dependency_change_defers_to_the_original_signer(
    change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    tree = _frozen_tree()
    expected, plans = _planned(tree)
    if change == "replace":
        real_asarray = np.asarray
        monkeypatch.setattr(np, "asarray", lambda *a, **k: real_asarray(*a, **k))
    else:
        monkeypatch.delattr(np, "float64")

    try:
        original = _signer()(tree) != expected
    except Exception as exc:  # the unchanged comparison's own error
        with pytest.raises(type(exc)):
            _differs(tree, expected, plans)
    else:
        assert _differs(tree, expected, plans) is original


def test_unknown_mapping_proxy_is_never_planned_or_read_speculatively() -> None:
    from collections.abc import Mapping
    from types import MappingProxyType

    reads: list[str] = []

    class Custom(Mapping):
        def __getitem__(self, key: Any) -> Any:
            return 1

        def __iter__(self):
            return iter(("a",))

        def __len__(self) -> int:
            return 1

        def items(self):
            reads.append("items")
            return [("a", 1)]

    foreign = MappingProxyType(Custom())
    expected = _signer()(foreign)
    assert reads == ["items"]
    reads.clear()
    assert tangent._build_authority_plan(foreign, 0) is None
    assert reads == []  # planning did not read the foreign mapping either
    assert _differs(foreign, expected, {}) is False
    assert reads == ["items"]  # exactly the one original read


def test_proxy_over_dict_is_trusted_only_by_identity() -> None:
    from types import MappingProxyType

    backing = {"a": 1}
    proxy = MappingProxyType(backing)
    expected, plans = _planned(proxy)
    assert _differs(proxy, expected, plans) is False
    backing["a"] = 2  # live mutation behind the identical proxy
    assert _differs(proxy, expected, plans) is True
    backing["a"] = 1
    assert _differs(proxy, expected, plans) is False
    clone = MappingProxyType({"a": 1})
    assert tangent._plan_matches(clone, plans[id(expected)][1]) is False
    assert _differs(clone, expected, plans) is False  # decided by the signer


def test_default_plans_are_frozen_and_prove_every_real_binding_unchanged() -> None:
    import sys
    from types import MappingProxyType

    assert type(tangent._DEFAULT_AUTHORITY_PLANS) is MappingProxyType
    assert tangent._DEFAULT_AUTHORITY_PLANS
    checked = 0
    for profile in tangent._QUALIFIED_PROFILES.values():
        namespace = vars(sys.modules[profile["module_name"]])
        for name, (expected_type, expected) in profile[
            "module_data_authority"
        ].items():
            value = namespace[name]
            assert type(value) is expected_type
            assert tangent._authority_signature_differs(
                value, expected, _signer()
            ) is False
            checked += 1
    assert checked


def test_mapping_key_with_switched_class_is_not_proven_by_identity() -> None:
    from types import ModuleType

    class Switched(ModuleType):
        pass

    key = ModuleType("planned_key")
    tree = {key: 1}
    expected, plans = _planned(tree)
    plan = plans[id(expected)][1]
    assert tangent._plan_matches(tree, plan) is True

    key.__class__ = Switched  # same key identity, different exact type
    try:
        assert tangent._plan_matches(tree, plan) is False
    finally:
        key.__class__ = ModuleType
    assert tangent._plan_matches(tree, plan) is True


def test_replaced_referent_provider_is_never_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    from types import MappingProxyType

    calls: list[Any] = []
    monkeypatch.setattr(gc, "get_referents", lambda *args: calls.append(args) or [])
    assert tangent._capture_plan_referent_provider() is None
    assert calls == []

    monkeypatch.undo()
    assert tangent._capture_plan_referent_provider() is gc.get_referents

    monkeypatch.setattr(tangent, "_PLAN_REFERENTS", None)
    assert tangent._build_authority_plan(MappingProxyType({"a": 1}), 0) is None
    assert tangent._build_authority_plan({"a": 1}, 0) is not None


def test_missing_referent_provider_disables_proxy_plans_without_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc

    monkeypatch.delattr(gc, "get_referents")
    assert tangent._capture_plan_referent_provider() is None


def test_lifecycle_call_observes_a_changed_planned_nested_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The S3 state manifest is shared by the Q4 lifecycle guard. Both
    # mapping proxies keep their identity through this in-place edit.
    import gc
    from anyfesolver import e4_pl_s3_state as state

    profile = tangent._QUALIFIED_PROFILES[tangent.QUALIFIED_Q4_FORMULATION_ID]
    dependency = next(
        dep for dep in profile["dependency_module_authority"]
        if dep["module"] is state
    )
    _, expected = dependency["data_bindings"]["STATE_FIELD_MANIFEST"]
    assert tangent._DEFAULT_AUTHORITY_PLANS[id(expected)][0] is expected
    manifest = state.STATE_FIELD_MANIFEST
    row = manifest["committed_total_u"]
    (data,) = gc.get_referents(row)
    assert type(data) is dict
    model = _model(_q4(1))
    check = tangent.require_exact_qualified_component_lifecycle_api
    check(model, context="before manifest change")
    with monkeypatch.context() as patch:
        patch.setitem(data, "role", "changed")
        assert state.STATE_FIELD_MANIFEST is manifest
        assert manifest["committed_total_u"] is row
        with pytest.raises(ElementCapabilityError) as caught:
            check(model, context="changed manifest")
        assert "DEPENDENCY_AUTHORITY_MISMATCH" in str(caught.value)
        assert "e4_pl_s3_state.STATE_FIELD_MANIFEST" in str(caught.value)
    check(model, context="restored manifest")

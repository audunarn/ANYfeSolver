"""Stiffness reuse between qualified Q4 facets of equal shape in any orientation."""

import math
import weakref

import numpy as np
import pytest

from anyfesolver import FEModel, create_shell_element
from anyfesolver import _q4_shape_reuse as R
from anyfesolver import matrix_assembly as A
from anyfesolver.assembly import compute_stresses

STEEL = dict(density=7850.0, yield_stress=355.0e6)
ELASTIC = dict(density=7850.0)


@pytest.fixture
def small_models(monkeypatch):
    monkeypatch.setattr(R, "MIN_ELEMENTS", 1)


def _rotation(angles):
    a, b, c = angles
    x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return z @ y @ x


SHAPE = np.array([[0.0, 0.0, 0.0], [0.31, 0.02, 0.0], [0.35, 0.27, 0.0], [-0.03, 0.24, 0.0]])


def _loose(shapes, material=STEEL, ids=None, order=None, **options):
    """Separate facets; ``shapes`` are (4, 3) corner arrays."""
    model = FEModel("loose")
    model.add_material("steel", 210.0e9, 0.3, **material)
    ids = list(range(1, len(shapes) + 1)) if ids is None else ids
    for index in range(len(shapes)) if order is None else order:
        nodes = [4 * ids[index] + corner for corner in range(4)]
        for node, point in zip(nodes, shapes[index]):
            model.add_node(node, *map(float, point))
        extra = {k: v(index) if callable(v) else v for k, v in options.items()}
        extra.setdefault("thickness", 0.012)
        model.add_element(ids[index], create_shell_element(ids[index], nodes, "steel", **extra))
    return model


def _turned(count=12, seed=3, shape=SHAPE):
    rng = np.random.default_rng(seed)
    return [shape @ _rotation(rng.uniform(-3, 3, 3)).T + rng.uniform(-20, 20, 3) for _ in range(count)]


def _totals(model):
    info = A.assemble_stiffness_matrix(model)[1]
    row = info["diagnostics"]["qualified_e4_pl_stiffness"]
    return row.get("reused_shape_count", 0), {
        k: {n: np.array(e._qualified_components[n]) for n in ("core", "pl", "hourglass", "numerical", "total", "frame")}
        for k, e in model.mesh.elements.items()
    }


def _separately(model):
    return {
        k: {n: np.array(v) for n, v in e.compute_stiffness_components(model.mesh, model.get_material("steel")).items()
            if n in ("core", "pl", "hourglass", "numerical", "total", "frame")}
        for k, e in model.mesh.elements.items()
    }


def _close(made, expected, limit=2.0e-12):
    """Every component against its own largest entry."""
    for key in expected:
        for name in expected[key]:
            scale = 1.0 if name == "frame" else np.abs(expected[key][name]).max()
            assert np.abs(made[key][name] - expected[key][name]).max() <= limit * scale, (key, name)


def test_turned_copies_are_computed_once(small_models):
    shapes, material = _turned(), STEEL
    reused, made = _totals(_loose(shapes, material))
    assert reused == len(shapes) - 1
    _close(made, _separately(_loose(shapes, material)))
    for row in made.values():
        np.testing.assert_array_equal(row["total"], row["total"].T)
        np.testing.assert_array_equal(row["total"], row["core"] + row["numerical"])


def test_small_models_are_bit_identical():
    shapes = _turned()
    reused, made = _totals(_loose(shapes))
    assert reused == 0
    expected = _separately(_loose(shapes))
    for key, row in expected.items():
        for name, value in row.items():
            np.testing.assert_array_equal(made[key][name], value)


def test_element_order_and_numbering_do_not_matter(small_models):
    shapes = _turned()
    _, first = _totals(_loose(shapes))
    _, shuffled = _totals(_loose(shapes, order=np.random.default_rng(1).permutation(len(shapes))))
    ids = [100 - 7 * k for k in range(len(shapes))]
    _, renumbered = _totals(_loose(shapes, ids=ids))
    for index, own in enumerate(ids, 1):
        for name, value in first[index].items():
            np.testing.assert_array_equal(shuffled[index][name], value)
            np.testing.assert_array_equal(renumbered[own][name], value)


def _mirrored():
    return [SHAPE, SHAPE[::-1] * [1, -1, 1]]


@pytest.mark.parametrize("case", ("near", "mirror", "scale", "warped", "thickness", "polarity"))
def test_different_facets_are_not_reused(small_models, case):
    near, scale, warped = SHAPE.copy(), SHAPE * (1 + 1e-9), SHAPE.copy()
    near[2, 0] += 1.0e-10
    warped[2, 2] += 1.0e-3
    shapes = {"near": [SHAPE, near], "mirror": _mirrored(), "scale": [SHAPE, scale],
              "warped": [warped, warped @ _rotation((0.3, 0.2, 0.1)).T]}.get(case, _turned(2))
    options = {"thickness": lambda k: 0.012 + 0.001 * k} if case == "thickness" else {}
    model = _loose(shapes, **options)
    if case == "polarity":
        object.__setattr__(model.mesh.elements[1], "director_polarity", -1)
    assert _totals(model)[0] == 0


def test_material_directions_and_normals_are_left_out(small_models):
    for option, value in (("reference_normal", lambda k: (0.0, 0.0, 1.0)), ("material_direction", lambda k: (1.0, 0.0, 0.0))):
        turned = [SHAPE + [k, 0, 0.1 * k] for k in range(3)]
        try:
            model = _loose([t @ _rotation((0, 0, 0.2 * k)).T for k, t in enumerate(turned)], **{option: value})
        except TypeError:
            pytest.skip(f"{option} is not a constructor option")
        assert _totals(model)[0] == 0


def _rectangle(width, length=1.0, at=(0.0, 0.0, 0.0)):
    made = np.array([[0, 0, 0], [length, 0, 0], [length, width, 0], [0, width, 0]], dtype=float)
    return made + np.array(at)


def _filled(shapes):
    """*shapes* first, then equal squares up to the real element limit."""
    square = _rectangle(1.0)
    return shapes + [square] * (R.MIN_ELEMENTS - len(shapes))


def _outcome(model, ids):
    """Totals of *ids*, or the error of the assembly."""
    try:
        A.assemble_stiffness_matrix(model)
    except ValueError as error:
        return str(error)
    return [np.array(model.mesh.elements[k]._qualified_components["total"]) for k in ids]


def _same_as_alone(outcome, shapes, limit=1.0e-11):
    for number, shape in enumerate(shapes, 1):
        model = _loose([shape])
        expected = model.mesh.elements[1].compute_stiffness_matrix(model.mesh, model.get_material("steel"))
        assert np.abs(outcome[number - 1] - expected).max() <= limit * np.abs(expected).max(), number


def test_a_facet_its_own_jacobian_refuses_is_refused():
    far = (0.0, 0.0, 1024.0)
    shapes = [_rectangle(4.2e-12, at=far), _rectangle(3.8e-12, at=far)]
    assert "element 2 has a nonpositive local Jacobian" in _outcome(_loose(_filled(shapes)), (1, 2))


@pytest.mark.parametrize("width", (1.0e-1, 1.0e-3, 1.0e-6, 1.0e-9))
def test_narrow_facets_far_from_the_origin_keep_their_own_stiffness(width):
    far = (0.0, 0.0, 1024.0)
    shapes = [_rectangle(width, at=far), _rectangle(width - 4.0e-13, at=far)]
    _same_as_alone(_outcome(_loose(_filled(shapes)), (1, 2)), shapes)


@pytest.mark.parametrize("width", (4.2e-12, 1.0e-9, 0.3))
def test_the_first_of_two_translated_copies_does_not_decide(width):
    near, far = _rectangle(width), _rectangle(width, at=(0.0, 0.0, 1024.0))
    third = _rectangle(width - 4.0e-13)
    first = _outcome(_loose(_filled([near, far, third])), (1, 2, 3))
    second = _outcome(_loose(_filled([far, near, third])), (2, 1, 3))
    if isinstance(first, str):
        assert first == second and "element 3 has a nonpositive" in first
    else:
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)


def test_far_from_the_origin_plain_copies_are_still_reused(small_models):
    shapes = [s + [64.0, -32.0, 16.0] for s in _turned(6)]
    reused, made = _totals(_loose(shapes))
    assert reused == 5
    _close(made, _separately(_loose(shapes)))


def _quad(rng, proportion):
    """A random convex quadrilateral of unit length whose width is near *proportion*."""
    while True:
        shape = _rectangle(proportion * rng.uniform(1.05, 2.0))
        shape[:, :2] += rng.uniform(-0.4, 0.4, (4, 2)) * [1.0, proportion]
        shape[:, 0] += rng.uniform(-0.8, 0.8) * shape[:, 1]
        _, _, width, length = R._local_shapes((shape - shape.mean(axis=0))[None])
        if width[0] > 0.0:
            return shape / length[0], width[0] / length[0]


@pytest.mark.parametrize("seed", range(4))
def test_over_the_allowed_range_every_part_changes_by_rounding_only(small_models, seed):
    rng = np.random.default_rng(seed)

    def pick(limits):
        low, high = np.log10(limits[0] * 1.0001), np.log10(limits[1] * 0.9999)
        return float(10.0 ** (low if rng.random() < 0.2 else high if rng.random() < 0.25 else rng.uniform(low, high)))

    used, tried = 0, 60
    for _ in range(tried):
        shape, width = _quad(rng, 2.0 ** rng.uniform(-6, 0))
        size = pick(R._LENGTH)
        moved = shape + rng.uniform(-1, 1, (4, 3)) * [1, 1, 0] * 0.4 * R._RELATIVE_LIMIT * width
        shapes = [size * shape, size * moved @ _rotation(rng.uniform(-3, 3, 3)).T]
        options = {name: pick(R._STABILIZATION) for name in
                   ("pl_stabilization", "hourglass_stabilization", "drilling_stabilization")}
        options["thickness"] = size * pick(R._THICKNESS)
        modulus, poisson = pick(R._MODULUS), float(rng.choice([0.0, 0.3, 0.4999, 0.5]))

        def build():
            model = _loose(shapes, **options)
            model.materials["steel"].elastic_modulus = modulus
            model.materials["steel"].poisson_ratio = poisson
            return model

        reused, made = _totals(build())
        expected = _separately(build())  # also: neither facet is refused on its own
        used += reused
        _close(made, expected, 1.0e-11)
    assert used >= tried // 2


@pytest.mark.parametrize("scales", (
    (5.975687169211617e-54, 5.975687169212333e-54),
    (4.975854180735357e-54, 4.975854180735135e-54),
    (4.3919987269192646e48, 4.391998726919287e48),
))
def test_extreme_sizes_keep_their_own_stiffness_or_refusal(scales):
    shape = _rectangle(0.5)
    shapes = [shape * scales[0], shape[:, [1, 2, 0]] * scales[1]]
    made = _outcome(_loose(_filled(shapes)), (1, 2))
    model = _loose([shapes[1]])
    try:
        own = model.mesh.elements[1].compute_stiffness_matrix(model.mesh, model.get_material("steel"))
    except ValueError as error:
        assert made == str(error).replace("element 1 ", "element 2 ")
    else:
        assert np.abs(made[1] - own).max() <= 1.0e-12 * np.abs(own).max()


class _FailsOnce(float):
    left = 1

    def _count(self):
        if type(self).left:
            type(self).left -= 1
            raise ValueError("first use")

    def __mul__(self, other):
        self._count()
        return float(self) * other

    __rmul__ = __mul__

    def __pow__(self, other):
        self._count()
        return float(self) ** other


@pytest.mark.parametrize("name,value", (
    ("thickness", "scalar"), ("pl_stabilization", "scalar"), ("material_angle_deg", "0.0"),
))
@pytest.mark.parametrize("victim", (1, 2, 3))
def test_foreign_element_values_give_the_original_error(small_models, name, value, victim):
    def failure(threshold):
        R.MIN_ELEMENTS, _FailsOnce.left = threshold, 1
        model = _loose(_turned(3))
        owned = model.mesh.elements[victim].__dict__
        owned[name] = _FailsOnce(owned[name]) if value == "scalar" else value
        with pytest.raises((TypeError, ValueError)) as caught:
            A.assemble_stiffness_matrix(model)
        return type(caught.value), str(caught.value)

    assert failure(1) == failure(10**9)


class _Pretender(type):
    """Its classes compare equal to ``float`` without being it."""

    def __eq__(cls, other):
        return other is float or cls is other

    __hash__ = type.__hash__


class _Boom(float, metaclass=_Pretender):
    def __mul__(self, other):
        raise ValueError("boom")

    __rmul__ = __mul__


@pytest.mark.parametrize("name,value", (("material_angle_deg", 10**20), ("thickness", _Boom(0.012))))
def test_integers_and_pretended_floats_give_the_original_error(name, value):
    model = _loose(_filled(_turned(2)))
    for key in (1, 2):
        model.mesh.elements[key].__dict__[name] = float(value)
    model.mesh.elements[2].__dict__[name] = value
    with pytest.raises((TypeError, ValueError), match="boom|deg2rad"):
        A.assemble_stiffness_matrix(model)


def test_the_first_error_of_a_material_is_reported():
    class Yield(float):
        def __ne__(self, other):
            if not hasattr(self, "seen"):
                self.seen = True
                raise ValueError("unexpected yield")
            return True

    shape = _rectangle(0.5)
    model = _loose(_filled([shape[:, [1, 2, 0]], shape]))
    model.materials["steel"].__dict__["yield_stress"] = Yield(355.0e6)
    with pytest.raises(ValueError, match="unexpected yield"):
        A.assemble_stiffness_matrix(model)


@pytest.mark.parametrize("difference", ("integer", "warm"))
def test_which_of_two_equal_elements_came_first_does_not_decide(difference):
    shape = _rectangle(0.5)
    turned = shape[:, [1, 2, 0]] * (1 + 8e-14)
    made = []
    for special in (2, 3):
        model = _loose(_filled([shape, turned, turned]))
        if difference == "integer":
            model.mesh.nodes[4 * special].__dict__["x"] = 0
        else:
            model.mesh.elements[special].compute_stiffness_matrix(model.mesh, model.get_material("steel"))
        A.assemble_stiffness_matrix(model)
        made.append([np.array(model.mesh.elements[k]._qualified_components["pl"]) for k in (2, 3)])
    for left, right in zip(made[0], made[1]):
        np.testing.assert_array_equal(left, right)


def test_a_derived_material_is_not_reused(small_models):
    model = _loose(_turned(3))
    steel = model.materials["steel"]
    derived = object.__new__(type("Derived", (type(steel),), {}))
    derived.__dict__.update(steel.__dict__)
    dict.__setitem__(model.materials, "steel", derived)
    assert _totals(model)[0] == 0


def test_reused_components_state_their_own_jacobian_and_whose_certificate(small_models):
    shapes = _turned()
    model, alone = _loose(shapes), _loose(shapes)
    A.assemble_stiffness_matrix(model)
    dispositions = []
    for key, element in model.mesh.elements.items():
        own = alone.mesh.elements[key].compute_stiffness_components(alone.mesh, alone.get_material("steel"))
        assert element._qualified_components["jacobian_centre"] == own["jacobian_centre"]
        assert element._qualified_components["warpage_ratio"] == own["warpage_ratio"]
        dispositions.append(element._qualified_components["stationary_solve_diagnostics"]["disposition"])
    # All of them, the chosen one included, use the shared solve.
    assert set(dispositions) == {"CERTIFIED_ON_EQUAL_SHAPE"}


def test_a_weakly_certified_shared_solve_is_not_used(small_models, monkeypatch):
    monkeypatch.setattr(R, "_CERTIFICATION_MARGIN", 0.0)
    shapes = _turned()
    reused, made = _totals(_loose(shapes))
    assert reused == 0  # the count is what was reused, not what was considered
    for key, row in _separately(_loose(shapes)).items():
        np.testing.assert_array_equal(made[key]["total"], row["total"])


def test_turned_matrices_are_not_kept_beside_the_frozen_ones(small_models, monkeypatch):
    form, earlier, alive = R.ShapeReuse.components, [], []

    def components(*arguments):
        alive.append(sum(reference() is not None for reference in earlier))
        made = form(*arguments)
        earlier.append(weakref.ref(made["total"]))
        return made

    monkeypatch.setattr(R.ShapeReuse, "components", components)
    assert _totals(_loose(_turned(8)))[0] == 7
    assert max(alive) <= 1  # at most the one just adopted


def test_many_shapes_at_the_real_limit():
    rng = np.random.default_rng(5)
    different = [SHAPE * (1.0 + 0.002 * k) for k in range(150)]
    shapes = _filled(different + [s @ _rotation(rng.uniform(-3, 3, 3)).T for s in different])
    reused, made = _totals(_loose(shapes))
    assert 145 <= reused <= 150  # two sides of a bucket edge: a missed reuse, not an error
    _close({k: made[k] for k in range(1, 302)}, _separately(_loose(shapes[:301])))


def test_material_that_cannot_yield_keeps_its_own_routes():
    different = [SHAPE * (1.0 + 0.002 * k) for k in range(150)]
    shapes = _filled(different + [s @ _rotation((0.3, 0.2, 0.1)).T for s in different])
    made = []
    for threshold in (R.MIN_ELEMENTS, 10**9):
        try:
            limit, R.MIN_ELEMENTS = R.MIN_ELEMENTS, threshold
            reused, totals = _totals(_loose(shapes, ELASTIC))
        finally:
            R.MIN_ELEMENTS = limit
        assert reused == 0
        made.append(totals)
    for key in range(1, 302):
        np.testing.assert_array_equal(made[0][key]["total"], made[1][key]["total"])


def _energy(matrix, vector):
    return math.fsum(
        float(vector[i]) * float(matrix[i, j]) * float(vector[j])
        for i in range(24) for j in range(24) if vector[i] and vector[j]
    )


@pytest.mark.parametrize("thickness", (1.01e-6, 1.0e-5, 1.0e-4, 1.0e-2, 1.0))
def test_a_weak_bending_mode_keeps_its_energy(small_models, thickness):
    flat = -_rectangle(0.016)
    mode = np.zeros(24)
    mode[[8, 10, 14, 16]] = 1, 2, 1, 2
    rng = np.random.default_rng(4)
    turns = [(-1.7965409130659844, -2.2830283214847427, 1.5461895851975296)]
    for turn in turns + [rng.uniform(-3, 3, 3) for _ in range(12)]:
        shapes = [flat, flat @ _rotation(turn).T]
        reused, made = _totals(_loose(shapes, thickness=thickness))
        assert reused == 1
        own = _separately(_loose(shapes, thickness=thickness))
        # Pure bending: the energy is proportional to the cubed thickness.  Any
        # formation loses digits to the shear stiffness as 1 / thickness**2;
        # with reuse no more than without.
        exact, allowed = 1230.7692307692307e6 * thickness**3, 5.0e-13 / thickness**2 + 1.0e-12
        for row in (own, made):
            assert _energy(row[1]["core"], mode) == pytest.approx(exact, rel=allowed)
        # Membrane and bending stay uncoupled exactly, as without reuse.
        membrane = [d for d in range(24) if d % 6 in (0, 1)]
        bending = [d for d in range(24) if d % 6 in (2, 3, 4)]
        assert not own[1]["core"][np.ix_(membrane, bending)].any()
        assert not made[1]["core"][np.ix_(membrane, bending)].any()


def test_a_weak_drilling_stiffness_survives_a_stiff_plate():
    flat = -_rectangle(0.016)
    turned = flat @ _rotation((-0.3191222895932886, -0.7688725807793642, -0.13755596617590315)).T
    options = dict(thickness=99.0, pl_stabilization=1e-9, hourglass_stabilization=1e-9, drilling_stabilization=1e-9)
    for shapes, key in (([flat, turned], 1), ([turned, flat], 2)):
        reused, made = _totals(_loose(_filled(shapes), **options))
        assert reused >= 1
        own = _separately(_loose([flat], **options))[1]
        assert made[key]["total"][11, 11] == pytest.approx(own["total"][11, 11], rel=1e-9)
        assert made[key]["core"][11, 11] == 0.0


def test_foreign_values_are_observed_in_the_original_order():
    calls = []

    class Thickness(float):
        def __float__(self):
            calls.append(float.__float__(self))
            if len(calls) == 2 and self == 0.012:
                raise ValueError("second conversion")
            return float.__float__(self)

    model = _loose(_filled([_rectangle(0.5), _rectangle(0.6)]))
    for key, value in ((1, 0.012), (2, 0.013)):
        model.mesh.elements[key].__dict__["thickness"] = Thickness(value)
    with pytest.raises(ValueError, match="second conversion"):
        A.assemble_stiffness_matrix(model)


def test_with_element_activity_every_observation_is_kept():
    def outcome(limit, shapes):
        calls = []

        class Activity:
            def scales(self, quantity, ids):
                return np.ones(len(ids))

            @property
            def sequence(self):
                calls.append(1)
                if len(calls) == limit:
                    raise ValueError("sequence read")
                return 0

        model = _loose(_filled(shapes))
        model.mesh.element_activity = Activity()
        try:
            A.assemble_stiffness_matrix(model)
        except ValueError as error:
            return str(error), len(calls)
        return None, len(calls)

    equal, different = _turned(2), _turned(2)
    different[1] = different[1] * 1.01
    count = outcome(None, different)[1]
    assert outcome(None, equal) == (None, count)
    assert outcome(count - 1, equal) == ("sequence read", count - 1)


@pytest.mark.parametrize("victim", (1, 2, 5))
def test_a_foreign_private_value_keeps_every_observation(victim):
    def outcome(limit, shapes):
        calls = []

        class Revision(int):
            def __int__(self):
                calls.append(1)
                if len(calls) == limit:
                    raise ValueError("late read")
                return 0

        model = _loose(_filled(shapes))
        model.mesh.elements[victim].__dict__["_qualified_plan_state_revision"] = Revision(0)
        try:
            A.assemble_stiffness_matrix(model)
        except ValueError as error:
            return str(error), len(calls)
        return None, len(calls)

    equal, different = _turned(2), _turned(2)
    different[1] = different[1] * 1.01
    count = outcome(None, different)[1]
    assert count > 0 and outcome(None, equal) == (None, count)
    assert outcome(count, equal) == ("late read", count)


@pytest.mark.parametrize("name", (
    "thickness", "drilling_stabilization", "material_angle_deg", "director_polarity", "element_id",
    "reduced_integration", "_is_4node", "_nl_cache", "_internal_forces", "added",
))
def test_any_foreign_stored_value_leaves_the_element_out(name):
    model = _loose(_turned(1))
    element = model.mesh.elements[1]
    assert R._plain_element(element)
    kind = type(element.__dict__.get(name))
    base = kind if kind in (int, float, str) else int
    element.__dict__[name] = type("Foreign", (base,), {})(element.__dict__.get(name) or 0)
    assert not R._plain_element(element)


def test_the_stored_names_are_those_of_a_new_element():
    assert set(_loose(_turned(1)).mesh.elements[1].__dict__) == R._STORED


@pytest.mark.parametrize("name", sorted(R._STORED))
def test_a_missing_stored_value_gives_the_original_outcome(small_models, name):
    def outcome(threshold):
        R.MIN_ELEMENTS = threshold
        model = _loose(_turned(3))
        dict.pop(model.mesh.elements[2].__dict__, name)
        try:
            return A.assemble_stiffness_matrix(model)[0].toarray()
        except Exception as error:  # noqa: BLE001 - any refusal, compared below
            return type(error), str(error)

    without, reused = outcome(10**9), outcome(1)
    if isinstance(without, tuple):
        assert reused == without
    else:
        np.testing.assert_allclose(reused, without, rtol=0, atol=1e-12 * np.abs(without).max())


def test_a_facet_that_declines_does_not_hold_the_shared_matrices(monkeypatch):
    prepared, prepare, form = [], R.prepare, R.ShapeReuse._components
    monkeypatch.setattr(R, "prepare", lambda *a: prepared.append(prepare(*a)) or prepared[-1])
    asked = []

    def declining(self, entry, *arguments):
        asked.append(entry[0])
        return None if len(asked) == 2 else form(self, entry, *arguments)

    monkeypatch.setattr(R.ShapeReuse, "_components", declining)
    A.assemble_stiffness_matrix(_loose(_filled(_turned(2))))
    assert len(asked) == 2 and asked[0] is asked[1]
    assert asked[0]._left == 0 and not asked[0]._made and prepared[0].reused == 0


def test_an_empty_material_name_is_left_to_the_model():
    model = _loose(_filled(_turned(2)))
    model.materials[""] = model.materials["steel"]
    model.current_material = "default"
    model.mesh.elements[2].material_name = ""
    assert "reused_shape_count" not in A.assemble_stiffness_matrix(model)[1]["diagnostics"]["qualified_e4_pl_stiffness"]


def test_an_overflowing_facet_does_not_hide_the_first_error():
    model = _loose(_filled([_rectangle(0.0), _rectangle(0.4)]))
    for node in range(8, 12):
        model.mesh.nodes[node].x = 1.0e308
    with np.errstate(over="raise"), pytest.raises(ValueError, match="diagonals cannot establish"):
        A.assemble_stiffness_matrix(model)


def test_shared_matrices_are_released_after_their_last_use(small_models, monkeypatch):
    made = []
    form = R._Shape._form

    def forming(shape, *arguments):
        result = form(shape, *arguments)
        made.append(weakref.ref(result[0]))
        return result

    prepared = []
    prepare = R.prepare
    monkeypatch.setattr(R._Shape, "_form", forming)
    monkeypatch.setattr(R, "prepare", lambda *a: prepared.append(prepare(*a)) or prepared[-1])
    shapes = _turned(4) + _turned(4, seed=8, shape=1.5 * SHAPE)
    assert _totals(_loose(shapes + shapes))[0] == 6  # two shapes, eight facets, each twice
    assert len(made) == 2 and prepared[0] is not None
    assert all(reference() is None for reference in made)


def test_no_foreign_comparison_is_added():
    calls = []

    class Name(str):
        def __eq__(self, other):
            calls.append("eq")
            return super().__eq__(other)

        __hash__ = str.__hash__

    counts = []
    for number in (R.MIN_ELEMENTS - 1, R.MIN_ELEMENTS):
        calls.clear()
        model = _loose(_filled([_rectangle(0.5), _rectangle(0.5)])[:number])
        for key in (1, 2):
            owned = model.mesh.elements[key].__dict__
            owned["warped_formulation"] = Name(owned["warped_formulation"])
        A.assemble_stiffness_matrix(model)
        counts.append(len(calls))
    assert counts[0] == counts[1]


def test_a_second_assembly_and_recovery_use_the_reused_matrices(small_models):
    model = _loose(_turned())
    first = A.assemble_stiffness_matrix(model)[0]
    np.testing.assert_array_equal(A.assemble_stiffness_matrix(model)[0].toarray(), first.toarray())
    u = np.random.default_rng(0).normal(scale=1e-5, size=model.mesh.dof_manager.total_dofs)
    made = compute_stresses(model, u)
    fresh = compute_stresses(_loose(_turned()), u)
    for key in fresh:
        np.testing.assert_allclose(made[key]["von_mises"], fresh[key]["von_mises"], rtol=1e-12)
    # The internal force comes from the reused matrices themselves.
    R.MIN_ELEMENTS = 10**9
    expected = A.assemble_stiffness_matrix(_loose(_turned()))[0] @ u
    np.testing.assert_allclose(first @ u, expected, rtol=0, atol=1e-12 * np.abs(expected).max())


def test_an_edited_node_is_computed_again(small_models):
    model = _loose(_turned())
    A.assemble_stiffness_matrix(model)
    model.mesh.nodes[4].x += 1.0e-3
    reused, made = _totals(model)
    fresh = _loose(_turned())
    fresh.mesh.nodes[4].x += 1.0e-3
    _close(made, _separately(fresh))

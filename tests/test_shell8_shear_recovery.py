"""Transverse shear of 8- and 6-node shells is recovered from the stiffness shear points.

The stiffness integrates transverse shear at the 2x2 (8-node) or 3-point (6-node)
rule.  Reading the raw shear strain anywhere else reports strain the solution never
resisted: in a 6 mm plate that false shear was about 200 times the real one and
dominated von Mises.
"""
import numpy as np
import pytest

from anyfesolver import FEModel, Material, ShellElement

E, NU = 210e9, 0.3
MAT = Material("steel", E, NU, 7850)
G = E / 2 / (1 + NU)
SHEAR = ("shear_xz", "shear_yz")
Q8 = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0)], float)
T6 = np.array([(0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5)], float)
CUSTOM = np.array([(-.4, .2), (.7, .1), (1., -1.), (0., 0.)])


def element_model(points, thickness=.02, **options):
    model = FEModel("one shell")
    model.register_material(MAT)
    for index, point in enumerate(points, 1):
        model.add_node(index, *map(float, point))
    element = ShellElement(1, list(range(1, len(points) + 1)), "steel", thickness=thickness, **options)
    model.add_element(1, element)
    return model, element


def shape(kind, geometry):
    natural = Q8 if kind == 8 else T6
    x, y = natural.T
    if geometry == "flat":
        return np.column_stack((x, .5 * y, 0 * x))
    if geometry == "skew":  # straight, non-parallel sides (8-node); a general affine triangle
        return np.column_stack((x + .25 * y + (.2 * x * y if kind == 8 else 0), .6 * y + .1 * x, 0 * x))
    if geometry == "off-centre":  # flat, mid-side nodes moved along and out of the sides
        moved = np.column_stack((x, .5 * y, 0 * x))
        moved[kind // 2 if kind == 8 else 3:, :2] += .06 * np.array([(1, .5), (-.5, 1), (-1, .4), (.3, -1)])[:kind - (4 if kind == 8 else 3)]
        return moved
    angle = .5 * x
    return np.column_stack((2 * np.sin(angle), .5 * y, 2 * np.cos(angle)))


def raw_shear(element, model, u, points):
    """Raw shear strain at ``points`` as global vectors, and the local frames there."""
    coords = element.get_node_coordinates(model.mesh)
    vectors, frames = [], []
    for xi, eta in points:
        N, a, b = element.compute_shape_functions(float(xi), float(eta))
        R, dx, dy, _ = element._local_frame_and_derivatives(coords, a, b)
        vectors.append(R[:, :2] @ element._build_shell_b_matrices(N, dx, dy)[2] @ element._local_dof_transform(R) @ u)
        frames.append(R)
    return np.array(vectors), np.array(frames)


def turn(start, end):
    """Smallest rotation (Rodrigues) that takes the unit normal ``start`` to ``end``."""
    x, y, z = np.cross(start, end)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + skew + skew @ skew / (1 + start @ end)


def expected_shear(element, model, u, points):
    """Oracle: turn the vectors at the stiffness points into each output surface, then fit."""
    stations = np.asarray(element.shear_gauss_points)
    raw, at = raw_shear(element, model, u, stations)
    basis = (lambda p: np.column_stack((np.ones(len(p)), p, p[:, 0] * p[:, 1]))) if element.num_nodes == 8 \
        else (lambda p: np.column_stack((np.ones(len(p)), p)))
    weights = basis(np.asarray(points)) @ np.linalg.inv(basis(stations))
    _, out = raw_shear(element, model, u, points)
    return np.array([
        sum(w * turn(k[:, 2], R[:, 2]) @ v for w, k, v in zip(row, at, raw)) @ R[:, :2] for row, R in zip(weights, out)
    ])


@pytest.mark.parametrize("points", [None, CUSTOM], ids=["gauss", "custom"])
@pytest.mark.parametrize("geometry", ["flat", "skew", "off-centre", "curved"])
@pytest.mark.parametrize("kind", [8, 6])
def test_shear_comes_from_the_stiffness_points(kind, geometry, points):
    model, element = element_model(shape(kind, geometry))
    u = np.random.default_rng(7).normal(0, 1e-5, 6 * kind)
    options = {} if points is None else {"natural_points": points}
    got = element.compute_stresses(model.mesh, u, MAT, return_global=True, **options)
    stations = element.gauss_points if points is None else points
    tau = 5 / 6 * G * expected_shear(element, model, u, stations)
    np.testing.assert_allclose(np.column_stack([got[k] for k in SHEAR]), tau, rtol=1e-9, atol=1e-9 * abs(tau).max())
    # von Mises, and the global tensor, use the same shear
    m, b = (np.column_stack([got[f"{p}_{c}"] for c in ("xx", "yy", "xy")]) for p in ("membrane", "bending"))
    worst = np.zeros(len(tau))
    for sign in (1, -1):
        x, y, xy = (m + sign * b).T
        worst = np.maximum(worst, np.sqrt(x**2 + y**2 - x * y + 3 * (xy**2 + tau[:, 0]**2 + tau[:, 1]**2)))
    np.testing.assert_allclose(got["von_mises"], worst, rtol=1e-9)
    np.testing.assert_allclose(got["local_xz_top"], got["shear_xz"], rtol=0, atol=0)
    top = np.array([[got[f"global_{''.join(sorted(a + c))}_top"] for c in "xyz"] for a in "xyz"])
    invariant = np.sqrt(1.5 * np.einsum("ijg,ijg->g", top, top) - .5 * np.einsum("iig->g", top)**2)
    x, y, xy = (m + b).T
    np.testing.assert_allclose(invariant, np.sqrt(x**2 + y**2 - x * y + 3 * (xy**2 + (tau**2).sum(axis=1))), rtol=1e-9)


@pytest.mark.parametrize("kind", [8, 6])
def test_generalized_section_shear_uses_the_same_points(kind):
    from anyfesolver.shell_sections import GeneralizedShellSection
    h, q = .02, E / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    section = GeneralizedShellSection(A=h * q, B=np.zeros((3, 3)), D=h**3 / 12 * q, As=5 / 6 * G * h * np.eye(2))
    model, element = element_model(shape(kind, "skew"), shell_section=section)
    u = np.random.default_rng(8).normal(0, 1e-5, 6 * kind)
    got = element.compute_stresses(model.mesh, u, MAT, return_global=True)
    strain = expected_shear(element, model, u, element.gauss_points)
    np.testing.assert_allclose(got["transverse_shear_strain"], strain, rtol=1e-9, atol=1e-9 * abs(strain).max())
    np.testing.assert_allclose(got["transverse_shear_resultants"], 5 / 6 * G * h * strain, rtol=1e-9,
                               atol=1e-9 * 5 / 6 * G * h * abs(strain).max())
    np.testing.assert_allclose(np.linalg.norm(got["global_transverse_shear_resultants"], axis=1),
                               np.linalg.norm(got["transverse_shear_resultants"], axis=1), rtol=1e-12)


@pytest.mark.parametrize("geometry", ["flat", "skew", "off-centre"])
@pytest.mark.parametrize("kind", [8, 6])
def test_constant_shear_is_reproduced(kind, geometry):
    points = shape(kind, geometry)
    model, element = element_model(points)
    slope = np.array([1e-3, -4e-4])
    u = np.zeros((kind, 6))
    u[:, 2] = points[:, :2] @ slope
    got = element.compute_stresses(model.mesh, u.ravel(), MAT, return_global=True, natural_points=np.abs(CUSTOM))
    for index, key in enumerate(("global_xz_top", "global_yz_top")):
        np.testing.assert_allclose(got[key], 5 / 6 * G * slope[index], rtol=1e-10)


@pytest.mark.parametrize("kind", [8, 6])
def test_constant_shear_around_a_cylinder_is_reproduced(kind):
    """Shear carried by the surface keeps its size and direction along the curve."""
    from anyfesolver.elements import _stiffness_point_shear
    model, element = element_model(shape(kind, "curved"))
    coords = element.get_node_coordinates(model.mesh)
    normal = coords * (1, 0, 1) / np.linalg.norm(coords[:, [0, 2]], axis=1)[:, None]
    along = np.cross((0., 1., 0.), normal)
    # Rotation only: gamma = theta x n, so theta = n x gamma gives this shear at the nodes.
    u = np.zeros((kind, 6))
    u[:, 3:] = np.cross(normal, 1e-3 * along + 4e-4 * np.array((0., 1., 0.)))
    points = np.asarray(element.gauss_points)
    got = _stiffness_point_shear(element, coords, u.ravel(), points)
    _, frames = raw_shear(element, model, u.ravel(), points)
    out = np.cross((0., 1., 0.), frames[:, :, 2])
    np.testing.assert_allclose(np.einsum("gk,gk->g", got, out), 1e-3, rtol=5e-3)
    np.testing.assert_allclose(got[:, 1], 4e-4, rtol=5e-3)


def test_values_at_the_stiffness_points_are_not_touched():
    """Reduced integration outputs at the stiffness points: the raw values, bit for bit."""
    model, element = element_model(shape(8, "skew"), reduced_integration=True)
    u = np.random.default_rng(9).normal(0, 1e-5, 48)
    got = element.compute_stresses(model.mesh, u, MAT)
    raw, frames = raw_shear(element, model, u, element.shear_gauss_points)
    tau = 5 / 6 * MAT.shear_modulus * np.einsum("gk,gkc->gc", raw, frames[:, :, :2])
    np.testing.assert_allclose(np.column_stack([got[k] for k in SHEAR]), tau, rtol=1e-12)


def bent(name):
    """Eight-node elements whose normals turn more than 90 degrees inside the element."""
    s = 1 / np.sqrt(3)
    x, y = Q8.T
    return np.column_stack((x, *{
        "folded": ((x - s / 2) * y, 4 * (x * (x - s) * y - s * x**2 / 2)),
        "folded flat": ((x - s / 2) * y, 1e-7 * y),
        "opposite": (x * y, (6 * x**2 - 1) * y - 1.5 * x**2),
        "half circle": (y, 2 * x**2),
        "uneven": (y, 2 * x**2 - 2 * x),
        "sharp": (y, 8 * (x - .4)**2),
    }[name]))


@pytest.mark.parametrize("points", [None, [(.25, -.4)]], ids=["default", "custom"])
@pytest.mark.parametrize("name", ["folded", "folded flat", "opposite", "half circle", "uneven", "sharp"])
def test_an_element_bent_more_than_90_degrees_is_calculated_as_before(name, points):
    """Owner decision 2026-12-28: there the raw shear at the output points is kept."""
    model, element = element_model(bent(name))
    u = np.random.default_rng(3).normal(0, 1e-5, 48)
    got = element.compute_stresses(model.mesh, u, MAT, **({} if points is None else {"natural_points": points}))
    raw, frames = raw_shear(element, model, u, element.gauss_points if points is None else points)
    want = 5 / 6 * G * np.einsum("gk,gkc->gc", raw, frames[:, :, :2])
    np.testing.assert_allclose(np.column_stack([got[key] for key in SHEAR]), want, rtol=1e-9, atol=1e-3)


def test_a_folded_element_is_not_left_out_of_the_results():
    from anyfesolver.assembly import compute_stresses
    model, _ = element_model(bent("folded"))
    got = compute_stresses(model, np.full(48, 1e-5))[1]
    assert all(np.all(np.isfinite(got[key])) for key in SHEAR)


@pytest.mark.parametrize("degrees, corrected", [(60, True), (88, True), (92, False)])
def test_the_limit_is_90_degrees_between_normals_in_the_element(degrees, corrected):
    """The parabola z = h x**2 turns by 2 atan(2 h) from side to side."""
    x, y = Q8.T
    model, element = element_model(np.column_stack((x, y, np.tan(np.radians(degrees / 2)) / 2 * x**2)))
    u = np.random.default_rng(4).normal(0, 1e-5, 48)
    got = element.compute_stresses(model.mesh, u, MAT)
    raw, frames = raw_shear(element, model, u, element.gauss_points)
    same = np.allclose(got["shear_xz"], 5 / 6 * G * np.einsum("gk,gk->g", raw, frames[:, :, 0]), rtol=1e-6)
    assert same is not corrected


def test_exactly_90_degrees_is_within_the_limit():
    """Codex review: perpendicular normals whose product rounds to just below zero."""
    nodes = np.array([(32, -10, -34), (-24, -42, 54), (-16, -34, 62), (40, -2, -26),
                      (-4, -4, -4), (-20, -38, 58), (4, 4, 4), (36, -6, -30)], float)
    model, element = element_model(nodes)
    u = np.zeros((8, 6))
    u[:, 4] = 1e-3 * Q8[:, 0]**2
    got = element.compute_stresses(model.mesh, u.ravel(), MAT, natural_points=[(0., 0.)])
    np.testing.assert_allclose([got[key][0] / 1e6 for key in SHEAR], (12.95, 3.94), atol=.01)


def test_a_point_next_to_a_collapsed_corner_keeps_its_shear():
    """Codex review: the Jacobian there is at the limit of what the output frame accepts."""
    x, y = Q8.T
    model, element = element_model(np.column_stack((x * (1 + y) / 2, y, 0 * x)))
    u = np.zeros((8, 6))
    u[:, 4] = 1e-3
    got = element.compute_stresses(
        model.mesh, u.ravel(), MAT, natural_points=[(-0.8999999999999999, -0.9999999999979998)])
    np.testing.assert_allclose(np.hypot(*[got[key][0] for key in SHEAR]), 5 / 6 * G * 1e-3, rtol=1e-3)


@pytest.mark.parametrize("size", [1e-6, 1e-3, 1.])
def test_an_inverted_corner_is_past_the_limit_at_any_size(size):
    """Codex review: the Jacobian must be judged against the element, not a fixed number."""
    x, y = Q8.T
    model, element = element_model(size * np.column_stack((2 * x * (.85 + y), 3 * y, 0 * x)))
    u = np.zeros((8, 6))
    u[:, 4] = 1e-3 * x**2
    got = element.compute_stresses(model.mesh, u.ravel(), MAT, natural_points=[(0., 0.)])
    np.testing.assert_allclose([got[key][0] for key in SHEAR], 0., atol=1.)


@pytest.mark.parametrize("size", [1e-3, 1.])
@pytest.mark.parametrize("origin", [(0., 0., 0.), (431.7, -977.1, 53.3)])
def test_a_collapsed_side_is_within_the_limit_wherever_it_lies(size, origin):
    x, y = Q8.T
    model, element = element_model(size * np.column_stack((x * (1 + y) / 2, y, 0 * x)) + origin)
    u = np.zeros((8, 6))
    u[:, 4] = 1e-3 * x**2
    got = element.compute_stresses(model.mesh, u.ravel(), MAT, natural_points=[(0., 0.)])
    np.testing.assert_allclose(np.hypot(*[got[key][0] for key in SHEAR]), 5 / 6 * G * 1e-3 / 3, rtol=1e-6)


def test_a_point_gives_the_same_shear_alone_and_with_others():
    for nodes in (shape(8, "curved"), bent("sharp"), bent("uneven")):
        model, element = element_model(nodes)
        u = np.random.default_rng(6).normal(0, 1e-5, 48)
        stations = np.asarray(element.shear_gauss_points)
        every = element.compute_stresses(model.mesh, u, MAT, natural_points=stations)
        for index, point in enumerate(stations):
            alone = element.compute_stresses(model.mesh, u, MAT, natural_points=[point])
            for key in SHEAR:
                np.testing.assert_allclose(alone[key][0], every[key][index], rtol=1e-9, atol=1e-3)


@pytest.mark.parametrize("kind", [8, 6])
@pytest.mark.parametrize("height", [.2, 1., 2.])
def test_constant_shear_on_a_strongly_curved_element(kind, height):
    """Uniform shear stays uniform on both sides of the 90 degree limit."""
    flat = shape(kind, "flat")[:, :2]
    x = flat[:, 0] - (flat[:, 0].max() + flat[:, 0].min()) / 2
    model, element = element_model(np.column_stack((x, flat[:, 1], height * x**2)))
    u = np.zeros((kind, 6))
    u[:, 4] = 1e-3
    got = element.compute_stresses(model.mesh, u.ravel(), MAT)
    size = np.hypot(got["shear_xz"], got["shear_yz"])
    np.testing.assert_allclose(size, 5 / 6 * G * 1e-3, rtol=1e-9)


@pytest.mark.parametrize("low, high", [(-.5, .5), (-.25, .75), (0., .75)])
def test_quadrilateral_weights_follow_the_points_of_the_stiffness(low, high):
    model, element = element_model(shape(8, "flat"))
    element.GAUSS_POINTS_2x2 = np.array([(low, -.5), (high, -.5), (high, .5), (low, .5)])
    u = np.zeros((8, 6))
    u[:, 4] = 1e-3 * Q8[:, 0]
    every = element.compute_stresses(model.mesh, u.ravel(), MAT, natural_points=element.GAUSS_POINTS_2x2)
    single = element.compute_stresses(model.mesh, u.ravel(), MAT, natural_points=[(high, .5)])
    for key in SHEAR:
        np.testing.assert_allclose(single[key][0], every[key][2], rtol=1e-12, atol=1e-6)


def test_triangle_weights_do_not_depend_on_the_order_of_the_points(monkeypatch):
    model, element = element_model(shape(6, "skew"))
    u = np.random.default_rng(5).normal(0, 1e-5, 36)
    before = element.compute_stresses(model.mesh, u, MAT)
    monkeypatch.setattr(ShellElement, "TRI_GAUSS_POINTS_3", ShellElement.TRI_GAUSS_POINTS_3[[0, 2, 1]])
    after = element.compute_stresses(model.mesh, u, MAT)
    for key in SHEAR:
        np.testing.assert_allclose(after[key], before[key], rtol=1e-9)


def clamped_strip(kind, across, thickness, width=.625, load=14.08e3):
    """Long clamped plate strip (cylindrical bending) under pressure, one element long."""
    model = FEModel("strip")
    model.register_material(MAT)
    size, ids = width / across, {}

    def node(i, j):  # half-element grid
        if (i, j) not in ids:
            ids[i, j] = len(ids) + 1
            model.add_node(ids[i, j], i * size / 2, j * size / 2, 0.)
        return ids[i, j]

    cells, weights = [], []
    for e in range(across):
        c = [(2 * e, 0), (2 * e + 2, 0), (2 * e + 2, 2), (2 * e, 2)]
        mid = lambda a, b: ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        if kind == 8:
            cells.append(c + [mid(c[k], c[(k + 1) % 4]) for k in range(4)])
            weights.append([-1 / 12] * 4 + [1 / 3] * 4)
        else:
            for t in ((c[0], c[1], c[2]), (c[0], c[2], c[3])):
                cells.append(list(t) + [mid(t[k], t[(k + 1) % 3]) for k in range(3)])
                weights.append([0] * 3 + [1 / 6] * 3)
    force = {}
    for index, (cell, weight) in enumerate(zip(cells, weights), 1):
        nodes = [node(*p) for p in cell]
        model.add_element(index, ShellElement(index, nodes, "steel", thickness=thickness))
        for n, w in zip(nodes, weight):
            force[n] = force.get(n, 0) + w * load * size**2
    return model, ids, force


def solve_strip(kind, across, thickness):
    model, ids, force = clamped_strip(kind, across, thickness)
    n = 6 * len(ids)
    K = np.zeros((n, n))
    for element in model.mesh.elements.values():
        dofs = np.concatenate([np.arange(6 * (i - 1), 6 * i) for i in element.node_ids])
        K[np.ix_(dofs, dofs)] += element.compute_stiffness_matrix(model.mesh, MAT)
    f = np.zeros(n)
    for i, value in force.items():
        f[6 * (i - 1) + 2] = value
    fixed = set()
    for (i, _j), number in ids.items():
        base = 6 * (number - 1)
        fixed.update((base, base + 1, base + 3, base + 5))  # cylindrical bending, no in-plane motion
        if i in (0, 2 * across):
            fixed.update(range(base, base + 6))
    free = np.array(sorted(set(range(n)) - fixed))
    u = np.zeros(n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    shear = vm = 0.
    for element in model.mesh.elements.values():
        dofs = np.concatenate([np.arange(6 * (i - 1), 6 * i) for i in element.node_ids])
        got = element.compute_stresses(model.mesh, u[dofs], MAT)
        shear = max(shear, *(abs(got[k]).max() for k in SHEAR))
        vm = max(vm, got["von_mises"].max())
    return u[2::6].max(), shear, vm


@pytest.mark.parametrize("kind,across", [(8, 2), (8, 4), (8, 8), (6, 4), (6, 8)])
def test_thin_clamped_strip_has_no_false_shear(kind, across):
    load, width, thickness = 14.08e3, .625, .006
    _, shear, vm = solve_strip(kind, across, thickness)
    by_hand_shear = 1.0 * load * width / 2 / thickness
    by_hand_vm = load * width**2 / 2 / thickness**2 * np.sqrt(1 - NU + NU**2)
    # The triangle's own shear is only approximate on coarse meshes (raw: 28 and 15 times).
    assert shear < (1.02 if kind == 8 else 8) * by_hand_shear
    assert vm < 1.02 * by_hand_vm


if __name__ == "__main__":
    for thickness in (.006, .012, .025):
        for kind in (8, 6):
            for across in (1, 2, 4, 8, 16):
                w, s, v = solve_strip(kind, across, thickness)
                print(f"t={thickness * 1e3:.0f} T/Q{kind} {across:2d} across: w {w * 1e3:.3f} mm shear {s / 1e6:.2f} vM {v / 1e6:.1f}")

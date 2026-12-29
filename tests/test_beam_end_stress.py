"""Beam bending stress at both element ends: the end moments are the element's own end
forces, and the equivalent stress is the worst of the two ends and the middle."""
import itertools

import numpy as np
import pytest

from anyfesolver import (BeamElement, FEModel, FixedSupport, LoadCase, PatternCase, RecoveryConfig,
                         export_recovery_capsule, prepare_static_response_evaluator, solve_linear)
from anyfesolver.assembly import compute_stresses
from anyfesolver.elements import QuadraticBeamElement
from anyfesolver.exact_beam_batch import (disable_exact_beam_batch, enable_exact_beam_batch,
                                          exact_beam_batch_status)
from anyfesolver.fe_core import Material

E = 210e9
B, H, LENGTH = .01, .1, 2.
SECTION = {"area": B * H, "Iy": B * H**3 / 12, "Iz": H * B**3 / 12, "J": 4 * H * B**3 / 12, "c_y": B / 2, "c_z": H / 2}
WY, WZ = B * H**2 / 6, H * B**2 / 6
KINDS = [BeamElement, QuadraticBeamElement]
ENDS = ("bending_stress_y_end1", "bending_stress_y_end2", "bending_stress_z_end1", "bending_stress_z_end2")


def beam_model(kind, count, start=(0., 0., 0.), end=(LENGTH, 0., 0.), section=None):
    """Straight beam of *count* elements between two points."""
    per = 2 if kind is QuadraticBeamElement else 1
    model = FEModel("beam")
    model.add_material("steel", E, .3, density=7850.)
    last = per * count + 1
    for index in range(last):
        model.add_node(index + 1, *(np.array(start) + (np.array(end) - np.array(start)) * index / (last - 1)))
    for index in range(count):
        first = per * index + 1
        model.add_element(index + 1, kind(index + 1, list(range(first, first + per + 1)), "steel", dict(section or SECTION)))
    return model, last


def line_load(model, count, kind, total):
    """The nodal forces ANYfem makes of a uniform line load: no nodal moments."""
    load = LoadCase("line")
    per, shares = (2, (1 / 6, 2 / 3, 1 / 6)) if kind is QuadraticBeamElement else (1, (.5, .5))
    for index in range(count):
        for step, share in enumerate(shares):
            load.add_nodal_load(per * index + 1 + step, [0., 0., total / count * share, 0., 0., 0.])
    return load


def stations(record):
    """(bending y, bending z) at end 1, the middle and end 2."""
    return [(record["bending_stress_y" + s], record["bending_stress_z" + s]) for s in ("_end1", "", "_end2")]


def governing(record):
    sigma = abs(record["axial_stress"]) + max(abs(y) + abs(z) for y, z in stations(record))
    shear = record["shear_stress_y"]**2 + record["shear_stress_z"]**2 + record["torsional_stress"]**2
    return np.sqrt(sigma**2 + 3 * shear)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("count", [1, 3])
def test_a_cantilever_reaches_the_moment_at_the_wall(kind, count):
    model, last = beam_model(kind, count)
    model.add_boundary_condition(FixedSupport("wall", [1]))
    load = LoadCase("tip")
    load.add_nodal_load(last, [0., 30., -1000., 0., 0., 0.])
    records = compute_stresses(model, solve_linear(model, load)[0])
    for index in range(count):
        record, arms = records[index + 1], (LENGTH * (1 - index / count), LENGTH * (1 - (index + 1) / count))
        for name, arm in zip(ENDS, (arms * 2)):
            force, modulus = (1000., WY) if "_y_" in name else (30., WZ)
            np.testing.assert_allclose(abs(record[name]), force * arm / modulus, rtol=1e-6, atol=1.)
    assert records[1]["von_mises"] >= 1000. * LENGTH / WY + 30. * LENGTH / WZ - 1.


@pytest.mark.parametrize("kind,percent", [(BeamElement, (75., 94., 98.5)), (QuadraticBeamElement, (100., 100., 100.))])
def test_a_beam_fixed_at_both_ends_no_longer_shows_too_little(kind, percent):
    """With two elements the middle values are zero; the hand value is wL^2/12."""
    for count, expected in zip((2, 4, 8), percent):
        model, last = beam_model(kind, count)
        model.add_boundary_condition(FixedSupport("walls", [1, last]))
        records = compute_stresses(model, solve_linear(model, line_load(model, count, kind, -2000.))[0])
        hand = 2000. * LENGTH / 12 / WY
        np.testing.assert_allclose(100 * abs(records[1]["bending_stress_y_end1"]) / hand, expected, atol=.5)
        assert records[1]["von_mises"] >= abs(records[1]["bending_stress_y_end1"])


def single(kind, seed, offsets=None, material=None):
    """One slanted beam with random end motion."""
    rng = np.random.default_rng(seed)
    model, _last = beam_model(kind, 1, rng.normal(size=3), rng.normal(size=3) + 3., dict(SECTION, orientation=[.2, -.4, 1.]))
    element = model.mesh.elements[1]
    if offsets is not None:
        element.set_linear_nodal_offsets(offsets)
    return model, element, material or model.get_material("steel"), rng.normal(size=6 * len(element.node_ids)) * 1e-3


@pytest.mark.parametrize("kind,offsets", [(BeamElement, None), (QuadraticBeamElement, None),
                                          (BeamElement, [[0., .03, -.2], [.01, .0, -.25]])])
@pytest.mark.parametrize("seed", range(4))
def test_the_end_stresses_are_the_element_end_forces(kind, offsets, seed):
    model, element, material, u = single(kind, seed, offsets)
    turn = element._beam_frame_and_transform(element.get_node_coordinates(model.mesh))[1]
    force = np.linalg.solve(turn.T, element.compute_stiffness_matrix(model.mesh, material) @ u)
    record = element.compute_stresses(model.mesh, u, material)
    expected = [-force[4] / WY, force[-2] / WY, -force[5] / WZ, force[-1] / WZ]
    np.testing.assert_allclose([record[name] for name in ENDS], expected, rtol=1e-8, atol=1e-6 * np.abs(expected).max())
    if kind is BeamElement:   # linear moments: the middle is the mean of the ends
        for axis in "yz":
            middle = record["bending_stress_" + axis]
            mean = (record[f"bending_stress_{axis}_end1"] + record[f"bending_stress_{axis}_end2"]) / 2
            np.testing.assert_allclose(mean, middle, rtol=1e-9, atol=1e-6 * np.abs(expected).max())
    np.testing.assert_allclose(record["von_mises"], governing(record), rtol=1e-12)
    assert record["equivalent_stress"] == record["von_mises"]
    assert {type(record[name]) for name in ENDS} == {type(record["bending_stress_y"])}


@pytest.mark.parametrize("kind", KINDS)
def test_the_two_bending_stresses_are_taken_at_the_same_place(kind):
    """Bending y peaks at one end and bending z at the other: their peaks never add."""
    model, last = beam_model(kind, 1)
    model.add_boundary_condition(FixedSupport("wall", [1]))
    load = LoadCase("tip")
    load.add_nodal_load(last, [0., 30., -1000., 0., 0., -60.])
    record = compute_stresses(model, solve_linear(model, load)[0])[1]
    peaks = [max(abs(pair[axis]) for pair in stations(record)) for axis in (0, 1)]
    worst = max(abs(y) + abs(z) for y, z in stations(record))
    assert worst < .9 * sum(peaks)
    np.testing.assert_allclose(record["von_mises"], governing(record), rtol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_hill_stress_uses_the_worst_place_too(kind):
    from anyfesolver.materials import Hill48Yield

    material = Material("steel", E, .3, 7850.)
    material.hill_yield = Hill48Yield(355e6, 355e6, 355e6, 1e12, 1e12, 1e12)   # shear counts for nothing
    model, element, material, u = single(kind, 7, material=material)
    record = element.compute_stresses(model.mesh, u, material)
    sigma = abs(record["axial_stress"]) + max(abs(y) + abs(z) for y, z in stations(record))
    middle = abs(record["axial_stress"]) + sum(abs(v) for v in stations(record)[1])
    assert sigma > 1.05 * middle
    np.testing.assert_allclose(record["equivalent_stress"], sigma, rtol=1e-6)


def frame(count=40):
    model, last = beam_model(BeamElement, count, (0., 0., 0.), (12., 3., 2.))
    model.add_boundary_condition(FixedSupport("wall", [1]))
    load = LoadCase("p")
    load.add_nodal_load(last, [20e3, 40., -300., 25., 0., 0.])
    load.add_nodal_load(last // 2, [0., 0., 900., 0., -4000., 30.])
    return model, load


def test_the_batch_gives_the_bits_of_the_scalar_code():
    model, load = frame()
    u = solve_linear(model, load)[0]
    before = exact_beam_batch_status()["recovery_batches"]
    batched = compute_stresses(model, u)
    assert exact_beam_batch_status()["recovery_batches"] > before
    disable_exact_beam_batch()
    try:
        scalar = compute_stresses(model, u)
    finally:
        enable_exact_beam_batch()
    assert batched == scalar
    assert all(set(ENDS) <= set(record) for record in batched.values())
    # neighbours without a load between them agree at the shared node
    for left, right in zip(range(1, 18), range(2, 19)):
        np.testing.assert_allclose(batched[left]["bending_stress_y_end2"], batched[right]["bending_stress_y_end1"], rtol=1e-5, atol=100.)


def value(record, name):
    return float(np.asarray(record[name]).reshape(-1)[0])


@pytest.mark.parametrize("execution", ["canonical", "certified_library", "certified_vectorized"])
@pytest.mark.parametrize("requested", [None, ("von_mises",)])
def test_the_prepared_routes_use_the_worst_place(execution, requested):
    model, load = frame(6)
    config = RecoveryConfig(include_stresses=True, **({} if requested is None else {"components": requested}))
    with prepare_static_response_evaluator(model, {"p": load}, recovery_config=config, stress_execution=execution) as evaluator:
        case = next(evaluator.iter_batches([PatternCase("a", {"p": -1.5})])).case_results[0]
    direct = compute_stresses(model, -1.5 * solve_linear(model, load)[0])
    for key, record in case["element_stresses"].items():
        np.testing.assert_allclose(value(record, "von_mises"), direct[int(key)]["von_mises"], rtol=1e-7)
        if requested is None:
            for name in ENDS:
                np.testing.assert_allclose(value(record, name), direct[int(key)][name], rtol=1e-6, atol=10.)


def test_the_yielding_beam_result_has_no_elastic_end_stresses():
    """Committed fibre stresses exist at the integration stations only."""
    from anyfesolver import dnv_c208_steel_curve, recover_stress_result, solve_static_nonlinear

    section = dict(SECTION, fiber_plasticity=True)
    model, last = beam_model(BeamElement, 2, section=section)
    model.materials["steel"].hardening_curve = dnv_c208_steel_curve("S355", 0.01)
    model.add_boundary_condition(FixedSupport("wall", [1]))
    load = LoadCase("tip")
    load.add_nodal_load(last, [1000., 0., -100., 0., 0., 0.])
    result = solve_static_nonlinear(model, load, num_steps=2)
    records = recover_stress_result(model, result.displacements, nonlinear_result=result).element_stresses
    assert "fiber_stress_max" in records[1]
    assert not set(ENDS) & set(records[1])


@pytest.mark.parametrize("kind", KINDS)
def test_section_forces_along_the_beam(kind):
    """The three-node beam failed here with a size mismatch."""
    model, last = beam_model(kind, 1)
    model.add_boundary_condition(FixedSupport("wall", [1]))
    load = LoadCase("tip")
    load.add_nodal_load(last, [500., 30., -1000., 12., 0., 0.])
    if kind is QuadraticBeamElement:
        load.add_nodal_load(2, [0., 0., -400., 0., 0., 0.])
    u = solve_linear(model, load)[0]
    x = np.array([0., .4, 1.6, 2.])
    got = model.mesh.elements[1].recover_linear_section_forces(
        model.mesh, u, model.get_material("steel"), np.c_[x, 0 * x, 0 * x])
    middle = -400. * (x < 1.) if kind is QuadraticBeamElement else 0 * x
    expected = np.c_[500. + 0 * x, 30. + 0 * x, -1000. + middle, 12. + 0 * x,
                     1000. * (2 - x) - middle * (1 - x), 30. * (2 - x)]
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-3)


@pytest.mark.parametrize("chord", [(2., 0., 0.), (1., 1., 1.), (.3, -1.7, .4), (-1., 2., .1)])
def test_the_cut_at_a_loaded_middle_node_keeps_its_side(chord):
    """Codex review: rounding chose the side behind the node for some directions."""
    chord = np.array(chord)
    model, _last = beam_model(QuadraticBeamElement, 1, (0., 0., 0.), chord)
    u = np.zeros(18)
    u[6:9] = 1e-3 * chord
    points = np.outer([.5 - 1e-6, .5, .5 + 1e-6], chord)
    before, at, behind = model.mesh.elements[1].recover_linear_section_forces(
        model.mesh, u, model.get_material("steel"), points)[:, :3] @ chord
    assert before > 0 > behind
    np.testing.assert_allclose(at, before, rtol=1e-9)


@pytest.mark.parametrize("node,cut,sign", [(1., 1., 1), (1., 1.000000001, -1), (1., .999999999, 1),
                                           (1.00000001, 1.00000001, 1), (1.00000001, 1.00000002, -1), (.99999999, 1., -1)])
@pytest.mark.parametrize("shift", [0., 1e4])
def test_the_cut_side_follows_the_real_place_of_the_middle_node(node, cut, sign, shift):
    """Codex review: a cut a nanometre behind the node, and a middle node a little off the middle."""
    model, _last = beam_model(QuadraticBeamElement, 1, (shift, 0., 0.), (shift + 2., 0., 0.))
    model.mesh.nodes[2].x = shift + node
    u = np.zeros(18)
    u[6] = .002
    force = model.mesh.elements[1].recover_linear_section_forces(
        model.mesh, u, model.get_material("steel"), [[shift + cut, 0., 0.]])[0, 0]
    np.testing.assert_allclose(force, sign * 560e3, rtol=1e-6)


def test_coordinates_across_the_beam_do_not_move_the_cut():
    """Codex review: a beam 1e9 m away sideways took the wrong side of the middle node."""
    for y in (0., 1e9):
        model, _last = beam_model(QuadraticBeamElement, 1, (0., y, 0.), (2., y, 0.))
        u = np.zeros(18)
        u[6] = .002
        force = model.mesh.elements[1].recover_linear_section_forces(
            model.mesh, u, model.get_material("steel"), [[1.000001, y, 0.]])[0, 0]
        np.testing.assert_allclose(force, -560e3, rtol=1e-6)


@pytest.mark.parametrize("chord,start,past", [
    ((2., 0., 0.), (0., 0., 0.), 5e-9), ((2., 0., 0.), (6e6, 0., 0.), 5e-9), ((2., 0., 0.), (-6e6, 0., 0.), 5e-9),
    ((3., 4., 0.), (0., 0., 0.), 1e-6), ((3., 4., 0.), (8e8, -6e8, 0.), 1e-6), ((3., 4., 0.), (3e6, 4e6, 5e6), 1e-6)])
def test_moving_the_whole_beam_does_not_move_the_cut(chord, start, past):
    """Codex review: a tolerance that grew with the coordinates took the wrong side."""
    chord, start = np.array(chord), np.array(start)
    axis = chord / np.linalg.norm(chord)
    model, _last = beam_model(QuadraticBeamElement, 1, start, start + chord)
    node = model.mesh.nodes[2]
    place = np.array([node.x, node.y, node.z])
    u = np.zeros(18)
    u[6:9] = .002 * axis
    before, at, behind = model.mesh.elements[1].recover_linear_section_forces(
        model.mesh, u, model.get_material("steel"), [place - past * axis, place, place + past * axis])[:, :3] @ axis
    np.testing.assert_allclose([before, at, behind], np.array([1., 1., -1.]) * 560e3 * 2. / np.linalg.norm(chord), rtol=1e-6)


def test_every_admitted_middle_node_is_a_place_to_cut():
    """Codex review: a long beam admits a middle node further off its line than 1e-6 m."""
    model, _last = beam_model(QuadraticBeamElement, 1, (0., 0., 0.), (200., 0., 0.))
    model.mesh.nodes[2].y = 1.5e-6
    u = np.zeros(18)
    u[6] = .002
    force = model.mesh.elements[1].recover_linear_section_forces(
        model.mesh, u, model.get_material("steel"), [[100., 1.5e-6, 0.]])[0, 0]
    np.testing.assert_allclose(force, 5600., rtol=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_the_equivalent_stress_never_drops_below_the_middle(seed):
    """Codex review: another order of the additions lost the last bit."""
    model, element, material, u = single(BeamElement, seed)
    turn = element._beam_frame_and_transform(element.get_node_coordinates(model.mesh))[1]
    local = turn @ u
    local[[1, 2, 7, 8]] = 0.
    local[10:12] = -local[4:6]       # the same bending all along the beam
    record = element.compute_stresses(model.mesh, turn.T @ local, material)
    sigma = abs(record["axial_stress"]) + abs(record["bending_stress_y"]) + abs(record["bending_stress_z"])
    shear = record["shear_stress_y"]**2 + record["shear_stress_z"]**2 + record["torsional_stress"]**2
    assert record["von_mises"] >= np.sqrt(sigma**2 + 3.0 * shear)


def test_no_last_bit_is_lost_with_uniform_bending():
    model = FEModel("unit")
    model.add_material("unit", 1., 0., density=1.)
    model.add_node(1, 0., 0., 0.)
    model.add_node(2, 1., 0., 0.)
    element = BeamElement(1, [1, 2], "unit", dict.fromkeys(("area", "Iy", "Iz", "J", "c_y", "c_z"), 1.))
    model.add_element(1, element)
    u = np.zeros(12)
    u[6], u[4], u[5], u[10], u[11] = 2.**-10, -5 * 2.**-66, -5 * 2.**-66, 5 * 2.**-66, 5 * 2.**-66
    record = element.compute_stresses(model.mesh, u, model.get_material("unit"))
    assert record["von_mises"] == float.fromhex("0x1.0000000000002p-10")


def test_the_member_lines_and_the_result_type_carry_the_end_stresses():
    from anyfesolver.results import StressResult
    from anyfesolver.runtime import _visualization_member_lines

    values = dict(zip(ENDS, (1., -2., 3., -4.)))
    assert {name: getattr(StressResult(1, "beam", **values), name) for name in ENDS} == values
    assert values.items() <= StressResult(1, "beam", **values).to_dict().items()
    model, _last = beam_model(BeamElement, 1)
    for shown in (values, {}):   # a yielding beam has no end values: say nothing rather than 0
        line, = _visualization_member_lines({"beams": [{"id": 1, "node_ids": [1, 2]}]}, model, np.zeros(12), {1: dict(values if shown else {"axial_stress": 1.})})
        assert {name: line[name] for name in ENDS if name in line} == shown

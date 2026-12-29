"""The beam equivalent stress governs over the section: the axial stress and the two
extreme bending stresses add up in one of the corners whatever their signs are."""
import itertools

import numpy as np
import pytest

from anyfesolver import (BeamElement, FEModel, FixedSupport, LoadCase, PatternCase, RecoveryConfig,
                         export_recovery_capsule, prepare_static_response_evaluator, solve_linear)
from anyfesolver.assembly import compute_stresses
from anyfesolver.elements import QuadraticBeamElement, create_shell_element
from anyfesolver.exact_beam_batch import exact_beam_batch_status
from anyfesolver.fe_core import Material
from anyfesolver_results import derive_field, validate_capsule

E = 210e9
B, H = .01, .1
SECTION = {"area": B * H, "Iy": B * H**3 / 12, "Iz": H * B**3 / 12, "J": 4 * H * B**3 / 12, "c_y": B / 2, "c_z": H / 2}
SIGNS = list(itertools.product((20e6, 0., -20e6), (30e6, -30e6), (0., 7e6, -7e6)))
BEAMS = [(BeamElement, (0., 1.)), (QuadraticBeamElement, (0., .5, 1.))]


def recovered(kind, stations, axial, bending_y, bending_z, material=None):
    """Stresses of one straight beam under uniform axial strain and curvature."""
    material = material or Material("steel", E, .3, 7850.)
    model = FEModel("beam")
    model.register_material(material)
    for index, x in enumerate(stations):
        model.add_node(index + 1, x, 0., 0.)
    element = kind(1, list(range(1, len(stations) + 1)), "steel", dict(SECTION))
    model.add_element(1, element)
    x = np.array(stations)
    ky, kz = bending_y / (E * H / 2), bending_z / (E * B / 2)
    u = np.zeros((len(x), 6))
    u[:, 0], u[:, 4], u[:, 5] = axial / E * x, ky * x, kz * x
    u[:, 1], u[:, 2] = kz * x**2 / 2, -ky * x**2 / 2
    turn = element._beam_frame_and_transform(element.get_node_coordinates(model.mesh))[1]
    return element.compute_stresses(model.mesh, turn.T @ u.ravel(), material)


def corners(record):
    """Largest longitudinal stress size over the four corners, each with its own signs,
    at the middle and at the two ends."""
    return max(abs(record["axial_stress"] + a * record["bending_stress_y" + at] + b * record["bending_stress_z" + at])
               for a in (1, -1) for b in (1, -1) for at in ("", "_end1", "_end2"))


@pytest.mark.parametrize("kind,stations", BEAMS)
@pytest.mark.parametrize("axial,bending_y,bending_z", SIGNS)
def test_the_worst_corner_governs(kind, stations, axial, bending_y, bending_z):
    got = recovered(kind, stations, axial, bending_y, bending_z)
    np.testing.assert_allclose(
        [got["axial_stress"], got["bending_stress_y"], got["bending_stress_z"]],
        [axial, bending_y, bending_z], atol=1e-3)
    np.testing.assert_allclose(got["von_mises"], corners(got), rtol=1e-9)
    np.testing.assert_allclose(got["von_mises"], abs(axial) + abs(bending_y) + abs(bending_z), rtol=1e-9)
    assert got["equivalent_stress"] == got["von_mises"]


@pytest.mark.parametrize("kind,stations", BEAMS)
def test_opposite_axial_and_bending_stress_do_not_cancel(kind, stations):
    got = recovered(kind, stations, 20e6, -20e6, 0.)
    np.testing.assert_allclose(got["von_mises"], 40e6, rtol=1e-9)


@pytest.mark.parametrize("kind,stations", BEAMS)
def test_hill_stress_governs_over_the_corners_too(kind, stations):
    from anyfesolver.materials import Hill48Yield

    def material():
        made = Material("steel", E, .3, 7850.)
        made.hill_yield = Hill48Yield(355e6, 300e6, 300e6, 170e6, 170e6, 170e6)
        return made

    same = recovered(kind, stations, 20e6, 30e6, 7e6, material())
    mixed = recovered(kind, stations, 20e6, -30e6, 7e6, material())
    assert same["equivalent_stress_measure"] == "hill48"
    np.testing.assert_allclose(same["equivalent_stress"], 57e6, rtol=1e-9)
    np.testing.assert_allclose(mixed["equivalent_stress"], 57e6, rtol=1e-9)
    np.testing.assert_allclose(mixed["hill_utilization"], 57 / 355, rtol=1e-9)


def chain(count):
    """Cantilever of *count* beams; the moments change sign against the axial force."""
    model = FEModel("chain")
    model.add_material("steel", E, .3, density=7850.)
    for index in range(count + 1):
        model.add_node(index + 1, .5 * index, 0., 0.)
    for index in range(count):
        model.add_element(index + 1, BeamElement(index + 1, [index + 1, index + 2], "steel", dict(SECTION)))
    model.add_boundary_condition(FixedSupport("fixed", [1]))
    load = LoadCase("tip")
    load.add_nodal_load(count + 1, [20e3, 40., -300., 25., 0., 0.])
    load.add_nodal_load(count // 2 + 1, [0., 0., 0., 0., -4000., 30.])
    return model, load


def governing(record):
    shear = record["shear_stress_y"]**2 + record["shear_stress_z"]**2 + record["torsional_stress"]**2
    return np.sqrt(corners(record)**2 + 3 * shear)


def test_the_batched_recovery_governs_over_the_corners():
    model, load = chain(40)
    before = exact_beam_batch_status()["recovery_batches"]
    records = compute_stresses(model, solve_linear(model, load)[0])
    assert exact_beam_batch_status()["recovery_batches"] > before
    signs = {np.sign(r["axial_stress"] * r["bending_stress_y"]) for r in records.values()}
    assert signs == {1., -1.}
    for record in records.values():
        np.testing.assert_allclose(record["von_mises"], governing(record), rtol=1e-12)


def fields(source, name):
    return {key: float(np.asarray(record[name]).reshape(-1)[0]) for key, record in source.items()}


@pytest.mark.parametrize("execution", ["canonical", "certified_library", "certified_vectorized"])
def test_every_prepared_route_governs_over_the_corners(execution):
    model, load = chain(6)
    config = RecoveryConfig(include_stresses=True)
    with prepare_static_response_evaluator(model, {"p": load}, recovery_config=config,
                                           stress_execution=execution) as evaluator:
        case = next(evaluator.iter_batches([PatternCase("a", {"p": -1.5})])).case_results[0]
    records = case["element_stresses"]
    assert len(records) == 6
    for record in records.values():
        np.testing.assert_allclose(np.asarray(record["von_mises"], float).reshape(-1), governing(record), rtol=1e-9)


def export(cases):
    model, load = chain(6)
    config = RecoveryConfig(include_stresses=True)
    with prepare_static_response_evaluator(model, {"p": load}, recovery_config=config,
                                           stress_execution="certified_library") as evaluator:
        reference = [case for batch in evaluator.iter_batches(list(cases)) for case in batch.case_results]
        return reference, export_recovery_capsule(evaluator, cases, model_identity="m", mesh_identity="s")


def test_saved_results_carry_the_beam_values_and_never_the_former_formula():
    """A reader rebuilds ``beam_von_mises`` with the signed sum, so a new file must not ask for it."""
    cases = [PatternCase("a", {"p": 1.}), PatternCase("b", {"p": -2.5})]
    reference, capsule = export(cases)
    validate_capsule(capsule)
    availability = {item["key"]: item["availability"] for item in capsule["descriptors"]}
    for name in ("von_mises", "equivalent_stress"):
        assert name not in capsule["derived"] and availability[name] == "stored"
        stored = capsule["stored"][name]
        assert list(stored["case_indices"]) == [0, 1]
        for row, case in zip(stored["values"], reference):
            expected = fields(case["element_stresses"], name)
            np.testing.assert_array_equal(row, [expected[int(key)] for key in capsule["associations"][name]])


@pytest.mark.parametrize("execution", ["canonical", "certified_library", "certified_vectorized"])
@pytest.mark.parametrize("components", [None, ["von_mises", "equivalent_stress"]])
def test_the_case_with_opposite_signs_governs_for_a_three_node_beam(execution, components):
    """Codex review: 20 MPa axial with -20 MPa bending is worse than 25 MPa axial alone."""
    model = FEModel("quadratic")
    model.add_material("steel", E, .3, density=7850.)
    for index in range(3):
        model.add_node(index + 1, .5 * index, 0., 0.)
    model.add_element(1, QuadraticBeamElement(1, [1, 2, 3], "steel", dict(SECTION)))
    model.add_boundary_condition(FixedSupport("fixed", [1]))
    pull, bend = LoadCase("pull"), LoadCase("bend")
    pull.add_nodal_load(3, [20e6 * SECTION["area"], 0., 0., 0., 0., 0.])
    bend.add_nodal_load(3, [0., 0., 0., 0., 20e6 * SECTION["Iy"] / SECTION["c_z"], 0.])
    config = RecoveryConfig(include_stresses=True, include_reactions=False, components=components)
    cases = [PatternCase("opposite", {"pull": 1., "bend": -1.}), PatternCase("axial", {"pull": 1.25})]
    with prepare_static_response_evaluator(model, {"pull": pull, "bend": bend}, recovery_config=config,
                                           envelope_recovery_config=config, stress_execution=execution) as evaluator:
        capsules = [export_recovery_capsule(evaluator, cases, model_identity="m", mesh_identity="s",
                                            replay_version=version) for version in (1, 2)]
        extrema = {item.component: item.maximum for item in evaluator.envelope_result().extrema}
    for name in ("von_mises", "equivalent_stress"):
        np.testing.assert_allclose(np.ravel(extrema[name].values), 40e6, rtol=1e-6)
        assert set(np.ravel(extrema[name].input_indices)) <= {0, 2}  # the two exports repeat the cases
        for capsule in capsules:
            stored = capsule["stored"][name]
            assert list(stored["case_indices"]) == [0, 1]
            np.testing.assert_allclose(np.ravel(stored["values"]), [40e6, 25e6], rtol=1e-6)


def test_a_model_with_shells_and_beams_can_be_saved():
    """The two von Mises variants used to get the same name, which the capsule refuses."""
    model = FEModel("mixed")
    model.add_material("steel", E, .3, density=7850.)
    for index, (x, y) in enumerate(((0., 0.), (1., 0.), (1., 1.), (0., 1.))):
        model.add_node(index + 1, x, y, 0.)
    model.add_element(1, create_shell_element(1, [1, 2, 3, 4], "steel", thickness=.01))
    model.add_element(2, BeamElement(2, [4, 3], "steel", dict(SECTION)))
    model.add_boundary_condition(FixedSupport("fixed", [1, 4]))
    load = LoadCase("corner")
    load.add_nodal_load(3, [20e3, 40., 300., 25., 0., 0.])
    with prepare_static_response_evaluator(model, {"p": load}, recovery_config=RecoveryConfig(include_stresses=True),
                                           stress_execution="certified_library") as evaluator:
        cases = [PatternCase("a", {"p": 1.})]
        case = next(evaluator.iter_batches(list(cases))).case_results[0]
        capsule = export_recovery_capsule(evaluator, cases, model_identity="m", mesh_identity="s")
    validate_capsule(capsule)
    assert capsule["derived"]["von_mises:shell"]["operation"] == "shell_von_mises"
    np.testing.assert_array_equal(capsule["stored"]["von_mises:beam"]["values"][0],
                                  np.ravel(case["element_stresses"][2]["von_mises"]))


def test_files_saved_before_keep_their_values():
    """The operation that older files name still gives the value they were saved with."""
    names = ("axial_stress", "bending_stress_y", "bending_stress_z", "shear_stress_y", "shear_stress_z", "torsional_stress")
    values = dict(zip(names, (np.array([20., 20.]), np.array([-20., 20.]), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2))))
    specification = {"operation": "beam_von_mises", "inputs": {name: name for name in names}}
    np.testing.assert_array_equal(derive_field(specification, values), [0., 40.])

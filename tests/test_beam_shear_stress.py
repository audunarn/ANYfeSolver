"""The shear stress of a beam belongs to the shear force the element carries."""
import numpy as np
import pytest

from anyfesolver import BeamElement, FixedSupport, LoadCase, solve_linear
from anyfesolver.assembly import compute_stresses
from anyfesolver.elements import QuadraticBeamElement
from test_beam_end_stress import B, E, ENDS, H, KINDS, SECTION, WY, beam_model, line_load, single

SHEAR = ("shear_stress_y", "shear_stress_z")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("length", [.05, .5, 2., 20.])
@pytest.mark.parametrize("count", [1, 3])
def test_a_tip_load_gives_force_over_area(kind, length, count):
    """One 2-node element of a 2 m cantilever gave 129 times this."""
    model, last = beam_model(kind, count, end=(length, 0., 0.))
    model.add_boundary_condition(FixedSupport("wall", [1]))
    load = LoadCase("tip")
    load.add_nodal_load(last, [0., 300., -1000., 0., 0., 0.])
    for record in compute_stresses(model, solve_linear(model, load)[0]).values():
        np.testing.assert_allclose([record[name] for name in SHEAR], [300. / B / H, -1000. / B / H], rtol=1e-5)
        sigma = max(abs(record[a]) + abs(record[b]) for a, b in (
            ("bending_stress_y", "bending_stress_z"), ENDS[::2], ENDS[1::2]))
        np.testing.assert_allclose(record["von_mises"], np.hypot(sigma, np.sqrt(3 * 1.09) * 1e6), rtol=1e-5)


@pytest.mark.parametrize("kind,offsets", [(BeamElement, None), (QuadraticBeamElement, None),
                                          (BeamElement, [[0., .03, -.2], [.01, .0, -.25]])])
@pytest.mark.parametrize("factors", [{}, {"shear_factor_y": .4, "shear_factor_z": .9}, {"area": 4e-5}])
@pytest.mark.parametrize("seed", range(3))
def test_the_shear_stress_is_the_element_end_force(kind, offsets, factors, seed):
    model, element, material, u = single(kind, seed, offsets)
    element = kind(1, element.node_ids, "steel", dict(SECTION, orientation=[.2, -.4, 1.], **factors))
    if offsets is not None:
        element.set_linear_nodal_offsets(offsets)
    turn = element._beam_frame_and_transform(element.get_node_coordinates(model.mesh))[1]
    force = np.linalg.solve(turn.T, element.compute_stiffness_matrix(model.mesh, material) @ u)
    record = element.compute_stresses(model.mesh, u, material)
    # The same on both sides of the 2-node beam; the mean of both ends with 3 nodes.
    expected = (force[-6:][1:3] - force[1:3]) / 2 / element._A
    np.testing.assert_allclose([record[name] for name in SHEAR], expected, rtol=1e-7, atol=1e-7 * np.abs(expected).max())
    assert {type(record[name]) for name in SHEAR} == {type(record["axial_stress"])}


def test_a_shear_factor_near_zero_keeps_force_over_area():
    """Codex review: the floor of the shear stiffness parted the stress from the end force."""
    section = dict(SECTION, shear_factor_y=1e-25, shear_factor_z=0.)
    model, _last = beam_model(BeamElement, 1, end=(.005, 0., 0.), section=section)
    element, material = model.mesh.elements[1], model.get_material("steel")
    u = np.zeros(12)
    u[7:9] = 5e-4
    force = element.compute_stiffness_matrix(model.mesh, material) @ u
    record = compute_stresses(model, u)[1]
    assert min(abs(force[7:9])) > 0
    np.testing.assert_allclose([record[name] for name in SHEAR], force[7:9] / B / H, rtol=1e-9)


@pytest.mark.parametrize("batch", [False, True])
def test_a_very_small_section_uses_its_own_area(batch):
    """Codex review: a floor on the area gave a quarter of the stress of a 0.5 micrometre section."""
    side = 5e-7
    section = {"area": side**2, "Iy": side**4 / 12, "Iz": side**4 / 12, "J": side**4 / 7, "c_y": side / 2, "c_z": side / 2}
    count = 20 if batch else 1
    model, _last = beam_model(BeamElement, count, end=(1e-5 * count, 0., 0.), section=section)
    u = np.zeros(6 * (count + 1))
    u[7:9] = 5e-8, -2e-8
    element = model.mesh.elements[1]
    force = element.compute_stiffness_matrix(model.mesh, model.get_material("steel")) @ u[:12]
    record = compute_stresses(model, u)[1]
    np.testing.assert_allclose([record[name] for name in SHEAR], force[7:9] / side**2, rtol=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_uniform_bending_has_no_shear(kind):
    model, last = beam_model(kind, 1)
    model.add_boundary_condition(FixedSupport("wall", [1]))
    load = LoadCase("moment")
    load.add_nodal_load(last, [0., 0., 0., 0., 1000., 50.])
    record = compute_stresses(model, solve_linear(model, load)[0])[1]
    assert max(abs(record[name]) for name in SHEAR) < 1e-6 * 1000. / WY


@pytest.mark.parametrize("kind", KINDS)
def test_a_line_load_gives_the_shear_at_the_middle_of_each_element(kind):
    count, total = 4, -2000.
    model, last = beam_model(kind, count)
    model.add_boundary_condition(FixedSupport("walls", [1, last]))
    records = compute_stresses(model, solve_linear(model, line_load(model, count, kind, total))[0])
    hand = [total * (.5 - (index + .5) / count) / B / H for index in range(count)]
    np.testing.assert_allclose([records[index + 1]["shear_stress_z"] for index in range(count)], hand, rtol=1e-5)


def test_the_elastic_fibre_beam_agrees():
    """The fibre route always used the shear force of the condensed element."""
    from anyfesolver.material_curves import FiberSectionPlasticityConfig, LinearHardeningCurve

    model, element, material, u = single(BeamElement, 3)
    section = dict(SECTION, orientation=[.2, -.4, 1.])
    section["fiber_plasticity"] = FiberSectionPlasticityConfig(material_curve=LinearHardeningCurve(1e15, 1e9))
    fibre = BeamElement(1, element.node_ids, "steel", section)
    turn = element._beam_frame_and_transform(element.get_node_coordinates(model.mesh))[1]
    small = 1e-6 * u
    force = np.linalg.solve(turn.T, fibre.compute_nonlinear_response(model.mesh, material, small)[0])
    record = element.compute_stresses(model.mesh, small, material)
    np.testing.assert_allclose([record[name] for name in SHEAR], force[7:9] / B / H, rtol=1e-3)

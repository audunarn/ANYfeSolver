"""Inertia relief with beam nodes tied to several shell nodes (InterpolatedBeamShellMPCElement)."""
import numpy as np
import pytest

from anyfesolver import (BeamElement, FEModel, InertiaReliefError, InterpolatedBeamShellMPCElement, LoadCase,
                         create_shell_element, solve_inertia_relief)
from anyfesolver.assembly import build_constraint_transformation
from anyfesolver.elements import CoupledBeamShellElement
from anyfesolver.matrix_assembly import assemble_mass_matrix, assemble_stiffness_matrix

_OFFSET = .2


def _stiffened_panel(couple, stations=((0., 0.), (2., 0.))):
    """One Q4 panel with an offset beam; ``couple(eid, beam_node, station)`` makes each end coupling."""
    model = FEModel("interpolated-relief")
    model.add_material("steel", 1.e7, .3, density=5.)
    for i, xyz in enumerate(((0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (0., 1., 0.)), 1):
        model.add_node(i, *xyz)
    model.add_element(1, create_shell_element(1, [1, 2, 3, 4], "steel", thickness=.05))
    for i, (x, y) in enumerate(stations, 5):
        model.add_node(i, x, y, _OFFSET)
    model.add_element(2, BeamElement(2, [5, 6], "steel",
        {"area": .03, "Iy": .0001, "Iz": .0002, "J": .0001, "consistent_mass": True}))
    for i in range(2):
        model.add_element(3+i, couple(3+i, 5+i, i))
    load = LoadCase("beam-end force")
    load.add_nodal_load(6, forces=[1., 2., 3.], moments=[.2, .1, .3])
    return model, load


def _interpolated(masters, weights, offset=(0., 0., _OFFSET)):
    return lambda eid, node, i: InterpolatedBeamShellMPCElement(
        eid, beam_node_id=node, shell_node_ids=list(masters[i]), shape_weights=np.array(weights),
        eccentricity=np.array(offset, dtype=float), material_name="steel")


def test_one_master_interpolation_equals_the_direct_coupling_exactly():
    direct = solve_inertia_relief(*_stiffened_panel(
        lambda eid, node, i: CoupledBeamShellElement(eid, node, i+1, "steel")))
    model, load = _stiffened_panel(_interpolated(((1,), (2,)), (1.,)))
    made = solve_inertia_relief(model, load)
    assert direct.converged and made.converged, made.to_dict()
    np.testing.assert_array_equal(made.displacements, direct.displacements)
    np.testing.assert_array_equal(made.rigid_acceleration, direct.rigid_acceleration)


def test_two_master_interpolation_matches_an_independent_dense_solution():
    # Beam across the panel at x = .6: each end sits between two corner nodes.
    model, load = _stiffened_panel(_interpolated(((1, 2), (4, 3)), (.7, .3)), stations=((.6, 0.), (.6, 1.)))
    made = solve_inertia_relief(model, load)
    assert made.converged, made.to_dict()
    K, _ = assemble_stiffness_matrix(model)
    M, _ = assemble_mass_matrix(model)
    R = np.zeros((K.shape[0], 6))
    for node in model.mesh.nodes.values():
        R[np.ix_(node.dofs[:3], range(3))] = np.eye(3)
        R[np.ix_(node.dofs[3:], range(3, 6))] = np.eye(3)
        for j in range(3):
            R[node.dofs[:3], 3+j] = np.cross(np.eye(3)[j], node.coords())
    a = np.linalg.solve(R.T @ (M @ R), R.T @ made.applied_loads)
    effective = made.applied_loads-M @ (R @ a)
    Kr, Fr, T, _, free, _ = build_constraint_transformation(K, effective, model)
    Q, _ = np.linalg.qr(R[free, :])
    kkt = np.block([[Kr.toarray(), Q], [Q.T, np.zeros((6, 6))]])
    q = np.linalg.solve(kkt, np.r_[Fr, np.zeros(6)])[:len(free)]
    np.testing.assert_allclose(made.displacements, T @ q, rtol=1e-8, atol=1e-11)
    assert made.recover().reactions == {}


@pytest.mark.parametrize("offset", [(0., 0., _OFFSET+1e-3), (.1, 0., _OFFSET)])
def test_offset_that_disagrees_with_the_geometry_is_refused(offset):
    # A wrong stored offset ties the beam rigidly at another point: rigid rotation would strain the body.
    model, load = _stiffened_panel(_interpolated(((1, 2), (4, 3)), (.7, .3), offset),
                                   stations=((.6, 0.), (.6, 1.)))
    try:
        made = solve_inertia_relief(model, load)
    except InertiaReliefError as error:
        assert error.code == "incompatible_constraints"
    else:
        assert not made.converged and made.displacements is None

"""Reactions of models with rotated supports, and the node selection of support totals."""
import numpy as np
import pytest

from anyfesolver import (BeamElement, BoundaryCondition, FEModel, FixedSupport, LoadCase, RecoveryConfig, StaticCase,
                         create_shell_element, iter_linear_batches, prepare_static_evaluator, solve_inertia_relief,
                         solve_linear)
from anyfesolver.assembly import (_total_support_reactions, assemble_system, compute_constraint_force_diagnostics,
                                  compute_reactions)
from anyfesolver.elements import CoupledBeamShellElement

_BEAM = {"area": .01, "Iy": 1.e-5, "Iz": 2.e-5, "J": 1.e-5}


def _rotation(degrees, axis=(0., 0., 1.)):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    angle, cross = np.radians(degrees), np.cross(np.eye(3), axis)
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def _pivots(axes):
    """Distinct, well-conditioned pivots for the rows, as ANYfem picks them."""
    left, chosen = {0, 1, 2}, []
    for row in axes:
        chosen.append(max(left, key=lambda k: abs(row[k])))
        left.remove(chosen[-1])
    return chosen


def _hold(model, node, axes, components=(0, 1, 2), offset=0, values=(0., 0., 0.)):
    dofs = model.mesh.nodes[node].dofs
    rows = np.asarray(axes)[list(components)]
    for row, component, pivot in zip(rows, components, _pivots(rows)):
        model.add_constraint_equation(
            terms=tuple((int(dofs[offset + k]), float(row[k])) for k in range(3) if abs(row[k]) > 1.e-13),
            rhs=float(values[component]), dependent_dof=int(dofs[offset + pivot]), source_id=f"hold:{node}:{component}")


def _cantilever():
    model = FEModel("cantilever")
    model.add_material("steel", 2.1e11, .3, density=7850.)
    for i in range(3):
        model.add_node(i+1, float(i), 0., 0.)
    for i in (1, 2):
        model.add_element(i, BeamElement(i, [i, i+1], "steel", dict(_BEAM)))
    load = LoadCase("tip")
    load.add_nodal_load(2, forces=[5., 30., -7.], moments=[1., 2., 3.])
    load.add_nodal_load(3, forces=[10., -100., 40.], moments=[4., -5., 6.])
    return model, load


def _panel():
    model = FEModel("panel")
    model.add_material("steel", 1.e7, .3, density=5.)
    for i, xyz in enumerate(((0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (0., 1., 0.)), 1):
        model.add_node(i, *xyz)
    model.add_element(1, create_shell_element(1, [1, 2, 3, 4], "steel", thickness=.05))
    for i, x in ((5, 0.), (6, 2.)):
        model.add_node(i, x, 0., .2)
    model.add_element(2, BeamElement(2, [5, 6], "steel", {"area": .03, "Iy": 1.e-4, "Iz": 2.e-4, "J": 1.e-4}))
    for i in range(2):
        model.add_element(3+i, CoupledBeamShellElement(3+i, 5+i, i+1, "steel"))
    load = LoadCase("beam ends")
    load.add_nodal_load(5, forces=[1., -4., 2.], moments=[.1, .2, .3])
    load.add_nodal_load(6, forces=[1., 2., 3.], moments=[.4, .5, .6])
    return model, load


def _resultant(model, forces, about):
    total = np.zeros(6)
    for node, value in forces.items():
        total[:3] += value[:3]
        total[3:] += value[3:] + np.cross(model.mesh.nodes[node].coords() - np.asarray(about), value[:3])
    return total


def _applied(model, load):
    vector = load.get_load_vector(model.mesh, model.mesh.dof_manager, model.get_material)
    return {i: vector[node.dofs] for i, node in model.mesh.nodes.items()}


def _assert_balanced(model, load, totals):
    for about in ((0., 0., 0.), (3., -2., 5.)):
        applied = _resultant(model, _applied(model, load), about)
        np.testing.assert_allclose(_resultant(model, totals, about), -applied, rtol=0, atol=1.e-7 * np.abs(applied).max())


def _solve(model, load):
    displacements, info = solve_linear(model, load)
    assert info["convergence_info"]["status"] == "converged"
    return displacements, compute_constraint_force_diagnostics(model, displacements, load)


def _clamp(model):
    model.add_boundary_condition(FixedSupport("root", [1]))


def _rotated_clamp(axes, values=(0., 0., 0.)):
    def apply(model):
        _hold(model, 1, axes, values=values)
        _hold(model, 1, axes, offset=3)
    return apply


def _clamp_and_roller(axes, components, values=(1.e-5, 2.e-5, 3.e-5)):
    def apply(model):
        _clamp(model)
        _hold(model, 3, axes, components, values=values)
    return apply


def _same_pivot(model):
    # Both in-plane rows name the same dependent DOF; the audit picks another for the second.
    dofs, c = model.mesh.nodes[1].dofs, np.sqrt(.5)
    model.add_constraint_equation(terms=((int(dofs[0]), c), (int(dofs[1]), c)), dependent_dof=int(dofs[0]))
    model.add_constraint_equation(terms=((int(dofs[0]), -c), (int(dofs[1]), c)), dependent_dof=int(dofs[0]))
    for k in range(2, 6):
        model.add_constraint_equation(terms=((int(dofs[k]), 1.),), dependent_dof=int(dofs[k]))


def _split_clamp(model):
    # Fixed in global z and rotation, held by rotated rows in the plane.
    model.add_boundary_condition(BoundaryCondition("part", [1], {"uz": 0., "rx": 0., "ry": 0., "rz": 0.}))
    _hold(model, 1, _rotation(33.), (0, 1))


_SKEW = _rotation(47., (1., 2., -.5))
SUPPORTS = {
    "global": _clamp, "rotated 30": _rotated_clamp(_rotation(30.)), "rotated 45": _rotated_clamp(_rotation(45.)),
    "rotated 90": _rotated_clamp(_rotation(90.)), "skew": _rotated_clamp(_SKEW),
    "skew, prescribed": _rotated_clamp(_SKEW, (1.e-4, -2.e-4, 3.e-4)),
    "roller 45": _clamp_and_roller(_rotation(45.), (0,)), "roller skew": _clamp_and_roller(_SKEW, (1,)),
    "two skew rows": _clamp_and_roller(_SKEW, (0, 2)), "same pivot": _same_pivot, "split clamp": _split_clamp,
}


def _connected(model):
    _clamp(model)
    for local in range(3):
        _equation(model, (3, local, 1.), (2, local, -1.))


def _equation(model, *terms):
    terms = tuple((int(model.mesh.nodes[node].dofs[local]), value) for node, local, value in terms)
    model.add_constraint_equation(terms=terms, dependent_dof=terms[0][0])


SUPPORTS["connected"] = _connected


@pytest.mark.parametrize("name", sorted(SUPPORTS))
def test_reactions_are_the_residuals_at_fixed_and_dependent_dofs(name):
    """Broken by the support totals: a rotated clamp made ``compute_reactions`` raise."""
    model, load = _cantilever()
    SUPPORTS[name](model)
    displacements = _solve(model, load)[0]
    residual = assemble_system(model)[0] @ displacements - load.get_load_vector(
        model.mesh, model.mesh.dof_manager, model.get_material)
    expected = np.zeros_like(residual)
    fixed = [dof for bc in model.boundary_conditions for dof, _value in bc.get_constrained_dofs(model.mesh.dof_manager)]
    for dof in [*fixed, *(equation.dependent_dof for equation in model.constraint_equations)]:
        expected[dof] += residual[dof]
    made = np.zeros_like(expected)
    for node, value in compute_reactions(model, displacements, load).items():
        made[model.mesh.nodes[node].dofs] = value
    np.testing.assert_allclose(made, expected, rtol=0, atol=1.e-9*np.abs(expected).max())


@pytest.mark.parametrize("nodes", [None, [1], [2, 3]])
@pytest.mark.parametrize("name", sorted(SUPPORTS))
def test_support_totals_are_given_only_without_equations(name, nodes):
    """Before, a rotated roller's force was silently missing from the totals."""
    model, load = _cantilever()
    SUPPORTS[name](model)
    displacements, made = _solve(model, load)
    recovery = RecoveryConfig(node_ids=nodes, include_stresses=False, include_reactions=True)
    batch = next(iter_linear_batches(model, [StaticCase("a", load)], recovery_config=recovery)).case_results[0]
    batch = batch["constraint_forces"]
    for forces in (made, batch):
        if name == "global":
            assert "total_support_reactions_unavailable" not in forces
        else:
            assert forces["total_support_reactions"] == {}
            assert "affine constraint equation" in forces["total_support_reactions_unavailable"]
    if name == "global":
        _assert_balanced(model, load, made["total_support_reactions"])


@pytest.mark.parametrize("nodes", [None, [1], [1, 4], [2], [5], []])
def test_batch_support_totals_follow_the_node_selection(nodes):
    model, load = _panel()
    model.add_boundary_condition(FixedSupport("edge", [1, 4]))
    whole = _solve(model, load)[1]["total_support_reactions"]
    _assert_balanced(model, load, whole)
    recovery = RecoveryConfig(node_ids=nodes, include_stresses=False, include_reactions=True)
    item = next(iter_linear_batches(model, [StaticCase("a", load)], recovery_config=recovery)).case_results[0]
    chosen = set(model.mesh.nodes) if nodes is None else set(nodes)
    assert set(item["reaction_node_ids"]) == chosen
    made = item["constraint_forces"]["total_support_reactions"]
    assert sorted(made) == sorted(set(whole) & chosen)
    for node in made:
        np.testing.assert_allclose(made[node], whole[node], rtol=0, atol=1.e-7)
    for bucket in ("support_reactions", "mpc_slave_forces", "mpc_master_equivalent_forces"):
        assert set(item["constraint_forces"][bucket]) <= chosen


@pytest.mark.parametrize("name", ["global", "rotated 30", "roller 45"])
def test_prepared_recovery_does_not_report_support_totals(name):
    model, load = _cantilever()
    if name == "roller 45":
        _clamp_and_roller(_rotation(45.), (0,), (0., 0., 0.))(model)
    else:
        SUPPORTS[name](model)
    recovery = RecoveryConfig(include_stresses=False, include_reactions=True)
    with prepare_static_evaluator(model, recovery_config=recovery) as owner:
        forces = next(owner.iter_batches([StaticCase("a", load)])).case_results[0]["constraint_forces"]
    assert forces["support_reactions"] or forces["mpc_slave_forces"]
    assert "total_support_reactions" not in forces


def test_inertia_relief_of_a_tied_model_says_that_totals_are_unavailable():
    model, load = _cantilever()
    for local in range(6):  # node 4 lies on node 2
        if not local:
            model.add_node(4, 1., 0., 0.)
        _equation(model, (4, local, 1.), (2, local, -1.))
    made = solve_inertia_relief(model, load)
    assert made.converged
    forces = compute_constraint_force_diagnostics(model, made.displacements, load)
    for item in (forces, made.constraint_forces):
        assert item["total_support_reactions"] == {} and "affine" in item["total_support_reactions_unavailable"]


def test_a_cycle_of_couplings_gives_a_reason_and_no_error():
    model, _load = _cantilever()
    cycle = [{"slave": 0, "kind": "mpc", "masters": {1: 1.}}, {"slave": 1, "kind": "mpc", "masters": {0: 1.}}]
    totals, reason = _total_support_reactions(model, np.ones(18), [5], cycle)
    assert totals == {} and "cycle" in reason

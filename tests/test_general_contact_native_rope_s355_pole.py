"""Geometry and one-way global beam recovery; no shell qualification."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scipy.integrate import quad
from anyfesolver._ge_beam3_operator_validation_scope import operator_validation_scope

spec=importlib.util.spec_from_file_location('pole_case',Path(__file__).parents[1]/'examples/general_contact_native_rope_s355_pole.py')
case=importlib.util.module_from_spec(spec);spec.loader.exec_module(case)


def test_u_reference_native_admission_and_zero_load():
    points,frames=case.reference_geometry()
    assert points.shape==(49,3)
    np.testing.assert_allclose(points[[0,12,36,48]],[[1.,.255,4.5],[0.,.255,4.5],[0.,-.255,4.5],[1.,-.255,4.5]],atol=1e-15)
    np.testing.assert_allclose(frames@frames.transpose(0,2,1),np.tile(np.eye(3),(49,1,1)),atol=1e-15)
    assert np.min(points[:,0])==pytest.approx(-.255)
    with operator_validation_scope():
        owner=case.analysis(targets=(1e-7,))
        assert len(owner.contacts)==24 and all(k.cylinder_radius==.25 and k.radius==.005 for k in owner.contacts)
        assert owner.gap_tolerance==1e-5 and owner.equilibrium_tolerance==1e-7
        state=owner.initial.mechanical
        _,_,metrics,_,contacts=owner._assemble(state,0.,owner.initial.histories,owner.contacts)
        assert max(metrics)<1e-7
        assert min(w.minimum_gap_m for w in contacts)>-1e-9
        assert sum(w.potential_j for w in contacts)<1e-15


def test_annular_cantilever_ideal_force_and_signed_stress():
    r=case.pole_response([2000.,0.,0.],[0.,9000.,0.],heights=[0.,4.5,5.])
    assert r['area_m2']==pytest.approx(.01539380400259,rel=1e-12)
    assert r['second_moment_m4']==pytest.approx(.00046219896518,rel=1e-11)
    assert r['polar_moment_m4']==pytest.approx(2*r['second_moment_m4'])
    np.testing.assert_allclose(r['applied_couple_at_contact_height_nm'],0.)
    np.testing.assert_allclose(r['base_reaction_force_n'],[-2000.,0.,0.])
    np.testing.assert_allclose(r['base_reaction_moment_nm'],[0.,-9000.,0.])
    assert r['centerline_displacement_m'][1][0]==pytest.approx(.000625890,rel=1e-6)
    assert r['centerline_displacement_m'][2][0]==pytest.approx(.000730205,rel=1e-6)
    sigma=np.array(r['surface_axial_stress_pa'])
    assert sigma[0,0]==pytest.approx(-4.8680334e6,rel=1e-7)
    assert sigma[0,36]==pytest.approx(4.8680334e6,rel=1e-7)
    assert np.max(np.abs(sigma[2]))==0.


def test_wrench_origin_shift_and_independent_virtual_work():
    force=np.array([310.,-220.,80.]);couple=np.array([120.,-70.,35.])
    moment=couple+np.cross([0.,0.,4.5],force)
    r=case.pole_response(force,moment,heights=[0.,2.,4.5,5.])
    np.testing.assert_allclose(r['applied_couple_at_contact_height_nm'],couple)
    np.testing.assert_allclose(np.array(r['base_reaction_moment_nm'])+moment,0.,atol=1e-12)
    EI=r['E_pa']*r['second_moment_m4']
    # Unit-load virtual work at height5, integrated independently over pole.
    ux=quad(lambda z:(force[0]*(4.5-z)+couple[1])*(5-z)/EI,0.,4.5)[0]
    uy=quad(lambda z:(force[1]*(4.5-z)-couple[0])*(5-z)/EI,0.,4.5)[0]
    np.testing.assert_allclose(r['centerline_displacement_m'][-1][:2],[ux,uy],rtol=1e-14)
    assert r['rotation_rad'][-1][2]==pytest.approx(35*4.5/((210e9/2.6)*r['polar_moment_m4']))
    assert r['centerline_displacement_m'][-1][2]==pytest.approx(80*4.5/(210e9*r['area_m2']))
    # Signed field, not independently maximized/non-colocated stress components.
    sigma=np.array(r['surface_axial_stress_pa'])[0]
    assert sigma[0]==pytest.approx(force[2]/r['area_m2']-moment[1]*.25/r['second_moment_m4'])
    assert sigma[18]==pytest.approx(force[2]/r['area_m2']+moment[0]*.25/r['second_moment_m4'])


def test_pole_wrench_and_height_refusals():
    with pytest.raises(ValueError):case.pole_response([float('nan'),0.,0.],[0.,0.,0.])
    with pytest.raises(ValueError):case.pole_response([0.,0.,0.],[0.,0.,0.],heights=[5.1])


def test_rope_slides_around_the_cylinder_to_equilibrium():
    """Coarse form of the 1 kN case: 8 elements, 250 N, about 80 mm of sliding."""
    with operator_validation_scope():
        owner=case.analysis(8,targets=(.25,));run=owner.solve()
    assert run.status=='completed',run.failure
    report=case.report(owner,run);force=np.array(report['contact_force_on_rope_n'])
    assert report['accepted_gap_lower_m']>=-1e-5
    balance=report['equilibrium_balance']
    np.testing.assert_allclose([balance['force_balance_n'],balance['moment_balance_nm']],0.,atol=1e-6)
    # An ideal frictionless rope presses with twice its tension, and stretches T*L/EA.
    tip=run.accepted.mechanical.positions[-1,0]-1.
    ideal=250./(1e8*np.pi*.005**2)*(2.+np.pi*.255)
    assert force[0]==pytest.approx(-500.,rel=.1) and tip==pytest.approx(ideal,rel=.15)
    print(force,tip,ideal)


def test_soft_contact_cannot_meet_the_penetration_limit():
    """Cause of the first design's failure: at 1e9 N/m2 the equilibrium itself is too deep."""
    with operator_validation_scope():
        owner=case.analysis(8,targets=(.25,),line_stiffness=1e9,stages=case.ContactStages((1.,)))
        run=owner.solve()
    assert run.status=='failed' and 'exceeds the accepted limit' in run.failure
    assert run.accepted.completed_targets==0

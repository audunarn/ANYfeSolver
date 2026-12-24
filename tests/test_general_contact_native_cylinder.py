"""Bounded development evidence; not rope engineering qualification."""
import numpy as np
import pytest
from anyfesolver._ge_beam3_p5.algebra import rotation
from anyfesolver._ge_beam3_generalized_static_boundary import spatial_jacobian
from anyfesolver._ge_beam3_centered_reference import CenteredCurvedBeam3ReferenceGeometry
from anyfesolver._ge_beam3_native_definition import NativeBeamDefinition
from anyfesolver._ge_beam3_native_generalized_loading import DistributedPattern
from anyfesolver._ge_beam3_native_line_loading import LinePattern
from anyfesolver._ge_beam3_retained_nodal_loading import NodalDeadForces,Program
from anyfesolver.general_contact.native_retained_cylinder import NativeRetainedCylinder
from anyfesolver.general_contact.native_retained_cylinder_static import NativeCylinderAnalysis,AdaptiveCylinderControls
from anyfesolver.control import CancellationToken
from test_ge_beam3_native_generalized_modal import make


def kernel(reference=None):
    if reference is None:
        reference=CenteredCurvedBeam3ReferenceGeometry(np.array([[.6,0.,0.],[.6,0.,1.],[.6,0.,2.]]),
            np.tile(np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]]),(3,1,1)))
    return NativeRetainedCylinder(1,reference,rope_radius_m=.05,cylinder_radius_m=.5,
        line_stiffness_n_per_m2=100.,tolerances=(1e-11,1e-10,1e-8))


def test_exact_constant_overlap_and_unilateral():
    k=kernel(); x=k.reference.coordinates.copy(); x[:,0]=.54
    r=k.evaluate(x,np.zeros_like(x),np.tile(np.eye(3),(2,1,1)))
    assert r.potential_j==pytest.approx(.01,abs=1e-12)
    np.testing.assert_allclose(r.beam_force_n,[2.,0.,0.],atol=1e-12)
    assert r.beam_moment_nm[2]==pytest.approx(0.)
    assert r.minimum_gap_m<=-.01 and r.minimum_gap_m>-.010000001
    x[:,0]=.6
    r=k.evaluate(x,np.zeros_like(x),np.tile(np.eye(3),(2,1,1)))
    assert r.potential_j==0 and not np.any(r.residual)


def test_curved_kernel_energy_force_and_spatial_tangent():
    model,_,_=make(True,clamped=True)
    k=kernel(model.mesh.elements[1].operator.reference)
    x=k.reference.coordinates.copy(); x[:,0]*=.01; x[:,1]*=.01; x[:,0]+=.51
    low=np.zeros_like(x); rotations=np.tile(np.eye(3),(2,1,1))
    r=k.evaluate(x,low,rotations)
    d=np.sin(np.arange(42)+.3)*.02; d[24:]=0
    def perturb(h):
        y=x.copy(); q=rotations.copy()
        for n in range(3): y[n]+=h*d[6*n:6*n+3]
        for cell in (0,1): q[cell]=rotation(h*d[18+3*cell:21+3*cell])@q[cell]
        return k.evaluate(y,low,q)
    h=1e-5; p,m=perturb(h),perturb(-h)
    assert (p.potential_j-m.potential_j)/(2*h)==pytest.approx(r.residual@d,rel=1e-6,abs=1e-8)
    observed=(p.residual-m.residual)/(2*h)
    predicted=spatial_jacobian(r.residual,r.tangent)@d
    assert np.linalg.norm(observed-predicted)<1e-5*max(1.,np.linalg.norm(predicted))


def test_predictive_contact_is_psd_affine_step_aid_only():
    k=kernel(); current=k.reference.coordinates.copy(); predicted=current.copy();predicted[:,0]=.54
    low=np.zeros_like(current); rotations=np.tile(np.eye(3),(2,1,1))
    before=k.evaluate(current,low,rotations)
    p,offset,length,stations=k.predictive_linearization(current,low,rotations,predicted,low,rotations)
    after=k.evaluate(current,low,rotations)
    assert length==pytest.approx(2.)
    assert np.linalg.norm(p-p.T)<1e-12 and np.linalg.eigvalsh(p).min()>-1e-10
    translation=np.zeros(42);translation[[0,6,12]]=1.
    assert translation@p@translation==pytest.approx(200.)
    assert translation@offset==pytest.approx(10.)
    assert before.potential_j==after.potential_j==0.
    np.testing.assert_array_equal(before.residual,after.residual)
    np.testing.assert_array_equal(before.tangent,after.tangent)


def test_exact_touching_has_no_double_counted_predictive_stiffness():
    k=kernel();current=k.reference.coordinates.copy();current[:,0]=.55
    predicted=current.copy();predicted[:,0]=.54
    low=np.zeros_like(current);rotations=np.tile(np.eye(3),(2,1,1))
    physical=k.evaluate(current,low,rotations)
    p,offset,length,stations=k.predictive_linearization(current,low,rotations,predicted,low,rotations)
    assert np.linalg.norm(physical.tangent)>0.
    assert not np.any(p) and not np.any(offset) and length==0. and not stations


def owner(*,iterations=24,targets=(1.,),macros=2,active=False,
          clearance=0.,load=.001,penalty=10000.,predictive=False,adaptive=None,replacement=False,curved=False,
          newton_first=False,backtracks=8,lookahead=False,geometric=False,energy=False):
    model,_,inertias=make(curved,macros,clamped=True)
    defs=[]; contacts=[]
    # Cylinder is far from the straight beam except near its clamped endpoint;
    # shift the whole geometry through the supported transformed fixture below.
    for eid,e in model.mesh.elements.items():
        defs.append(NativeBeamDefinition.capture(e,inertias[eid]))
        contacts.append(NativeRetainedCylinder(eid,e.operator.reference,rope_radius_m=.001,
            cylinder_radius_m=.001,line_stiffness_n_per_m2=100.))
    # Fixture starts on axis, so use a tiny off-axis cylinder-free native chain
    # created with translated references and unchanged frames.
    from anyfesolver._ge_beam3_native_generalized_element import NativeGeneralizedStaticElement
    newdefs=[]; newcontacts=[]
    for eid,e in model.mesh.elements.items():
        transform=np.array([[0.,0.,1.],[0.,-1.,0.],[1.,0.,0.]]) if active else np.eye(3)
        shift=np.array([.55+clearance,0.,0.]) if active else np.array([0.,1.,0.])
        ref=CenteredCurvedBeam3ReferenceGeometry(e.operator.reference.coordinates@transform.T+shift,
            np.array([transform@f for f in e.operator.reference.nodal_triads]))
        ne=NativeGeneralizedStaticElement(eid,e.node_ids,ref,e.section,order=4)
        newdefs.append(NativeBeamDefinition.capture(ne,inertias[eid]))
        newcontacts.append(NativeRetainedCylinder(eid,ref,rope_radius_m=.05,cylinder_radius_m=.5,
            line_stiffness_n_per_m2=penalty if active else 100.))
    program=Program(targets,DistributedPattern(LinePattern(()),()),
        NodalDeadForces(((2*macros+1,-load,0.,0.) if active else (2*macros+1,0.,-load,0.),)),
        max_iterations=iterations,max_backtracks=backtracks)
    return NativeCylinderAnalysis(tuple(newdefs),tuple(model.boundary_conditions),program,tuple(newcontacts),
        equilibrium_tolerance=1e-8,predictive_contact=predictive,predictive_replacement=replacement,
        adaptive_controls=adaptive,physical_newton_first=newton_first,physical_newton_lookahead=lookahead,geometric_merit_backtracking=geometric,primal_energy_merit=energy)


def test_predictor_chart_hessian_matches_independent_shared_node_assembly():
    a=owner(curved=True,predictive=True,replacement=True)
    ctx=a.context;initial=a.initial.mechanical
    delta=1e-4*np.sin(np.arange(ctx.count)+.3)
    delta[np.setdiff1d(np.arange(ctx.count),ctx.free)]=0.
    state=ctx.advance(initial,delta)
    r,j,_,responses,_=ctx.assemble(state,.2,a.initial.histories)
    before_r=r.copy();before_j=j.copy()
    direct=np.zeros_like(j)
    for slots,response in zip(ctx.slots,responses):
        direct[np.ix_(slots,slots)]+=response.hessian+response.hessian_low
    h,info=a._native_chart_hessian(r,j)
    assert np.array_equal(r,before_r) and np.array_equal(j,before_j)
    assert np.max(np.abs(h-direct))<1e-11
    assert info['native_spatial_asymmetry']>100*info['chart_hessian_roundoff_allowance']
    assert info['chart_hessian_asymmetry']<=info['chart_hessian_roundoff_allowance']
    angular=list(range(3,ctx.nodal_count,6))+[ctx.nodal_count+24*i+3*c for i in range(2) for c in (0,1)]
    assert all(np.linalg.norm(r[k:k+3])>1e-7 for k in angular)
    rows=[]
    for i,(nodes,kernel,slots) in enumerate(zip(ctx.nodes,a.contacts,ctx.slots)):
        _,_,_,stations=kernel.predictive_linearization(state.positions[nodes],state.position_low[nodes],
            state.cell_rotations[i],state.positions[nodes],state.position_low[nodes],state.cell_rotations[i],include_active=True)
        for normal,_,_ in stations:
            row=np.zeros(ctx.count);row[slots[:24]]=normal;rows.append(row)
    normals=np.array(rows)[:,ctx.free]
    def compliance(matrix):
        c=normals@np.linalg.solve(matrix[np.ix_(ctx.free,ctx.free)],normals.T)
        allowance=512*np.finfo(float).eps*len(rows)*np.linalg.norm(c,np.inf)
        return c,allowance
    wrong,wrong_allowance=compliance(j)
    correct,allowance=compliance(h)
    assert np.linalg.norm(wrong-wrong.T,np.inf)>wrong_allowance
    assert np.linalg.norm(correct-correct.T,np.inf)<=allowance
    assert np.linalg.eigvalsh(.5*(correct+correct.T))[0]>=-allowance
    physical_r,physical_j,_,_,_=a._assemble(state,.2,a.initial.histories)
    step,_=ctx.step(state,physical_r,physical_j)
    capture={}
    _,predictor=a._dual_predictive_step(state,physical_r,physical_j,step,state,diagnostic_capture=capture)
    assert predictor['predictor_tangent_basis']==info['predictor_tangent_basis']
    assert np.max(np.abs(capture['native_tangent']-direct))<1e-11
    identity=a.identity
    import anyfesolver.general_contact.native_retained_cylinder_static as module
    old=module.PREDICTOR_BASIS
    try:
        module.PREDICTOR_BASIS='different-chart-contract'
        assert a._identity()!=identity
    finally: module.PREDICTOR_BASIS=old


def test_curvature_swept_accepts_tangent_but_refuses_penetrating_chord(monkeypatch):
    a=owner(active=True);c=a.context;s=a.initial.mechanical
    step=np.zeros(c.count)
    for n in range(1,len(c.node_ids)): step[6*n+1]=.01
    # Reproduce the previous Lipschitz-only bound, with its unchanged budget.
    speed,_=a._swept_bounds(s,step);stack=[(0.,1.)];visits=0
    while stack and visits<=a.maximum_swept_intervals:
        lo,hi=stack.pop();visits+=1
        gap=min(a._gaps(c.advance(s,step*((lo+hi)/2))))
        assert gap>=-a.gap_tolerance
        if gap-speed*(hi-lo)/2 < -a.gap_tolerance:
            mid=(lo+hi)/2;stack.extend(((lo,mid),(mid,hi)))
    assert visits>a.maximum_swept_intervals
    assert a._swept(s,step,None)
    # Both chord endpoints have equal clearance, but its midpoint penetrates.
    # Geometry-only rigid translation adapter: native cylinder kernels still
    # evaluate continuous gaps, but this is not a supported mechanical solve.
    from dataclasses import replace
    def geometric_advance(start,increment):
        return replace(start,positions=start.positions+increment[:c.nodal_count].reshape(-1,6)[:,:3])
    monkeypatch.setattr(c,'advance',geometric_advance)
    for n in range(len(c.node_ids)):
        step[6*n]=.55*(np.cos(.1)-1)
        step[6*n+1]=.55*np.sin(.1)
    assert min(a._gaps(s))>=-a.gap_tolerance
    assert min(a._gaps(c.advance(s,step)))>=-a.gap_tolerance
    assert min(a._gaps(c.advance(s,.5*step))) < -a.gap_tolerance
    assert not a._swept(s,step,None)


def test_swept_curved_cell_acceleration_and_invalid_bounds(monkeypatch):
    a=owner(curved=True);c=a.context;s=a.initial.mechanical
    step=np.zeros(c.count);step[c.nodal_count:c.nodal_count+3]=[.1,-.2,.3]
    omega=np.linalg.norm(step[c.nodal_count:c.nodal_count+3])
    lift=np.linalg.norm(s.cell_rotations[0,0]@a.contacts[0].reference.half_cell_lift(0,.5))
    speed,acceleration=a._swept_bounds(s,step)
    assert lift>0. and np.isclose(speed,omega*lift)
    assert np.isclose(acceleration,omega**2*lift)
    assert a._swept(s,step,None)
    from dataclasses import replace
    frames=s.cell_rotations.copy();frames[0,0]*=(1.+1e-12)
    perturbed=replace(s,cell_rotations=frames)
    actual_lift=np.linalg.norm(frames[0,0]@a.contacts[0].reference.half_cell_lift(0,.5))
    inflated_speed,inflated_acceleration=a._swept_bounds(perturbed,step)
    assert inflated_speed==omega*actual_lift and inflated_acceleration==omega**2*actual_lift
    assert inflated_speed>speed
    # A pessimistic global bound can make rho_lower nonpositive; it must
    # subdivide using Lipschitz, never divide by it or certify on that interval.
    monkeypatch.setattr(a,'_swept_bounds',lambda start,step:(2.,0.))
    assert a._swept(s,np.zeros(c.count),None)
    monkeypatch.setattr(a,'_swept_bounds',lambda start,step:(float('inf'),0.))
    assert not a._swept(s,np.zeros(c.count),None)
    step[0]=float('nan')
    assert not a._swept(s,step,None)


def test_connected_two_element_native_solve():
    a=owner(); run=a.solve()
    assert run.status=='completed',(run.failure,run.diagnostics)
    assert run.accepted.completed_targets==1
    assert len(run.accepted.contact)==2
    assert np.linalg.norm(run.accepted.mechanical.cell_rotations-a.initial.mechanical.cell_rotations)>0
    r,j,metrics,_,_=a._assemble(run.accepted.mechanical,1.,run.accepted.histories)
    assert max(metrics)<1e-8
    assert np.linalg.norm(r[a.context.free])<1e-8


def test_newton_first_bypasses_predictor_and_is_default_off(monkeypatch):
    assert owner().physical_newton_first is False
    a=owner(predictive=True,replacement=True,newton_first=True)
    def forbidden(*args,**kw):raise AssertionError('successful physical Newton must bypass QP')
    monkeypatch.setattr(a,'_dual_predictive_step',forbidden)
    run=a.solve();assert run.status=='completed',run.failure
    rows=[row for row in run.diagnostics['iteration_trace'] if 'alpha' in row]
    assert rows and all(row['accepted_branch']=='physical_newton_probe' and row['trial_evaluations']==1 for row in rows)


def test_newton_first_infeasible_probe_uses_existing_path_and_shared_budget(monkeypatch):
    a=owner(active=True,clearance=1e-6,load=.01,penalty=1e5,predictive=True,newton_first=True)
    predictor=a._dual_predictive_step;calls=[]
    def observed(*args,**kw):calls.append(1);return predictor(*args,**kw)
    monkeypatch.setattr(a,'_dual_predictive_step',observed)
    run=a.solve();assert run.status=='completed',run.failure
    assert calls
    probes=[row for row in run.diagnostics['iteration_trace'] if 'physical_newton_probe' in row]
    assert any(row['physical_newton_probe']['reason']=='endpoint_gap' for row in probes)
    assert all(row['trial_evaluations']<=9 for row in probes)
    limited=owner(active=True,clearance=1e-6,load=.01,penalty=1e5,newton_first=True,backtracks=0)
    failed=limited.solve()
    assert failed.status=='failed' and 'shared trial budget' in failed.failure
    assert len(failed.diagnostics['backtracks'])==1
    assert failed.accepted.completed_targets==0


def test_newton_first_merit_refusal_reuses_endpoint(monkeypatch):
    a=owner(newton_first=True,predictive=True)
    original=a._assemble;loaded=[0]
    def inject_one_rejection(state,parameter,origins):
        values=original(state,parameter,origins)
        if parameter>0.:
            loaded[0]+=1
            if loaded[0]==2:return (*values[:2],(1.,1.),*values[3:])
        return values
    monkeypatch.setattr(a,'_assemble',inject_one_rejection)
    monkeypatch.setattr(a,'_dual_predictive_step',lambda *args,**kw:(None,dict(used=False,refusal='test refusal')))
    run=a.solve();assert run.status=='completed',run.failure
    first=next(row for row in run.diagnostics['iteration_trace'] if 'physical_newton_probe' in row)
    assert first['physical_newton_probe']['reason']=='merit'
    assert first['physical_newton_probe']['reused_for_fallback']
    assert first['trial_evaluations']<=9 and first['alpha']<1.


def test_newton_probe_budget_exhaustion_shrinks_adaptive_increment():
    a=owner(active=True,clearance=1e-6,load=.01,penalty=1e5,newton_first=True,backtracks=0,
        adaptive=AdaptiveCylinderControls(initial_increment=1.,maximum_attempts=2))
    run=a.solve()
    assert run.status=='failed' and run.accepted.completed_targets==0
    assert [v['parameter'] for v in run.diagnostics['adaptive_attempts']]==[1.,.5]
    failures=run.diagnostics['adaptive_failed_attempts']
    assert len(failures)==2 and all('shared trial budget' in v['failure'] for v in failures)
    assert all(len(v['diagnostics']['backtracks'])==1 for v in failures)


@pytest.mark.parametrize('mutation',(False,True))
def test_newton_probe_cancellation_and_control_mutation_rollback(mutation):
    from anyfesolver.control import SolveCancelled
    a=owner(newton_first=True)
    class Token:
        def raise_if_cancelled(self,stage):
            if stage=='cylinder physical Newton probe':
                if mutation:a.physical_newton_first=False
                else:raise SolveCancelled('test probe cancellation')
    run=a.solve(cancellation_token=Token())
    assert run.status==('failed' if mutation else 'cancelled')
    assert run.accepted.completed_targets==0
    np.testing.assert_array_equal(run.accepted.mechanical.positions,a.initial.mechanical.positions)
    if mutation:assert 'changed' in run.failure


def test_connected_active_contact_and_concurrent_refusal():
    a=owner(active=True)
    run=a.solve()
    assert run.status=='completed',(run.failure,run.diagnostics)
    assert sum(c.beam_force_n[0] for c in run.accepted.contact)>0
    assert all(c.minimum_gap_m>=-1e-5 for c in run.accepted.contact)
    with a.native._operation():
        with pytest.raises(ValueError,match='already in use'): a.solve()


def test_contact_feasibility_predictor_handles_large_initial_free_step():
    a=owner(active=True,clearance=1e-6,load=.01,penalty=1e5)
    run=a.solve()
    assert run.status=='completed',(run.failure,run.diagnostics)
    first=run.diagnostics['first_feasibility_correction']
    assert first is not None
    assert first['predicted_fraction']<first['angular_fraction']/256
    assert first['trial_gap_lower_m'] < -256*a.gap_tolerance
    assert min(c.minimum_gap_m for c in run.accepted.contact)>=-a.gap_tolerance
    assert sum(c.beam_force_n[0] for c in run.accepted.contact)>0.


def test_safeguarded_merit_interpolation_with_stiff_contact_entry():
    a=owner(active=True,clearance=1e-6,load=.01,penalty=1e7)
    run=a.solve()
    assert run.status=='completed',(run.failure,run.diagnostics)
    assert run.diagnostics['merit_interpolation_count']>0
    assert min(c.minimum_gap_m for c in run.accepted.contact)>=-a.gap_tolerance
    assert max(run.accepted.diagnostics['metrics'])<=a.equilibrium_tolerance


def test_connected_predictor_keeps_physical_acceptance():
    a=owner(active=True,clearance=1e-6,load=.01,penalty=1e7,predictive=True)
    run=a.solve()
    assert run.status=='completed',(run.failure,run.diagnostics)
    assert any(row.get('predictive_contact',{}).get('used') for row in run.diagnostics['iteration_trace'])
    r,j,metrics,_,_=a._assemble(run.accepted.mechanical,1.,run.accepted.histories)
    _,correction=a.context.step(run.accepted.mechanical,r,j)
    assert max(*metrics,correction)<=a.equilibrium_tolerance


def test_adaptive_requested_targets_are_separate_from_subincrements():
    a=owner(targets=(.5,1.),adaptive=AdaptiveCylinderControls(initial_increment=.2))
    started=a.context.started;run=a.solve()
    assert run.status=='completed',run.failure
    assert run.accepted.completed_targets==2
    assert len(run.diagnostics['accepted_subincrements'])==3
    assert run.diagnostics['accepted_parameter']==1.
    assert a.context.started==started


def test_adaptive_cancellation_preserves_internal_accepted_prefix():
    a=owner(adaptive=AdaptiveCylinderControls(initial_increment=.2))
    class Token:
        commits=0
        def raise_if_cancelled(self,stage):
            if stage=='cylinder atomic commit':
                self.commits+=1
                if self.commits==3:
                    from anyfesolver.control import SolveCancelled
                    raise SolveCancelled('test adaptive cancellation')
    run=a.solve(cancellation_token=Token())
    assert run.status=='cancelled'
    assert run.accepted.completed_targets==0
    assert run.accepted.diagnostics['parameter']==.2
    assert len(run.diagnostics['accepted_subincrements'])==1


def test_adaptive_budget_preserves_substep_and_controls_are_bound():
    controls=AdaptiveCylinderControls(initial_increment=.2,maximum_subincrements=1)
    a=owner(adaptive=controls);run=a.solve()
    assert run.status=='failed' and 'owner budget' in run.failure
    assert run.accepted.completed_targets==0 and run.accepted.diagnostics['parameter']==.2
    object.__setattr__(controls,'growth',1.5)
    mutated=a.solve()
    assert mutated.status=='failed' and 'changed' in mutated.failure


def test_adaptive_capped_failure_halves_actual_attempt_and_keeps_evidence():
    a=owner(iterations=1,adaptive=AdaptiveCylinderControls(initial_increment=16.,maximum_attempts=2))
    run=a.solve()
    assert [v['parameter'] for v in run.diagnostics['adaptive_attempts']]==[1.,.5]
    failed=run.diagnostics['adaptive_failed_attempts']
    assert failed and failed[0]['parameter']==1.
    assert 'iteration_trace' in failed[0]['diagnostics']
    assert 'failed_trial_mechanical' in failed[0]['diagnostics']


def test_spatial_secant_reconstructs_rotation_translation_and_resultants():
    from dataclasses import replace
    a=owner(curved=True);c=a.context
    previous=replace(a.initial,diagnostics=dict(parameter=0.))
    step=np.zeros(c.count);step[6:12]=[.001,-.002,.003,.01,-.02,.03]
    step[c.nodal_count:c.nodal_count+6]=[.02,.01,-.01,-.01,.02,.01]
    step[c.nodal_count+6:c.nodal_count+24]=np.arange(18)*.001
    current=replace(previous,mechanical=c.advance(previous.mechanical,step),diagnostics=dict(parameter=.1))
    predicted,info=a._secant_increment(previous,current,.2)
    np.testing.assert_allclose(predicted,step,atol=1e-15,rtol=1e-12)
    future=c.advance(current.mechanical,predicted)
    np.testing.assert_allclose(future.nodal_frames[1],rotation(step[9:12])@current.mechanical.nodal_frames[1],atol=1e-14)
    np.testing.assert_allclose(future.nodal_frames[1].T@future.nodal_frames[1],np.eye(3),atol=1e-14)
    assert a._secant_increment(previous,current,.5)[0] is None


def test_iteration_controller_secant_and_elastic_continuation_roundtrip():
    from anyfesolver.control import SolveCancelled
    controls=AdaptiveCylinderControls(initial_increment=.2,iteration_cost_control=True,secant_initializer=True)
    a=owner(targets=(.2,.4),adaptive=controls,newton_first=True)
    class Pause:
        calls=0
        def raise_if_cancelled(self,stage):
            if stage=='cylinder continuation':
                self.calls+=1
                if self.calls==3:raise SolveCancelled('test segment boundary')
    stopped=a.solve(cancellation_token=Pause())
    assert stopped.status=='cancelled' and stopped.accepted.diagnostics['parameter']==.2
    packet,digest=a.export_elastic_continuation(stopped,provenance='test segment receipt')
    b=owner(targets=(.2,.4),adaptive=controls,newton_first=True);started=b.context.started
    resumed=b.solve_elastic_continuation(packet,expected_digest=digest)
    assert resumed.status=='completed' and resumed.accepted.completed_targets==2
    assert b.context.started==started
    assert resumed.diagnostics['cumulative_attempts']==3 # failed cancellation attempt retained
    whole=owner(targets=(.2,.4),adaptive=controls,newton_first=True).solve()
    assert whole.status=='completed'
    np.testing.assert_allclose(resumed.accepted.mechanical.positions,whole.accepted.mechanical.positions,atol=1e-10)
    np.testing.assert_allclose(resumed.accepted.mechanical.nodal_frames,whole.accepted.mechanical.nodal_frames,atol=1e-10)
    assert any(row.get('secant_initializer',{}).get('used') for row in whole.diagnostics['iteration_trace'])
    second,second_digest=b.export_elastic_continuation(resumed,provenance='test second receipt')
    assert second['parent_digest']==digest and second['attempts']==3


def test_elastic_packet_refuses_identity_state_history_and_unissued_endpoint():
    from copy import deepcopy
    from dataclasses import replace
    from anyfesolver._ge_beam3_p5_seeded.core import sha
    controls=AdaptiveCylinderControls(initial_increment=1.)
    a=owner(adaptive=controls);run=a.solve();packet,digest=a.export_elastic_continuation(run,provenance='test')
    with pytest.raises(ValueError,match='issued'):
        a.export_elastic_continuation(replace(run,accepted=a.initial),provenance='unissued')
    with pytest.raises(ValueError,match='digest'):
        owner(adaptive=controls).solve_elastic_continuation(packet,expected_digest='0'*64)
    for mutate in (lambda p:p.update(histories_sha256='changed'),lambda p:p.update(completed_targets=0),
                   lambda p:p.update(attempts=513),lambda p:p['mechanical']['positions'][1].__setitem__(0,2.)):
        bad=deepcopy(packet);mutate(bad)
        with pytest.raises(ValueError):owner(adaptive=controls).solve_elastic_continuation(bad,expected_digest=sha(bad))
    with pytest.raises(ValueError,match='identity'):
        owner(adaptive=controls,load=.002).solve_elastic_continuation(packet,expected_digest=digest)


def test_elastic_import_cancellation_mutation_and_secant_trial_budget():
    from anyfesolver.control import SolveCancelled
    controls=AdaptiveCylinderControls(initial_increment=1.)
    a=owner(adaptive=controls);run=a.solve();packet,digest=a.export_elastic_continuation(run,provenance='test')
    b=owner(adaptive=controls)
    class Cancel:
        def raise_if_cancelled(self,stage):raise SolveCancelled('import cancel')
    with pytest.raises(SolveCancelled):b.solve_elastic_continuation(packet,expected_digest=digest,cancellation_token=Cancel())
    b=owner(adaptive=controls)
    class Mutate:
        def raise_if_cancelled(self,stage):b.physical_newton_first=True
    with pytest.raises(ValueError,match='changed'):
        b.solve_elastic_continuation(packet,expected_digest=digest,cancellation_token=Mutate())
    limited=owner(backtracks=0,newton_first=True)
    step=np.zeros(limited.context.count);step[7]=-10.
    failed=limited._solve(scheduled_targets=((0,1.),),trial_initializer=(step,dict(method='test')))
    assert failed.status=='failed' and 'trial budget' in failed.failure
    assert len(failed.diagnostics['backtracks'])==1


def test_elastic_packet_owned_snapshot_fresh_owner_and_postadmission_failures():
    from copy import deepcopy
    from anyfesolver.control import SolveCancelled
    controls=AdaptiveCylinderControls(initial_increment=.2)
    a=owner(targets=(.2,.4),adaptive=controls,newton_first=True)
    class Pause:
        count=0
        def raise_if_cancelled(self,stage):
            if stage=='cylinder continuation':
                self.count+=1
                if self.count==3:raise SolveCancelled('boundary')
    partial=a.solve(cancellation_token=Pause());packet,digest=a.export_elastic_continuation(partial,provenance='receipt')
    with pytest.raises(ValueError,match='fresh'):
        a.solve_elastic_continuation(packet,expected_digest=digest)
    for stage_to_mutate in ('cylinder elastic continuation validation','cylinder elastic continuation validated'):
        supplied=deepcopy(packet)
        class PacketMutation:
            def raise_if_cancelled(self,stage):
                if stage==stage_to_mutate:
                    supplied['attempts']=0;supplied['substeps']=0;supplied['failed_attempts'].clear()
                    supplied['mechanical']['positions'][1][0]=900.
        b=owner(targets=(.2,.4),adaptive=controls,newton_first=True)
        run=b.solve_elastic_continuation(supplied,expected_digest=digest,cancellation_token=PacketMutation())
        assert run.status=='completed' and run.diagnostics['cumulative_attempts']==3
        assert run.accepted.completed_targets==2
    for mutate in (False,True):
        b=owner(targets=(.2,.4),adaptive=controls,newton_first=True)
        class AfterAdmission:
            def raise_if_cancelled(self,stage):
                if stage=='cylinder continuation':
                    if mutate:b.native.model.mesh.nodes[2].x+=.01
                    else:raise SolveCancelled('postadmission')
        run=b.solve_elastic_continuation(packet,expected_digest=digest,cancellation_token=AfterAdmission())
        assert run.status==('failed' if mutate else 'cancelled')
        assert run.accepted.diagnostics['parameter']==.2


def test_explicit_segment_stop_preserves_program_cursor_and_total_budgets():
    controls=AdaptiveCylinderControls(initial_increment=.3,iteration_cost_control=True,secant_initializer=True)
    a=owner(targets=(.5,1.),adaptive=controls,newton_first=True)
    identity=a.identity;started=a.context.started
    segment=a.solve(stop_parameter=.4)
    assert segment.status=='segment_completed' and segment.accepted.completed_targets==0
    assert segment.accepted.diagnostics['parameter']==.4 and a.context.started==started and a.identity==identity
    packet,digest=a.export_elastic_continuation(segment,provenance='bounded segment')
    assert packet['next_increment']<=.2+1e-15 # actual truncated .1 span, not nominal .6
    b=owner(targets=(.5,1.),adaptive=controls,newton_first=True)
    final=b.solve_elastic_continuation(packet,expected_digest=digest,stop_parameter=1.)
    assert final.status=='completed' and final.accepted.completed_targets==2
    assert final.diagnostics['cumulative_subincrements']>packet['substeps']
    with pytest.raises(ValueError,match='segment stop'):
        owner(targets=(.5,1.),adaptive=controls).solve(stop_parameter=float('nan'))
    with pytest.raises(ValueError,match='segment stop'):
        owner(targets=(.5,1.),adaptive=controls,newton_first=True).solve_elastic_continuation(packet,expected_digest=digest,stop_parameter=.4)


def test_elastic_export_after_deadline_source_guard_and_git_unavailable(monkeypatch):
    import anyfesolver.general_contact.native_retained_cylinder_static as module
    def unavailable(*args,**kwargs):raise FileNotFoundError('git unavailable')
    monkeypatch.setattr(module.subprocess,'check_output',unavailable)
    a=owner(adaptive=AdaptiveCylinderControls(initial_increment=1.))
    assert a._source_identity['git_head'] is None and len(a._source_identity['source_sha256'])>=10
    run=a.solve();assert run.status=='completed'
    a.context.started-=2000. # Expire for testing; never reset or extend the timer.
    started=a.context.started
    packet,digest=a.export_elastic_continuation(run,provenance='expired context receipt')
    assert packet['source']['git_head'] is None and a.context.started==started
    a._source_identity['source_sha256']['_native_retained_step.py']='modified'
    with pytest.raises(ValueError,match='source identity'):
        a.export_elastic_continuation(run,provenance='must refuse')


def test_singular_predictive_solves_refuse_without_weakening_physical_solve(monkeypatch):
    a=owner(active=True,clearance=1e-6,predictive=True,replacement=True)
    s=a.initial.mechanical;r,j,_,_,_=a._assemble(s,1.,a.initial.histories)
    physical,_=a.context.step(s,r,j);prediction=a.context.advance(s,physical)
    original_step=a.context.step
    def singular_step(*args,**kwargs): raise np.linalg.LinAlgError('test native predictor')
    monkeypatch.setattr(a.context,'step',singular_step)
    d,info=a._dual_predictive_step(s,r,j,physical,prediction)
    assert d is None and 'singular native-only' in info['refusal']
    monkeypatch.setattr(a.context,'step',original_step)
    original_solve=np.linalg.solve
    def singular_matrix_rhs(matrix,rhs):
        if rhs.ndim==2: raise np.linalg.LinAlgError('test compliance predictor')
        return original_solve(matrix,rhs)
    monkeypatch.setattr(np.linalg,'solve',singular_matrix_rhs)
    d,info=a._dual_predictive_step(s,r,j,physical,prediction)
    assert d is None and 'singular predictive normal compliance' in info['refusal']
    unchanged,_=a.context.step(s,r,j)
    np.testing.assert_array_equal(unchanged,physical)


def test_linearized_front_refinement_resolves_narrow_contact():
    model,_,_=make(True,clamped=True);k=kernel(model.mesh.elements[1].operator.reference)
    high=np.array([[.55,0.,0.],[.55,0.,1.],[.55,0.,2.]])
    low=np.zeros_like(high);rotations=np.tile(np.eye(3),(2,1,1))
    direction=np.zeros(42);direction[[0,6,12]]=-1e-5
    def integrate(order):
        _,_,_,rows=k.predictive_linearization(high,low,rotations,high,low,rotations,
            include_active=True,linear_direction=direction,quadrature_order=order)
        return sum((k.stiffness*w*min(g+j@direction[:24],0.)*j for j,g,w in rows),np.zeros(24))
    np.testing.assert_allclose(integrate(8),integrate(16),atol=1e-10,rtol=1e-7)


def test_future_linearized_contact_integral_has_exact_front_resultant():
    k=kernel();high=k.reference.coordinates.copy();low=np.zeros_like(high)
    rotations=np.tile(np.eye(3),(2,1,1));direction=np.zeros(42)
    direction[[0,6,12]]=[-.04,-.06,-.04]
    _,_,_,rows=k.predictive_linearization(high,low,rotations,high,low,rotations,
        include_active=True,linear_direction=direction)
    residual=sum((k.stiffness*w*min(g+j@direction[:24],0.)*j for j,g,w in rows),np.zeros(24))
    # Two unit half-cells, each with g=.01-.02t active on t>.5.
    assert sum(residual[[0,6,12]])==pytest.approx(-.5,abs=1e-12)


def test_affine_extrema_isolate_analytic_narrow_pocket_without_extra_panels():
    from scipy.integrate import quad
    center=.37;curvature=.02;clearance=1e-5;depth=2e-10
    z=np.array([0.,1.,2.]);x=.55+clearance+curvature*(z-center)**2
    coordinates=np.column_stack((x,np.zeros(3),z));frames=[]
    for zi in z:
        tangent=np.array([2*curvature*(zi-center),0.,1.]);tangent/=np.linalg.norm(tangent)
        second=np.array([0.,1.,0.]);frames.append(np.column_stack((tangent,second,np.cross(tangent,second))))
    k=kernel(CenteredCurvedBeam3ReferenceGeometry(coordinates,np.array(frames)))
    low=np.zeros_like(coordinates);rotations=np.tile(np.eye(3),(2,1,1))
    direction=np.zeros(42);direction[[0,6,12]]=-clearance-depth
    width=np.sqrt(depth/curvature);expected=[center-width,center+width]
    # Both unsplit Gauss rules miss this negative interval completely.
    for order in (8,16):
        points,_=np.polynomial.legendre.leggauss(order)
        assert min(curvature*((points+1)/2-center)**2-depth)>0.
    cuts=k._linearized_gap_cuts(coordinates,low,rotations,0,direction)
    assert len(cuts)==2 and cuts[0]<center<cuts[1]
    np.testing.assert_allclose(cuts,expected,atol=2e-9,rtol=0.)
    result=[]
    for order in (8,16):
        _,_,_,rows=k.predictive_linearization(coordinates,low,rotations,coordinates,low,rotations,
            include_active=True,linear_direction=direction,quadrature_order=order)
        # Three first-cell intervals, one second-cell interval: no extremum panel.
        assert len(rows)==4*order
        result.append(sum(k.stiffness*w*min(g+j@direction[:24],0.)*sum(j[[0,6,12]]) for j,g,w in rows))
    exact=100*quad(lambda t:(curvature*(t-center)**2-depth)*np.sqrt(1+(2*curvature*(t-center))**2),
        *expected,epsabs=1e-25)[0]
    np.testing.assert_allclose(result,exact,rtol=1e-5,atol=1e-20)
    # A strictly positive minimum adds no fictitious front at its extremum.
    direction[[0,6,12]]=-clearance+depth
    assert k._linearized_gap_cuts(coordinates,low,rotations,0,direction)==[]


def test_continuous_axis_crossing_refused():
    k=kernel(); x=k.reference.coordinates.copy(); x[:,0]=[-1.,0.,1.]
    with pytest.raises(ValueError,match='axis singularity'):
        k.evaluate(x,np.zeros_like(x),np.tile(np.eye(3),(2,1,1)))


def test_predictive_partition_replaces_obsolete_cuts_and_rejects_squared_branch():
    k=kernel();high=k.reference.coordinates.copy();low=np.zeros_like(high)
    rotations=np.tile(np.eye(3),(2,1,1));predicted=high.copy()
    predicted[:,0]=[-.6,.6,-.6] # Obsolete Newton prediction crosses both radial branches.
    direction=np.zeros(42);direction[[0,6,12]]=-.06
    _,_,_,initial=k.predictive_linearization(high,low,rotations,predicted,low,rotations,include_active=True)
    _,_,_,refined=k.predictive_linearization(high,low,rotations,predicted,low,rotations,
        include_active=True,linear_direction=direction)
    assert len(initial)==48 and len(refined)==16
    # Keep distinct current fronts at .5 and candidate fronts at .25/.75.
    high[:,0]=[.54,.56,.54];direction[[0,6,12]]=[.015,-.025,.015]
    _,_,_,rows=k.predictive_linearization(high,low,rotations,predicted,low,rotations,
        include_active=True,linear_direction=direction)
    assert len(rows)==48
    high[:,0]=.6;direction[[0,6,12]]=[-1.1,-1.3,-1.1]
    # Squaring creates roots where predicted signed radius equals -.55;
    # the actual affine gap is negative everywhere and has no fronts.
    assert k._linearized_gap_cuts(high,low,rotations,0,direction)==[]
    assert k._linearized_gap_cuts(high,low,rotations,1,direction)==[]


def test_exact_affine_tangency_does_not_create_negative_pressure_region():
    z=np.array([0.,1.,2.]);x=.5+.25*(z-.5)**2;frames=[]
    for zi in z:
        tangent=np.array([.5*(zi-.5),0.,1.]);tangent/=np.linalg.norm(tangent)
        second=np.array([0.,1.,0.]);frames.append(np.column_stack((tangent,second,np.cross(tangent,second))))
    ref=CenteredCurvedBeam3ReferenceGeometry(np.column_stack((x,np.zeros(3),z)),np.array(frames))
    k=NativeRetainedCylinder(1,ref,rope_radius_m=.125,cylinder_radius_m=.375,line_stiffness_n_per_m2=100.)
    high=ref.coordinates.copy();low=np.zeros_like(high);rotations=np.tile(np.eye(3),(2,1,1));direction=np.zeros(42)
    cuts=k._linearized_gap_cuts(high,low,rotations,0,direction)
    assert all(abs(t-.5)<1e-7 for t in cuts)
    _,_,_,rows=k.predictive_linearization(high,low,rotations,high,low,rotations,
        include_active=True,linear_direction=direction)
    assert sum(100*w*max(-g,0.) for _,g,w in rows)<1e-14


def test_failure_rolls_back_and_restart_refused():
    a=owner(iterations=1); run=a.solve()
    assert run.status=='failed' and run.accepted.completed_targets==0
    np.testing.assert_array_equal(run.accepted.mechanical.positions,a.initial.mechanical.positions)
    with pytest.raises(ValueError,match='restart'): a.solve(checkpoint=b'fake')


def test_cancellation_and_mutation_refused():
    a=owner(); token=CancellationToken(); token.cancel()
    run=a.solve(cancellation_token=token)
    assert run.status=='cancelled' and run.accepted is a.initial
    a.contacts[0].stiffness*=2
    run=a.solve()
    assert run.status=='failed' and 'changed' in run.failure


def test_mutation_in_atomic_callback_rolls_back():
    a=owner()
    class Token:
        def raise_if_cancelled(self,stage):
            if stage=='cylinder atomic commit': a.contacts[0].stiffness*=2
    run=a.solve(cancellation_token=Token())
    assert run.status=='failed' and 'changed' in run.failure
    assert run.accepted is a.initial


def test_model_mutation_in_callback_returns_accepted_prefix():
    a=owner()
    class Token:
        def raise_if_cancelled(self,stage):
            if stage=='cylinder atomic commit': a.native.model.mesh.nodes[1].x+=.01
    run=a.solve(cancellation_token=Token())
    assert run.status=='failed' and run.accepted is a.initial


def test_initial_reference_clearance_and_controls():
    k=kernel()
    with pytest.raises(ValueError): NativeRetainedCylinder(1,k.reference,rope_radius_m=-1.,cylinder_radius_m=.5,line_stiffness_n_per_m2=1.)
    from importlib.util import spec_from_file_location,module_from_spec
    from pathlib import Path
    spec=spec_from_file_location('rope_example',Path(__file__).parents[1]/'examples/general_contact_native_rope_cylinder.py')
    module=module_from_spec(spec); spec.loader.exec_module(module)
    with pytest.raises(ValueError,match='capacity'): module.analysis(48)
    a=module.analysis(24)
    assert min(c.minimum_gap_m for c in a.initial.contact)>-1e-10
    assert max(c.potential_j for c in a.initial.contact)<1e-15
    assert .505*(np.cos(np.pi/24)+1/np.cos(np.pi/24))/2-.505<2e-5

@pytest.mark.parametrize('second_path',(True,False))
def test_physical_lookahead_composed_paths_and_shared_budget(monkeypatch,second_path):
    a=owner(newton_first=True,lookahead=True,curved=True)
    original=a._assemble;loaded=[0];paths=[]
    def inject(state,parameter,origins):
        values=original(state,parameter,origins)
        if parameter>0.:
            loaded[0]+=1
            if loaded[0]==2:return (*values[:2],(1.,1.),*values[3:])
        return values
    swept=a._swept
    def track(state,step,token):
        paths.append((state,step.copy()))
        return second_path if len(paths)==2 else swept(state,step,token)
    monkeypatch.setattr(a,'_assemble',inject);monkeypatch.setattr(a,'_swept',track)
    run=a.solve();assert run.status=='completed',run.failure
    first=next(r for r in run.diagnostics['iteration_trace'] if 'physical_newton_lookahead' in r)
    assert first['physical_newton_lookahead']['reason']==('accepted' if second_path else 'continuous_swept_gap')
    assert first['trial_evaluations']<=9
    if second_path:assert first['accepted_branch']=='physical_newton_lookahead' and first['trial_evaluations']==2
    middle=a.context.advance(paths[0][0],paths[0][1])
    np.testing.assert_allclose(middle.cell_rotations,paths[1][0].cell_rotations,atol=1e-15)
    np.testing.assert_allclose(middle.positions,paths[1][0].positions,atol=1e-15)

@pytest.mark.parametrize('mutation',(False,True))
def test_physical_lookahead_cancellation_mutation_preserves_prefix(monkeypatch,mutation):
    from anyfesolver.control import SolveCancelled
    a=owner(newton_first=True,lookahead=True)
    original=a._assemble;loaded=[0]
    def inject(state,parameter,origins):
        values=original(state,parameter,origins)
        if parameter>0.:
            loaded[0]+=1
            if loaded[0]==2:return (*values[:2],(1.,1.),*values[3:])
        return values
    monkeypatch.setattr(a,'_assemble',inject)
    class Token:
        def raise_if_cancelled(self,stage):
            if stage=='cylinder physical Newton lookahead':
                if mutation:a.physical_newton_lookahead=False
                else:raise SolveCancelled('lookahead cancellation')
    run=a.solve(cancellation_token=Token())
    assert run.status==('failed' if mutation else 'cancelled')
    assert run.accepted.completed_targets==0
    np.testing.assert_array_equal(run.accepted.mechanical.positions,a.initial.mechanical.positions)


def test_physical_lookahead_single_trial_budget_never_starts_corrector(monkeypatch):
    a=owner(newton_first=True,lookahead=True,backtracks=0)
    original=a._assemble;loaded=[0]
    def inject(state,parameter,origins):
        values=original(state,parameter,origins)
        if parameter>0.:
            loaded[0]+=1
            if loaded[0]==2:return (*values[:2],(1.,1.),*values[3:])
        return values
    monkeypatch.setattr(a,'_assemble',inject)
    run=a.solve()
    assert run.status=='failed' and 'shared trial budget' in run.failure
    assert len(run.diagnostics['backtracks'])==1
    assert 'physical_newton_lookahead' not in run.diagnostics['iteration_trace'][-1]
    assert owner().physical_newton_lookahead is False


def test_physical_lookahead_singular_intermediate_falls_back(monkeypatch):
    a=owner(newton_first=True,lookahead=True)
    original=a._assemble;loaded=[0];original_step=a.context.step;steps=[0]
    def inject(state,parameter,origins):
        values=original(state,parameter,origins)
        if parameter>0.:
            loaded[0]+=1
            if loaded[0]==2:return (*values[:2],(1.,1.),*values[3:])
        return values
    def singular_once(state,r,j):
        if loaded[0]==2 and not steps[0]:
            steps[0]+=1;raise np.linalg.LinAlgError('injected intermediate singularity')
        return original_step(state,r,j)
    monkeypatch.setattr(a,'_assemble',inject);monkeypatch.setattr(a.context,'step',singular_once)
    run=a.solve();assert run.status=='completed',run.failure
    row=next(r for r in run.diagnostics['iteration_trace'] if 'physical_newton_probe' in r)
    assert 'singular intermediate' in row['physical_newton_probe']['lookahead_refusal']
    assert 'physical_newton_lookahead' not in row and row['trial_evaluations']<=9

def test_physical_lookahead_requires_first_probe():
    with pytest.raises(ValueError,match='requires physical Newton first'):owner(lookahead=True)


def test_geometric_merit_reduction_reuses_probe_and_halves(monkeypatch):
    a=owner(newton_first=True,geometric=True)
    original=a._assemble;loaded=[0]
    def inject(state,parameter,origins):
        values=original(state,parameter,origins)
        if parameter>0.:
            loaded[0]+=1
            if loaded[0] in (2,3):return (*values[:2],(1.,1.),*values[3:])
        return values
    monkeypatch.setattr(a,'_assemble',inject)
    run=a.solve();assert run.status=='completed',run.failure
    row=next(r for r in run.diagnostics['iteration_trace'] if 'physical_newton_probe' in r)
    assert row['physical_newton_probe']['next_fraction']==.5 and row['alpha']==.25
    assert row['trial_evaluations']==3
    assert owner().geometric_merit_backtracking is False

@pytest.mark.parametrize('iterations,factor',[(1,1.5),(8,(10/8)**.5),(10,1.),(16,(10/16)**.5),(17,.5)])
def test_proportional_controller_uses_actual_capped_span(monkeypatch,iterations,factor):
    from dataclasses import replace
    controls=AdaptiveCylinderControls(initial_increment=.3,iteration_cost_control=True,proportional_cost_control=True)
    a=owner(adaptive=controls,newton_first=True)
    original=a._solve
    def observed(*args,**kwargs):
        run=original(*args,**kwargs)
        if run.status=='completed':
            diagnostics=dict(run.accepted.diagnostics,iterations=iterations)
            return replace(run,accepted=replace(run.accepted,diagnostics=diagnostics))
        return run
    monkeypatch.setattr(a,'_solve',observed)
    run=a.solve(stop_parameter=.2)
    assert run.status=='segment_completed',run.failure
    row=run.diagnostics['accepted_subincrements'][-1]
    assert row['iteration_cost_factor']==pytest.approx(factor)
    assert row['next_increment']==pytest.approx(.2*factor)
    with pytest.raises(ValueError):AdaptiveCylinderControls(proportional_cost_control=True)


def test_primal_energy_projection_gradient_and_schur():
    a=owner(energy=True,curved=True,load=.01)
    state,values,energy=a._project_elastic(a.initial.mechanical,1.,a.initial.histories)
    r,j,metrics,_,_=values
    direction,slope=a._primal_direction(r,j);full,_=a.context.step(state,r,j)
    kin=a.context.equilibrium
    np.testing.assert_allclose(direction[kin],full[kin],rtol=1e-8,atol=1e-11)
    assert slope<0. and metrics[1]<a.equilibrium_tolerance
    eps=1e-3
    _,_,plus=a._project_elastic(a.context.advance(state,eps*direction),1.,a.initial.histories)
    _,_,minus=a._project_elastic(a.context.advance(state,-eps*direction),1.,a.initial.histories)
    assert (plus[0]-minus[0])/(2*eps)==pytest.approx(slope,rel=1e-5,abs=1e-12)
    assert owner().primal_energy_merit is False


def test_primal_energy_connected_equilibrium_and_roundoff_fallback(monkeypatch):
    a=owner(energy=True);original=a._project_elastic
    def unresolved(*args,**kwargs):
        state,values,_=original(*args,**kwargs);return state,values,(1.,1.,0.)
    monkeypatch.setattr(a,'_project_elastic',unresolved)
    run=a.solve();assert run.status=='completed',run.failure
    assert max(*run.accepted.diagnostics['metrics'],run.accepted.diagnostics['correction'])<=a.equilibrium_tolerance
    rows=run.diagnostics['iteration_trace']
    assert any(r.get('accepted_branch')=='primal_roundoff_residual' for r in rows)
    assert all(r.get('trial_evaluations',0)<=9 for r in rows)
    assert all(r.get('projection_native_assemblies',0)<=2*r.get('trial_evaluations',0) for r in rows)


@pytest.mark.parametrize('mutation',(False,True))
def test_primal_projection_cancel_mutation_rollback(mutation):
    from anyfesolver.control import SolveCancelled
    a=owner(energy=True)
    class Token:
        def raise_if_cancelled(self,stage):
            if stage=='cylinder projected physical assembly':
                if mutation:a.primal_energy_merit=False
                else:raise SolveCancelled('projection cancelled')
    run=a.solve(cancellation_token=Token())
    assert run.status==('failed' if mutation else 'cancelled')
    np.testing.assert_array_equal(run.accepted.mechanical.positions,a.initial.mechanical.positions)


def test_primal_projection_refuses_nonpositive_dual_compliance(monkeypatch):
    a=owner(energy=True);original=a.context.assemble
    def bad(*args,**kwargs):
        values=list(original(*args,**kwargs));j=values[1].copy();i=a.context.compatibility[0];j[i,i]=abs(j[i,i]);values[1]=j;return tuple(values)
    monkeypatch.setattr(a.context,'assemble',bad)
    with pytest.raises(np.linalg.LinAlgError):a._project_elastic(a.initial.mechanical,1.,a.initial.histories)


def test_primal_energy_gap_gate_and_no_descent_refusal(monkeypatch):
    a=owner(energy=True,active=True,clearance=1e-6,load=.1,penalty=1e5,backtracks=0)
    run=a.solve();assert run.status=='failed'
    assert run.diagnostics['backtracks'][0]['reason']=='endpoint_gap'
    assert run.accepted.completed_targets==0
    b=owner(energy=True)
    monkeypatch.setattr(b,'_primal_direction',lambda r,j:(np.zeros(b.context.count),0.))
    run=b.solve();assert run.status=='failed' and 'non-descent' in run.failure
    with pytest.raises(ValueError):owner(energy=True,predictive=True)


def test_primal_energy_quadrature_uncertainty_requires_residual_decrease(monkeypatch):
    a=owner(energy=True);original=a._project_elastic;calls=[0]
    def uncertain(state,parameter,origins,token=None):
        state,values,energy=original(state,parameter,origins,token)
        if parameter>0.:
            calls[0]+=1
            if calls[0]==2:values=(*values[:2],(1.,1.),*values[3:])
        return state,values,(1.-calls[0]*1e-10,1.,1e-8)
    monkeypatch.setattr(a,'_project_elastic',uncertain)
    run=a.solve();assert run.status=='completed',run.failure
    first=next(r for r in run.diagnostics['iteration_trace'] if 'trial_evaluations' in r)
    assert first['trial_evaluations']==2 and first['alpha']==.5
    assert first['accepted_branch']=='primal_roundoff_residual'


def test_primal_armijo_includes_uncertainty_margin(monkeypatch):
    a=owner(energy=True,load=.01);original=a._project_elastic;direction=a._primal_direction;calls=[0];slopes=[]
    def capture(r,j):
        step,slope=direction(r,j);slopes.append(slope);return step,slope
    def boundary(state,parameter,origins,token=None):
        state,values,energy=original(state,parameter,origins,token)
        if parameter>0.:
            calls[0]+=1
            if calls[0]==1:return state,values,(1.,1.,1e-8)
            if calls[0]==2:
                values=(*values[:2],(1.,1.),*values[3:])
                return state,values,(1.-2e-8-.5*abs(1e-4*slopes[-1]),1.,1e-8)
        return state,values,energy
    monkeypatch.setattr(a,'_primal_direction',capture);monkeypatch.setattr(a,'_project_elastic',boundary)
    run=a.solve();assert run.status=='completed',run.failure
    first=next(r for r in run.diagnostics['iteration_trace'] if 'trial_evaluations' in r)
    assert first['trial_evaluations']==2 and first['alpha']==.5


def test_primal_failed_trial_diagnostics_json_serializable(monkeypatch):
    import json
    a=owner(energy=True,backtracks=0);original=a._project_elastic;calls=[0]
    def rejection(state,parameter,origins,token=None):
        state,values,energy=original(state,parameter,origins,token)
        if parameter>0.:
            calls[0]+=1
            energy=(float(calls[0]),1.,0.)
        return state,values,energy
    monkeypatch.setattr(a,'_project_elastic',rejection)
    run=a.solve();assert run.status=='failed'
    assert run.diagnostics['backtracks'][0]['reason']=='energy_merit'
    json.dumps(run.diagnostics)


def test_primal_charged_feasibility_prediction_preserves_budget():
    a=owner(energy=True,active=True,clearance=1e-6,load=.01,penalty=1e5)
    run=a.solve();assert run.status=='completed',run.failure
    rows=run.diagnostics['iteration_trace']
    assert all(r.get('trial_evaluations',0)<=9 for r in rows)
    # Exercise a one-trial refusal and inspect the charged first proposal.
    b=owner(energy=True,active=True,clearance=1e-6,load=.1,penalty=1e5,backtracks=0)
    failed=b.solve();assert failed.status=='failed'
    trials=failed.diagnostics['backtracks'];assert len(trials)==1
    prediction=trials[0]['feasibility_prediction']
    assert 0.<prediction['next_fraction']<=.5*prediction['current_fraction']
    assert failed.accepted.completed_targets==0

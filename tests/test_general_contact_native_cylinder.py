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
from anyfesolver.general_contact.native_retained_cylinder_static import NativeCylinderAnalysis,ContactStages,helical_step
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


def owner(*,iterations=24,targets=(1.,),macros=2,active=False,
          clearance=0.,load=.001,penalty=10000.,curved=False,backtracks=8,stages=None):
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
        equilibrium_tolerance=1e-8,stages=stages)


def first_trials(run):
    return next(r['trials'] for r in run.diagnostics['iteration_trace'] if 'trials' in r)


def test_curvature_swept_accepts_tangent_but_refuses_penetrating_chord(monkeypatch):
    a=owner(active=True);c=a.context;s=a.initial.mechanical
    step=np.zeros(c.count)
    for n in range(1,len(c.node_ids)): step[6*n+1]=.01
    # Reproduce the previous Lipschitz-only bound, with its unchanged budget.
    speed,_=a._swept_bounds(s,step);stack=[(0.,1.)];visits=0
    while stack and visits<=a.maximum_swept_intervals:
        lo,hi=stack.pop();visits+=1
        gap=a._gap(c.advance(s,step*((lo+hi)/2)))
        assert gap>=-a.gap_tolerance
        if gap-speed*(hi-lo)/2 < -a.gap_tolerance:
            mid=(lo+hi)/2;stack.extend(((lo,mid),(mid,hi)))
    assert visits>a.maximum_swept_intervals
    assert a._swept(s,step,a.gap_tolerance,None)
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
    assert a._gap(s)>=-a.gap_tolerance
    assert a._gap(c.advance(s,step))>=-a.gap_tolerance
    assert a._gap(c.advance(s,.5*step)) < -a.gap_tolerance
    assert not a._swept(s,step,a.gap_tolerance,None)


def test_swept_curved_cell_acceleration_and_invalid_bounds(monkeypatch):
    a=owner(curved=True);c=a.context;s=a.initial.mechanical
    step=np.zeros(c.count);step[c.nodal_count:c.nodal_count+3]=[.1,-.2,.3]
    omega=np.linalg.norm(step[c.nodal_count:c.nodal_count+3])
    lift=np.linalg.norm(s.cell_rotations[0,0]@a.contacts[0].reference.half_cell_lift(0,.5))
    speed,acceleration=a._swept_bounds(s,step)
    assert lift>0. and np.isclose(speed,omega*lift)
    assert np.isclose(acceleration,omega**2*lift)
    assert a._swept(s,step,a.gap_tolerance,None)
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
    assert a._swept(s,np.zeros(c.count),a.gap_tolerance,None)
    monkeypatch.setattr(a,'_swept_bounds',lambda start,step:(float('inf'),0.))
    assert not a._swept(s,np.zeros(c.count),a.gap_tolerance,None)
    step[0]=float('nan')
    assert not a._swept(s,step,a.gap_tolerance,None)


def test_connected_two_element_native_solve():
    a=owner(); run=a.solve()
    assert run.status=='completed',(run.failure,run.diagnostics)
    assert run.accepted.completed_targets==1
    assert len(run.accepted.contact)==2
    assert np.linalg.norm(run.accepted.mechanical.cell_rotations-a.initial.mechanical.cell_rotations)>0
    r,j,metrics,_,_=a._assemble(run.accepted.mechanical,1.,run.accepted.histories,a.contacts)
    assert max(metrics)<1e-8
    assert np.linalg.norm(r[a.context.free])<1e-8


def test_connected_active_contact_and_concurrent_refusal():
    a=owner(active=True)
    run=a.solve()
    assert run.status=='completed',(run.failure,run.diagnostics)
    assert sum(c.beam_force_n[0] for c in run.accepted.contact)>0
    assert all(c.minimum_gap_m>=-1e-5 for c in run.accepted.contact)
    with a.native._operation():
        with pytest.raises(ValueError,match='already in use'): a.solve()


def test_continuous_axis_crossing_refused():
    k=kernel(); x=k.reference.coordinates.copy(); x[:,0]=[-1.,0.,1.]
    with pytest.raises(ValueError,match='axis singularity'):
        k.evaluate(x,np.zeros_like(x),np.tile(np.eye(3),(2,1,1)))


def test_failure_rolls_back():
    a=owner(iterations=1); run=a.solve()
    assert run.status=='failed' and run.accepted.completed_targets==0
    np.testing.assert_array_equal(run.accepted.mechanical.positions,a.initial.mechanical.positions)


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


@pytest.mark.parametrize('commit',(1,3))
def test_model_mutation_in_callback_returns_accepted_prefix(commit):
    # Commits: unloaded state, first target, second target.
    a=owner(targets=(.5,1.)); seen=[]
    class Token:
        def raise_if_cancelled(self,stage):
            if stage=='cylinder atomic commit':
                seen.append(stage)
                if len(seen)==commit: a.native.model.mesh.nodes[1].x+=.01
    run=a.solve(cancellation_token=Token())
    assert run.status=='failed' and len(seen)==commit
    if commit==1: assert run.accepted is a.initial
    else: assert run.accepted.completed_targets==1 and run.accepted.diagnostics['parameter']==.5


@pytest.mark.parametrize('name',('native','context'))
def test_replaced_mechanics_in_callback_refused(name):
    # An equal copy is still a different object: the contacts are bound to the first.
    a=owner();other=getattr(owner(),name)
    class Token:
        def raise_if_cancelled(self,stage):
            if stage=='cylinder trial': setattr(a,name,other)
    run=a.solve(cancellation_token=Token())
    assert run.status=='failed' and 'changed' in run.failure
    assert run.accepted.completed_targets==0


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

def test_primal_energy_projection_gradient_and_schur():
    a=owner(curved=True,load=.01)
    state,values,energy=a._project_elastic(a.initial.mechanical,1.,a.initial.histories,a.contacts)
    r,j,metrics,_,_=values
    direction,slope=a._primal_direction(r,j);full,_=a.context.step(state,r,j)
    kin=a.context.equilibrium
    np.testing.assert_allclose(direction[kin],full[kin],rtol=1e-8,atol=1e-11)
    assert slope<0. and metrics[1]<a.equilibrium_tolerance
    eps=1e-3
    _,_,plus=a._project_elastic(a.context.advance(state,eps*direction),1.,a.initial.histories,a.contacts)
    _,_,minus=a._project_elastic(a.context.advance(state,-eps*direction),1.,a.initial.histories,a.contacts)
    assert (plus[0]-minus[0])/(2*eps)==pytest.approx(slope,rel=1e-5,abs=1e-12)


def test_primal_energy_connected_equilibrium_and_roundoff_fallback(monkeypatch):
    a=owner();original=a._project_elastic
    def unresolved(*args,**kwargs):
        state,values,_=original(*args,**kwargs);return state,values,(1.,1.,0.)
    monkeypatch.setattr(a,'_project_elastic',unresolved)
    run=a.solve();assert run.status=='completed',run.failure
    assert max(*run.accepted.diagnostics['metrics'],run.accepted.diagnostics['correction'])<=a.equilibrium_tolerance
    rows=run.diagnostics['iteration_trace']
    accepted=[r['trials'][-1] for r in rows if 'trials' in r]
    assert accepted and all(t['energy_change']==0. and max(t['metrics'])>0. for t in accepted)
    assert all(len(r['trials'])<=9 for r in rows if 'trials' in r)


@pytest.mark.parametrize('mutation',(False,True))
def test_primal_projection_cancel_mutation_rollback(mutation):
    from anyfesolver.control import SolveCancelled
    a=owner()
    class Token:
        def raise_if_cancelled(self,stage):
            if stage=='cylinder trial':
                if mutation:a.stages=ContactStages()
                else:raise SolveCancelled('projection cancelled')
    run=a.solve(cancellation_token=Token())
    assert run.status==('failed' if mutation else 'cancelled')
    np.testing.assert_array_equal(run.accepted.mechanical.positions,a.initial.mechanical.positions)


def test_primal_projection_refuses_nonpositive_dual_compliance(monkeypatch):
    a=owner();original=a.context.assemble
    def bad(*args,**kwargs):
        values=list(original(*args,**kwargs));j=values[1].copy();i=a.context.compatibility[0];j[i,i]=abs(j[i,i]);values[1]=j;return tuple(values)
    monkeypatch.setattr(a.context,'assemble',bad)
    with pytest.raises(np.linalg.LinAlgError):a._project_elastic(a.initial.mechanical,1.,a.initial.histories,a.contacts)


def test_primal_energy_gap_gate_and_no_descent_refusal(monkeypatch):
    a=owner(active=True,clearance=1e-6,load=.1,penalty=1e5,backtracks=0)
    run=a.solve();assert run.status=='failed'
    assert first_trials(run)[0]['refused']=='penetration'
    assert run.accepted.completed_targets==0
    b=owner()
    monkeypatch.setattr(b,'_primal_direction',lambda r,j:(np.zeros(b.context.count),0.))
    run=b.solve();assert run.status=='failed' and 'does not fall' in run.failure


def test_primal_energy_quadrature_uncertainty_requires_residual_decrease(monkeypatch):
    a=owner();original=a._project_elastic;calls=[0]
    def uncertain(state,parameter,origins,contacts):
        state,values,energy=original(state,parameter,origins,contacts)
        if parameter>0.:
            calls[0]+=1
            if calls[0]==2:values=(*values[:2],(1.,1.),*values[3:])
        return state,values,(1.-calls[0]*1e-10,1.,1e-8)
    monkeypatch.setattr(a,'_project_elastic',uncertain)
    run=a.solve();assert run.status=='completed',run.failure
    trials=first_trials(run)
    assert [t['fraction'] for t in trials]==[1.,.5] and trials[0]['refused']=='energy'
    assert abs(trials[1]['energy_change'])<=trials[1]['uncertainty']


def test_primal_armijo_includes_uncertainty_margin(monkeypatch):
    a=owner(load=.01);original=a._project_elastic;direction=a._primal_direction;calls=[0];slopes=[]
    def capture(r,j):
        step,slope=direction(r,j);slopes.append(slope);return step,slope
    def boundary(state,parameter,origins,contacts):
        state,values,energy=original(state,parameter,origins,contacts)
        if parameter>0.:
            calls[0]+=1
            if calls[0]==1:return state,values,(1.,1.,1e-8)
            if calls[0]==2:
                values=(*values[:2],(1.,1.),*values[3:])
                return state,values,(1.-2e-8-.5*abs(1e-4*slopes[-1]),1.,1e-8)
        return state,values,energy
    monkeypatch.setattr(a,'_primal_direction',capture);monkeypatch.setattr(a,'_project_elastic',boundary)
    run=a.solve();assert run.status=='completed',run.failure
    trials=first_trials(run)
    assert [t['fraction'] for t in trials]==[1.,.5] and trials[0]['refused']=='energy'


def test_primal_failed_trial_diagnostics_json_serializable(monkeypatch):
    import json
    a=owner(backtracks=0);original=a._project_elastic;calls=[0]
    def rejection(state,parameter,origins,contacts):
        state,values,energy=original(state,parameter,origins,contacts)
        if parameter>0.:
            calls[0]+=1
            energy=(float(calls[0]),1.,0.)
        return state,values,energy
    monkeypatch.setattr(a,'_project_elastic',rejection)
    run=a.solve();assert run.status=='failed'
    assert first_trials(run)[0]['refused']=='energy'
    json.dumps(run.diagnostics)


def test_exact_touching_is_stiff_but_unloaded():
    k=kernel();x=k.reference.coordinates.copy();x[:,0]=.55
    r=k.evaluate(x,np.zeros_like(x),np.tile(np.eye(3),(2,1,1)))
    assert np.linalg.norm(r.tangent)>0. and not np.any(r.residual) and r.potential_j==0.


def test_helical_step_keeps_a_sliding_node_on_the_circle():
    radius=.255;slide=.05;position=np.array([radius,0.,0.]);step=np.zeros(12)
    step[1]=slide;step[5]=slide/radius;step[6:9]=[.1,.2,.3]
    moved=helical_step(step,2)
    end=position+moved[:3]
    np.testing.assert_allclose(end,radius*np.array([np.cos(slide/radius),np.sin(slide/radius),0.]),atol=1e-16)
    # The straight move leaves the surface by about slide**2/(2*radius), 4.9 mm here.
    assert np.linalg.norm(position+step[:3])-radius>4.8e-3
    np.testing.assert_array_equal(moved[6:],step[6:])  # No turn: unchanged translation.
    # Agrees with the rotation it is defined by, across the small-angle switch.
    for angle in (1e-6,9.99e-4,1.001e-3,.5,1.4):
        turn=angle*np.array([2.,-1.,2.])/3;d=np.array([.3,.4,-.2])
        got=helical_step(np.concatenate((d,turn)),1)[:3]
        points,weights=np.polynomial.legendre.leggauss(12)
        want=sum(.5*w*rotation(.5*(1+p)*turn)@d for p,w in zip(points,weights))
        np.testing.assert_allclose(got,want,atol=2e-15)


def test_helical_advance_keeps_supported_translations():
    a=owner(curved=True);c=a.context;s=a.initial.mechanical
    step=.01*np.sin(np.arange(c.count)+.3);step[list(c.fixed)]=0.
    moved=a._advance(s,step)
    for dof in c.fixed:
        node,axis=divmod(dof,6)
        if axis<3:assert moved.positions[node,axis]==s.positions[node,axis]


def test_swept_bounds_enclose_the_helical_path():
    a=owner(curved=True);c=a.context;s=a.initial.mechanical
    step=.3*np.sin(1.7*np.arange(c.count)+.3);step[list(c.fixed)]=0.;step[6:c.nodal_count:6]=.2
    speed,acceleration=a._swept_bounds(s,step);h=1e-3;fastest=sharpest=0.
    def points(t):
        state=a._advance(s,step*t)
        return np.array([k.centerline(state.positions[n],state.position_low[n],state.cell_rotations[i],cell,x)
            for i,(n,k) in enumerate(zip(c.nodes,a.contacts)) for cell in (0,1) for x in (0.,.3,.5,.8,1.)])
    for t in np.linspace(h,1-h,9):
        before,here,after=points(t-h),points(t),points(t+h)
        fastest=max(fastest,np.max(np.linalg.norm(after-before,axis=1))/(2*h))
        sharpest=max(sharpest,np.max(np.linalg.norm(after-2*here+before,axis=1))/h**2)
    assert .3*speed<fastest<=speed*(1+1e-5)
    assert .1*acceleration<sharpest<=acceleration*(1+1e-4)


def test_swept_path_must_start_within_the_limit(monkeypatch):
    a=owner(curved=True);start=a.initial.mechanical;step=np.zeros(a.context.count);step[6]=1e-6
    assert a._swept(start,step,a.gap_tolerance,None)
    monkeypatch.setattr(a,'_gap',lambda state: -2*a.gap_tolerance if state.positions[1,0]==start.positions[1,0] else 1.)
    assert not a._swept(start,step,a.gap_tolerance,None)


def test_proximity_stiffness_is_normal_semidefinite_and_local():
    k=kernel();x=k.reference.coordinates.copy();low=np.zeros_like(x);frames=np.tile(np.eye(3),(2,1,1))
    x[:,0]=.551
    assert not np.any(k.proximity_stiffness(x,low,frames,.0009))
    m=k.proximity_stiffness(x,low,frames,.0011)
    np.testing.assert_allclose(m,m.T,atol=1e-12);assert np.linalg.eigvalsh(m)[0]>-1e-12
    push=np.zeros(24);push[[0,6,12]]=1.;slide=np.zeros(24);slide[[1,7,13]]=1.
    assert push@m@push==pytest.approx(200.) and slide@m@slide==0.  # 100 N/m2 over 2 m.
    assert not np.any(k.evaluate(x,low,frames).tangent)


def test_direction_goes_downhill_where_energy_is_not_convex():
    a=owner(curved=True,load=.01);h=a.initial.histories
    state,values,_=a._project_elastic(a.initial.mechanical,1.,h,a.contacts);r,j=values[:2]
    dof=6*(len(a.context.node_ids)-1)+1;j=j.copy();j[dof,dof]-=100*np.max(np.abs(np.diag(j)))
    plain=np.zeros(a.context.count);kin=np.array(a.context.equilibrium)
    direction,slope=a._primal_direction(r,j)
    assert np.isfinite(direction).all() and slope<0.
    reduced=np.linalg.solve(j[np.ix_(a.context.free,a.context.free)],-r[a.context.free])
    plain[a.context.free]=reduced
    assert r[kin]@plain[kin]>0.  # The unmodified Newton step would climb.


def test_stages_reach_the_same_equilibrium_and_bind_identity():
    direct=owner(active=True,load=.01,penalty=1e6);staged=owner(active=True,load=.01,penalty=1e6,stages=ContactStages())
    assert direct.identity!=staged.identity
    one,two=direct.solve(),staged.solve()
    assert one.status==two.status=='completed',(one.failure,two.failure)
    np.testing.assert_allclose(one.accepted.mechanical.positions,two.accepted.mechanical.positions,atol=1e-9)
    assert {row['stiffness_factor'] for row in two.diagnostics['iteration_trace']}=={.01,.1,1.}
    np.testing.assert_allclose(sum(c.beam_force_n for c in one.accepted.contact),
        sum(c.beam_force_n for c in two.accepted.contact),atol=1e-7)


def test_equilibrium_beyond_the_penetration_limit_is_refused_with_its_reason():
    # The working limit lets the search reach equilibrium; acceptance does not follow.
    a=owner(active=True,load=1.,penalty=1e3,targets=(1e-4,1.),stages=ContactStages((1.,),.01))
    run=a.solve()
    assert run.status=='failed' and 'exceeds the accepted limit' in run.failure
    assert run.accepted.completed_targets==1 and run.accepted.diagnostics['parameter']==1e-4
    assert min(c.minimum_gap_m for c in run.accepted.contact)>=-a.gap_tolerance


def test_failed_load_step_is_halved_and_bounded(monkeypatch):
    from anyfesolver.general_contact.native_retained_cylinder_static import CylinderNotConverged
    a=owner(stages=ContactStages((1.,),1e-5,2));original=a._equilibrium;seen=[]
    def at_most(largest):
        def solve(state,parameter,origins,stage,trace,token):
            seen.append(parameter);last=max([p for p in seen[:-1] if p in done],default=0.)
            if parameter-last>largest:
                trace.append({});raise CylinderNotConverged('test')
            done.append(parameter);return original(state,parameter,origins,stage,trace,token)
        return solve
    done=[];monkeypatch.setattr(a,'_equilibrium',at_most(.5))
    run=a.solve();assert run.status=='completed',run.failure
    assert seen==[0.,0.,1.,.5,1.,1.]
    seen.clear();done.clear();monkeypatch.setattr(a,'_equilibrium',at_most(.1))
    run=a.solve();assert run.status=='failed' and 'NotConverged' in run.failure
    assert seen==[0.,0.,1.,.5,.25] and run.accepted.completed_targets==0


@pytest.mark.parametrize('bad',((1e-2,),(1.,1.),(.1,.01,1.),(0.,1.),(1,)))
def test_invalid_stages_refused(bad):
    with pytest.raises(ValueError):ContactStages(bad)


def test_working_penetration_and_targets_are_bounded():
    with pytest.raises(ValueError,match='working penetration'):owner(active=True,stages=ContactStages((1.,),1e-6))
    with pytest.raises(ValueError,match='working penetration'):owner(active=True,stages=ContactStages((1.,),.6))
    with pytest.raises(ValueError,match='increasing load'):owner(targets=(1.,.5))

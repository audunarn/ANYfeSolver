"""Bounded development case; prints JSON even when the physical solve fails."""
import json
import os
from math import pi
import numpy as np
from anyfesolver._ge_beam3_centered_reference import CenteredCurvedBeam3ReferenceGeometry
from anyfesolver._ge_beam3_generalized_ellipsoid_section import EllipsoidalGeneralizedSection
from anyfesolver._ge_beam3_native_definition import NativeBeamDefinition
from anyfesolver._ge_beam3_native_generalized_element import NativeGeneralizedStaticElement
from anyfesolver._ge_beam3_native_generalized_loading import DistributedPattern
from anyfesolver._ge_beam3_native_line_loading import LinePattern
from anyfesolver._ge_beam3_retained_nodal_loading import NodalDeadForces,Program
from anyfesolver.boundary import BoundaryCondition
from anyfesolver.general_contact.native_retained_cylinder import NativeRetainedCylinder
from anyfesolver.general_contact.native_retained_cylinder_static import NativeCylinderAnalysis,AdaptiveCylinderControls


def analysis(elements=24, *, targets=None, predictive_contact=False,predictive_replacement=False,adaptive_controls=None):
    if type(elements) is not int or not 2<=elements<=24:
        raise ValueError('development mesh must respect default native capacity, 2..24')
    radius=.005; E=1e8; nu=.3; density=1100.; G=E/(2*(1+nu))
    area=pi*radius**2; inertia=pi*radius**4/4; polar=2*inertia
    # Solid circular effective elastic rod; shear factor 6(1+nu)/(7+6nu).
    shear=6*(1+nu)/(7+6*nu)
    stiffness=np.diag([E*area,shear*G*area,shear*G*area,G*polar,E*inertia,E*inertia])
    section=EllipsoidalGeneralizedSection(stiffness,np.eye(6),1e30,1.)
    mass=np.diag([density*area]*3+[density*polar,density*inertia,density*inertia])
    theta=np.linspace(0.,2*pi,2*elements+1)
    h=pi/elements
    midpoint_radius=.505*(np.cos(h)+1/np.cos(h))/2
    positions=np.array([[(.505 if i%2==0 else midpoint_radius)*np.cos(t),
        (.505 if i%2==0 else midpoint_radius)*np.sin(t),.04*t/(2*pi)] for i,t in enumerate(theta)])
    frames=[]
    for i,t in enumerate(theta):
        planar_derivative=.505*(np.tan(h) if i%2==0 else np.sin(h))
        tangent=np.array([-planar_derivative*np.sin(t),planar_derivative*np.cos(t),.04/(2*elements)])
        tangent/=np.linalg.norm(tangent)
        second=np.array([np.cos(t),np.sin(t),0.])
        frames.append(np.column_stack((tangent,second,np.cross(tangent,second))))
    definitions=[]; contacts=[]
    for i in range(elements):
        ref=CenteredCurvedBeam3ReferenceGeometry(positions[2*i:2*i+3],np.array(frames[2*i:2*i+3]))
        element=NativeGeneralizedStaticElement(i+1,tuple(range(2*i+1,2*i+4)),ref,section,order=4)
        definitions.append(NativeBeamDefinition.capture(element,mass))
        contacts.append(NativeRetainedCylinder(i+1,ref,rope_radius_m=radius,cylinder_radius_m=.5,
            line_stiffness_n_per_m2=1e7,tolerances=(1e-9,1e-7,1e-4),maximum_intervals=256))
    root=BoundaryCondition('clamped',[1],{k:0. for k in ('ux','uy','uz','rx','ry','rz')})
    program=Program(tuple(float(x) for x in np.linspace(.0625,1.,16)) if targets is None else targets,
        DistributedPattern(LinePattern(()),()),NodalDeadForces(((2*elements+1,10.,0.,0.),)))
    return NativeCylinderAnalysis(tuple(definitions),(root,),program,tuple(contacts),
        gap_tolerance_m=1e-5,equilibrium_tolerance=1e-7,maximum_swept_intervals=128,
        predictive_contact=predictive_contact,predictive_replacement=predictive_replacement,
        adaptive_controls=adaptive_controls)


def report(owner,run):
    state=run.accepted.mechanical
    points=[]
    for i,(nodes,kernel) in enumerate(zip(owner.context.nodes,owner.contacts)):
        for cell in (0,1):
            for t in np.linspace(0.,1.,9)[:-1]:
                points.append(kernel.centerline(state.positions[nodes],state.position_low[nodes],state.cell_rotations[i],cell,float(t)))
    points.append(state.positions[-1]+state.position_low[-1])
    force=sum((c.beam_force_n for c in run.accepted.contact),np.zeros(3))
    moment=sum((c.beam_moment_nm for c in run.accepted.contact),np.zeros(3))
    initial_gap=min(c.minimum_gap_m for c in owner.initial.contact)
    final_gap=min(c.minimum_gap_m for c in run.accepted.contact)
    balance=None
    if 'full_nodal_residual' in run.accepted.diagnostics:
        residual=np.array(run.accepted.diagnostics['full_nodal_residual']).reshape(-1,6)
        reaction=np.zeros_like(residual)
        for slot in owner.context.fixed: reaction.flat[slot]=residual.flat[slot]
        load=np.array([10.*run.accepted.diagnostics.get('parameter',0.),0.,0.])
        force_error=np.sum(reaction[:,:3],axis=0)+force+load
        moment_error=np.sum(reaction[:,3:]+np.cross(state.positions+state.position_low,reaction[:,:3]),axis=0)+moment+np.cross(state.positions[-1]+state.position_low[-1],load)
        balance=dict(support_force_n=np.sum(reaction[:,:3],axis=0).tolist(),
            support_moment_about_origin_nm=np.sum(reaction[:,3:]+np.cross(state.positions+state.position_low,reaction[:,:3]),axis=0).tolist(),
            force_balance_n=force_error.tolist(),moment_balance_nm=moment_error.tolist())
    return dict(profile=run.profile,status=run.status,failure=run.failure,
        owner_identity=owner.identity,effective_controls=dict(predictive_contact=owner.predictive_contact,
            predictive_replacement=owner.predictive_replacement,
            adaptive=None if owner.adaptive_controls is None else dict(owner.adaptive_controls.__dict__)),
        engineering_accepted=False,mesh_elements=len(owner.contacts),originally_proposed_48_elements='not run: default native capacity24',
        deadline_scale=os.environ.get('ANYSOLVER_GE_BEAM3_DEADLINE_SCALE','1'),
        completed_targets=run.accepted.completed_targets,target_force_n=10.,
        accepted_force_n=10.*run.accepted.diagnostics.get('parameter',0.),
        reference_geometry='C1 tangent quadratic helix approximation; exact endpoint radius and z; outward midside geometry approximation',
        midpoint_radial_reference_error_m=.505*(np.cos(pi/len(owner.contacts))+1/np.cos(pi/len(owner.contacts)))/2-.505,
        conservative_parametric_reference_error_bound_m=(.505*(np.cos(pi/len(owner.contacts))+1/np.cos(pi/len(owner.contacts)))/2-.505+
            np.sqrt(2)*.505*(pi/len(owner.contacts))**3/(9*np.sqrt(3))),
        analytic_reference_clearance_m=0.,initial_interpolated_gap_lower_m=initial_gap,
        accepted_gap_lower_m=final_gap,load_change_in_gap_lower_m=final_gap-initial_gap,
        initial_penalty_energy_j=sum(c.potential_j for c in owner.initial.contact),
        accepted_penalty_energy_j=sum(c.potential_j for c in run.accepted.contact),
        contact_force_on_rope_n=force.tolist(),contact_force_on_cylinder_n=(-force).tolist(),
        contact_moment_on_rope_nm=moment.tolist(),contact_moment_on_cylinder_nm=(-moment).tolist(),
        diagnostics=run.accepted.diagnostics,equilibrium_balance=balance,last_trial_diagnostics=run.diagnostics,centerline_m=np.array(points).tolist(),
        self_contact='not modeled; deformed tube self-separation has not been certified; full-wrap engineering acceptance withheld')


def main():
    try:
        owner=analysis(predictive_contact=True,predictive_replacement=True,
            adaptive_controls=AdaptiveCylinderControls())
        run=owner.solve(); result=report(owner,run)
    except Exception as error:
        result=dict(status='failed',failure=type(error).__name__+': '+str(error),engineering_accepted=False,
            integration_diagnostics=getattr(error,'integration_diagnostics',None))
    print(json.dumps(result,indent=2))
    return 0 if result['status']=='completed' else 1


if __name__=='__main__': raise SystemExit(main())

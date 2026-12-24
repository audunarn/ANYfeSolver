"""Native rope contact and explicitly one-way elastic cantilever pole recovery."""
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

TARGET_FORCE_N=1000.
CONTACT_HEIGHT_M=4.5


def reference_geometry():
    """6 straight +12 C1 quadratic arc +6 straight elements; 1 m tangent legs."""
    radius=.255;points=[];tangents=[]
    for x in np.linspace(1.,0.,13):
        points.append([x,radius,CONTACT_HEIGHT_M]);tangents.append([-1.,0.,0.])
    angles=np.linspace(pi/2,3*pi/2,25);half_angle=pi/24
    mid_radius=radius*(np.cos(half_angle)+1/np.cos(half_angle))/2
    for i,angle in enumerate(angles[1:],1):
        radial=radius if i%2==0 else mid_radius
        points.append([radial*np.cos(angle),radial*np.sin(angle),CONTACT_HEIGHT_M])
        tangents.append([-np.sin(angle),np.cos(angle),0.])
    # Exact tangent-join coordinates avoid a floating sin/cos endpoint offset.
    points[-1]=[0.,-radius,CONTACT_HEIGHT_M];tangents[-1]=[1.,0.,0.]
    for x in np.linspace(0.,1.,13)[1:]:
        points.append([x,-radius,CONTACT_HEIGHT_M]);tangents.append([1.,0.,0.])
    second=np.array([0.,0.,1.])
    frames=np.array([np.column_stack((t,second,np.cross(t,second))) for t in tangents])
    return np.array(points),frames


def analysis(*,targets=None):
    points,frames=reference_geometry();radius=.005;E=1e8;nu=.3;density=1100.
    G=E/(2*(1+nu));area=pi*radius**2;inertia=pi*radius**4/4;polar=2*inertia
    shear=6*(1+nu)/(7+6*nu)
    section=EllipsoidalGeneralizedSection(np.diag([E*area,shear*G*area,shear*G*area,
        G*polar,E*inertia,E*inertia]),np.eye(6),1e30,1.)
    mass=np.diag([density*area]*3+[density*polar,density*inertia,density*inertia])
    definitions=[];contacts=[]
    for i in range(24):
        ref=CenteredCurvedBeam3ReferenceGeometry(points[2*i:2*i+3],frames[2*i:2*i+3])
        element=NativeGeneralizedStaticElement(i+1,tuple(range(2*i+1,2*i+4)),ref,section,order=4)
        definitions.append(NativeBeamDefinition.capture(element,mass))
        contacts.append(NativeRetainedCylinder(i+1,ref,rope_radius_m=radius,cylinder_radius_m=.25,
            line_stiffness_n_per_m2=1e9,tolerances=(1e-9,1e-7,1e-4),maximum_intervals=256))
    anchor=BoundaryCondition('external upper-right clamp',[1],{k:0. for k in ('ux','uy','uz','rx','ry','rz')})
    program=Program(tuple(float(x) for x in np.linspace(.0625,1.,16)) if targets is None else targets,
        DistributedPattern(LinePattern(()),()),NodalDeadForces(((49,TARGET_FORCE_N,0.,0.),)))
    return NativeCylinderAnalysis(tuple(definitions),(anchor,),program,tuple(contacts),
        gap_tolerance_m=1e-5,equilibrium_tolerance=1e-7,maximum_swept_intervals=128,
        predictive_contact=False,predictive_replacement=False,
        adaptive_controls=AdaptiveCylinderControls(initial_increment=1e-7,
            iteration_cost_control=True,secant_initializer=False,proportional_cost_control=True),
        physical_newton_first=True,physical_newton_lookahead=False,geometric_merit_backtracking=True,primal_energy_merit=True)


def pole_response(force_n,moment_about_origin_nm,*,heights=None):
    """Exact small-displacement Euler–Bernoulli beam, not a shell or FE mesh.

    Applied wrench acts at (0,0,4.5); input moment is about global origin.
    At the load level section results use the lower-side limit. Surface normal
    stress is positive in axial tension; transverse shear stress is not recovered.
    """
    force=np.asarray(force_n,dtype=float);moment=np.asarray(moment_about_origin_nm,dtype=float)
    if force.shape!=(3,) or moment.shape!=(3,) or not np.isfinite([force,moment]).all():
        raise ValueError('finite 3-vector pole wrench required')
    height=5.;a=CONTACT_HEIGHT_M;outer=.5;inner=.48;E=210e9;nu=.3;G=E/(2*(1+nu))
    area=pi*(outer**2-inner**2)/4;inertia=pi*(outer**4-inner**4)/64;polar=2*inertia
    couple=moment-np.cross([0.,0.,a],force)
    z=np.linspace(0.,height,101) if heights is None else np.asarray(heights,dtype=float)
    if z.ndim!=1 or not np.isfinite(z).all() or np.any((z<0.)|(z>height)):
        raise ValueError('pole heights must lie in [0,5] m')
    bending_force=np.where(z<=a,z*z*(3*a-z),a*a*(3*z-a))/(6*E*inertia)
    bending_couple=np.where(z<=a,z*z,a*(2*z-a))/(2*E*inertia)
    slope_force=np.where(z<=a,z*(2*a-z),a*a)/(2*E*inertia)
    slope_couple=np.minimum(z,a)/(E*inertia)
    displacement=np.column_stack((force[0]*bending_force+couple[1]*bending_couple,
        force[1]*bending_force-couple[0]*bending_couple,force[2]*np.minimum(z,a)/(E*area)))
    rotations=np.column_stack((-force[1]*slope_force+couple[0]*slope_couple,
        force[0]*slope_force+couple[1]*slope_couple,couple[2]*np.minimum(z,a)/(G*polar)))
    below=z<=a
    section_force=np.where(below[:,None],force,np.zeros(3))
    section_moment=np.where(below[:,None],couple+np.cross(np.column_stack((0*z,0*z,a-z)),force),np.zeros(3))
    angles=np.linspace(0.,2*pi,73);x=outer/2*np.cos(angles);y=outer/2*np.sin(angles)
    normal=section_force[:,2,None]/area+(section_moment[:,0,None]*y-section_moment[:,1,None]*x)/inertia
    bending_amplitude=np.linalg.norm(section_moment[:,:2],axis=1)*outer/(2*inertia)
    axial=section_force[:,2]/area
    base_moment=couple+np.cross([0.,0.,a],force)
    return dict(model='analytical Euler-Bernoulli hollow circular cantilever; one-way wrench transfer',
        coupling='fixed cylinder rope solve; pole motion does not feed back into contact',
        outer_diameter_m=outer,inner_diameter_m=inner,wall_thickness_m=.01,height_m=height,
        E_pa=E,nu=nu,density_kg_per_m3=7850.,fy_reference_pa=355e6,
        area_m2=area,second_moment_m4=inertia,polar_moment_m4=polar,
        applied_force_n=force.tolist(),applied_moment_about_origin_nm=moment.tolist(),
        applied_couple_at_contact_height_nm=couple.tolist(),load_height_m=a,
        base_reaction_force_n=(-force).tolist(),base_reaction_moment_nm=(-base_moment).tolist(),
        z_m=z.tolist(),centerline_displacement_m=displacement.tolist(),rotation_rad=rotations.tolist(),
        section_force_n=section_force.tolist(),section_moment_nm=section_moment.tolist(),
        surface_angle_rad=angles.tolist(),surface_axial_stress_pa=normal.tolist(),
        maximum_tensile_axial_stress_pa=(axial+bending_amplitude).tolist(),
        minimum_axial_stress_pa=(axial-bending_amplitude).tolist(),
        torsional_surface_shear_pa=(section_moment[:,2]*outer/(2*polar)).tolist(),
        transverse_shear_stress='not recovered',local_contact_stress='not modeled',
        plasticity_buckling_and_code_capacity='not assessed; fy is a reference only')


def report(owner,run):
    accepted=run.accepted;s=accepted.mechanical;parameter=accepted.diagnostics.get('parameter',0.)
    rope_force=sum((w.beam_force_n for w in accepted.contact),np.zeros(3))
    rope_moment=sum((w.beam_moment_nm for w in accepted.contact),np.zeros(3))
    points=[]
    for i,(nodes,kernel) in enumerate(zip(owner.context.nodes,owner.contacts)):
        for cell in (0,1):
            points.extend(kernel.centerline(s.positions[nodes],s.position_low[nodes],s.cell_rotations[i],cell,float(t))
                for t in np.linspace(0.,1.,9)[:-1])
    points.append(s.positions[-1]+s.position_low[-1])
    balance=None
    if 'full_nodal_residual' in accepted.diagnostics:
        residual=np.array(accepted.diagnostics['full_nodal_residual']).reshape(-1,6);reaction=np.zeros_like(residual)
        for slot in owner.context.fixed:reaction.flat[slot]=residual.flat[slot]
        load=np.array([TARGET_FORCE_N*parameter,0.,0.])
        support_force=sum(reaction[:,:3]);support_moment=sum(reaction[:,3:]+np.cross(s.positions+s.position_low,reaction[:,:3]))
        balance=dict(support_force_n=support_force.tolist(),support_moment_about_origin_nm=support_moment.tolist(),
            force_balance_n=(support_force+rope_force+load).tolist(),
            moment_balance_nm=(support_moment+rope_moment+np.cross(s.positions[-1]+s.position_low[-1],load)).tolist())
    return dict(status=run.status,failure=run.failure,owner_identity=owner.identity,engineering_accepted=False,
        target_force_n=TARGET_FORCE_N,accepted_force_n=TARGET_FORCE_N*parameter,completed_targets=accepted.completed_targets,
        mesh_elements=24,geometry='upper-right external clamp; 1m tangent leg; left180deg C1 wrap; 1m right pull leg; z4.5m',
        rope=dict(diameter_m=.01,E_pa=1e8,nu=.3,material='effective elastic rod, not calibrated wire rope',
            nominal_1kn_axial_strain=TARGET_FORCE_N/(1e8*pi*.005**2)),
        reference_arc_midpoint_error_m=.255*(np.cos(pi/24)+1/np.cos(pi/24))/2-.255,
        initial_gap_lower_m=min(w.minimum_gap_m for w in owner.initial.contact),
        accepted_gap_lower_m=min(w.minimum_gap_m for w in accepted.contact),
        initial_penalty_energy_j=sum(w.potential_j for w in owner.initial.contact),
        accepted_penalty_energy_j=sum(w.potential_j for w in accepted.contact),
        penalty_n_per_m2=1e9,gap_tolerance_m=owner.gap_tolerance,equilibrium_tolerance=owner.equilibrium_tolerance,
        deadline_scale=os.environ.get('ANYSOLVER_GE_BEAM3_DEADLINE_SCALE','1'),
        adaptive_controls=dict(owner.adaptive_controls.__dict__),
        primal_energy_merit=owner.primal_energy_merit,
        geometric_merit_backtracking=owner.geometric_merit_backtracking,
        physical_newton_first=owner.physical_newton_first,
        physical_newton_lookahead=owner.physical_newton_lookahead,
        predictive_contact=owner.predictive_contact,predictive_replacement=owner.predictive_replacement,
        contact_force_on_rope_n=rope_force.tolist(),contact_moment_on_rope_about_origin_nm=rope_moment.tolist(),
        pole=pole_response(-rope_force,-rope_moment),equilibrium_balance=balance,
        diagnostics=accepted.diagnostics,last_trial_diagnostics=run.diagnostics,centerline_m=np.array(points).tolist(),
        limitations='one-way global pole bending only; external anchor; no gravity/friction/self-contact/local indentation; no engineering acceptance')


def main():
    from anyfesolver._ge_beam3_operator_validation_scope import operator_validation_scope
    try:
        with operator_validation_scope():
            owner=analysis();run=owner.solve();result=report(owner,run)
    except Exception as error:
        result=dict(status='failed',failure=type(error).__name__+': '+str(error),engineering_accepted=False,
            integration_diagnostics=getattr(error,'integration_diagnostics',None))
    print(json.dumps(result,indent=2));return 0 if result['status']=='completed' else 1


if __name__=='__main__':raise SystemExit(main())

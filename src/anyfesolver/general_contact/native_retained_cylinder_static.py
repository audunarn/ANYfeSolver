"""Connected native B3-GE retained-coordinate cylinder development owner.

No public admission, restart, dynamics, friction or self-contact. Every element
must bind one cylinder work kernel; all native retained coordinates are solved.
"""
from dataclasses import dataclass
from math import fsum
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
import subprocess
import numpy as np
from anyfesolver.control import SolveCancelled, cancellation_safe_point
from anyfesolver._ge_beam3_native_analysis import NativeBeamAnalysis
from anyfesolver._ge_beam3_native_definition import NativeBeamDefinition
from anyfesolver._ge_beam3_native_generalized_element import NativeGeneralizedStaticElement
from anyfesolver._ge_beam3_retained_nodal_loading import Context, Program
from anyfesolver._ge_beam3_generalized_static_boundary import spatial_jacobian
from anyfesolver._ge_beam3_p5.algebra import skew,log_rotation
from anyfesolver._ge_beam3_p5_seeded.core import sha
from .native_retained_cylinder import NativeRetainedCylinder

PROFILE='NATIVE_B3_GE_CONNECTED_CYLINDER_ENVELOPE_STATIC_DEV_V1'
PREDICTOR_BASIS='native_conservative_exp_chart_hessian_v1'


@dataclass(frozen=True)
class AdaptiveCylinderControls:
    """Owner subincrements, distinct from the native program target budget."""
    initial_increment: float=1e-5
    minimum_increment: float=1e-9
    growth: float=2.
    maximum_subincrements: int=256
    maximum_attempts: int=512
    iteration_cost_control: bool=False
    secant_initializer: bool=False
    proportional_cost_control: bool=False

    def __post_init__(self):
        if (any(type(v) is not float or not np.isfinite(v) or v<=0.
                for v in (self.initial_increment,self.minimum_increment,self.growth)) or
            self.minimum_increment>self.initial_increment or not 1.<=self.growth<=2. or
            type(self.maximum_subincrements) is not int or not 1<=self.maximum_subincrements<=256 or
            type(self.maximum_attempts) is not int or not 1<=self.maximum_attempts<=512 or
            type(self.iteration_cost_control) is not bool or type(self.secant_initializer) is not bool or
            type(self.proportional_cost_control) is not bool or (self.proportional_cost_control and not self.iteration_cost_control)):
            raise ValueError('bounded explicit adaptive cylinder controls required')


@dataclass(frozen=True)
class CylinderAccepted:
    mechanical: object
    histories: tuple
    completed_targets: int
    contact: tuple
    diagnostics: dict


@dataclass(frozen=True)
class CylinderRun:
    status: str
    accepted: CylinderAccepted
    failure: str | None
    profile: str=PROFILE
    diagnostics: dict | None=None


class NativeCylinderAnalysis:
    def __init__(self, definitions, boundaries, program, contacts, *,
                 gap_tolerance_m=1e-5, equilibrium_tolerance=1e-8,
                 maximum_swept_intervals=128, predictive_contact=False,predictive_replacement=False,
                 adaptive_controls=None,physical_newton_first=False,physical_newton_lookahead=False,geometric_merit_backtracking=False,primal_energy_merit=False):
        if (type(definitions) is not tuple or not definitions or
                any(type(d) is not NativeBeamDefinition for d in definitions)):
            raise TypeError('exact native definitions required')
        if type(program) is not Program:
            raise TypeError('exact native nodal dead-force program required')
        if (type(contacts) is not tuple or len(contacts)!=len(definitions) or
                any(type(c) is not NativeRetainedCylinder for c in contacts)):
            raise TypeError('one exact cylinder kernel per native element required')
        if any(type(v) not in (int,float) or not np.isfinite(v) or v<=0
               for v in (gap_tolerance_m,equilibrium_tolerance)):
            raise ValueError('positive finite tolerances required')
        if type(maximum_swept_intervals) is not int or maximum_swept_intervals<1:
            raise ValueError('bounded swept intervals required')
        if type(predictive_contact) is not bool: raise ValueError('explicit predictive-contact control')
        if type(primal_energy_merit) is not bool:raise ValueError('explicit primal energy control')
        if primal_energy_merit and (predictive_contact or physical_newton_lookahead or (adaptive_controls is not None and adaptive_controls.secant_initializer)):
            raise ValueError('primal energy requires no predictive, lookahead or secant initializer')
        if type(geometric_merit_backtracking) is not bool:raise ValueError('explicit geometric backtracking control')
        if type(physical_newton_first) is not bool: raise ValueError('explicit physical-Newton-first control')
        if type(physical_newton_lookahead) is not bool: raise ValueError('explicit physical-Newton-lookahead control')
        if physical_newton_lookahead and not physical_newton_first:raise ValueError('lookahead requires physical Newton first')
        if type(predictive_replacement) is not bool or (predictive_replacement and not predictive_contact):
            raise ValueError('replacement predictor requires explicit predictive contact')
        if adaptive_controls is not None:
            if type(adaptive_controls) is not AdaptiveCylinderControls:
                raise TypeError('exact adaptive cylinder controls required')
            adaptive_controls.__post_init__()
            if any(v<=0. for v in program.targets) or any(b<=a for a,b in zip(program.targets,program.targets[1:])):
                raise ValueError('adaptive cylinder requires positive increasing requested targets')
        # No unimplemented distributed/follower/couple loading in this owner.
        if program.pattern.line.rows or program.pattern.couples:
            raise ValueError('cylinder owner supports nodal dead forces only')
        self.native=NativeBeamAnalysis(definitions,boundaries,retained_refinement=True)
        self.context=Context(self.native.model,program)
        self.program=program; self.contacts=contacts
        for (eid,element),contact in zip(self.context.elements,contacts):
            if (type(element) is not NativeGeneralizedStaticElement or eid!=contact.element_id or
                sha(element.operator.reference.canonical_data())!=sha(contact.reference.canonical_data())):
                raise ValueError('cylinder kernel does not bind native element')
        common={(c.radius,c.cylinder_radius) for c in contacts}
        if len(common)!=1: raise ValueError('one fixed cylinder and constant rope radius required')
        self.gap_tolerance=float(gap_tolerance_m)
        self.equilibrium_tolerance=float(equilibrium_tolerance)
        self.maximum_swept_intervals=maximum_swept_intervals
        self.predictive_contact=predictive_contact
        self.predictive_replacement=predictive_replacement
        self.primal_energy_merit=primal_energy_merit
        self.geometric_merit_backtracking=geometric_merit_backtracking
        self.physical_newton_first=physical_newton_first
        self.physical_newton_lookahead=physical_newton_lookahead
        self.adaptive_controls=adaptive_controls
        self.identity=self._identity()
        state=self.context.initial
        contact=self._contact(state.mechanical)
        if min(c.minimum_gap_m for c in contact)<-self.gap_tolerance:
            raise ValueError('initial native cylinder penetration exceeds tolerance')
        self.initial=CylinderAccepted(state.mechanical,state.histories,0,contact,
            dict(reference_is_contact_equilibrated=False))
        self.initial_identity=sha(self.initial)
        self._continuation_state=None
        self._accepted_issued=set()
        self._solve_started=False
        package=Path(__file__).parents[1]
        source_names=('general_contact/native_retained_cylinder_static.py','general_contact/native_retained_cylinder.py',
            '_ge_beam3_native_analysis.py','_ge_beam3_native_definition.py','_ge_beam3_native_generalized_element.py',
            '_ge_beam3_retained_nodal_loading.py','_ge_beam3_retained_generalized_state.py',
            '_ge_beam3_generalized_static_boundary.py','_native_retained_step.py','_ge_beam3_retained_generalized.py',
            '_ge_beam3_generalized_cell.py','_ge_beam3_p5/algebra.py')
        try:
            revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parents[3],
                text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):revision=None
        self._source_identity=dict(git_head=revision,
            source_sha256={name:sha256((package/name).read_bytes()).hexdigest() for name in source_names},
            numpy_version=np.__version__)
        self._source_identity_digest=sha(self._source_identity)

    def _identity(self):
        return sha(dict(contacts=[c.signature() for c in self.contacts],
            gap=self.gap_tolerance,equilibrium=self.equilibrium_tolerance,
            swept=self.maximum_swept_intervals,predictive=self.predictive_contact,
            replacement=self.predictive_replacement,
            primal_energy_merit=self.primal_energy_merit,
            geometric_merit_backtracking=self.geometric_merit_backtracking,
            physical_newton_first=self.physical_newton_first,
            physical_newton_lookahead=self.physical_newton_lookahead,
            replacement_basis=PREDICTOR_BASIS if self.predictive_replacement else None,
            adaptive=self.adaptive_controls,program=self.program))

    def _guard(self):
        self.native._guard(); self.context.guard()
        for c in self.contacts: c.guard()
        if self._identity()!=self.identity: raise ValueError('frozen cylinder owner changed')
        if hasattr(self,'_source_identity_digest') and sha(self._source_identity)!=self._source_identity_digest:
            raise ValueError('frozen cylinder source identity changed')

    def _contact(self,state):
        self._guard()
        return tuple(c.evaluate(state.positions[nodes],state.position_low[nodes],state.cell_rotations[i])
            for i,(nodes,c) in enumerate(zip(self.context.nodes,self.contacts)))

    def _gaps(self,state):
        self._guard()
        return [c.minimum_gap(state.positions[nodes],state.position_low[nodes],state.cell_rotations[i])
            for i,(nodes,c) in enumerate(zip(self.context.nodes,self.contacts))]

    def _assemble(self,state,parameter,origins):
        self._guard()
        r,j,_,responses,_=self.context.assemble(state,parameter,origins)
        if any(sha(response.history)!=sha(origin) for response,origin in zip(responses,origins)):
            raise ValueError('plastic section response unsupported by elastic cylinder route')
        contacts=self._contact(state)
        for slots,work in zip(self.context.slots,contacts):
            r[slots]+=work.residual
            j[np.ix_(slots,slots)]+=spatial_jacobian(work.residual,work.tangent)
        scaled=r/self.context.scale
        metrics=(float(np.linalg.norm(scaled[self.context.equilibrium])),
                 float(np.linalg.norm(scaled[self.context.compatibility])))
        return r,j,metrics,responses,contacts

    def _project_elastic(self,state,parameter,origins,token=None):
        """Stationary maximum in elastic dual resultants; two native assemblies."""
        cancellation_safe_point(token,'cylinder elastic projection');self._guard()
        r,j,_,responses,_=self.context.assemble(state,parameter,origins)
        if any(sha(v.history)!=sha(o) for v,o in zip(responses,origins)):
            raise ValueError('elastic projection requires unchanged virgin histories')
        change=np.zeros(self.context.count)
        for i in range(len(self.contacts)):
            slots=np.arange(self.context.nodal_count+24*i+6,self.context.nodal_count+24*i+24)
            block=j[np.ix_(slots,slots)]
            if not np.allclose(block,block.T,rtol=0.,atol=64*np.finfo(float).eps*max(1.,np.max(np.abs(block)))):
                raise ValueError('elastic dual compliance symmetry required')
            np.linalg.cholesky(-block) # No floor or regularization.
            change[slots]=-np.linalg.solve(block,r[slots])
        projected=self.context.advance(state,change)
        cancellation_safe_point(token,'cylinder projected physical assembly');self._guard()
        values=self._assemble(projected,parameter,origins)
        if values[2][1]>self.equilibrium_tolerance:
            raise ValueError('elastic resultant stationarity projection failed')
        terms=[*(v.potential for v in values[3]),*(v.potential_j for v in values[4]),
               -self.context.nodal_work(projected,parameter)]
        energy=fsum(terms);scale=fsum(abs(v) for v in terms)
        if not np.isfinite([energy,scale]).all():raise ValueError('finite primal energy required')
        integration_error=fsum(v.estimated_errors[0] for v in values[4])
        return projected,values,(energy,scale,integration_error)

    def _primal_direction(self,r,j):
        """True Exp-chart Schur Hessian on free kinematics, not mixed minimization."""
        c=self.context;h=j.copy()
        angular=[6*n+3 for n in range(len(c.node_ids))]
        angular.extend(c.nodal_count+24*i+3*k for i in range(len(self.contacts)) for k in (0,1))
        for first in angular:h[first:first+3,first:first+3]+=.5*skew(r[first:first+3])
        kin=np.array(c.equilibrium);reduced=h[np.ix_(kin,kin)].copy()
        for i in range(len(self.contacts)):
            dual=np.arange(c.nodal_count+24*i+6,c.nodal_count+24*i+24)
            reduced-=h[np.ix_(kin,dual)]@np.linalg.solve(h[np.ix_(dual,dual)],h[np.ix_(dual,kin)])
        direction=np.zeros(c.count);direction[kin]=np.linalg.solve(reduced,-r[kin])
        slope=float(r[kin]@direction[kin])
        if not np.isfinite(direction).all() or not np.isfinite(slope):raise ValueError('finite primal Newton direction required')
        return direction,slope

    def _swept_bounds(self,start,step):
        # Linear half-cell endpoints plus Exp(t*omega) reference lift.
        speed=0.;acceleration=0.
        for i,(nodes,c) in enumerate(zip(self.context.nodes,self.contacts)):
            translations=max(np.linalg.norm(step[6*n:6*n+3]) for n in nodes)
            first=self.context.nodal_count+24*i
            angular=[np.linalg.norm(step[first+3*k:first+3*k+3]) for k in (0,1)]
            lifts=[np.linalg.norm(start.cell_rotations[i,k]@c.reference.half_cell_lift(k,.5)) for k in (0,1)]
            rotations=max(w*l for w,l in zip(angular,lifts))
            speed=max(speed,float(translations+rotations))
            acceleration=max(acceleration,float(max(w*w*l for w,l in zip(angular,lifts))))
        return speed,acceleration

    def _swept(self,start,step,cancellation_token):
        self._guard()
        if not np.isfinite(step).all(): return False
        speed,acceleration=self._swept_bounds(start,step)
        if not np.isfinite((speed,acceleration)).all(): return False
        excluded=self.contacts[0].radius+self.contacts[0].cylinder_radius
        # Floating allowances, not a directed-rounding proof. Inflate kinematic
        # bounds and subtract gap/curvature arithmetic allowance conservatively.
        eps=256*np.finfo(float).eps
        speed+=eps*max(excluded,speed)
        acceleration+=eps*max(excluded,acceleration)
        cache={}
        def gap_at(t):
            if t not in cache:
                cache[t]=min(self._gaps(self.context.advance(start,step*t)))
            return cache[t]
        stack=[(0.,1.)]; visits=0
        while stack:
            cancellation_safe_point(cancellation_token,'cylinder swept path')
            self._guard()
            a,b=stack.pop(); visits+=1
            if visits>self.maximum_swept_intervals: return False
            gap=gap_at((a+b)*.5)
            if not np.isfinite(gap) or gap < -self.gap_tolerance: return False
            width=b-a
            rounding=eps*max(excluded,abs(gap),speed*width)
            lower=gap-speed*width*.5-rounding
            if lower >= -self.gap_tolerance: continue
            rho_lower=excluded+lower-rounding
            if np.isfinite(rho_lower) and rho_lower>0.:
                # At every material station rho'' <= |v|^2/rho + |a|.
                # Uniform M bounds the gap below its endpoint chord by M*h²/8.
                curvature=speed*speed/rho_lower+acceleration
                if np.isfinite(curvature):
                    ga,gb=gap_at(a),gap_at(b)
                    if not np.isfinite((ga,gb)).all() or min(ga,gb)<-self.gap_tolerance: return False
                    allowance=eps*max(excluded,abs(ga),abs(gb),curvature*width*width)
                    if min(ga,gb)-curvature*width*width/8-allowance >= -self.gap_tolerance:
                        continue
            m=(a+b)*.5; stack.extend(((a,m),(m,b)))
        return True

    def _native_chart_hessian(self,residual,jacobian):
        """Invert native spatial_jacobian once per assembled angular block.

        Valid for this owner's conservative elastic/dead-force scope only.
        Shared nodal residuals are already assembled; cell blocks are unique.
        The mixed Hessian need not be positive definite.
        """
        hessian=jacobian.copy()
        starts=list(range(3,self.context.nodal_count,6))
        starts.extend(self.context.nodal_count+24*i+3*c
            for i in range(len(self.context.elements)) for c in (0,1))
        for start in starts:
            hessian[start:start+3,start:start+3]+=.5*skew(residual[start:start+3])
        allowance=512*np.finfo(float).eps*self.context.count*max(
            float(np.linalg.norm(hessian,np.inf)),np.finfo(float).tiny)
        info=dict(predictor_tangent_basis=PREDICTOR_BASIS,
            native_spatial_asymmetry=float(np.linalg.norm(jacobian-jacobian.T,np.inf)),
            chart_hessian_asymmetry=float(np.linalg.norm(hessian-hessian.T,np.inf)),
            chart_hessian_roundoff_allowance=allowance,
            chart_correction_norm=float(np.linalg.norm(hessian-jacobian,np.inf)))
        return hessian,info

    def _dual_predictive_step(self,state,r,j,physical_step,prediction,*,diagnostic_capture=None,
                              _linear_direction=None,_refinement=0):
        """Bounded convex normal-compliance step aid; no physical work change."""
        from scipy.optimize import nnls
        from scipy.linalg import solve_triangular
        model_r=r.copy();model_j=j.copy();removed=np.zeros_like(r)
        model_info=dict(predictor_tangent_basis='physical_spatial_jacobian')
        if self.predictive_replacement:
            for slots,work in zip(self.context.slots,self._contact(state)):
                model_r[slots]-=work.residual;removed[slots]+=work.residual
                model_j[np.ix_(slots,slots)]-=spatial_jacobian(work.residual,work.tangent)
            model_j,model_info=self._native_chart_hessian(model_r,model_j)
            if (not np.isfinite(model_j).all() or
                model_info['chart_hessian_asymmetry']>model_info['chart_hessian_roundoff_allowance']):
                return None,dict(method='nonnegative_dual_normal_compliance',used=False,
                    refusal='native chart Hessian is meaningfully asymmetric or nonfinite',**model_info)
            try:
                base_step,_=self.context.step(state,model_r,model_j)
            except np.linalg.LinAlgError as error:
                return None,dict(method='nonnegative_dual_normal_compliance',used=False,
                    refusal='singular native-only predictive step: '+str(error),**model_info)
        else: base_step=physical_step
        rows=[]
        for i,(nodes,kernel,slots) in enumerate(zip(self.context.nodes,self.contacts,self.context.slots)):
            _,_,_,stations=kernel.predictive_linearization(
                state.positions[nodes],state.position_low[nodes],state.cell_rotations[i],
                prediction.positions[nodes],prediction.position_low[nodes],prediction.cell_rotations[i],
                include_active=self.predictive_replacement,
                linear_direction=None if _linear_direction is None else _linear_direction[slots])
            rows.extend((slots,a,g,w,kernel.stiffness) for a,g,w in stations)
        info=dict(method='nonnegative_dual_normal_compliance',used=False,stations=len(rows),
            full_contact_replacement=self.predictive_replacement,frozen_normal_approximation=True,**model_info)
        if not rows or len(rows)>2048:
            info['refusal']='predictive station bound';return None,info
        a=np.zeros((len(rows),self.context.count));g=[];kw=[]
        for i,(slots,normal,gap,weight,stiffness) in enumerate(rows):
            a[i,slots[:24]]=normal;g.append(gap);kw.append(stiffness*weight)
        g=np.array(g);kw=np.array(kw);free=self.context.free
        if self.predictive_replacement:
            discrepancy=float(np.max(np.abs(-a.T@(kw*np.maximum(-g,0))-removed)))
            tolerance=sum(c.tolerances[1] for c in self.contacts)
            info.update(current_contact_reconstruction_error=discrepancy,reconstruction_tolerance=tolerance)
            if discrepancy>tolerance:
                info['refusal']='predictor quadrature does not reconstruct removed physical contact';return None,info
        try:
            inverse=np.linalg.solve(model_j[np.ix_(free,free)],a[:,free].T)
        except np.linalg.LinAlgError as error:
            info['refusal']='singular predictive normal compliance: '+str(error);return None,info
        compliance=a[:,free]@inverse
        magnitude=max(float(np.linalg.norm(compliance,np.inf)),np.finfo(float).tiny)
        allowance=512*np.finfo(float).eps*len(rows)*magnitude
        asymmetry=float(np.linalg.norm(compliance-compliance.T,np.inf))
        info.update(compliance_asymmetry=asymmetry,roundoff_allowance=allowance)
        if asymmetry>allowance:
            info['refusal']='normal compliance is meaningfully asymmetric';return None,info
        symmetric=.5*(compliance+compliance.T)
        least=float(np.linalg.eigvalsh(symmetric)[0]);info['minimum_compliance_eigenvalue']=least
        if least < -allowance:
            info['refusal']='normal compliance is meaningfully indefinite';return None,info
        h=symmetric+np.diag(1/kw);q=g+a@base_step
        scaling=np.sqrt(np.diag(h));normalized=h/np.outer(scaling,scaling)
        try:
            lower=np.linalg.cholesky(normalized)
            target=-solve_triangular(lower,q/scaling,lower=True)
            maximum=min(4096,3*len(rows))
            y,_=nnls(lower.T,target,maxiter=maximum)
        except (np.linalg.LinAlgError,RuntimeError) as error:
            info['refusal']='bounded predictive QP: '+str(error);return None,info
        pressure=y/scaling # Integrated outward forces, not force densities.
        z=q+compliance@pressure+pressure/kw
        gap_tolerance=max(1e-12,1e-7*float(np.max(np.abs(q))))
        force_tolerance=max(1e-12,1e-8*float(np.max(np.abs(pressure))))
        complementarity_tolerance=gap_tolerance*max(float(np.max(pressure)),force_tolerance)
        candidate=base_step.copy();candidate[free]+=inverse@pressure
        affine=model_j@candidate+model_r-a.T@pressure
        affine_norm=float(np.linalg.norm((affine/self.context.scale)[free]))
        affine_tolerance=max(1e-12,1e-7*float(np.linalg.norm((r/self.context.scale)[free])))
        derivative=float((r/self.context.scale)[free]@((j@candidate)/self.context.scale)[free])
        info.update(maximum_nnls_iterations=maximum,minimum_integrated_force=float(min(pressure)),
            minimum_dual_gap=float(min(z)),maximum_complementarity=float(max(abs(pressure*z))),
            gap_kkt_tolerance=gap_tolerance,force_kkt_tolerance=force_tolerance,
            complementarity_tolerance=complementarity_tolerance,affine_equilibrium_norm=affine_norm,
            affine_equilibrium_tolerance=affine_tolerance,physical_merit_derivative=derivative,
            active_stations=int(sum(pressure>0)),active_length_m=float(sum(row[3] for row,p in zip(rows,pressure) if p>0)),
            maximum_integrated_force=float(max(pressure)))
        valid=(min(pressure)>=-force_tolerance and min(z)>=-gap_tolerance and
            max(abs(pressure*z))<=complementarity_tolerance and affine_norm<=affine_tolerance)
        refined=np.zeros_like(r)
        for i,(nodes,kernel,slots) in enumerate(zip(self.context.nodes,self.contacts,self.context.slots)):
            _,_,_,station_rows=kernel.predictive_linearization(
                state.positions[nodes],state.position_low[nodes],state.cell_rotations[i],
                prediction.positions[nodes],prediction.position_low[nodes],prediction.cell_rotations[i],
                include_active=self.predictive_replacement,linear_direction=candidate[slots],quadrature_order=16)
            local=np.zeros(24)
            for normal,gap,weight in station_rows:
                local+=kernel.stiffness*weight*min(gap+normal@candidate[slots][:24],0.)*normal
            refined[slots[:24]]+=local
        integration_error=float(np.linalg.norm(((refined+a.T@pressure)/self.context.scale)[free]))
        integration_tolerance=max(1e-12,min(1e-8,.01*float(np.linalg.norm((r/self.context.scale)[free]))))
        info.update(future_linearized_integration_error=integration_error,
            future_integration_tolerance=integration_tolerance,quadrature_refinement=_refinement)
        if valid and integration_error>integration_tolerance:
            if _refinement>=7:
                info['refusal']='predictive future-front integration refinement bound';return None,info
            next_step,next_info=self._dual_predictive_step(state,r,j,physical_step,prediction,
                diagnostic_capture=diagnostic_capture,_linear_direction=candidate,_refinement=_refinement+1)
            next_info.setdefault('refinement_history',[]).insert(0,dict(
                refinement=_refinement,stations=len(rows),error=integration_error))
            return next_step,next_info
        if diagnostic_capture is not None:
            diagnostic_capture.update(candidate=candidate.copy(),pressure=pressure.copy(),
                normal_rows=a.copy(),gaps=g.copy(),weighted_stiffness=kw.copy(),
                native_residual=model_r.copy(),native_tangent=model_j.copy())
        info['qp_kkt_valid']=bool(valid)
        if not valid: info['refusal']='original unsymmetrized affine KKT residual';return None,info
        if self.predictive_replacement:
            # Active-front changes can have a positive LOCAL merit slope yet
            # a strongly improving finite endpoint. This only proposes a step;
            # unchanged actual endpoint merit/gap/swept gates decide acceptance.
            info.update(used=True,is_qp_optimum_step=True,blend_beta=1.,
                acceptance_policy='actual_finite_endpoint_merit_and_geometry')
            return candidate,info
        base_derivative=float((r/self.context.scale)[free]@((j@physical_step)/self.context.scale)[free])
        if base_derivative>=0.:
            info['refusal']='physical Newton merit is not descending';return None,info
        beta=1.
        if derivative>.1*base_derivative:
            beta=.99*(.1*base_derivative-base_derivative)/(derivative-base_derivative)
        candidate=physical_step.copy();candidate[free]+=beta*(inverse@pressure)
        damped_pressure=beta*pressure
        blended=float((r/self.context.scale)[free]@((j@candidate)/self.context.scale)[free])
        blended_affine=float(np.linalg.norm(((j@candidate+r-a.T@damped_pressure)/self.context.scale)[free]))
        info.update(blend_beta=beta,newton_merit_derivative=base_derivative,
            unblended_merit_derivative=derivative,physical_merit_derivative=blended,
            damped_minimum_integrated_force=float(min(damped_pressure)),
            damped_affine_equilibrium_norm=blended_affine,is_qp_optimum_step=beta==1.)
        if not 0.<=beta<=1. or blended>.1*base_derivative or blended_affine>affine_tolerance:
            info['refusal']='blended physical merit or affine equilibrium';return None,info
        info['used']=True;return candidate,info
        return None,info

    def _check_stop(self,stop_parameter,parameter):
        if stop_parameter is not None and (self.adaptive_controls is None or type(stop_parameter) is not float or
            not np.isfinite(stop_parameter) or not parameter<stop_parameter<=self.program.targets[-1]):
            raise ValueError('finite advancing segment stop within unchanged program required')

    def solve(self, *, cancellation_token=None, checkpoint=None,stop_parameter=None):
        self._solve_started=True
        if checkpoint is not None: raise ValueError('cylinder restart is unsupported')
        self._check_stop(stop_parameter,0.)
        result=None
        try:
            with self.native._operation():
                result=(self._solve(cancellation_token=cancellation_token) if self.adaptive_controls is None
                    else self._adaptive_solve(cancellation_token=cancellation_token,stop_parameter=stop_parameter))
            return result
        except Exception as error:
            if 'already in use' in str(error): raise
            return CylinderRun('failed',self.initial if result is None else result.accepted,
                type(error).__name__+': '+str(error),
                diagnostics=None if result is None else result.diagnostics)

    def export_elastic_continuation(self,run,*,provenance):
        """Serialize an issued equilibrium endpoint; no mechanics after deadline.

        The separately retained digest is required on import. This is a private
        elastic continuation contract, not general native restart authority.
        """
        self.native._guard()
        for contact in self.contacts:contact.guard()
        if self._identity()!=self.identity or sha(self.initial)!=self.initial_identity:
            raise ValueError('frozen cylinder owner changed')
        if sha(self._source_identity)!=self._source_identity_digest:
            raise ValueError('frozen cylinder source identity changed')
        meta=self._continuation_state
        if (self.adaptive_controls is None or type(run) is not CylinderRun or meta is None or
            sha(run.accepted)!=meta['accepted_sha'] or meta['accepted_sha'] not in self._accepted_issued or
            sha(run.accepted.histories)!=sha(self.initial.histories) or type(provenance) is not str or not provenance):
            raise ValueError('issued converged elastic endpoint and provenance required')
        packet=dict(schema='NATIVE_CYLINDER_ELASTIC_CONTINUATION_V1',owner=self.identity,native=self.native.identity,
            context=self.context.identity,source=self._source_identity,histories_sha256=sha(self.initial.histories),
            mechanical={k:v.tolist() for k,v in run.accepted.mechanical.descriptor().items()},
            parameter=run.accepted.diagnostics['parameter'],completed_targets=run.accepted.completed_targets,
            next_increment=meta['next_increment'],attempts=meta['attempts'],substeps=meta['substeps'],
            failed_attempts=meta['failed_attempts'],parent_digest=meta['parent_digest'],provenance=provenance)
        return deepcopy(packet),sha(packet)

    def solve_elastic_continuation(self,packet,*,expected_digest,cancellation_token=None,stop_parameter=None):
        """Validate an exported endpoint in a fresh, normally timed context."""
        if self._solve_started:raise ValueError('fresh cylinder owner required for elastic continuation')
        self._solve_started=True;self._import_admitted=None;self._import_result=None;result=None
        # Caller data must not remain live across any user cancellation hook.
        snapshot=deepcopy(packet)
        try:
            result=self._import_elastic_continuation(snapshot,expected_digest=expected_digest,
                cancellation_token=cancellation_token,stop_parameter=stop_parameter)
            return result
        except Exception as error:
            if self._import_admitted is None:raise
            result=self._import_result if result is None else result
            return CylinderRun('cancelled' if isinstance(error,SolveCancelled) else 'failed',
                self._import_admitted if result is None else result.accepted,type(error).__name__+': '+str(error),
                diagnostics=None if result is None else result.diagnostics)

    def _import_elastic_continuation(self,packet,*,expected_digest,cancellation_token=None,stop_parameter=None):
        with self.native._operation():
            self._guard()
            if self.adaptive_controls is None or type(packet) is not dict or type(expected_digest) is not str or sha(packet)!=expected_digest:
                raise ValueError('trusted expected elastic packet digest required')
            expected_keys={'schema','owner','native','context','source','histories_sha256','mechanical','parameter',
                'completed_targets','next_increment','attempts','substeps','failed_attempts','parent_digest','provenance'}
            if set(packet)!=expected_keys or packet['schema']!='NATIVE_CYLINDER_ELASTIC_CONTINUATION_V1':
                raise ValueError('exact elastic continuation schema required')
            for key,value in (('owner',self.identity),('native',self.native.identity),('context',self.context.identity),
                ('source',self._source_identity),('histories_sha256',sha(self.initial.histories))):
                if packet[key]!=value:raise ValueError('elastic continuation identity mismatch: '+key)
            controls=self.adaptive_controls;p=packet['parameter'];increment=packet['next_increment']
            if (type(p) is not float or not np.isfinite(p) or not 0.<=p<=self.program.targets[-1] or
                type(increment) is not float or not np.isfinite(increment) or increment<=0. or
                type(packet['attempts']) is not int or not 0<=packet['attempts']<=controls.maximum_attempts or
                type(packet['substeps']) is not int or not 0<=packet['substeps']<=min(packet['attempts'],controls.maximum_subincrements) or
                type(packet['failed_attempts']) is not list or len(packet['failed_attempts'])!=packet['attempts']-packet['substeps'] or
                type(packet['provenance']) is not str or not packet['provenance'] or
                (packet['parent_digest'] is not None and (type(packet['parent_digest']) is not str or len(packet['parent_digest'])!=64))):
                raise ValueError('bounded elastic continuation metadata required')
            cursor=sum(target<=p for target in self.program.targets)
            self._check_stop(stop_parameter,p)
            if type(packet['completed_targets']) is not int or packet['completed_targets']!=cursor:
                raise ValueError('elastic continuation target accounting mismatch')
            cancellation_safe_point(cancellation_token,'cylinder elastic continuation validation');self._guard()
            state=self.context.make(packet['mechanical'],decoded=True)
            r,j,metrics,responses,contact=self._assemble(state,p,self.initial.histories)
            _,correction=self.context.step(state,r,j)
            if max(*metrics,correction)>self.equilibrium_tolerance or min(v.minimum_gap_m for v in contact)<-self.gap_tolerance:
                raise ValueError('elastic continuation physical equilibrium/gap validation failed')
            accepted=CylinderAccepted(state,self.initial.histories,cursor,contact,dict(parameter=p,iterations=0,
                metrics=metrics,correction=correction,reference_is_contact_equilibrated=True,
                support_residual=r[list(self.context.fixed)].tolist(),full_nodal_residual=r[:self.context.nodal_count].tolist()))
            cancellation_safe_point(cancellation_token,'cylinder elastic continuation validated');self._guard()
            self._accepted_issued.add(sha(accepted))
            self._import_admitted=accepted
            metadata={key:packet[key] for key in ('next_increment','attempts','substeps','failed_attempts')}
            metadata['parent_digest']=expected_digest
            result=self._adaptive_solve(cancellation_token=cancellation_token,continuation=(accepted,metadata),stop_parameter=stop_parameter)
            self._import_admitted=result.accepted
            self._import_result=result
            return result

    def _secant_increment(self,previous,accepted,proposal):
        p=previous.diagnostics['parameter'];q=accepted.diagnostics['parameter']
        ratio=(proposal-q)/(q-p)
        info=dict(method='spatial_rotation_secant',ratio=ratio,used=False)
        if not 0.<ratio<=2.:
            return None,dict(info,refusal='secant ratio bound')
        old=previous.mechanical;new=accepted.mechanical;step=np.zeros(self.context.count)
        for n in range(len(self.context.node_ids)):
            step[6*n:6*n+3]=[fsum((float(new.positions[n,k]),-float(old.positions[n,k]),
                float(new.position_low[n,k]),-float(old.position_low[n,k]))) for k in range(3)]
            try:step[6*n+3:6*n+6]=log_rotation(new.nodal_frames[n]@old.nodal_frames[n].T)
            except ValueError:return None,dict(info,refusal='nodal relative rotation bound')
        for i in range(len(self.contacts)):
            first=self.context.nodal_count+24*i
            for cell in (0,1):
                try:step[first+3*cell:first+3*cell+3]=log_rotation(new.cell_rotations[i,cell]@old.cell_rotations[i,cell].T)
                except ValueError:return None,dict(info,refusal='cell relative rotation bound')
            step[first+6:first+24]=new.resultants[i]-old.resultants[i]
        step*=ratio
        angles=[np.linalg.norm(step[6*n+3:6*n+6]) for n in range(len(self.context.node_ids))]
        angles.extend(np.linalg.norm(step[self.context.nodal_count+24*i+3*c:self.context.nodal_count+24*i+3*c+3])
            for i in range(len(self.contacts)) for c in (0,1))
        if not np.isfinite(step).all() or max(angles)>.45*np.pi:
            return None,dict(info,refusal='secant finite/angular bound')
        return step,info

    def _adaptive_solve(self,*,cancellation_token=None,continuation=None,stop_parameter=None):
        controls=self.adaptive_controls
        if continuation is None:
            run=self._solve(cancellation_token=cancellation_token,scheduled_targets=((0,0.),))
            accepted=run.accepted;increment=controls.initial_increment
            prior_attempts=0;prior_substeps=0;failed_attempts=[];parent_digest=None
        else:
            accepted,metadata=continuation
            run=CylinderRun('completed',accepted,None,diagnostics={})
            increment=metadata['next_increment'];prior_attempts=metadata['attempts'];prior_substeps=metadata['substeps']
            failed_attempts=list(metadata['failed_attempts']);parent_digest=metadata['parent_digest']
        attempts=[];subincrements=[];previous=None
        def finish(status,failure,latest):
            diagnostics=dict(latest or {})
            diagnostics.update(adaptive_attempts=attempts,accepted_subincrements=subincrements,
                adaptive_failed_attempts=failed_attempts,
                accepted_parameter=accepted.diagnostics.get('parameter',0.),
                requested_targets_completed=accepted.completed_targets,
                adaptive_controls=dict(controls.__dict__),cumulative_attempts=prior_attempts+len(attempts),
                cumulative_subincrements=prior_substeps+len(subincrements))
            self._continuation_state=dict(accepted=accepted,accepted_sha=sha(accepted),next_increment=increment,
                attempts=prior_attempts+len(attempts),substeps=prior_substeps+len(subincrements),
                failed_attempts=failed_attempts,parent_digest=parent_digest)
            return CylinderRun(status,accepted,failure,diagnostics=diagnostics)
        if run.status!='completed': return finish(run.status,run.failure,run.diagnostics)
        parameter=accepted.diagnostics['parameter']
        for requested_index,target in enumerate(self.program.targets,1):
            while parameter<target:
                if prior_attempts+len(attempts)>=controls.maximum_attempts or prior_substeps+len(subincrements)>=controls.maximum_subincrements:
                    return finish('failed','RuntimeError: adaptive cylinder owner budget exhausted',run.diagnostics)
                proposal=min(target,parameter+increment,target if stop_parameter is None else stop_parameter)
                if proposal<=parameter:
                    return finish('failed','RuntimeError: adaptive cylinder increment underflow',run.diagnostics)
                completed=sum(value<=proposal for value in self.program.targets)
                initializer=self._secant_increment(previous,accepted,proposal) if controls.secant_initializer and previous is not None else None
                run=self._solve(cancellation_token=cancellation_token,start=accepted,
                    scheduled_targets=((completed,proposal),),trial_initializer=initializer)
                attempts.append(dict(parameter=proposal,status=run.status,failure=run.failure,
                    completed_requested=run.accepted.completed_targets,
                    final_iteration=run.diagnostics.get('iteration') if run.diagnostics else None,
                    final_metrics=run.diagnostics.get('metrics') if run.diagnostics else None))
                if run.status!='completed':
                    # At most maximum_attempts (<=512) bounded native-attempt
                    # payloads; preserve every rejected trace/state, never truncate.
                    failed_attempts.append(dict(parameter=proposal,status=run.status,
                        failure=run.failure,diagnostics=run.diagnostics))
                if run.status=='completed':
                    span=proposal-parameter;previous=accepted;accepted=run.accepted;parameter=proposal
                    subincrements.append(dict(parameter=parameter,completed_requested=accepted.completed_targets,
                        iterations=accepted.diagnostics['iterations'],metrics=accepted.diagnostics['metrics'],
                        correction=accepted.diagnostics['correction'],
                        gap_lower_m=min(c.minimum_gap_m for c in accepted.contact)))
                    if controls.iteration_cost_control:
                        iterations=accepted.diagnostics['iterations']
                        factor=controls.growth if iterations<=5 else (.5 if iterations>12 else 1.)
                        if controls.proportional_cost_control:
                            factor=.5 if iterations>16 else float(np.clip(np.sqrt(10/max(iterations,1)),.5,1.5))
                        increment=max(controls.minimum_increment,span*factor)
                        subincrements[-1].update(next_increment=increment,iteration_cost_factor=factor)
                    else:increment*=controls.growth
                    if parameter==stop_parameter and parameter<self.program.targets[-1]:
                        return finish('segment_completed',None,run.diagnostics)
                elif (run.status=='failed' and run.failure is not None and any(text in run.failure for text in
                        ('cylinder Newton iteration limit','cylinder merit or continuous gap line-search limit',
                         'cylinder feasibility predictor has no positive clearance margin'))):
                    increment=.5*(proposal-parameter)
                    if increment<controls.minimum_increment:
                        return finish('failed','RuntimeError: adaptive cylinder minimum increment exhausted; '+run.failure,run.diagnostics)
                else:
                    return finish(run.status,run.failure,run.diagnostics)
        return finish('completed',None,run.diagnostics)

    def _solve(self, *, cancellation_token=None,start=None,scheduled_targets=None,trial_initializer=None):
        accepted=self.initial if start is None else start
        diagnostic={}
        trace=[]
        first_predictor=None; predictor_count=0; interpolation_count=0
        try:
            self._guard()
            if sha(self.initial)!=self.initial_identity: raise ValueError('initial cylinder state changed')
            cancellation_safe_point(cancellation_token,'cylinder continuation')
            # A zero-load contact equilibrium is mandatory before the dead-load ramp.
            targets=tuple(enumerate((0.,*self.program.targets))) if scheduled_targets is None else scheduled_targets
            for cursor,parameter in targets:
                state=accepted.mechanical; origins=accepted.histories;projected_cache=None
                for iteration in range(self.program.max_iterations+1):
                    cancellation_safe_point(cancellation_token,'cylinder equilibrium')
                    if self.primal_energy_merit:
                        if projected_cache is None:
                            state,values,energy=self._project_elastic(state,parameter,origins,cancellation_token);baseline_projection_work=2
                        else:
                            self._guard();values,energy=projected_cache;projected_cache=None;baseline_projection_work=0
                        r,j,metrics,responses,contact=values
                    else:r,j,metrics,responses,contact=self._assemble(state,parameter,origins)
                    step,correction=self.context.step(state,r,j)
                    diagnostic=dict(target_cursor=cursor,parameter=parameter,iteration=iteration,
                        metrics=metrics,correction=correction,backtracks=[],
                        first_feasibility_correction=first_predictor,
                        feasibility_correction_count=predictor_count,
                        merit_interpolation_count=interpolation_count)
                    row_trace=dict(target_cursor=cursor,parameter=parameter,iteration=iteration,
                        metrics=metrics,correction=correction,
                        gap_lower_m=min(c.minimum_gap_m for c in contact),
                        active_elements=sum(c.integration_intervals>0 for c in contact))
                    if self.primal_energy_merit:row_trace['baseline_projection_native_assemblies']=baseline_projection_work
                    trace.append(row_trace)
                    if max(*metrics,correction)<=self.equilibrium_tolerance:
                        if min(c.minimum_gap_m for c in contact)<-self.gap_tolerance:
                            raise RuntimeError('cylinder accepted penetration limit')
                        histories=self.context.histories(tuple(v.history for v in responses))
                        proposed=CylinderAccepted(state,histories,cursor,contact,dict(
                            parameter=parameter,iterations=iteration,metrics=metrics,
                            correction=correction,reference_is_contact_equilibrated=True,
                            support_residual=r[list(self.context.fixed)].tolist(),
                            full_nodal_residual=r[:self.context.nodal_count].tolist()))
                        self._guard()
                        cancellation_safe_point(cancellation_token,'cylinder atomic commit')
                        self._guard()
                        accepted=proposed;self._accepted_issued.add(sha(accepted)); break
                    if iteration==self.program.max_iterations:
                        raise RuntimeError('cylinder Newton iteration limit')
                    if self.primal_energy_merit:
                        try:direction,slope=self._primal_direction(r,j)
                        except np.linalg.LinAlgError as error:
                            direction=None;row_trace['primal_refusal']='singular reduced Hessian: '+str(error)
                        if direction is not None and slope<0.:
                            angles=[np.linalg.norm(direction[6*n+3:6*n+6]) for n in range(len(self.context.node_ids))]
                            angles.extend(np.linalg.norm(direction[self.context.nodal_count+24*i+3*k:self.context.nodal_count+24*i+3*k+3])
                                for i in range(len(self.contacts)) for k in (0,1))
                            alpha=min(1.,.45*np.pi/max(max(angles),np.finfo(float).tiny))
                            feasibility_used=False
                            row_trace.update(primal_energy=energy[0],primal_slope=slope,projection_native_assemblies=0)
                            for cut in range(self.program.max_backtracks+1):
                                cancellation_safe_point(cancellation_token,'cylinder primal energy trial');self._guard()
                                trial=self.context.advance(state,direction*alpha);gap=min(self._gaps(trial))
                                row=dict(cut=cut,fraction=alpha,gap_lower_m=gap,branch='primal_energy')
                                diagnostic['backtracks'].append(row);row_trace['trial_evaluations']=cut+1
                                if gap < -self.gap_tolerance:
                                    row['reason']='endpoint_gap'
                                    if not feasibility_used:
                                        current_gap=row_trace['gap_lower_m'];room=current_gap+self.gap_tolerance
                                        decrease=current_gap-gap
                                        if not np.isfinite([room,decrease]).all() or room<=0. or decrease<=0.:
                                            raise RuntimeError('cylinder feasibility predictor has no positive clearance margin')
                                        next_alpha=alpha*min(.5,.8*room/decrease)
                                        if not np.isfinite(next_alpha) or next_alpha<=0.:
                                            raise RuntimeError('cylinder feasibility predictor fraction underflow')
                                        row['feasibility_prediction']=dict(current_gap=current_gap,trial_gap=gap,
                                            current_fraction=alpha,next_fraction=next_alpha)
                                        alpha=next_alpha;feasibility_used=True
                                    else:alpha*=.5
                                    continue
                                candidate,candidate_values,candidate_energy=self._project_elastic(trial,parameter,origins,cancellation_token)
                                row_trace['projection_native_assemblies']+=2
                                delta=fsum((candidate_energy[0],-energy[0]))
                                allowance=(64*np.finfo(float).eps*max(1.,energy[1],candidate_energy[1])+
                                    energy[2]+candidate_energy[2])
                                resolved=bool(abs(delta)>allowance)
                                energy_ok=resolved and delta+allowance<=1e-4*alpha*slope
                                fallback=(not resolved and max(candidate_values[2])<max(metrics))
                                row.update(energy=candidate_energy[0],energy_change=delta,roundoff_allowance=allowance,
                                    energy_resolved=resolved,metrics=candidate_values[2],residual_roundoff_fallback=fallback,
                                    integration_energy_error_estimate=energy[2]+candidate_energy[2])
                                if not (energy_ok or fallback):
                                    row['reason']='energy_merit';alpha*=.5;continue
                                if not self._swept(state,direction*alpha,cancellation_token):
                                    row['reason']='continuous_swept_gap';alpha*=.5;continue
                                row['reason']='accepted'
                                row_trace.update(alpha=alpha,backtracks=cut,next_metrics=candidate_values[2],next_gap_lower_m=gap,
                                    accepted_branch='primal_energy' if energy_ok else 'primal_roundoff_residual')
                                state=candidate;projected_cache=(candidate_values,candidate_energy);break
                            else:raise RuntimeError('cylinder merit or continuous gap line-search limit: primal energy')
                            continue
                        if direction is not None:row_trace['primal_refusal']='non-descent reduced Newton direction'
                        raise RuntimeError('cylinder merit or continuous gap line-search limit: '+row_trace['primal_refusal'])
                    angular=[np.linalg.norm(step[6*n+3:6*n+6]) for n in range(len(self.context.node_ids))]
                    for i in range(len(self.contacts)):
                        f=self.context.nodal_count+24*i
                        angular.extend(np.linalg.norm(step[f+3*k:f+3*k+3]) for k in (0,1))
                    fraction=min(1.,.45*np.pi/max(max(angular),np.finfo(float).tiny))
                    probe=None;consumed=0
                    if iteration==0 and trial_initializer is not None:
                        seed,seed_info=trial_initializer
                        row_trace['secant_initializer']=dict(seed_info)
                        if seed is not None:
                            cancellation_safe_point(cancellation_token,'cylinder secant initializer');self._guard()
                            candidate=self.context.advance(state,seed);gap=min(self._gaps(candidate))
                            row=dict(cut=0,fraction=1.,gap_lower_m=gap,branch='secant_initializer')
                            def contact_norm(work):
                                residual=np.zeros(self.context.count)
                                for slots,value in zip(self.context.slots,work):residual[slots]+=value.residual
                                return float(np.linalg.norm((residual/self.context.scale)[self.context.equilibrium]))
                            row_trace['secant_initializer'].update(baseline_metrics=metrics,
                                baseline_contact_norm=contact_norm(contact),candidate_gap_lower_m=gap)
                            diagnostic['backtracks'].append(row);consumed=1;row_trace['trial_evaluations']=consumed
                            if gap < -self.gap_tolerance:row['reason']='endpoint_gap'
                            else:
                                _,_,changed,_,seed_contact=self._assemble(candidate,parameter,origins);row['metrics']=changed
                                row_trace['secant_initializer'].update(candidate_metrics=changed,candidate_contact_norm=contact_norm(seed_contact))
                                if max(changed)>=max(metrics):row['reason']='merit'
                                elif not self._swept(state,seed,cancellation_token):row['reason']='continuous_swept_gap'
                                else:
                                    row['reason']='accepted';row_trace['secant_initializer']['used']=True
                                    row_trace.update(alpha=1.,backtracks=0,next_metrics=changed,next_gap_lower_m=gap,
                                        accepted_branch='secant_initializer')
                                    state=candidate;continue
                            row_trace['secant_initializer']['refusal']=row['reason']
                            if consumed>=self.program.max_backtracks+1:
                                raise RuntimeError('cylinder merit or continuous gap line-search limit: secant trial budget exhausted')
                    if self.physical_newton_first:
                        cancellation_safe_point(cancellation_token,'cylinder physical Newton probe')
                        self._guard()
                        probe_step=step.copy();probe_fraction=fraction
                        candidate=self.context.advance(state,step*fraction)
                        gap=min(self._gaps(candidate))
                        probe=dict(cut=consumed,fraction=fraction,gap_lower_m=gap,branch='physical_newton_probe')
                        diagnostic['backtracks'].append(probe);consumed+=1
                        row_trace['physical_newton_probe']=probe
                        row_trace['trial_evaluations']=consumed
                        if gap < -self.gap_tolerance:
                            probe['reason']='endpoint_gap'
                        else:
                            probe_r,probe_j,changed,_,_=self._assemble(candidate,parameter,origins)
                            probe['metrics']=changed
                            if max(changed)>=max(metrics):probe['reason']='merit'
                            elif not self._swept(state,step*fraction,cancellation_token):probe['reason']='continuous_swept_gap'
                            else:
                                probe['reason']='accepted'
                                row_trace.update(alpha=fraction,backtracks=consumed-1,next_metrics=changed,next_gap_lower_m=gap,
                                    accepted_branch='physical_newton_probe')
                                state=candidate;continue
                            if (probe['reason']=='merit' and self.physical_newton_lookahead and
                                consumed<self.program.max_backtracks+1):
                                first_path=self._swept(state,step*fraction,cancellation_token)
                                probe['lookahead_first_swept']=first_path
                                if first_path:
                                    cancellation_safe_point(cancellation_token,'cylinder physical Newton lookahead');self._guard()
                                    try:extra,_=self.context.step(candidate,probe_r,probe_j)
                                    except np.linalg.LinAlgError as error:
                                        extra=None;probe['lookahead_refusal']='singular intermediate Jacobian: '+str(error)
                                    if extra is not None:
                                        angles=[np.linalg.norm(extra[6*n+3:6*n+6]) for n in range(len(self.context.node_ids))]
                                        angles.extend(np.linalg.norm(extra[self.context.nodal_count+24*i+3*k:self.context.nodal_count+24*i+3*k+3])
                                            for i in range(len(self.contacts)) for k in (0,1))
                                        extra_fraction=min(1.,.45*np.pi/max(max(angles),np.finfo(float).tiny))
                                        extra=extra*extra_fraction
                                        endpoint=self.context.advance(candidate,extra)
                                        endpoint_gap=min(self._gaps(endpoint))
                                        look=dict(cut=consumed,branch='physical_newton_lookahead',fraction=extra_fraction,gap_lower_m=endpoint_gap)
                                        diagnostic['backtracks'].append(look);consumed+=1
                                        row_trace['physical_newton_lookahead']=look;row_trace['trial_evaluations']=consumed
                                        if endpoint_gap < -self.gap_tolerance:look['reason']='endpoint_gap'
                                        else:
                                            _,_,end_metrics,_,_=self._assemble(endpoint,parameter,origins)
                                            look['metrics']=end_metrics
                                            if max(end_metrics)>=max(metrics):look['reason']='merit'
                                            else:
                                                look['second_swept']=self._swept(candidate,extra,cancellation_token)
                                                if not look['second_swept']:look['reason']='continuous_swept_gap'
                                                else:
                                                    look['reason']='accepted'
                                                    row_trace.update(alpha=fraction,backtracks=consumed-1,next_metrics=end_metrics,
                                                        next_gap_lower_m=endpoint_gap,accepted_branch='physical_newton_lookahead')
                                                    state=endpoint;continue
                        if consumed>=self.program.max_backtracks+1:
                            raise RuntimeError('cylinder merit or continuous gap line-search limit: shared trial budget exhausted by physical Newton probe')
                    if self.predictive_contact:
                        prediction=self.context.advance(state,step*fraction)
                        candidate_step,predictive_info=self._dual_predictive_step(state,r,j,step,prediction)
                        row_trace['predictive_contact']=predictive_info
                        if candidate_step is not None:
                            step=candidate_step
                            angular=[np.linalg.norm(step[6*n+3:6*n+6]) for n in range(len(self.context.node_ids))]
                            for i in range(len(self.contacts)):
                                f=self.context.nodal_count+24*i
                                angular.extend(np.linalg.norm(step[f+3*k:f+3*k+3]) for k in (0,1))
                            fraction=min(1.,.45*np.pi/max(max(angular),np.finfo(float).tiny))
                    # One proposal from clearance margin and the angular-limited
                    # endpoint. Existing gap/path/merit gates still own acceptance.
                    current_gap=min(c.minimum_gap_m for c in contact)
                    trial_gap=min(self._gaps(self.context.advance(state,step*fraction)))
                    predictor=dict(current_gap_lower_m=current_gap,trial_gap_lower_m=trial_gap,
                        angular_fraction=fraction,predicted_fraction=fraction,safety=.8)
                    if trial_gap < -self.gap_tolerance:
                        room=current_gap+self.gap_tolerance
                        decrease=current_gap-trial_gap
                        if room<=0. or decrease<=0.:
                            diagnostic['feasibility_predictor']=predictor
                            raise RuntimeError('cylinder feasibility predictor has no positive clearance margin')
                        fraction*=min(1.,.8*room/decrease)
                        if not np.isfinite(fraction) or fraction<=0.:
                            raise RuntimeError('cylinder feasibility predictor fraction underflow')
                        predictor['predicted_fraction']=fraction
                        predictor_count+=1
                        if first_predictor is None: first_predictor=dict(predictor)
                    diagnostic.update(feasibility_predictor=predictor,
                        first_feasibility_correction=first_predictor,
                        feasibility_correction_count=predictor_count)
                    merit0=.5*sum(value*value for value in metrics)
                    # Use the actual native Newton directional derivative, not
                    # the ideal exact-Newton value -2*merit0.
                    scaled_r=r/self.context.scale
                    scaled_direction=(j@step)/self.context.scale
                    active=(*self.context.equilibrium,*self.context.compatibility)
                    merit_derivative=float(scaled_r[list(active)]@scaled_direction[list(active)])
                    diagnostic['merit_directional_derivative']=merit_derivative
                    alpha=fraction
                    # If QP refused and the first fallback endpoint is exactly
                    # the rejected probe, reuse its result instead of spending
                    # another trial on the same point.
                    if probe is not None and alpha==probe_fraction and np.array_equal(step,probe_step):
                        if probe['reason']=='merit':
                            merit_trial=.5*sum(value*value for value in probe['metrics'])
                            denominator=2*(merit_trial-merit0-merit_derivative*alpha)
                            if not self.geometric_merit_backtracking and merit_derivative<0. and denominator>0. and np.isfinite(denominator):
                                alpha=float(np.clip(-merit_derivative*alpha*alpha/denominator,.1*alpha,.5*alpha))
                                interpolation_count+=1
                                diagnostic['merit_interpolation_count']=interpolation_count
                            else:alpha*=.5
                        else:alpha*=.5
                        probe['reused_for_fallback']=True
                        probe['next_fraction']=alpha
                    for cut in range(self.program.max_backtracks+1-consumed):
                        cancellation_safe_point(cancellation_token,'cylinder backtrack')
                        increment=step*alpha
                        candidate=self.context.advance(state,increment)
                        gap=min(self._gaps(candidate))
                        row=dict(cut=cut+consumed,fraction=alpha,gap_lower_m=gap)
                        diagnostic['backtracks'].append(row)
                        row_trace['trial_evaluations']=consumed+cut+1
                        if gap < -self.gap_tolerance:
                            row['reason']='endpoint_gap'; alpha*=.5; continue
                        _,_,changed,_,_=self._assemble(candidate,parameter,origins)
                        row['metrics']=changed
                        if max(changed)>=max(metrics):
                            merit_trial=.5*sum(value*value for value in changed)
                            denominator=2*(merit_trial-merit0-merit_derivative*alpha)
                            if not self.geometric_merit_backtracking and merit_derivative<0. and denominator>0. and np.isfinite(denominator):
                                proposal=-merit_derivative*alpha*alpha/denominator
                                next_alpha=float(np.clip(proposal,.1*alpha,.5*alpha))
                                interpolation_count+=1
                                diagnostic['merit_interpolation_count']=interpolation_count
                            else:
                                next_alpha=.5*alpha
                            row.update(reason='merit',merit=merit_trial,
                                next_fraction=next_alpha,merit_directional_derivative=merit_derivative)
                            alpha=next_alpha; continue
                        if self._swept(state,increment,cancellation_token):
                            row['reason']='accepted'
                            row_trace.update(alpha=alpha,backtracks=cut+consumed,next_metrics=changed,
                                next_gap_lower_m=gap,accepted_branch='predictor_or_physical_fallback')
                            state=candidate; break
                        row['reason']='continuous_swept_gap'
                        alpha*=.5
                    else: raise RuntimeError('cylinder merit or continuous gap line-search limit')
            diagnostic['iteration_trace']=trace
            return CylinderRun('completed',accepted,None,diagnostics=diagnostic)
        except Exception as error:
            diagnostic['iteration_trace']=trace
            if 'state' in locals():
                diagnostic['failed_trial_mechanical']={k:v.tolist() for k,v in state.descriptor().items()}
            if hasattr(error,'integration_diagnostics'):
                diagnostic['integration']=error.integration_diagnostics
            return CylinderRun('cancelled' if isinstance(error,SolveCancelled) else 'failed',
                accepted,type(error).__name__+': '+str(error),diagnostics=diagnostic)

"""Private frictionless tube-envelope work against a fixed infinite z cylinder.

The envelope radius is fixed. This is not deformed material-surface contact.
Reference arc length weights a conservative unilateral normal penalty energy.
"""
from dataclasses import dataclass
from math import fsum
from math import comb
import heapq
import numpy as np
from anyfesolver._ge_beam3_centered_reference import CenteredCurvedBeam3ReferenceGeometry
from anyfesolver._ge_beam3_p5.arrays import _array, _frames
from anyfesolver._ge_beam3_p5.compensated_coordinates import validate_pair
from anyfesolver._ge_beam3_p5_seeded.core import sha
from .native_retained_station import NativeRetainedRoundStation
from .native_retained_line_plane import _owned


@dataclass(frozen=True)
class CylinderWork:
    potential_j: float
    residual: np.ndarray
    tangent: np.ndarray
    beam_force_n: np.ndarray
    beam_moment_nm: np.ndarray
    minimum_gap_m: float
    integration_intervals: int
    integration_evaluations: int
    estimated_errors: tuple


class NativeRetainedCylinder:
    def __init__(self, element_id, reference, *, rope_radius_m, cylinder_radius_m,
                 line_stiffness_n_per_m2, tolerances=(1e-10, 1e-8, 1e-6),
                 maximum_intervals=128):
        if type(reference) is not CenteredCurvedBeam3ReferenceGeometry:
            raise TypeError('exact native centered reference required')
        if type(element_id) is not int or element_id < 1:
            raise ValueError('positive element identity required')
        if (type(tolerances) is not tuple or len(tolerances) != 3 or
            any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0
                for v in (rope_radius_m, cylinder_radius_m, line_stiffness_n_per_m2, *tolerances))):
            raise ValueError('positive finite cylinder controls required')
        if type(maximum_intervals) is not int or not 1 <= maximum_intervals <= 4096:
            raise ValueError('bounded integration intervals required')
        self.element_id, self.reference = element_id, reference
        self.radius, self.cylinder_radius = float(rope_radius_m), float(cylinder_radius_m)
        self.stiffness = float(line_stiffness_n_per_m2)
        self.tolerances, self.maximum_intervals = tolerances, maximum_intervals
        self.identity = self.signature()

    def signature(self):
        return sha(dict(element=self.element_id, reference=self.reference.canonical_data(),
            radius=self.radius, cylinder=self.cylinder_radius, stiffness=self.stiffness,
            tolerances=self.tolerances, intervals=self.maximum_intervals))

    def guard(self):
        if self.signature() != self.identity:
            raise ValueError('frozen cylinder contact changed')

    def _state(self, high, low, rotations):
        self.guard()
        high = _array(high, (3,3), 'cylinder positions')
        low = _array(low, (3,3), 'cylinder low positions')
        rotations = _frames(rotations, 2, 'cylinder cell rotations')
        for h,l in zip(high.flat, low.flat): validate_pair(float(h),float(l))
        scales=[np.max(np.abs(a)) for a in (high,low,self.reference.coordinates)]
        if not np.isfinite(scales).all() or max(scales)>1e6:
            raise ValueError('cylinder development coordinate scale exceeds 1e6 metres')
        return high,low,rotations

    def centerline(self, high, low, rotations, cell, t):
        lift = rotations[cell] @ self.reference.half_cell_lift(cell,t)
        return np.array([fsum(((1-t)*float(high[cell,a]),(1-t)*float(low[cell,a]),
            t*float(high[cell+1,a]),t*float(low[cell+1,a]),float(lift[a]))) for a in range(3)])

    def _polynomial(self, high, low, rotations, cell):
        p,m,q = (self.centerline(high,low,rotations,cell,t)[:2] for t in (0.,.5,1.))
        a=2*(q-2*m+p); b=q-p-a
        radial=np.zeros(5)
        for axis in range(2): radial += np.convolve(
            [p[axis],b[axis],a[axis]],[p[axis],b[axis],a[axis]])
        return np.polynomial.Polynomial(radial)

    @staticmethod
    def _roots(poly):
        return sorted(float(r.real) for r in poly.roots()
            if abs(r.imag) < 1e-9 and 0 < r.real < 1)

    @staticmethod
    def _stable_coefficients(poly):
        power=np.pad(poly.coef,(0,5-len(poly.coef)))
        shifted=np.array([fsum(float(power[j])*comb(j,k) for j in range(k,5)) for k in range(5)])
        return power,shifted

    @staticmethod
    def _stable_value(coefficients,t):
        power=coefficients[0] if t<=.5 else coefficients[1]
        coordinate=t if t<=.5 else t-1.
        value=float(power[-1])
        for coefficient in power[-2::-1]: value=fsum((value*coordinate,float(coefficient)))
        return value

    def minimum_gap(self, high, low, rotations):
        high,low,rotations=self._state(high,low,rotations)
        minimum=float('inf')
        for cell in (0,1):
            poly=self._polynomial(high,low,rotations,cell)
            power=np.pad(poly.coef,(0,5-len(poly.coef)))
            bern=np.array([sum(power[k]*comb(i,k)/comb(4,k) for k in range(i+1)) for i in range(5)])
            upper=min(bern[0],bern[-1],float(poly(.5)))
            heap=[(float(min(bern)),0,bern)]; serial=0
            # Convex-hull bounds remain conservative on budget exhaustion.
            for _ in range(256):
                lower,_,b=heap[0]
                if upper-lower<=1e-13: break
                heapq.heappop(heap)
                levels=[b]
                for k in range(4): levels.append((levels[-1][:-1]+levels[-1][1:])*.5)
                left=np.array([level[0] for level in levels])
                right=np.array([level[-1] for level in levels[::-1]])
                upper=min(upper,left[-1])
                for part in (left,right):
                    serial+=1; heapq.heappush(heap,(float(min(part)),serial,part))
            # Allow binary64 power conversion and repeated convex combinations.
            intermediate=max(float(np.max(np.abs(high))),float(np.max(np.abs(low))),
                float(np.max(np.abs(self.reference.coordinates))),
                float(np.linalg.norm(self.reference.half_cell_lift(cell,.5))))
            error=2048*np.finfo(float).eps*max(1.,float(sum(abs(power))),intermediate**2)
            minimum=min(minimum,float(np.sqrt(max(0.,heap[0][0]-error))))
        # Additional coordinate accumulation allowance, not a sampled minimum.
        rounding=512*np.finfo(float).eps*max(1.,float(np.max(np.abs(high))),self.radius+self.cylinder_radius)
        return minimum-self.radius-self.cylinder_radius-rounding

    def proximity_stiffness(self, high, low, rotations, distance):
        """Normal stiffness (24,24) of stations closer than ``distance``.

        Only for choosing a search direction when a slack rope merely touches
        the cylinder. It is positive semidefinite and carries no force, energy
        or acceptance decision; those always come from ``evaluate``.
        """
        high,low,rotations=self._state(high,low,rotations)
        matrix=np.zeros((24,24)); exclusion=self.radius+self.cylinder_radius
        for cell in (0,1):
            for point,weight in zip(*np.polynomial.legendre.leggauss(8)):
                xi=float(cell-1+.5*(1+point))
                station=NativeRetainedRoundStation(self.element_id,self.reference,xi,self.radius,0.).evaluate(high,low,rotations)
                p=station.centerline_position; radial=float(np.linalg.norm(p[:2]))
                if radial<=1e-10: raise ValueError('cylinder axis singularity')
                if radial-exclusion>=distance: continue
                g=station.centerline_geometric_jacobian.T@np.array([p[0]/radial,p[1]/radial,0.])
                matrix+=self.stiffness*.5*weight*self.reference.jacobian(xi)*np.outer(g,g)
        return _owned(matrix)

    def evaluate(self, high, low, rotations):
        high,low,rotations=self._state(high,low,rotations)
        minimum=self.minimum_gap(high,low,rotations)
        if minimum+self.radius+self.cylinder_radius<=1e-10:
            raise ValueError('continuous cylinder axis singularity')
        size=1+24+576+6; total=np.zeros(size); errors=np.zeros(3)
        visits=0; leaves=0; evaluations=0
        rules=[np.polynomial.legendre.leggauss(n) for n in (4,8)]
        exclusion_radius=self.cylinder_radius+self.radius
        gap_polynomials=[self._polynomial(high,low,rotations,cell)-exclusion_radius**2
                         for cell in (0,1)]
        stable_coefficients=[self._stable_coefficients(poly) for poly in gap_polynomials]
        # Shift once with compensated sums. Near either endpoint Horner uses
        # distance from that endpoint, avoiding near-equal norm subtraction.
        def gap_square(cell,t):
            return self._stable_value(stable_coefficients[cell],t)
        def integrand(cell,t):
            nonlocal evaluations
            evaluations+=1
            xi=float(cell-1+t)
            station=NativeRetainedRoundStation(self.element_id,self.reference,xi,self.radius,0.).evaluate(high,low,rotations)
            p=station.centerline_position; radial=np.linalg.norm(p[:2])
            if radial <= 1e-14: raise ValueError('cylinder axis singularity')
            # q=(rho-R-r)(rho+R+r), evaluated on the same quadratic used for
            # contact cuts. This differs from the station norm only at binary64
            # reconstruction roundoff; no force deadband or smoothing is used.
            gap=gap_square(cell,t)/(radial+exclusion_radius)
            # At touching choose the active one-sided generalized Hessian of
            # the C1 penalty. Energy and force remain exactly zero.
            if gap>0: return np.zeros(size)
            normal=np.array([p[0]/radial,p[1]/radial,0.])
            jac=station.centerline_geometric_jacobian
            g=jac.T@normal
            h=jac.T@((np.diag([1.,1.,0.])-np.outer(normal,normal))/radial)@jac
            lift=rotations[cell]@self.reference.half_cell_lift(cell,t)
            sl=slice(18+3*cell,21+3*cell)
            h[sl,sl]+=.5*(np.outer(normal,lift)+np.outer(lift,normal))-normal@lift*np.eye(3)
            force=-self.stiffness*gap*normal
            return self.reference.jacobian(xi)*np.concatenate(([.5*self.stiffness*gap**2],
                self.stiffness*gap*g,(self.stiffness*(np.outer(g,g)+gap*h)).ravel(),force,np.cross(p,force)))
        def quad(cell,left,right,rule):
            pts,weights=rule
            return sum(((right-left)*.5*w*integrand(cell,(left+right)*.5+(right-left)*.5*x)
                        for x,w in zip(pts,weights)),np.zeros(size))
        def integrate(domains):
            nonlocal visits,leaves
            budget=np.array(self.tolerances)
            def panel(cell,a,b):
                nonlocal visits
                visits+=1
                coarse,fine=(quad(cell,a,b,r) for r in rules)
                delta=np.abs(fine-coarse)
                estimate=np.array([delta[0],max(delta[1:25]),max(delta[25:601])])
                return (a,b,fine,estimate,cell)
            parts=[panel(cell,left,right) for cell,left,right in domains]
            while True:
                aggregate=sum((p[3] for p in parts),np.zeros(3))
                if np.all(aggregate<=budget):
                    errors[:]+=aggregate; leaves+=len(parts)
                    return sum((p[2] for p in parts),np.zeros(size))
                index=max(range(len(parts)),key=lambda i:float(max(parts[i][3]/budget)))
                a,b,_,_,cell=parts[index]; midpoint=.5*(a+b)
                if visits+2>self.maximum_intervals or midpoint in (a,b):
                    error=RuntimeError('cylinder quadrature interval budget exhausted')
                    error.integration_diagnostics=dict(element_id=self.element_id,cell=cell,
                        interval=[a,b],panel_count=len(parts),visited=visits,
                        estimated_errors=aggregate.tolist(),allocated_tolerances=budget.tolist(),
                        total_tolerances=list(self.tolerances))
                    error.args=(str(error)+' '+str(error.integration_diagnostics),)
                    raise error
                parts[index:index+1]=[panel(cell,a,midpoint),panel(cell,midpoint,b)]
        domains=[]
        for cell in (0,1):
            poly=gap_polynomials[cell]
            cuts=[0.,*self._roots(poly),1.]
            for left,right in zip(cuts,cuts[1:]):
                touching=bool(np.max(np.abs(poly.coef))<=32*np.finfo(float).eps)
                if right-left>1e-13 and (gap_square(cell,(left+right)*.5)<0 or touching):
                    domains.append((cell,left,right))
        if domains:
            if len(domains)>self.maximum_intervals:
                raise RuntimeError('cylinder initial quadrature interval budget exhausted')
            total=integrate(domains)
        residual=np.zeros(42); residual[:24]=total[1:25]
        tangent=np.zeros((42,42)); tangent[:24,:24]=total[25:601].reshape(24,24)
        self.guard()
        return CylinderWork(float(total[0]),_owned(residual),_owned(tangent),_owned(total[-6:-3]),
            _owned(total[-3:]),minimum,leaves,evaluations,tuple(float(x) for x in errors))

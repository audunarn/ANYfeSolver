"""Static equilibrium of connected native B3-GE beams against one fixed cylinder.

Private development owner: no public admission, restart, dynamics, friction or
self-contact, and elastic sections only. Every element binds one cylinder
contact kernel, and all native retained coordinates are solved.

Equilibrium is found by Newton steps on the elastic potential energy with an
energy line search. Two things make a sliding, tightly wrapped rope solvable:

* A trial step moves each node along the helix given by its own translation
  and rotation step. A rope that slides a distance s along the surface then
  stays on it; a straight move would leave the surface by s**2/(2*R), which
  soon exceeds the micrometre-deep contact zone.
* Load is applied with a reduced contact stiffness, which is then raised in
  stages at constant load (``ContactStages``). Only the state at the declared
  stiffness is accepted, under the declared penetration limit.
"""
from dataclasses import dataclass
from math import fsum
import numpy as np
from anyfesolver.control import SolveCancelled, cancellation_safe_point
from anyfesolver._ge_beam3_native_analysis import NativeBeamAnalysis
from anyfesolver._ge_beam3_native_definition import NativeBeamDefinition
from anyfesolver._ge_beam3_native_generalized_element import NativeGeneralizedStaticElement
from anyfesolver._ge_beam3_retained_nodal_loading import Context, Program
from anyfesolver._ge_beam3_generalized_static_boundary import spatial_jacobian
from anyfesolver._ge_beam3_p5.algebra import skew
from anyfesolver._ge_beam3_p5_seeded.core import sha
from .native_retained_cylinder import NativeRetainedCylinder

PROFILE = 'NATIVE_B3_GE_CONNECTED_CYLINDER_ENVELOPE_STATIC_DEV_V2'
ANGLE_LIMIT = .45*np.pi


class CylinderNotConverged(RuntimeError):
    """One equilibrium search failed; a smaller load step may still succeed."""


@dataclass(frozen=True)
class ContactStages:
    """Contact stiffness factors used in turn at each load; the last must be 1.

    ``working_penetration_m`` bounds trial states and trial paths, so the rope
    can never pass through the cylinder. It is not an acceptance limit.
    ``maximum_bisections`` bounds halving of one load step that fails.
    """
    factors: tuple = (1e-2, 1e-1, 1.)
    working_penetration_m: float = 1e-3
    maximum_bisections: int = 6

    def __post_init__(self):
        if (type(self.factors) is not tuple or not 1 <= len(self.factors) <= 8 or
                any(type(v) is not float or not 0. < v <= 1. for v in self.factors) or
                self.factors[-1] != 1. or any(b <= a for a, b in zip(self.factors, self.factors[1:]))):
            raise ValueError('increasing contact stiffness factors ending at exactly 1 required')
        if (type(self.working_penetration_m) is not float or
                not np.isfinite(self.working_penetration_m) or self.working_penetration_m <= 0.):
            raise ValueError('positive finite working penetration required')
        if type(self.maximum_bisections) is not int or not 0 <= self.maximum_bisections <= 20:
            raise ValueError('bounded load-step bisections required')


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
    profile: str = PROFILE
    diagnostics: dict | None = None


def helical_step(step, node_count):
    """Replace nodal translation d by V(w)d, the end point of its screw motion.

    V(w) = integral of Exp(s*w) for s in [0,1]. To first order the step is
    unchanged, so Newton directions and energy slopes keep their meaning.
    """
    result = step.copy()
    for first in range(0, 6*node_count, 6):
        translation, turn = step[first:first+3], step[first+3:first+6]
        angle = float(np.linalg.norm(turn))
        if angle < 1e-3:
            a, b = .5-angle**2/24, 1/6-angle**2/120
        else:
            a, b = 2*np.sin(angle/2)**2/angle**2, (angle-np.sin(angle))/angle**3
        once = np.cross(turn, translation)
        result[first:first+3] = translation+a*once+b*np.cross(turn, once)
    return result


class NativeCylinderAnalysis:
    def __init__(self, definitions, boundaries, program, contacts, *, gap_tolerance_m=1e-5,
                 equilibrium_tolerance=1e-8, maximum_swept_intervals=128, stages=None):
        """``stages=None`` solves at the declared contact stiffness only."""
        if (type(definitions) is not tuple or not definitions or
                any(type(d) is not NativeBeamDefinition for d in definitions)):
            raise TypeError('exact native definitions required')
        if type(program) is not Program:
            raise TypeError('exact native nodal dead-force program required')
        if (type(contacts) is not tuple or len(contacts) != len(definitions) or
                any(type(c) is not NativeRetainedCylinder for c in contacts)):
            raise TypeError('one exact cylinder kernel per native element required')
        if any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0
               for v in (gap_tolerance_m, equilibrium_tolerance)):
            raise ValueError('positive finite tolerances required')
        if type(maximum_swept_intervals) is not int or maximum_swept_intervals < 1:
            raise ValueError('bounded swept intervals required')
        if stages is None:
            stages = ContactStages((1.,), float(gap_tolerance_m))
        if type(stages) is not ContactStages:
            raise TypeError('exact contact stages required')
        stages.__post_init__()
        if program.targets[0] <= 0. or any(b <= a for a, b in zip(program.targets, program.targets[1:])):
            raise ValueError('positive increasing load targets required')
        if program.pattern.line.rows or program.pattern.couples:
            raise ValueError('cylinder owner supports nodal dead forces only')
        self.native = NativeBeamAnalysis(definitions, boundaries, retained_refinement=True)
        self.context = Context(self.native.model, program)
        self._mechanics = (self.native, self.context)
        self.program = program
        self.contacts = contacts
        for (eid, element), contact in zip(self.context.elements, contacts):
            if (type(element) is not NativeGeneralizedStaticElement or eid != contact.element_id or
                    sha(element.operator.reference.canonical_data()) != sha(contact.reference.canonical_data())):
                raise ValueError('cylinder kernel does not bind native element')
        if len({(c.radius, c.cylinder_radius) for c in contacts}) != 1:
            raise ValueError('one fixed cylinder and constant rope radius required')
        if not gap_tolerance_m <= stages.working_penetration_m < contacts[0].cylinder_radius:
            raise ValueError('working penetration must lie between the gap tolerance and the cylinder radius')
        self.gap_tolerance = float(gap_tolerance_m)
        self.equilibrium_tolerance = float(equilibrium_tolerance)
        self.maximum_swept_intervals = maximum_swept_intervals
        self.stages = stages
        self._stage_contacts = tuple(contacts if factor == 1. else tuple(
            NativeRetainedCylinder(c.element_id, c.reference, rope_radius_m=c.radius,
                cylinder_radius_m=c.cylinder_radius, line_stiffness_n_per_m2=c.stiffness*factor,
                tolerances=c.tolerances, maximum_intervals=c.maximum_intervals)
            for c in contacts) for factor in stages.factors)
        self.identity = self._identity()
        start = self.context.initial
        contact = self._contact(start.mechanical, contacts)
        if min(c.minimum_gap_m for c in contact) < -self.gap_tolerance:
            raise ValueError('initial native cylinder penetration exceeds tolerance')
        self.initial = CylinderAccepted(start.mechanical, start.histories, 0, contact,
            dict(reference_is_contact_equilibrated=False))
        self.initial_identity = sha(self.initial)

    # -- identity -----------------------------------------------------------

    def _identity(self):
        return sha(dict(profile=PROFILE, contacts=[[c.signature() for c in row] for row in self._stage_contacts],
            gap=self.gap_tolerance, equilibrium=self.equilibrium_tolerance, swept=self.maximum_swept_intervals,
            stages=self.stages, program=self.program))

    def _guard(self):
        native, context = self._mechanics
        if self.native is not native or self.context is not context:
            raise ValueError('frozen cylinder owner changed')
        native._guard()
        context.guard()
        if self._stage_contacts[-1] is not self.contacts or self._identity() != self.identity:
            raise ValueError('frozen cylinder owner changed')
        if sha(self.initial) != self.initial_identity:
            raise ValueError('initial cylinder state changed')

    def _checkpoint(self, token, stage):
        """Caller code may run in a cancellation hook, so check the owner after it."""
        cancellation_safe_point(token, stage)
        self._guard()

    # -- mechanics ----------------------------------------------------------

    def _contact(self, state, contacts):
        return tuple(c.evaluate(state.positions[nodes], state.position_low[nodes], state.cell_rotations[i])
            for i, (nodes, c) in enumerate(zip(self.context.nodes, contacts)))

    def _gap(self, state):
        return min(c.minimum_gap(state.positions[nodes], state.position_low[nodes], state.cell_rotations[i])
            for i, (nodes, c) in enumerate(zip(self.context.nodes, self.contacts)))

    def _assemble(self, state, parameter, origins, contacts):
        r, j, _, responses, _ = self.context.assemble(state, parameter, origins)
        if any(sha(response.history) != sha(origin) for response, origin in zip(responses, origins)):
            raise ValueError('plastic section response unsupported by elastic cylinder route')
        work = self._contact(state, contacts)
        for slots, value in zip(self.context.slots, work):
            r[slots] += value.residual
            j[np.ix_(slots, slots)] += spatial_jacobian(value.residual, value.tangent)
        scaled = r/self.context.scale
        metrics = (float(np.linalg.norm(scaled[self.context.equilibrium])),
                   float(np.linalg.norm(scaled[self.context.compatibility])))
        return r, j, metrics, responses, work

    def _proximity(self, state, contacts):
        stiffness = np.zeros((self.context.count, self.context.count))
        for i, (nodes, slots, c) in enumerate(zip(self.context.nodes, self.context.slots, contacts)):
            stiffness[np.ix_(slots[:24], slots[:24])] += c.proximity_stiffness(state.positions[nodes],
                state.position_low[nodes], state.cell_rotations[i], self.stages.working_penetration_m)
        return stiffness

    def _dual_slots(self, element):
        first = self.context.nodal_count+24*element
        return np.arange(first+6, first+24)

    def _project_elastic(self, state, parameter, origins, contacts):
        """Set the section resultants to equilibrium with the current shape.

        Returns the projected state, its assembly, and (energy, sum of absolute
        energy terms, estimated contact integration error).
        """
        r, j, _, responses, _ = self.context.assemble(state, parameter, origins)
        if any(sha(v.history) != sha(o) for v, o in zip(responses, origins)):
            raise ValueError('elastic projection requires unchanged virgin histories')
        change = np.zeros(self.context.count)
        for i in range(len(self.contacts)):
            slots = self._dual_slots(i)
            block = j[np.ix_(slots, slots)]
            if not np.allclose(block, block.T, rtol=0.,
                               atol=64*np.finfo(float).eps*max(1., np.max(np.abs(block)))):
                raise ValueError('elastic dual compliance symmetry required')
            np.linalg.cholesky(-block)  # Refuses a non-positive compliance; no regularization.
            change[slots] = -np.linalg.solve(block, r[slots])
        projected = self.context.advance(state, change)
        values = self._assemble(projected, parameter, origins, contacts)
        if values[2][1] > self.equilibrium_tolerance:
            raise ValueError('elastic resultant stationarity projection failed')
        terms = [*(v.potential for v in values[3]), *(v.potential_j for v in values[4]),
                 -self.context.nodal_work(projected, parameter)]
        energy = fsum(terms)
        scale = fsum(abs(v) for v in terms)
        if not np.isfinite([energy, scale]).all():
            raise ValueError('finite primal energy required')
        return projected, values, (energy, scale, fsum(v.estimated_errors[0] for v in values[4]))

    def _primal_direction(self, r, j):
        """Newton direction of the elastic energy in the free positions and rotations.

        Where the energy is not convex, directions of negative curvature are
        reversed. This affects the path to equilibrium, not the equilibrium.
        """
        c = self.context
        h = j.copy()
        angular = [6*n+3 for n in range(len(c.node_ids))]
        angular.extend(c.nodal_count+24*i+3*k for i in range(len(self.contacts)) for k in (0, 1))
        for first in angular:
            h[first:first+3, first:first+3] += .5*skew(r[first:first+3])
        kin = np.array(c.equilibrium)
        reduced = h[np.ix_(kin, kin)].copy()
        for i in range(len(self.contacts)):
            dual = self._dual_slots(i)
            reduced -= h[np.ix_(kin, dual)]@np.linalg.solve(h[np.ix_(dual, dual)], h[np.ix_(dual, kin)])
        # Scale to a unit diagonal, so lengths and angles compare fairly.
        scale = 1/np.sqrt(np.maximum(np.abs(np.diag(reduced)), np.finfo(float).tiny))
        scaled = .5*(reduced+reduced.T)*scale[:, None]*scale
        force = scale*r[kin]
        direction = np.zeros(c.count)
        try:
            np.linalg.cholesky(scaled)
            solution = np.linalg.solve(scaled, force)
        except np.linalg.LinAlgError:
            # Not at an energy minimum's basin: reverse the directions of
            # negative curvature, so the step still leads downhill.
            curvature, modes = np.linalg.eigh(scaled)
            if not np.all(curvature):
                raise
            solution = modes@((modes.T@force)/np.abs(curvature))
        direction[kin] = -scale*solution
        slope = float(r[kin]@direction[kin])
        if not np.isfinite(direction).all() or not np.isfinite(slope):
            raise ValueError('finite primal Newton direction required')
        return direction, slope

    # -- trial motion -------------------------------------------------------

    def _advance(self, state, step):
        motion = helical_step(step, len(self.context.node_ids))
        fixed = list(self.context.fixed)
        motion[fixed] = step[fixed]  # A partly supported node stays on its support.
        return self.context.advance(state, motion)

    def _angles(self, step):
        c = self.context
        firsts = [6*n+3 for n in range(len(c.node_ids))]
        firsts.extend(c.nodal_count+24*i+3*k for i in range(len(self.contacts)) for k in (0, 1))
        return max(float(np.linalg.norm(step[f:f+3])) for f in firsts)

    def _swept_bounds(self, start, step):
        """Bound centerline speed and acceleration along ``_advance(start, t*step)``.

        A node on its helix has speed |d| and acceleration at most |w||d|. The
        half-cell curve adds a lift that turns rigidly with the cell rotation.
        """
        speed = acceleration = 0.
        for i, (nodes, c) in enumerate(zip(self.context.nodes, self.contacts)):
            move = [float(np.linalg.norm(step[6*n:6*n+3])) for n in nodes]
            turn = [float(np.linalg.norm(step[6*n+3:6*n+6])) for n in nodes]
            first = self.context.nodal_count+24*i
            for k in (0, 1):
                omega = float(np.linalg.norm(step[first+3*k:first+3*k+3]))
                lift = float(np.linalg.norm(start.cell_rotations[i, k]@c.reference.half_cell_lift(k, .5)))
                speed = max(speed, max(move[k], move[k+1])+omega*lift)
                acceleration = max(acceleration,
                    max(turn[k]*move[k], turn[k+1]*move[k+1])+omega*omega*lift)
        return speed, acceleration

    def _swept(self, start, step, limit, token):
        """True if penetration stays within ``limit`` along the whole trial path."""
        if not np.isfinite(step).all():
            return False
        speed, acceleration = self._swept_bounds(start, step)
        if not np.isfinite((speed, acceleration)).all():
            return False
        excluded = self.contacts[0].radius+self.contacts[0].cylinder_radius
        # Floating-point allowances, not a directed-rounding proof.
        eps = 256*np.finfo(float).eps
        speed += eps*max(excluded, speed)
        acceleration += eps*max(excluded, acceleration)
        cache = {}

        def gap_at(t):
            if t not in cache:
                cache[t] = self._gap(self._advance(start, step*t))
            return cache[t]
        if not gap_at(0.) >= -limit:
            return False
        stack = [(0., 1.)]
        visits = 0
        while stack:
            cancellation_safe_point(token, 'cylinder swept path')
            a, b = stack.pop()
            visits += 1
            if visits > self.maximum_swept_intervals:
                return False
            gap = gap_at((a+b)*.5)
            if not np.isfinite(gap) or gap < -limit:
                return False
            width = b-a
            rounding = eps*max(excluded, abs(gap), speed*width)
            lower = gap-speed*width*.5-rounding
            if lower >= -limit:
                continue
            rho_lower = excluded+lower-rounding
            if rho_lower > 0.:
                # At every material station rho'' <= |v|**2/rho+|a| = M, so
                # the gap is at most M*width**2/8 below its end-point chord.
                curvature = speed*speed/rho_lower+acceleration
                if np.isfinite(curvature):
                    ga, gb = gap_at(a), gap_at(b)
                    if not np.isfinite((ga, gb)).all() or min(ga, gb) < -limit:
                        return False
                    allowance = eps*max(excluded, abs(ga), abs(gb), curvature*width*width)
                    if min(ga, gb)-curvature*width*width/8-allowance >= -limit:
                        continue
            middle = (a+b)*.5
            stack.extend(((a, middle), (middle, b)))
        return True

    # -- equilibrium --------------------------------------------------------

    def _line_search(self, state, values, energy, parameter, origins, contacts, direction, slope, row, token):
        """Shorten the Newton step until energy falls and the path is clear."""
        limit = self.stages.working_penetration_m
        current_gap = row['gap_lower_m']
        alpha = min(1., ANGLE_LIMIT/max(self._angles(direction), np.finfo(float).tiny))
        predicted = False
        trials = row['trials'] = []
        for _ in range(self.program.max_backtracks+1):
            self._checkpoint(token, 'cylinder trial')
            trial = self._advance(state, direction*alpha)
            gap = self._gap(trial)
            entry = dict(fraction=alpha, gap_lower_m=gap)
            trials.append(entry)
            if gap < -limit:
                entry['refused'] = 'penetration'
                # Jump once to the fraction expected to be clear, then halve.
                factor = .5
                if not predicted:
                    room, fall = current_gap+limit, current_gap-gap
                    if room <= 0. or fall <= 0.:
                        raise CylinderNotConverged('no clearance left for a trial step')
                    factor, predicted = min(.5, .8*room/fall), True
                alpha *= factor
                continue
            candidate, new_values, new_energy = self._project_elastic(trial, parameter, origins, contacts)
            change = new_energy[0]-energy[0]
            uncertainty = 64*np.finfo(float).eps*max(1., energy[1], new_energy[1])+energy[2]+new_energy[2]
            falls = change+uncertainty <= 1e-4*alpha*slope
            # Near equilibrium the energy change is lost in roundoff. Then the
            # force residual itself must fall.
            residual_falls = abs(change) <= uncertainty and max(new_values[2]) < max(values[2])
            entry.update(energy_change=change, uncertainty=uncertainty, metrics=new_values[2])
            if not (falls or residual_falls):
                entry['refused'] = 'energy'
                alpha *= .5
                continue
            if not self._swept(state, direction*alpha, limit, token):
                entry['refused'] = 'swept path'
                alpha *= .5
                continue
            row['fraction'] = alpha
            return candidate, new_values, new_energy
        raise CylinderNotConverged('line-search limit')

    def _equilibrium(self, state, parameter, origins, stage, trace, token):
        """Newton iterations at one load and one contact stiffness."""
        contacts = self._stage_contacts[stage]
        self._checkpoint(token, 'cylinder equilibrium')
        state, values, energy = self._project_elastic(state, parameter, origins, contacts)
        for iteration in range(self.program.max_iterations+1):
            self._checkpoint(token, 'cylinder iteration')
            r, j, metrics, _, work = values
            _, correction = self.context.step(state, r, j)
            row = dict(parameter=parameter, stiffness_factor=self.stages.factors[stage], iteration=iteration,
                metrics=metrics, correction=correction, gap_lower_m=min(c.minimum_gap_m for c in work))
            trace.append(row)
            if max(*metrics, correction) <= self.equilibrium_tolerance:
                return state, values, iteration, correction
            if iteration == self.program.max_iterations:
                raise CylinderNotConverged('Newton iteration limit')
            try:
                direction, slope = self._primal_direction(r, j)
                if slope >= 0. or self._angles(direction) > ANGLE_LIMIT:
                    # The rope is not held against the surface. Let stations
                    # that nearly touch resist normal motion in the direction.
                    direction, slope = self._primal_direction(r, j+self._proximity(state, contacts))
                    row['proximity_direction'] = True
            except np.linalg.LinAlgError as error:
                raise CylinderNotConverged('singular energy Hessian: '+str(error)) from error
            if slope >= 0.:
                raise CylinderNotConverged('energy does not fall along the Newton direction')
            state, values, energy = self._line_search(state, values, energy, parameter, origins,
                contacts, direction, slope, row, token)

    def _ramp(self, state, load, target, origins, trace, token):
        """Reach ``target`` at the first stage stiffness, halving failed steps."""
        step = target-load
        smallest = step*.5**self.stages.maximum_bisections
        while True:
            parameter = target if load+step >= target else load+step
            try:
                state = self._equilibrium(state, parameter, origins, 0, trace, token)[0]
            except CylinderNotConverged as error:
                trace[-1]['not_converged'] = str(error)
                step *= .5
                if step < smallest or step <= 0.:
                    raise
                continue
            if parameter == target:
                return state
            load = parameter

    def _accepted_states(self, trace, token):
        """Yield the unloaded contact equilibrium, then the state at each load."""
        origins = self.initial.histories
        working, load = self.initial.mechanical, 0.
        for cursor, parameter in enumerate((0., *self.program.targets)):
            working = self._ramp(working, load, parameter, origins, trace, token)
            load, state = parameter, working
            # With one stage this only re-assembles and confirms the ramp result.
            for stage in range(min(1, len(self.stages.factors)-1), len(self.stages.factors)):
                state, values, iterations, correction = self._equilibrium(
                    state, parameter, origins, stage, trace, token)
            r, _, metrics, responses, work = values
            gap = min(c.minimum_gap_m for c in work)
            if gap < -self.gap_tolerance:
                raise RuntimeError('penetration %.3g m exceeds the accepted limit %.3g m at declared contact stiffness'
                    % (-gap, self.gap_tolerance))
            proposed = CylinderAccepted(state, self.context.histories(tuple(v.history for v in responses)),
                cursor, work, dict(parameter=parameter, iterations=iterations, metrics=metrics,
                    correction=correction, reference_is_contact_equilibrated=True,
                    support_residual=r[list(self.context.fixed)].tolist(),
                    full_nodal_residual=r[:self.context.nodal_count].tolist()))
            self._checkpoint(token, 'cylinder atomic commit')
            yield proposed

    def solve(self, *, cancellation_token=None):
        """Return the last accepted state, also when a later load fails."""
        accepted, trace, status, failure = self.initial, [], 'completed', None
        try:
            with self.native._operation():
                for accepted in self._accepted_states(trace, cancellation_token):
                    pass
        except Exception as error:
            if 'already in use' in str(error):
                raise
            status = 'cancelled' if isinstance(error, SolveCancelled) else 'failed'
            failure = type(error).__name__+': '+str(error)
        return CylinderRun(status, accepted, failure, diagnostics=dict(iteration_trace=trace))

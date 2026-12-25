# Native rope on a rigid cylinder (development)

A slender elastic rod (native B3-GE beam elements) slides without friction on a
fixed, infinitely long round cylinder. The route is private: it is not part of
the public contact interface and carries no engineering qualification.

| File | Content |
|---|---|
| `general_contact/native_retained_cylinder.py` | contact energy, force and stiffness of one element |
| `general_contact/native_retained_cylinder_static.py` | connected static solution |
| `examples/general_contact_native_rope_s355_pole.py` | rope pulled 180 degrees around a pole, 1 kN |
| `examples/general_contact_native_rope_cylinder.py` | one full helical turn, 10 N |

## Contact

The contact energy per reference length is `0.5*k*min(g, 0)**2`, where the gap
`g` is the distance from the rope centreline to the cylinder axis minus both
radii. The minimum gap is bounded over the whole element, not sampled. The
integration is adaptive and stops with an error if its tolerances are not met.

Not included: friction, contact of the rope with itself, cylinder ends, change
of the rope cross-section, plasticity, gravity, dynamics and restart.

## Solution method

Newton steps on the elastic energy, with an energy line search. An accepted
state must satisfy the equilibrium tolerance and the penetration limit. Four
measures make a sliding, tightly wrapped rope solvable; none of them changes
what is accepted:

1. **Trial steps follow the arc.** Each node moves along the helix given by its
   own translation and rotation step. A straight move of length `s` leaves the
   surface by `s**2/(2*R)`, while the contact zone is only micrometres deep.
2. **Contact stiffness is raised in stages** (`ContactStages`). Load is applied
   at 1 % of the declared stiffness, which is then raised to 10 % and 100 % at
   constant load. Only the state at 100 % can be accepted. Trial states may
   penetrate up to the working limit (1 mm), and the whole trial path is
   checked against it, so the rope cannot pass through the cylinder.
3. **Negative curvature is reversed.** Where the energy is not convex, the
   search direction is turned so that it still leads downhill.
4. **A slack rope is held in the search direction.** When the Newton step is
   not a usable rotation, stations within the working limit of the surface
   resist normal motion while the direction is computed.

A load step that fails is halved, at most six times.

## Why the first version did not converge

The pole case first used a contact stiffness of 1e9 N/m2. Each half-element
keeps its curved shape, so contact concentrates on short patches, and the
equilibrium itself penetrates 15.7 micrometres at 250 N and 83.9 micrometres at
1 kN. The case allows 10, so no choice of load steps could succeed. The case
now declares 1e11 N/m2; the limit is unchanged.
`test_soft_contact_cannot_meet_the_penetration_limit` keeps this on record.

## Results, 2026-12-25

@@RESULTS@@

## Running

```
set ANYSOLVER_GE_BEAM3_DEADLINE_SCALE=8
python examples/general_contact_native_rope_s355_pole.py
```

The native beam context stops after 120 s by default, which is too short for the
24-element cases; the variable extends the limit (at most eightfold). Both
examples print JSON and return 1 if the full load was not reached.

## Pole load transfer

The pole example passes the contact force and moment to an analytical
Euler-Bernoulli cantilever (outside diameter 0.5 m, wall 10 mm, height 5 m, load
at 4.5 m). This is one-way: the pole's deflection, about 0.6 mm, does not move
the contact surface, and local shell stress in the pole is not calculated. The
rope material (E = 100 MPa, 10 mm diameter) is an effective elastic rod, not
calibrated wire rope; 1 kN strains it by 12.7 %.

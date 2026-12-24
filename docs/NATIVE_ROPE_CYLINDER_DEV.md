# Native rope / cylinder development candidate

Current full-case status (2026-10-29): the 24-element case converged to 10 N,
completing all 16 requested targets without rejected increments (fullrun08).
Final penetration is 7.305 micrometres against the 10-micrometre bound;
force and moment balance norms are 4.805e-9 N and 5.849e-9 Nm. All 28 focused
tests pass and independent OpenAI source/result review found no issue.
The 20-element comparison reached 7.5 N before its execution deadline, so the
full-load mesh sensitivity screen is incomplete. Penalty sensitivity and
deformed self-separation remain unverified; engineering acceptance is withheld.
Exact commands, source identities, results and preserved earlier failures are in
`C:/ANYworkspaceWork/rope-cylinder-b3-ge/TASK.md`, `fullrun08/report.json`,
`fullrun08/verification.json`, and `mesh20-09/report.json`.

This private route uses actual native generalized B3-GE operators and retained
nodal, half-cell rotational and section-resultant coordinates. It does not
change public contact admission or establish engineering qualification.

`native_retained_cylinder.py` integrates the conservative reference-line energy
`0.5 k min(g,0)^2`, with `g = norm(centerline_xy) - R - r`. Its analytic force
and chart Hessian include radial-normal curvature and retained lift rotation.
The owner applies the existing spatial-Jacobian correction exactly once and
scatters contributions for every element. At exact touching the active
one-sided generalized Hessian is selected; force and storage remain zero.
This is a round tube-envelope idealization, not material-surface contact,
cross-section deformation, friction, finite-cylinder caps or self-contact.

Continuous radial clearance uses the quartic squared-distance polynomial's
Bernstein convex-hull bounds with subdivision and conservative floating-point
allowances including intermediate reference/lift scales; coordinates above
1e6 m are refused. These are conservative binary64 engineering bounds, not
formally directed-rounding interval certificates. The subdivision budget retains the remaining lower bound on
exhaustion. Polynomial roots split active integration domains; adaptive Gauss
4/8 differences estimate integration errors, not rigorous integration error
certificates. A Lipschitz estimate bounds/checks the complete accepted Newton
update path against the same penetration limit using the stated floating-point
allowances. Axis-crossing states are refused.

The signed gap is evaluated as `q/(rho+R+r)`, where q is the same quartic
radial-square polynomial used for active cuts. Near t=1 its coefficients are
shifted to that endpoint with compensated binomial sums, then evaluated in
t-1; near t=0 the original coefficients are used. This avoids sample-to-sample
norm-subtraction jitter at touching without changing the force law or adding
a force deadband. Position, normal and Jacobian retain native station data;
their relation to the reconstructed polynomial is consistent to binary64
roundoff. Adaptive integration sums all panel error estimates across both
half-cells and refines the largest normalized contribution until every original
energy/force/tangent tolerance is met, or refuses at the interval budget.

The static owner retains native constraint mapping, definitions and program
guards, the native operation lock, per-target histories, cancellation checks
and atomic accepted-prefix rollback. Callback-time mutation is checked again
before acceptance. Plastic section history changes, distributed loads, restart
and unsupported kernel types are refused. A mandatory zero-external-load
equilibration precedes the load ramp. No accepted target may exceed its gap or
equilibrium tolerance. Existing capacity/deadline controls remain active.

A single clearance-feasibility predictor precedes the existing backtracking
loop. If the angular-limited proposal exceeds penetration tolerance, its initial
fraction is scaled by0.8 times available gap margin divided by predicted gap
decrease. This is only a proposed step: the unchanged endpoint, whole-path and
coupled-merit checks still decide acceptance. Nonpositive margin refuses. The
first correction, current predictor inputs and correction count are reported.
On merit rejection, the same finite backtracking loop uses safeguarded quadratic
merit interpolation (reduction between0.1 and0.5); gap/path rejections halve.
The quadratic proposal uses the actual scaled residual dotted with the scaled
native Jacobian-times-step, rather than assuming an exact Newton direction.
Acceptance still requires the original maximum-metric decrease and geometry
checks. This does not add trial iterations or change numerical tolerances.

The example now explicitly enables a refined contact-replacement **step model**
and bounded adaptive load continuation. The owner defaults remain opt-in. The
step model removes the matching physical contact residual and full spatial
Jacobian from its predictor only, then solves a nonnegative dual normal-compliance
problem with absolute integrated contact forces. Exact physical work, histories,
reported forces and final physical Newton correction remain authoritative.
Measured normal-compliance symmetry/PSD, original unsymmetrized KKT and affine
equilibrium are checked; singular/unsupported predictor systems fall back to
physical Newton. No eigenvalue floors are used, and normal-compliance PSD is not
a structural-stability certificate.

Predictor quadrature includes current and impending linearized contact fronts.
Up to eight rebuilds use roots of `(s+u)^2-(R+r)^2*s`, where s is squared radial
position and u is position dotted with the frozen linearized displacement.
Refined positive-weight integration must agree with the predicted contact force
to `max(1e-12,min(1e-8,0.01*scaled_physical_residual_norm))`; optimizer success alone
is insufficient. Station count is limited to2048 and NNLS iterations to
`min(4096,3*station_count)`. Current geometry/native mechanics remain frozen
within the predictor. The physical integration/penetration/equilibrium controls
are unchanged.

A positive local residual-merit slope does not exclude a refined replacement
proposal before checking its finite endpoint. A saved native counterexample
has positive initial slope2.28e-8 but reduces actual maximum metric5.51e-5 to
9.91e-8 at a swept-admissible endpoint. This changes only the proposal filter:
the actual endpoint must still decrease the maximum physical metric and satisfy
the same endpoint/swept geometry checks. Its physical correction was still
2.998e-6, so it was not accepted as converged merely on those endpoint metrics.

Adaptive controls are frozen and included in owner identity: initial parameter
increment1e-5, minimum1e-9, growth at most2, at most256 accepted subincrements
and512 attempts. Failed convergence attempts halve the actual attempted span,
including target-clipped attempts. Every attempt retains the existing24-Newton/
8-backtrack bounds and uses the same native context/deadline. Accepted internal
parameter is distinct from completed requested targets. Cancellation/failure
returns the last accepted internal subincrement. Compact attempt summaries and
all rejected-attempt diagnostics are retained separately (bounded by512 native
attempt payloads), without silently truncating failed states or traces. These
in-memory accepted states do not add portable restart admission.

The example specifies an infinite fixed z cylinder R=0.5 m, rope radius 0.005 m,
E=1e8 Pa, nu=0.3, density1100 kg/m3, circular-section elastic axial/shear/bending/
torsion stiffness (solid-circle shear factor6(1+nu)/(7+6nu)). The elastic native
section uses an unreachable1e30 yield threshold and refuses plastic response.
Start is clamped in six DOFs; tip dead global+x load ramps to10 N in16 targets.
No gravity is applied. Penalty stiffness is1e7 N/m2, gap tolerance1e-5 m.

The analytic initial helix has radius0.505 m, pitch0.04 m and one complete turn.
Ordinary on-circle Q2 interpolation is not C1 and violates shared native frame
compatibility. It also dips inward4.62016 micrometres at24 elements. That design
was rejected. The adopted C1 quadratic approximation keeps each endpoint on
the helix and sets midside radius to `0.505*(cos(h)+sec(h))/2`, `h=pi/n`; z remains
linear. Endpoint and midpoint frames match the exact quadratic derivatives.
The outward midpoint approximation error and conservative full parametric
geometric error bound are reported. This explicit geometry discretization is
not a change in the physical cylinder or rope radii. The default24-element
case uses the existing retained-refinement constructor flag. Originally proposed48
exceeds default native retained capacity and is refused, not silently run.

Run with source PYTHONPATH and the installed scientific Python:

```
C:/Python/Python314/python.exe -m pytest tests/test_general_contact_native_cylinder.py -q
C:/Python/Python314/python.exe examples/general_contact_native_rope_cylinder.py
```

The example prints JSON, including failure status, last accepted target,
reference versus accepted penetration/storage, reactions, force/moment balance,
last backtrack diagnostics and deformed centerline coordinates. A failed solve
exits nonzero. The output explicitly withholds full-wrap engineering acceptance:
deformed tube self-separation is not certified, mesh convergence has not been
established, and penalty sensitivity has not been qualified. No full-case result
is claimed from tiny development tests.

Renewed development evidence reached the unchanged24-element physical case at
0.0001 N: final metrics `[7.997e-9,1.961e-13]`, physical correction1.658e-9,
gap lower estimate-1.00768e-8 m, global force imbalance about7.84e-9 N and moment
imbalance about1e-11 Nm. This establishes contact-entry convergence only; the
full10 N case remains a separate parent-owned run and is not inferred from it.

The full-replacement predictor uses the native conservative Exp-chart Hessian,
not its spatial residual derivative. After removing all physical contact work,
it inverts the native identity `J = H - 0.5*skew(R)` by adding the angular
correction once per assembled nodal/cell rotation block, before free restriction.
This is valid for the admitted elastic and translational dead-force scope;
the native angular residual can remain nonzero at contact equilibrium.
The predictor checks chart-Hessian symmetry and normal-compliance PSD without
eigenvalue floors. Its affine equilibrium and dual KKT belong to this chart
model. Physical residuals, spatial Jacobians, endpoint merit, swept clearance
and final physical correction remain unchanged and authoritative. Diagnostics
and owner identity name the predictor basis explicitly. The mixed Hessian's
full positive definiteness is neither required nor claimed.

Parent fullrun05 was intentionally stopped after527.328 s with an accepted
partial force0.0023 N; failed0.0031/0.0039 N attempts remain preserved. Its
spatial-compliance asymmetry motivated the exact chart reconstruction. Those
partial states are evidence, not portable restart data or full10 N completion.

The swept-path check retains its128-visit budget and midpoint penetration
refusal, and accepts an interval using either its existing Lipschitz bound or
a curvature bound. For path speed bound V, acceleration bound A and positive
radial lower bound rho_lower from the midpoint Lipschitz estimate,
`M=V²/rho_lower+A` bounds radial second derivative above. Continuous endpoint
gap lower bounds ga,gb therefore give `min(ga,gb)-M*dt²/8` throughout the
interval. The actual supplied increment is used once. V and A include the
norm of the current rotated reference lift, including admitted frame roundoff;
nonfinite bounds cannot certify an interval. Arithmetic allowances are applied;
this is not a formal directed-rounding certificate. Cached gaps live only
within one swept call, with cancellation and identity guards retained.

The preserved fresh-reference0.0015 N proposal diagnostic exhausted the old
bound at129 visits while sampled penetration stayed below0.07 micrometres;
the curvature bound checked that same path in3 visits. This explains a
globalization limitation without establishing full-load convergence. Tests
separately cover supported native tangential motion and a geometry-only
equal-clearance penetrating chord; the latter is not a mechanical solve claim.

Predictor quadrature refinement replaces obsolete nonlinear Newton-prediction
cuts with current-contact and candidate-linearized fronts. It retains every
domain and the2048-station cap. Affine-gap extrema partition the root search,
not the integration rule: stable signed gaps bracket narrow negative pockets,
and bounded Brent solves locate the fronts. Squared-equation candidates retain
the nonnegative signed-radius branch check and supplement isolation; proximity
to zero alone does not make a candidate an integration front. Exact-zero
tangencies are retained. Polynomial extrema extraction remains floating-point
and is not claimed formally complete or certified. Positive-width panels keep
their weight; a quadrature abscissa that rounds to a forbidden half-cell seam
uses its nearest admissible binary64 value. No front is merged to satisfy the cap.

At the saved unaccepted fullrun07 attempt18 state, the former first refinement
refused2360stations. The repaired predictor finishes with1376stations and
future-force integration error3.51e-10 against the unchanged1e-8 gate. Its full
physical endpoint reduces maximum residual metric0.14791 to0.007789, gap remains
above-2.369 micrometres, and the swept check passes. This is a single-proposal
development comparison, not a restart or completed solve. An analytic narrow
pocket test intentionally missed by unsplit8/16Gauss rules verifies both front
boundaries and the integrated resultant independently.

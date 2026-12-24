# Native rope and one-way S355 pole development case

`examples/general_contact_native_rope_s355_pole.py` constructs a native B3-GE
rope around a fixed analytic cylinder and transfers its accepted contact wrench
to a separate analytical Euler–Bernoulli hollow cantilever. The pole result is
**overall bending**, not shell contact stress, local indentation, ovalization,
two-way flexible contact, plastic capacity or a design-code assessment.

## Geometry and mechanics

The pole is vertical,5m high, outside diameter0.5m, wall10mm, inside diameter
0.48m, clamped at z=0. Its reference elastic properties are E=210GPa,nu=0.3,
density7850kg/m³ and yield reference355MPa. Density does not introduce gravity.

The rope lies at z=4.5m. Starting at the externally clamped upper-right end
(1,+0.255,4.5)m, it runs1m left to the top tangent, wraps180° around the left
side, then runs1m right from the lower tangent to (1,-0.255,4.5)m. The lower
end receives a dead +X force ramp to1kN. The clamp is external to the pole;
its reaction is not transferred to the pole. Out-of-plane/end rotations at the
upper rope end are clamped, so this is a bending rod, not an ideal string.

The rope uses diameter10mm,E=100MPa,nu=0.3,density1100kg/m³, the same effective
elastic circular rod idealization as the earlier native-cylinder example.
EA≈7854N means nominal1kN axial strain≈12.7%; these are not calibrated steel
wire-rope constitutive data or a tensile-capacity assessment. The native model
retains finite-rotation geometry. Its elastic reference is the curved U shape;
constructing this stress-free reference does not simulate bending a straight
manufactured rope into position.

The24-element discretization uses6 elements per straight leg and12 on the arc.
Arc endpoints have exact centerline radius0.255m; tangent-compatible quadratic
midsides use radius `0.255*(cos(pi/24)+sec(pi/24))/2`, with the disclosed outward
geometry error. Shared tangent directions are continuous at both joins.
Initial physical residual, continuous gap lower bounds and contact storage are
checked rather than assuming numerical zero. Reference preparation is not an
unreported cylinder-radius or clearance adjustment.

Contact is frictionless radial tube-envelope penalty against the fixed infinite
analytic0.25m-radius cylinder, with line penalty1e9N/m². At1kN the ideal string
estimate T/R≈4000N/m suggests about4µm penalty penetration; this estimate is
not a measured equilibrium result. Gap tolerance remains10µm; equilibrium
and physical correction tolerance remain1e-7. Integration tolerances remain
(1e-9J,1e-7N,1e-4 tangent units), maximum256 physical quadrature intervals.
The existing predictor,2048-station limit and swept bounds are unchanged.
Adaptive continuation starts at factor1e-7 (0.0001N), with the existing256
accepted-subincrement/512attempt bounds and single context deadline. No gravity,
friction, self-contact, cylinder endcaps or rope plasticity are modeled.

This case explicitly enables the optional physical-Newton-first sequence.
An angular-limited physical Newton endpoint is checked before the contact QP.
Only actual strict residual-metric decrease, endpoint gap and swept clearance
permit trial advancement; histories still commit only at the existing physical
convergence gate. A refused probe counts toward the same maximum9 candidate
trials, even if its gap prevents residual assembly. QP/fallback retains the
remaining budget and reuses an exactly repeated refused physical endpoint.
Cancellation, identity mutation and integration failures remain failures.
The older helix example keeps the defaultFalse sequence. This optimization
was motivated by full01: QP refinement often refused while full physical
Newton steps converged. Full01 was intentionally stopped after320.4384532s,
with its0.0127N accepted prefix and process cleanup retained.

The final case configuration disables both predictive-contact QP flags and
retains physical-Newton-first. In full02, the last accepted3.2767N increment
used12iterations:4 direct Newton accepts and8 QP refusals, each exhausting
8future-integration refinements before the unchanged physical fallback
converged. Those8 fallback steps reused the refused physical probe. For this
observed increment, disabling the unused QP leaves the mechanical path
unchanged and removes its computation; this does not guarantee the QP could
not help at another load. Full02 was intentionally stopped at534.0645577s,
with accepted-prefix evidence and zero owned processes. Fresh full03 uses the
same physics, targets, adaptive controls, acceptance tests and one context
deadline; it does not restart from either partial result.

## Pole load transfer and recovery

Sum actual accepted native contact force and moment **on the rope**. Negate
both to obtain the pole wrench F and M about the global origin. At the beam
load point c=(0,0,4.5), apply F and the free couple C=M−c×F. This preserves
the contact couple as well as its lever arm. Do not transfer the external
rope clamp reaction or simply assume an ideal2T pole force.

The exact small-displacement prismatic Euler–Bernoulli solution includes axial
extension and Saint-Venant torsion. With OD=D and ID=d:

- A=π(D²−d²)/4=0.01539380400259m².
- I=π(D⁴−d⁴)/64≈0.00046219896518m⁴; J=2I.
- Base reactions are −F and −M.
- Below the load, section moment is C+(0,0,4.5−z)×F; above it force/moment
  vanish, while displacement continues with the load-level slope.
- Signed axial surface stress is σzz=Fz/A+(Mx*y−My*x)/I, positive in tension.
  Stress is reported in Pa, displacement in m, moment in N·m. At the load
  level the section result is the lower-side limit.

Primary plotting field is signed axial-plus-bending normal stress, not von
Mises. Torsional surface shear is separately reported. Transverse shear stress
and local contact stresses are not recovered. No fake finite-element mesh or
contours are implied by the analytical beam fields.

For orientation only, an ideal2kN horizontal pole force with no free couple
gives9kN·m base moment,4.868MPa extreme bending stress,0.626mm displacement at
z4.5 and0.730mm at the top. Actual results must use the solved contact wrench.
Such pole motion exceeds the10µm contact tolerance: **the plotted displaced
pole and fixed-cylinder rope are not a mutually compatible contact solution**.
This intentional one-way model estimates global pole response only.

## Evidence and limits

Focused tests check native geometry/zero-load admission, annular section values,
signed stress, ideal cantilever values and independent virtual-work displacement
including free couples and origin shifts. Rejected loads/heights are tested.
Run with source PYTHONPATH and C:/Python/Python314/python.exe:

```
python -m pytest tests/test_general_contact_native_rope_s355_pole.py -q
python examples/general_contact_native_rope_s355_pole.py
```

Exact bounded run receipts, failed attempts and partial accepted snapshots live
under C:/ANYworkspaceWork/rope-cylinder-b3-ge/pole-s355. Partial snapshots are
evidence only, not restart objects. A failure report retains the last accepted
rope load and labels the corresponding pole result accordingly. Mesh, penalty,
constitutive calibration and engineering acceptance remain separate work.
The earlier10N helix example and all its evidence remain unchanged.

## Current result: target not converged

The final bounded attempt `pole-s355/full03` ended at the existing960s context
deadline; process wall time was962.7306592s and cleanup verified zero remaining
owned processes. **The requested1kN equilibrium was not reached.** It retained
21accepted internal increments to39.3215N, with0of16requested load targets
completed. Four larger attempts hit the unchanged24-Newton-iteration limit;
the last unaccepted attempt at52.4287N reached the deadline. All are preserved.

At the accepted39.3215N prefix only:

- Equilibrium metrics `[5.32312e-9,8.04188e-15]`; physical correction5.18343e-13.
- Penetration lower-bound magnitude2.626918µm, within the10µm gate.
- Pole contact force approximately(78.38997,−0.0281674,0)N.
- Applied base-origin moment approximately(0.126753,352.754855,0)N·m.
- Extreme base normal stress±0.190803MPa; top X displacement0.0286204mm.
- Contact-height X displacement0.0245317mm.
- Maximum global force/moment balance components7.11e-9N and3.20e-8N·m.

These values must not be displayed as1kN results. The ideal2kN pole calculation
above remains a separate analytical reference, not substituted native output.
The combined contact/pole suite passed38tests after the Newton-first repair;
the subsequent case-only QP-disable configuration passed the4focused pole
checks. Independent source review found no outstanding mechanics defect in
the reviewed paths. Full-load, mesh and engineering acceptance remain unmet.

A prospective next development step is iteration-aware continuation: avoid
doubling the increment after a21–23iteration accepted solve, and grow only
after inexpensive convergence. First compare one bounded load interval against
the preserved baseline, retaining all physical gates, requested-target counts,
rollback and timer bounds. This may avoid the observed repeated failed large
increments, but does not establish that1kN will converge within a new budget.
That proposal was not implemented in the preceding milestone; separately
authorized continuation work below supersedes that implementation status.

Parent verification of the retained state independently recovered the signed
pole stress field (maximum discrepancy5.82e-11Pa) and virtual-work top
displacement (discrepancy3.39e-21m). Global force/moment imbalance norms were
7.1346e-9N and3.21057e-8N·m. The partial-state plot and verification record are
`pole-s355/full03/pole-partial.png` and `independent-verification.json` in the
external evidence folder. Both distinguish accepted39.3215N from the unmet
1kN target. This verifies the reported partial state, not full-load acceptance.

## Authorized continuation development

The case now opts into iteration-cost control and a spatial-rotation secant
initializer. The next step grows only after at most5Newton iterations, holds
for6–12 and halves above12, using the actual accepted span after truncation.
Old examples retain their defaults. Failed trials still halve their actual
span; all attempt/subincrement limits remain unchanged.

The secant uses the last two accepted states, compensated high/low position
differences, spatial relative rotation logarithms `log(Rnew*Rold.T)` and
resultant differences. It never extrapolates histories. Ratio is bounded by2,
angular increment by0.45π. Actual endpoint gap, swept path and strict physical
residual-metric decrease must pass; the initializer consumes one slot from the
same candidate budget as Newton-first and fallback. Baseline/candidate metrics,
contact norms and refusal reasons are recorded. Final acceptance still needs
the original equilibrium and physical correction criteria.

An explicit private elastic continuation API supports separately bounded
processes; the old generic `checkpoint=` argument remains refused. Export is
limited to owner-issued converged elastic endpoints. A separately retained
receipt supplies the expected packet digest on import. Packets bind full
owner/native/context/program/control identities, governing-source hashes,
Git revision when available (otherwise explicitly null), NumPy version,
state, virgin-history digest, parameter, derived target cursor, provenance,
cumulative attempt/subincrement counts and all rejected-attempt evidence.
This is integrity/provenance checking, not cryptographic authentication or
universal portable restart qualification.

Import requires a fresh owner/context and snapshots caller data before user
callbacks. It validates native state/frames/supports, requires virgin elastic
history, and recomputes physical contact, equilibrium and Newton correction.
All original tolerances apply. No secant predecessor is imported. Normal
new-process deadlines apply; active timers and cumulative budgets never reset.
Cancellation/model mutation preserve the admitted accepted prefix. Export after
a deadline checks identities/issued state and serializes, without new mechanics.

Optional `stop_parameter` bounds an execution segment within the unchanged
program. A converged intermediate endpoint returns `segment_completed`, not
full-case `completed`; target counts derive from the actual parameter. The
first comparison uses exactly39.3215N before proceeding to higher loads. Older
centerline snapshots lack the packet and cannot seed continuation. Earlier
failures and consumed budgets remain preserved.

### Reviewed physical Newton lookahead (2026-10-30)

The optional private `physical_newton_lookahead` control requires
`physical_newton_first`; both are enabled in this pole example. The ineffective
secant initializer is disabled. A first physical Newton endpoint that fails only
merit may be used as an unaccepted intermediate point. Its endpoint clearance and
entire swept segment must pass before a second, angular-limited physical Newton
correction is evaluated. The final endpoint must decrease the original iterate's
actual residual metric and pass its own clearance and intermediate-to-final swept
segment. Both endpoints consume the existing shared nine-candidate budget.
Histories commit only after the unchanged equilibrium and physical-correction
tests. A singular intermediate Jacobian refuses this optional aid and falls back;
cancellation, mutation, deadline and other numerical failures retain their normal
meaning. This is neither nonmonotone acceptance nor a force-law modification.

The frozen 9.0112 N checkpoint diagnostic at target9.8304 N measured original
metric0.8192, first physical Newton metric1.9193976, and corrected metric0.2121837.
Both swept segments passed; final envelope gap was−0.353504µm. Its remaining
physical correction1.34924e-5 means this was a useful step, not equilibrium.
Secant lookahead and normal-gap correction did not beat the original metric and
were not adopted. Evidence: `pole-s355/lookahead12/diagnostic.json` and
`pole-s355/secant-gap11/diagnostic.json` in the external task evidence directory.

One task-specific migration script binds the exact old9.0112 N packet, full
physical descriptor, old owner, governing source hashes and native revision. It
permits only the reviewed static-source repair and lookahead-on/secant-off control
delta. The migrated record is explicitly marked MIGRATED, preserves mechanical
state, histories, cumulative counters and failed evidence, and requires ordinary
full physical import validation before advancement. It is not a general source
compatibility override, and does not claim the new owner issued the old state.

### Interval and high-penalty tangent evidence

Interval16 retained19.6608N before the240s context deadline (process242.7953821s,
cleanupzero), with7acceptedincrements and no load rejection before thedeadline.
The exported packet remains a valid partial equilibrium; target1kN is not reached.
At the frozen19.6608N state and target21.2992N, diagnostic17 found all four tested
lookahead corrections failed original-baseline merit or gap. Quarterfirst alone
passed: metric1.42761 versusbaseline1.6384, with valid clearance/sweptpath.
No extra lookahead variant was adopted. Diagnostic18 checked the actual current
high-penalty assembled tangent along its Newton direction: centeredh1e-3 gives
relativeL2error3.23572e-7 (h1e-4 gives3.35128e-6, consistent with cancellation).
No material directional tangent inconsistency was observed. Detailed records
and rejected candidates remain in lookahead-fractions17 and directional-fd18.

### Current paired globalization policy

Following the interval16 plateau, the pole example disables lookahead and secant,
retains physical-Newton-first, and explicitly enables geometric merit backtracking
and proportional iteration-cost continuation. Rejected merit trials halve their
fraction; actual residual, clearance, swept-path and shared candidate checks are
unchanged. The next increment uses the actual accepted load span multiplied by
clip(sqrt(10/max(iterations,1)),0.5,1.5), with factor0.5 after more than16 iterations.
The original quadratic merit interpolation and earlier cost controller remain the
defaults for other owners. Bounds remain24 Newton iterations, nine candidates,
256 accepted increments and512 attempts, cumulative across validated continuation.

This is a final paired controller experiment motivated by diagnostic17's valid
quarter-step and the fixed-increment plateau; it is not evidence of1kN convergence.
A second exact task-specific migration binds interval16's19.6608N packet and the
reviewed source/control delta. Original and migrated source provenance and failed
attempt records are retained separately. Source-independent restart is unsupported.

### Current elastic primal energy globalization

The pole case now opts into `primal_energy_merit`. Other owners retain their
previous defaults. This supersedes residual-norm merit for intermediate iterates
only; load states still commit exclusively after the original full native residual,
physical Newton correction, clearance, history and mutation/cancellation checks.

The native operator supplies Π(q,p)=p·k(q)−Ψ*(p). On the admitted virgin elastic
branch, r_p=k−Cp and H_pp=−C, with positive definite C. Each trial kinematic pose
first receives p*=p−H_pp⁻¹r_p, the stationary maximum over dual resultants.
There is no minimization of the indefinite mixed potential. The projected value
Φ(q)=ΣΠ(q,p*)+U_contact−W_nodal uses the actual native/contact values and nodal
work exactly once. The native Exp-chart Hessian is reconstructed from its spatial
Jacobian with the angular residual correction, then reduced by the exact Schur
complement. Singular or non-descent directions refuse the increment; no stiffness
floor, constitutive change or regularization is introduced.

Every projected pose costs at most two native assemblies and one physical contact
assembly. Accepted trial data are cached for the next iteration, with guards
rechecked. Up to nine kinematic trial poses use angular-limited geometric halving,
actual Armijo energy decrease and the existing endpoint/swept clearance gates.
If energy differences are unresolved within64ε times the absolute energy-term
sum (at least1J), the candidate instead must satisfy the old strict actual residual
merit decrease. This numerical allowance does not change equilibrium tolerances.

Frozen energy-proof22 at35.4257N checked the proposed38.1242N step: energy-gradient
finite-difference absolute errors were6.28e-13 and7.32e-13J; reduced/full Newton
step relative difference1.53e-12. Fullalpha1 reduced actualpotential by0.00126378J,
with gap−2.446µm and a valid swept path, despite increasing force-residual norm.
This supports the changed iterate globalization, not acceptance of that trial.

Actual contact localization at35.4257N: active reference length0.287355m,
integrated scalar normal line force110.850N, mean pressure385.759N/m, peak2413.59N/m
near the straight/arc junction. Pressure is nonuniform; neither the uniform-string
estimate nor extrapolation of this peak establishes1kN clearance feasibility.
Exact task-specific migration25 preserves the35.4257N packet and permits only this
reviewed source/globalizer change, followed by full ordinary physical import.

Energy resolution also includes the sum of the baseline and candidate contact
quadrature energy-error estimates. These adaptive estimates are not certified
error bounds. A decrease smaller than that combined numerical allowance cannot
claim resolved energy descent and must pass the strict residual fallback.

The first requested load target62.5N converged in energy-interval29
(process206.2531014s, zero remaining owned processes), with envelope penetration
3.89881097µm. This is a partial result, not1kN. Three rejected load attempts are
preserved. After the first charged endpoint-gap rejection, the energy branch now
uses the already reviewed clearance-fraction estimate, capped at half the current
fraction, leaving the remaining candidate slots for actual evaluation. It never
accepts the estimate without the original energy, physical clearance and swept
checks. Focused energy-feasibility30 passed8 checks including the exact62.5N
source-only migration and ordinary physical import. No physical parameter changed.

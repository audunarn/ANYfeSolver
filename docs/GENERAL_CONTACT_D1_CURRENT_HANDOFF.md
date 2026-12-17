# Current installed D1 development handoff

The current planar D1 handoff uses the private654-payload package, SHA256
`b9e14929a2e663112bfec1b542328eb5662431b6740b2dd218a7aa1a4a10b00a`.
The648-package runs below retain their historical identities. Their unaffected
normal-route evidence is reused by a traced22-payload source-impact analysis,
non-author source scrutiny and36 passing installed continuation/state/refusal
checks. The new wheel also passes both original no-contact performance gates.
This is implemented/tested current delivery, not engineering acceptance or release;
independent pressure assessment and genuine positive cutback remain open.
See promotion and retained raw evidence (archived, not in this checkout).
No broader finite/beam/native row is promoted by this normal-route analysis.
The registered fixture is 16 Q4 source faces
and 32 deformable S3 target faces, a 0.018 N physical bump and 0.04 m target
slide, with press/slide/open/recontact and two increments per phase. The compact
two-S3 example is a separate development fixture.

## Public usage

Use new output paths and an applicable execution supervisor. The completed
development scope is closed and supplies no authority for another execution.
From `C:/ANYworkspaceWork/ANYsolver-contact-main-reconcile-20261001`:

```powershell
$env:PYTHONPATH='C:/ANYworkspaceWork/contact_generic_beam_regression_delivery_20261010/installed-candidate-lazy-v2/site;C:/ANYworkspaceWork/ANYsolver-contact-main-reconcile-20261001'
$env:NUMBA_DISABLE_JIT='1'
$env:NUMBA_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1'
$env:VECLIB_MAXIMUM_THREADS='1'
C:/Python/Python314/python.exe -m scripts.general_contact_d1_interior_press_dev NEW-force.json --source-columns 4 --source-rows 4 --target-columns 4 --target-rows 4 --force-n 0.018 --reference-slope 0.0001 --target-young-multiplier 5 --source-support perimeter --load-shape physical_bump --slide-body target --target-reference-full-left-clamp --target-left-edge-motion --four-phase --slide-distance-m 0.04 --q4-gap-certificate overlap_local_dev --record-accepted-poses --record-swept-fractions
C:/Python/Python314/python.exe -m scripts.general_contact_d1_displacement_cycle_dev NEW-displacement.json --fixture NEW-force.json
C:/Python/Python314/python.exe -m scripts.general_contact_d1_displacement_cycle_dev NEW-displacement-assess.json --fixture NEW-force.json --assess-saved NEW-displacement.json
```

Displacement control replaces external nodal loads with one source-uz row
derived from the bump weights, q=sum(w_i*u_zi). Its endpoint is
−9.340222503369683e-5 m and its NCP scale is 0.013376864330719142 N.
The work map is sum(f_i*delta_u_zi)=−0.018*delta_q. Source interior normal
variations remain free subject to this one row; source rotations remain free.
Physical force/moment assessment denominators are 0.018 N / 0.018 N m.

For an actual displacement split, add `--max-path-fraction 0.25` to a fresh
invocation, then use `--restart NEW-prefix.json` in the continuation. Prefix
output bytes must be retained and bound to the continuation. The helper checks
finite prefix poses/counts and equality of its terminal pose with checkpoint
displacements before advancement. Earlier prefix poses are caller-supplied
evidence; a terminal checkpoint does not authenticate those earlier fields.
The saved complete-route comparison checks every prefix/suffix pose and the
complete final structural/contact/path checkpoint at absolute tolerance1e-10.

## Evidence and scope

Fresh installed force and displacement cycles each completed eight poses in
196.2782224 s and 197.1679296 s, respectively. A genuine displacement 2+6 split
completed and matched every pose/history/full final checkpoint exactly (zero
differences at 1e-10). All 25 unique focused refusal/mutation cases passed across
the retained initial suite and its one repaired temp-directory case.
Independent minimum projected skin gaps were −3.902508872998519e-5 m (force)
and −3.902508872997985e-5 m (displacement), within the 50-micrometre budget.
The fresh terminal reduced equilibrium/reaction defects were 5.56e-11 and
4.74e-11 relative to 0.018 N, with exact control tracking and positive recontact.

Raw evidence is at
`C:/ANYworkspaceWork/contact_d1_current_delivery_20261009`:
`PREFLIGHT.json`, `SOURCE_IMPACT.json`, fresh force/displacement outputs,
the real displacement prefix/continuation, `VERIFICATION.json`,
`RESTART_COMPARISON.json`, immutable per-attempt logs/bindings/runtime records,
`focused.xml`, `OUTCOME.md` and `CLOSURE.json`.

The saved gap checker independently reconstructs physical skins and bounds
projected gaps, while its stored residual/wrench summaries are labelled as
reported-metric checks. Separate terminal current-owner queries validate the
checkpoint, assemble current structural/contact forces, and check reduced
equilibrium, reactions, controls, NCP and physical force/moment balance.
The helper's `complete_pose_history_checkpoint_correspondence` flag means
complete inventory plus finite-shape, control, norm and endpoint consistency.
It does not authenticate arbitrary intermediate fields. `RESTART_COMPARISON`
separately establishes full intermediate equality for the actual bound runs.

Historical package comparison finds 336 of 433 payload hashes identical and 97
changed, including D1 admission, static path and restart owners. The retained
historical two-pose force prefix permits numerical field comparisons. Historical
full force/displacement/control/preflight sources are unavailable; the weighted
displacement helper is an explicitly current development reconstruction around
the documented controls. The accepted historical scientific evidence remains
historical evidence. Current testing does not transfer acceptance, establish
release readiness or qualify broader fixtures/refinement/contact profiles.

Required repository source inputs are the force and displacement entrypoints,
`scripts/general_contact_d1_mixed_mesh_jet2_schur_press.py`, and the physical
skin/gap helpers in `examples/general_contact_d1_interior_controls_dev.py` for
saved assessments. Use the existing installed dependencies, including ANYmaterial,
NumPy and SciPy. Immutable copies/hashes of these inputs are retained in the raw
candidate bindings and each applicable attempt. No build was needed for D1.

A final helper cleanup moves refused restart parsing before installing the global
sweep diagnostic hook. Two additional in-process refusal regressions pass with
zero solver calls and unchanged method identity. Separate evidence/scope:
cleanup outcome (archived, not in this checkout),
13.1183533/60 measured seconds, unused balance closed. Complete numerical cycles
are reused by impact; package/physics are unchanged.


Actual open6+2 displacement restart also passes: every pose/history/full final
owner state and checkpoint hashes match exactly. Open pressure/force are zero,
gap nonnegative, both resumed recontact forces positive. Separate measured
DEV420 CLOSED212.5466203/420 s, peak343.258MiB, three passes, unused closed.
Evidence: ../../contact_d1_current_acceptance_20261009/open-restart/OUTCOME.md;
lead and independent supporting inspection agree for this gate only.

## 9 October current response delivery

The unchanged verified private package now has new analytical4/8/16 response
assessments (48 predicates), a matched deformable-target174-coordinate/25-mode
assessment (7 gates), and12 connected final contract checks passing. Independent
contact geometry/work and a zero-seeded contact KKT reference are used; the
structural FEM branch is shared and that limitation remains explicit.

The physical two-S3 target has a real crease. A new conditional first-derivative
C0 union-boundary assessor passes complete central and both one-sided work checks
at the original perturbations/orders. It does not prove a smooth Hessian or broad
feature admission. The earlier strict-incidence refusal remains retained NONPASS.

Both current model and complete analysis fingerprints match the retained
2028-coordinate spatial case. This is identity only: fresh both-pose equilibrium,
L1 force complementarity, independent gaps and all35 original spatial predicates
remain unmeasured. The complete current response family remains PARTIAL, with no
engineering acceptance or release. Historical11 analytical predicates were not
recovered and are not relabelled by the new48 checks. Frozen DEV540 family and
scientific-acceptance boundaries remain unchanged.

Evidence: ../../contact_d1_current_acceptance_20261009/response-assessment/,
including OUTCOME.md, FINAL_HANDOFF.md, FINAL_BINDINGS.json,
REVIEW_RESPONSE_DELIVERY.md and integrating-lead CLOSURE.json.
DEV900 CLOSED716.8158948/900 process-wall seconds, peak451.598MiB;12 attempts,
8passes/3nonpasses/1timeout, live0. Unused183.1841052seconds CLOSED, not pooled.
No product/package/physics/default changes; existing installed cycles are reused
by impact. No complete-route twofold speed claim is made.
## 9 October spatial response gap closed

All35 original spatial predicates PASS on both authenticated2028-coordinate fields,
with14 connected refusal/reassembly checks PASS and identical metrics. Fresh full
current structural/contact equilibrium, L1NCP, independent physical gaps, actual242
free directions/169supports, physical bins/wrench and source/target responses pass
unchanged gates. Worst independent penetration0.124422micrometres within50;
max target response1.8873% within2%. This is current installed operators at supplied
fields; no new trajectory, material-history restoration or acceptance transfer.

Evidence: ../../contact_d1_current_acceptance_20261009/response-assessment/spatial-v3/,
OUTCOME_SPATIAL.md, FINAL_SPATIAL_HANDOFF.md, FINAL_SPATIAL_BINDINGS.json,
results/spatial35.json, results-final/checks.json and lead CLOSURE.json.
DEV600 CLOSED236.2939124s/600,peak406.957MiB,two passes/live0;
363.7060876unused CLOSED,not pooled. Exact private648-payload package unchanged.
Earlier responseDELIVERY/spatialidentity-only records remain chronological evidence.
Non-author final supporting review/disposition pending; engineering acceptance,
old frozen family/native/cut-front gates and release remain separate.
No full-route speedup claim or repeated solver trajectory/build occurred.

## 9 October current D1 disposition and next public delivery

Non-author spatial supporting review complete: no consequential false-PASS defect;
35/35 supplied-field predicates and14 final checks supported. Integrating lead
retains exact current planar elastic/vonKarman16Q4/32S3 workflow as implemented/tested,
independently accepted=false,released=false. Distinct48/7/35 assay fixtures do not
qualify arbitrary models. Old DEV540 family/scientific, cut-front/mesh-uniform, native
and historical provenance limits remain explicit; application admission unchanged.
Raw response-assessment: REVIEW_SPATIAL_METHOD_RESULT.md,
SPATIAL_SUPPORTING_REVIEW_DISPOSITION.json, D1_DISPOSITION_PROPOSAL.md,
LEAD_D1_CURRENT_DISPOSITION.md and D1_CURRENT_DISPOSITION_BINDINGS.json.
No numerical replay/build/product change for disposition. Next bounded delivery:
existing finite-Q4 tilted relative-motion public full saved output/assessment and
restart/refusal guide, prospective DEV360/60reserve under standing approval.
S3 native TL/director/state guards remain intact. FullC0-C9 still incomplete.


## 9 October — finite-Q4 public development handoff

Existing finite Q4/Q4 tilted relative-motion route now saves all16 poses, complete
pressure/history/snapshot/material records and original checkpoint. Public saved
assessment PASS16; final focused20checks0fail/error/skip. Current bare and rich
open15→16 actually advance; terminal16→16 has zero new increments. Physical skin
and original-Q1 gap checks are independent; residual/NCP are producer-reported,
terminal state binding guards do not replay constitutive semantics. Exact profiles,
default four-step CLI and existing flags/core remain unchanged.

Fresh16:70.53658059999725s,195.9921875MiB. Final:34.68209659999411s,221.1015625MiB.
TILTED_RELATIVE_PUBLIC_DEV360 CLOSED207.84041009999783s;152.15958990000217unused
CLOSED,not pooled,live0. Six attempts4PASS/2NONPASS; historical compatibility refusal
and final-v2 seal-representation comparison failure preserved.
Package wheel6f4f4023f0193b8c1c52fc788258091c5e6664107460b26079b97cc75680df66
unchanged,648payloads and303 final private imports verified; JITdisabled/Numba1/pools1.
Separate non-author same-family source/result review found no blocker; explicit
different-family/scientific assurance restrictions remain unmet. Implemented/tested,
engineering acceptance=false,released=false; no speedup or full programme claim.

Guide: docs/GENERAL_CONTACT_TILTED_RELATIVE_HANDOFF.md. Raw:
C:/ANYworkspaceWork/contact_tilted_relative_public_delivery_20261009/
OUTCOME.md,FINAL_HANDOFF.md,FINAL_BINDINGS.json,REVIEW_FINAL_V3.md,CLOSURE.json,
CLOSURE_LEDGER_BINDING_DELTA.json. Current final20 source/result identities and
retained failures are bound there. No replay of any consumed stage.

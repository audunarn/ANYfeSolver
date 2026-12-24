# Current status

Checked 2026-12-17 against `main` at `45b27795d`. Update this page when a merge
adds a capability, changes a result or closes an open item.

## Version

| | |
|---|---|
| This repository | `ANYfeSolver` 0.5.1 and `ANYfeSolver-results` 2.2.0. Neither is published or tagged. |
| PyPI and GitHub | Pre-releases `0.5.0a1` and `2.2.0a1`. The last stable release is `ANYsolver` 0.4.7, under the old name. |
| Python | 3.14 only, since 2026-12-08 ([#105](https://github.com/audunarn/ANYfeSolver/pull/105)) |

## What is available

"Production" means inside the [production scope](../README.md#production-scope).
"Development" means that the route works for its stated cases, and carries no
qualification beyond them.

| Area | State | Guide |
|---|---|---|
| Linear, modal, buckling, nonlinear static, arc length, transient, sphere impact | Production | [Architecture](ARCHITECTURE.md) |
| Four-node E4-PL and three-node S3 V2D shells | Production defaults. The former Q4 and S3 remain available on request. | [E4-PL migration](E4_PL_MIGRATION.md) |
| Native geometrically exact beam (`b3_ge`) | Production, opt-in | [B3-GE](B3_GE_PRODUCTION_OPT_IN.md) |
| Static batches, inertia relief, concentrated mass | Available for the domain each guide admits | [Batches](static_batches.md), [inertia relief](INERTIA_RELIEF.md), [mass](concentrated_mass.md) |
| Prepared static evaluators | Opt-in; promotion not established | [Evaluator](PREPARED_STATIC_EVALUATOR.md) |
| Shell submodels and one-way shell-to-solid submodels | Linear shell solutions | [Transfer](SUBMODEL_TRANSFER_CONTRACT.md), [solid](SOLID_SUBMODEL.md) |
| Two-way shell-solid coupling | Private, for ANYfem | [Coupling](SOLID_COUPLING.md) |
| General contact | Development. The guided static candidate has public workflows, restart and archives; the full programme is not complete. | [Candidate](GENERAL_CONTACT_STATIC_CANDIDATE.md), [capabilities](GENERAL_CONTACT_CAPABILITIES.md) |
| Stiffened shells with native beams | Experimental | [Stiffened shell](STIFFENED_SHELL_EXPERIMENTAL.md) |
| Floating response and marine mechanics | Development | [Floating](FLOATING_RESPONSE.md) |
| V2D-OPT triangle | Opt-in study, linear only, not registered as a formulation | Module docstring of `e4_pl_s3_v2d_opt_element` |

## Integrated since the October reconciliation

| Change | Pull requests |
|---|---|
| Linear shell-to-solid submodels; corrected Q4 patch recovery | [#69](https://github.com/audunarn/ANYfeSolver/pull/69) |
| Rename to ANYfeSolver and separate results runtime | [#70](https://github.com/audunarn/ANYfeSolver/pull/70)–[#72](https://github.com/audunarn/ANYfeSolver/pull/72) |
| Capacity workflow refuses `copy_model=False` instead of changing the caller's model | [#73](https://github.com/audunarn/ANYfeSolver/pull/73) |
| Private two-way shell-solid coupling with a certificate | [#76](https://github.com/audunarn/ANYfeSolver/pull/76) |
| **Results change:** warped facets of the default E4-PL Q4 element (warpage above `planar_tolerance`) use a drilling coefficient of at least 0.1; check of default beam axes | [#79](https://github.com/audunarn/ANYfeSolver/pull/79), [changelog](../CHANGELOG.md#051---release-candidate) |
| **Correctness:** stale factors after in-place matrix edits, true residual of iterative solves, one step length within each time step, also a shortened last one, certified near-singular solves, perturbed pivots refused, symmetric storage read alike by every backend | [#81](https://github.com/audunarn/ANYfeSolver/pull/81), [#87](https://github.com/audunarn/ANYfeSolver/pull/87)–[#89](https://github.com/audunarn/ANYfeSolver/pull/89), [#91](https://github.com/audunarn/ANYfeSolver/pull/91), [#100](https://github.com/audunarn/ANYfeSolver/pull/100), [#102](https://github.com/audunarn/ANYfeSolver/pull/102) |
| Speed of beams, shells, guards and nonlinear assembly | [#82](https://github.com/audunarn/ANYfeSolver/pull/82)–[#85](https://github.com/audunarn/ANYfeSolver/pull/85), [#90](https://github.com/audunarn/ANYfeSolver/pull/90), [#92](https://github.com/audunarn/ANYfeSolver/pull/92), [#93](https://github.com/audunarn/ANYfeSolver/pull/93), [#95](https://github.com/audunarn/ANYfeSolver/pull/95) |
| Shell results in chosen axes, and the light import for ANYfem's child processes | [#94](https://github.com/audunarn/ANYfeSolver/pull/94), [#98](https://github.com/audunarn/ANYfeSolver/pull/98), [#101](https://github.com/audunarn/ANYfeSolver/pull/101) |
| V2D-OPT opt-in triangle | [#96](https://github.com/audunarn/ANYfeSolver/pull/96) |
| Inertia-relief mechanism check that finishes on large models | [#104](https://github.com/audunarn/ANYfeSolver/pull/104) |
| Known-failure list and gate; slow-tier tests collected again after the rename | [#103](https://github.com/audunarn/ANYfeSolver/pull/103), [#106](https://github.com/audunarn/ANYfeSolver/pull/106), [#107](https://github.com/audunarn/ANYfeSolver/pull/107) |

## Verification state

- On `45b27795d` the GitHub workflows "Tests" and "Coupled solid" passed.
- The last scheduled "Slow tests" run on `main` (2026-12-12) was cancelled at the
  six-hour limit, so the slow tier has no complete result for this commit.
- Seven tests are listed as [known failures](KNOWN_FAILURES.md), each with its
  reason.

## Open items

Carried forward from earlier reviews. They were not all re-examined on the date
above; check the source before acting on one.

- **Slow tier:** it does not finish inside one GitHub job.
- **Former Q4:** deprecated since 0.4 and removable from 0.5.0. It is still
  present, and its removal has not been decided.
- **Q4 restart identity:** the [changelog](../CHANGELOG.md) records the unresolved
  risk that a restart state from an older plastic law is not identified, a review
  of public stress recovery, and a governed manifest successor.
- **S3 impact:** the last entry of the [trust ledger](TRUST_LEDGER_20261023.md)
  keeps a follow-up on descriptor shear and some verification coverage gaps.
  Earlier entries in that ledger are superseded by later ones.
- **S3 under the von Karman law:** one large slide of a pressed patch can be
  refused. The [S3 definition](S3_VON_KARMAN_ELEMENT_DEFINITION.md) describes the
  two-increment workflow and what agrees between the two.
- **V6 source-authority check:** it reported a mismatch for
  `e4_pl_s3_v2c_element.py` on 2026-10-29, before and after that day's cleanup. The
  historical binding was not rewritten; see the
  [cleanup record](history/maintenance/CLEANUP_20261029.md).
- **General contact:** evidence covers a finite measured domain. Native dynamics,
  impact and arbitrary geometry or materials do not inherit it from a static
  example.
- **Duplicate-looking formulations** stay where saved models or scientific
  identity need them. Removing one needs its own impact assessment.

## Earlier reconciliations

- 2026-10-29, at `4bd22badd`: the October element-law changes, inertia relief,
  floating response and concentrated mass. The
  [cleanup record](history/maintenance/CLEANUP_20261029.md) lists the 22,552
  historical files that were moved to an external archive, and the
  [archive guide](DEVELOPMENT_ARCHIVE.md) tells how to restore them.

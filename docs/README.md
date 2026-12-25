# Documentation guide

New here? Read the [solver overview](../README.md) first: it has the install
steps, two short examples and the production limits. Then use this page to find
the guide for one topic.

| Question | Page |
|---|---|
| Which function or class do I call? | [API reference](API.md) |
| How is the package built up? | [Architecture](ARCHITECTURE.md) |
| What is integrated, and what is open? | [Current status](STATUS.md) |
| Which formulations are used, and where do they stop? | [Theory](THEORY.md) |
| Is there an example? | [Examples](../examples/README.md) |
| What changed between versions? | [Changelog](../CHANGELOG.md), [migration](../MIGRATION.md), [release notes](releases/) |

Two guides below are marked *frozen page*. A qualification record stores their
SHA-256, so their text is not corrected in place. They still write `anysolver`,
the import name before 0.5: read it as `anyfesolver`.

## Analyses

| Topic | Guide |
|---|---|
| Continuation past a limit point | [Arc length](ARC_LENGTH.md) |
| Many load cases on one model | [Static batches](static_batches.md) |
| Prepared evaluators for repeated linear statics (opt-in) | [Evaluator](PREPARED_STATIC_EVALUATOR.md), [source responses](PREPARED_STATIC_RESPONSE.md), [certified route](PREPARED_STATIC_M16_CERTIFIED_ROUTE.md), [vectorized route](PREPARED_STATIC_M17_VECTORIZED_ROUTE.md) |
| Free-free linear statics | [Inertia relief](INERTIA_RELIEF.md) |
| Attached mass and inertia | [Concentrated mass](concentrated_mass.md) |
| Nonlinear speed, sparse backends and threads | [Nonlinear performance](NONLINEAR_PERFORMANCE.md) |

## Elements and connections

| Topic | Guide |
|---|---|
| Four- and three-node shell defaults, and rollback | [E4-PL migration](E4_PL_MIGRATION.md) |
| Q4 plasticity law | [Q4 assumed-strain plasticity](Q4_ASSUMED_STRAIN_PLASTICITY_20261023.md) |
| S3 von Karman law and triangle angles | [S3 definition](S3_VON_KARMAN_ELEMENT_DEFINITION.md), [S3 angle extension](S3_ANGLE_EXTENSION.md) |
| Beam-shell connection | [Connection options](BEAM_SHELL_CONNECTION.md), [standard edge coupling](standard_edge_beam_shell_coupling.md) |
| Native geometrically exact beams (opt-in) | [Production opt-in](B3_GE_PRODUCTION_OPT_IN.md), [workflows](GE_BEAM3_NATIVE_WORKFLOWS.md) (frozen page: import with `from anyfesolver import ge_beam3_native as beam`) |
| Stiffened shells with native beams (experimental) | [Workflows](STIFFENED_SHELL_EXPERIMENTAL.md), and the [development notes](#stiffened-shell-development-notes) |

Results computed with different element laws are not interchangeable. Each guide
says which law it describes.

## Results

| Topic | Guide |
|---|---|
| Recovery capsules for offline use | [Result capsule](RESULT_CAPSULE.md), [results runtime](../packages/results/README.md) |
| Capsule details | [Replay versions](DETERMINISTIC_CAPSULE_REPLAY.md), [numeric publication](NUMERIC_CAPSULE_PUBLICATION.md), [storage prediction](STORAGE_PREDICTION.md) |
| Principal axes for display | [Principal axes](RESULTS_PRINCIPAL_AXES.md) |

## Submodels and solids

| Topic | Guide |
|---|---|
| Shell submodels driven by displacements | [Transfer contract](SUBMODEL_TRANSFER_CONTRACT.md) |
| One-way shell to solid | [Solid submodel](SOLID_SUBMODEL.md) |
| Two-way shell-solid solve (private, used by ANYfem) | [Solid coupling](SOLID_COUPLING.md) |
| Edge traces for solid connections | [Solid trace](SOLID_TRACE_EXTENSIONS.md) |

## Contact (opt-in, development)

Start with the [static candidate guide](GENERAL_CONTACT_STATIC_CANDIDATE.md) for
the supported workflow and the [capability ledger](GENERAL_CONTACT_CAPABILITIES.md)
for what each profile covers. The other `GENERAL_CONTACT_*` pages each describe
one profile, and the `GENERAL_CONTACT_*` files in the repository root hold the
programme's goal, plan and execution authority.
[Elastic sphere on a stiffened panel](ELASTIC_SPHERE_STIFFENED_PANEL.md) is a
worked development case.
[Native rope on a rigid cylinder](NATIVE_ROPE_CYLINDER_DEV.md) is a separate private route.

## Floating bodies and marine mechanics (development)

These routes have their own contracts and carry no general marine qualification.

| Topic | Guide |
|---|---|
| Six-DOF response, wind feedback, pressure regions | [Floating response](FLOATING_RESPONSE.md) |
| Rigid bodies and time integration | [Rigid mechanics](MARINE_RIGID_DEVELOPMENT.md), [mechanical solver](MARINE_MECHANICAL_DEVELOPMENT.md), [contributions and clock](MARINE_CLOCK_DEVELOPMENT.md) |
| Hydrodynamic loads | [Linear radiation](MARINE_LINEAR_DEVELOPMENT.md), [excitation](MARINE_EXCITATION_DEVELOPMENT.md), [potential flow](MARINE_POTENTIAL_FLOW_DEVELOPMENT.md), [hydro coordinates](MARINE_HYDRO_COORDINATES_DEVELOPMENT.md), [Morison](MARINE_MORISON_DEVELOPMENT.md) |
| Mooring | [Mooring](MARINE_MOORING_DEVELOPMENT.md), [mooring equilibrium](MARINE_MOORING_EQUILIBRIUM.md), [coupled equilibrium](MARINE_COUPLED_EQUILIBRIUM.md), [line hydrodynamics](MARINE_LINE_HYDRODYNAMICS.md), [seabed contact](MARINE_SEABED_CONTACT.md) |

## Verification and development

| Topic | Guide |
|---|---|
| Checks for each development, integration and release step | [Quality control](QUALITY_CONTROL.md) |
| Tests that are known to fail | [Known failures](KNOWN_FAILURES.md) |
| External and analytical comparisons | [Reference cases](reference_cases/README.md), [SESTRA comparisons](SESTRA_LINEAR_VERIFICATION.md) |
| Performance design and measurements | [Performance architecture](PERFORMANCE_ARCHITECTURE.md), [static guard speed](NONLINEAR_STATIC_GUARD_SPEEDUP.md) (frozen page: read `anysolver` as `anyfesolver`), [Q4 planar batch](Q4_PLANAR_BATCH_SPEEDUP.md), [static runtime](STATIC_RUNTIME_PERFORMANCE.md), [spectral and recovery gate](SPECTRAL_AUTHORITY_AND_RECOVERY_PERFORMANCE.md), [spectral results](SPECTRAL_MEDIUM_FINE_RESULTS.md) |
| Source-identity guards | [Native source authority](NATIVE_SOURCE_AUTHORITY.md), [native authority matching](NATIVE_AUTHORITY_DAG.md) |
| Working rules | [Repository instructions](../AGENTS.md), [ecosystem guide](../ECOSYSTEM_GUIDE.md) |

### Check the historical Q4 source record

From the repository root, run `python scripts/build_q4_source_binding_20261111.py --check`.
This read-only check works in a source export without Git. It verifies the
[November 11 binding](reference_cases/e4_pl_source_binding_20261111.json) and the
[replay manifest](reference_cases/e4_pl_source_binding_20261111_successor.json)
against pinned hashes before using them. It replays the six recorded changes and
checks the live mechanics symbols. The manifest preserves the original evidence
hashes and the line endings needed to reconstruct six upstream source files.
Its mixed-file line numbers count newline characters from one.

Use `--check-git` instead to compare the replay with the original commits, blobs
and parents in a full clone. Neither check verifies the contents of the cleared
archive or grants scientific qualification. To verify retained originals, use
`--check-original --lineage-dir PATH` with the original `lineage.json` and
`README.md`. Add `--verify-evidence-files` to require the six cited reports at
their recorded paths. These strict checks fail when required originals are absent.

### Adding or changing a public name

1. Export it in the matching group of `__all__` in `src/anyfesolver/__init__.py`,
   with a docstring whose first sentence says what it does.
2. Run `python tools/generate_light_names.py` and
   `python tools/generate_api_reference.py`.
3. `tests/test_documentation.py` and `tests/test_light_import.py` fail if either
   page is out of date, or if a public name has no description.

### Adding a guide

Put it in `docs/`, link it from this page, and give it a title that says what the
reader can do with it. Dated reports and handoffs go in `docs/history/`.

### Stiffened-shell development notes

[Arc continuation](stiffened_shell_arc_development.md),
[B2 loaded points](stiffened_shell_b2_loaded_points_development.md),
[BL5 affine density](stiffened_shell_bl5_affine_density_development.md),
[curved material](stiffened_shell_curved_material_development.md),
[distributing material](stiffened_shell_distributing_material_development.md),
[BL5 mixed J2](stiffened_shell_native_bl5_mixed_j2_development.md),
[chart rebasing](stiffened_shell_native_chart_development.md),
[point displacement control](stiffened_shell_native_displacement_development.md),
[staged zero load](stiffened_shell_staged_zero_load_development.md).

## Records and history

Records are kept because tests, scripts, reviews or source-identity files depend
on them. They describe the code at their own date. They are not instructions and
not a list of current capabilities.

| Location | Content |
|---|---|
| [history/](history/README.md) | Dated handoffs, reports and measurements that nothing else depends on |
| `E3_*`, `E4_*`, `E4_PL_Q*`, `S4_*` in this folder | Derivations, proofs and reviews behind the shell formulations |
| `GE_BEAM3_G*`, `GE_BEAM3_Q4_*` in this folder | Contracts and reviews behind the native beam |
| [Trust ledger](TRUST_LEDGER_20261023.md) | Findings and fixes from the October 2026 correctness programme |
| [agent_plans/](agent_plans/) | Dated plans, registrations and consumed execution allowances; not a work queue |
| [d1_review_support/](d1_review_support/) | Contact review inputs, reference cases and retained failures |
| [reports/](../reports/) | Generated measurements; read their command and source identity first |
| [Development archive](DEVELOPMENT_ARCHIVE.md) | How to restore the bulk outputs that were removed from the checkout |

Many of these files have their SHA-256 recorded elsewhere, so editing or moving
one breaks a check. That is why they stay in place, and why some still say
`anysolver`, the import name before 0.5: read it as `anyfesolver`. To correct a
record, add a dated note in a new file. Do not delete a file only because a simple
search finds no use of it.

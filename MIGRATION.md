# Migration

## From ANYsolver to ANYfeSolver 0.5

The distribution and the import package were renamed. The results runtime is now
a separate distribution, which the solver installs as a dependency.

| Previous | Current |
| --- | --- |
| `pip install ANYsolver` | `pip install ANYfeSolver` |
| `import anysolver` | `import anyfesolver` |
| `import anysolver_results` | `import anyfesolver_results` (`ANYfeSolver-results`) |
| `python -m anysolver.sesam_fem` | `python -m anyfesolver.sesam_fem` |

Version 0.5.1 is not published yet; PyPI has the pre-releases
`ANYfeSolver==0.5.0a1` and `ANYfeSolver-results==2.2.0a1`. Install from source
for the version in this repository: see [Install](README.md#install).

Steps:

1. Change application imports and dependency declarations together.
2. Upgrade the packages that use the solver first (ANYfem 0.4.2 and ANYstructure
   6.4.2 for the released lines).
3. Run `python -m pip check`, and confirm that your applications import the new
   names.
4. Remove the old distributions when nothing installed needs them.

**What did not change.** These names still start with `anysolver`, because saved
files and scripts depend on them:

- schema and runtime identifiers in saved files, such as
  `anysolver.recovery_capsule`, `anysolver.source_fields` and
  `anysolver-results/2`;
- environment variables that start with `ANYSOLVER_` or `FE_SOLVER_`.

Existing recovery capsules and detached result archives remain readable.
Supported nonlinear restart files keep their model fingerprints. Refusals for a
different build or an unsupported state still apply: a checkpoint of a model with
warped qualified Q4 facets that was written before the drilling floor is refused
(see the [changelog](CHANGELOG.md)).

**Python.** ANYfeSolver requires Python 3.14.

**Shell formulations.** The default four- and three-node shells changed during
0.4. See [E4-PL migration](docs/E4_PL_MIGRATION.md) for how to identify, keep or
roll back a formulation.

## Earlier moves (history)

The tables below describe versions before 0.5 and use the names of their time.

### 0.2: materials, meshing and file formats moved out

| Former ANYsolver surface | Canonical implementation |
| --- | --- |
| `anysolver.materials`, material curves | `anymaterial` |
| neutral parts of `anysolver.mesh_gen` | `anymesher` |
| SESAM records, documents, SIF and CalculiX readers and writer | `anyfileio` |

The old imports stayed as thin facades, and the names are still available from
`anyfesolver`. The solver keeps `FEModel` construction, exact MPC constraints,
support-label interpretation, CalculiX execution and provenance, and comparison
evaluation.

### 0.1: split from ANYintelligent and ANYstructure

| Previous import | Replacement |
| --- | --- |
| `fe_solver` | `anysolver` |
| `anystruct.fe_solver_backend` | `anysolver` |
| `anystruct.fe_solver` | `anysolver.runtime` |
| `anystruct.fe_runtime_solver` | `anystruct.fem_integration` |

There is intentionally no `fe_solver` compatibility package.

The repository started as a curated snapshot, not a filtered-history import:

- Numerical solver source: `audunarn/ANYintelligent` starting at
  `96ec92e00e977415c5fed71eee39d1484f6dd068`, finalized at `9e4c59f` by the
  annotated tag `pre-anysolver-transfer-2026-07-22`.
- Headless runtime source: `audunarn/ANYstructure` at
  `738004fb1ac1cf033e71099e2a4057c5319ab878`.
- Target seed: `audunarn/ANYsolver` at
  `f9e80c7113be8b3aa217f36302eb075fe845459a`.

Included were the numerical modules, the generated-geometry and runtime facades,
the SESAM-to-`FEModel` adapters, and the FE tests, baseline, benchmarks,
qualification scripts and documentation. Left out were PULS, machine-learning and
predictor artifacts, generated reports, bytecode, IDE files, historical result
dumps and obsolete prototypes.

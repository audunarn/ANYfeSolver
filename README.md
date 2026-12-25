# ANYfeSolver

`anyfesolver` is a headless finite-element solver for beam, shell,
stiffened-panel and cylindrical-shell structures. It is an engineering solver
with a stated [production scope](#production-scope), not a general-purpose CAD,
contact or fracture platform.

| You want to | Read |
| --- | --- |
| Run a first analysis | [Quick start](#quick-start) |
| Find a function, class or module | [API reference](docs/API.md) |
| Know what is qualified, and what is not | [Production scope](#production-scope) |
| Know what is new and what is open | [Current status](docs/STATUS.md) |
| Find a guide on one topic | [Documentation guide](docs/README.md) |
| Move from `anysolver` | [Migration](MIGRATION.md) |

## Install

ANYfeSolver requires Python 3.14. This page describes version 0.5.1, which is not
published yet, so install it from source. Clone these repositories into one
folder: [ANYmaterial](https://github.com/audunarn/ANYmaterial),
[ANYmesher](https://github.com/audunarn/ANYmesher) (formerly `ANYmesh`),
[ANYfileIO](https://github.com/audunarn/ANYfileIO) and
[ANYfeSolver](https://github.com/audunarn/ANYfeSolver). Then install them in this
order from that folder:

```powershell
python -m pip install -e ANYmaterial
python -m pip install -e ANYmesher
python -m pip install -e ANYfileIO
python -m pip install ANYfeSolver/packages/results
python -m pip install -e ANYfeSolver
```

PyPI has only the alpha preview 0.5.0a1. It has known shell-equilibrium and
checkpoint-replay failures and is meant for testing the move from `anysolver`,
not for engineering results:

```powershell
python -m pip install ANYfeSolver==0.5.0a1
```

The published packages contain only some of the guides linked from this page. If
you read it there, use the checkout it was built from, or the repository's copy of the
[API reference](https://github.com/audunarn/ANYfeSolver/blob/main/docs/API.md) and the
[documentation guide](https://github.com/audunarn/ANYfeSolver/blob/main/docs/README.md).

| Package | Role |
| --- | --- |
| `ANYmaterial` | Material data, Hill-48 yield data, DNV-RP-C208 curves |
| `ANYmesher` | Neutral mesh topology, numbering, quality and coupling records |
| `ANYfileio` | SESAM and CalculiX file syntax |
| `ANYfeSolver-results` | NumPy-only offline recovery (`anyfesolver_results`); can be installed alone |

Optional extras: `accelerated` (Numba and PyPardiso; also available separately
as `numba` and `pardiso`), `general-contact` (ANYgeometry), `solids` (ANYsolid),
`marine-excitation` (ANYhydro) and `marine-morison` (ANYloads). ANYsolid,
ANYhydro and ANYloads are not on PyPI: install their checkouts before you
request those extras.

## Quick start

A 2 m steel cantilever with a 1 kN tip load, then its natural frequencies. All
quantities are in SI units.

```python
from anyfesolver import (
    BeamElement, FEModel, FixedSupport, LoadCase, solve_free_vibration, solve_linear,
)

model = FEModel("cantilever")
model.add_material("steel", elastic_modulus=210e9, poisson_ratio=0.3, density=7850.0)
section = {"area": 0.01, "Iy": 1e-5, "Iz": 1e-5, "J": 2e-5}
for i in range(5):
    model.add_node(i + 1, 0.5 * i, 0.0, 0.0)
for i in range(4):
    model.add_element(i + 1, BeamElement(i + 1, [i + 1, i + 2], "steel", section))
model.add_boundary_condition(FixedSupport("root", [1]))

load = LoadCase("tip")
load.add_nodal_load(5, forces=[0.0, 0.0, -1000.0])
displacements, info = solve_linear(model, load)
tip = displacements[model.mesh.nodes[5].dofs[2]]
print(f"tip deflection {1000 * tip:.3f} mm")  # -1.273; beam theory without shear: -1.270

modes = solve_free_vibration(model, num_modes=2)
print("natural frequencies [Hz]", modes.frequencies_hz)  # 21.9; beam theory: 22.9
```

A plate under pressure, linear with stresses and then geometrically nonlinear:

```python
from anyfesolver import (
    LoadCase, generate_simple_panel_mesh, recover_element_stresses,
    solve_linear, solve_static_nonlinear,
)

plate = generate_simple_panel_mesh(
    length=2.0, width=1.0, thickness=0.01, num_divisions_x=8, num_divisions_y=4
)
pressure = LoadCase("pressure")
for element_id in plate.mesh.elements:
    pressure.add_pressure_load(element_id, 10e3)

displacements, info = solve_linear(plate, pressure)
stresses = recover_element_stresses(plate, displacements)
print("largest von Mises stress [MPa]", max(s["von_mises"].max() for s in stresses.values()) / 1e6)

result = solve_static_nonlinear(plate, pressure)
print(result.status, "at load factor", result.load_factor)
```

## How the package is organised

1. **Root names**, `from anyfesolver import ...`: models, loads, analyses and
   results. This is the normal entry point.
2. **Modules imported by path**, for example `from anyfesolver.runtime import ...`:
   application facades and the opt-in or development routes.
3. **Implementation modules**: names with a leading underscore, and the ones
   listed at the end of the API reference. Applications should not import them.

The [API reference](docs/API.md) lists every public name with a one-line
description. It is generated from the source and checked by a test.

Applications that start from normalized panel or cylinder data use one of two
workflows:

- `run_generated_geometry_fem` with `GeneratedGeometryFEMConfig`: generated
  geometry to static, prestress and buckling results. The `AnyStructureFEM*`
  names are aliases kept for existing callers.
- `anyfesolver.runtime.run_production_fem` with `LightweightFEMConfig`: meshing,
  balanced end loads, pressure and the selected analysis in one call. Use
  `resolve_runtime_analysis(config)` to see which analysis, material, control and
  kinematics the settings lead to. A failure is returned as a failure, never
  replaced by an estimate. `follower_pressure=True` is accepted for the
  nonlinear static and arc-length paths only; other paths return
  `invalid_follower_pressure`.

## What it does

| Area | Functionality |
| --- | --- |
| Model | Six DOFs per node, SI units, shell and beam topology, supports, MPC constraints, nodal and [concentrated rigid mass](docs/concentrated_mass.md). `audit_constraints()` reports provenance, feasibility, rank and independent DOFs before assembly. |
| Materials | Isotropic and orthotropic elasticity, Hill-48 yield and DNV curves from `ANYmaterial`. Orthotropic shells take a material direction and angle; orthotropic beams use local axes and an explicit torsional rigidity. |
| Shells | 3- and 6-node triangles, 4- and 8-node quadrilaterals. Isotropic, rotated orthotropic, or pre-integrated `A/B/D/As` sections that keep membrane-bending coupling and recover resultants. |
| Beams | 2-node and straight 3-node Timoshenko beams: axial, biaxial bending, shear, torsion, consistent or lumped mass, geometric stiffness, optional fibre plasticity, or a coupled 6x6 section law. [Native geometrically exact beams](docs/B3_GE_PRODUCTION_OPT_IN.md) are opt-in. |
| Coupling | Coincident or eccentric beam-shell MPCs, with explicit `rotating_eccentricity`: [connection options](docs/BEAM_SHELL_CONNECTION.md). |
| Loads | Nodal force and moment, dead or follower shell pressure, [pressure on part of an element](docs/FLOATING_RESPONSE.md), in-plane edge loads, acceleration, prescribed displacement, combinations, proportional and staged programmes. |
| Linear statics | One or many load cases, reactions and MPC forces, free-free models, factorization reuse, [static batches](docs/static_batches.md), [inertia relief](docs/INERTIA_RELIEF.md). Opt-in [prepared evaluators](docs/PREPARED_STATIC_EVALUATOR.md) serve many cases on one unchanged model. |
| Modal and mass | Constrained and free-free modes, optional prestress, model mass, centre and inertia. |
| Buckling | Linear eigenvalue buckling from beam axial force and shell membrane/bending resultants, repeated-mode diagnostics, and follower-load stiffness when the constrained tangent is symmetric. |
| Nonlinear statics | Incremental Newton with adaptive steps, force or displacement control, von Karman or opt-in corotational kinematics, layered J2 or Hill-48 shell plasticity, beam fibre plasticity, staged preload and restart. |
| Continuation | [Arc length](docs/ARC_LENGTH.md) through a first limit point and a guarded descending branch, including follower pressure. |
| Dynamics | Newmark or HHT-alpha transient response, Rayleigh damping, pressure patches, selected or enveloped histories, memory preflight. |
| Impact | One rigid sphere against shells and opt-in beam segments: frictionless penalty contact, event substeps, nonlinear material, and engineering damage/erosion. |
| General contact (opt-in, development) | Shell and round-beam static profiles, and a guided static candidate with shell-pair contact, Coulomb friction and restart. Start with the [static candidate guide](docs/GENERAL_CONTACT_STATIC_CANDIDATE.md) and the [capability ledger](docs/GENERAL_CONTACT_CAPABILITIES.md). |
| Submodelling | [Displacement-driven shell submodels](docs/SUBMODEL_TRANSFER_CONTRACT.md), [one-way shell-to-solid submodels](docs/SOLID_SUBMODEL.md), and a private [two-way coupled solve](docs/SOLID_COUPLING.md) used by ANYfem. |
| Floating and marine (development) | [Six-DOF floating response with wind feedback](docs/FLOATING_RESPONSE.md), and separate rigid-body, radiation, Morison, mooring and seabed modules listed in the [API reference](docs/API.md#marine-mechanics-development). |
| Imperfections and initial fields | Stress-free eigenmode, bow, plate-wave, flange-twist, explicit and composite imperfections; initial shell stress or prestrain and beam-fibre fields, equilibrated without external load. |
| Workflows | Generated geometry to static, prestress and buckling; static to buckling to imperfect nonlinear capacity. |
| Results | Elastic or history-aware stress recovery, patch recovery, reactions, quantity descriptions, opt-in shell results in chosen axes (`anyfesolver.shell_axes_outputs`), [recovery capsules](docs/RESULT_CAPSULE.md) for offline use, and provenance on every result. |
| Interchange | Adapters between `ANYfileio` records and `FEModel`; CalculiX deck writing and result comparison. |

Implemented does not mean qualified for every geometry or load. The capability
matrix is produced by `write_production_readiness_artifacts()`.

## Element defaults

| Nodes | Default | Alternatives |
| --- | --- | --- |
| 4 | E4-PL | `formulation="legacy"`, the former Q4: deprecated, still present in 0.5.1 |
| 3 | E4-PL S3 V2D | `formulation="legacy-s3"`, the former S3; `"e4-pl-s3-v2"`, `"e4-pl-s3-v2b"` and `"e4-pl-s3-v2c"`, study elements for flat, linear shells of one homogeneous isotropic material per element |
| 6 | T6 | none |
| 8 | Q8 with full integration | `reduced_integration=True` gives Q8R, which is experimental |

Use `create_shell_element`; it applies these defaults. Every three-node choice
except the former S3 needs `reference_normal`, the direction of the shell normal.
Constructing
`ShellElement(...)` directly gives the former formulations. Saved triangles
without a formulation identity load as `legacy-s3`. `formulation="e4-pl-s3"` also
gives the default S3 V2D; the first qualified S3 is reached only by constructing
`QualifiedE4PLS3ShellElement` or loading a file that was saved with it. The
[E4-PL migration guide](docs/E4_PL_MIGRATION.md) covers diagnostics and rollback.

The S3 element refuses a triangle on a shell edge that more than two elements
share. Four-way sheet intersections therefore need junction-aware meshing or an
explicit `legacy-s3` choice; the mesher never changes the formulation silently.

## Behaviour worth knowing

- **Constraints.** Every production solver runs the same support and MPC
  preflight. Invalid or cyclic systems fail before assembly, and results carry a
  normalized constraint residual. Modes are checked against the homogeneous
  equations when the model has prescribed offsets.
- **Threads.** `ResourceConfig(solver_threads=N, assembly_threads=M)` limits
  native and Numba threads for one call and restores them afterwards, also after
  an exception. Without it the backend's own defaults apply.
- **First-call delay.** `warm_fe_solver_kernels(include_nonlinear_static=True)`
  compiles the nonlinear Q4 kernels before an interactive session needs them. It
  does not touch the application model.
- **External materials and sections.** `FEModel.register_material()` accepts any
  object with `name`, `density`, `elastic_symmetry` and
  `elastic_compliance_matrix()` in the order `[11, 22, 33, 23, 13, 12]`.
  `GeneralizedShellSection(A, B, D, As, ...)` and
  `GeneralizedBeamSection(stiffness, ...)` attach pre-integrated sections to
  elements or generated geometry; optional section mass replaces the homogeneous
  mass.
- **Material axes.** For shells, `material_direction` is projected into the shell
  plane and `material_angle_deg` is applied right-handed about the positive
  normal; without a direction the angle starts at shell-local x. Beam material
  axes 1/2/3 are beam-local x/y/z. Orthotropic beams need a positive
  `cross_section["torsional_rigidity"]` in N m²; isotropic beams use `G*J`.

## Production scope

The qualified target is thin flat or cylindrical shell structure, with beam
stiffeners and girders connected through the documented coupling, inside the
verified mesh, material, distortion, eccentricity and load ranges. Run
`validate_production_model()` and the analysis-specific preflight checks before
production use.

Limits, by subject:

**Geometry, elements and materials**

- No arbitrary CAD topology or automatic general-purpose meshing.
- Q8R is experimental: its hourglass stabilization is not qualified for thin
  bending, and it is excluded from nonlinear batch acceleration.
- The 3-node quadratic beam is straight. Represent curved members by straight
  segments, or use the opt-in native beam inside its own limits.
- No arbitrary 3-D anisotropic law, ply-stack integration, ply stress recovery,
  tension/compression-asymmetric composite failure or progressive composite
  damage. Pre-integrated linear shell `A/B/D/As` and beam 6x6 section laws are
  supported, including their couplings.
- Orthotropic and generalized-section elements use the general element paths and
  report the fallback. The accelerated shell kernels are isotropic and
  homogeneous only.
- No unverified material laws or distortion ranges.

**Buckling and nonlinear analysis**

- The shell initial-stress operator covers the in-plane `N`, `M` and `H` stress
  moments on Mindlin translations and director gradients. It adds no drilling,
  transverse-normal-stress or geometrically exact finite-rotation terms.
- Follower pressure is supported in nonlinear static and arc-length analysis
  with its exact load tangent; dead pressure is the default. Linear buckling
  rejects a constrained nonsymmetric follower pencil.
- No unrestricted deep post-buckling or automatic branch switching.
- The consistent corotational tangent includes frame derivatives and is selected
  automatically for follower pressure. It costs more than the rotated tangent,
  which is the default for ordinary corotational solves.
- Initial stress and prestrain fields are qualified only in element-local
  reference coordinates with `kinematics="von_karman"`. Beam fields need a fibre
  section. Input stress must be admissible for the hardening state; equilibration
  may redistribute it and does not reconstruct the manufacturing history. A
  restart also needs its matching converged displacements.
- The analytical plane-stress tangent is branch-consistent. The numerical
  derivative is an oracle and the automatic fallback for invalid rows; local
  yield nonconvergence fails closed.

**Contact, fluids and fracture**

- No general shell-shell, body-body, rolling or self-contact. Deformable
  shell-pair contact with friction exists only as the guided static candidate,
  with the limits in [its guide](docs/GENERAL_CONTACT_STATIC_CANDIDATE.md).
- No general fluid-structure interaction, cavitation or water entry. The marine
  and floating modules are development routes and carry no marine qualification.
- No cohesive cracks, remeshing, material separation or fracture mechanics. The
  erosion models are engineering screens.

**Recovery and interchange**

- History-aware recovery needs the matching committed layer or fibre states.
  Missing or invalid state is reported, and the affected components fall back to
  elastic reconstruction.
- For isotropic plastic histories `von_mises` keeps the return-mapped in-plane or
  fibre scope. For orthotropic results it is the conventional invariant of the
  physical stress, including elastic transverse shear and torsion, while
  `equivalent_stress` and `hill_utilization` cover only the Hill-mapped
  components. `mixed_reconstruction_von_mises` and the provenance identify this
  mixed scope.
- Patch recovery is qualified only for locally planar, consistently oriented,
  homogeneous, full-integration Q4 or Q8 neighbourhoods. Its optional stress-L2
  discrepancy is a diagnostic, not an energy-norm error estimate.
- Generalized-section recovery gives resultants only, and CalculiX export rejects
  these sections because the deck cannot keep their coupling.
- SESAM export of an `FEModel` is not supported.
- A generated CalculiX deck is not evidence. A comparison needs a compatible
  executable and an explicit execution request.

## Verification

```powershell
$env:OPENBLAS_CORETYPE = "Haswell"
python -m pytest tests -q -p no:cacheprovider
python run_qc.py --no-save
python scripts/run_fe_verification.py
```

The bitwise references in `tests/data` were made with
`OPENBLAS_CORETYPE=Haswell`, which `scripts/run_portable_ci.py` also sets. Without
it, AVX-512 machines give last-bit differences.
The S3-R1 displacement test alone compares with a 1e-10 relative tolerance;
`ANYSOLVER_EXACT_REFERENCE_HASHES=1` makes that test demand bit equality. Tests that are known to fail are in
[known failures](docs/KNOWN_FAILURES.md).

`run_fe_verification.py` writes reports below `reports/verification/`. They are
dated evidence for the commit that produced them; regenerate them before making
release claims. Add `--execute-calculix` to run the CalculiX comparisons, with
the executable on `PATH`, in `ANYSOLVER_CALCULIX_EXECUTABLE` or given by
`--calculix`. Without it the decks have status `not_executed`, which is not a
pass. [Quality control](docs/QUALITY_CONTROL.md) describes the checks for each
development, integration and release step.

## Use from an LLM (MCP)

The package registers the `solver` domain for the `anyxmcp` host (entry point
group `anyxmcp.providers`). It offers read-only `status`, `element_types` and
`capabilities`.

Limits: nothing is solved and no model is accepted. A solver model is a set of
Python objects without a document format, so models are built and solved
through the ANYfem domain `fem`. `capabilities` lists declared scope and
limitations without running the verification gates, and the general-contact and
stiffened-shell reports, which need a model or analysis object, are not offered.

## License

Starting with version 0.4.0, this project is licensed under the Mozilla Public
License 2.0. See [LICENSE](LICENSE) for the full terms and
[LICENSING.md](LICENSING.md) for the transition and third-party scope.

Earlier published versions remain available under the licence terms that
applied to those versions.

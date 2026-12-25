"""Generate ``docs/API.md`` from the source tree.

    python tools/generate_api_reference.py          # rewrite the page
    python tools/generate_api_reference.py --check  # exit 1 when it is stale

The page lists every name in the package root's ``__all__`` by topic, then every
module without a leading underscore.  Descriptions are the first sentence of the
docstring.  Nothing is imported: the source is parsed, so optional dependencies
do not matter.  A public name or module that is not classified below, or that has
no description, is an error.  ``tests/test_documentation.py`` runs the check.
"""

from __future__ import annotations

import ast
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "anyfesolver"
TARGET = ROOT / "docs" / "API.md"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_light_names import INIT, extract  # noqa: E402

#: (title, introduction, modules whose root names belong to the topic)
TOPICS = [
    (
        "Model and mesh",
        "Build an `FEModel` directly, or let the mesh helpers build one. See [architecture](ARCHITECTURE.md).",
        ["fe_core", "mesh_gen", "mass_properties", "constraint_audit"],
    ),
    (
        "Materials and sections",
        "Material data is owned by ANYmaterial; these names are the solver's view of it.",
        ["materials", "material_curves", "sections", "plasticity"],
    ),
    (
        "Elements",
        "Use `create_shell_element` and `BeamElement` for ordinary models; they select the production "
        "formulations. `create_shell_elements` builds many shells at once at a lower guard cost. The other classes are explicit choices. See [theory](THEORY.md), "
        "[E4-PL migration](E4_PL_MIGRATION.md) and [native beam opt-in](B3_GE_PRODUCTION_OPT_IN.md).",
        [
            "elements",
            "shell_construction",
            "e4_pl_element",
            "e4_pl_s3_element",
            "e4_pl_s3_v2_element",
            "e4_pl_s3_v2b_element",
            "e4_pl_s3_v2c_element",
            "e4_pl_s3_v2d_element",
            "ge_beam3_element",
            "element_capabilities",
            "b3_ge",
            "stiffened_shell",
        ],
    ),
    (
        "Supports and loads",
        "`LoadCase` collects nodal, pressure, acceleration and prescribed-displacement loads.",
        ["boundary", "pressure_regions"],
    ),
    (
        "Linear static analysis",
        "`solve_linear` for one case and `solve_linear_many` for several. Use `AnalysisSession`, "
        "`iter_linear_batches` or the prepared evaluators when one model is solved for many cases: see "
        "[static batches](static_batches.md), [prepared static evaluator](PREPARED_STATIC_EVALUATOR.md), "
        "[prepared static response](PREPARED_STATIC_RESPONSE.md) and [inertia relief](INERTIA_RELIEF.md).",
        [
            "assembly",
            "analysis_session",
            "static_batch",
            "static_envelopes",
            "prepared_static",
            "prepared_static_envelopes",
            "prepared_static_response",
            "inertia_relief",
        ],
    ),
    ("Modal and buckling analysis", "", ["modal", "buckling"]),
    (
        "Nonlinear static analysis and capacity",
        "`solve_static_nonlinear` is the production incremental solver and `solve_static_arc_length` the "
        "continuation solver ([arc length](ARC_LENGTH.md)). `solve_nonlinear_load_stepping` only monitors the "
        "tangent for a first limit point.",
        ["nonlinear_static", "arc_length", "nonlinear", "imperfections", "capacity_workflow"],
    ),
    (
        "Transient analysis, impact and damage",
        "",
        ["dynamics", "algebraic_dynamics", "contact", "fracture", "activity"],
    ),
    (
        "General contact (opt-in)",
        "Development profiles with a finite measured domain. Start with the "
        "[static candidate guide](GENERAL_CONTACT_STATIC_CANDIDATE.md) and the "
        "[capability ledger](GENERAL_CONTACT_CAPABILITIES.md). More names are available from "
        "`anyfesolver.general_contact`.",
        ["general_contact"],
    ),
    (
        "Results and stress recovery",
        "See [result capsule](RESULT_CAPSULE.md) for offline recovery without the solver.",
        ["results", "recovery", "quantities", "result_capsule"],
    ),
    (
        "Cases, outcomes and run control",
        "Provenance records, solve outcomes, progress and cancellation.",
        ["cases", "outcomes", "control"],
    ),
    (
        "Generated-geometry workflow",
        "Normalized geometry to static, prestress and buckling results. The `GeneratedGeometry*` names are "
        "preferred; `AnyStructure*` names are compatibility aliases.",
        ["anystructure_fem_mode"],
    ),
    (
        "SESAM interchange",
        "Syntax is owned by ANYfileio; the solver keeps the adapters to and from `FEModel`.",
        ["sesam_fem"],
    ),
    (
        "Checks before production use",
        "",
        ["validation"],
    ),
    (
        "Matrices and linear algebra",
        "For callers that assemble or factorize themselves. The analysis functions above do this for you.",
        ["matrix_assembly", "linalg", "kernel_warmup"],
    ),
    (
        "Verification and qualification",
        "Evidence generators, benchmarks and reference comparisons. Not needed to run an analysis. See "
        "[quality control](QUALITY_CONTROL.md).",
        [
            "beam_shell_verification",
            "mesh_load_bc_verification",
            "production_readiness",
            "beam_validity",
            "buckling_validity",
            "s4_validity",
            "element_qualification",
            "plasticity_qualification",
            "recovery_policy",
            "external_references",
            "reference_cases",
            "benchmarks",
            "shell_benchmarks",
            "cylinder_benchmarks",
        ],
    ),
]

#: Names listed under another module's topic than the one the root imports them from.
TOPIC_MODULE = {"Material": "materials"}

#: Modules imported by their own path: module -> guide below docs/ (or None).
ENTRY_MODULES = {
    "Application facades": {
        "runtime": "ARCHITECTURE.md",
        "mcp_provider": None,
        "b3_ge": "B3_GE_PRODUCTION_OPT_IN.md",
        "ge_beam3_native": "GE_BEAM3_NATIVE_WORKFLOWS.md",
        "general_contact": "GENERAL_CONTACT_STATIC_CANDIDATE.md",
        "sesam_fem": "ARCHITECTURE.md",
        "stiffened_shell": "STIFFENED_SHELL_EXPERIMENTAL.md",
    },
    "Model extensions": {
        "beam_sections": "THEORY.md",
        "shell_sections": "THEORY.md",
        "concentrated_mass": "concentrated_mass.md",
        "shell_axes_outputs": None,
        "beam_axes_check": None,
        "threading_policy": "NONLINEAR_PERFORMANCE.md",
        "nonlinear_restart": None,
    },
    "Submodelling and solids": {
        "submodel_transfer": "SUBMODEL_TRANSFER_CONTRACT.md",
        "solid_submodel": "SOLID_SUBMODEL.md",
        "solid_coupling": "SOLID_COUPLING.md",
        "solid_trace": "SOLID_TRACE_EXTENSIONS.md",
    },
    "Floating bodies (development)": {
        "floating_response": "FLOATING_RESPONSE.md",
        "floating_waterline": "FLOATING_RESPONSE.md",
        "floating_transient": "FLOATING_RESPONSE.md",
        "floating_pressure_regions": "FLOATING_RESPONSE.md",
    },
    "Marine mechanics (development)": {
        "marine_rigid": "MARINE_RIGID_DEVELOPMENT.md",
        "marine_mechanical": "MARINE_MECHANICAL_DEVELOPMENT.md",
        "marine_linear": "MARINE_LINEAR_DEVELOPMENT.md",
        "marine_contributions": "MARINE_CLOCK_DEVELOPMENT.md",
        "marine_potential_flow": "MARINE_POTENTIAL_FLOW_DEVELOPMENT.md",
        "marine_hydro_coordinates": "MARINE_HYDRO_COORDINATES_DEVELOPMENT.md",
        "marine_morison": "MARINE_MORISON_DEVELOPMENT.md",
        "marine_mooring": "MARINE_MOORING_DEVELOPMENT.md",
        "marine_equilibrium": "MARINE_MOORING_EQUILIBRIUM.md",
        "marine_coupled_equilibrium": "MARINE_COUPLED_EQUILIBRIUM.md",
        "marine_seabed": "MARINE_SEABED_CONTACT.md",
        "marine_link": None,
    },
    "Native beam dynamics (development)": {
        "ge_beam3_native_dynamics": "GENERAL_CONTACT_NATIVE_DYNAMIC_DEVELOPMENT.md",
        "ge_beam3_native_connected_dynamics": "GENERAL_CONTACT_NATIVE_CONNECTED_DYNAMIC_DEVELOPMENT.md",
    },
    "Opt-in element studies": {
        "e4_pl_enriched": None,
        "e4_pl_enriched_nonlinear": None,
        "e4_pl_opt_membrane": None,
        "e4_pl_s3_v2d_opt_element": None,
        "experimental_csr_assembly": None,
    },
    "Verification tools": {
        "quality_control": "QUALITY_CONTROL.md",
        "test_cases": "QUALITY_CONTROL.md",
        "baselines": "QUALITY_CONTROL.md",
        "composite_strip_verification": None,
        "sestra_verification": None,
        "sestra_three_case": None,
        "sestra_structure_benchmarks": None,
        "sestra_mixed_verification": None,
        "sestra_deep_diagnostics": None,
    },
}

#: The names to start from in modules that export many.
MAIN_NAMES = {
    "runtime": ["LightweightFEMConfig", "run_production_fem", "resolve_runtime_analysis", "LightweightFEMResult"],
    "b3_ge": ["define_beam", "create_analysis", "create_coupled_analysis", "create_stiffened_shell_analysis"],
    "ge_beam3_native": ["define_beam", "create_analysis", "create_coupled_analysis", "workflow_provenance"],
    "general_contact": [
        "ContactDefinition",
        "solve_static_contact_path",
        "solve_transient_contact",
        "validate_general_contact",
        "report_general_contact_capability",
    ],
    "sesam_fem": ["import_sesam_fem", "read_sesam_fem_document", "export_sesam_fem", "SesamFemImportResult"],
    "stiffened_shell": ["create_analysis", "LinearDefinition", "B2LinearDefinition", "capabilities_record"],
    "submodel_transfer": ["build_driven_trace", "apply_driven_trace", "interface_forces", "SubmodelTransferError"],
    "solid_coupling": ["solve_shell_solid_coupled", "CoupledSolution"],
}
SHOWN = 8

#: Implementation modules without a leading underscore.  Nothing here is meant to
#: be imported by applications; the analysis functions use them.
IMPLEMENTATION = {
    "Shell formulation studies": ["shell_formulations"],
    "Committed element state": [
        "e4_pl_s3_initial_fields",
        "e4_pl_s3_state",
        "e4_pl_s3_v2d_state",
        "ge_beam3_curved_reference",
        "ge_beam3_mixed_element",
        "ge_beam3_mixed_state",
        "ge_beam3_state",
        "initial_field_state",
        "nonlinear_state",
    ],
    "Nonlinear assembly and speed": [
        "contact_performance",
        "corotational",
        "corotational_performance",
        "current_state_tangent",
        "damage_matrix_performance",
        "impact_performance",
        "impact_reduced_assembly",
        "jit_compiler",
        "nonlinear_analysis_diagnostics",
        "nonlinear_element_evaluation",
        "nonlinear_performance",
        "nonlinear_performance_batch_b",
        "nonlinear_performance_batch_c",
        "nonlinear_performance_bootstrap",
        "nonlinear_reduced_assembly",
        "vectorized_beam",
        "vectorized_generalized_shell",
        "vectorized_hill48",
        "vectorized_nonlinear",
        "vectorized_stiffness",
    ],
    "Linear assembly and recovery batches": [
        "exact_beam_batch",
        "recovery_batches",
        "recovery_s4",
        "recovery_shell_frames",
        "s3_reference_batch",
        "s3_v2c_fast_assembly",
        "s3_v2d_fast_assembly",
    ],
    "Prepared static evaluator internals": [
        "capsule_runtime_guard",
        "prepared_static_loads",
        "prepared_static_measures",
        "prepared_static_numeric",
        "prepared_static_q4",
        "prepared_static_recovery",
        "prepared_static_shared",
        "prepared_static_snapshot",
        "prepared_static_vectorized",
    ],
}

#: Descriptions for constants, names owned by another package, and definitions in
#: files whose bytes are recorded by a source binding or a retained inventory.
DIAGNOSTICS = {
    ("jit_compiler", "jit_diagnostics"): "whether Numba is used, the reason if not, and the thread settings",
    ("nonlinear_performance_bootstrap", "nonlinear_performance_status"): "whether the fast nonlinear assembly is installed and eligible, with its cache figures",
    ("nonlinear_performance_bootstrap", "clear_nonlinear_assembly_cache"): "discard a model's assembly plan after a "
    "direct change that the model methods do not see",
}

DESCRIPTIONS: dict[str, str] = {
    # Owned by ANYmaterial
    "Material": "Homogeneous isotropic material in SI units (ANYmaterial)",
    "Hill48Yield": "Directional Hill-48 yield strengths in material axes (ANYmaterial)",
    "OrthotropicMaterial": "Homogeneous three-dimensional orthotropic material (ANYmaterial)",
    "StructuralMaterial": "Protocol a material object must meet to be registered (ANYmaterial)",
    "BeamMaterialProperties": "Elastic constants a beam uses in its local axes (ANYmaterial)",
    "ENGINEERING_VOIGT_ORDER": "Component order of 6x6 compliance matrices: `11, 22, 33, 23, 13, 12`",
    "beam_material_properties": "Local-axis beam elastic constants of a material (ANYmaterial)",
    "elastic_compliance_matrix": "The 6x6 elastic compliance of a material (ANYmaterial)",
    "is_isotropic_material": "Whether a material declares isotropic elasticity (ANYmaterial)",
    "is_orthotropic_material": "Whether a material declares orthotropic elasticity (ANYmaterial)",
    "material_symmetry": "The declared elastic symmetry of a material (ANYmaterial)",
    "material_validation_errors": "List the ways a material violates the structural contract (ANYmaterial)",
    "shell_characteristic_modulus": "The larger in-plane modulus, used for numerical scaling (ANYmaterial)",
    "shell_material_matrices": "Material-axis shell stiffness `(Q, G_transverse, G12)` (ANYmaterial)",
    "validate_material": "Raise `ValueError` when a material violates the contract (ANYmaterial)",
    "DNVC208MaterialCurve": "DNV-RP-C208 stress-strain curve (ANYmaterial)",
    "curve_from_properties": "Build a DNV-RP-C208 curve from a property-table row (ANYmaterial)",
    "dnv_c208_steel_properties": "One DNV-RP-C208 low-fractile steel table row in SI units (ANYmaterial)",
    "dnv_c208_steel_curve": "DNV-RP-C208 steel curve for a grade and plate thickness (ANYmaterial)",
    # Component orders
    "GENERALIZED_BEAM_RESULTANT_ORDER": "Order of the six beam section resultants",
    "GENERALIZED_BEAM_STRAIN_ORDER": "Order of the six beam section strains",
    "GENERALIZED_BEAM_VELOCITY_ORDER": "Order of the six beam section velocities",
    "SHELL_MEMBRANE_VOIGT_ORDER": "Order of the in-plane shell components",
    "SHELL_TRANSVERSE_SHEAR_ORDER": "Order of the transverse shear components",
    # Elements
    "create_shell_element": "Create a shell element for its node count: 3, 4, 6 or 8; every three-node choice except the former S3 "
    "also needs `reference_normal`",
    "create_element": "Create a beam, shell or coupling element from its type name",
    "LegacyShellElement": "The shell class that holds the former Q4 and S3 formulations, and T6, Q8 and Q8R",
    "DEFAULT_Q4_FORMULATION": "Formulation `create_shell_element` uses for four-node shells",
    "DEFAULT_S3_FORMULATION": "Formulation `create_shell_element` uses for three-node shells",
    "LEGACY_Q4_AVAILABLE_THROUGH": "Last release line that promises the former Q4 formulation",
    "LEGACY_Q4_REMOVAL_TARGET": "Earliest release that may remove the former Q4 formulation",
    "QUALIFIED_Q4_FORMULATION_ID": "Formulation identifier stored with qualified Q4 elements",
    "QUALIFIED_S3_FORMULATION_ID": "Formulation identifier stored with the first qualified S3 elements",
    "GE_BEAM3_QUALIFIED_FORMULATION_ID": "Formulation identifier stored with native three-node beams",
    "S3_V2D_FORMULATION_ID": "Formulation identifier stored with S3 V2D elements",
    "S3_V2D_IMPLEMENTATION_ID": "Implementation identifier stored with S3 V2D elements",
    "S3_V2D_SELECTOR": "Selector for the S3 V2D element, the default triangle",
    "STRICT_FLAT_S3_V2_FORMULATION_ID": "Formulation identifier of the S3 V2 study element",
    "STRICT_FLAT_S3_V2_IMPLEMENTATION_ID": "Implementation identifier of the S3 V2 study element",
    "STRICT_FLAT_S3_V2_SELECTOR": "Selector for the S3 V2 study element",
    "STRICT_FLAT_S3_V2B_FORMULATION_ID": "Formulation identifier of the S3 V2B study element",
    "STRICT_FLAT_S3_V2B_IMPLEMENTATION_ID": "Implementation identifier of the S3 V2B study element",
    "STRICT_FLAT_S3_V2B_SELECTOR": "Selector for the S3 V2B study element",
    "STRICT_FLAT_S3_V2C_FORMULATION_ID": "Formulation identifier of the S3 V2C study element",
    "STRICT_FLAT_S3_V2C_IMPLEMENTATION_ID": "Implementation identifier of the S3 V2C study element",
    "STRICT_FLAT_S3_V2C_SELECTOR": "Selector for the S3 V2C study element",
    "StiffenerCrossSection": "Cross-section dimensions of a line stiffener (ANYmesher)",
    "QualifiedE4PLShellElement": "The E4-PL element, the default four-node shell",
    "NativeParityE4PLS3V2DShellElement": "The S3 V2D triangle, selected with `S3_V2D_SELECTOR`",
    "NativeParityCapabilityError": "An analysis asked the S3 V2D triangle for something it does not support",
    # Analyses and assembly
    "solve_static_nonlinear": "Solve incremental nonlinear statics with geometric and material nonlinearity",
    "compute_constraint_force_diagnostics": "Constraint forces and their resultants for a solved displacement field",
    "assemble_damping_matrix": "Assemble the Rayleigh damping matrix",
    "assemble_external_load_system": "Assemble the external load vector together with its load tangent",
    "assemble_external_load_tangent": "Assemble the tangent of displacement-dependent loads",
    "assemble_geometric_stiffness_matrix": "Assemble the global geometric stiffness matrix",
    "assemble_load_matrix": "Assemble one load column per load case",
    "assemble_load_vector": "Assemble the external load vector of a load case",
    "assemble_system": "Assemble stiffness and load in one call, with mass on request (compatibility form)",
    "ContactCapabilityReport": "What the general-contact solver implements for a request, and what is not verified",
    "ContactRequestIdentity": "Immutable snapshot that identifies one contact request",
    "export_recovery_capsule_to_sink": "Write one recovery capsule through a sink object supplied by the caller",
    "CouplingPolicy": "What to do with a coupling when an element it depends on is deleted",
    "CouplingResolutionError": "A strict coupling policy met a coupling to a deleted element",
    "ResolvedResultQuantity": "A result quantity's description together with its data",
    "solve_outcome": "The common outcome record of a result object; raises `TypeError` for other values, such as the tuple from `solve_linear`",
    "marine_contributions": "Trial and committed history for generic dynamic contributions",
    # Batches and envelopes
    "EnvelopeExtrema": "Minimum, maximum and absolute maximum of one enveloped quantity",
    "PreparedEnvelopeExtrema": "Extrema of one quantity, entity and component over all cases",
    "PreparedEnvelopeResult": "Complete envelope of a prepared evaluation, with its model identity",
    "PreparedGoverningValues": "Extreme values and the cases and times that govern them",
    "clear_recovery_batch_plan": "Discard the stress-recovery plan cached on a model's mesh",
    # Transient, contact and results
    "assemble_pressure_patch_load_vector": "Nodal load vector of a pressure patch at a given pressure",
    "ContactSkinGeometryError": "Shell skin geometry cannot be recovered for a contact request",
    "ContactShellSkinFace": "Reference and current corner positions of one shell skin face",
    "ContactShellSkinGeometry": "The shell skin faces used by one contact interaction",
    "ProgressCallback": "Signature of a progress callback: it receives one `ProgressEvent`",
    "SINK_METHODS": "Methods a recovery-capsule sink must provide",
    # SESAM and CalculiX syntax, owned by ANYfileio
    "FemRawRecord": "One raw SESAM record with its numeric and text views (ANYfileio)",
    "SesamFemDocument": "Parsed SESAM FEM file (ANYfileio)",
    "SesamFemError": "A SESAM file cannot be read or written safely (ANYfileio)",
    "SesamFemExportReport": "What a SESAM export wrote, with diagnostics (ANYfileio)",
    "export_sesam_fem": "Export a SESAM FEM document (ANYfileio)",
    "read_raw_records": "Read the raw records of a formatted SESAM file (ANYfileio)",
    "read_sesam_fem_document": "Read a formatted SESAM FEM document (ANYfileio)",
    "validate_sesam_fem_document": "Check a SESAM document without changing it (ANYfileio)",
    "write_sesam_fem_document": "Write a SESAM FEM document as formatted text (ANYfileio)",
    "CalculixParsedResults": "CalculiX results needed for comparisons (ANYfileio)",
    "merge_calculix_results": "Combine results parsed from several CalculiX files (ANYfileio)",
    "parse_calculix_dat": "Read buckling, frequency and reaction tables from a DAT file (ANYfileio)",
    "parse_calculix_frd": "Read coordinates, displacements, reactions and stresses from an FRD file (ANYfileio)",
    "CALCULIX_EXECUTABLE_ENV": "Environment variable that names the CalculiX executable",
    # Verification reports
    "generate_buckling_validity_report": "Run the buckling checks against the Euler column and return the report",
    "write_buckling_validity_report": "Run the buckling checks and write the report",
    "write_benchmark_report": "Run the infrastructure benchmarks and write the report",
    "write_beam_validity_report": "Run the beam validity checks and write the report",
    "beam_qualification_metrics": "Compare two- and three-node beam cantilevers with beam theory",
    "generate_element_qualification_report": "Run the Q8, Q8R and beam qualification checks and return the report",
    "write_element_qualification_report": "Run the Q8, Q8R and beam qualification checks and write the report",
    "q4_q8_convergence_cost_sweep": "Compare Q4 and Q8 accuracy and size on refined simply supported plates",
    "q8_free_mode_metric": "Count the zero-energy modes of one free Q8 element",
    "q8_mass_metric": "Compare the integrated mass of one Q8 element with the exact value",
    "q8r_free_mode_metric": "Count the zero-energy modes of one free Q8R element",
    "q8r_mass_metric": "Compare the integrated mass of one Q8R element with the exact value",
    "dnv_curve_metric": "Tabulate DNV-RP-C208 curve parameters for three steel grades",
    "element_tangent_metrics": "Compare beam and shell tangents with finite differences",
    "generate_plasticity_qualification_report": "Run the plasticity checks and return the report",
    "write_plasticity_qualification_report": "Run the plasticity checks and write the report",
    # Plain wording for names whose source text speaks to the development history
    "InterpolatedBeamShellMPCElement": "Coupling of an eccentric beam node to the interpolated motion of a shell",
    "verify_mesh_quality": "Mesh quality figures of a model as a dictionary (measured by ANYmesher)",
    "LegacyQ4DeprecationWarning": "Warning when the former four-node shell formulation is selected",
    "LegacyS3MigrationWarning": "Warning when a saved three-node shell without a formulation identifier loads as the former S3",
    "QualifiedS3MigrationWarning": "Warning when a saved S3 element gets its new identifier; its mechanics do not change",
    "shell_formulation_diagnostics": "Report which shell formulations are selected and whether the former Q4 is in use",
    "shell_element_from_dict": "Rebuild a saved shell element; refuses an unknown formulation identifier",
    "QualifiedE4PLS3ShellElement": "The first qualified S3 triangle (flat, MITC3+ based); only by direct construction or from a saved file",
    "StrictFlatLinearE4PLS3V2ShellElement": "S3 V2 study triangle for flat, linear, isotropic shells only",
    "StrictFlatLinearE4PLS3V2BShellElement": "S3 V2B study triangle for flat, linear, isotropic shells only",
    "StrictFlatLinearE4PLS3V2CShellElement": "S3 V2C study triangle for flat, linear, isotropic shells only",
    "StrictFlatLinearCapabilityError": "An analysis asked the S3 V2 study triangle for something it does not support",
    "StrictFlatLinearV2BCapabilityError": "An analysis asked the S3 V2B study triangle for something it does not support",
    "StrictFlatLinearV2CCapabilityError": "An analysis asked the S3 V2C study triangle for something it does not support",
    "GeometricallyExactBeam3D3NElement": "Straight three-node geometrically exact (Simo-Reissner) beam, selected explicitly",
    "generate_beam_mesh": "Build a fixed-end steel beam model",
    "generate_simple_panel_mesh": "Build a rectangular steel panel model without stiffeners",
    "generate_stiffened_panel_mesh": "Build a stiffened steel panel model with eccentric beam stiffeners",
    "EnvelopeReducer": "Track the minimum, maximum and absolute maximum of selected quantities over many cases",
    "evaluate_calculix_comparisons": "Compare CalculiX results with given absolute and relative tolerances",
    "threading_policy": "Set and report the number of threads used by the solver and its native libraries",
    "add_region_load": "Add a region load to a load case as nodal forces and moments",
    "element_kernel": "For a fully wet element: nodal forces and moments per unit corner pressure, the area, and the area share of each corner",
    "region_wrench": "Total force and moment of a region load about a point: `(Fx, Fy, Fz, Mx, My, Mz)`",
    "wet_region_load": "Nodal forces and moments of a pressure on the part of an element where the level, interpolated from its corners, is positive",
    "prepare_static_response_evaluator": "Prepare an evaluator that combines solved load patterns with one fixed baseline load case",
    "PreparedStaticResponseEvaluator": "Evaluator that combines solved load patterns with one fixed baseline load case",
    "solve_transient_contact": "Transient contact and impact of shells and round beams (in development). The opt-ins include two guided elastic "
    "shells, a free rigid sphere, and plastic Q4 shells of DNV-RP-C208 steel against a fixed plane; the "
    "[capability ledger](GENERAL_CONTACT_CAPABILITIES.md) lists every accepted combination and its limits",
    "registered_result_quantity_ids": "All identifiers that `resolve_result_quantity` accepts",
    "ContactSolverSettings": "Limits, tolerances and integration settings of the static contact solve",
    "RigidCappedCylinder": "A rigid cylinder with end caps",
    "TransientContactSettings": "Settings of the original fixed-plane transient contact call",
    "TransientContactResults": "Accepted states and histories of a transient contact solve (in development)",
    "create_native_transient_pair_analysis": "Build the development analysis of contact between two native three-node beams",
    "solve_native_transient_pair": "Run an analysis from `create_native_transient_pair_analysis`",
    "identify_general_contact_request": "Fingerprint one static contact request without solving it",
    "verify_general_contact_request": "Check that files and inputs still match a recorded contact request",
    "report_general_contact_capability": "Report whether the static contact solver implements a given request",
    "solve_static_contact_path": "Solve static contact along a path of prescribed displacements and forces",
    # Modules
    "b3_ge": "Workflow for the geometrically exact three-node beam; selected explicitly",
    "ge_beam3_native": "Lower-level interface of the geometrically exact three-node beam; import it with "
    "`from anyfesolver import ge_beam3_native as beam` (the linked guide is frozen and still writes `anysolver`)",
    "stiffened_shell": "Stiffened-shell workflow (experimental)",
    "solid_trace": "Edge displacements of linear Q4 and S3 shells, used by the shell-solid coupling",
    "marine_rigid": "Six-DOF rigid-body mechanics in SI units and world axes (in development)",
    "marine_mechanical": "Fixed-step nonlinear Newmark solver for rigid bodies and mooring nodes (in development)",
    "marine_linear": "Linear radiation dynamics with a fixed time step (experimental)",
    "marine_potential_flow": "Potential-flow loads as a contribution to the marine solver (in development)",
    "marine_hydro_coordinates": "Transformations between body motion and equilibrium coordinates (in development)",
    "marine_morison": "Morison loads on straight submerged members (in development)",
    "marine_mooring": "Assembly of mooring lines connected to rigid bodies (in development)",
    "marine_equilibrium": "Static equilibrium of a mooring line with fixed end points (in development)",
    "marine_coupled_equilibrium": "Static equilibrium of bodies, links and lines together (in development)",
    "marine_seabed": "Frictionless spring-damper seabed contact for lines (in development)",
    "marine_link": "Six-DOF spring-damper links between two rigid bodies (in development)",
    "ge_beam3_native_dynamics": "Dynamics of the geometrically exact three-node beam, without contact (in development)",
    "ge_beam3_native_connected_dynamics": "Dynamics of connected geometrically exact three-node beams (in development)",
    "e4_pl_enriched": "E4-PL shell with four extra bubble freedoms for contact studies (experimental)",
    "e4_pl_enriched_nonlinear": "Nonlinear elastic version of the enriched E4-PL shell (in development)",
    "experimental_csr_assembly": "Alternative sparse assembly used for speed comparisons; normal analyses do not use it",
    "quality_control": "Analytical checks, patch tests and convergence studies of the solver",
    "test_cases": "Ready-made ship-panel, buckling and vibration demonstration cases",
    "composite_strip_verification": "Analytical composite-strip checks of beam-to-shell coupling",
    "sestra_verification": "Comparison with Sestra on the same model: linear membrane (development)",
    "sestra_three_case": "Comparison with Sestra: plate, flat bar, and both together (development)",
    "sestra_structure_benchmarks": "Comparison with Sestra: small structures (development)",
    "sestra_mixed_verification": "Comparison with Sestra: pressure-loaded shells with beams (development)",
    "sestra_deep_diagnostics": "Comparison with Sestra: diagnosis of plate and attachment differences (development)",
}


class ClassificationError(SystemExit):
    """The source and the classification above disagree."""


def module_path(module: str) -> Path:
    base = PACKAGE.joinpath(*module.split("."))
    return base / "__init__.py" if base.is_dir() else base.with_suffix(".py")


@lru_cache(maxsize=None)
def _tree(module: str) -> ast.Module:
    return ast.parse(module_path(module).read_text(encoding="utf-8"))


def _statements(body):
    """Top-level statements, including those inside ``if``/``try`` blocks."""

    for node in body:
        yield node
        for field in ("body", "orelse", "finalbody"):
            if isinstance(node, (ast.If, ast.Try)):
                yield from _statements(getattr(node, field, []))


def find(module: str, name: str, seen=frozenset()):
    """Return ``(module, node)`` defining ``name``, or ``(package, None)`` when another package owns it."""

    if (module, name) in seen:
        return module, None
    seen = seen | {(module, name)}
    found = None
    for node in _statements(_tree(module).body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            found = (module, node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                found = (module, node)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) != name:
                    continue
                if not node.level:
                    found = (node.module.split(".")[0], None)
                    continue
                path = module_path(module)
                parts = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
                parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                source = ".".join(parts + ([node.module] if node.module else []))
                if source and module_path(source).exists():
                    found = find(source, alias.name, seen)
    if found is None and (PACKAGE / module).is_dir():  # lazily exported by the subpackage
        hits = []
        for path in sorted((PACKAGE / module).glob("*.py")):
            child = f"{module}.{path.stem}"
            if path.stem != "__init__" and any(
                isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name for node in _tree(child).body
            ):
                hits.append(find(child, name, seen))
        if len(hits) == 1:
            found = hits[0]
    return found or (module, None)


def first_sentence(text: str) -> str:
    paragraph = " ".join(text.strip().split("\n\n")[0].split())
    match = re.match(r"(.+?[.!?])(?=\s+[A-Z`(]|$)", paragraph)
    sentence = match.group(1) if match else paragraph
    return sentence.replace("``", "`").replace("|", "\\|").rstrip(".").rstrip()


def call(node) -> str:
    """``name(required, ...)`` for a function: the arguments a caller must give."""

    arguments = node.args
    positional = arguments.posonlyargs + arguments.args
    required = [item.arg for item in positional[: len(positional) - len(arguments.defaults)]]
    by_name = [a.arg for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults) if d is None]
    required += ["*", *by_name] if by_name else []
    optional = arguments.defaults or arguments.vararg or arguments.kwarg
    optional = optional or any(default is not None for default in arguments.kw_defaults)
    return f"{node.name}({', '.join(required + (['...'] if optional else []))})"


def _constant(name: str, node) -> str:
    """Describe an alias, a default report path or a literal constant."""

    text = DESCRIPTIONS.get(name, "")
    if not text and isinstance(node.value, ast.Name):
        return f"Alias of `{node.value.id}`"
    if not text and name.startswith("DEFAULT_") and name.endswith(("_PATH", "_DIR")):
        parts = re.findall(r"'([^']+)'", ast.unparse(node.value))
        return f"Default output location: `{'/'.join(parts)}`"
    try:
        value = ast.literal_eval(node.value)
    except ValueError:
        return text
    if isinstance(value, tuple):
        value = ", ".join(str(item) for item in value)
    return f"{text}: `{value}`" if text else ""


def describe(name: str, module: str, attribute: str | None):
    """Return ``(label, description)`` for one root name."""

    if attribute is None:
        return name, DESCRIPTIONS.get(name) or first_sentence(ast.get_docstring(_tree(name)) or "")
    owner, node = find(module, attribute)
    label = name
    text = ""
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        return label, _constant(name, node)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        label = call(node).replace(node.name, name, 1)
        text = ast.get_docstring(node) or ""
    elif isinstance(node, ast.ClassDef):
        text = ast.get_docstring(node) or ""
    return label, DESCRIPTIONS.get(name) or (first_sentence(text) if text else "")


def public_modules() -> list[str]:
    files = {path.stem for path in PACKAGE.glob("*.py")}
    packages = {path.parent.name for path in PACKAGE.glob("*/*.py")}
    return sorted(name for name in files | packages if not name.startswith("_"))


def _exports(tree: ast.Module, node) -> list[str]:
    """The names in an ``__all__`` literal, following ``*sorted(_NAMES)`` entries."""

    names: list[str] = []
    for item in node.elts:
        if isinstance(item, ast.Starred):
            source = item.value.args[0] if isinstance(item.value, ast.Call) else item.value
            value = next(
                n.value
                for n in tree.body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == source.id for t in n.targets)
            )
            literal = value.args[0] if isinstance(value, ast.Call) else value
            names += sorted(ast.literal_eval(literal))
        else:
            names.append(ast.literal_eval(item))
    return names


def module_names(module: str) -> list[str]:
    """``__all__`` of a module, otherwise its public functions and classes."""

    tree = _tree(module)
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            names = _exports(tree, node.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            names += _exports(tree, node.value)
    if names:
        return names
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_")
    ]


def build() -> str:
    names, exported = extract(INIT.read_text(encoding="utf-8"))
    problems: list[str] = []
    by_module: dict[str, list[str]] = {}
    for name in exported:
        module, attribute = names[name]
        by_module.setdefault(TOPIC_MODULE.get(name) or (name if attribute is None else module), []).append(name)

    classified = [module for _title, _text, modules in TOPICS for module in modules]
    problems += [f"root names of module {m!r} are in no topic" for m in sorted(set(by_module) - set(classified))]
    problems += [f"topic module {m!r} exports nothing" for m in classified if m not in by_module]
    entry = [module for group in ENTRY_MODULES.values() for module in group]
    implementation = [module for group in IMPLEMENTATION.values() for module in group]
    everything = classified + entry + implementation
    problems += [f"module {m!r} is not classified" for m in public_modules() if m not in everything]
    problems += [f"classified module {m!r} does not exist" for m in everything if not (module_path(m).exists() or (PACKAGE / m).is_dir())]
    problems += [f"module {m!r} is both public and implementation" for m in implementation if m in classified + entry]

    lines = [
        "# API reference",
        "",
        "Generated by `python tools/generate_api_reference.py`; do not edit by hand.",
        "",
        "How the package is organised:",
        "",
        "1. **Root names** (`from anyfesolver import solve_linear`): models, loads, analyses and results. "
        "This is the normal entry point.",
        "2. **Modules imported by path** (`from anyfesolver.runtime import ...`): application facades and "
        "opt-in or development routes.",
        "3. **Implementation modules**: names with a leading underscore, and those listed in the last section. "
        "Applications should not import them.",
        "",
        "In the tables, a function shows the arguments that its signature always requires. Arguments after `*` are given "
        "by name, and `...` stands for the others, some of which a certain element or analysis can still need. "
        "`help(anyfesolver.<name>)` prints the full signature and the limits.",
        "",
        "Being callable is not a qualification claim. See the [production scope](../README.md#production-scope).",
        "",
        "## Contents",
        "",
    ]

    def anchor(title: str) -> str:
        return re.sub(r"[^a-z0-9 \-]", "", title.lower()).replace(" ", "-")

    titles = [title for title, _text, _modules in TOPICS]
    lines += [f"- [{title}](#{anchor(title)})" for title in titles]
    lines += [
        "- [Modules imported by path](#modules-imported-by-path)",
        "- [Implementation modules](#implementation-modules)",
        "",
        "# Root names",
    ]
    for title, text, modules in TOPICS:
        lines += ["", f"## {title}", ""]
        if text:
            lines += [text, ""]
        lines += ["| Name | Description | Module |", "|---|---|---|"]
        for module in modules:
            for name in sorted(by_module.get(module, []), key=lambda n: (n.isupper(), n.lower())):
                label, description = describe(name, *names[name])
                if not description:
                    problems.append(f"{name} ({module}) has no docstring and no entry in DESCRIPTIONS")
                lines.append(f"| `{label}` | {description} | `{module}` |")
    lines += [
        "",
        "# Modules imported by path",
        "",
        "Import these as `anyfesolver.<module>`. Development routes state their limits in the linked guide "
        "and in the module docstring.",
    ]
    longer: list[tuple[str, list[str]]] = []
    for group, modules in ENTRY_MODULES.items():
        lines += ["", f"## {group}", "", "| Module | Purpose | Main names | Guide |", "|---|---|---|---|"]
        for module, guide in modules.items():
            purpose = DESCRIPTIONS.get(module) or first_sentence(ast.get_docstring(_tree(module)) or "")
            if not purpose:
                problems.append(f"module {module} has no docstring and no entry in DESCRIPTIONS")
            public = module_names(module)
            if not public:
                problems.append(f"module {module} exports no names")
            main = MAIN_NAMES.get(module, public[:SHOWN])
            problems += [f"main name {n!r} is not exported by {module}" for n in main if n not in public]
            shown = ", ".join(f"`{name}`" for name in main)
            if len(public) > len(main):
                shown += f"; [all {len(public)}](#names-by-module)"
                longer.append((module, public))
            if guide and not (ROOT / "docs" / guide).exists():
                problems.append(f"guide {guide} of {module} does not exist")
            link = f"[{Path(guide).stem}]({guide})" if guide else "Module docstring"
            lines.append(f"| `{module}` | {purpose} | {shown} | {link} |")
    lines += ["", "## Names by module", "", "The modules above that export more names than the tables show."]
    for module, public in longer:
        lines += ["", f"- **`{module}`:** " + ", ".join(f"`{name}`" for name in sorted(public, key=str.lower)) + "."]
    lines += [
        "",
        "# Implementation modules",
        "",
        "These have no leading underscore because recorded source hashes and saved files use their names. "
        "They can change without notice.",
        "",
    ]
    for group, modules in IMPLEMENTATION.items():
        lines.append(f"- **{group}:** " + ", ".join(f"`{module}`" for module in modules) + ".")
    lines += ["", "Three functions in these modules are supported for diagnostics; "
              "[nonlinear performance](NONLINEAR_PERFORMANCE.md) explains them:", ""]
    for (module, name), purpose in DIAGNOSTICS.items():
        node = find(module, name)[1]
        if node is None or module not in implementation:
            problems.append(f"diagnostic function {name!r} is not in implementation module {module}")
        else:
            lines.append(f"- `anyfesolver.{module}.{call(node)}`: {purpose}.")
    unused = sorted(set(DESCRIPTIONS) - set(exported) - set(entry))
    problems += [f"DESCRIPTIONS entry {name!r} is unused" for name in unused]
    if problems:
        raise ClassificationError("API reference cannot be generated:\n  " + "\n  ".join(problems))
    return "\n".join(lines) + "\n"


def main(argv) -> int:
    text = build()
    if "--check" in argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current.replace("\r\n", "\n") != text:
            print(f"{TARGET} is stale; run python tools/generate_api_reference.py")
            return 1
        return 0
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

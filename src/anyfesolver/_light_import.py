"""Opt-in light package import for ANYfem's shell-axes child processes.

``import anyfesolver`` loads the whole package (about 220 modules).  Several
modules complete each other at import time: ``prepared_static_response``
installs the execution guard of ``prepared_static``, and
``nonlinear_performance_bootstrap`` rebinds functions of
``nonlinear_performance``.  The eager import is therefore the default and the
only mode for ordinary use.

A process whose environment holds exactly ``ANYFESOLVER_LIGHT_IMPORT=
axes-child-v1`` *before its first* ``import anyfesolver`` gets the light mode
instead (any other value keeps the eager import):

* root names (``anyfesolver.FEMesh``, ``from anyfesolver import X``) resolve on
  first access from the module that defines them (``_light_names.NAMES``, the
  same objects the eager import binds);
* only the audited modules in ``LIGHT_MODULES`` may be imported.  Importing any
  other ``anyfesolver`` module raises :class:`LightImportRefusal`, a
  ``BaseException`` that ordinary ``except Exception`` fallbacks do not catch
  (fail closed):
  a module whose guard or completion lives in a module the light process did
  not load never runs unguarded.  A test shows every module in
  ``LIGHT_MODULES`` has the same module state in a light process as under the
  eager import (``tests/test_light_import.py``).

The light mode exists for one caller: the D2-1 parallel shell-axes child,
which decodes a solved model and runs ``recover_shell_axes``.  Anything the
child path needs outside the list is refused, and ANYfem then recovers the
axes serially in the parent (its fail-closed fallback).
"""

from __future__ import annotations

import sys
from typing import Any, Dict, MutableMapping

LIGHT_IMPORT_ENV = "ANYFESOLVER_LIGHT_IMPORT"
LIGHT_IMPORT_VALUE = "axes-child-v1"
REFUSAL_CODE = "LIGHT_IMPORT_MODULE_NOT_AUDITED"

#: Modules a light process may import: the shell-axes child's closure (the
#: solved model's element, mesh, section and material classes as the
#: transport decodes them, and ``shell_axes_outputs``), measured on the
#: linear and quadratic 60 m barge payloads and the solver's axes fixtures.
LIGHT_MODULES = frozenset(
    {
        "anyfesolver",
        "anyfesolver._compensated_contractions",
        "anyfesolver._compensated_native",
        "anyfesolver._light_import",
        "anyfesolver._light_names",
        "anyfesolver._native_rotation_state",
        "anyfesolver._q4_assumed_strain_plasticity",
        "anyfesolver._q4_shape_reuse",
        "anyfesolver._qualified_authority_epoch",
        "anyfesolver.activity",
        "anyfesolver.beam_sections",
        "anyfesolver.boundary",
        "anyfesolver.constraint_audit",
        "anyfesolver.e4_pl_element",
        "anyfesolver.e4_pl_s3_element",
        "anyfesolver.e4_pl_s3_initial_fields",
        "anyfesolver.e4_pl_s3_state",
        "anyfesolver.e4_pl_s3_v2c_element",
        "anyfesolver.e4_pl_s3_v2d_element",
        "anyfesolver.e4_pl_s3_v2d_state",
        "anyfesolver.element_capabilities",
        "anyfesolver.elements",
        "anyfesolver.exact_beam_batch",
        "anyfesolver.fe_core",
        "anyfesolver.initial_field_state",
        "anyfesolver.jit_compiler",
        "anyfesolver.material_curves",
        "anyfesolver.materials",
        "anyfesolver.matrix_assembly",
        "anyfesolver.mesh_gen",
        "anyfesolver.plasticity",
        "anyfesolver.recovery_shell_frames",
        "anyfesolver.s3_reference_batch",
        "anyfesolver.s3_v2c_fast_assembly",
        "anyfesolver.s3_v2d_fast_assembly",
        "anyfesolver.shell_axes_outputs",
        "anyfesolver.shell_sections",
        "anyfesolver.threading_policy",
        "anyfesolver.vectorized_nonlinear",
    }
)


class LightImportRefusal(BaseException):
    """A light-mode process asked for a module outside ``LIGHT_MODULES``.

    A ``BaseException`` (like ``KeyboardInterrupt``), not an ``ImportError``:
    solver code that falls back to another route on ``except Exception`` or
    ``except ImportError`` (for example the batched Q4 formation predictor)
    must not turn a refused module into a silently different computation
    (Codex r3 of 2026-12-01).  The solver's ``except BaseException`` handlers
    clean up and re-raise.  ``name`` is the refused module."""

    code = REFUSAL_CODE

    def __init__(self, module: str) -> None:
        super().__init__(
            f"{REFUSAL_CODE}: {module} is not available in the light anyfesolver import "
            f"({LIGHT_IMPORT_ENV}={LIGHT_IMPORT_VALUE}); only the audited shell-axes child modules are"
        )
        self.name = module

    def __reduce__(self) -> tuple:
        return (type(self), (self.name,))


class _LightImportFinder:
    """First entry of ``sys.meta_path`` in a light process: refuses every
    ``anyfesolver`` module outside ``LIGHT_MODULES``; finds nothing itself."""

    @staticmethod
    def find_spec(fullname: str, path: Any = None, target: Any = None) -> None:
        if fullname.startswith("anyfesolver.") and fullname not in LIGHT_MODULES:
            raise LightImportRefusal(fullname)
        return None


def light_import_requested(environ: MutableMapping[str, str]) -> bool:
    """True only for the exact opt-in value."""

    return environ.get(LIGHT_IMPORT_ENV) == LIGHT_IMPORT_VALUE


def install_light_import(namespace: Dict[str, Any]) -> None:
    """Make ``namespace`` (the package's globals) resolve root names lazily and
    put the refusing finder first in ``sys.meta_path``."""

    from importlib import import_module

    from ._light_names import ALL, NAMES

    if not any(type(finder) is _LightImportFinder for finder in sys.meta_path):
        sys.meta_path.insert(0, _LightImportFinder())
    package = namespace["__name__"]

    def __getattr__(name: str) -> Any:
        spec = NAMES.get(name)
        if spec is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        module, attribute = spec
        loaded = import_module("." + module, package)  # refused outside LIGHT_MODULES
        value = loaded if attribute is None else getattr(loaded, attribute)
        namespace[name] = value
        return value

    def __dir__() -> list:
        return sorted(set(namespace) | set(ALL))

    namespace["__getattr__"] = __getattr__
    namespace["__dir__"] = __dir__
    namespace["__all__"] = list(ALL)

"""MCP provider for ANYfeSolver (domain ``solver``): read-only information.

Exposes versions and optional runtimes, the element formulations with their
declared capability gaps and restrictions, and the declared analysis capability
entries. It solves nothing and accepts no model.

The module is transport-neutral data: it imports no MCP, host or LLM package.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module, metadata
from importlib.util import find_spec
import platform
import sys

__all__ = ["provider"]

_LIMIT = {"type": "integer", "minimum": 1, "maximum": 500, "description": "page size, default 50"}
_OFFSET = {"type": "integer", "minimum": 0, "description": "first item of the page, default 0"}


def _operation(name, summary, properties):
    return {"name": name, "summary": summary, "effect": "read",
            "input_schema": {"type": "object", "additionalProperties": False,
                             "properties": properties, "required": []}}


_OPERATIONS = (
    _operation("status", "Solver version, optional runtimes (numba, pardiso, solids, ...) and result quantity ids",
               {}),
    _operation("element_types", "Element formulations with node counts, defaults and declared capability gaps",
               {"element": {"type": "string",
                            "description": "one element name from the list, to get its full capability matrix"},
                "limit": _LIMIT, "offset": _OFFSET}),
    _operation("capabilities", "Declared analysis capabilities with limits and limitations (no verification is run)",
               {"limit": _LIMIT, "offset": _OFFSET}),
)

_GUIDE = (
    "Read-only facts about ANYfeSolver; nothing is solved. A solver model is a set of Python objects with "
    "no document format, so build and solve models through the ANYfem domain 'fem'. solver.status: version "
    "and optional runtimes. solver.element_types: formulations; no declared gap does not mean qualified. "
    "solver.capabilities: declared scope and limitations; status 'not_evaluated' means the verification "
    "gates were not run here. General-contact and stiffened-shell capability reports need a model or "
    "analysis object and are not offered. Units are SI."
)

# name, family, node count, factory selector, default for its topology
_SHELLS = (
    ("shell-q4-e4-pl", "shell", 4, "e4-pl", True),
    ("shell-s3-e4-pl-v2d", "shell", 3, "e4-pl-s3-v2d", True),
    ("shell-s3-e4-pl-v2c", "shell", 3, "e4-pl-s3-v2c", False),
    ("shell-s3-e4-pl-v2b", "shell", 3, "e4-pl-s3-v2b", False),
    ("shell-s3-e4-pl-v2", "shell", 3, "e4-pl-s3-v2", False),
    ("shell-s3-legacy", "shell", 3, "legacy-s3", False),
    ("shell-q4-legacy", "shell", 4, "legacy", False),
    ("shell-t6-legacy", "shell", 6, "legacy", True),
    ("shell-q8-legacy", "shell", 8, "legacy", True),
)
# name, family, node count, default, module, class
_OTHERS = (
    ("beam-b2", "beam", 2, True, "elements", "BeamElement"),
    ("beam-b3", "beam", 3, True, "elements", "QuadraticBeamElement"),
    ("beam-b3-ge", "beam", 3, False, "ge_beam3_element", "GeometricallyExactBeam3D3NElement"),
    ("coupled-beam-shell", "connection", 2, False, "elements", "CoupledBeamShellElement"),
)
_OPTIONAL = (
    ("numba", "numba"), ("pardiso", "pypardiso"), ("results_runtime", "anyfesolver_results"),
    ("solids", "anysolid"), ("marine_excitation", "anyhydro"), ("marine_morison", "anyloads"),
    ("general_contact_geometry", "anygeometry"),
)


class Refusal(Exception):
    def __init__(self, code, message, *, path=None, details=None):
        super().__init__(message)
        self.code, self.path, self.details = code, path, dict(details or {})


def _arguments(operation, arguments):
    schema = next((item["input_schema"] for item in _OPERATIONS if item["name"] == operation), None)
    if schema is None:
        raise Refusal("UNKNOWN_OPERATION", f"no operation {operation!r}")
    if not isinstance(arguments, Mapping):
        raise Refusal("BAD_ARGUMENTS", "arguments must be an object")
    unknown = sorted(set(arguments) - set(schema["properties"]))
    if unknown:
        raise Refusal("BAD_ARGUMENTS", f"unknown arguments {unknown}")
    for name, value in arguments.items():
        rule = schema["properties"][name]
        kind = str if rule["type"] == "string" else int
        if not isinstance(value, kind) or isinstance(value, bool):
            raise Refusal("BAD_ARGUMENTS", f"{name} must be of type {rule['type']}", path=f"$.{name}")
        if kind is int and not rule["minimum"] <= value <= rule.get("maximum", value):
            raise Refusal("BAD_ARGUMENTS", f"{name} is out of range", path=f"$.{name}")
    return dict(arguments)


def _declared(element):
    """Capability declarations of an element object."""

    matrix = getattr(element, "capability_matrix", None)
    return {
        "formulation_id": getattr(element, "formulation_id", None),
        "capability_gaps": sorted(getattr(element, "capability_gaps", ())),
        "capability_restrictions": dict(getattr(element, "capability_restrictions", {})),
    }, (None if matrix is None else dict(matrix()))


def _shell(node_count, selector):
    from .elements import create_shell_element

    # A reference normal only orients the object; no declaration depends on it.
    options = {"reference_normal": (0.0, 0.0, 1.0)} if selector.startswith("e4-pl-s3") else {}
    return create_shell_element(1, list(range(1, node_count + 1)), "unused", formulation=selector, **options)


def _element_row(name, detail):
    for key, family, nodes, selector, default in _SHELLS:
        if key == name:
            element = _shell(nodes, selector)
            declared, matrix = _declared(element)
            row = {"name": key, "family": family, "nodes": nodes, "default": default,
                   "formulation": selector, "class": type(element).__name__} | declared
            break
    else:
        key, family, nodes, default, module, class_name = next(item for item in _OTHERS if item[0] == name)
        element_class = getattr(import_module(f"{__package__}.{module}"), class_name)
        gaps = getattr(element_class, "capability_gaps", None)
        row = {"name": key, "family": family, "nodes": nodes, "default": default, "class": class_name,
               "formulation_id": getattr(element_class, "formulation_id", None),
               # The declared set is a class constant; no element data is needed to read it.
               "capability_gaps": sorted(gaps.fget(None)) if isinstance(gaps, property) else [],
               "capability_restrictions": {}}
        matrix = None
    if detail:
        row["capability_matrix"] = matrix
    return row


class _Session:
    def __init__(self, context):
        """No file access is needed."""

    def close(self):
        """Nothing is held open."""

    def call(self, name, arguments):
        made = _arguments(name, arguments)
        return getattr(self, "_" + name)(**made)

    def _status(self):
        from . import __version__
        from .jit_compiler import jit_diagnostics
        from .quantities import registered_result_quantity_ids

        optional = {}
        for label, module in _OPTIONAL:
            optional[label] = {"module": module, "installed": find_spec(module) is not None}
        jit = jit_diagnostics()
        # Numba itself can be told to run every kernel as plain Python.
        config = getattr(sys.modules.get("numba"), "config", None)
        if jit["enabled"] and getattr(config, "DISABLE_JIT", False):
            jit = {"enabled": False, "backend": "python", "disabled_reason": "numba_disable_jit"}
        return {
            "version": __version__,
            "python": platform.python_version(),
            "optional": optional,
            "jit": {"enabled": jit["enabled"], "backend": jit["backend"], "disabled_reason": jit["disabled_reason"]},
            "packages": {name: _installed_version(name) for name in ("numpy", "scipy", "numba", "pypardiso")},
            "result_quantity_ids": list(registered_result_quantity_ids()),
        }

    def _element_types(self, element=None, limit=50, offset=0):
        names = [item[0] for item in (*_SHELLS, *_OTHERS)]
        if element is not None:
            if element not in names:
                raise Refusal("UNKNOWN_ELEMENT", f"no element {element!r}", details={"elements": names})
            return _element_row(element, True)
        return {"total": len(names), "offset": offset,
                "items": [_element_row(name, False) for name in names[offset:offset + limit]]}

    def _capabilities(self, limit=50, offset=0):
        from .production_readiness import build_capability_matrix

        # A report without gates: the declared entries are built and nothing is solved.
        entries = build_capability_matrix({"release_gates": {}})
        items = []
        for entry in entries[offset:offset + limit]:
            item = entry.to_dict()
            del item["gate_blockers"]
            items.append(item)
        return {"total": len(entries), "offset": offset, "verification_gates": "not run", "items": items}


def _installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


class _Provider:
    contract = 1
    domain = "solver"
    summary = "ANYfeSolver facts: element formulations, declared analysis capabilities, runtimes"
    guide = _GUIDE
    operations = _OPERATIONS

    def __init__(self):
        from . import __version__

        self.version = __version__

    def open(self, context):
        return _Session(context)


def provider():
    """Return the ``solver`` domain provider."""

    return _Provider()

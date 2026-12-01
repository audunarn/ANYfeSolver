"""Subprocess helper of test_light_import.py: python _light_import_probe.py <mode> <out.json> [module]

Modes:

* ``eager``: ``import anyfesolver`` (the default), then fingerprint every module
  in ``LIGHT_MODULES``.
* ``single <module>`` (light): import only that module (and whatever it
  imports itself) and fingerprint it.  A module whose import-time completion
  lives in another module therefore shows up even when the full list would
  have loaded that other module too (Codex r2 of 2026-12-01).
* ``light`` / ``light-reversed``: import all of ``LIGHT_MODULES`` in sorted or
  reversed order and fingerprint them.
* ``refusals`` (light): try every package module outside ``LIGHT_MODULES``
  (enumerated from the source tree, including modules inside refused
  packages) and every root name.
* ``default``: report how the package was imported (any environment).
* ``control`` (eager): the fingerprint of known import-time installs.

A fingerprint records each module global: functions by defining module,
qualname, code (bytecode, constants, names) and closure cells; classes with
their namespace; containers and mappings with their items; arrays by bytes;
other objects by type and instance attributes.  A value another module
installs, rebinds, wraps or registers at import time shows up as a difference.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

SKIP = {"__builtins__", "__loader__", "__spec__", "__cached__", "__file__", "__path__", "__doc__"}

#: ints at least this large are object addresses (``id()`` values recorded in
#: authority snapshots); they differ between any two processes
ADDRESS_FLOOR = 2**36

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "anyfesolver"


def _scalar(value):
    if type(value) is int and abs(value) >= ADDRESS_FLOOR:
        return ["int", "<address-sized>"]
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return [type(value).__name__, repr(value)]
    return None


def _code(code, depth):
    consts = []
    for item in code.co_consts:
        if isinstance(item, types.CodeType):
            consts.append(_code(item, depth - 1) if depth > 0 else ["code", item.co_qualname])
        else:
            consts.append(fp(item, 0))
    digest = hashlib.sha256(code.co_code).hexdigest()
    return ["code", code.co_qualname, digest, list(code.co_names), list(code.co_varnames), consts]


def _function(value, depth):
    """Defining module, qualname and code (a wrapper that copies the qualname
    has other code).  Closure cells are left to the in-process write audit:
    they hold caches whose contents depend on what ran before."""

    entry = ["function", value.__module__, value.__qualname__, _code(value.__code__, 2)]
    if depth > 0:
        entry.append(fp(value.__defaults__, depth - 1))
        entry.append(fp(value.__kwdefaults__, depth - 1))
        wrapped = value.__dict__.get("__wrapped__")
        if wrapped is not None:
            entry.append(["wraps", fp(wrapped, depth - 1)])
    return entry


def fp(value, depth=3):
    scalar = _scalar(value)
    if scalar is not None:
        return scalar
    if isinstance(value, types.ModuleType):
        return ["module", value.__name__]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return ["ndarray-object", list(value.shape), [fp(v, depth - 1) for v in value.ravel()[:64]]]
        return ["ndarray", str(value.dtype), list(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]
    if isinstance(value, np.generic):
        return ["npscalar", str(value.dtype), repr(value.item())]
    if isinstance(value, type):
        entry = ["class", getattr(value, "__module__", "?"), getattr(value, "__qualname__", "?")]
        if depth > 0 and str(getattr(value, "__module__", "")).startswith("anyfesolver"):
            names = {}
            for key, item in type.__dict__["__dict__"].__get__(value).items():
                if key in ("__dict__", "__weakref__", "__doc__", "_abc_impl"):
                    continue
                names[key] = fp(item, depth - 1)
            entry.append(sorted(names.items()))
        return entry
    if isinstance(value, types.FunctionType):
        return _function(value, depth)
    if isinstance(value, types.MethodType):
        return ["method", fp(value.__func__, depth), fp(value.__self__, 0)]
    if isinstance(value, types.BuiltinFunctionType):
        return ["builtin", getattr(value, "__module__", "?"), value.__qualname__]
    if isinstance(value, (staticmethod, classmethod)):
        return [type(value).__name__, fp(value.__func__, depth)]
    if isinstance(value, property):
        return ["property", fp(value.fget, depth), fp(value.fset, depth), fp(value.fdel, depth)]
    if isinstance(value, (dict, types.MappingProxyType)):
        if depth <= 0:
            return [type(value).__name__, len(value)]
        items = sorted((json.dumps(fp(k, 1)), fp(v, depth - 1)) for k, v in value.items())
        return [type(value).__name__, items]
    if isinstance(value, (list, tuple)):
        if depth <= 0:
            return [type(value).__name__, len(value)]
        return [type(value).__name__, [fp(v, depth - 1) for v in value]]
    if isinstance(value, (set, frozenset)):
        if depth <= 0:
            return [type(value).__name__, len(value)]
        return [type(value).__name__, sorted(json.dumps(fp(v, depth - 1)) for v in value)]
    kind = type(value)
    entry = ["object", kind.__module__, kind.__qualname__]
    wrapped = getattr(value, "__wrapped__", None) if callable(value) else None
    if wrapped is not None:  # functools.lru_cache, partial-like wrappers
        entry.append(["wraps", fp(wrapped, depth - 1)])
    if isinstance(value, __import__("functools").partial):
        entry.append(["partial", fp(value.func, depth - 1), fp(value.args, depth - 1), fp(value.keywords, depth - 1)])
    return entry


def fingerprint(names):
    out = {}
    for name in names:
        module = sys.modules[name]
        out[name] = {key: fp(value) for key, value in sorted(vars(module).items()) if key not in SKIP}
    return out


def package_modules():
    """Every module of the package from the source tree (refused packages included)."""

    names = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative = path.relative_to(PACKAGE_ROOT.parent).with_suffix("")
        parts = list(relative.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if any(not part.isidentifier() for part in parts):
            continue
        names.append(".".join(parts))
        # namespace packages (a directory of modules without __init__.py)
        for depth in range(2, len(parts)):
            package = parts[:depth]
            if not (PACKAGE_ROOT.parent.joinpath(*package) / "__init__.py").exists():
                names.append(".".join(package))
    return sorted(set(names))


def authority_registry():
    """The authority epoch's closure-held registries, by subscriber and target names."""

    epoch = sys.modules["anyfesolver._qualified_authority_epoch"]
    cells = {}
    for value in vars(epoch).values():
        code = getattr(value, "__code__", None)
        if code is None or not value.__closure__:
            continue
        for name, cell in zip(code.co_freevars, value.__closure__):
            try:
                cells[name] = cell.cell_contents
            except ValueError:
                pass

    def label(obj):
        function = getattr(obj, "__func__", obj)
        return f"{getattr(function, '__module__', '?')}:{getattr(function, '__qualname__', type(obj).__qualname__)}"

    out = {}
    for key in ("module_subscribers", "type_subscribers", "tracked_module_types", "protected_type_entries"):
        rows = []
        for target, entries in cells[key].items():
            name = f"{getattr(target, '__module__', '')}:{getattr(target, '__qualname__', getattr(target, '__name__', '?'))}"
            if key.endswith("subscribers"):
                for callback, names in entries.items():
                    rows.append([name, label(callback), sorted(names) if names is not None else None])
            elif key == "protected_type_entries":
                rows.append([name, sorted(entries)])
            else:
                rows.append([name, label(entries)])
        out[key] = sorted(rows, key=json.dumps)
    return out


def _identities(module):
    """Object identities of a module's state: globals; class attributes of the
    classes it defines; items of its module-level containers; attributes of
    its module-level objects (one level)."""

    state = {}
    keep = []
    for key, value in list(vars(module).items()):
        if key in SKIP:  # import-system bookkeeping (the spec is marked initialized afterwards)
            continue
        keep.append(value)
        state[("global", key)] = id(value)
        if isinstance(value, type) and getattr(value, "__module__", None) == module.__name__:
            for attr, item in list(type.__dict__["__dict__"].__get__(value).items()):
                keep.append(item)
                state[("class", key, attr)] = id(item)
        elif isinstance(value, (dict, types.MappingProxyType)):
            items = list(value.items())
            keep.append(items)
            state[("items", key)] = tuple((id(k), id(v)) for k, v in items)
        elif isinstance(value, (list, set, frozenset, tuple)):
            items = list(value)
            keep.append(items)
            state[("items", key)] = tuple(sorted(id(v) for v in items)) if isinstance(value, (set, frozenset))                 else tuple(id(v) for v in items)
        elif isinstance(value, types.FunctionType) and value.__module__ == module.__name__:
            # containers held in the closure of a module-level function (for
            # example the authority epoch's subscriber registry): items by identity
            for cell_name, cell in zip(value.__code__.co_freevars, value.__closure__ or ()):
                try:
                    contents = cell.cell_contents
                except ValueError:
                    continue
                if isinstance(contents, dict):
                    items = list(contents.items())
                    keep.append(items)
                    state[("closure", key, cell_name)] = tuple((id(k), id(v)) for k, v in items)
                elif isinstance(contents, (list, set)):
                    items = list(contents)
                    keep.append(items)
                    state[("closure", key, cell_name)] = tuple(id(v) for v in items)
        elif not isinstance(value, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType)):
            try:
                own = object.__getattribute__(value, "__dict__")
            except Exception:  # noqa: BLE001
                own = None
            if type(own) is dict:
                items = list(own.items())
                keep.append(items)
                state[("attributes", key)] = tuple((k, id(v)) for k, v in items)
    return state, keep


def write_audit(extra=None):
    """In one eager process: each audited module's state right after its own
    import, against its state after the whole eager import (and the other
    audited modules).  Any difference is a value another module installed,
    rebound or registered into it."""

    import importlib.machinery

    snapshots = {}
    held = []

    class Snapshotter:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if not name.startswith("anyfesolver."):
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path, target)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return spec
            run = spec.loader.exec_module

            def exec_module(module, run=run):
                run(module)
                state, keep = _identities(module)
                snapshots[module.__name__] = state
                held.append(keep)  # keeps every snapshotted object alive: ids stay unique

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, Snapshotter())
    import anyfesolver
    from anyfesolver._light_import import LIGHT_MODULES

    assert anyfesolver._LIGHT_IMPORT is False
    for name in sorted(LIGHT_MODULES):
        importlib.import_module(name)
    changes = {}
    targets = set(LIGHT_MODULES - {"anyfesolver"})
    if extra:
        importlib.import_module(extra)
        targets.add(extra)
    for name in sorted(targets):
        before = snapshots.get(name)
        if before is None:
            changes[name] = ["not snapshotted"]
            continue
        after, keep = _identities(sys.modules[name])
        held.append(keep)
        differing = sorted(repr(key) for key in set(before) | set(after) if before.get(key) != after.get(key))
        if differing:
            changes[name] = differing
    return changes


def _loaded():
    return sorted(m for m in sys.modules if m == "anyfesolver" or m.startswith("anyfesolver."))


def main(mode, path, argument=None):
    if mode == "eager":
        import anyfesolver
        from anyfesolver._light_import import LIGHT_MODULES

        assert anyfesolver._LIGHT_IMPORT is False
        missing = sorted(m for m in LIGHT_MODULES if m not in sys.modules)
        for name in missing:  # modules the eager import does not load itself
            importlib.import_module(name)
        result = {"fingerprints": fingerprint(sorted(LIGHT_MODULES)), "not_loaded_by_eager": missing}
    elif mode == "single":
        import anyfesolver

        assert anyfesolver._LIGHT_IMPORT is True
        importlib.import_module(argument)
        result = {"fingerprints": fingerprint([argument]), "loaded": _loaded()}
    elif mode in ("light", "light-reversed"):
        import anyfesolver
        from anyfesolver._light_import import LIGHT_MODULES

        assert anyfesolver._LIGHT_IMPORT is True
        for name in sorted(LIGHT_MODULES, reverse=(mode == "light-reversed")):
            importlib.import_module(name)
        result = {"fingerprints": fingerprint(sorted(LIGHT_MODULES)), "loaded": _loaded()}
    elif mode == "refusals":
        import anyfesolver
        from anyfesolver._light_import import LIGHT_MODULES, LightImportRefusal
        from anyfesolver._light_names import NAMES

        outcomes = {}
        for name in package_modules():
            if name in LIGHT_MODULES:
                continue
            try:
                importlib.import_module(name)
                outcomes[name] = "loaded"
            except LightImportRefusal as exc:
                # a module inside a refused package is refused at its package
                expected = {name} | {name.rsplit(".", k)[0] for k in range(1, name.count("."))}
                outcomes[name] = "refused" if exc.name in expected else f"refused-other:{exc.name}"
            except Exception as exc:  # noqa: BLE001
                outcomes[name] = f"error:{type(exc).__name__}"
        roots = {}
        for name in sorted(NAMES):
            try:
                getattr(anyfesolver, name)
                roots[name] = "resolved"
            except LightImportRefusal:
                roots[name] = "refused"
            except Exception as exc:  # noqa: BLE001
                roots[name] = f"error:{type(exc).__name__}"
        result = {"modules": outcomes, "roots": roots, "loaded": _loaded()}
    elif mode == "default":
        import anyfesolver
        from anyfesolver._light_import import _LightImportFinder
        from anyfesolver._light_names import ALL, NAMES

        lazy = {name for name, (module, _a) in NAMES.items() if module in ("general_contact", "stiffened_shell")}
        namespace = vars(anyfesolver)
        unbound, different = [], []
        for name, (module, attribute) in sorted(NAMES.items()):
            if name in lazy:
                continue
            if name not in namespace:
                unbound.append(name)
                continue
            source = importlib.import_module("anyfesolver." + module)
            if namespace[name] is not (source if attribute is None else getattr(source, attribute)):
                different.append(name)
        result = {
            "light": anyfesolver._LIGHT_IMPORT,
            "finder": any(type(f) is _LightImportFinder for f in sys.meta_path),
            "getattr_module": anyfesolver.__getattr__.__module__,
            "all_matches": list(anyfesolver.__all__) == list(ALL),
            "lazy_unbound": sorted(name for name in lazy if name in namespace),
            "unbound": unbound,
            "different": different,
            "modules": len([m for m in sys.modules if m.startswith("anyfesolver.")]),
        }
    elif mode == "q4predict":
        # the batched Q4 formation predictor imports an unlisted module inside
        # ``except Exception`` (Codex r3 of 2026-12-01): in a light process the
        # refusal must surface, not turn into "no batch expected"
        import anyfesolver
        from anyfesolver.e4_pl_element import _Q4_PLANAR_BATCH_FORM_MIN_ROWS, QualifiedE4PLShellElement
        from anyfesolver.elements import create_shell_element
        from anyfesolver.fe_core import FEMesh

        mesh = FEMesh()
        elements = []
        for index in range(2 * _Q4_PLANAR_BATCH_FORM_MIN_ROWS):
            base = 4 * index
            skew = 0.01 * index
            corners = [(0.0, 0.0), (1.0 + skew, 0.0), (1.0 + 2 * skew, 0.8), (skew, 0.8 + skew)]
            for offset, (x, y) in enumerate(corners, start=1):
                mesh.add_node(base + offset, x + 3.0 * index, y, 0.0)
            elements.append(create_shell_element(index + 1, [base + 1, base + 2, base + 3, base + 4], "steel",
                                                 thickness=0.01, formulation="e4-pl"))
        assert type(elements[0]) is QualifiedE4PLShellElement
        try:
            outcome = repr(QualifiedE4PLShellElement._qualified_planar_batch_formation_expected(elements, mesh))
        except BaseException as exc:  # noqa: BLE001 - LightImportRefusal is a BaseException
            outcome = type(exc).__name__
        result = {"light": anyfesolver._LIGHT_IMPORT, "outcome": outcome}
    elif mode == "registry":
        import anyfesolver
        from anyfesolver._light_import import LIGHT_MODULES

        for name in sorted(LIGHT_MODULES):
            importlib.import_module(name)
        result = {"light": anyfesolver._LIGHT_IMPORT, "registry": authority_registry()}
    elif mode == "writes":
        result = {"changes": write_audit(argument)}
    elif mode == "control":
        # the fingerprint sees import-time installs and replaced guards
        import anyfesolver  # noqa: F401
        from anyfesolver import e4_pl_element, prepared_static

        method = vars(e4_pl_element.QualifiedE4PLShellElement)["compute_stresses"]
        inner = None
        for cell in method.__closure__ or ():
            if isinstance(cell.cell_contents, types.FunctionType):
                inner = cell.cell_contents
                break
        result = {
            "guard": fp(prepared_static._RESPONSE_EXECUTION_GUARD),
            "method": fp(method),
            "inner": fp(inner) if inner is not None else None,
        }
    elif mode == "reload":
        import os

        import anyfesolver

        first = anyfesolver._LIGHT_IMPORT
        if first:
            os.environ.pop("ANYFESOLVER_LIGHT_IMPORT", None)
        else:
            os.environ["ANYFESOLVER_LIGHT_IMPORT"] = "axes-child-v1"
        importlib.reload(anyfesolver)
        outcome = "ok"
        try:
            importlib.import_module("anyfesolver.prepared_static")
        except BaseException as exc:  # noqa: BLE001 - LightImportRefusal is a BaseException
            outcome = type(exc).__name__
        result = {"first": first, "after": anyfesolver._LIGHT_IMPORT, "prepared_static": outcome}
    else:
        raise SystemExit(f"unknown mode {mode}")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)

"""Subprocess helper of test_light_import.py: python _light_import_probe.py <mode> <out.json>

mode ``eager``: ``import anyfesolver`` (the default), then fingerprint every
module in ``LIGHT_MODULES``.  mode ``light`` / ``light-reversed``: the caller set
the opt-in environment value; import exactly ``LIGHT_MODULES`` (sorted or
reversed order) and fingerprint them.  Mode ``refusals``: in a light process,
try every package module outside ``LIGHT_MODULES`` and every root name.

A fingerprint records each module global (functions and classes by defining
module and qualname, classes with their namespace, containers and mappings
with their items, arrays by bytes), so a value another module installs,
rebinds or registers at import time shows up as a difference.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import pkgutil
import sys
import types

import numpy as np

SKIP = {"__builtins__", "__loader__", "__spec__", "__cached__", "__file__", "__path__", "__doc__"}


#: ints at least this large are object addresses (``id()`` values recorded in
#: authority snapshots); they differ between any two processes
ADDRESS_FLOOR = 2**36


def _scalar(value):
    if type(value) is int and abs(value) >= ADDRESS_FLOOR:
        return ["int", "<address-sized>"]
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return [type(value).__name__, repr(value)]
    return None


def fp(value, depth=3):
    scalar = _scalar(value)
    if scalar is not None:
        return scalar
    if isinstance(value, types.ModuleType):
        return ["module", value.__name__]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return ["ndarray-object", list(value.shape)]
        return ["ndarray", str(value.dtype), list(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]
    if isinstance(value, np.generic):
        return ["npscalar", str(value.dtype), repr(value.item())]
    if isinstance(value, type):
        entry = ["class", getattr(value, "__module__", "?"), getattr(value, "__qualname__", "?")]
        if depth > 0:
            names = {}
            for key, item in type.__dict__["__dict__"].__get__(value).items():
                if key in ("__dict__", "__weakref__", "__doc__", "_abc_impl"):
                    continue
                names[key] = fp(item, depth - 1)
            entry.append(sorted(names.items()))
        return entry
    if isinstance(value, (types.FunctionType, types.BuiltinFunctionType, types.MethodType)) or hasattr(value, "__wrapped__"):
        return ["callable", getattr(value, "__module__", "?"), getattr(value, "__qualname__", repr(type(value)))]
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
    if callable(value) and hasattr(value, "__qualname__"):
        return ["callable", getattr(value, "__module__", "?"), value.__qualname__]
    kind = type(value)
    return ["object", kind.__module__, kind.__qualname__]


def fingerprint(names):
    out = {}
    for name in names:
        module = sys.modules[name]
        out[name] = {
            key: fp(value)
            for key, value in sorted(vars(module).items())
            if key not in SKIP
        }
    return out


def main(mode, path):
    if mode == "eager":
        import anyfesolver
        from anyfesolver._light_import import LIGHT_MODULES

        assert anyfesolver._LIGHT_IMPORT is False
        missing = sorted(m for m in LIGHT_MODULES if m not in sys.modules)
        for name in missing:  # modules the eager import does not load itself
            importlib.import_module(name)
        result = {"fingerprints": fingerprint(sorted(LIGHT_MODULES)), "not_loaded_by_eager": missing}
    elif mode in ("light", "light-reversed"):
        import anyfesolver
        from anyfesolver._light_import import LIGHT_MODULES

        assert anyfesolver._LIGHT_IMPORT is True
        order = sorted(LIGHT_MODULES, reverse=(mode == "light-reversed"))
        for name in order:
            importlib.import_module(name)
        loaded = sorted(m for m in sys.modules if m == "anyfesolver" or m.startswith("anyfesolver."))
        result = {"fingerprints": fingerprint(sorted(LIGHT_MODULES)), "loaded": loaded}
    elif mode == "refusals":
        import anyfesolver
        from anyfesolver._light_import import LIGHT_MODULES, LightImportRefusal
        from anyfesolver._light_names import NAMES

        outcomes = {}
        for info in pkgutil.walk_packages(anyfesolver.__path__, "anyfesolver.", onerror=lambda _n: None):
            if info.name in LIGHT_MODULES:
                continue
            try:
                importlib.import_module(info.name)
                outcomes[info.name] = "loaded"
            except LightImportRefusal as exc:
                outcomes[info.name] = "refused" if exc.name == info.name else f"refused-other:{exc.name}"
            except Exception as exc:  # noqa: BLE001
                outcomes[info.name] = f"error:{type(exc).__name__}"
        roots = {}
        for name, (module, _attribute) in sorted(NAMES.items()):
            try:
                getattr(anyfesolver, name)
                roots[name] = "resolved"
            except LightImportRefusal:
                roots[name] = "refused"
            except Exception as exc:  # noqa: BLE001
                roots[name] = f"error:{type(exc).__name__}"
        loaded = sorted(m for m in sys.modules if m == "anyfesolver" or m.startswith("anyfesolver."))
        result = {"modules": outcomes, "roots": roots, "loaded": loaded}
    elif mode == "default":
        # whatever the environment says: report how the package was imported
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
    elif mode == "control":
        # the fingerprint sees import-time installs: eager values of the known couplings
        import anyfesolver  # noqa: F401
        from anyfesolver import prepared_static

        result = {"guard": fp(prepared_static._RESPONSE_EXECUTION_GUARD)}
    else:
        raise SystemExit(f"unknown mode {mode}")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

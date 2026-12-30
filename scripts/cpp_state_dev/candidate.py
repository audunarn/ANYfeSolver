"""Development-only scoped injection of the native canonical tree kernel.

``NativeStateWalk`` rebinds ``canonical_json_bytes`` in
``anyfesolver.e4_pl_s3_state`` and ``anyfesolver.e4_pl_s3_v2d_state`` for the
duration of a ``with`` block, so the real callers (``canonical_sha256``,
``seal_committed_s3_state``, ``seal_v2d_state`` ...) reach the kernel.  Nothing
in the package imports this file and nothing is published.

Per call the wrapper asks ``_state_walk.canonical_tree`` for an owned tree.
On a tree it runs the identical ``json.dumps`` encoder and UTF-8 + LF framing.
On ``NotImplemented`` (anything the kernel does not fully own) it calls the
module's original ``canonical_json_bytes`` unchanged, i.e. one complete Python
traversal with the original recursive ``_canonical_value`` errors and paths.
Kernel exceptions propagate; they are never swallowed into the fallback.

Scope rules: one active scope per process, entered from a single-threaded
process (``threading.active_count() == 1``); calls from any other thread use
the original function.  Free-threaded CPython is refused (config var or GIL
disabled).  No results are cached.  Originals are restored in ``__exit__`` on
every path; each entry has its own liveness token, so a wrapper saved inside
the scope calls the original after exit, even if the manager is re-entered.

Usage (the extension directory must be on ``PYTHONPATH``)::

    with NativeStateWalk() as scope:
        digest = s3_state.canonical_sha256(state)
    print(scope.counters)
"""

from __future__ import annotations

import functools
import importlib
import json
import sys
import sysconfig
import threading
from typing import Any

_ATTR = "canonical_json_bytes"
_MISSING = object()

TARGET_MODULES = (
    "anyfesolver.e4_pl_s3_state",
    "anyfesolver.e4_pl_s3_v2d_state",
)

_ACTIVE: "NativeStateWalk | None" = None


class NativeStateWalk:
    """Context manager injecting the native kernel; see the module docstring."""

    def __init__(self) -> None:
        self.counters: dict[str, dict[str, int]] = {
            name: {"native": 0, "fallback": 0, "foreign_thread": 0}
            for name in TARGET_MODULES
        }
        self._installed: list[tuple[Any, Any, Any]] = []
        self._owner = 0
        self._kernel: Any = None
        self._live: list[bool] = [False]

    def _wrap(self, name: str, original: Any) -> Any:
        counts = self.counters[name]
        kernel = self._kernel
        owner = self._owner
        live = self._live

        @functools.wraps(original)
        def canonical_json_bytes(value: Any) -> bytes:
            if not live[0]:
                return original(value)  # outlived its scope entry
            if threading.get_ident() != owner:
                counts["foreign_thread"] += 1
                return original(value)
            tree = kernel.canonical_tree(value)
            if tree is NotImplemented:
                counts["fallback"] += 1
                return original(value)
            counts["native"] += 1
            text = json.dumps(
                tree,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            return (text + "\n").encode("utf-8")

        return canonical_json_bytes

    def __enter__(self) -> "NativeStateWalk":
        global _ACTIVE
        if _ACTIVE is not None:
            raise RuntimeError("NativeStateWalk scope is already active")
        if sysconfig.get_config_var("Py_GIL_DISABLED") or not sys._is_gil_enabled():
            raise RuntimeError("NativeStateWalk requires a GIL CPython build")
        if threading.active_count() != 1:
            raise RuntimeError("NativeStateWalk needs a single-threaded process")
        self._kernel = importlib.import_module("_state_walk")
        self._owner = threading.get_ident()
        modules = [importlib.import_module(name) for name in TARGET_MODULES]
        live = [True]  # per-entry token: wrappers made now die with this entry
        self._live = live
        installed: list[tuple[Any, Any, Any]] = []
        try:
            for module in modules:
                original = module.canonical_json_bytes
                wrapper = self._wrap(module.__name__, original)
                module.canonical_json_bytes = wrapper
                installed.append((module, original, wrapper))
        except BaseException:
            live[0] = False
            for module, original, _ in reversed(installed):
                module.canonical_json_bytes = original
            raise
        self._installed = installed
        _ACTIVE = self
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        global _ACTIVE
        self._live[0] = False  # first: saved wrappers now always use the original
        installed, self._installed = self._installed, []
        tampered: list[str] = []
        failures: list[Exception] = []
        try:
            for module, original, wrapper in reversed(installed):
                try:
                    if vars(module).get(_ATTR, _MISSING) is not wrapper:
                        tampered.append(module.__name__)
                except Exception:
                    tampered.append(module.__name__)
                try:  # one module failing must not skip the other's restore
                    setattr(module, _ATTR, original)
                except Exception as error:
                    failures.append(error)
        finally:
            _ACTIVE = None
        if exc_type is None:  # never mask a body exception
            if failures:
                raise failures[0]
            if tampered:
                raise RuntimeError(
                    f"canonical_json_bytes was rebound inside the scope: {tampered}"
                )

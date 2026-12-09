"""Test-only import alias for the solver's former name.

The 0.5 rename moved ``anysolver`` to ``anyfesolver``.  The recorded
reference cases under ``docs/reference_cases`` keep their original bytes (their
digests are pinned by tests), so they still import ``anysolver``.  This finder
makes those imports resolve to the *same module objects* as the current names:
nothing is loaded twice, and ``isinstance`` and module state stay shared.

It is installed by ``tests/conftest.py`` in the pytest process, and in Python
children started by a test through ``tests/_legacy_child_site/sitecustomize.py``
(put on ``PYTHONPATH`` by the conftest).  Nothing is added to the shipped package.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

FORMER_NAME = "anysolver"
CURRENT_NAME = "anyfesolver"


class FormerSolverNameFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``anysolver[.x]`` to the module object of ``anyfesolver[.x]``."""

    def find_spec(self, fullname, path=None, target=None):
        head, dot, tail = fullname.partition(".")
        if head != FORMER_NAME:
            return None
        try:
            found = importlib.util.find_spec(CURRENT_NAME + dot + tail)
        except ModuleNotFoundError:
            return None
        if found is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            self,
            is_package=found.submodule_search_locations is not None,
        )

    def exec_module(self, module):
        # ``module`` is an empty placeholder.  Replacing its ``sys.modules``
        # entry hands the importer the current module without ever writing to
        # that module (returning it from ``create_module`` would overwrite its
        # ``__spec__``).
        name = module.__spec__.name
        sys.modules[name] = importlib.import_module(
            CURRENT_NAME + name[len(FORMER_NAME):])


def _refuse_loaded_former_modules():
    """Refuse to run if a real former distribution is already imported."""
    foreign = sorted(
        name for name, module in list(sys.modules.items())
        if (name == FORMER_NAME or name.startswith(FORMER_NAME + "."))
        and module is not sys.modules.get(CURRENT_NAME + name[len(FORMER_NAME):])
    )
    if foreign:
        raise RuntimeError(
            f"a separate {FORMER_NAME!r} package is already imported "
            f"({', '.join(foreign[:3])}); the tests would not exercise "
            f"{CURRENT_NAME!r}")


def install():
    """Install the finder once, ahead of any installed former distribution."""
    _refuse_loaded_former_modules()
    if not any(type(item).__name__ == FormerSolverNameFinder.__name__
               for item in sys.meta_path):
        sys.meta_path.insert(0, FormerSolverNameFinder())

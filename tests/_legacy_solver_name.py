"""Test-only import alias for the solver's former name.

The 0.5 rename moved ``anysolver`` to ``anyfesolver``.  The recorded
reference cases under ``docs/reference_cases`` keep their original bytes (their
digests are pinned by tests), so they still import ``anysolver``.  This finder
makes those imports resolve to the *same module objects* as the current names:
nothing is loaded twice, and ``isinstance`` and module state stay shared.

It is installed by ``tests/conftest.py`` for the pytest process only.  Nothing
is added to the shipped package, and subprocesses started by a test do not see
it.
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

    def __init__(self):
        self._original_specs = {}

    def find_spec(self, fullname, path=None, target=None):
        head, dot, tail = fullname.partition(".")
        if head != FORMER_NAME:
            return None
        current = CURRENT_NAME + dot + tail
        try:
            found = importlib.util.find_spec(current)
        except ModuleNotFoundError:
            return None
        if found is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            self,
            is_package=found.submodule_search_locations is not None,
        )

    def create_module(self, spec):
        module = importlib.import_module(CURRENT_NAME + spec.name[len(FORMER_NAME):])
        self._original_specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        # The import system has just replaced ``__spec__`` with the alias spec;
        # put the real one back so the current-name module is left unchanged.
        module.__spec__ = self._original_specs.pop(module.__spec__.name)


def install():
    """Install the finder once, ahead of any installed former distribution."""
    if not any(isinstance(item, FormerSolverNameFinder) for item in sys.meta_path):
        sys.meta_path.insert(0, FormerSolverNameFinder())

"""Start-up hook that gives test child processes the former solver name.

``tests/conftest.py`` puts this directory on ``PYTHONPATH`` for the pytest
process, so every Python child a test starts runs this module first and gets
the same test-only alias as the pytest process (see ``_legacy_solver_name``).
It is never on the path of a shipped package or of a user's interpreter.

Contract (owner decision, 2026-12-09): a start-up hook chained from here (a
user's own ``sitecustomize``) must not import the solver or re-point its
import path; a hook that does so is outside what these tests cover.
"""

import importlib.util
import pathlib

_path = pathlib.Path(__file__).resolve().parents[1] / "_legacy_solver_name.py"
_spec = importlib.util.spec_from_file_location("_legacy_solver_name", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_module.install()

# Chain to the start-up hook this one shadows (a venv, a DLL-directory setup):
# the next ``sitecustomize`` on ``sys.path`` after this directory, imported
# like any module so it may be a file, a package or inside a ZIP.
import importlib.machinery as _machinery
import sys as _sys

_here = pathlib.Path(__file__).resolve().parent


def _same(entry):
    try:
        return pathlib.Path(entry or ".").resolve() == _here
    except OSError:
        return False


_index = next((i for i, entry in enumerate(_sys.path) if _same(entry)), None)
if _index is not None:
    _next = _machinery.PathFinder.find_spec("sitecustomize", _sys.path[_index + 1:])
    if _next is not None:
        _chained = importlib.util.module_from_spec(_next)
        _sys.modules["sitecustomize"] = _chained
        _next.loader.exec_module(_chained)

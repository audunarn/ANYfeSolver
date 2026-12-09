"""Start-up hook that gives test child processes the former solver name.

``tests/conftest.py`` puts this directory on ``PYTHONPATH`` for the pytest
process, so every Python child a test starts runs this module first and gets
the same test-only alias as the pytest process (see ``_legacy_solver_name``).
It is never on the path of a shipped package or of a user's interpreter.
"""

import importlib.util
import pathlib

_path = pathlib.Path(__file__).resolve().parents[1] / "_legacy_solver_name.py"
_spec = importlib.util.spec_from_file_location("_legacy_solver_name", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_module.install()

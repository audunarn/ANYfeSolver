"""The former-name alias used by the recorded reference cases (see conftest)."""

import importlib
from pathlib import Path
import subprocess
import sys
import types

import pytest


@pytest.mark.parametrize("tail", ["", ".control", "._ge_beam3_p5_seeded.core"])
def test_former_name_is_the_current_module_object(tail):
    current = importlib.import_module("anyfesolver" + tail)
    spec = current.__spec__
    former = importlib.import_module("anysolver" + tail)
    assert former is current
    assert sys.modules["anysolver" + tail] is current
    # The alias must leave the current-name module as it was.
    assert current.__spec__ is spec
    assert current.__name__ == "anyfesolver" + tail


def test_first_alias_import_never_writes_the_current_module():
    current = importlib.import_module("anyfesolver.control")
    sys.modules.pop("anysolver.control", None)
    before = dict(vars(current))
    assert importlib.import_module("anysolver.control") is current
    assert vars(current).keys() == before.keys()
    assert all(vars(current)[key] is value for key, value in before.items())


def test_a_separately_imported_former_package_is_refused(monkeypatch):
    import _legacy_solver_name

    importlib.import_module("anysolver")
    monkeypatch.setitem(sys.modules, "anysolver", types.ModuleType("anysolver"))
    with pytest.raises(RuntimeError, match="already imported"):
        _legacy_solver_name.install()


def test_from_import_shares_classes():
    from anyfesolver.control import CancellationToken as current
    from anysolver.control import CancellationToken as former

    assert former is current


def test_unknown_former_submodule_is_still_refused():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("anysolver._no_such_module")


def test_examples_are_importable_but_searched_last():
    examples = str(Path(__file__).resolve().parents[1] / "examples")
    assert examples in sys.path
    assert sys.path.index(examples) > sys.path.index(str(Path(examples).parent))


def test_child_process_resolves_the_former_name_to_the_same_modules():
    code = ("import anysolver.fe_core as a, anyfesolver.fe_core as b; "
            "import sys; sys.exit(0 if a is b else 3)")
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True,
                          text=True, timeout=120, cwd=Path(__file__).resolve().parents[1])
    assert done.returncode == 0, done.stderr

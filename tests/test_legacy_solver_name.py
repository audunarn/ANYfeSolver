"""The former-name alias used by the recorded reference cases (see conftest)."""

import importlib
from pathlib import Path
import sys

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

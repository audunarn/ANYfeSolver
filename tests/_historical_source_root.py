"""A repository view under the solver's former name, for pinned source bindings.

Some recorded reference cases bind solver source files by path
(``src/anysolver/...``) and by the SHA-256 of the bytes those files had before
the 0.5 rename.  The rename changed only the package name in those files, so the
pinned bytes are exactly the current bytes with ``anyfesolver`` read as
``anysolver``.  ``build`` makes that view in a temporary directory; the pinned
digests and the reference-case scripts are left untouched.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

REPOSITORY = Path(__file__).resolve().parents[1]
PACKAGES = ("_ge_beam3_p5", "_ge_beam3_p5_coordinates")
CURRENT, FORMER = "anyfesolver", "anysolver"


def build(destination: Path) -> Path:
    """Return a root whose ``src/anysolver/<package>`` holds the pinned bytes."""
    cases = destination / "docs" / "reference_cases"
    cases.mkdir(parents=True)
    for item in (REPOSITORY / "docs" / "reference_cases").glob("ge_beam3_curved_p5_*"):
        shutil.copyfile(item, cases / item.name)
    for package in PACKAGES:
        target = destination / "src" / FORMER / package
        target.mkdir(parents=True)
        for item in (REPOSITORY / "src" / CURRENT / package).glob("*.py"):
            text = item.read_text(encoding="utf-8")
            if FORMER in text:
                # The view reads CURRENT as FORMER; a stale former name in the
                # shipped source would hash identically yet fail without the alias.
                raise AssertionError(f"stale former solver name in {item}")
            text = text.replace(CURRENT, FORMER)
            (target / item.name).write_bytes(text.encode("utf-8"))
    return destination


def _in_repository(function):
    def run(*args, **kwargs):
        kwargs["cwd"] = REPOSITORY      # git history lives in the real repository
        return function(*args, **kwargs)
    return run


def use(monkeypatch, module, destination: Path) -> None:
    """Point a reference-case script at the former-name view."""
    monkeypatch.setattr(module, "ROOT", build(destination))
    if hasattr(module, "subprocess"):
        monkeypatch.setattr(module, "subprocess", SimpleNamespace(
            run=_in_repository(subprocess.run),
            check_output=_in_repository(subprocess.check_output)))

"""The public documentation matches the source: API page, links, index and README examples."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

#: Families of records in docs/ that the guide describes by name pattern.
RECORD_FAMILIES = re.compile(r"(E3_|E4_(?!PL_MIGRATION)|S4_|GE_BEAM3_(G|Q4_|B2_|DELIVERY|LEGACY|QUALIFICATION)|GENERAL_CONTACT_(?!CAPABILITIES|STATIC_CANDIDATE))")

#: Largest von Mises stress of the README plate on its 8 by 4 mesh (52.7 MPa on 32 by 16).
PLATE_STRESS_MPA = 48.230716

LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _read(path: Path, errors: str = "strict") -> str:
    return path.read_text(encoding="utf-8", errors=errors)


def _without_code(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"^ {8}.*$", "", text, flags=re.MULTILINE)  # indented formulas
    return re.sub(r"`[^`\n]*\]\([^`\n]*`", "", text)


def _anchors(text: str) -> set[str]:
    """GitHub's anchor of every heading."""

    result = set()
    for heading in re.findall(r"^#{1,6}\s+(.*?)\s*$", _without_code(text), flags=re.MULTILINE):
        heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).replace("`", "")
        result.add(re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-"))
    return result


def _links(path: Path, errors: str = "strict"):
    for target in LINK.findall(_without_code(_read(path, errors))):
        if not re.match(r"[a-z]+:", target):
            file, _, anchor = target.partition("#")
            yield target, (path.parent / file).resolve() if file else path, anchor


def _guides() -> list[Path]:
    """The pages a user reads: the entry pages and every page they link to.

    Records (docs/history, docs/agent_plans, dated evidence) describe the code at
    their own date and are left out.
    """

    entry = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        ROOT / "MIGRATION.md",
        ROOT / "examples" / "README.md",
        ROOT / "packages" / "results" / "README.md",
        DOCS / "README.md",
        DOCS / "API.md",
        DOCS / "STATUS.md",
        DOCS / "history" / "README.md",
    ]
    linked = {
        file
        for page in (DOCS / "README.md", DOCS / "API.md")
        for _target, file, _anchor in _links(page)
        if file.suffix == ".md" and file.is_file()
    }
    return entry + sorted(linked - set(entry))


GUIDES = _guides()


def test_api_reference_is_current():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "generate_api_reference.py"), "--check"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("path", GUIDES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_in_guides_resolve(path):
    broken = []
    for target, file, anchor in _links(path):
        if not file.exists():
            broken.append(target)
        elif anchor and file.suffix == ".md" and anchor not in _anchors(_read(file)):
            broken.append(target)
    assert not broken, broken


def test_every_guide_is_linked_from_the_documentation_guide():
    linked = {file for _target, file, _anchor in _links(DOCS / "README.md")}
    missing = [
        path.name
        for path in sorted(DOCS.glob("*.md"))
        if path.name != "README.md" and not RECORD_FAMILIES.match(path.name) and path.resolve() not in linked
    ]
    assert not missing, missing


def test_no_link_points_at_the_former_place_of_a_moved_record():
    """Records moved from ``docs/`` or the root to ``docs/history`` keep their names.

    Old records also write links relative to the repository root, so a missing
    target is tried from there too.
    """

    former = {folder / path.name: path for path in (DOCS / "history").glob("*/*.md") for folder in (ROOT, DOCS)}
    stale = [
        f"{page.relative_to(ROOT).as_posix()}: {target}"
        for page in [*ROOT.glob("*.md"), *DOCS.rglob("*.md")]
        for target, file, _anchor in _links(page, errors="replace")  # some old records are not UTF-8
        if not file.exists() and (file in former or (ROOT / target.partition("#")[0]).resolve() in former)
    ]
    assert not stale, stale


#: The migration guide shows the former imports on purpose.
@pytest.mark.parametrize(
    "path", [p for p in GUIDES if p.name != "MIGRATION.md"], ids=lambda p: p.relative_to(ROOT).as_posix()
)
def test_guides_use_the_current_import_name(path):
    old = re.findall(r"^\s*(?:from|import) anysolver\w*.*$", _read(path), flags=re.MULTILINE)
    assert not old, old


def test_readme_element_table_matches_the_factory():
    import anyfesolver as fe

    def build(count, **options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            built = fe.create_shell_element(1, list(range(1, count + 1)), "steel", **options)
        return (type(built).__name__, len(built.gauss_points)) if count == 8 else type(built).__name__

    normal = {"reference_normal": (0.0, 0.0, 1.0)}
    assert build(4) == "QualifiedE4PLShellElement"
    assert build(3, **normal) == build(3, formulation="e4-pl-s3", **normal) == "NativeParityE4PLS3V2DShellElement"
    with pytest.raises(ValueError, match="reference_normal"):
        build(3)
    for name, element in {
        "e4-pl-s3-v2": "StrictFlatLinearE4PLS3V2ShellElement",
        "e4-pl-s3-v2b": "StrictFlatLinearE4PLS3V2BShellElement",
        "e4-pl-s3-v2c": "StrictFlatLinearE4PLS3V2CShellElement",
    }.items():
        assert build(3, formulation=name, **normal) == element
        with pytest.raises(TypeError, match="reference_normal"):
            build(3, formulation=name)
    former = fe.LegacyShellElement.__name__
    assert build(4, formulation="legacy") == former
    for name in ("legacy-s3", "legacy", "legacy-shell", "legacy-s4"):  # no reference_normal
        assert build(3, formulation=name) == former
    assert build(6) == former
    assert build(8) == (former, 9)  # full 3 by 3 integration
    assert build(8, reduced_integration=True) == (former, 4)  # Q8R


def test_readme_examples_run(tmp_path):
    blocks = PYTHON_BLOCK.findall(_read(ROOT / "README.md"))
    assert len(blocks) == 2
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry and Path(entry).is_dir())
    for number, block in enumerate(blocks):
        script = tmp_path / f"readme_{number}.py"
        script.write_text(block, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600
        )
        assert result.returncode == 0, result.stdout + result.stderr
        output = result.stdout
        numbers = [float(text) for text in re.findall(r"-?\d+\.\d*(?:e[-+]?\d+)?", output)]
        if number == 0:
            assert "tip deflection -1.273 mm" in output, output
            # Bending modes of a cantilever: (beta L)^2 / (2 pi L^2) * sqrt(E I / (rho A)).
            euler = 1.875104**2 / (2 * math.pi * 2.0**2) * math.sqrt(210e9 * 1e-5 / (7850.0 * 0.01))
            assert numbers[-2:] == pytest.approx([euler, euler], rel=0.05), output  # four elements
        else:
            assert "completed at load factor 1.0" in output, output
            assert numbers[0] == pytest.approx(PLATE_STRESS_MPA, rel=1e-6), output

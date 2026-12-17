"""The public documentation matches the source: API page, links, index and README examples."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

#: Pages a user reads.  Records (docs/history, agent_plans, the dated evidence
#: below docs/) are left out: they describe the code at their own date.
GUIDES = [
    ROOT / "README.md",
    ROOT / "AGENTS.md",
    ROOT / "MIGRATION.md",
    ROOT / "examples" / "README.md",
    ROOT / "packages" / "results" / "README.md",
    DOCS / "README.md",
    DOCS / "API.md",
    DOCS / "ARCHITECTURE.md",
    DOCS / "ARC_LENGTH.md",
    DOCS / "E4_PL_MIGRATION.md",
    DOCS / "INERTIA_RELIEF.md",
    DOCS / "KNOWN_FAILURES.md",
    DOCS / "QUALITY_CONTROL.md",
    DOCS / "RESULT_CAPSULE.md",
    DOCS / "STATUS.md",
    DOCS / "THEORY.md",
    DOCS / "history" / "README.md",
]

#: Families of records in docs/ that the guide describes by name pattern.
RECORD_FAMILIES = re.compile(r"(E3_|E4_(?!PL_MIGRATION)|S4_|GE_BEAM3_(G|Q4_|B2_|DELIVERY|LEGACY|QUALIFICATION)|GENERAL_CONTACT_)")

LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _without_code(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def _anchors(text: str) -> set[str]:
    """GitHub's anchor of every heading."""

    result = set()
    for heading in re.findall(r"^#{1,6}\s+(.*?)\s*$", _without_code(text), flags=re.MULTILINE):
        heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).replace("`", "")
        result.add(re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-"))
    return result


def _links(path: Path):
    for target in LINK.findall(_without_code(_read(path))):
        if not re.match(r"[a-z]+:", target):
            file, _, anchor = target.partition("#")
            yield target, (path.parent / file).resolve() if file else path, anchor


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


@pytest.mark.parametrize("path", GUIDES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_guides_use_the_current_import_name(path):
    if path.name == "MIGRATION.md":
        pytest.skip("the migration guide names the former package")
    old = re.findall(r"^\s*(?:from|import) anysolver\w*.*$", _read(path), flags=re.MULTILINE)
    assert not old, old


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
        if number == 0:
            assert "tip deflection -1.273 mm" in result.stdout, result.stdout
        else:
            assert "completed at load factor 1.0" in result.stdout, result.stdout

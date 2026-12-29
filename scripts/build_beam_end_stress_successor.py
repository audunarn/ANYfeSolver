#!/usr/bin/env python3
"""Deterministic builder for the beam end stress successor record.

SOURCE BINDING ONLY.  This record follows the beam extreme stress record in the
source-binding chain for ``src/anyfesolver/elements.py``; the beam shear stress record
follows it.  It binds the bytes that record rebuilds to the exact reverse line patch that
rebuilds the bytes the beam extreme stress record binds, so every earlier reader keeps running on authenticated bytes.

The change alters results: the 2- and 3-node beams report their bending stresses at
both ends too, and their von Mises and Hill equivalent stress are the worst of the two
ends and the middle.  The former stress components, displacements and stiffness are
bit-identical; the section forces along a 3-node beam no longer fail.  The record
grants no scientific acceptance.

Usage (repository root):
    python scripts/build_beam_end_stress_successor.py --write    # needs the base commit
        # writes only the record RECORD_SHA256 names; otherwise it prints the new hash
    python scripts/build_beam_end_stress_successor.py --check    # freshness, no Git
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "reference_cases" / "beam_end_stress_successor.json"
SCHEMA = "anyfesolver.beam-end-stress-successor-v1"
BASE_COMMIT = "be5835e2e311be5a44aa0558524058399829a00b"
# The reviewed record; change it only together with an independent review.
RECORD_SHA256 = "C90D120A874B13C2E174E504AA481276546069E5538BD0051572A67147BBEE16"
SYMBOLS = {
    "added": [
        "BeamElement._end_bending_moments",
        "QuadraticBeamElement._end_bending_moments",
        "QuadraticBeamElement._local_linear_stiffness",
    ],
    "changed": [
        "BeamElement",
        "BeamElement.compute_stresses",
        "BeamElement.recover_linear_section_forces",
        "QuadraticBeamElement",
        "QuadraticBeamElement.compute_stiffness_matrix",
    ],
    "removed": [],
}
BOUNDARY = {
    "beam_equivalent_stress_changed": True,
    "beam_stress_components_added": True,
    "beam_stress_components_changed": False,
    "displacements_or_stiffness_changed": False,
    "shell_results_changed": False,
}


def _extreme():
    spec = importlib.util.spec_from_file_location(
        "_beam_end_extreme_stress", ROOT / "scripts" / "build_beam_extreme_stress_successor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extreme = _extreme()
shear = extreme.shear
CARRIER, ident, canonical = shear.CARRIER, shear.ident, shear.canonical
PREDECESSOR = "docs/reference_cases/beam_extreme_stress_successor.json"
PREDECESSOR_SHA256 = extreme.RECORD_SHA256


def bound_identity() -> dict:
    """The identity of ``elements.py`` that the pinned beam extreme stress record binds."""

    return json.loads(shear._pinned(PREDECESSOR, PREDECESSOR_SHA256))["change"]["current_raw"]


def build(prior: bytes, live: bytes) -> dict:
    """The record that binds *live* to *prior*; raises unless the change is the declared one."""

    if ident(prior) != bound_identity():
        raise ValueError("the prior bytes are not the ones the beam extreme stress record binds")
    delta = shear.symbol_delta(prior, live)
    if delta != SYMBOLS:
        raise ValueError(f"symbol delta {delta} is not the declared {SYMBOLS}")
    current, previous = shear._lines(live), shear._lines(prior)
    matcher = difflib.SequenceMatcher(None, current, previous, autojunk=False)
    patch = [[a, b, previous[c:d]] for tag, a, b, c, d in matcher.get_opcodes() if tag != "equal"]
    if shear._rebuild(live, patch) != prior:
        raise ValueError("the reverse patch does not rebuild the prior bytes")
    return {
        "change": {
            "carrier": CARRIER,
            "current_raw": ident(live),
            "prior_raw": ident(prior),
            "regression_test": "tests/test_beam_end_stress.py",
            "reverse_line_patch": patch,
            "symbols": delta,
        },
        "predecessor": {"path": PREDECESSOR, **ident(shear._pinned(PREDECESSOR, PREDECESSOR_SHA256))},
        "result_boundary": BOUNDARY,
        "schema": SCHEMA,
    }


def _beam_shear():
    spec = importlib.util.spec_from_file_location(
        "_beam_end_beam_shear", ROOT / "scripts" / "build_beam_shear_stress_successor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def beam_end_prior(problems: list[str], relative: str, raw: bytes) -> bytes:
    """The bytes the beam extreme stress record binds as live for *relative*.

    That is *raw* itself for every file but ``elements.py``.  Any mismatch is a problem,
    never a silent fallback.  The working-tree bytes are first walked back through this
    record's own single successor (beam shear stress).
    """

    if relative != CARRIER:
        return raw
    known = len(problems)
    raw = _beam_shear().beam_shear_prior(problems, relative, raw)
    if len(problems) > known:
        return raw
    try:
        record_raw = OUTPUT.read_bytes()
        if ident(record_raw)["sha256"] != RECORD_SHA256:
            raise ValueError("the record is not the pinned one")
        change = json.loads(record_raw)["change"]
        if ident(raw) != change["current_raw"]:
            raise ValueError("the live bytes are not the recorded ones")
        prior = shear._rebuild(raw, change["reverse_line_patch"])
        if ident(prior) != bound_identity():
            raise ValueError("the reverse patch does not rebuild the bound bytes")
    except (OSError, ValueError) as exc:
        problems.append(f"beam end stress successor: {exc}")
        return raw
    return prior


def bound_bytes() -> bytes:
    """The earlier bytes from Git; only ``--write`` needs them."""

    return subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:{CARRIER}"], check=True, capture_output=True
    ).stdout


def main(argv: list[str]) -> int:
    live = (ROOT / CARRIER).read_bytes()
    problems: list[str] = []
    own = _beam_shear().beam_shear_prior(problems, CARRIER, live)
    if problems:
        print(f"PROBLEM: {problems[0]}", file=sys.stderr)
        return 1
    if argv == ["--write"]:
        data = canonical(build(bound_bytes(), own))
        if ident(data)["sha256"] != RECORD_SHA256:
            print(f"PROBLEM: not written; after an independent review pin {ident(data)['sha256']}", file=sys.stderr)
            return 1
        OUTPUT.write_bytes(data)
    elif argv != ["--check"]:
        print(__doc__, file=sys.stderr)
        return 2
    prior = beam_end_prior(problems, CARRIER, live)
    if not problems and canonical(build(prior, own)) != OUTPUT.read_bytes():
        problems.append("the record is not the one the live bytes generate")
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    print(f"record sha256 {ident(OUTPUT.read_bytes())['sha256']}" if OUTPUT.is_file() else "no record")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

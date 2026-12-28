#!/usr/bin/env python3
"""Deterministic builder for the shell shear recovery successor record.

SOURCE BINDING ONLY.  ``src/anyfesolver/elements.py`` is bound byte for byte by the
source-binding chain (2026-11-11 -> 2026-11-24 -> 2026-11-25 -> guard cadence
successor -> Q4 planar batch successor).  This record is the next link; the beam
extreme stress successor follows it.  It binds the bytes of that one file, walked back
through that successor, to the exact reverse line patch that
rebuilds the bytes the 2026-11-25 record binds, so every earlier reader keeps
running on authenticated bytes (``shear_recovery_prior``).

Unlike the earlier links this change alters results: the transverse shear, and with
it von Mises, that the 6- and 8-node shells report away from their stiffness shear
points.  Displacements, stiffness, membrane and bending stresses and every 3- and
4-node result are bit-identical.  The record grants no scientific acceptance.

Usage (repository root):
    python scripts/build_shell_shear_recovery_successor.py --write    # needs the base commit
        # writes only the record RECORD_SHA256 names; otherwise it prints the new hash
    python scripts/build_shell_shear_recovery_successor.py --check    # freshness, no Git
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "reference_cases" / "shell_shear_recovery_successor.json"
SCHEMA = "anyfesolver.shell-shear-recovery-successor-v1"
CARRIER = "src/anyfesolver/elements.py"  # -text: raw bytes are the same on every platform
BASE_COMMIT = "633294dd9cf223f1467a2d844f00ba5f6797d770"
PREDECESSOR = "docs/reference_cases/qualified_q4_planar_batch_successor.json"
PREDECESSOR_SHA256 = "271C932CC795D5BA3E90E1284E213E5BFA334525C2D671A007CA7C04B72D8082"
# The reviewed record.  Without this pin a record regenerated from edited bytes would
# authenticate them.  Change it only together with an independent review.
RECORD_SHA256 = "B70335605AFB2096D1C8D4190A056B6E52B7C795E303A9274FEB9E0895C4CA9F"
BINDING_DELTA = "docs/reference_cases/e4_pl_source_binding_20261125.json"
BINDING_DELTA_SHA256 = "CFBA512F71CF589FC8C2E31E7EE12FA7A58E90F6ADDBAA28EA7E52FD7B3B3032"
SYMBOLS = {
    "added": [
        "_NODES_6",
        "_NODES_8",
        "_jit_cross3",
        "_jit_stiffness_point_shear",
        "_jit_surface",
        "_stiffness_point_shear",
    ],
    "changed": [
        "ShellElement",
        "ShellElement._compute_generalized_section_results",
        "ShellElement.compute_stresses",
    ],
    "removed": [],
}
BOUNDARY = {
    "displacements_or_stiffness_changed": False,
    "membrane_or_bending_stress_changed": False,
    "qualified_q4_or_s3_results_changed": False,
    "six_and_eight_node_shear_and_von_mises_changed": True,
}


def ident(data: bytes) -> dict:
    return {
        "bytes": len(data),
        "git_blob": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest().upper(),
    }


def canonical(record: dict) -> bytes:
    return (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _pinned(relative: str, sha256: str) -> bytes:
    data = (ROOT / relative).read_bytes()
    if ident(data)["sha256"] != sha256:
        raise ValueError(f"{relative} is not the pinned record")
    return data


def bound_identity() -> dict:
    """The identity of ``elements.py`` that the pinned 2026-11-25 record binds."""

    return json.loads(_pinned(BINDING_DELTA, BINDING_DELTA_SHA256))["files"][CARRIER]["live_raw"]


def _lines(data: bytes) -> list[str]:
    return data.decode("utf-8").splitlines(keepends=True)


def _rebuild(live: bytes, patch: list) -> bytes:
    lines = _lines(live)
    for start, end, replacement in reversed(patch):
        lines[start:end] = replacement
    return "".join(lines).encode("utf-8")


def symbol_delta(prior: bytes, live: bytes) -> dict:
    spec = importlib.util.spec_from_file_location(
        "_shear_recovery_symbols", ROOT / "scripts" / "build_q4_source_binding_20261124.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    before, after = (
        module.module_symbol_hashes(data.replace(b"\r\n", b"\n").decode("utf-8")) for data in (prior, live)
    )
    delta = module.symbol_delta(before, after)
    return {key: sorted(delta[key]) for key in ("added", "changed", "removed")}


def build(prior: bytes, live: bytes) -> dict:
    """The record that binds *live* to *prior*; raises unless the change is the declared one."""

    if ident(prior) != bound_identity():
        raise ValueError("the prior bytes are not the ones the 2026-11-25 record binds")
    delta = symbol_delta(prior, live)
    if delta != SYMBOLS:
        raise ValueError(f"symbol delta {delta} is not the declared {SYMBOLS}")
    current, previous = _lines(live), _lines(prior)
    matcher = difflib.SequenceMatcher(None, current, previous, autojunk=False)
    patch = [[a, b, previous[c:d]] for tag, a, b, c, d in matcher.get_opcodes() if tag != "equal"]
    if _rebuild(live, patch) != prior:
        raise ValueError("the reverse patch does not rebuild the prior bytes")
    return {
        "change": {
            "carrier": CARRIER,
            "current_raw": ident(live),
            "prior_raw": ident(prior),
            "regression_test": "tests/test_shell8_shear_recovery.py",
            "reverse_line_patch": patch,
            "symbols": delta,
        },
        "predecessor": {"path": PREDECESSOR, **ident(_pinned(PREDECESSOR, PREDECESSOR_SHA256))},
        "result_boundary": BOUNDARY,
        "schema": SCHEMA,
    }


def _beam_extreme():
    spec = importlib.util.spec_from_file_location(
        "_shear_recovery_beam_extreme", ROOT / "scripts" / "build_beam_extreme_stress_successor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def shear_recovery_prior(problems: list[str], relative: str, raw: bytes) -> bytes:
    """The bytes the earlier chain binds as live for *relative*.

    That is *raw* itself for every file but ``elements.py``.  For ``elements.py`` the
    record must be the pinned one, *raw* the bytes it records, and the rebuilt bytes
    the ones the 2026-11-25 record binds; any mismatch is a problem, never a silent
    fallback.  The working-tree bytes are first walked back through this record's own
    single successor (beam extreme stress).  ``--check`` also regenerates the whole record from the live bytes.
    """

    if relative != CARRIER:
        return raw
    known = len(problems)
    raw = _beam_extreme().beam_extreme_prior(problems, relative, raw)
    if len(problems) > known:
        return raw
    try:
        record_raw = OUTPUT.read_bytes()
        if ident(record_raw)["sha256"] != RECORD_SHA256:
            raise ValueError("the record is not the pinned one")
        _pinned(PREDECESSOR, PREDECESSOR_SHA256)
        change = json.loads(record_raw)["change"]
        if ident(raw) != change["current_raw"]:
            raise ValueError("the live bytes are not the recorded ones")
        prior = _rebuild(raw, change["reverse_line_patch"])
        if ident(prior) != bound_identity():
            raise ValueError("the reverse patch does not rebuild the bound bytes")
    except (OSError, ValueError) as exc:
        problems.append(f"shell shear recovery successor: {exc}")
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
    own = _beam_extreme().beam_extreme_prior(problems, CARRIER, live)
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
    prior = shear_recovery_prior(problems, CARRIER, live)
    if not problems and canonical(build(prior, own)) != OUTPUT.read_bytes():
        problems.append("the record is not the one the live bytes generate")
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    print(f"record sha256 {ident(OUTPUT.read_bytes())['sha256']}" if OUTPUT.is_file() else "no record")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

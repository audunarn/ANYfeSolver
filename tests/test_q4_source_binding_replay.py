"""Repository-only replay of the 2026-11-11 Q4 source-binding record.

``--check`` must pass from repository files alone (no Git, no original
lineage directory or reports).  The successful ``--check-git`` replay against
the historical commits is exercised once, by
``test_original_q4_source_binding_builder_check_still_passes`` in
``tests/test_nonlinear_guard_cadence.py``; it is not repeated here.  Tampering,
conflicting flags and the strict original-evidence modes are refused.  CLI
dispatch is tested with focused stubs (no repeated expensive builds); all
output is isolated in ``tmp_path``.  The record, manifest and sources are never
modified by these tests.
"""

from __future__ import annotations

import copy
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_q4_source_binding_20261111.py"


@pytest.fixture()
def builder():
    spec = importlib.util.spec_from_file_location("_q4_source_binding_replay_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _no_git(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError(f"git or a subprocess was used: {args!r}")

    monkeypatch.setattr(subprocess, "run", refuse)


def test_portable_check_passes_without_git_and_reports_its_scope(builder, monkeypatch, capsys) -> None:
    before = builder.OUTPUT.read_bytes()
    _no_git(monkeypatch)
    assert builder.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "PORTABLE_REPLAY_VERIFIED" in out
    assert "NOT checked" in out
    assert builder.OUTPUT.read_bytes() == before


def _git_missing(monkeypatch) -> None:
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)


def test_check_git_fails_when_git_is_inaccessible(builder, monkeypatch, capsys) -> None:
    # The portable path without Git is proven by the test above (subprocess refused).
    _git_missing(monkeypatch)
    assert builder.main(["--check-git"]) == 1
    assert "REPLAY_FAILED" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    (
        ["--check", "--check-git"],
        ["--check", "--write"],
        ["--check-git", "--write"],
        ["--check-original", "--write"],
        ["--check", "--check-original"],
        ["--check-git", "--check-original"],
        ["--check-git", "--verify-evidence-files"],
        ["--check-git", "--lineage-dir", "x"],
        ["--check", "--check-git", "--lineage-dir", "x"],
    ),
)
def test_conflicting_flags_are_rejected(builder, flags) -> None:
    before = builder.OUTPUT.read_bytes()
    with pytest.raises(SystemExit) as raised:
        builder.main(flags)
    assert raised.value.code == 2
    assert builder.OUTPUT.read_bytes() == before


def test_missing_or_tampered_manifest_is_refused(builder, monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(builder, "SUCCESSOR_MANIFEST", tmp_path / "absent.json")
    assert builder.main(["--check"]) == 1
    assert "manifest missing" in capsys.readouterr().err
    tampered = tmp_path / "manifest.json"
    raw = (ROOT / "docs" / "reference_cases" / "e4_pl_source_binding_20261111_successor.json").read_bytes()
    tampered.write_bytes(raw.replace(b"false", b"falsy", 1))
    monkeypatch.setattr(builder, "SUCCESSOR_MANIFEST", tampered)
    assert builder.main(["--check"]) == 1
    assert "successor manifest" in capsys.readouterr().err


@pytest.mark.parametrize("mutate", (lambda raw: raw + b" ", lambda raw: raw[:-1], lambda raw: None))
def test_unauthenticated_output_is_refused_before_nodes_are_read(builder, monkeypatch, tmp_path, capsys, mutate) -> None:
    original = builder.OUTPUT.read_bytes()
    changed = mutate(original)
    copy_path = tmp_path / "binding.json"
    if changed is not None:
        copy_path.write_bytes(changed)
    monkeypatch.setattr(builder, "OUTPUT", copy_path)
    assert builder.main(["--check"]) == 1
    err = capsys.readouterr().err
    assert ("not authenticated" in err) or ("missing" in err)
    assert (copy_path.read_bytes() if changed is not None else None) == changed  # nothing was written
    assert (ROOT / "docs" / "reference_cases" / "e4_pl_source_binding_20261111.json").read_bytes() == original


def test_changed_live_source_is_refused(builder, monkeypatch, capsys) -> None:
    real = builder.read_live

    def changed(problems, relative, *args):
        data = real(problems, relative, *args)
        return data + b"# changed\n" if relative.endswith("e4_pl_s3_element.py") else data

    monkeypatch.setattr(builder, "read_live", changed)
    assert builder.main(["--check"]) == 1
    assert "PROBLEM" in capsys.readouterr().err


def _lineage_inputs(builder):
    record = builder.strict_json(builder.OUTPUT.read_bytes())
    reviewed = builder.strict_json((ROOT / builder.OCT19_AS_REVIEWED).read_bytes())
    current = builder.strict_json((ROOT / builder.OCT19_RECORD).read_bytes())
    lineage = record["historical_record_lineage"]
    return reviewed, current, {
        "anchor": lineage["anchor"], "anchor_blob": builder.OCT19_RECORD_BLOB,
        "original_reader_sha256": builder.OCT19_AS_REVIEWED_SHA256, "nodes": copy.deepcopy(lineage["nodes"]),
    }


def _replay(builder, reviewed, current, lineage) -> list:
    problems: list = []

    def expect(label, actual, expected) -> None:
        if actual != expected:
            problems.append(label)

    builder.replay_lineage(expect, problems, reviewed, current, lineage, "A" * 64, "B" * 64, check_git=False)
    return problems


@pytest.mark.parametrize("field", ("after", "before"))
def test_altered_first_transition_after_the_pin_is_rejected_and_chain_pin_differs(builder, field) -> None:
    reviewed, current, lineage = _lineage_inputs(builder)
    assert _replay(builder, reviewed, current, lineage) == []  # positive control
    assert builder._digest(lineage["nodes"]) == builder.LINEAGE_CHAIN_SHA256
    nodes = lineage["nodes"]
    pin_index = next(i for i, n in enumerate(nodes) if n["blob"] == builder.OCT19_AS_REVIEWED_BLOB)
    node = next(n for n in nodes[pin_index + 1:] if len(n["parents"]) == 1)  # first replayed transition
    parent = node["parents"][0]
    assert parent["blob"] == builder.OCT19_AS_REVIEWED_BLOB
    assert parent["changes"]
    next(iter(parent["changes"].values()))[field] = "0" * 64
    assert _replay(builder, reviewed, current, lineage)
    assert builder._digest(lineage["nodes"]) != builder.LINEAGE_CHAIN_SHA256


def test_line_ending_reconstruction(builder) -> None:
    problems: list = []
    data = b"a\nb\nc\nd"
    assert builder.apply_line_endings(problems, "x", data, "lf") == data
    assert builder.apply_line_endings(problems, "x", data, "crlf") == b"a\r\nb\r\nc\r\nd"
    assert builder.apply_line_endings(problems, "x", data, {"lf_lines": [2]}) == b"a\r\nb\nc\r\nd"
    assert problems == []
    for bad in ({"lf_lines": [4]}, {"lf_lines": [9]}, {"lf_lines": [2, 2]}, {"lf_lines": ["2"]}, {"other": []}, "mixed", None):
        failed: list = []
        builder.apply_line_endings(failed, "x", data, bad)
        assert failed, bad


KEEP = b"keep these bytes\n"


def _stub_original_build(builder, monkeypatch, tmp_path, calls=None, record=None, output=KEEP):
    """Isolated OUTPUT in tmp_path; ``build`` replaced by a stub that, unless a
    *record* is given, runs only the real original-lineage input checks."""
    out = tmp_path / "binding.json"
    out.write_bytes(output)
    monkeypatch.setattr(builder, "OUTPUT", out)

    def fake_build(lineage_dir=builder.LINEAGE_DIR, **kwargs):
        if calls is not None:
            calls.append(Path(lineage_dir))
        if record is not None:
            return record, []
        problems: list = []

        def expect(label, actual, expected) -> None:
            if actual != expected:
                problems.append(f"{label}: computed {actual!r} != cited {expected!r}")

        builder.lineage_section(expect, problems, {}, {}, Path(lineage_dir))
        return {"stub": True}, problems

    monkeypatch.setattr(builder, "build", fake_build)
    monkeypatch.setattr(builder, "check_replay", lambda use_git: pytest.fail("portable replay used"))
    return out


@pytest.mark.parametrize("explicit", ("check-original", "check-lineage-dir", "check-verify"))
def test_original_check_forms_dispatch_to_the_strict_build_with_fresh_output(
    builder, monkeypatch, tmp_path, capsys, explicit
) -> None:
    record = {"stub": "fresh"}
    calls: list = []
    lineage = tmp_path / "lineage"
    out = _stub_original_build(builder, monkeypatch, tmp_path, calls, record, builder.canonical_bytes(record))
    verified: list = []
    monkeypatch.setattr(builder, "verify_evidence_files", lambda: verified.append(1) or [])
    argv, expected_dir, expect_verify = {
        "check-original": (["--check-original"], builder.LINEAGE_DIR, False),
        "check-lineage-dir": (["--check", "--lineage-dir", str(lineage)], lineage, False),
        "check-verify": (["--check", "--verify-evidence-files"], builder.LINEAGE_DIR, True),
    }[explicit]
    before = out.read_bytes()
    assert builder.main(argv) == 0
    assert calls == [expected_dir]
    assert bool(verified) is expect_verify
    assert builder.STATUS_ORIGINAL in capsys.readouterr().out
    assert out.read_bytes() == before  # a check never writes


def test_original_check_fails_when_output_is_not_byte_fresh_or_missing(builder, monkeypatch, tmp_path, capsys) -> None:
    out = _stub_original_build(builder, monkeypatch, tmp_path, record={"stub": "rebuilt"}, output=KEEP)
    assert builder.main(["--check-original"]) == 1
    assert "not fresh" in capsys.readouterr().err
    assert out.read_bytes() == KEEP
    out.unlink()
    assert builder.main(["--check-original"]) == 1
    assert "missing" in capsys.readouterr().err
    assert not out.exists()


def test_original_check_with_failing_evidence_files_is_refused(builder, monkeypatch, tmp_path, capsys) -> None:
    record = {"stub": "fresh"}
    out = _stub_original_build(builder, monkeypatch, tmp_path, record=record, output=builder.canonical_bytes(record))
    monkeypatch.setattr(builder, "verify_evidence_files", lambda: ["missing evidence file X"])
    before = out.read_bytes()
    assert builder.main(["--check", "--verify-evidence-files"]) == 1
    assert "missing evidence file X" in capsys.readouterr().err
    assert out.read_bytes() == before


@pytest.mark.parametrize("mode", (["--write"], ["--check-original"], ["--check"]))
@pytest.mark.parametrize("case", ("missing", "tampered"))
def test_original_modes_refuse_missing_or_tampered_originals_and_never_overwrite(
    builder, monkeypatch, tmp_path, capsys, mode, case
) -> None:
    out = _stub_original_build(builder, monkeypatch, tmp_path)
    lineage = tmp_path / "lineage"
    if case == "tampered":
        lineage.mkdir()
        (lineage / "lineage.json").write_bytes(b"{}")
        (lineage / "README.md").write_bytes(b"not the vetted README\n")

    def snapshot() -> dict[str, bytes | None]:  # every relative path (None: directory) and its bytes
        return {
            p.relative_to(tmp_path).as_posix(): (p.read_bytes() if p.is_file() else None)
            for p in sorted(tmp_path.rglob("*"))
        }

    before = snapshot()
    assert "binding.json" in before
    assert builder.main([*mode, "--lineage-dir", str(lineage)]) == 1
    captured = capsys.readouterr()
    err = captured.err
    assert ("lineage evidence missing" if case == "missing" else "whole-file sha256") in err
    # an incomplete build is never compared for freshness nor reported as a digest/verified status
    assert "not fresh" not in err and "not byte-identical" not in err
    assert "record sha256" not in captured.out and "status:" not in captured.out
    assert builder.STATUS_ORIGINAL not in captured.out + err
    assert out.read_bytes() == KEEP
    assert snapshot() == before  # no file created, removed or changed, tampered originals included


@pytest.mark.parametrize("mode", (["--write"], ["--check-original"], ["--check", "--lineage-dir", "x"]))
def test_original_modes_report_a_missing_git_executable_and_never_overwrite(
    builder, monkeypatch, tmp_path, capsys, mode
) -> None:
    out = tmp_path / "binding.json"
    out.write_bytes(KEEP)
    monkeypatch.setattr(builder, "OUTPUT", out)
    _git_missing(monkeypatch)
    assert builder.main(mode) == 1  # the real build stops at its first Git call
    assert "git executable" in capsys.readouterr().err
    assert out.read_bytes() == KEEP

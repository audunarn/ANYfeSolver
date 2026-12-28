"""The shell shear recovery record binds elements.py to the bytes the earlier chain binds."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "_shear_recovery_successor", ROOT / "scripts" / "build_shell_shear_recovery_successor.py"
)
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)


def prior(raw):
    problems = []
    return builder.shear_recovery_prior(problems, builder.CARRIER, raw), problems


def test_record_is_fresh_and_rebuilds_the_bound_bytes():
    data, problems = prior((ROOT / builder.CARRIER).read_bytes())
    assert not problems
    assert builder.ident(data) == builder.bound_identity()
    assert builder.main(["--check"]) == 0


def test_other_files_pass_through_untouched():
    problems = []
    assert builder.shear_recovery_prior(problems, "src/anyfesolver/assembly.py", b"x") == b"x"
    assert not problems


@pytest.mark.parametrize("change", ["content", "eol"])
def test_unrecorded_live_bytes_are_refused(change):
    raw = (ROOT / builder.CARRIER).read_bytes()
    _, problems = prior(raw + b"# drift\n" if change == "content" else raw.replace(b"\r\n", b"\n"))
    assert problems


def pass_through(monkeypatch):
    """Skip the beam record, so that the checks of this record have to refuse."""
    monkeypatch.setattr(builder, "_beam_extreme", lambda: SimpleNamespace(
        beam_extreme_prior=lambda problems, relative, data: data))


def test_this_record_refuses_unrecorded_bytes_on_its_own(monkeypatch):
    """Codex review: also inside a span that the reverse patch replaces."""
    raw = builder._beam_extreme().beam_extreme_prior([], builder.CARRIER, (ROOT / builder.CARRIER).read_bytes())
    pass_through(monkeypatch)
    assert not prior(raw)[1]
    lines = raw.splitlines(keepends=True)
    start, end, _ = max(json.loads(builder.OUTPUT.read_bytes())["change"]["reverse_line_patch"], key=lambda s: s[1] - s[0])
    assert end - start > 2
    inside = b"".join(lines[:start + 1] + [b"# drift\n"] + lines[start + 2:])
    for changed in (inside, raw + b"# drift\n", raw.replace(b"\r\n", b"\n")):
        assert prior(changed)[1]


def test_write_leaves_the_record_alone_when_anything_differs(tmp_path, monkeypatch):
    """Codex review: a mismatch must be refused before the reviewed record is replaced."""
    genuine, problems = prior((ROOT / builder.CARRIER).read_bytes())  # no Git: CI has no history
    assert not problems
    path = tmp_path / "record.json"
    path.write_bytes(b"reviewed")
    monkeypatch.setattr(builder, "OUTPUT", path)
    monkeypatch.setattr(builder, "bound_bytes", lambda: genuine)
    with monkeypatch.context() as patch:
        patch.setattr(builder, "RECORD_SHA256", "0" * 64)
        assert builder.main(["--write"]) == 1 and path.read_bytes() == b"reviewed"

    def refuse(problems, relative, data):
        problems.append("beam record")
        return data

    with monkeypatch.context() as patch:
        patch.setattr(builder, "_beam_extreme", lambda: SimpleNamespace(beam_extreme_prior=refuse))
        assert builder.main(["--write"]) == 1 and path.read_bytes() == b"reviewed"
    assert builder.main(["--write"]) == 0
    assert builder.ident(path.read_bytes())["sha256"] == builder.RECORD_SHA256


@pytest.mark.parametrize("where,value", [
    (("schema",), "other"),
    (("result_boundary", "displacements_or_stiffness_changed"), True),
    (("change", "symbols", "changed"), []),
    (("change", "prior_raw", "sha256"), "0" * 64),
    (("change", "reverse_line_patch"), []),
    (("predecessor", "sha256"), "0" * 64),
    (("extra",), 1),
])
def test_a_mutated_record_is_refused(tmp_path, monkeypatch, where, value):
    record = json.loads(builder.OUTPUT.read_bytes())
    target = record
    for key in where[:-1]:
        target = target[key]
    target[where[-1]] = value
    path = tmp_path / "record.json"
    path.write_bytes(builder.canonical(record))
    monkeypatch.setattr(builder, "OUTPUT", path)
    assert prior((ROOT / builder.CARRIER).read_bytes())[1]


def test_a_missing_record_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "OUTPUT", tmp_path / "missing.json")
    assert prior((ROOT / builder.CARRIER).read_bytes())[1]


def test_another_change_with_its_own_matching_record_is_refused(tmp_path, monkeypatch):
    """Codex review: a record regenerated from edited mechanics must not authenticate them."""
    live = (ROOT / builder.CARRIER).read_bytes()
    raw = builder._beam_extreme().beam_extreme_prior([], builder.CARRIER, live)
    line, wrong = b"sigma_m = Q_local @ membrane_strain", b"sigma_m = 2.0 * Q_local @ membrane_strain"
    assert raw.count(line) == 1
    edited = raw.replace(line, wrong)
    genuine, _ = prior(live)
    pass_through(monkeypatch)
    assert not prior(raw)[1]
    path = tmp_path / "record.json"
    path.write_bytes(builder.canonical(builder.build(genuine, edited)))
    monkeypatch.setattr(builder, "OUTPUT", path)
    assert prior(edited)[1]


@pytest.mark.parametrize("change", ["missing", "altered"])
@pytest.mark.parametrize("name", ["PREDECESSOR", "BINDING_DELTA"])
def test_a_missing_or_altered_earlier_record_is_refused(tmp_path, monkeypatch, name, change):
    """Codex review: the reader must also authenticate the records it is chained to."""
    raw = (ROOT / builder.CARRIER).read_bytes()
    relative = getattr(builder, name)
    altered = tmp_path / "earlier.json"
    if change == "altered":
        altered.write_bytes((ROOT / relative).read_bytes() + b" ")
    monkeypatch.setattr(builder, name, str(altered))
    assert prior(raw)[1]
    assert builder.main(["--check"]) == 1

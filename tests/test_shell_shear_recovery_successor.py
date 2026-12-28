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
    # Past the beam record, so that this record's own pin has to refuse it.
    monkeypatch.setattr(builder, "_beam_extreme", lambda: SimpleNamespace(
        beam_extreme_prior=lambda problems, relative, data: data))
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

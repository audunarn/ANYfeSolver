"""The beam end stress record binds elements.py to the bytes the beam extreme stress record binds."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "_beam_end_successor", ROOT / "scripts" / "build_beam_end_stress_successor.py"
)
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)
FILE = (ROOT / builder.CARRIER).read_bytes()
LIVE = builder._beam_shear().beam_shear_prior([], builder.CARRIER, FILE)  # the bytes this record binds as live


@pytest.fixture(autouse=True)
def own_checks_only(request, monkeypatch):
    """Skip the beam shear record, so that the checks of this record have to refuse."""
    if request.node.name != "test_the_whole_chain_accepts_the_file_and_nothing_else":
        monkeypatch.setattr(builder, "_beam_shear", lambda: SimpleNamespace(
            beam_shear_prior=lambda problems, relative, data: LIVE if data == FILE else data))


def prior_bytes():
    """The beam extreme stress bytes, rebuilt without Git."""
    change = json.loads((ROOT / "docs/reference_cases/beam_end_stress_successor.json").read_bytes())["change"]
    return builder.shear._rebuild(LIVE, change["reverse_line_patch"])


def prior(raw):
    problems = []
    return builder.beam_end_prior(problems, builder.CARRIER, raw), problems


def test_record_is_fresh_and_rebuilds_the_bound_bytes():
    data, problems = prior(LIVE)
    assert not problems and builder.ident(data) == builder.bound_identity()
    assert builder.main(["--check"]) == 0


def test_other_files_pass_through_untouched():
    problems = []
    assert builder.beam_end_prior(problems, "src/anyfesolver/assembly.py", b"x") == b"x"
    assert not problems


def test_the_whole_chain_accepts_the_file_and_nothing_else():
    data, problems = prior(FILE)
    assert not problems and builder.ident(data) == builder.bound_identity()
    assert builder.main(["--check"]) == 0
    assert prior(FILE + b"# drift\n")[1]


def test_the_earlier_chain_refuses_unrecorded_bytes_through_this_record(monkeypatch):
    """With the newer beam shear record skipped, this record itself has to refuse."""
    monkeypatch.setattr(builder.extreme, "_beam_end", lambda: builder)
    problems = []
    builder.extreme.beam_extreme_prior(problems, builder.CARRIER, LIVE)
    assert not problems
    builder.extreme.beam_extreme_prior(problems, builder.CARRIER, LIVE + b"# drift\n")
    assert len(problems) == 1 and problems[0].startswith("beam end stress successor:")


@pytest.mark.parametrize("raw", [LIVE + b"# drift\n", LIVE.replace(b"\r\n", b"\n")], ids=["content", "eol"])
def test_unrecorded_live_bytes_are_refused(raw):
    assert prior(raw)[1]


@pytest.mark.parametrize("where,value", [
    (("schema",), "other"),
    (("result_boundary", "beam_stress_components_changed"), True),
    (("change", "symbols", "changed"), []),
    (("change", "prior_raw", "sha256"), "0" * 64),
    (("change", "reverse_line_patch"), []),
    (("predecessor", "sha256"), "0" * 64),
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
    assert prior(LIVE)[1]


def test_a_missing_record_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "OUTPUT", tmp_path / "missing.json")
    assert prior(LIVE)[1]


def test_another_change_with_its_own_matching_record_is_refused(tmp_path, monkeypatch):
    line = b"return M_y - half_y, M_y + half_y"
    assert LIVE.count(line) == 1
    edited = LIVE.replace(line, b"return M_y - half_z, M_y + half_y")
    path = tmp_path / "record.json"
    path.write_bytes(builder.canonical(builder.build(prior(LIVE)[0], edited)))
    monkeypatch.setattr(builder, "OUTPUT", path)
    assert prior(edited)[1]


def test_write_leaves_the_record_alone_when_anything_differs(tmp_path, monkeypatch):
    """Codex review: a mismatch must be refused before the reviewed record is replaced."""
    path = tmp_path / "record.json"
    path.write_bytes(b"reviewed")
    monkeypatch.setattr(builder, "OUTPUT", path)
    genuine = prior_bytes()
    monkeypatch.setattr(builder, "bound_bytes", lambda: genuine)
    with monkeypatch.context() as patch:
        patch.setattr(builder, "RECORD_SHA256", "0" * 64)
        assert builder.main(["--write"]) == 1 and path.read_bytes() == b"reviewed"
    assert builder.main(["--write"]) == 0
    assert builder.ident(path.read_bytes())["sha256"] == builder.RECORD_SHA256


@pytest.mark.parametrize("change", ["missing", "altered"])
def test_a_missing_or_altered_earlier_record_is_refused(tmp_path, monkeypatch, change):
    altered = tmp_path / "earlier.json"
    if change == "altered":
        altered.write_bytes((ROOT / builder.PREDECESSOR).read_bytes() + b" ")
    monkeypatch.setattr(builder, "PREDECESSOR", str(altered))
    assert prior(LIVE)[1]

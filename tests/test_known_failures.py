"""The known-failure gate must fail closed, checked on real pytest runs."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("known_failures_under_test", ROOT / "scripts/known_failures.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

HEADER = "test_id\treason\towner\tdate\n"
CASES = '''
import pytest

def test_pass(): pass
def test_fail(): assert 0

@pytest.fixture
def skip_at_teardown():
    yield
    pytest.skip("late")

def test_fail_then_skip(skip_at_teardown): assert 0

@pytest.mark.xfail(strict=True)
def test_strict_xpass(): pass

def test_skip(): pytest.skip("no")

def test_subtests(subtests):
    with subtests.test("ok"):
        pass
    with subtests.test("bad"):
        assert 0
'''
CRASH = "import os\n\ndef test_crash(): os._exit(3)\ndef test_after(): pass\n"
CRASH_SETUP = ("import os, pytest\n\n@pytest.fixture\ndef boom(): os._exit(3)\n\n"
               "def test_crash_setup(boom): pass\n")


def project(tmp_path, *options, **files):
    """Run pytest with the plugin on a small project; return the record path."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    for name, text in files.items():
        (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
    record = tmp_path / "record.json"
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "scripts"))
    for name in ("PYTEST_ADDOPTS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD"):  # a portable CI worker sets both
        environment.pop(name, None)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "known_failures",
                    f"--known-failures-record={record}", f"--basetemp={tmp_path / 'bt'}", *options],
                   cwd=tmp_path, env=environment, capture_output=True, timeout=300)
    return record


@pytest.mark.parametrize("options", [(), ("-n", "2")], ids=["serial", "xdist"])
def test_real_outcomes(tmp_path, options):
    if options:
        pytest.importorskip("xdist")
    record = project(tmp_path, *options, "--continue-on-collection-errors", test_cases=CASES,
                     test_broken="import no_such_module\n",
                     test_whole="import pytest\npytest.skip('x', allow_module_level=True)\n")
    results, files = gate.read_record(record)
    assert results == {
        "test_cases.py::test_pass": "passed",
        "test_cases.py::test_fail": "failed",
        "test_cases.py::test_fail_then_skip": "mixed",
        "test_cases.py::test_strict_xpass": "xpassed",
        "test_cases.py::test_skip": "skipped",
        "test_cases.py::test_subtests": "failed",
        "test_broken.py": "failed",
        "test_whole.py": "skipped",
    }
    assert files == {"test_cases.py", "test_broken.py", "test_whole.py"}


@pytest.mark.parametrize("text, node", [(CRASH, "test_c.py::test_crash"),
                                        (CRASH_SETUP, "test_c.py::test_crash_setup")])
def test_crashed_worker_is_never_the_known_failure(tmp_path, text, node):
    pytest.importorskip("xdist")
    results, _ = gate.read_record(project(tmp_path, "-n", "2", test_c=text))
    assert results[node] == "crashed"
    assert gate.compare({node: {}}, results)


@pytest.mark.parametrize("options", [("-k", "pass"), ("--deselect", "test_cases.py::test_fail"),
                                     ("--maxfail", "1"), ("-n", "2", "-k", "pass")])
def test_a_collected_test_that_did_not_run_is_refused(tmp_path, options):
    if "-n" in options:
        pytest.importorskip("xdist")
    record = project(tmp_path, *options, test_cases=CASES)
    with pytest.raises(ValueError):
        gate.read_record(record)


def test_declared_deselection_is_accepted(tmp_path):
    record = project(tmp_path, "--deselect", "test_cases.py::test_fail", test_cases=CASES)
    results, _ = gate.read_record(record, ["test_cases.py::test_fail", "test_cases.py::test_fail_then_skip"])
    assert "test_cases.py::test_fail" not in results


def test_declared_deselection_is_not_a_plain_prefix(tmp_path):
    record = project(tmp_path, "--deselect", "test_cases.py::test_fail", test_cases=CASES)
    with pytest.raises(ValueError):  # test_fail_then_skip was dropped too
        gate.read_record(record, ["test_cases.py::test_fail"])


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def listing(path, *ids):
    return write(path, HEADER + "".join(f"{i}\tr\to\t2026-12-03\n" for i in ids))


def record(path, status=1, **outcomes):
    nodes = {f"t.py::{name}": outcome for name, outcome in outcomes.items()}
    reports = [[node, when, outcome if when == "call" else "passed", False, False]
               for node, outcome in nodes.items() for when in gate.PHASES]
    return write(path, json.dumps({"exitstatus": status, "collected": sorted(nodes),
                                   "collect": [], "reports": reports, "lost_workers": []}))


def run(tmp_path, listed, base=None, modules="t.py", records=None, skips="", **outcomes):
    argv = ["--list", listing(tmp_path / "list.tsv", *listed), "--modules", write(tmp_path / "m.txt", modules),
            "--skips", write(tmp_path / "s.txt", skips)]
    argv += ["--first-list"] if base is None else ["--base-list", listing(tmp_path / "base.tsv", *base)]
    return gate.main(argv + (records or [record(tmp_path / "r.json", **outcomes)]))


A = "t.py::test_a"


def test_exact_match_passes(tmp_path):
    assert run(tmp_path, [A], base=[A], test_a="failed", test_b="passed") == 0


@pytest.mark.parametrize("outcomes", [
    {"test_a": "failed", "test_b": "failed"}, {"test_a": "passed"}, {"test_a": "skipped"}, {"test_b": "passed"},
    {"test_a": "failed", "test_b": "skipped"},
])
def test_new_failure_or_stale_entry_fails(tmp_path, outcomes):
    assert run(tmp_path, [A], **outcomes) == 1


def test_a_recorded_skip_passes(tmp_path):
    assert run(tmp_path, [], skips="t.py::test_a\n", test_a="skipped") == 0


@pytest.mark.parametrize("extra", ["skipped", "xpass"])
def test_a_failure_never_hides_a_skip_or_xpass(extra):
    rows = [("setup", "passed", False, False), ("call", "failed", False, False),
            ("teardown", "passed", False, False)]
    assert gate.classify(rows) == "failed"
    assert gate.classify(rows + [("call", extra, True, False)]) == "mixed"


def edited(tmp_path, **changes):
    path = Path(record(tmp_path / "e.json", test_a="failed"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    return write(path, json.dumps(data))


def test_disagreeing_workers_and_lost_workers(tmp_path):
    both = edited(tmp_path, collect=[["u.py", "failed"], ["u.py", "skipped"]])
    assert gate.read_record(both)[0]["u.py"] == "mixed"
    with pytest.raises(ValueError):
        gate.read_record(edited(tmp_path, lost_workers=["gone"]))


def test_list_may_only_shrink(tmp_path):
    assert run(tmp_path, [A], base=[], test_a="failed") == 1
    assert run(tmp_path, [], base=[A], test_a="passed") == 0


@pytest.mark.parametrize("text", [
    "", "test_id\treason\n", HEADER + "a\tr\t\t2026-12-03\n", HEADER + "a\tr\to\tsoon\n",
    HEADER + "a\tr\to\t2026-12-03\na\tr\to\t2026-12-03\n",
])
def test_bad_list_is_refused(tmp_path, text):
    argv = ["--list", write(tmp_path / "bad.tsv", text), "--modules", write(tmp_path / "m.txt", "t.py"),
            "--skips", write(tmp_path / "s.txt", ""), "--first-list", record(tmp_path / "r.json", test_a="passed")]
    assert gate.main(argv) == 2


def test_untrustworthy_input_is_refused(tmp_path):
    good = record(tmp_path / "good.json", test_a="passed")
    assert run(tmp_path, [], records=[write(tmp_path / "cut.json", '{"exitstatus": 1')]) == 2
    assert run(tmp_path, [], records=[write(tmp_path / "empty.json", "{}")]) == 2
    assert run(tmp_path, [], records=[record(tmp_path / "int.json", status=2, test_a="passed")]) == 2
    assert run(tmp_path, [], records=[good, good]) == 2
    assert run(tmp_path, [], modules="t.py\nother.py", records=[good]) == 2


def test_base_list_must_be_a_different_file(tmp_path):
    path = listing(tmp_path / "list.tsv", A)
    argv = ["--list", path, "--modules", write(tmp_path / "m.txt", "t.py"), "--base-list", path,
            "--skips", write(tmp_path / "s.txt", ""),
            record(tmp_path / "r.json", test_a="failed")]
    assert gate.main(argv) == 2


def test_recorded_lists_are_well_formed():
    gate.load_list(ROOT / "tests/known_failures.tsv")
    lines = (ROOT / "tests/known_skips.txt").read_text(encoding="utf-8").splitlines()
    assert lines and len(lines) == len(set(lines))

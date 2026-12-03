"""The known-failure gate must fail closed."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("known_failures_under_test", ROOT / "scripts/known_failures.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

HEADER = "test_id\treason\towner\tdate\n"
LISTED = "tests/test_known_failures.py::test_a"


def write_list(path, *ids):
    path.write_text(HEADER + "".join(f"{i}\tr\to\t2026-12-03\n" for i in ids), encoding="utf-8")
    return path


def write_junit(path, **cases):
    body = {"failed": "<failure/>", "error": "<error/>", "skipped": "<skipped/>", "passed": ""}
    path.write_text("<testsuite>" + "".join(
        f'<testcase classname="tests.test_known_failures" name="{name}">{body[kind]}</testcase>'
        for name, kind in cases.items()) + "</testsuite>", encoding="utf-8")
    return path


def run(tmp_path, listed, base=None, **cases):
    argv = ["--list", str(write_list(tmp_path / "list.tsv", *listed))]
    if base is not None:
        argv += ["--base-list", str(write_list(tmp_path / "base.tsv", *base))]
    return gate.main(argv + [str(write_junit(tmp_path / "junit.xml", **cases))])


def test_exact_match_passes(tmp_path):
    assert run(tmp_path, [LISTED], base=[LISTED], test_a="failed", test_b="passed") == 0
    assert run(tmp_path, [LISTED], test_a="error") == 0


@pytest.mark.parametrize("cases", [
    {"test_a": "failed", "test_b": "failed"},
    {"test_a": "failed", "test_b": "error"},
    {"test_a": "passed"},
    {"test_a": "skipped"},
    {"test_b": "passed"},
])
def test_new_failure_or_stale_entry_fails(tmp_path, cases):
    assert run(tmp_path, [LISTED], **cases) == 1


def test_list_may_only_shrink(tmp_path):
    assert run(tmp_path, [LISTED], base=[], test_a="failed") == 1
    assert run(tmp_path, [], base=[LISTED], test_a="passed") == 0


def test_collection_error_has_the_file_as_id():
    assert gate.node_id("", "tests.test_known_failures") == "tests/test_known_failures.py"


@pytest.mark.parametrize("text", [
    "", "test_id\treason\n", HEADER + "a\tr\t\t2026-12-03\n", HEADER + "a\tr\to\tsoon\n",
    HEADER + "a\tr\to\t2026-12-03\na\tr\to\t2026-12-03\n",
])
def test_bad_list_is_refused(tmp_path, text):
    path = tmp_path / "list.tsv"
    path.write_text(text, encoding="utf-8")
    junit = write_junit(tmp_path / "junit.xml", test_a="passed")
    assert gate.main(["--list", str(path), str(junit)]) == 2


@pytest.mark.parametrize("text", ["<testsuite></testsuite>", "<testsuite><testc"])
def test_empty_or_truncated_results_are_refused(tmp_path, text):
    junit = tmp_path / "junit.xml"
    junit.write_text(text, encoding="utf-8")
    assert gate.main(["--list", str(write_list(tmp_path / "list.tsv")), str(junit)]) == 2


def test_recorded_list_is_well_formed():
    gate.load_list(ROOT / "tests/known_failures.tsv")

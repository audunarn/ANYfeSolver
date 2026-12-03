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


MODULE = "tests/test_known_failures.py"


def args(tmp_path, listed, base=None, modules=MODULE):
    (tmp_path / "modules.txt").write_text(modules, encoding="utf-8")
    argv = ["--list", str(write_list(tmp_path / "list.tsv", *listed)),
            "--modules", str(tmp_path / "modules.txt")]
    if base is None:
        return argv + ["--first-list"]
    return argv + ["--base-list", str(write_list(tmp_path / "base.tsv", *base))]


def run(tmp_path, listed, base=None, **cases):
    argv = args(tmp_path, listed, base)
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
    assert gate.node_id("", "tests.test_known_failures") == MODULE


@pytest.mark.parametrize("text", [
    "", "test_id\treason\n", HEADER + "a\tr\t\t2026-12-03\n", HEADER + "a\tr\to\tsoon\n",
    HEADER + "a\tr\to\t2026-12-03\na\tr\to\t2026-12-03\n",
])
def test_bad_list_is_refused(tmp_path, text):
    path = tmp_path / "bad.tsv"
    path.write_text(text, encoding="utf-8")
    junit = write_junit(tmp_path / "junit.xml", test_a="passed")
    argv = args(tmp_path, [])
    argv[1] = str(path)
    assert gate.main(argv + [str(junit)]) == 2


@pytest.mark.parametrize("text", ["<testsuite></testsuite>", "<testsuite><testc"])
def test_empty_or_truncated_results_are_refused(tmp_path, text):
    junit = tmp_path / "junit.xml"
    junit.write_text(text, encoding="utf-8")
    assert gate.main(args(tmp_path, []) + [str(junit)]) == 2


def test_a_module_without_results_is_refused(tmp_path):
    junit = write_junit(tmp_path / "junit.xml", test_a="passed")
    argv = args(tmp_path, [], modules=MODULE + "\ntests/test_other.py\n")
    assert gate.main(argv + [str(junit)]) == 2


def test_overlapping_files_are_refused(tmp_path):
    old = write_junit(tmp_path / "old.xml", test_a="failed")
    new = write_junit(tmp_path / "new.xml", test_a="passed")
    assert gate.main(args(tmp_path, [LISTED]) + [str(old), str(new)]) == 2
    assert gate.main(args(tmp_path, [LISTED]) + [str(old), str(old)]) == 2


def test_strict_xpass_is_never_the_known_failure(tmp_path):
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuite><testcase classname="tests.test_known_failures" name="test_a">'
                     '<failure message="[XPASS(strict)] now works"/></testcase></testsuite>',
                     encoding="utf-8")
    assert gate.main(args(tmp_path, [LISTED]) + [str(junit)]) == 1
    assert gate.main(args(tmp_path, []) + [str(junit)]) == 1


@pytest.mark.parametrize("rows", [
    ['<failure message="worker &apos;gw1&apos; crashed while running x"/>'],
    ["<failure/>", ""],
    ["", "<error/>"],
    ["<skipped/>", "<failure/>"],
])
def test_crash_or_mixed_rows_are_never_the_known_failure(tmp_path, rows):
    junit = tmp_path / "junit.xml"
    junit.write_text("<testsuite>" + "".join(
        f'<testcase classname="tests.test_known_failures" name="test_a">{row}</testcase>' for row in rows)
        + "</testsuite>", encoding="utf-8")
    assert gate.main(args(tmp_path, [LISTED]) + [str(junit)]) == 1
    assert gate.main(args(tmp_path, []) + [str(junit)]) == 1


def test_dotted_test_file_name_is_refused(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.extra.py").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        gate.outcomes([], tmp_path)


def test_base_list_must_be_a_different_file(tmp_path):
    argv = args(tmp_path, [LISTED], base=[LISTED])
    argv[-1] = argv[1]
    junit = write_junit(tmp_path / "junit.xml", test_a="failed")
    assert gate.main(argv + [str(junit)]) == 2


def test_ambiguous_module_path_is_refused(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "a" / "B.py").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        gate.node_id("a.B", "test_x", tmp_path)


def test_recorded_list_is_well_formed():
    gate.load_list(ROOT / "tests/known_failures.tsv")

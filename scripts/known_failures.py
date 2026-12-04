"""Known-failure gate: a pytest plugin that records a run, and the check of that record.

Record (``scripts`` on ``PYTHONPATH``)::

    python -m pytest -p known_failures --known-failures-record=run.json ...

Check::

    python scripts/known_failures.py --list tests/known_failures.tsv \
        --skips tests/known_skips.txt --modules modules.txt \
        (--base-list base.tsv | --first-list) [--deselected ids.txt] run.json [...]

Exit 0 only when the set of failing ids equals the listed set, 1 on a
difference, 2 when the record cannot be trusted. A new failure fails the gate;
so does a listed id that passed, xpassed, was skipped or did not run, and a list
that gained ids over ``--base-list``. ``--first-list`` is only for the commit
that introduces the list. A skipped id that is not in ``--skips`` fails the gate
too. Only a plain failure can match a listed id: a crashed
worker, a strict XPASS, a failure combined with a skip, or a test without all
its phases cannot. Every collected test must have been run, except ids named in
``--deselected``, and every file in ``--modules`` must appear. Nothing is
deselected, skipped or retried here.

Matching is by test id: a listed id that now fails for another reason still
counts as the known failure.
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import sys

COLUMNS = ("test_id", "reason", "owner", "date")
PHASES = ("setup", "call", "teardown")


# --- pytest plugin -----------------------------------------------------------

def _optional_hook(function):
    """The xdist-only hook must not break a run without xdist."""
    try:
        import pytest
    except ImportError:  # the check alone needs no pytest
        return function
    return pytest.hookimpl(optionalhook=True)(function)


class Recorder:
    """Collected ids and every outcome, gathered in the controlling process."""

    def __init__(self, config, path):
        self.config, self.path = config, path
        self.collected, self.collect, self.reports = set(), [], []
        self.lost = []  # workers that went down with an error

    def pytest_itemcollected(self, item):  # before any deselection
        self.collected.add(item.nodeid)

    def pytest_collectreport(self, report):
        if report.outcome != "passed":
            self.collect.append([report.nodeid, report.outcome])

    def pytest_runtest_logreport(self, report):
        strict = report.outcome == "failed" and str(report.longrepr).startswith("[XPASS(strict)]")
        outcome = report.outcome
        if outcome == "passed" and hasattr(report, "wasxfail"):
            outcome = "xpass"  # non-strict: harmless alone, never part of a known failure
        self.reports.append([report.nodeid, report.when, outcome,
                             "Subtest" in type(report).__name__, strict])

    @_optional_hook
    def pytest_testnodedown(self, node, error):  # xdist: what one worker collected
        if error:
            self.lost.append(str(error))
        output = getattr(node, "workeroutput", None) or {}
        self.collected.update(output.get("known_failures_collected", ()))
        self.collect.extend(output.get("known_failures_collect", ()))

    def pytest_sessionfinish(self, session, exitstatus):
        if hasattr(self.config, "workerinput"):  # an xdist worker: hand back, do not write
            self.config.workeroutput["known_failures_collected"] = sorted(self.collected)
            self.config.workeroutput["known_failures_collect"] = self.collect
            return
        Path(self.path).write_text(json.dumps(
            {"exitstatus": int(exitstatus), "collected": sorted(self.collected),
             "collect": self.collect, "reports": self.reports, "lost_workers": self.lost}),
            encoding="utf-8")


def pytest_addoption(parser):
    parser.addoption("--known-failures-record", default=None, help="write a run record for the gate")


def pytest_configure(config):
    path = config.getoption("--known-failures-record")
    if path:
        config.pluginmanager.register(Recorder(config, path), "known-failures-recorder")


# --- check -------------------------------------------------------------------

def load_list(path):
    """``{test_id: row}``; refuses anything incomplete or ambiguous."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = [line for line in lines if line.strip() and not line.startswith("#")]
    if not rows or tuple(rows[0].split("\t")) != COLUMNS:
        raise ValueError(f"{path}: header must be {chr(9).join(COLUMNS)!r}")
    entries = {}
    for line in rows[1:]:
        fields = line.split("\t")
        if len(fields) != len(COLUMNS) or any(not field.strip() for field in fields):
            raise ValueError(f"{path}: need {len(COLUMNS)} non-empty fields: {line!r}")
        row = dict(zip(COLUMNS, fields))
        datetime.date.fromisoformat(row["date"])
        if row["test_id"] in entries:
            raise ValueError(f"{path}: duplicate id {row['test_id']}")
        entries[row["test_id"]] = row
    return entries


def classify(reports):
    """One outcome for ``[(when, outcome, subtest, strict_xpass), ...]`` of an id."""
    if any(row[0] not in PHASES for row in reports):
        return "crashed"  # xdist reports a dead worker with when="???"
    if any(row[3] for row in reports):
        return "xpassed"
    own = [(when, outcome) for when, outcome, subtest, _ in reports if not subtest]
    outcomes = dict(own)
    if len(outcomes) != len(own):
        return "mixed"  # one phase reported twice
    if "setup" not in outcomes or "teardown" not in outcomes:
        return "incomplete"
    if outcomes["setup"] == "passed" and "call" not in outcomes:
        return "incomplete"
    seen = {row[1] for row in reports}  # every phase and subtest
    if "failed" in seen:
        return "mixed" if seen & {"skipped", "xpass"} else "failed"
    return "skipped" if "skipped" in seen else "passed"


def read_record(path, deselected=()):
    """``({id: outcome}, files seen)``; refuses an interrupted or partial run."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        status, collected = data["exitstatus"], set(data["collected"])
        by_id = {}
        for node, when, outcome, subtest, strict in data["reports"]:
            by_id.setdefault(node, []).append((when, outcome, subtest, strict))
        results = {node: classify(rows) for node, rows in by_id.items()}
        lost = data["lost_workers"]
        at_collection = {}
        for node, outcome in data["collect"]:
            at_collection.setdefault(node, set()).add(outcome)
        for node, seen in at_collection.items():  # workers must agree
            results[node] = seen.pop() if len(seen) == 1 and node not in by_id else "mixed"
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path}: not a run record ({error!r})") from None
    if status not in (0, 1):
        raise ValueError(f"{path}: pytest ended with exit status {status}")
    if lost and not any(outcome == "crashed" for outcome in results.values()):
        raise ValueError(f"{path}: a worker went down: {lost[0][:200]}")
    if not results:
        raise ValueError(f"{path}: no test results")
    # Exact id, its parameters or its members: stricter than --deselect's plain prefix.
    allowed = tuple(prefix + suffix for prefix in deselected for suffix in ("[", "::"))
    unrun = sorted(node for node in collected - set(by_id)
                   if node not in deselected and not node.startswith(allowed))
    if unrun:
        raise ValueError(f"{path}: {len(unrun)} collected tests did not run, e.g. {unrun[0]}")
    files = {node.split("::", 1)[0] for node in collected | set(results)}
    return results, files


def compare(listed, results, base=None, skips=()):
    """Problems as text lines; empty means the gate passes."""
    problems = [f"NEW {outcome.upper()}: {node}" for node, outcome in sorted(results.items())
                if outcome not in ("passed", "skipped") and node not in listed]
    for node in sorted(listed):
        outcome = results.get(node, "not run")
        if outcome != "failed":
            problems.append(f"LISTED BUT {outcome.upper()}: {node}")
    problems.extend(f"NEW SKIP: {node}" for node, outcome in sorted(results.items())
                    if outcome == "skipped" and node not in skips and node not in listed)
    if base is not None:
        problems.extend(f"LIST GREW: {node}" for node in sorted(set(listed) - set(base)))
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", required=True, dest="known")
    base_group = parser.add_mutually_exclusive_group(required=True)
    base_group.add_argument("--base-list", help="the list as it is on the base branch")
    base_group.add_argument("--first-list", action="store_true", help="the base branch has no list yet")
    parser.add_argument("--skips", required=True, help="file of the ids that are expected to skip")
    parser.add_argument("--modules", required=True, help="file naming every test file that must appear")
    parser.add_argument("--deselected", help="file of node ids allowed not to run")
    parser.add_argument("records", nargs="+")
    options = parser.parse_args(argv)
    try:
        listed = load_list(options.known)
        base = load_list(options.base_list) if options.base_list else None
        if options.base_list and Path(options.base_list).resolve() == Path(options.known).resolve():
            raise ValueError("--base-list must be the base branch copy, not the list itself")
        deselected = (Path(options.deselected).read_text(encoding="utf-8").split("\n")
                      if options.deselected else [])
        deselected = [line.strip() for line in deselected if line.strip()]
        skips = set(Path(options.skips).read_text(encoding="utf-8").split("\n"))
        results, files = {}, set()
        for path in options.records:
            here, seen = read_record(path, deselected)
            if set(here) & set(results):
                raise ValueError(f"{path}: ids already reported by another record")
            results.update(here)
            files |= seen
        modules = Path(options.modules).read_text(encoding="utf-8").split()
        if not modules:
            raise ValueError("--modules names no test file")
        absent = sorted(set(modules) - files)
        if absent:
            raise ValueError(f"incomplete run: {len(absent)} test files do not appear, e.g. {absent[0]}")
    except (OSError, ValueError) as error:
        print(f"REFUSED: {error}")
        return 2
    problems = compare(listed, results, base, skips)
    for line in problems:
        print(line)
    failed = sum(outcome == "failed" for outcome in results.values())
    print(f"ids {len(results)}, failed {failed}, listed {len(listed)}, problems {len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

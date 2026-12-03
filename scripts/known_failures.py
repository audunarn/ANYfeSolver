"""Gate a finished pytest run against the recorded known-failure list.

Usage::

    python scripts/known_failures.py --list tests/known_failures.tsv \
        --modules modules.txt (--base-list base.tsv | --first-list) junit1.xml [...]

Exit 0 only when the set of failing ids equals the listed set, 1 on a
difference, 2 when the input cannot be trusted. A new failure fails the gate; so
does a listed id that passed, strictly xpassed, was skipped or did not run, and
a list that gained ids over ``--base-list``. ``--first-list`` is only for the
commit that introduces the list. Every module in ``--modules`` must have a
result, and no id may come from two files. Nothing is deselected, skipped or
retried here: this only reads results.

Matching is by test id, as the base-versus-head comparison is: a listed id that
now fails for another reason still counts as the known failure. The checker
cannot tell a stale JUnit file from a fresh one; use run_known_failure_inventory.py, which
writes into a new directory and refuses an interrupted run.
"""
from __future__ import annotations

import argparse
import datetime
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("test_id", "reason", "owner", "date")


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


def node_id(classname, name, root=ROOT):
    """Node id from a JUnit row; a module-level row (no classname) is its file path."""
    parts = (classname or name).split(".")
    found = [count for count in range(len(parts), 0, -1)
             if (Path(root) / ("/".join(parts[:count]) + ".py")).is_file()]
    if len(found) != 1:
        raise ValueError(f"cannot map to one test file under {root}: {classname!r} {name!r}")
    relative = "/".join(parts[:found[0]]) + ".py"
    if not classname:
        return relative
    return "::".join([relative, *parts[found[0]:], name])


def outcomes(paths, root=ROOT):
    """Outcome per node id. Rows of one id merge; only a plain "failed" can match the list."""
    rank = {"passed": 0, "skipped": 1, "failed": 2, "mixed": 3, "xpassed": 4, "crashed": 5}
    dotted = [p for p in (Path(root) / "tests").rglob("*.py") if "." in p.stem]
    if dotted:
        raise ValueError(f"dotted test file name makes ids ambiguous: {dotted[0]}")
    result = {}
    for path in paths:
        cases = list(ET.parse(path).getroot().iter("testcase"))
        if not cases:
            raise ValueError(f"{path}: no test cases")
        here = {}
        for case in cases:
            node = node_id(case.get("classname", ""), case.get("name", ""), root)
            problems = [child for child in case if child.tag in ("failure", "error")]
            messages = [child.get("message") or "" for child in problems]
            if any(m.startswith("worker '") and "crashed while running" in m for m in messages):
                outcome = "crashed"
            elif any(m.startswith("[XPASS(strict)]") for m in messages):
                outcome = "xpassed"
            elif problems:
                outcome = "failed"
            elif case.find("skipped") is not None:
                outcome = "skipped"
            else:
                outcome = "passed"
            before = here.get(node, outcome)
            if "failed" in (before, outcome) and {before, outcome} & {"passed", "skipped"}:
                here[node] = "mixed"  # a failure must not hide a pass or skip of the same id
            else:
                here[node] = max(before, outcome, key=rank.get)
        again = sorted(set(here) & set(result))
        if again:
            raise ValueError(f"{path}: {len(again)} ids already reported by another file, e.g. {again[0]}")
        result.update(here)
    return result


def missing_modules(modules, results):
    """Expected test files with no result at all."""
    return sorted(set(modules) - {node.split("::", 1)[0] for node in results})


def compare(listed, results, base=None):
    """Problems as text lines; empty means the gate passes."""
    problems = [f"NEW FAILURE: {node}" for node, outcome in sorted(results.items())
                if outcome not in ("passed", "skipped") and node not in listed]
    for node in sorted(listed):
        outcome = results.get(node, "not run")
        if outcome != "failed":
            problems.append(f"LISTED BUT {outcome.upper()}: {node}")
    if base is not None:
        problems.extend(f"LIST GREW: {node}" for node in sorted(set(listed) - set(base)))
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", required=True, dest="known")
    base_group = parser.add_mutually_exclusive_group(required=True)
    base_group.add_argument("--base-list", help="the list as it is on the base branch")
    base_group.add_argument("--first-list", action="store_true", help="the base branch has no list yet")
    parser.add_argument("--modules", required=True, help="file naming every test file that must report")
    parser.add_argument("--root", default=str(ROOT), help="checkout that was tested")
    parser.add_argument("junit", nargs="+")
    options = parser.parse_args(argv)
    try:
        listed = load_list(options.known)
        base = load_list(options.base_list) if options.base_list else None
        if options.base_list and Path(options.base_list).resolve() == Path(options.known).resolve():
            raise ValueError("--base-list must be the base branch copy, not the list itself")
        results = outcomes(options.junit, Path(options.root))
        modules = Path(options.modules).read_text(encoding="utf-8").split()
        if not modules:
            raise ValueError("--modules names no test file")
        absent = missing_modules(modules, results)
        if absent:
            raise ValueError(f"incomplete run: {len(absent)} test files have no result, e.g. {absent[0]}")
    except (OSError, ValueError, ET.ParseError) as error:
        print(f"REFUSED: {error}")
        return 2
    problems = compare(listed, results, base)
    for line in problems:
        print(line)
    failed = sum(outcome == "failed" for outcome in results.values())
    print(f"ids {len(results)}, failed {failed}, listed {len(listed)}, problems {len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

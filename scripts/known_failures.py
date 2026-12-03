"""Gate a finished pytest run against the recorded known-failure list.

Usage::

    python scripts/known_failures.py --list tests/known_failures.tsv \
        --base-list <base copy of the list> junit1.xml [junit2.xml ...]

Exit 0 only when the set of failing ids in the JUnit files equals the listed
set. A new failure fails the gate; so does a listed id that passed, was skipped
or did not run. ``--base-list`` additionally refuses a list that gained ids.
Nothing is deselected, skipped or retried here: this only reads results.

The JUnit files given must be the complete run. The checker cannot know how many
there should be; a missing or truncated file is refused, a never-passed one is not
detectable beyond its listed ids.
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
    """Node id from a JUnit row; a module that failed to import is its file path."""
    parts = classname.split(".") if classname else name.split(".")
    if not classname:
        return "/".join(parts) + ".py"
    for count in range(len(parts), 0, -1):
        relative = "/".join(parts[:count]) + ".py"
        if (Path(root) / relative).is_file():
            return "::".join([relative, *parts[count:], name])
    return "::".join(["/".join(parts) + ".py", name])


def outcomes(paths, root=ROOT):
    """Worst outcome per node id over all files: failed > skipped > passed."""
    rank = {"passed": 0, "skipped": 1, "failed": 2}
    result = {}
    for path in paths:
        cases = list(ET.parse(path).getroot().iter("testcase"))
        if not cases:
            raise ValueError(f"{path}: no test cases")
        for case in cases:
            node = node_id(case.get("classname", ""), case.get("name", ""), root)
            if case.find("failure") is not None or case.find("error") is not None:
                outcome = "failed"
            elif case.find("skipped") is not None:
                outcome = "skipped"
            else:
                outcome = "passed"
            if node not in result or rank[outcome] > rank[result[node]]:
                result[node] = outcome
    return result


def compare(listed, results, base=None):
    """Problems as text lines; empty means the gate passes."""
    problems = [f"NEW FAILURE: {node}" for node, outcome in sorted(results.items())
                if outcome == "failed" and node not in listed]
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
    parser.add_argument("--base-list", help="the list as it is on the base branch")
    parser.add_argument("--root", default=str(ROOT), help="checkout that was tested")
    parser.add_argument("junit", nargs="+")
    options = parser.parse_args(argv)
    try:
        listed = load_list(options.known)
        base = load_list(options.base_list) if options.base_list else None
        results = outcomes(options.junit, Path(options.root))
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

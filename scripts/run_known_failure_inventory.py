"""Run the merge-test inventory without -x, then apply the known-failure gate.

Usage: ``python scripts/run_known_failure_inventory.py <new directory> [--first-list]``.
Same pytest command and environment as a portable CI worker, including its
``--deselect`` arguments, but one serial process over every module. The gate
refuses a run that was interrupted or left a collected test unrun, other than
the declared deselections. Environment: docs/KNOWN_FAILURES.md.
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import retirement_policy, run_portable_ci as portable  # noqa: E402

LIST = "tests/known_failures.tsv"


def pytest_arguments(out):
    """The portable worker command without -x, plus the recording plugin."""
    command = [a for a in portable._worker_command(list(portable.merge_test_modules()), out) if a != "-x"]
    split = command.index("pytest") + 1
    return command[:split], [*command[split:], "--maxfail=0",
                             f"--known-failures-record={out / 'record.json'}"]


def declared_deselections(arguments):
    """The command's --deselect ids and the retirement policy's retired nodes."""
    ids = [str(a).partition("=")[2] for a in arguments if str(a).startswith("--deselect=")]
    if not retirement_policy.opt_in_enabled():
        ids += list(retirement_policy.retired_node_ids())
    return sorted(set(ids))


def base_arguments(first, out):
    """The list on origin/main; --first-list only while origin/main has none."""
    present = subprocess.check_output(["git", "ls-tree", "origin/main", "--", LIST], cwd=ROOT).strip()
    if first:
        if present:
            raise SystemExit("REFUSED: origin/main already has the list; --first-list is not allowed")
        return ["--first-list"]
    (out / "base.tsv").write_bytes(subprocess.check_output(["git", "show", f"origin/main:{LIST}"], cwd=ROOT))
    return ["--base-list", str(out / "base.tsv")]


def main(argv):
    out = Path(argv[0]).resolve()
    out.mkdir(parents=True)
    modules = [Path(module).as_posix() for module in portable.merge_test_modules()]
    (out / "modules.txt").write_text("\n".join(modules) + "\n", encoding="utf-8")
    base = base_arguments("--first-list" in argv, out)
    interpreter, arguments = pytest_arguments(out)
    (out / "deselected.txt").write_text("\n".join(declared_deselections(arguments)) + "\n", encoding="utf-8")
    (out / "pytest-args.txt").write_text("\n".join(map(str, arguments)) + "\n", encoding="utf-8")
    environment = portable._worker_environment(out)
    environment["RUNNER_TEMP"] = str(out)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "scripts"), environment.get("PYTHONPATH")]))
    # -p must be on the command line: pytest loads plugins before it expands @file.
    code = subprocess.call([*interpreter, "-p", "known_failures", f"@{out / 'pytest-args.txt'}"],
                           cwd=ROOT, env=environment)
    if code not in (0, 1) or not (out / "record.json").is_file():
        print(f"REFUSED: pytest ended with exit {code}")
        return 2
    return subprocess.call(
        [sys.executable, str(ROOT / "scripts/known_failures.py"), "--list", str(ROOT / LIST),
         "--skips", str(ROOT / "tests/known_skips.txt"), "--modules", str(out / "modules.txt"), "--deselected", str(out / "deselected.txt"), *base,
         str(out / "record.json")], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

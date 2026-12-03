"""Run the merge-test inventory without -x, then apply the known-failure gate.

Usage: ``python scripts/run_known_failure_inventory.py <new directory> [--first-list]``.
Same pytest command and environment as a portable CI worker, including its
``--deselect`` arguments, but one serial process over every module, so each
failure is recorded by id. A run that ends other than "tests passed" or "tests
failed" gets exit 2 and no verdict. Environment: docs/KNOWN_FAILURES.md.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_portable_ci as portable  # noqa: E402

LIST = "tests/known_failures.tsv"


def expected_modules():
    """Inventory modules except those the portable command deselects whole."""
    whole = {node for node in (*portable.PORTABLE_HISTORY_ONLY_NODES,
                               *portable.PORTABLE_NONQUALIFYING_NODES,
                               *portable.DEDICATED_LANE_NODES) if "::" not in node}
    return [Path(module).as_posix() for module in portable.merge_test_modules()
            if Path(module).as_posix() not in whole]


def main(argv):
    out = Path(argv[0]).resolve()
    out.mkdir(parents=True)
    (out / "modules.txt").write_text("\n".join(expected_modules()) + "\n", encoding="utf-8")
    subprocess.check_call(["git", "rev-parse", "--quiet", "--verify", "origin/main"], cwd=ROOT,
                          stdout=subprocess.DEVNULL)
    if "--first-list" in argv:
        if subprocess.run(["git", "cat-file", "-e", f"origin/main:{LIST}"], cwd=ROOT,
                          stderr=subprocess.DEVNULL).returncode == 0:
            print("REFUSED: origin/main already has the list; --first-list is not allowed")
            return 2
        base = ["--first-list"]
    else:
        (out / "base.tsv").write_bytes(
            subprocess.check_output(["git", "show", f"origin/main:{LIST}"], cwd=ROOT))
        base = ["--base-list", str(out / "base.tsv")]
    command = [a for a in portable._worker_command(list(portable.merge_test_modules()), out) if a != "-x"]
    split = command.index("pytest") + 1
    arguments = out / "pytest-args.txt"
    arguments.write_text("\n".join(map(str, command[split:])) + "\n", encoding="utf-8")
    environment = portable._worker_environment(out)
    environment["RUNNER_TEMP"] = str(out)
    code = subprocess.call([*command[:split], f"@{arguments}", "--maxfail=0"], cwd=ROOT, env=environment)
    if code not in (0, 1):
        print(f"REFUSED: pytest ended with exit {code}")
        return 2
    return subprocess.call(
        [sys.executable, str(ROOT / "scripts/known_failures.py"), "--list", str(ROOT / LIST),
         "--modules", str(out / "modules.txt"), *base, str(out / "junit.xml")], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

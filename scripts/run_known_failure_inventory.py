"""Run the whole merge-test inventory without -x, for the known-failure gate.

Usage: ``python scripts/run_known_failure_inventory.py <new output directory>``.
Same pytest command and environment as a portable CI worker, but one serial
process over every module, so each failure is recorded by id. Environment and
gate command: docs/KNOWN_FAILURES.md.
"""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_portable_ci as portable  # noqa: E402

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True)
command = [a for a in portable._worker_command(list(portable.merge_test_modules()), out) if a != "-x"]
split = command.index("pytest") + 1
arguments = out / "pytest-args.txt"
arguments.write_text("\n".join(map(str, command[split:])) + "\n", encoding="utf-8")
environment = portable._worker_environment(out)
environment["RUNNER_TEMP"] = str(out)
sys.exit(subprocess.call([*command[:split], f"@{arguments}"], cwd=portable.ROOT, env=environment))

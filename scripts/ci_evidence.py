"""Decide whether a full "Tests" run already covers a commit.

Two workflows use this script, and so does whoever merges:

``main-push``
    A push to main may skip the full tests when the pushed merge commit has the
    same files as the pull-request head that was merged and a complete, green
    full run exists for that head.  Any doubt or error means: run the tests.

``release``
    Publishing needs a complete, green full run on main for the release commit
    itself.  Any doubt or error means: refuse.

``merge-check``
    Before a pull request is merged: is there a complete, green full run for its
    head?  Exit code 0 means yes.

A run counts as full only when every job in :func:`expected_jobs` succeeded.  A
run whose tests were skipped is green on GitHub too, so its colour is no proof.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence

WORKFLOW = ".github/workflows/ci.yml"
MAX_AGE = timedelta(days=7)
Fetch = Callable[[str], Mapping[str, Any]]


class NotCovered(RuntimeError):
    """No acceptable full run exists; the message says why."""


def expected_jobs() -> frozenset[str]:
    """Return the names of every job of a full run (compared with ci.yml in the tests)."""

    systems = ("windows-latest", "ubuntu-latest")
    return frozenset(
        [
            "License compliance",
            "Coordinated PyPI resolver",
            "ANYmesher 0.4.0 compatibility",
            "ANYmesher 0.5.0 compatibility",
            "ANYfileio 0.3.3 compatibility",
            *(f"Wheel smoke on {system}" for system in systems),
            *(f"{job} ({system}, 3.14)" for job in ("numba", "pardiso") for system in systems),
            *(
                f"pytest ({systems[shard % 2]}, 3.14, {shard}, {subshard})"
                for shard in range(8)
                for subshard in range(4)
            ),
        ]
    )


def _git(*arguments: str) -> str:
    return subprocess.run(
        ("git", *arguments), check=True, capture_output=True, text=True
    ).stdout.strip()


def merged_head(commit: str, git: Callable[..., str] = _git) -> str:
    """Return the merged head when *commit* adds nothing to it."""

    parents = git("rev-list", "--parents", "-n", "1", commit).split()[1:]
    if len(parents) != 2:
        raise NotCovered(f"the commit has {len(parents)} parent(s), not the two of a merge")
    base, head = parents
    if git("merge-base", base, head) != base:
        raise NotCovered("the branch was not up to date with main when it was merged")
    if git("rev-parse", f"{commit}^{{tree}}") != git("rev-parse", f"{head}^{{tree}}"):
        raise NotCovered("the merge has other files than the branch that was tested")
    return head


def full_run(
    fetch: Fetch,
    repository: str,
    sha: str,
    *,
    events: Sequence[str],
    branch: str | None = None,
    max_age: timedelta | None = None,
    now: datetime | None = None,
) -> Mapping[str, Any]:
    """Return the newest matching run for *sha* if it is a complete, green full run."""

    listing = fetch(
        f"repos/{repository}/actions/workflows/ci.yml/runs?head_sha={sha}&per_page=100"
    )
    runs = listing["workflow_runs"]
    if listing["total_count"] != len(runs):
        raise NotCovered("the list of runs is incomplete")
    # A run whose event or branch is missing stays in, and is refused below if it is the newest.
    matching = [
        run
        for run in runs
        if (not run["event"] or run["event"] in events)
        and (branch is None or not run["head_branch"] or run["head_branch"] == branch)
    ]
    if not matching:
        raise NotCovered(f"no full run exists for {sha}")
    run = max(matching, key=lambda item: (item["created_at"], item["id"]))
    # Judge the newest run, never an older one behind it that looks better.
    if (
        run["head_sha"] != sha
        or run["event"] not in events
        or run["path"].partition("@")[0] != WORKFLOW
        or (run["head_repository"] or {}).get("full_name") != repository
        or (branch is not None and run["head_branch"] != branch)
    ):
        raise NotCovered(f"the origin of run {run['id']} is not certain")
    if run["status"] != "completed" or run["conclusion"] != "success":
        raise NotCovered(f"run {run['id']} is {run['status']}, result {run['conclusion']}")
    if max_age is not None:
        started = datetime.fromisoformat(run["run_started_at"].replace("Z", "+00:00"))
        age = (now or datetime.now(timezone.utc)) - started
        if not timedelta(0) <= age <= max_age:
            raise NotCovered(f"run {run['id']} is older than {max_age.days} days")

    listing = fetch(
        f"repos/{repository}/actions/runs/{run['id']}/jobs?filter=latest&per_page=100"
    )
    jobs = listing["jobs"]
    if listing["total_count"] != len(jobs):
        raise NotCovered(f"the list of jobs of run {run['id']} is incomplete")
    if any(
        (job["run_id"], job["head_sha"], job["status"]) != (run["id"], sha, "completed")
        for job in jobs
    ):
        raise NotCovered(f"run {run['id']} lists a job that is unfinished or not its own")
    names = [job["name"] for job in jobs]
    if len(names) != len(set(names)):
        raise NotCovered(f"run {run['id']} lists a job twice")
    passed = {job["name"] for job in jobs if job["conclusion"] == "success"}
    missing = sorted(expected_jobs() - passed)
    if missing:
        raise NotCovered(
            f"run {run['id']} did not pass {len(missing)} of {len(expected_jobs())} "
            f"full test jobs, first: {missing[0]}"
        )
    return run


def _gh(path: str) -> Mapping[str, Any]:
    output = subprocess.run(
        ("gh", "api", path), check=True, capture_output=True, text=True, timeout=60
    ).stdout
    return json.loads(output)


def decide_main_push(
    event: str,
    repository: str,
    sha: str,
    *,
    fetch: Fetch = _gh,
    git: Callable[..., str] = _git,
    now: datetime | None = None,
) -> tuple[bool, str]:
    """Return whether the full tests must run, and the reason."""

    if event != "push":
        return True, f"Full tests run: started by {event}."
    try:
        head = merged_head(sha, git)
        run = full_run(
            fetch, repository, head, events=("workflow_dispatch",), max_age=MAX_AGE, now=now
        )
        return False, (
            f"Full tests skipped: main now has exactly the files of {head}, "
            f"which passed all {len(expected_jobs())} jobs in {run['html_url']}."
        )
    except NotCovered as reason:
        return True, f"Full tests run: {reason}."
    except Exception as error:  # Any doubt runs the tests.
        return True, f"Full tests run: the earlier run could not be checked ({type(error).__name__})."


def _append(variable: str, text: str) -> None:
    path = os.environ.get(variable)
    if path:
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("main-push", "merge-check", "release"))
    parser.add_argument("--sha", required=True)
    arguments = parser.parse_args(argv)
    repository = os.environ.get("GITHUB_REPOSITORY", "audunarn/ANYfeSolver")
    if arguments.mode == "main-push":
        needed, text = decide_main_push(
            os.environ["GITHUB_EVENT_NAME"], repository, arguments.sha
        )
        print(text)
        _append("GITHUB_STEP_SUMMARY", text)
        # Last, so that nothing can fail after the decision is out.
        _append("GITHUB_OUTPUT", f"full={'true' if needed else 'false'}")
        return 0
    release = arguments.mode == "release"
    try:
        if release:
            run = full_run(
                _gh, repository, arguments.sha, events=("push", "workflow_dispatch"), branch="main"
            )
        else:
            run = full_run(
                _gh, repository, arguments.sha, events=("workflow_dispatch",), max_age=MAX_AGE
            )
    except (NotCovered, OSError, subprocess.SubprocessError, ValueError, LookupError) as reason:
        print(
            f"No complete, green full run for {arguments.sha}: {reason}.\n"
            f"Start one with: gh workflow run ci.yml --ref {'main' if release else '<branch>'}",
            file=sys.stderr,
        )
        return 1
    print(f"CI run {run['id']} passed all {len(expected_jobs())} jobs on {arguments.sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

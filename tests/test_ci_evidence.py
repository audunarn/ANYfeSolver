"""The rules for reusing a full CI run (scripts/ci_evidence.py)."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ci_evidence  # noqa: E402

REPOSITORY = "owner/solver"
BASE, HEAD, MERGE = "a" * 40, "b" * 40, "c" * 40
NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)


def _run(**changes: object) -> dict:
    run = {
        "id": 7, "head_sha": HEAD, "event": "workflow_dispatch", "path": ci_evidence.WORKFLOW,
        "head_repository": {"full_name": REPOSITORY}, "head_branch": "claude/x",
        "status": "completed", "conclusion": "success", "html_url": "https://example.test/7",
        "created_at": "2026-12-25T10:00:00Z", "run_started_at": "2026-12-25T10:00:00Z",
    }
    return {**run, **changes}


def _jobs() -> list[dict]:
    return [
        {"name": name, "conclusion": "success", "status": "completed", "run_id": 7, "head_sha": HEAD}
        for name in sorted(ci_evidence.expected_jobs())
    ]


def _fetch(runs: list[dict], jobs: list[dict] | dict[int, list[dict]]):
    def fetch(path: str) -> dict:
        if "/workflows/ci.yml/runs" in path:
            return {"total_count": len(runs), "workflow_runs": copy.deepcopy(runs)}
        number = int(re.search(r"/runs/(\d+)/jobs", path)[1])
        listed = jobs[number] if isinstance(jobs, dict) else jobs
        return {"total_count": len(listed), "jobs": copy.deepcopy(listed)}
    return fetch


def _git(parents=(BASE, HEAD), ancestor=BASE, trees=("t", "t")):
    def git(*arguments: str) -> str:
        if arguments[0] == "rev-list":
            return " ".join((MERGE, *parents))
        if arguments[0] == "merge-base":
            return ancestor
        return trees[0] if arguments[1].startswith(MERGE) else trees[1]
    return git


def _decide(runs=None, jobs=None, git=None, event="push", fetch=None):
    return ci_evidence.decide_main_push(
        event, REPOSITORY, MERGE, now=NOW, git=git or _git(),
        fetch=fetch or _fetch([_run()] if runs is None else runs, _jobs() if jobs is None else jobs),
    )


def test_a_merge_of_a_fully_tested_head_skips_and_names_the_run() -> None:
    needed, text = _decide()
    assert needed is False
    assert "https://example.test/7" in text and HEAD in text


@pytest.mark.parametrize("event", ["workflow_dispatch", "schedule", "release", "pull_request"])
def test_only_a_push_can_skip(event: str) -> None:
    assert _decide(event=event)[0] is True


@pytest.mark.parametrize(
    "git",
    [
        _git(parents=(BASE,)),
        _git(parents=(BASE, HEAD, "d" * 40)),
        _git(ancestor="d" * 40),
        _git(trees=("t", "u")),
    ],
    ids=["not-a-merge", "octopus", "branch-behind-main", "other-files"],
)
def test_a_commit_that_is_not_exactly_the_tested_head_runs(git) -> None:
    assert _decide(git=git)[0] is True


@pytest.mark.parametrize(
    "change",
    [
        {"event": "pull_request"},
        {"event": "push"},
        {"head_sha": BASE},
        {"head_repository": {"full_name": "fork/solver"}},
        {"head_repository": None},
        {"path": ".github/workflows/light-checks.yml"},
        {"status": "in_progress", "conclusion": None},
        {"conclusion": "failure"},
        {"conclusion": "cancelled"},
        {"conclusion": "skipped"},
        {"run_started_at": "2026-12-10T10:00:00Z"},
        {"run_started_at": "2027-01-10T10:00:00Z"},
    ],
)
def test_any_other_run_is_not_accepted(change: dict) -> None:
    assert _decide(runs=[_run(**change)])[0] is True


def test_no_run_at_all_runs() -> None:
    assert _decide(runs=[])[0] is True


def test_the_newest_run_decides() -> None:
    newer = _run(id=8, conclusion="failure", created_at="2026-12-25T11:00:00Z")
    assert _decide(runs=[_run(), newer])[0] is True
    older = _run(id=6, conclusion="failure", created_at="2026-12-25T09:00:00Z")
    assert _decide(runs=[_run(), older])[0] is False


@pytest.mark.parametrize(
    "change",
    [{"head_repository": None}, {"path": "other.yml"}, {"head_sha": BASE}, {"conclusion": None},
     {"event": None}, {"event": ""}],
)
def test_an_older_good_run_does_not_hide_a_newer_doubtful_one(change: dict) -> None:
    newer = _run(id=8, created_at="2026-12-25T11:00:00Z", **change)
    assert _decide(runs=[_run(), newer])[0] is True


@pytest.mark.parametrize("change", [{"run_id": 8}, {"head_sha": BASE}, {"status": "in_progress"}])
def test_every_job_must_belong_to_the_run_and_be_finished(change: dict) -> None:
    jobs = _jobs()
    jobs[-1] = {**jobs[-1], **change}
    assert _decide(jobs=jobs)[0] is True


@pytest.mark.parametrize("conclusion", ["success", "skipped", "failure"])
def test_a_job_listed_twice_is_not_accepted(conclusion: str) -> None:
    jobs = _jobs()
    assert _decide(jobs=[*jobs, {**jobs[0], "conclusion": conclusion}])[0] is True


@pytest.mark.parametrize("conclusion", ["skipped", "failure", "cancelled", None])
def test_every_job_must_have_passed(conclusion) -> None:
    for index in range(len(_jobs())):
        jobs = _jobs()
        jobs[index]["conclusion"] = conclusion
        assert _decide(jobs=jobs)[0] is True
        assert _decide(jobs=jobs[:index] + jobs[index + 1:])[0] is True


def test_a_green_run_with_skipped_tests_is_no_evidence() -> None:
    first, second = _jobs()[:2]
    assert _decide(jobs=[{**first, "name": "Is a full run needed?"},
                         {**second, "name": "pytest", "conclusion": "skipped"}])[0] is True


def test_an_incomplete_listing_or_an_error_runs() -> None:
    complete = _fetch([_run()], _jobs())
    for part in ("/workflows/", "/jobs"):
        def truncated(path: str) -> dict:
            answer = complete(path)
            return {**answer, "total_count": 101} if part in path else answer
        assert _decide(fetch=truncated)[0] is True

    for error in (subprocess.CalledProcessError(1, "gh"), subprocess.TimeoutExpired("gh", 60), KeyError("x")):
        def broken(path: str) -> dict:
            raise error
        needed, text = _decide(fetch=broken)
        assert needed is True and type(error).__name__ in text

    def no_git(*arguments: str) -> str:
        raise subprocess.CalledProcessError(128, "git")
    assert _decide(git=no_git)[0] is True


def test_merged_head_reads_a_real_repository(tmp_path: Path) -> None:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ("git", "-c", "user.name=t", "-c", "user.email=t@example.test", "-c", "commit.gpgsign=false",
             *arguments), cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q", "-b", "main")
    (tmp_path / "a").write_text("1")
    git("add", "."); git("commit", "-qm", "base")
    git("checkout", "-qb", "work")
    (tmp_path / "b").write_text("2")
    git("add", "."); git("commit", "-qm", "work")
    head = git("rev-parse", "HEAD")
    git("checkout", "-q", "main")
    git("merge", "-q", "--no-ff", "-m", "merge", "work")
    assert ci_evidence.merged_head(git("rev-parse", "HEAD"), git) == head
    with pytest.raises(ci_evidence.NotCovered):
        ci_evidence.merged_head(head, git)

    git("checkout", "-q", "work")
    (tmp_path / "b").write_text("3")
    git("commit", "-qam", "more")
    git("checkout", "-q", "main")
    (tmp_path / "c").write_text("4")
    git("add", "."); git("commit", "-qm", "main moved")
    git("merge", "-q", "--no-ff", "-m", "merge again", "work")
    with pytest.raises(ci_evidence.NotCovered, match="up to date"):
        ci_evidence.merged_head(git("rev-parse", "HEAD"), git)


def test_a_release_needs_a_full_run_on_main_for_its_own_commit(monkeypatch, capsys) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)

    def release(run: dict, jobs: list[dict]) -> int:
        monkeypatch.setattr(ci_evidence, "_gh", _fetch([run], jobs))
        return ci_evidence.main(["release", "--sha", MERGE])

    good = _run(head_sha=MERGE, head_branch="main")
    jobs = [{**job, "head_sha": MERGE} for job in _jobs()]
    assert release(good, jobs) == 0
    assert release({**good, "event": "push"}, jobs) == 0
    skipped = [{**jobs[0], "name": "Is a full run needed?"}]
    assert release({**good, "event": "push"}, skipped) == 1
    assert "gh workflow run ci.yml --ref main" in capsys.readouterr().err
    assert release({**good, "head_branch": "claude/x"}, jobs) == 1
    assert release({**good, "event": "pull_request"}, jobs) == 1

    # A newer run without a branch name must not hand the decision to an older one.
    for branch in ("", None):
        newer = {**good, "id": 8, "created_at": "2026-12-25T11:00:00Z", "head_branch": branch, "conclusion": "failure"}
        monkeypatch.setattr(ci_evidence, "_gh", _fetch([good, newer], jobs))
        assert ci_evidence.main(["release", "--sha", MERGE]) == 1


def test_the_merge_check_wants_a_full_run_of_the_head(monkeypatch, capsys) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    recent = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def check(run: dict, jobs: list[dict]) -> int:
        monkeypatch.setattr(ci_evidence, "_gh", _fetch([run], jobs))
        return ci_evidence.main(["merge-check", "--sha", HEAD])

    good = _run(run_started_at=recent)
    assert check(good, _jobs()) == 0
    assert check({**good, "status": "in_progress", "conclusion": None}, _jobs()) == 1
    assert check({**good, "event": "pull_request"}, _jobs()) == 1
    assert check(good, _jobs()[1:]) == 1
    assert check(_run(run_started_at="2026-01-01T10:00:00Z"), _jobs()) == 1
    assert "gh workflow run ci.yml --ref <branch>" in capsys.readouterr().err


def test_a_failure_while_reporting_leaves_no_decision(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path))  # A folder cannot be written to.
    monkeypatch.setattr(ci_evidence, "decide_main_push", lambda *_: (False, "skip"))
    with pytest.raises(OSError):
        ci_evidence.main(["main-push", "--sha", MERGE])
    assert not (tmp_path / "output").exists()


def test_a_release_is_refused_when_github_cannot_be_asked(monkeypatch, capsys) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    for error in (subprocess.CalledProcessError(1, "gh"), subprocess.TimeoutExpired("gh", 60),
                  ValueError("no json"), KeyError("jobs"), FileNotFoundError("gh")):
        def broken(path: str) -> dict:
            raise error
        monkeypatch.setattr(ci_evidence, "_gh", broken)
        assert ci_evidence.main(["release", "--sha", MERGE]) == 1
        assert "gh workflow run ci.yml --ref main" in capsys.readouterr().err


def test_a_skipped_push_says_so_and_names_the_run(tmp_path: Path, monkeypatch) -> None:
    for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    reason = "Full tests skipped: https://example.test/7"
    monkeypatch.setattr(ci_evidence, "decide_main_push", lambda *_: (False, reason))
    assert ci_evidence.main(["main-push", "--sha", MERGE]) == 0
    assert (tmp_path / "GITHUB_OUTPUT").read_text() == "full=false\n"
    assert (tmp_path / "GITHUB_STEP_SUMMARY").read_text() == reason + "\n"


def test_main_push_writes_the_output_and_the_summary(tmp_path: Path, monkeypatch) -> None:
    for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    assert ci_evidence.main(["main-push", "--sha", MERGE]) == 0
    assert (tmp_path / "GITHUB_OUTPUT").read_text() == "full=true\n"
    assert "Full tests run" in (tmp_path / "GITHUB_STEP_SUMMARY").read_text()


# --- The workflows ---------------------------------------------------------

def _workflow(name: str) -> str:
    return (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")


def _job_blocks(text: str) -> dict[str, str]:
    parts = re.split(r"(?m)^  ([a-z0-9-]+):\n", text.split("\njobs:\n", maxsplit=1)[1])
    return dict(zip(parts[1::2], parts[2::2]))


def _job_names(name: str, block: str) -> set[str]:
    title = re.search(r'(?m)^    name: "?(.+?)"?$', block)
    rows = re.findall(r"(?m)^\s+- \{(.+)\}$", block)
    values = [dict(re.findall(r'([a-z-]+): "?([^",}]+)"?', row)) for row in rows]
    lists = re.findall(r"(?m)^        (os|python-version): \[(.+)\]$", block)
    if lists:
        values = [{}]
        for key, items in lists:
            values = [{**value, key: item.strip(' "')} for value in values for item in items.split(",")]
    if title is None:
        return {f"{name} ({', '.join(value.values())})" for value in values}
    placeholder = re.search(r"\$\{\{ matrix\.([a-z-]+) \}\}", title[1])
    if placeholder is None:
        return {title[1]}
    key = placeholder[1]
    found = [value[key] for value in values if key in value] or re.findall(
        rf'(?m)^          - {key}: "([^"]+)"$', block)
    return {title[1].replace(placeholder[0], item) for item in found}


def test_the_expected_jobs_are_the_jobs_of_the_full_workflow() -> None:
    blocks = _job_blocks(_workflow("ci.yml"))
    assert blocks.pop("decide")
    names: set[str] = set()
    for name, block in blocks.items():
        names |= _job_names(name, block)
    assert names == ci_evidence.expected_jobs()
    assert len(names) == 43


def test_every_full_job_runs_unless_the_decision_says_no() -> None:
    blocks = _job_blocks(_workflow("ci.yml"))
    decide = blocks.pop("decide")
    assert "permissions:\n      contents: read\n      actions: read\n" in decide
    assert "fetch-depth: 0" in decide and "persist-credentials: false" in decide
    for name, block in blocks.items():
        # A failed or missing decision must run the tests, never skip them.
        assert (
            "    needs: decide\n    if: ${{ !cancelled() && !(needs.decide.result == 'success' "
            "&& needs.decide.outputs.full == 'false') }}\n"
        ) in block, name


def test_the_workflows_may_only_read_the_repository() -> None:
    for name in ("ci.yml", "light-checks.yml", "publish.yml"):
        assert "\npermissions:\n  contents: read\n\n" in _workflow(name).split("\njobs:\n")[0], name
    assert ": write" not in _workflow("ci.yml") + _workflow("light-checks.yml")


def test_the_light_checks_leave_out_exactly_the_listed_slow_files(monkeypatch) -> None:
    import run_portable_ci

    listed = (ROOT / "scripts" / "light_ci_slow_modules.txt").read_text(encoding="utf-8").splitlines()
    slow = [line for line in listed if not line.startswith("#")]
    assert len(slow) == len(set(slow)) and all(line.startswith("tests/test_") for line in slow)
    merge = ("tests/test_new_and_unlisted.py", *slow[:3])
    monkeypatch.setattr(run_portable_ci, "merge_test_modules", lambda: merge)
    assert run_portable_ci.light_test_modules() == merge[:1]
    for clash in ({"development_targets": ["tests/test_ci_evidence.py"]},
                  {"matrix_shard_index": 0, "matrix_shard_count": 8}):
        with pytest.raises(ValueError, match="light checks"):
            run_portable_ci.run(workers=1, timeout_seconds=60, light=True, **clash)


def test_pull_requests_get_the_light_checks_and_not_the_full_tests() -> None:
    full, light = _workflow("ci.yml"), _workflow("light-checks.yml")
    assert "pull_request" not in full.split("\njobs:\n")[0]
    assert light.startswith("name: Light checks\n\non:\n  pull_request:\n\npermissions:\n  contents: read\n")
    names = set().union(*(_job_names(*item) for item in _job_blocks(light).items()))
    assert names and all(name.startswith("Light: ") for name in names)
    assert names.isdisjoint(ci_evidence.expected_jobs())
    assert "continue-on-error" not in full + light
    assert light.count("actions/checkout@") == light.count("persist-credentials: false")


def test_the_light_checks_use_the_pins_of_the_full_tests() -> None:
    light = _workflow("light-checks.yml")
    pin = r"repository: (\S+)\n\s+ref: ([0-9a-f]{40})\n\s+path: (\S+)"
    full_job = _job_blocks(_workflow("ci.yml"))["pytest"]
    siblings = [row for row in re.findall(pin, full_job) if not row[0].endswith("/ANYsolid")]
    assert re.findall(pin, light) == siblings and len(siblings) == 4
    assert set(re.findall(r"uses: (\S+)", light)) <= set(re.findall(r"uses: (\S+)", _workflow("ci.yml")))


def test_publishing_checks_that_the_tests_really_ran() -> None:
    publish = _workflow("publish.yml")
    assert 'run: python scripts/ci_evidence.py release --sha "$SHA"' in publish
    assert publish.index("scripts/ci_evidence.py release") < publish.index("  license-gate:")

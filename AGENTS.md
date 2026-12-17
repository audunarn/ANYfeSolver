## Global working instructions

Before repository work, read `~/.codex/AGENTS.md` (on this workstation:
`C:/Users/AudunArnesenNyhus/.codex/AGENTS.md`). Apply its current global working
instructions together with the repository-specific instructions below. Follow
system/developer and current user instructions first; retain applicable local
engineering, qualification and execution constraints. If the global file is
unavailable, report that limitation rather than assuming its contents.

# ANY ecosystem working instructions

Read `ECOSYSTEM_GUIDE.md` and the canonical adopted philosophy at
`C:/Github/ANYopenSoft/governance/ECOSYSTEM_PHILOSOPHY.md` before substantial work.
Policy: `ANY_ECOSYSTEM_RISK_PROPORTIONATE_ENGINEERING_V1`, revision `2026-09-24.2`.
If the sibling checkout is unavailable, use the policy revision from ANYopenSoft
through the repository's normal documentation distribution; do not invent it.

Use one living task note, bounded end-to-end slices and risk-proportionate checks.
Keep scientific acceptance, release requirements, ownership, evidence and explicit
execution/resource restrictions intact. Existing active plans need a short
prospective transition note before procedural changes; policy adoption does not
consume, renew or bypass a frozen execution authority.

Decision-oriented investigation: before a substantial diagnostic batch, use the
existing living record to identify the question, competing explanations, bounded
experiment and how outcomes change the next action. Tie refinements, sweeps and
new reference tools to the principal uncertainty; interpret the combined evidence
and choose the next action rather than automatically repeating at greater cost.
This adds no registration, approval or reporting gate. Scientific acceptance
criteria and authority/resource limits remain unchanged; a spent diagnostic budget
does not prove formulation failure. See the canonical philosophy's
"Decision-oriented investigation" section.

## Who implements, reviews and accepts

- **Implementation** is done by the session or worker that owns the slice. One
  owner takes it from inspection through code, checks, documentation and repair of
  review findings.
- **Mistral is used only for external review, never to implement** (owner
  decision, 2026-11-24).
- **Independent review** comes from a different model family than the author. The
  author cannot supply the only required review of its own work. A review is
  evidence, not acceptance.
- **The owner decides** changes to physics, public compatibility, default
  formulations, scientific tolerances, qualification claims, governing
  architecture and execution authority.

## Working on a slice

- Inspect the status and diff before editing. Preserve uncommitted and concurrent
  work. Two writers never edit the same files at the same time.
- Give delegated work one bounded brief: repository root, read or edit, the
  expected outcome, owned files, contracts, protected evidence, resource limits,
  permitted checks and what to hand back. A read assignment does not authorize
  fixes.
- Workers do not start further workers, widen their ownership, change branches or
  history, commit, push or edit other repositories without explicit authority.
- Delegation does not multiply the task's numerical-job and concurrency limits or
  renew consumed authority. Do not run timed benchmarks at the same time as other
  numerical work.
- After an edit assignment, check the diff and the actual test output. An exit
  status or a plausible summary is not proof.
- Hand back: the working outcome, changed files, checks that were run, failures,
  open decisions and where the evidence is.
- Do not skip failing cases, tune physics or weaken a criterion to get a pass.
  Preserve historical failures and protected evidence.

## Files with recorded hashes

Many source files, guides and records have their SHA-256 or Git blob hash stored
in a source-identity file or a retained inventory. Search for a file's hash before
you edit or move it. A sealed source file may be changed with care: add a
successor record, tests and review. Do not rewrite an old record.

## Public names and guides

`docs/README.md` says how to add a public name or a guide.
`tests/test_documentation.py` checks the API page, links and examples.

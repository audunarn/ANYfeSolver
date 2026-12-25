# Known test failures

List: [`tests/known_failures.tsv`](../tests/known_failures.tsv). Gate:
[`scripts/known_failures.py`](../scripts/known_failures.py).

Rules: every entry has test id, reason, owner and date. The list may only
shrink. A new failure, or a listed id that passes, is skipped or does not run,
fails the gate. Nothing is deselected or retried by the gate.

A skip that is not recorded in [`tests/known_skips.txt`](../tests/known_skips.txt)
also fails the gate; adding a line to it is a reviewed change.

`scripts/known_failures.py` is also the pytest plugin that records the run: every
collected test, every setup, call and teardown report, and lost workers.

## Environment (Windows 11, AMD Ryzen 9 7950X)

This is the local merge-test environment. Hosted CI does not install anypostfe,
so the listed ids are skipped there and the gate does not apply to CI results.

- ANYfeSolver `b1fd37d28f717248b075f16d950400553499fdaf`, with `src` and
  `packages/results/src` on `PYTHONPATH`; native guard not built
- Sibling pins of the `pytest` job in `.github/workflows/ci.yml`, sources on
  `PYTHONPATH`: ANYgeometry `ebbe0e3b500a3f0cfcc62059c3dac4b0ac178b6c`,
  ANYmaterial `d8a233ef4c5e38d25dbba0eb20e6cfa8d44ec5a2`,
  ANYmesh `b6f7cf466865b1c4c34b8e5511ace97d00290f6c` (native built in place),
  ANYfileIO `fb11ea83656b427485f48fca9f7306c32658a672`
- `Q1M_ANYGEOMETRY_ROOT`, `Q1M_ANYMATERIAL_ROOT`, `Q1M_ANYMESH_ROOT`,
  `Q1M_ANYFILEIO_ROOT` set to those four checkouts
- CPython 3.14.2, numpy 2.4.6, scipy 1.17.1, pytest 9.0.3, pytest-xdist 3.8.0,
  numba 0.65.1, h5py 3.15.1, scikit-fem 12.0.2, anypostfe 0.1.3, anysolid 0.1.0,
  pypardiso 0.4.7, pywin32 311
- 1 BLAS thread, `OPENBLAS_CORETYPE=Haswell` and the other variables set by
  `run_portable_ci._worker_environment`; `RUNNER_TEMP` set
- The checkout must be at least three folders below the drive root (for example
  `C:\a\b\solver`): `run_e4_pl_burnin_gate._github_root` needs that, and four
  tests in `tests/test_e4_pl_burnin.py` fail in a shallower checkout
- The run script passes its pytest arguments as an `@file`, which needs pytest
  8.2 or later (the development dependency allows 8.0)

## Commands

From the repository root, with the environment above:

```bash
python scripts/run_known_failure_inventory.py /c/anyfesolver-run
```

The directory must be new. The script runs the whole inventory in one process
and applies the gate against the list on `origin/main`; add `--first-list` only
while `origin/main` has no list.

## What the gate does not check

Matching is by test id. A listed id that starts failing for a different reason
still passes.

The inventory keeps the `--deselect` arguments of the portable CI command
(`scripts/run_portable_ci.py`), so those ids are not covered by this gate. Tests
that skip unless explicitly enabled (for example the slow case in
`tests/test_general_contact_enriched_path.py`) are not covered either. The
standalone checker trusts its `--base-list` argument; use the run script, which
takes it from the local `origin/main` (fetch first).

## How the first list was built (2026-12-03/04)

1. One full run of `77b94912c` (main `b1fd37d28` plus the gate) through the run
   script, 5 h 12 min: 11 failed, 11592 passed, 329 skipped, 19 deselected.
2. Seven are listed: four `test_results_principal_output.py` cases (missing
   module) and three `test_namespace_neutral_deepcopy.py` cases, which pass when
   their module runs alone and so depend on the order of the full serial run.
3. Four are not listed: the `test_e4_pl_burnin.py` cases failed because that
   checkout was only two folders deep. The module passed 49 of 49 from
   `C:\w\kf\solverdeep` on the same commit.
4. `tests/known_skips.txt` holds the 329 skips of the run in 1.

Not shown: no full run has passed this gate as a whole. The run in 1 predates the
final gate code (its record has no lost-worker field; added empty it replays with
only the four burn-in ids as problems).

## Known intermittent tests, not listed

The buckling shift-invert test in `tests/test_forward_error_certification.py`
and `test_od13_cancel_mid_svd_is_prompt` in `tests/test_coupled_review_r5.py`
are known to fail intermittently. They are not listed, so the gate fails when
they do.

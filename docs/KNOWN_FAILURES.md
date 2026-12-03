# Known test failures

List: [`tests/known_failures.tsv`](../tests/known_failures.tsv). Gate:
[`scripts/known_failures.py`](../scripts/known_failures.py).

Rules: every entry has test id, reason, owner and date. The list may only
shrink. A new failure, or a listed id that passes, is skipped or does not run,
fails the gate. Nothing is deselected or retried by the gate.

## Environment (Windows 11, AMD Ryzen 9 7950X)

This is the local merge-test environment. Hosted CI does not install anypost,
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
  numba 0.65.1, h5py 3.15.1, scikit-fem 12.0.2, anypost 0.1.3, anysolid 0.1.0,
  pypardiso 0.4.7, pywin32 311
- 1 BLAS thread, `OPENBLAS_CORETYPE=Haswell` and the other variables set by
  `run_portable_ci._worker_environment`; `RUNNER_TEMP` set

## Commands

From the repository root, with the environment above:

```bash
python scripts/run_known_failure_inventory.py /c/anyfesolver-run
```

The directory must be new. The script runs the whole inventory in one process
and applies the gate against the list on `origin/main`; add `--first-list` only
while `origin/main` has no list. This script has not yet been used for a full
run.

## What the gate does not check

Matching is by test id. A listed id that starts failing for a different reason
still passes.

The inventory keeps the `--deselect` arguments of the portable CI command
(`scripts/run_portable_ci.py`), so those ids are not covered by this gate. Tests
that skip unless explicitly enabled (for example the slow case in
`tests/test_general_contact_enriched_path.py`) are not covered either. The
standalone checker trusts its `--base-list` argument; use the run script, which
takes it from the local `origin/main` (fetch first).

## How the first list was built (2026-12-03)

It is **derived, not from a full run of this tree**.

1. Full inventory of `e36cad255` (an earlier head, older sibling checkouts,
   `RUNNER_TEMP` and `Q1M_*` unset): 17 failures and 9 errors in 8 modules.
2. Those 8 modules were run on `b1fd37d28` with the pins above: 7 failures,
   128 passed, 2 skipped.
3. Three of the 7 (`test_e4_pl_burnin.py`) needed the `Q1M_*` roots; with them
   that module passed 49 of 49. The remaining 4 are listed.

Cross-check: the hosted `Tests` run 47088520920 on `b1fd37d28` is green. It
does not cover the ids hosted CI skips. A failure that appeared between the two
trees and only shows locally would not be in this list; the gate reports it as
new.

The 4 listed ids were run again on `b1fd37d28` with the final environment
above (their module alone) and failed.

## Known intermittent tests, not listed

The buckling shift-invert test in `tests/test_forward_error_certification.py`
and `test_od13_cancel_mid_svd_is_prompt` in `tests/test_coupled_review_r5.py`
are known to fail intermittently. They are not listed, so the gate fails when
they do.

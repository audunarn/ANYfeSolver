# Archived C++ experiment for S3 state serialization

**Decision on 30 December 2026 — keep the Python solver unchanged.** The C++ walk
reduced time spent encoding individual states by about 19–21%. None of the
three warm workflows met the study criterion of at least 5% median paired
saving and an improvement in every pair. These provisional Windows results
were collected under concurrent load on commit
`2a1016f56ab13a1fa98ec9743671de2fa5a9713e`.

This directory is a development archive. The package does not import the
adapter or build the extension. Nothing here changes solver defaults, the
state format, tolerances or qualification. There is no installed capability
or release claim.

## What was measured

| Workload | Python | C++ | Median paired saving | Range | Faster pairs |
|---|---:|---:|---:|---:|---:|
| S3 plastic preload and checkpoint resume | 2,578.71 ms | 2,579.64 ms | −0.05% | −0.17 to +0.25% | 1/4 |
| Layered V2D element, yield and restored trial | 12.24 ms | 11.83 ms | +2.45% | +0.78 to +5.50% | 4/4 |
| Mixed Q4/V2D nonlinear solve | 159.00 ms | 156.15 ms | +1.79% | −4.04 to +4.24% | 3/4 |

The V2D row measures a single element. Each workflow includes model creation,
the solve or element response, state handling and serialization. Validation
and interpreter startup were outside the timer. There was no separate
postprocessing stage or large-model trial.

| Final state encoded in isolation | Python per call | C++ per call | Median paired saving |
|---|---:|---:|---:|
| S3 | 280.95 µs | 229.39 µs | 18.78% |
| V2D | 119.42 µs | 95.46 µs | 20.24% |
| V2D from the mixed solve | 118.49 µs | 93.86 µs | 20.89% |

The [72 workflow measurements](benchmark/workflows.csv) and
[24 batches of 250 encodes](benchmark/encoding.csv) are in execution order.
Eight fresh single-threaded processes ran serially on logical CPU 2, with
OpenBLAS limited to one thread and Numba absent. Python ran first in pairs
0 and 2, C++ in 1 and 3. Case order reversed on alternate pairs. Sampled
host load ranged from 19.9% to 40.7%. Median peak process working sets were
157.73 MiB for Python and 157.88 MiB for C++.

For each case and process, retain repetition 0 separately and take the median
of repetitions 1 and 2. The displayed times are medians across processes.
Compute `100 × (1 − C++ time / Python time)` within each pair, then take the
median across the four pairs. The percentage can differ from the ratio of
the displayed times. The encoding batches used the final state only. CPU
time is coarse for the shortest cases. Wall time was the decision metric.

## What worked and what failed

The [C++ kernel](_state_walk.cpp) constructs an owned canonical tree for
exact built-ins, string-keyed dictionaries and exact native float64 or
int64 NumPy arrays. It normalizes signed zero and returns `NotImplemented`
for unsupported or nonfinite inputs and excessive depth. Python then
replays the original tree for the original error locations and callbacks.
The JSON encoder and integrity hash remain Python operations.

The [scoped adapter](candidate.py) worked for state checks and the V2D
element. **Both assembled models rejected the runtime replacement of
`canonical_json_bytes`** during model creation. Those refusals are retained
in [the evidence](benchmark/evidence.json). Do not use this adapter as a
solver integration or disable the guards.

The timings compare two disposable copies of the solver. The experimental
copy calls the same extension directly inside both state encoders at normal
module load. Only those two source files differed. Neither copy was installed
or committed. The guards still rejected runtime substitution in the C++ copy.
The direct integration was a separate experiment after review of the adapter.

All 72 workflows matched the Python reference. Checks included checkpoint
bytes, displacements, step records and reactions for S3, both element states
for the mixed solve, and forces, tangents and restored history for V2D.
The S3 path took 3, 3, 6 and 5 iterations over four distinct steps. The
resumed record repeats the first two. The mixed path took 3 and 3.

Separate untimed counts showed 800 native dispatches and 295 fallbacks in
1,095 S3 calls, 24 of 24 native for V2D and 62 of 62 for the mixed case.
Native counts indicate selection before encoding. They do not certify a
successful serialization. Python normalization entries including recursion
fell from 115,837 to 87,421, 1,368 to zero and 2,208 to 240 respectively.

## If revisiting the work

In a separate Python profile, canonical JSON occupied about 2.9% of S3
time, 17.1% of V2D and 2.5% of mixed. In S3, `_SecondOrderJet.__mul__`
and NumPy outer products accounted for 21.2% and 15.2% of exclusive
profiled time. Reprofile a representative model on an idle host first.
If those costs persist, investigate temporary arrays in the gradient and
Hessian calculations with independent derivative and tangent checks.

The [original staging code](benchmark/stage.py.txt), [workloads](benchmark/cases.py.txt)
and [trial code](benchmark/run.py.txt) are inert source snapshots. They
document how the benchmark was run, not a live test suite. The evidence
file records the build, selected flags, source and binary hashes, outcome
digests, dispatch counts and separate profile data. Hashes refer to the
original on-disk bytes, including line endings. Local paths, binaries,
complete source copies and process logs are excluded.

For a future authorized repeat, start with the recorded base in an isolated
checkout. Copy the three snapshots to an empty external directory, removing
the final `.txt` suffix. Use the original checkout root as the working
directory. Stage there with the external `stage.py`, which writes beside
itself. Provide the built extension directory and this archive directory
on `PYTHONPATH`. For each mode (`python`, then `cpp`), set `TEMP` to a
fresh external `verify-<mode>` directory beside the snapshots before
running `run.py verify <mode>`. The driver reads the saved Python oracle.
Use a new process and scratch directory for each `run.py time <mode> <pair>
<cpu>` and preserve stdout. Keep assertions enabled, fix `PYTHONHASHSEED=0`,
check effective affinity and thread limits, and follow current execution
authority. Timing permission for the original loaded run does not carry over.

## Checking the archived prototype

The original 45 focused checks passed without skips. They cover per-case
eligibility, depths 99–101, encoding options and bytes, state seals, error
replay, scope restoration and the build record. Use standard GIL-enabled
CPython 3.14 on Windows with development dependencies, setuptools and
MSVC C++17 in a disposable PowerShell session at the checkout root.

```powershell
$root = (Get-Location).Path
$out = Join-Path ([IO.Path]::GetTempPath()) ("s3-walk-" + [guid]::NewGuid())
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
python -B "$root/scripts/cpp_state_dev/build.py" --output-dir $out
if ($LASTEXITCODE) { throw "Build failed" }
$env:PYTHONPATH = "$out/lib;$root/src;$root/packages/results/src;$env:PYTHONPATH"
python -B -m pytest -p no:cacheprovider -q -s `
    scripts/cpp_state_dev/check_state_walk.py `
    scripts/cpp_state_dev/check_initialized_state.py
```

Use a single interpreter with stable inputs and no concurrent mutation or
custom instrumentation. The manifest test expects exactly one compiler
and one linker command on the build machine. The record handles the tested
MSVC response-file form and omits SDK search paths, transitive headers and
wrapper internals. The kernel caches the int64 dtype as well as float64,
despite the shorter header comment. A future production proposal would need
its own source-identity review, guard integration and installed verification.

"""Coupled route: regression tests for review round 5 (GPT 6.2 Astra) under owner decision OD13: the
certificate SVD runs in a short-lived child process (docs/SOLID_COUPLING.md, "Certificate SVD process").
Each test names its finding; the fails-on-a884ef8f8 evidence is in the commit message."""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import types

import numpy as np
import pytest
from scipy import sparse

pytest.importorskip('skfem')
pytest.importorskip('anysolid')

from anyfesolver import BoundaryCondition  # noqa: E402
from anyfesolver import _coupled_certificate as cc  # noqa: E402
from anyfesolver import solid_coupling as sc  # noqa: E402
from anyfesolver.boundary import LoadCase  # noqa: E402
from test_coupled_review_r1 import flushing, refused, small, solve  # noqa: E402
from test_coupled_review_r2 import rounding  # noqa: E402


def _blas_threads():
    from threadpoolctl import threadpool_info
    return [p['num_threads'] for p in threadpool_info() if p['user_api'] == 'blas']


def _matrix(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    return np.ascontiguousarray(a + a.T)


# --- Process helpers (Windows: Toolhelp snapshot; the PIDs are this test process's own children) ----------

def _children(pid):
    """PIDs whose parent is ``pid`` (Windows Toolhelp snapshot)."""
    if sys.platform != 'win32':
        pytest.skip('process inspection uses the Windows Toolhelp API')
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_void_p), ('th32ModuleID', wintypes.DWORD),
                    ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                    ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD), ('szExeFile', ctypes.c_char * 260)]
    kernel = ctypes.windll.kernel32
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    entry = Entry()
    entry.dwSize = ctypes.sizeof(Entry)
    found = []
    ok = kernel.Process32First(snapshot, ctypes.byref(entry))
    while ok:
        if entry.th32ParentProcessID == pid:
            found.append(int(entry.th32ProcessID))
        ok = kernel.Process32Next(snapshot, ctypes.byref(entry))
    kernel.CloseHandle(snapshot)
    return found


def _descendants(pid):
    out, todo = [], [pid]
    while todo:
        for child in _children(todo.pop()):
            out.append(child)
            todo.append(child)
    return out


def _alive(pid):
    from ctypes import wintypes
    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = wintypes.DWORD()
    kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return code.value == 259                                   # STILL_ACTIVE


def _all_gone(pids, wait=10.0):
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.1)
    return False


@contextlib.contextmanager
def _capture_reports(monkeypatch):
    """Record the worker's diagnostic report of every certificate run (the production function is
    wrapped, not replaced; OD14: the worker runs the whole certificate)."""
    reports = []
    original = cc._run_worker

    def wrapped(*args, **kwargs):
        decoded, report = original(*args, **kwargs)
        reports.append(report)
        return decoded, report
    monkeypatch.setattr(cc, '_run_worker', wrapped)
    yield reports


def _certificate_run(A, cancel=None):
    """The worker's certificate of the dense matrix A (as canonical CSR): (sigma_max, sigma_min,
    condition_upper_bound) bit patterns and the worker's report."""
    decoded, report = cc._run_worker(sparse.csr_matrix(A), None, mode='certificate', raw_load_zero=False,
                                     memory_limit=None, cancel=cancel)
    c = decoded['certificate']
    return tuple(cc._bits_of(c[k]) for k in ('sigma_max', 'sigma_min', 'condition_upper_bound')), report


def _one_thread(report):
    return report is not None and report.get('threads_before') == [1] and report.get('threads_after') == [1] \
        and report.get('fp_before') is None and report.get('fp_after') is None


# --- r5 #1 (P1): parent hooks and thread scopes cannot reach the certificate SVD -----------------------------

def _in_numpy_svd_from_certificate(frame):
    return (frame.f_code.co_name == 'svd' and 'linalg' in frame.f_code.co_filename
            and frame.f_back is not None and frame.f_back.f_code.co_name == '_svd_values')


def test_r5_1_profile_hook_four_threads_at_the_svd_does_not_reach_it(monkeypatch):
    """The reviewer's schedule, reduced: a same-thread profile hook sets both BLAS pools to four threads
    (threadpoolctl directly) when the certificate's SVD is entered (NumPy's svd called from the
    certificate in process, or the worker run) and restores them when it returns. Any SVD the parent
    runs there must see one thread, and the worker must report one thread."""
    from threadpoolctl import threadpool_limits
    stack = contextlib.ExitStack()
    parent_svd_threads = []

    def at_svd(frame):
        return frame.f_code.co_name == '_run_worker' or _in_numpy_svd_from_certificate(frame)

    def profile(frame, event, arg):
        if event == 'call' and at_svd(frame):
            stack.enter_context(threadpool_limits(limits=4, user_api='blas'))
            if frame.f_code.co_name == 'svd':
                parent_svd_threads.append(_blas_threads())
        elif event == 'return' and at_svd(frame):
            stack.close()
    model, grid, removed, prepared, case, box = small()
    reference = solve(model, prepared, removed, box, case)
    before = _blas_threads()
    with _capture_reports(monkeypatch) as reports:
        sys.setprofile(profile)
        try:
            result = solve(model, prepared, removed, box, case)
        finally:
            sys.setprofile(None)
            stack.close()
    assert all(set(t) == {1} for t in parent_svd_threads), parent_svd_threads
    assert reports and all(_one_thread(r) for r in reports), reports
    assert _blas_threads() == before
    assert np.array_equal(result.shell_displacements.values, reference.shell_displacements.values)


def test_r5_1_parent_four_thread_scopes_do_not_reach_the_worker(monkeypatch):
    """A four-thread limit in the parent (threadpoolctl on this thread, native_thread_scope(4) held on
    another thread for the whole solve) leaves the worker's verified environment and its result unchanged."""
    from threadpoolctl import threadpool_limits
    from anyfesolver.threading_policy import native_thread_scope
    A = _matrix(200)
    baseline, base_report = _certificate_run(A)
    assert _one_thread(base_report)
    with threadpool_limits(limits=4, user_api='blas'):
        assert set(_blas_threads()) == {4}
        sigma, report = _certificate_run(A)
    assert _one_thread(report)
    assert sigma == baseline
    model, grid, removed, prepared, case, box = small()
    reference = solve(model, prepared, removed, box, case)
    holding, release = threading.Event(), threading.Event()

    def other():
        with native_thread_scope(4, phase='r5-other-thread'):
            holding.set()
            release.wait(120)
    worker = threading.Thread(target=other, daemon=True)
    worker.start()
    assert holding.wait(30)
    try:
        with _capture_reports(monkeypatch) as reports:
            with threadpool_limits(limits=4, user_api='blas'):
                result = solve(model, prepared, removed, box, case)
    finally:
        release.set()
        worker.join(30)
    assert reports and all(_one_thread(r) for r in reports), reports
    assert np.array_equal(result.shell_displacements.values, reference.shell_displacements.values)


@pytest.mark.parametrize('mode', ['down', 'flush'])
def test_r5_1_parent_fp_environment_does_not_reach_the_worker(mode):
    """Directed rounding or FTZ/DAZ in the parent thread does not reach the worker: it verifies its own
    environment and returns bit-identical singular values."""
    A = _matrix(200, seed=1)
    baseline, base_report = _certificate_run(A)
    with (rounding(0x100) if mode == 'down' else flushing()):
        sigma, report = _certificate_run(A)
    assert _one_thread(report), report
    def verified(r):                        # the report without its timings and memory figures
        return {k: v for k, v in r.items() if not k.startswith(('seconds_', 'peak_'))}
    assert verified(report) == verified(base_report)
    assert sigma == baseline


def test_r5_1_parent_reader_joining_a_child_solve_proceeds():
    """Formerly r4 P2: a parent holding a default native scope and joining a solve on another thread. The
    certificate takes no coordinator scope any more, so the solve finishes (hard timeout 60 s)."""
    from anyfesolver.threading_policy import native_thread_scope
    model, grid, removed, prepared, case, box = small()
    outcome = {}

    def child():
        try:
            outcome['result'] = solve(model, prepared, removed, box, case)
        except BaseException as exc:  # noqa: BLE001
            outcome['error'] = exc
    thread = threading.Thread(target=child, daemon=True)
    with native_thread_scope(None, phase='r5-parent'):
        thread.start()
        thread.join(60)
        hung = thread.is_alive()
    thread.join(180)
    assert not hung, 'the child solve waited for the parent reader'
    assert 'result' in outcome, outcome


# --- OD13: the worker verifies its own environment and starts isolated --------------------------------------

def test_od13_worker_refuses_more_than_one_blas_thread(monkeypatch):
    """The worker's own check: with OPENBLAS_NUM_THREADS=4 in its environment it refuses blas_threads."""
    original = cc._svd_worker_environment
    monkeypatch.setattr(cc, '_svd_worker_environment', lambda: dict(original(), OPENBLAS_NUM_THREADS='4'))
    S = sparse.csr_matrix(np.diag([4.0, 2.0, 1.0]))
    error = refused('COUPLED_UNCERTIFIED', cc._certify_solve_matrix, S, reason='blas_threads')
    report = error.diagnostics.get('worker_report')
    assert report is not None and report.get('threads_start') == [4], report


def test_od13_worker_refuses_without_threadpoolctl(monkeypatch, tmp_path):
    """threadpoolctl not importable in the worker: the thread count cannot be verified, so it refuses."""
    # Review r8: the parent sends the RECORD-checked bytes of the installed threadpoolctl and the child
    # runs exactly those; the seam is the bytes sent (sys.modules no longer selects the file).
    from _coupled_worker_patch import patch_threadpoolctl
    patch_threadpoolctl(monkeypatch, cc, "raise ImportError('blocked for the test')\n")
    S = sparse.csr_matrix(np.diag([4.0, 2.0, 1.0]))
    refused('COUPLED_UNCERTIFIED', cc._certify_solve_matrix, S, reason='blas_threads')


def test_od13_worker_refuses_another_numpy(monkeypatch, tmp_path):
    original = cc._svd_worker_command
    monkeypatch.setattr(cc, '_svd_worker_command', lambda *args: original()[:4] + [str(tmp_path)] + original()[5:])
    S = sparse.csr_matrix(np.diag([4.0, 2.0, 1.0]))
    error = refused('COUPLED_UNCERTIFIED', cc._certify_solve_matrix, S, reason='svd_worker')
    assert error.diagnostics['worker_failure'] == 'environment'


def test_od13_worker_loads_no_site_customisation_or_python_variables(monkeypatch, tmp_path):
    """sitecustomize, usercustomize, a .pth file and PYTHONSTARTUP on the parent's PYTHONPATH and in its
    environment never run in the worker; it starts isolated with the minimal environment."""
    marker = tmp_path / 'ran.txt'
    payload = f"open({str(marker)!r}, 'a').write(__name__ + '\\n')\n"
    for name in ('sitecustomize.py', 'usercustomize.py', 'startup.py'):
        (tmp_path / name).write_text(payload)
    (tmp_path / 'evil.pth').write_text(f"import os; open({str(marker)!r}, 'a').write('pth\\n')\n")
    monkeypatch.setenv('PYTHONPATH', str(tmp_path) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    monkeypatch.setenv('PYTHONSTARTUP', str(tmp_path / 'startup.py'))
    monkeypatch.setenv('PYTHONUSERBASE', str(tmp_path))
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '4')
    monkeypatch.setenv('LC_CTYPE', 'POSIX')
    monkeypatch.setenv('ANY_PARENT_ONLY_CANARY', '1')
    given = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    if sys.platform == 'win32' and os.environ.get('SYSTEMROOT'):
        given['SYSTEMROOT'] = os.environ['SYSTEMROOT']
    launched = []
    initialise = subprocess.Popen.__init__

    def recording(self, *args, **kwargs):
        launched.append(kwargs.get('env'))
        return initialise(self, *args, **kwargs)

    # The environment each launch really passes to the operating system, not what the helper would return.
    monkeypatch.setattr(subprocess.Popen, '__init__', recording)
    sigma, report = _certificate_run(_matrix(50))
    assert launched == [given]
    assert _one_thread(report)
    assert not marker.exists(), marker.read_text()
    assert report['isolated'] == 1 and report['no_site'] == 1 and report['site_loaded'] is False
    assert report['sitecustomize_loaded'] is False
    allowed = {'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'SYSTEMROOT', '__PYVENV_LAUNCHER__'}
    if sys.platform.startswith('linux') and 'LC_CTYPE' in report['environment_keys']:
        # It was not passed (above), so only CPython's C-locale coercion (PEP 538) or the worker can have set it.
        # The report holds names only, so a second launch runs the same file as __main__ (its own main block
        # included) and records the value before its first line, every write to it and the value at exit.
        seen = tmp_path / 'lc_ctype.json'
        observer = textwrap.dedent(f"""
            import atexit, json, os, runpy, sys
            first, writes = os.environ.get('LC_CTYPE'), []

            def audit(event, args):
                if event in ('os.putenv', 'os.unsetenv') and os.fsdecode(args[0]) == 'LC_CTYPE':
                    writes.append(event)

            def save():
                with open({str(seen)!r}, 'w') as out:
                    json.dump([first, writes, os.environ.get('LC_CTYPE')], out)

            atexit.register(save)
            sys.addaudithook(audit)
            sys.argv = sys.argv[1:]
            runpy.run_path(sys.argv[0], run_name='__main__')
        """)
        production = cc._svd_worker_command

        def observed(*args):
            command = production(*args)
            return command[:3] + ['-c', observer] + command[3:]

        with monkeypatch.context() as patched:
            patched.setattr(cc, '_svd_worker_command', observed)
            assert _certificate_run(_matrix(50))[1]['environment_keys'] == report['environment_keys']
        assert launched == [given, given]
        assert json.loads(seen.read_text()) == ['C.UTF-8', [], 'C.UTF-8']
        allowed.add('LC_CTYPE')
    assert set(report['environment_keys']) <= allowed, report['environment_keys']
    command = cc._svd_worker_command()
    assert command[0] == sys.executable and command[1:3] == ['-I', '-S']


# --- OD13: cancellation terminates this solve's own worker ------------------------------------------------------

def test_od13_cancel_during_the_worker_terminates_it_and_leaves_no_process():
    """The route's cancellation flag turns True once the worker exists (it is polled while the worker
    runs). The solve refuses COUPLED_CANCELLED; the worker and the interpreter it started are gone."""
    model, grid, removed, prepared, case, box = small()
    seen = []

    def cancel():
        children = _descendants(os.getpid())
        if children:
            seen.extend(children)
            return True
        return False
    refused('COUPLED_CANCELLED', solve, model, prepared, removed, box, case, cancel=cancel)
    assert seen, 'the cancellation was never polled while the worker ran'
    assert _all_gone(seen), [p for p in seen if _alive(p)]


def test_od13_cancel_mid_svd_is_prompt(monkeypatch):
    """A cancellation during the 2000 x 2000 worker run refuses promptly; the worker's process tree is gone.

    The cancel fires at the first poll after this run's worker is launched (its Popen handle, recorded at
    launch), not after a fixed wall time: on a fast runner the whole SVD can finish inside a fixed delay, and
    the old test then failed with DID NOT RAISE (#95, #96 CI). The first poll in the result loop comes before
    any collect, so the cancel always fires. Without a hook in the worker the test cannot prove the SVD itself
    had started (neither could the 1 s guess); `alive` records that the worker was still running, which is
    the normal case. The refusal must come within 10 s of the cancel, and the whole worker tree (re-scanned,
    so an interpreter started late by a venv launcher is included) must be gone within 10 s after it."""
    if sys.platform != 'win32':
        pytest.skip('process inspection uses the Windows Toolhelp API')
    A = _matrix(2000, seed=2)
    workers, fired, alive = [], [], []
    initialise = subprocess.Popen.__init__

    def recording(self, *args, **kwargs):
        initialise(self, *args, **kwargs)
        workers.append(self)

    def cancel():
        if workers:
            alive.append(workers[0].poll() is None)
            fired.append(time.monotonic())
            raise cc._refuse('COUPLED_CANCELLED', None, 'test cancellation')
    monkeypatch.setattr(subprocess.Popen, '__init__', recording)
    with pytest.raises(cc.CoupledSolveError) as info:
        cc._certify_solve_matrix(sparse.csr_matrix(A), cancel=cancel)
    refused_at = time.monotonic()
    assert len(workers) == 1, workers
    assert fired, (info.value.code, getattr(info.value, 'diagnostics', None))
    assert info.value.code == 'COUPLED_CANCELLED'
    assert refused_at - fired[0] < 10.0, refused_at - fired[0]
    root, deadline = workers[0].pid, refused_at + 10.0
    _assert_tree_gone(root, deadline)


def _assert_tree_gone(root, deadline):
    """The process ``root`` and every descendant are gone by ``deadline`` (re-scanned each 0.1 s, so a
    child started late, e.g. a venv launcher's interpreter, is included; Toolhelp keeps an orphan's parent
    pid). An observation made after the deadline does not count."""
    tree = set()
    while True:
        tree.update([root], _descendants(root))
        left = sorted(p for p in tree if _alive(p))
        if not left:                               # re-scan: a child started just before the root exited
            tree.update(_descendants(root))
            left = sorted(p for p in tree if _alive(p))
        now = time.monotonic()                     # after the scan: a late observation does not count
        assert now <= deadline, left
        if not left:
            return
        time.sleep(0.1)


def test_od13_cancel_during_a_long_worker_run_is_prompt(monkeypatch):
    """A cancellation 0.5 s into a worker run that cannot finish by itself (a 60 s sleep in place of the
    SVD) refuses within 10 s, and the worker tree is gone within 10 s after: the poll keeps running for the
    whole worker run, not only once after launch: the first post-launch poll must return without
    cancelling, so only a later poll can deliver the refusal (Codex r3, r4 on the od13 rewrite)."""
    if sys.platform != 'win32':
        pytest.skip('process inspection uses the Windows Toolhelp API')
    monkeypatch.setattr(cc, '_svd_worker_command',
                        lambda *args: [sys.executable, '-I', '-S', '-c', 'import time; time.sleep(60)'])
    workers, fired, passed = [], [], []
    initialise = subprocess.Popen.__init__

    def recording(self, *args, **kwargs):
        initialise(self, *args, **kwargs)
        workers.append((self, time.monotonic()))

    def cancel():
        if not workers:
            return
        if not passed or time.monotonic() - workers[0][1] < 0.5:
            passed.append(time.monotonic())        # at least one post-launch poll returns without cancelling
            return
        assert workers[0][0].poll() is None         # the sleep cannot have ended
        fired.append(time.monotonic())
        raise cc._refuse('COUPLED_CANCELLED', None, 'test cancellation')
    monkeypatch.setattr(subprocess.Popen, '__init__', recording)
    S = sparse.csr_matrix(np.diag([4.0, 2.0, 1.0]))
    with pytest.raises(cc.CoupledSolveError) as info:
        cc._certify_solve_matrix(S, cancel=cancel)
    refused_at = time.monotonic()
    assert len(workers) == 1 and fired, (info.value.code, getattr(info.value, 'diagnostics', None))
    assert info.value.code == 'COUPLED_CANCELLED'
    assert refused_at - workers[0][1] < 10.5, refused_at - workers[0][1]   # from launch: polls kept coming
    _assert_tree_gone(workers[0][0].pid, refused_at + 10.0)


def test_od13_worker_timeout_refuses_and_terminates(monkeypatch):
    monkeypatch.setattr(cc, '_SVD_WORKER_TIMEOUT_SECONDS', 1.0)
    monkeypatch.setattr(cc, '_svd_worker_command',
                        lambda *args: [sys.executable, '-I', '-S', '-c', 'import time; time.sleep(60)'])
    seen = []
    original_poll = cc._poll

    def cancel():
        seen.extend(_descendants(os.getpid()))
    S = sparse.csr_matrix(np.diag([4.0, 2.0, 1.0]))
    error = refused('COUPLED_UNCERTIFIED', cc._certify_solve_matrix, S, cancel=cancel, reason='svd_worker')
    assert error.diagnostics['worker_failure'] == 'timeout'
    assert seen and _all_gone(seen)
    assert cc._poll is original_poll


# --- OD13: a crash or bad output in the worker refuses -----------------------------------------------------------

_SCRIPT = textwrap.dedent('''
    import json, math, os, struct, sys
    out = sys.stdout.buffer
    def bits(x):
        return struct.unpack('<Q', struct.pack('<d', x))[0]
    def reply(obj, sections=(), code=0, tail=b'', counts=None):
        obj = dict(obj, sections=counts if counts is not None else [[n, len(b)] for n, b in sections])
        body = json.dumps(obj).encode()
        out.write(b'ANYCRR02' + struct.pack('<Q', len(body)) + body + b''.join(b for _, b in sections) + tail)
        out.flush()
        sys.exit(code)
    def cert(drop=(), **changes):
        c = dict(matrix='kkt_stored', size=3, method='power_of_two_ruiz_dense_svd',
                 condition_limit=bits(1e-6 / 2.0 ** -52), condition_number=bits(1.0),
                 condition_upper_bound=bits(1.0000000001), equilibration_sweeps=0, accepted=True, reason=None,
                 sigma_max=bits(1.0), sigma_min=bits(1.0), svd_error_constant=1000,
                 svd_error_alpha=bits(3000 * 2.0 ** -52), svd_error_bound=bits(1e-12))
        c.update(changes)
        for key in drop:
            c.pop(key)
        return c
    SHIFTS = struct.pack('<3q', 0, 0, 0)
    {body}
''')

_OK = "reply({{'verdict': 'certificate', 'certificate': cert()}}, [('shifts', SHIFTS)])"
_SVD_KEYS = "('sigma_max', 'sigma_min', 'svd_error_constant', 'svd_error_alpha', 'svd_error_bound')"
_UNCERTIFIED = ('COUPLED_UNCERTIFIED', 'svd_worker')

_CASES = {
    'exit7': ('sys.exit(7)', _UNCERTIFIED),
    'crash': ("raise RuntimeError('worker crash')", _UNCERTIFIED),
    'silent_ok_exit': ('sys.exit(0)', _UNCERTIFIED),
    'short': ("reply({{'verdict': 'certificate', 'certificate': cert()}}, [('shifts', SHIFTS[:16])])", _UNCERTIFIED),
    'long': ("reply({{'verdict': 'certificate', 'certificate': cert()}}, [('shifts', SHIFTS)], tail=b'x')",
             _UNCERTIFIED),
    'lying_count': ("reply({{'verdict': 'certificate', 'certificate': cert()}}, [('shifts', SHIFTS)], "
                    "counts=[['shifts', 32]])", _UNCERTIFIED),
    'wrong_size': ("reply({{'verdict': 'certificate', 'certificate': cert(size=4)}}, [('shifts', SHIFTS)])",
                   _UNCERTIFIED),
    'json_float': ("reply({{'verdict': 'certificate', 'certificate': cert(condition_number=1.5)}}, "
                   "[('shifts', SHIFTS)])", _UNCERTIFIED),
    'nan_sigma': ("reply({{'verdict': 'certificate', 'certificate': cert(sigma_min=bits(math.nan))}}, "
                  "[('shifts', SHIFTS)])", _UNCERTIFIED),
    'inf_sigma': ("reply({{'verdict': 'certificate', 'certificate': cert(sigma_max=bits(math.inf))}}, "
                  "[('shifts', SHIFTS)])", _UNCERTIFIED),
    'accepted_above_limit': ("reply({{'verdict': 'certificate', 'certificate': cert(condition_upper_bound="
                             "bits(1e10))}}, [('shifts', SHIFTS)])", _UNCERTIFIED),
    'accepted_with_reason': ("reply({{'verdict': 'certificate', 'certificate': cert(reason='condition_above_limit')}}, "
                             "[('shifts', SHIFTS)])", _UNCERTIFIED),
    'unknown_reason': ("reply({{'verdict': 'certificate', 'certificate': cert(accepted=False, reason='made_up')}}, "
                       "[('shifts', SHIFTS)])", _UNCERTIFIED),
    'unknown_key': ("reply({{'verdict': 'certificate', 'certificate': cert(extra=1)}}, [('shifts', SHIFTS)])",
                    _UNCERTIFIED),
    'accepted_without_shifts': ("reply({{'verdict': 'certificate', 'certificate': cert()}})", _UNCERTIFIED),
    'huge_shift': ("reply({{'verdict': 'certificate', 'certificate': cert()}}, "
                   "[('shifts', struct.pack('<3q', 0, 1 << 40, 0))])", _UNCERTIFIED),
    'unknown_verdict': ("reply({{'verdict': 'accept_all', 'certificate': cert()}}, [('shifts', SHIFTS)])",
                        _UNCERTIFIED),
    'accept_in_certificate_mode': ("reply({{'verdict': 'accept', 'certificate': cert()}}, [('shifts', SHIFTS)])",
                                   _UNCERTIFIED),
    'ok_nonzero_exit': ("reply({{'verdict': 'certificate', 'certificate': cert()}}, [('shifts', SHIFTS)], code=1)",
                        _UNCERTIFIED),
    'garbage': ("out.write(b'\\x00' * 34); out.flush()", _UNCERTIFIED),
    'unknown_environment': ("reply({{'verdict': 'environment', 'reason': 'something'}}, code=3)", _UNCERTIFIED),
    'environment_exit_0': ("reply({{'verdict': 'environment', 'reason': 'blas_threads'}}, code=0)", _UNCERTIFIED),
    'refuse_unknown_code': ("reply({{'verdict': 'refuse', 'code': 'COUPLED_OK', 'reason': 'equation_cap', "
                            "'message': 'm'}})", _UNCERTIFIED),
    'refuse_wrong_reason': ("reply({{'verdict': 'refuse', 'code': 'COUPLED_TOO_LARGE', 'reason': 'zero_row', "
                            "'message': 'm'}})", _UNCERTIFIED),
    'refuse_coded': ("reply({{'verdict': 'refuse', 'code': 'COUPLED_TOO_LARGE', 'reason': 'equation_cap', "
                     "'message': 'capped'}})", ('COUPLED_TOO_LARGE', 'equation_cap')),
    'memory': ("reply({{'verdict': 'memory'}}, code=4)", ('COUPLED_TOO_LARGE', 'memory_error')),
    'memory_exit_0': ("reply({{'verdict': 'memory'}}, code=0)", _UNCERTIFIED),
    'killed': ('import os; os._exit(9)', _UNCERTIFIED),
}


@pytest.mark.parametrize('case', sorted(_CASES))
def test_od13_bad_worker_output_refuses(monkeypatch, case):
    """OD14 wire format: every malformed or inconsistent reply refuses (svd_worker); a well-formed coded
    refusal or MemoryError keeps its code."""
    body, (code, reason) = _CASES[case]
    script = _SCRIPT.format(body=body.format())
    monkeypatch.setattr(cc, '_svd_worker_command', lambda *args: [sys.executable, '-I', '-S', '-c', script])
    S = sparse.csr_matrix(np.diag([4.0, 2.0, 1.0]))
    refused(code, cc._certify_solve_matrix, S, reason=reason)


def test_od13_worker_linalg_failure_is_a_numerical_failure(monkeypatch):
    body = ("reply({{'verdict': 'certificate', 'certificate': cert(drop=" + _SVD_KEYS +
            ", accepted=False, reason='numerical_failure:LinAlgError')}}, [('shifts', SHIFTS)])")
    script = _SCRIPT.format(body=body.format())
    monkeypatch.setattr(cc, '_svd_worker_command', lambda *args: [sys.executable, '-I', '-S', '-c', script])
    certificate = cc._certify_solve_matrix(sparse.csr_matrix(np.diag([4.0, 2.0, 1.0])))
    assert certificate['accepted'] is False and certificate['reason'] == 'numerical_failure:LinAlgError'


def test_od13_worker_linalg_failure_in_the_real_worker(monkeypatch):
    from _coupled_worker_patch import patch_worker

    patch_worker(monkeypatch, cc, '''
        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError('SVD did not converge')
        np.linalg.svd = fail''')
    certificate = cc._certify_solve_matrix(sparse.csr_matrix(np.diag([4.0, 2.0, 1.0])))
    assert certificate['accepted'] is False and certificate['reason'] == 'numerical_failure:LinAlgError'


def test_od13_valid_worker_record_is_accepted(monkeypatch):
    """Control for the cases above: a well-formed record from the same harness is used as is."""
    script = _SCRIPT.format(body=_OK.format())
    monkeypatch.setattr(cc, '_svd_worker_command', lambda *args: [sys.executable, '-I', '-S', '-c', script])
    certificate = cc._certify_solve_matrix(sparse.csr_matrix(np.eye(3)))
    assert certificate['accepted'] is True and certificate['sigma_max'] == 1.0 == certificate['sigma_min']


_REFERENCE_SVD_CHILD = textwrap.dedent('''
    import json, os, sys
    n, numpy_parent, threadpoolctl_parent = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    # Appended, as the worker's finder is: the standard library always resolves first.
    sys.path += [numpy_parent] + ([threadpoolctl_parent] if threadpoolctl_parent != numpy_parent else [])
    import numpy as np
    from threadpoolctl import threadpool_info
    root = os.path.normcase(os.path.dirname(os.path.abspath(np.__file__)))
    numpy_dirs = (root + os.sep, root + '.libs' + os.sep)

    def threads():
        pools = [p for p in threadpool_info() if p['user_api'] == 'blas']
        own = [p for p in pools if os.path.normcase(str(p.get('filepath', ''))).startswith(numpy_dirs)]
        return [p['num_threads'] for p in pools], [p['num_threads'] for p in own]
    A = np.frombuffer(sys.stdin.buffer.read(), dtype='<f8').reshape(n, n).copy()
    before = threads()
    sigma = np.linalg.svd(A, compute_uv=False)
    after = threads()
    sys.stdout.write(json.dumps({'sigma': sigma.astype('<f8').tobytes().hex(),
                                 'threads_before': before[0], 'numpy_pool_threads_before': before[1],
                                 'threads_after': after[0], 'numpy_pool_threads_after': after[1],
                                 'numpy_file': np.__file__, 'numpy_version': np.__version__}))
''')


def _one_thread_reference_svd(equilibrated):
    """NumPy's one-thread SVD of the equilibrated matrix, computed in a fresh ``-I -S`` interpreter
    (item 6, 2026-12-01): threadpoolctl limits are process-global, so an in-process reference can be
    switched to N threads by any other thread of this process. The child gets the certificate worker's
    own environment (one BLAS/OpenMP/MKL thread, nothing else inherited, so no OPENBLAS_CORETYPE or
    similar) and imports NumPy and threadpoolctl from the directories this process loaded them from.
    Returns (singular values, provenance); the child must load this process's NumPy and report NumPy's
    own BLAS pool, and every BLAS pool, at one thread before and after its SVD."""
    import threadpoolctl
    n = equilibrated.shape[0]
    numpy_parent = os.path.dirname(os.path.dirname(os.path.abspath(np.__file__)))
    threadpoolctl_parent = os.path.dirname(os.path.abspath(threadpoolctl.__file__))
    done = subprocess.run([sys.executable, '-I', '-S', '-c', _REFERENCE_SVD_CHILD, str(n), numpy_parent,
                           threadpoolctl_parent],
                          input=np.ascontiguousarray(equilibrated, dtype='<f8').tobytes(),
                          capture_output=True, timeout=300, env=cc._svd_worker_environment())
    assert done.returncode == 0, done.stderr.decode(errors='replace')[-2000:]
    record = json.loads(done.stdout)
    sigma = np.frombuffer(bytes.fromhex(record.pop('sigma')), dtype='<f8')
    provenance = dict(record, source='child')
    assert os.path.normcase(os.path.abspath(record['numpy_file'])) == \
        os.path.normcase(os.path.abspath(np.__file__)) and record['numpy_version'] == np.__version__, provenance
    for stage in ('before', 'after'):
        assert record[f'numpy_pool_threads_{stage}'] and set(record[f'threads_{stage}']) == {1}, provenance
    return sigma, provenance


def _hex_bits(value):
    return format(cc._bits_of(float(value)), '016x')


def _check_worker_matches_one_thread_svd(n=300, seed=3):
    """The worker's certificate and the one-thread reference SVD of the same equilibrated matrix agree
    bit for bit. On a mismatch the message records both bit patterns, the reference's provenance and
    this process's BLAS thread counts (item 6, 2026-12-01: a past failure left no values)."""
    from anyfesolver import _coupled_certificate_math as m
    S = sparse.csr_matrix(_matrix(n, seed=seed))
    certificate = cc._certify_solve_matrix(S)
    equilibrated, shifts = m.equilibrate(np.array(S.toarray(), dtype=float), m.new_certificate(n))
    local, provenance = _one_thread_reference_svd(equilibrated)
    assert np.array_equal(certificate['shifts'], shifts)
    worker_bits = (_hex_bits(certificate['sigma_max']), _hex_bits(certificate['sigma_min']))
    reference_bits = (_hex_bits(local[0]), _hex_bits(local[-1]))
    assert worker_bits == reference_bits, (
        f'worker (sigma_max, sigma_min) bits {worker_bits} != one-thread reference {reference_bits}; '
        f'reference {provenance}; this process BLAS threads {_blas_threads()}')


def test_od13_worker_matches_in_process_svd_bits():
    """The worker's singular values are bit-identical to NumPy's one-thread SVD of the same equilibrated
    matrix (OD14: the worker equilibrates too)."""
    _check_worker_matches_one_thread_svd()


def test_od13_svd_bits_reference_is_not_reached_by_a_parent_blas_scope():
    """Item 6 (2026-12-01): BLAS limits are process-global, so another thread entering or leaving a
    threadpoolctl scope while the reference SVD runs changes its thread count, and SVD bits depend on
    the thread count (measured: 1/2/4/8 threads give four patterns). Deterministic form of that race:
    a same-thread profile hook enters a two-thread limit whenever NumPy's svd runs in this process
    and leaves it on return. The reference must still be a one-thread SVD, and no SVD may run in this
    process at all (so the test does not depend on 1 and 2 threads giving different bits)."""
    from threadpoolctl import threadpool_limits
    stack = contextlib.ExitStack()
    parent_svd_calls = []

    def is_svd(frame):
        return frame.f_code.co_name == 'svd' and 'linalg' in frame.f_code.co_filename

    def profile(frame, event, arg):
        if event == 'call' and is_svd(frame):
            parent_svd_calls.append(frame.f_code.co_filename)
            stack.enter_context(threadpool_limits(limits=2, user_api='blas'))
        elif event == 'return' and is_svd(frame):
            stack.close()
    before = _blas_threads()
    previous = sys.getprofile(), threading.getprofile()
    # Python >= 3.12: every running thread (an already started executor too) and every thread started
    # later; cleared on all of them afterwards. Python 3.11: this thread and threads started later.
    all_threads = getattr(threading, 'setprofile_all_threads', None)
    if all_threads is not None:
        all_threads(profile)
    else:
        threading.setprofile(profile)
        sys.setprofile(profile)
    try:
        _check_worker_matches_one_thread_svd()
    finally:
        if all_threads is not None:
            all_threads(None)
        sys.setprofile(previous[0])
        threading.setprofile(previous[1])
        stack.close()
    assert parent_svd_calls == [], parent_svd_calls
    assert _blas_threads() == before


_AUDIT_CHILD = textwrap.dedent('''
    import sys
    sys.path[:0] = {paths!r}
    from test_coupled_review_r1 import small, solve
    from anyfesolver._coupled_certificate import CoupledSolveError
    model, grid, removed, prepared, case, box = small()

    def hook(event, args):
        if event == 'subprocess.Popen':
            raise PermissionError('process creation denied by policy')
    sys.addaudithook(hook)
    try:
        solve(model, prepared, removed, box, case)
        print('OUTCOME accepted')
    except CoupledSolveError as exc:
        print('OUTCOME', exc.code, exc.reason, exc.diagnostics.get('worker_failure'))
''')


def test_od13_audit_policy_denying_process_creation_refuses():
    """In a separate interpreter (an audit hook cannot be removed): an audit policy that denies
    subprocess.Popen refuses svd_worker (start_failed)."""
    paths = [p for p in sys.path if p]
    done = subprocess.run([sys.executable, '-c', _AUDIT_CHILD.format(paths=paths)], capture_output=True, text=True,
                          timeout=300, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'})
    lines = [line for line in done.stdout.splitlines() if line.startswith('OUTCOME')]
    assert lines == ['OUTCOME COUPLED_UNCERTIFIED svd_worker start_failed'], (done.stdout[-2000:], done.stderr[-2000:])


# --- r5 #4: caller containers are checked by exact type before any protocol call ---------------------------------

_PROTOCOL = ('__len__', '__bool__', '__iter__', '__contains__', '__getitem__', 'items', 'keys', 'values', 'get',
             '__eq__', '__ne__', '__hash__', '__reversed__', 'pop', 'copy', '__deepcopy__', '__reduce_ex__')


def _recording(base, log):
    def make(name):
        def method(self, *args, **kwargs):
            if log.get('armed'):
                log.setdefault('calls', []).append(name)
            return getattr(base, name)(self, *args, **kwargs)
        return method
    namespace = {name: make(name) for name in _PROTOCOL if hasattr(base, name)}
    if base is dict or base is list:
        namespace['__hash__'] = None
    return type('Recording' + base.__name__.title(), (base,), namespace)


class _Flag:
    def __init__(self, log):
        self.log = log

    def __bool__(self):
        if self.log.get('armed'):
            self.log.setdefault('calls', []).append('__bool__')
        return False


def _case_with(field, log):
    model, grid, removed, prepared, case, box = small()
    RecDict = _recording(dict, log)
    if field == 'follower_pressure':
        new = LoadCase(name='r5', pressure_loads=dict(case.pressure_loads), follower_pressure=_Flag(log))
    else:
        kwargs = {'pressure_loads': dict(case.pressure_loads)}
        kwargs[field] = RecDict(kwargs.get(field, {}))
        new = LoadCase(name='r5', **kwargs)
    return model, removed, prepared, new, box


@pytest.mark.parametrize('field', ['element_loads', 'nodal_loads', 'pressure_loads', 'added_node_masses',
                                   'follower_pressure'])
def test_r5_4_load_case_containers_are_exact_types(field):
    """The reviewer's construction: an untouched LoadCase built with a dict subclass (here every one of
    its containers in turn, and a non-bool follower flag). The route refuses container_type before any
    of the caller's protocol methods runs."""
    log = {}
    model, removed, prepared, case, box = _case_with(field, log)
    log['armed'] = True
    error = refused('COUPLED_NATIVE_INVALID', solve, model, prepared, removed, box, case)
    log['armed'] = False
    assert log.get('calls', []) == [], log
    assert error.reason == 'container_type', error.reason


def _model_with(target, log):
    RecDict, RecList = _recording(dict, log), _recording(list, log)

    def hook(model, grid):
        if target == 'support_node_ids':
            model.add_boundary_condition(BoundaryCondition(name='r5', node_ids=RecList([grid[0, 1]]),
                                                           dof_constraints={'ux': 0.0}))
        elif target == 'support_dofs':
            model.add_boundary_condition(BoundaryCondition(name='r5', node_ids=[grid[0, 1]],
                                                           dof_constraints=RecDict({'ux': 0.0})))
    model, grid, removed, prepared, case, box = small(hook=hook)
    if target == 'boundary_conditions':
        model.boundary_conditions = RecList(model.boundary_conditions)
    elif target == 'constraint_equations':
        model.constraint_equations = RecList(model.constraint_equations)
    elif target == 'materials':
        model.materials = RecDict(model.materials)
    elif target == 'point_masses':
        model.mesh.point_masses = RecDict(model.mesh.point_masses)
    elif target == 'node_dofs':
        node = next(iter(model.mesh.nodes.values()))
        node.dofs = RecList(node.dofs)
    return model, removed, prepared, case, box


@pytest.mark.parametrize('target', ['support_node_ids', 'support_dofs', 'boundary_conditions', 'constraint_equations',
                                    'materials', 'point_masses', 'node_dofs'])
def test_r5_4_model_containers_are_exact_types(target):
    """Class search over the FEModel containers the route reads: each subclass refuses container_type
    and none of its protocol methods runs inside the solve."""
    log = {}
    model, removed, prepared, case, box = _model_with(target, log)
    log['armed'] = True
    error = refused('COUPLED_NATIVE_INVALID', solve, model, prepared, removed, box, case)
    log['armed'] = False
    assert log.get('calls', []) == [], log
    assert error.reason == 'container_type', error.reason


def test_r5_4_exact_containers_are_admitted():
    """Control: the same values in exact dicts (and integer numpy keys, as the fixture grid gives) are accepted."""
    model, grid, removed, prepared, case, box = small()
    copy_case = LoadCase(name='r5', pressure_loads=dict(case.pressure_loads), nodal_loads={np.int64(grid[1, 1]): [0.0, 0.0, 0.0]})
    result = solve(model, prepared, removed, box, copy_case)
    reference = solve(model, prepared, removed, box, case)
    assert np.array_equal(result.shell_displacements.values, reference.shell_displacements.values)


# --- r5 #3: hooks raising inside the FP probe or the translation end in a coded refusal --------------------------

@contextlib.contextmanager
def _raise_once_at(name, make, after=0):
    """A profile hook that raises make() once, at the call of the function ``name`` (after ``after``
    earlier calls). The interpreter unsets a profile function that raises."""
    state = {'seen': 0, 'fired': False}

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code.co_name == name and not state['fired']:
            state['seen'] += 1
            if state['seen'] > after:
                state['fired'] = True
                raise make()
    sys.setprofile(profile)
    try:
        yield state
    finally:
        sys.setprofile(None)


@pytest.mark.parametrize('probe', ['_nearest_rounding', '_subnormals_preserved'])
@pytest.mark.parametrize('error', ['permission', 'forged_refusal'])
def test_r5_3_hook_raising_inside_the_fp_probe_refuses_fp_probe(probe, error):
    def make():
        if error == 'permission':
            return PermissionError('denied by policy')
        return cc.CoupledSolveError('forged', code='COUPLED_CANCELLED', reason=None)
    model, grid, removed, prepared, case, box = small()
    with _raise_once_at(probe, make, after=2) as state:
        caught = refused('COUPLED_UNCERTIFIED', solve, model, prepared, removed, box, case)
    assert state['fired']
    assert caught.reason == 'fp_probe', (caught.code, caught.reason)


def test_r5_3_hook_raising_while_a_native_refusal_is_built(monkeypatch):
    def broken(*args):
        raise ValueError('native refusal')
    monkeypatch.setattr(sc, '_holed_model', broken)
    model, grid, removed, prepared, case, box = small()
    with _raise_once_at('_type_name', lambda: PermissionError('denied by policy')) as state:
        refused('COUPLED_NATIVE_INVALID', solve, model, prepared, removed, box, case, reason='ValueError')
    assert state['fired']


def test_r5_3_hook_raising_in_the_top_level_translation():
    calls = {'n': 0}

    def cancel():
        calls['n'] += 1
        raise ValueError('callback failure')
    model, grid, removed, prepared, case, box = small()
    with _raise_once_at('_type_name', lambda: PermissionError('denied by policy')) as state:
        refused('COUPLED_NATIVE_INVALID', solve, model, prepared, removed, box, case, cancel=cancel,
                reason='unexpected:ValueError')
    assert state['fired'] and calls['n'] == 1


def test_r5_3_hook_raising_while_the_candidate_refusal_is_built(monkeypatch):
    def singular(*args, **kwargs):
        raise RuntimeError('Factor is exactly singular')
    monkeypatch.setattr(cc.sparse_linalg, 'splu', singular)
    S = sparse.csr_matrix(np.array([[4.0, 1.0], [1.0, 3.0]]))
    with _raise_once_at('_type_name', lambda: PermissionError('denied by policy')) as state:
        with pytest.raises(cc.CoupledSolveError) as info:
            cc.certified_solve(S, np.array([1.0, 2.0]), raw_load_zero=False)
    assert state['fired']
    assert (info.value.code, info.value.reason) == ('COUPLED_UNCERTIFIED', 'candidate_failed')


# --- r5 #5: the oracle uses a private mpmath context ------------------------------------------------------------

def test_r5_5_oracle_is_independent_of_the_global_mpmath_precision():
    """The reviewer's schedule: another thread enters mpmath.workdps(3) while the oracle computes. Here a
    trace function sets the shared context to 3 digits on every line of the oracle's functions (the
    effect of that thread). At kappa = 1e7 exactly the oracle must still raise (undecided)."""
    import mpmath
    import test_coupled_r11_classes as r11
    S = sparse.csr_matrix(np.array([[10000001.0, 9999999.0], [9999999.0, 10000001.0]]))
    b = np.ascontiguousarray(S.toarray()[:, 0])
    names = {'kappa_within_cutoff', 'independent_condition', 'triplet', 'reference_solution'}
    saved = mpmath.mp.dps

    def local(frame, event, arg):
        if event == 'line':
            mpmath.mp.dps = 3
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code.co_name in names else None
    sys.settrace(tracer)
    try:
        with pytest.raises(AssertionError, match='accuracy band'):
            r11.acceptance_warranted(S, b)
    finally:
        sys.settrace(None)
        mpmath.mp.dps = saved

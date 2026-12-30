"""Focused pytest checks for the development-only ``_state_walk`` prototype.

Run (extension directory from build.py on PYTHONPATH; no bytecode/cache in the
source tree)::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<out>/lib python -m pytest -p no:cacheprovider \
        scripts/cpp_state_dev/check_state_walk.py

The oracle is the untouched Python ``_canonical_value`` / ``canonical_json_bytes``
evaluated outside any scope, plus the corpus of
``tests/test_canonical_value_fast_path.py``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import threading
from collections.abc import Mapping as AbcMapping
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))  # appended so build.py cannot shadow a real "build"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import _state_walk  # noqa: E402  (must come from the external build directory)
import candidate  # noqa: E402
from anyfesolver import e4_pl_s3_state as s3_state  # noqa: E402
from anyfesolver import e4_pl_s3_v2d_state as v2d_state  # noqa: E402


def _load_corpus_module():
    path = HERE.parents[1] / "tests" / "test_canonical_value_fast_path.py"
    spec = importlib.util.spec_from_file_location("_fast_path_corpus", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


corpus = _load_corpus_module()
MODULES = [s3_state, v2d_state]
IDS = ["s3", "v2d"]


def _result(function, value):
    try:
        return ("ok", function(value))
    except Exception as exc:  # exact type and message are compared
        return ("error", type(exc), str(exc))


@pytest.fixture(autouse=True)
def _dispatch_is_original_between_tests():
    before = [m.canonical_json_bytes for m in MODULES]
    yield
    assert [m.canonical_json_bytes for m in MODULES] == before
    assert candidate._ACTIVE is None


def test_extension_is_external_and_stats_move():
    extension_dir = Path(_state_walk.__file__).resolve().parent
    assert not extension_dir.is_relative_to(HERE.parents[1])  # real containment
    _state_walk.reset_stats()
    assert _state_walk.canonical_tree([1.0]) == [1.0]
    assert _state_walk.canonical_tree(object()) is NotImplemented
    assert _state_walk.stats() == {"calls": 2, "native": 1, "refused": 1}


def test_build_record_matches_loaded_extension_and_toolchain():
    binary = Path(_state_walk.__file__).resolve()
    record = json.loads((binary.parents[1] / "build.json").read_text(encoding="utf-8"))

    def check_file(entry, expected):
        assert Path(entry["path"]) == expected
        with expected.open("rb") as stream:
            assert entry["sha256"] == hashlib.file_digest(stream, "sha256").hexdigest()

    check_file(record["source"], HERE / "_state_walk.cpp")
    check_file(record["extension"], binary)
    assert record["python"] and record["platform"] and record["setuptools"]
    compile_cmd, link_cmd = record["commands"]
    for command in (compile_cmd, link_cmd):
        tool = Path(command["tool"]["path"])
        assert tool.is_absolute()
        check_file(command["tool"], tool)
    assert any(arg.endswith("_state_walk.cpp") for arg in compile_cmd["argv"])
    assert {"/std:c++17", "-std=c++17"}.intersection(compile_cmd["argv"])
    assert binary.name in link_cmd.get("response", " ".join(link_cmd["argv"]))


def _eligible(value):
    """Expected dispatch for the shallow corpus, independent of the extension."""
    kind = type(value)
    if kind is dict:
        return all(type(k) is str and _eligible(v) for k, v in value.items())
    if kind is list or kind is tuple:
        return all(_eligible(v) for v in value)
    if kind is np.ndarray:
        return value.dtype is np.dtype(np.int64) or (
            value.dtype is np.dtype(np.float64) and bool(np.isfinite(value).all())
        )
    if kind is float:
        return math.isfinite(value)
    return value is None or kind is str or kind is bool or kind is int


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_corpus_bytes_and_digest_parity(module):
    expected = [_result(module.canonical_json_bytes, v) for v in corpus._corpus()]
    expected_hash = [_result(module.canonical_sha256, v) for v in corpus._corpus()]
    with candidate.NativeStateWalk() as scope:
        actual = [_result(module.canonical_json_bytes, v) for v in corpus._corpus()]
        actual_hash = [_result(module.canonical_sha256, v) for v in corpus._corpus()]
    assert actual == expected
    assert actual_hash == expected_hash
    counts = scope.counters[module.__name__]
    assert counts["native"] > 0 and counts["fallback"] > 0
    assert counts["native"] + counts["fallback"] == 2 * len(expected)


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_tree_matches_oracle_bitwise(module):
    for index, value in enumerate(corpus._corpus()):
        expected = _eligible(value)
        tree = _state_walk.canonical_tree(value)
        assert (tree is not NotImplemented) == expected, index
        if expected:
            oracle = module._canonical_value(value)
            assert corpus._fingerprint(tree) == corpus._fingerprint(oracle), index


@pytest.mark.parametrize("module", MODULES, ids=IDS)
@pytest.mark.parametrize("depth", [99, 100, 101])
@pytest.mark.parametrize("leaf, levels", [
    pytest.param(-0.0, 0, id="scalar"),
    pytest.param(np.array(-0.0), 1, id="zero-dimensional"),
    pytest.param(np.array([[7]], dtype=np.int64), 3, id="matrix"),
])
def test_native_depth_limit(module, depth, leaf, levels):
    # The array conversion consumes one level before its nested lists.
    value = leaf
    for _ in range(depth - levels):
        value = [value]
    expected = module.canonical_json_bytes(value)
    with candidate.NativeStateWalk() as scope:
        assert module.canonical_json_bytes(value) == expected
    counts = scope.counters[module.__name__]
    assert counts["native"] == int(depth <= 100)
    assert counts["fallback"] == int(depth > 100)


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_native_encoder_tracks_python_options_and_framing(module):
    value = {"ø": np.array([-0.0, 1.5]), "a": {"z": True, "b": "雪"}}
    with patch.object(json, "dumps", wraps=json.dumps) as dumps:
        expected = module.canonical_json_bytes(value)
        dumps.assert_called_once()
        original = dumps.call_args
        dumps.reset_mock()
        with candidate.NativeStateWalk() as scope:
            actual = module.canonical_json_bytes(value)
        dumps.assert_called_once()
        assert dumps.call_args == original
    assert scope.counters[module.__name__]["native"] == 1
    assert actual == expected == '{"a":{"b":"雪","z":true},"ø":[0.0,1.5]}\n'.encode("utf-8")


def test_real_seal_functions_use_native_and_match():
    s3_state_in = {
        "a": np.array([[0.0, -0.0], [5e-324, 1.0 / 3.0]]),
        "t": (1, 2.5, "x", None, True),
        "bubble_rotation_last_increment": np.zeros(2),
    }
    v2d_state_in = {"a": np.arange(6.0).reshape(2, 3)[:, ::-1], "z": -0.0, "n": {"k": [1]}}
    want_s3 = s3_state.seal_committed_s3_state(s3_state_in)["state_integrity_sha256"]
    want_v2d = v2d_state.seal_v2d_state(v2d_state_in)["state_integrity_sha256"]
    with candidate.NativeStateWalk() as scope:
        got_s3 = s3_state.seal_committed_s3_state(s3_state_in)["state_integrity_sha256"]
        got_v2d = v2d_state.seal_v2d_state(v2d_state_in)["state_integrity_sha256"]
    assert (got_s3, got_v2d) == (want_s3, want_v2d)
    assert scope.counters[s3_state.__name__]["native"] >= 1
    assert scope.counters[v2d_state.__name__]["native"] >= 1
    assert scope.counters[s3_state.__name__]["fallback"] == 0


def test_real_s3_seal_with_int64_turn_count_uses_native():
    state = {
        "committed_pl_turn_count": np.array([0, 7, -3], dtype=np.int64),
        "a": np.array([1.0, -0.0]),
    }
    want = s3_state.seal_committed_s3_state(state)["state_integrity_sha256"]
    with candidate.NativeStateWalk() as scope:
        got = s3_state.seal_committed_s3_state(state)["state_integrity_sha256"]
    counts = scope.counters[s3_state.__name__]
    assert got == want
    assert counts["native"] >= 1 and counts["fallback"] == 0


def test_int64_extrema_strides_and_shapes():
    info = np.iinfo(np.int64)
    base = np.arange(24, dtype=np.int64).reshape(4, 6) - 5
    base[0, 0], base[0, 1] = info.min, info.max
    arrays = [
        np.array([info.min, info.max, 0, -1, 2**53 + 1], dtype=np.int64),
        base[::2, ::-2],
        np.asfortranarray(base),
        base.T,
        np.array(info.min, dtype=np.int64),
        np.zeros((0, 3), dtype=np.int64),
        np.arange(6, dtype=np.int64)[::-1],
    ]
    for array in arrays:
        tree = _state_walk.canonical_tree(array)
        assert tree is not NotImplemented
        assert corpus._fingerprint(tree) == corpus._fingerprint(
            s3_state._canonical_value(array)
        )
    for module in MODULES:
        value = {"n": arrays[0], "m": arrays[1]}
        want = module.canonical_json_bytes(value)
        with candidate.NativeStateWalk() as scope:
            assert module.canonical_json_bytes(value) == want
        assert scope.counters[module.__name__]["native"] == 1


def test_saved_wrapper_uses_original_after_exit_even_when_manager_reused():
    originals = [m.canonical_json_bytes for m in MODULES]
    manager = candidate.NativeStateWalk()
    with manager:
        saved = [m.canonical_json_bytes for m in MODULES]
        saved[0]({"a": 1})
    counts = [dict(manager.counters[m.__name__]) for m in MODULES]
    assert [m.canonical_json_bytes for m in MODULES] == originals
    for function in saved:
        assert function({"a": 1.0}) == s3_state.canonical_json_bytes({"a": 1.0})
    assert [dict(manager.counters[m.__name__]) for m in MODULES] == counts
    with manager:  # same manager, new entry
        for function in saved:
            function({"a": 1.0})
        assert [dict(manager.counters[m.__name__]) for m in MODULES] == counts
        fresh = s3_state.canonical_json_bytes({"a": 1.0})
        assert manager.counters[s3_state.__name__]["native"] == counts[0]["native"] + 1
        assert fresh == saved[0]({"a": 1.0})


def test_deleted_or_rebound_attribute_cannot_block_restore_or_mask_error():
    originals = [m.canonical_json_bytes for m in MODULES]
    try:
        with pytest.raises(ZeroDivisionError):
            with candidate.NativeStateWalk():
                del s3_state.canonical_json_bytes
                v2d_state.canonical_json_bytes = lambda value: b""
                1 / 0
        assert [m.canonical_json_bytes for m in MODULES] == originals

        with pytest.raises(RuntimeError, match="rebound"):
            with candidate.NativeStateWalk():
                del v2d_state.canonical_json_bytes
        assert [m.canonical_json_bytes for m in MODULES] == originals
    finally:
        for module, original in zip(MODULES, originals):
            module.canonical_json_bytes = original


def test_free_threaded_builds_are_refused(monkeypatch):
    monkeypatch.setattr(candidate.sysconfig, "get_config_var", lambda name: 1)
    with pytest.raises(RuntimeError, match="GIL"):
        candidate.NativeStateWalk().__enter__()
    monkeypatch.undo()
    monkeypatch.setattr(candidate.sys, "_is_gil_enabled", lambda: False)
    with pytest.raises(RuntimeError, match="GIL"):
        candidate.NativeStateWalk().__enter__()
    assert candidate._ACTIVE is None


class _Custom:
    pass


class _Counting(AbcMapping):
    """Mapping whose every accessor increments a shared counter."""

    def __init__(self, data, hits):
        self._data, self._hits = dict(data), hits

    def __getitem__(self, key):
        self._hits.append(("get", key))
        return self._data[key]

    def __iter__(self):
        self._hits.append("iter")
        return iter(self._data)

    def __len__(self):
        return len(self._data)


def _unsupported_cases():
    big = np.arange(4, dtype=np.float32)
    return [
        _Custom(),
        np.float64(1.0),
        np.arange(3, dtype=np.int32),
        np.zeros(2, dtype=">i8"),
        np.int64(3),
        big,
        np.zeros(2, dtype=">f8"),
        b"bytes",
        {1: 2},
        {"a": [1.0, float("nan")]},
        {"a": [np.inf]},
        {"a": np.array([1.0, np.nan])},
        corpus._StrKey("k"),
        {corpus._StrKey("k"): 1},
        corpus._ArraySubclass(2),
        {1.0, 2.0},
    ]


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_unsupported_replays_in_python_with_same_error(module):
    cases = _unsupported_cases()
    expected = [_result(module.canonical_json_bytes, v) for v in cases]
    with candidate.NativeStateWalk() as scope:
        actual = [_result(module.canonical_json_bytes, v) for v in cases]
    assert actual == expected
    counts = scope.counters[module.__name__]
    assert counts["native"] == 0 and counts["fallback"] == len(cases)
    assert any(r[0] == "error" and "at $" in r[2] for r in actual)


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_foreign_callbacks_run_exactly_once(module):
    def build(hits):
        return {"first": [1.0, np.zeros(2)], "mid": _Counting({"x": 1}, hits), "last": [2]}

    base = []
    expected = _result(module.canonical_json_bytes, build(base))
    assert expected[0] == "ok"
    hits = []
    with candidate.NativeStateWalk() as scope:
        actual = _result(module.canonical_json_bytes, build(hits))
    assert actual == expected
    assert hits == base and hits.count("iter") == 1
    assert scope.counters[module.__name__]["fallback"] == 1


@pytest.mark.parametrize("module", MODULES, ids=IDS)
def test_depth_and_cycles_match_python(module):
    deep = []
    for _ in range(150):
        deep = [deep]
    cycle_list = []
    cycle_list.append(cycle_list)
    cycle_dict = {}
    cycle_dict["self"] = cycle_dict
    cases = [deep, cycle_list, cycle_dict]
    def shape(result):  # RecursionError text depends on the stack depth
        return result[:2] if result[0] == "error" and result[1] is RecursionError else result

    expected = [_result(module.canonical_json_bytes, v) for v in cases]
    with candidate.NativeStateWalk() as scope:
        actual = [_result(module.canonical_json_bytes, v) for v in cases]
    assert [shape(r) for r in actual] == [shape(r) for r in expected]
    assert expected[0][0] == "ok" and expected[1][1] is RecursionError
    assert expected[2][1] is RecursionError
    assert scope.counters[module.__name__]["native"] == 0


def test_kernel_error_propagates_without_fallback(monkeypatch):
    def boom(value):
        raise RuntimeError("kernel failure")

    with candidate.NativeStateWalk() as scope:
        monkeypatch.setattr(scope._kernel, "canonical_tree", boom)
        # the wrapper captured the kernel module; patch what it calls
        with pytest.raises(RuntimeError, match="kernel failure"):
            s3_state.canonical_json_bytes({"a": 1})
    counts = scope.counters[s3_state.__name__]
    assert counts["native"] == 0 and counts["fallback"] == 0


def test_invalid_kernel_call_arguments():
    with pytest.raises(TypeError):
        _state_walk.canonical_tree()
    with pytest.raises(TypeError):
        _state_walk.canonical_tree(1, 2)


def test_alias_mutation_and_no_stale_state():
    shared = [1.0, -0.0]
    array = np.array([1.0, -0.0, 5e-324])
    value = {"a": shared, "b": shared, "arr": array, "t": (shared,)}
    tree = _state_walk.canonical_tree(value)
    assert tree["a"] is not tree["b"] and tree["a"] is not shared
    assert tree["t"][0] is not tree["a"]
    assert math.copysign(1.0, tree["a"][1]) == 1.0
    assert tree["arr"] == [1.0, 0.0, 5e-324] and tree["arr"][2].hex() == (5e-324).hex()
    shared.append(9.0)
    array[0] = 7.0
    assert tree["a"] == [1.0, 0.0] and tree["arr"][0] == 1.0
    tree["a"].append("x")
    assert shared == [1.0, -0.0, 9.0]
    fresh = _state_walk.canonical_tree(value)  # no cached result
    assert fresh["a"] == [1.0, 0.0, 9.0] and fresh["arr"][0] == 7.0
    with candidate.NativeStateWalk():
        first = s3_state.canonical_json_bytes(value)
        shared.append(10.0)
        assert s3_state.canonical_json_bytes(value) != first


def test_strided_fortran_zero_dim_and_empty_arrays():
    base = np.arange(24.0).reshape(4, 6) - 5.0
    arrays = [
        base[::2, ::-2],
        np.asfortranarray(base),
        base.T,
        np.array(-0.0),
        np.array(2.5),
        np.zeros((0, 3)),
        np.zeros((2, 0, 2)),
        np.ones(3)[::-1],
    ]
    for array in arrays:
        tree = _state_walk.canonical_tree(array)
        assert tree is not NotImplemented
        assert corpus._fingerprint(tree) == corpus._fingerprint(
            s3_state._canonical_value(array)
        )


def test_dispatch_restored_after_exit_exception_and_failed_enter():
    originals = [m.canonical_json_bytes for m in MODULES]
    with candidate.NativeStateWalk():
        assert all(m.canonical_json_bytes is not o for m, o in zip(MODULES, originals))
        with pytest.raises(RuntimeError, match="already active"):
            candidate.NativeStateWalk().__enter__()
    assert [m.canonical_json_bytes for m in MODULES] == originals

    with pytest.raises(ZeroDivisionError):
        with candidate.NativeStateWalk():
            1 / 0
    assert [m.canonical_json_bytes for m in MODULES] == originals

    release = threading.Event()
    worker = threading.Thread(target=release.wait)
    worker.start()
    try:
        with pytest.raises(RuntimeError, match="single-threaded"):
            candidate.NativeStateWalk().__enter__()
    finally:
        release.set()
        worker.join()
    assert [m.canonical_json_bytes for m in MODULES] == originals

    with candidate.NativeStateWalk() as again:  # a fresh scope starts at zero
        assert again.counters[s3_state.__name__]["native"] == 0

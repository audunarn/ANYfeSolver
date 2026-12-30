"""Development integration checks on initialized shells, without a solver run."""

from pathlib import Path
import runpy
from types import MappingProxyType

import numpy as np
import pytest

import _state_walk
from candidate import NativeStateWalk
from anyfesolver import e4_pl_s3_state as s3
from anyfesolver import e4_pl_s3_v2d_state as v2d


def _s3_roundtrip():
    fixture = runpy.run_path(str(
        Path(__file__).resolve().parents[2] / "tests/test_e4_pl_s3_committed_state.py"
    ))
    state = fixture["_state"]()
    payload = s3.canonical_json_bytes(state)
    decoded = s3.strict_canonical_json_loads(payload)
    valid = fixture["validate_committed_s3_state"](decoded)
    assert s3.canonical_json_bytes(valid) == payload
    return payload


def _v2d_roundtrip():
    binding = dict(
        element_id=17, node_ids=(1, 2, 3), element_identity_sha256="A" * 64,
        num_layers=3, material_mode="LAYERED_PLANE_STRESS",
    )
    state = v2d.initialize_v2d_state(
        **binding, initial_generalized_prestrain=np.zeros((3, 8)),
        initial_generalized_resultant=np.zeros((3, 8)),
    )
    payload = v2d.serialize_v2d_state(state)
    decoded = v2d.deserialize_v2d_state(payload)
    valid = v2d.validate_v2d_state(decoded, **binding)
    assert v2d.serialize_v2d_state(valid) == payload
    decoded["alpha"][0] = 0.125
    with pytest.raises(v2d.V2DStateError, match="integrity mismatch"):
        v2d.validate_v2d_state(decoded, **binding)
    return payload


def _contains_proxy(value):
    if type(value) is MappingProxyType:
        return True
    if type(value) is dict:
        return any(_contains_proxy(item) for item in value.values())
    if type(value) in (list, tuple):
        return any(_contains_proxy(item) for item in value)
    return False


@pytest.mark.parametrize("module, roundtrip", [(s3, _s3_roundtrip), (v2d, _v2d_roundtrip)])
def test_initialized_state(module, roundtrip, monkeypatch):
    """Require native handling of the actual seal, not just its subfields."""
    baseline = roundtrip()
    walk = _state_walk.canonical_tree
    seals = []

    def observe(value):
        result = walk(value)
        if type(value) is dict and value.get("integrity_id") == module.STATE_INTEGRITY_ID:
            assert result is not NotImplemented
            seals.append(value["state"]["element_id"])
        if result is NotImplemented:
            # Immutable descriptor views may wrap arbitrary Python mappings.
            assert module is s3 and _contains_proxy(value)
        return result

    monkeypatch.setattr(_state_walk, "canonical_tree", observe)
    with NativeStateWalk() as scope:
        assert roundtrip() == baseline
    counts = scope.counters[module.__name__]
    print(module.__name__, counts)
    assert seals and counts["native"] >= 3
    assert (counts["fallback"] > 0) == (module is s3)

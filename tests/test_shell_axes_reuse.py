"""The public axes route checks the geometry domain once and reuses that check.

``recover_shell_axes`` reads and domain-checks the node coordinates before the
recovery; the derive then uses those coordinates and the station tangents the
check took, instead of reading and checking them a second time.  These tests
pin that the reuse changes nothing (bit for bit against the private core on a
fresh, unshared read) and that the check runs once per public call.
"""

from __future__ import annotations

import numpy as np
import pytest

import anyfesolver.shell_axes_outputs as axes
from anyfesolver.shell_axes_outputs import ShellAxesRefusal, recover_shell_axes

from test_shell_axes_outputs import (
    MATERIAL,
    ORDER_CASES,
    ORDER_IDS,
    _build_case,
    _identical,
    build,
    derive,
    displacement,
)


def _outcome(call):
    try:
        return "ok", call()
    except ShellAxesRefusal as exc:
        return "refusal", (exc.code, str(exc))
    except Exception as exc:  # noqa: BLE001 - solver errors propagate unchanged
        return "error", (type(exc).__name__, str(exc))


def _same_axes(left, right):
    assert left.branch == right.branch
    assert left.refusals == right.refusals
    assert left.certified == right.certified
    assert left.arrays.keys() == right.arrays.keys()
    for key in left.arrays:
        assert _identical(left.arrays[key], right.arrays[key]), key
    assert left.diagnostics.keys() == right.diagnostics.keys()
    for family in left.diagnostics:
        a, b = left.diagnostics[family], right.diagnostics[family]
        assert a.keys() == b.keys()
        for key in a:
            assert float(a[key]).hex() == float(b[key]).hex(), (family, key)
    assert left.conventions == right.conventions


def _place(mesh, shift, scale, centred=False):
    nodes = list(mesh.nodes.values())
    centre = [sum(getattr(n, c) for n in nodes) / len(nodes) if centred else 0.0 for c in "xyz"]
    for node in nodes:
        node.x, node.y, node.z = (
            (node.x - centre[0]) * scale + shift[0],
            (node.y - centre[1]) * scale + shift[1],
            (node.z - centre[2]) * scale + shift[2],
        )


@pytest.fixture
def uncached(monkeypatch):
    """Run the private core without the station memo: every tangent and G is
    computed afresh, as before the reuse (the baseline the public route must
    match bit for bit; Codex r1 of 2026-12-01)."""

    original = axes._check_geometry_domain

    def without_memo(element, coords, requested=None, memo=None):
        return original(element, coords, requested, None)

    def core(*args, **kwargs):
        monkeypatch.setattr(axes, "_check_geometry_domain", without_memo)
        try:
            return derive(*args, **kwargs)
        finally:
            monkeypatch.setattr(axes, "_check_geometry_domain", original)

    return core


@pytest.mark.parametrize(
    "placement",
    [
        ((0.0, 0.0, 0.0), 1.0),
        ((1.0e5, -2.0e5, 3.0e4), 1.0),
        ((0.0, 0.0, 0.0), 1.0e150),
        ((0.0, 0.0, 0.0), 1.6e308, True),  # differences overflow: rescaled check, no reuse
        ((1.0e12, 0.0, 0.0), 1.0),
    ],
    ids=["origin", "far", "huge", "overflowing_differences", "beyond_domain"],
)
@pytest.mark.parametrize("case", ORDER_CASES, ids=ORDER_IDS)
def test_public_route_equals_the_uncached_core(case, placement, uncached):
    el, mesh, loc = _build_case(case)
    _place(mesh, *placement)
    u = displacement(loc)
    public = _outcome(lambda: recover_shell_axes(el, mesh, u, MATERIAL))
    coords = np.asarray(el._coordinates(mesh) if case[1] == "v2d" else el.get_node_coordinates(mesh), float)
    domain = _outcome(lambda: axes._check_geometry_domain(el, coords, None, None))
    if domain[0] != "ok":
        # exactly the uncached domain check's refusal, raised before the
        # recovery: a displacement vector of the wrong length (which the
        # recovery would reject) gives the same refusal
        assert domain == public
        assert _outcome(lambda: recover_shell_axes(el, mesh, u[:-1], MATERIAL)) == public
        return
    if public[0] != "ok":
        # the recovery's own error (or a refusal after it), exactly as the
        # direct recovery and the uncached core give it
        direct = _outcome(lambda: el.compute_stresses(mesh, u, MATERIAL, return_global=True))
        if direct[0] != "ok":
            assert direct == public
        else:
            assert _outcome(lambda: uncached(el, mesh, u, direct[1])) == public
        return
    direct = el.compute_stresses(mesh, u, MATERIAL, return_global=True)
    assert _identical(public[1].recovery, direct)
    _same_axes(public[1].axes, uncached(el, mesh, u, direct))


@pytest.mark.parametrize(
    "points",
    [[(0.0, 0.0)], [(-0.0, 0.0), (0.0, -0.0)], [(-0.5, 0.25), (0.5, -0.25)], [(1.0, 1.0), (-1.0, -1.0)]],
    ids=["centre", "signed_zeros", "interior", "corners"],
)
@pytest.mark.parametrize("kind", ["q4", "q8", "q4w"])
def test_public_route_with_natural_points_equals_the_uncached_core(kind, points, uncached):
    el, mesh, loc = build("legacy", kind, "h")
    u = displacement(loc)
    public = recover_shell_axes(el, mesh, u, MATERIAL, natural_points=points)
    direct = el.compute_stresses(mesh, u, MATERIAL, return_global=True, natural_points=np.asarray(points, float))
    assert _identical(public.recovery, direct)
    _same_axes(public.axes, uncached(el, mesh, u, direct, natural_points=points))


def test_coordinates_changed_after_the_check_are_checked_again(monkeypatch):
    """Codex r1 of 2026-12-01 (P1, out of contract): a mesh changed between the
    domain check and the recovery must not be certified from the stale check.
    The derive reads the coordinates again and, when they differ from the
    checked snapshot, checks them again (the refusal the old code gave)."""

    el, mesh, loc = build("legacy", "q4", "h")
    original = axes._check_geometry_domain
    calls = []

    def check_then_move(element, coords, requested=None, memo=None):
        calls.append(1)
        result = original(element, coords, requested, memo)
        if len(calls) == 1:
            for node in mesh.nodes.values():
                node.x = 2.0**20 + 2.0 * node.x
        return result

    monkeypatch.setattr(axes, "_check_geometry_domain", check_then_move)
    with pytest.raises(ShellAxesRefusal) as info:
        recover_shell_axes(el, mesh, displacement(loc), MATERIAL)
    assert info.value.code == "AXES_GEOMETRY_CONDITIONING"
    assert len(calls) == 2


def test_station_key_keeps_signed_zeros_apart():
    assert axes._station_key(0.0, 0.0) != axes._station_key(-0.0, 0.0)
    assert axes._station_key(0.0, 0.0) != axes._station_key(0.0, -0.0)
    assert axes._station_key(np.float64(0.25), 1) == axes._station_key(0.25, 1.0)


def test_same_bits_is_bitwise():
    a = np.array([[0.0, 1.0, 2.0]])
    assert axes._same_bits(a, a.copy())
    assert not axes._same_bits(a, np.array([[-0.0, 1.0, 2.0]]))
    assert not axes._same_bits(a, a.reshape(3, 1))
    assert not axes._same_bits(a, a.astype(np.float32))


def test_memo_is_filled_on_coordinates_and_not_from_a_rescaled_copy():
    el, mesh, _loc = build("legacy", "q8", "h")
    coords = np.asarray(el.get_node_coordinates(mesh), dtype=float)
    memo = {}
    axes._check_geometry_domain(el, coords, None, memo)
    assert len(memo) == len(el.gauss_points)
    for key, (a, b, conditioning) in memo.items():
        xi, eta = (float.fromhex(v) for v in key)
        ra, rb = axes._relative_tangents(el, coords, xi, eta)
        assert _identical(a, ra) and _identical(b, rb)
        assert conditioning == axes._geometry_conditioning(coords, ra, rb)
    centred = coords - coords.mean(axis=0)
    huge = (centred / np.max(np.abs(centred))) * 1.5e308  # finite, but the differences overflow
    assert np.all(np.isfinite(huge))
    with np.errstate(over="ignore"):
        assert not np.all(np.isfinite(huge - huge[0]))
    memo = {}
    conditioning = axes._check_geometry_domain(el, huge, None, memo)  # succeeds on the scaled copy
    assert 1.0 <= conditioning <= axes.GEOMETRY_CONDITIONING_LIMIT
    assert memo == {}


@pytest.mark.parametrize("branch", ["legacy-Q8-h", "legacy-Q4-g", "e4pl-Q4flat-h", "e4pl-Q4warp-h", "s3-h", "v2d-g"])
def test_public_route_checks_the_domain_once(branch, monkeypatch):
    case = next(c for c in ORDER_CASES if c[0].startswith(branch + "-"))
    el, mesh, loc = _build_case(case)
    calls = []
    original = axes._check_geometry_domain

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(axes, "_check_geometry_domain", counting)
    recover_shell_axes(el, mesh, displacement(loc), MATERIAL)
    assert len(calls) == 1

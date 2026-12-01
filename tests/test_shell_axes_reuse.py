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
def test_public_route_equals_the_core_on_a_fresh_read(case, placement):
    el, mesh, loc = _build_case(case)
    _place(mesh, *placement)
    u = displacement(loc)
    public = _outcome(lambda: recover_shell_axes(el, mesh, u, MATERIAL))
    if public[0] == "refusal":
        # the refusal comes from the one domain check, before the recovery
        assert public[1][0] in ("AXES_GEOMETRY_CONDITIONING", "AXES_GEOMETRY_DEGENERATE"), public
        return
    if public[0] == "error":
        # the recovery's own error, exactly as a direct call raises it
        direct = _outcome(lambda: el.compute_stresses(mesh, u, MATERIAL, return_global=True))
        assert direct == public
        return
    direct = el.compute_stresses(mesh, u, MATERIAL, return_global=True)
    assert _identical(public[1].recovery, direct)
    _same_axes(public[1].axes, derive(el, mesh, u, direct))


@pytest.mark.parametrize(
    "points",
    [[(0.0, 0.0)], [(-0.0, 0.0), (0.0, -0.0)], [(-0.5, 0.25), (0.5, -0.25)], [(1.0, 1.0), (-1.0, -1.0)]],
    ids=["centre", "signed_zeros", "interior", "corners"],
)
@pytest.mark.parametrize("kind", ["q4", "q8", "q4w"])
def test_public_route_with_natural_points_equals_the_core(kind, points):
    el, mesh, loc = build("legacy", kind, "h")
    u = displacement(loc)
    public = recover_shell_axes(el, mesh, u, MATERIAL, natural_points=points)
    direct = el.compute_stresses(mesh, u, MATERIAL, return_global=True, natural_points=np.asarray(points, float))
    assert _identical(public.recovery, direct)
    _same_axes(public.axes, derive(el, mesh, u, direct, natural_points=points))


def test_station_key_keeps_signed_zeros_apart():
    assert axes._station_key(0.0, 0.0) != axes._station_key(-0.0, 0.0)
    assert axes._station_key(0.0, 0.0) != axes._station_key(0.0, -0.0)
    assert axes._station_key(np.float64(0.25), 1) == axes._station_key(0.25, 1.0)


def test_memo_is_not_filled_from_rescaled_coordinates():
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
    huge = centred * (1.5e308 / np.max(np.abs(centred)))
    with np.errstate(over="ignore"):
        assert not np.all(np.isfinite(huge - huge[0]))  # the check runs on a power-of-two scaled copy
    memo = {}
    try:
        axes._check_geometry_domain(el, huge, None, memo)
    except ShellAxesRefusal:
        pass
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

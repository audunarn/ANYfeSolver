"""One local stiffness for qualified Q4 facets of equal shape, on large models.

Private module, called by the per-element stiffness assembly.  The E4-PL planar
stiffness of an isotropic facet is formed in the facet's own frame from its
local corner coordinates, and then turned into global axes.  Facets of equal
local shape and equal other inputs therefore need the first, expensive part
only once.  Every facet still does the second part itself, with its own frame
and the formation's own code (``_planar_global_stiffness``): nothing that was
already turned is turned again, and the rounding of the turn is the one the
facet has without reuse.

"Equal" means that no local corner coordinate differs by more than
``_RELATIVE_LIMIT`` of the facet's own narrowest width (as evaluated here from
the relative coordinates).  The shared part is formed on the coordinates of one
member of the group, chosen by its relative corner coordinates.

:func:`prepare` only reads raw stored values of exact built-in types, so it can
run no foreign code; the assembly loop keeps its order, its observations and
its errors.  It is an allow-list: exact ``float`` values inside the numeric
range below (sampled with its corners by ``tests/test_q4_shape_reuse.py``), a
material that can yield (yield-free material has its own batched route), no
section, direction, reference normal or visible warpage.  Everything else is
computed as before.  A read that the shared route leaves out would have been one
of plain data only: the test is the one of the stiffness cache key itself.

Which facets are grouped follows from the whole set of elements, not from
element order or numbering.  Absolute position enters only through the rounding
of the centred coordinates: a facet far from the origin can miss a reuse.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

# With fewer elements to compute the assembly results stay bit-identical to
# the per-geometry cache.
MIN_ELEMENTS = 2000
_RELATIVE_LIMIT = 2.0**-42
# Allowed range: (smallest, largest), in the model's own units.
_LENGTH = (1.0e-6, 1.0e6)  # longest corner-to-corner length
_PROPORTION = 2.0**-6  # narrowest width over that length, at least
_THICKNESS = (1.0e-6, 1.0e2)  # over that length
_MODULUS = (1.0e-3, 1.0e18)
_POISSON = (0.0, 0.5)
_STABILIZATION = (1.0e-9, 1.0e3)  # or exactly zero
_PLANAR_TOLERANCE = (1.0e-11, 1.0)
# A shared solve this close to its refusal limit is not used.  Not reached
# inside the range above.
_CERTIFICATION_MARGIN = 1.0e-3
# Positions in ``QualifiedE4PLShellElement._qualified_stiffness_cache_key``.
_SHAPE = 5


def _within(value: Any, limits: tuple[float, float]) -> bool:
    return type(value) is float and limits[0] <= value <= limits[1]


def _plain_material(material: Any) -> bool:
    """True for an exact isotropic material of plain values without a curve."""

    from .fe_core import Material

    if type(material) is not Material:
        return False
    owned = object.__getattribute__(material, "__dict__")
    if type(owned) is not dict:
        return False
    for name, value in owned.items():
        if type(name) is not str:
            return False
        if value is not None and type(value) is not float and type(value) is not str:
            return False
    return (
        owned.keys()
        == {"name", "elastic_modulus", "poisson_ratio", "density", "yield_stress", "hardening_curve"}
        and _within(owned["elastic_modulus"], _MODULUS)
        and _within(owned["poisson_ratio"], _POISSON)
        and type(owned["yield_stress"]) is float
        and owned["yield_stress"] > 0.0
        and owned["hardening_curve"] is None
    )


#: Everything a new element stores.  One that lacks any of it is left to the
#: ordinary route and its error.
_STORED = frozenset(
    {
        "_hourglass_stiffness_matrix",
        "_internal_forces",
        "_is_3node",
        "_is_4node",
        "_is_6node",
        "_is_8node",
        "_is_quadrilateral",
        "_is_triangular",
        "_mass_matrix",
        "_nl_cache",
        "_nl_cache_key",
        "_qualified_cache_key",
        "_qualified_component_guard",
        "_qualified_components",
        "_qualified_direct_state_token",
        "_qualified_direct_state_tokens",
        "_qualified_plan_state_revision",
        "_stiffness_matrix",
        "director_polarity",
        "drilling_stabilization",
        "element_id",
        "hourglass_stabilization",
        "material_angle_deg",
        "material_direction",
        "material_name",
        "node_ids",
        "pl_stabilization",
        "planar_tolerance",
        "reduced_integration",
        "reference_normal",
        "shell_section",
        "thickness",
        "warped_formulation",
    }
)


def _plain_counter(token: Any) -> bool:
    """True for the package's own mutation counter holding one exact integer."""

    from .fe_core import _QualifiedMutationEpoch

    if type(token) is not _QualifiedMutationEpoch and type(token) is not list:
        return False
    return list.__len__(token) == 1 and type(list.__getitem__(token, 0)) is int


def _plain_value(name: str, value: Any) -> bool:
    if name == "node_ids":
        return type(value) is tuple  # its members: ``_corner_coordinates``
    if name == "_qualified_direct_state_token":
        return _plain_counter(value)
    if name == "_qualified_direct_state_tokens":
        return type(value) is list and all(_plain_counter(token) for token in value)
    kind = type(value)
    return (
        value is None
        or kind is float
        or kind is int
        or kind is bool
        or kind is str
        or (kind is np.ndarray and value.dtype == np.float64)
    )


def _plain_element(element: Any) -> bool:
    """True for an exact element whose every stored value is plain.

    All of them, not only those the formation reads: the shared route reads
    some of them less often than the element's own.
    """

    from .e4_pl_element import QualifiedE4PLShellElement

    if type(element) is not QualifiedE4PLShellElement:
        return False
    owned = object.__getattribute__(element, "__dict__")
    if type(owned) is not dict:
        return False
    for name, value in owned.items():
        if type(name) is not str or not _plain_value(name, value):
            return False
    if not _STORED <= owned.keys():
        return False
    for name in ("shell_section", "material_direction", "reference_normal"):
        if name not in owned or owned[name] is not None:
            return False
    for name in ("drilling_stabilization", "hourglass_stabilization", "pl_stabilization"):
        value = owned.get(name)
        if not _within(value, _STABILIZATION) and not (type(value) is float and value == 0.0):
            return False
    return (
        type(owned.get("thickness")) is float
        and _within(owned.get("planar_tolerance"), _PLANAR_TOLERANCE)
        and _within(owned.get("material_angle_deg"), (-360.0, 360.0))
        and owned.get("reduced_integration") is False
        and type(owned.get("director_polarity")) is int
        and type(owned.get("warped_formulation")) is str
    )


def _corner_coordinates(element: Any, nodes: Any) -> Optional[list]:
    """The four corners from plain node data, or ``None``."""

    from .fe_core import Node

    node_ids = object.__getattribute__(element, "__dict__").get("node_ids")
    if type(node_ids) is not tuple or len(node_ids) != 4:
        return None
    made = []
    for node_id in node_ids:
        node = dict.get(nodes, node_id) if type(node_id) is int else None
        if type(node) is not Node:
            return None
        fields = object.__getattribute__(node, "__dict__")
        if type(fields) is not dict:
            return None
        point = [fields.get("x"), fields.get("y"), fields.get("z")]
        for value in point:
            if type(value) is not float:
                return None
        made.append(point)
    return made


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.sqrt(np.sum(vectors * vectors, axis=-1, keepdims=True))


def _local_shapes(corners: np.ndarray) -> tuple[np.ndarray, ...]:
    """``equation7_frame`` local coordinates of all facets, their largest
    distance from the facet plane, narrowest width (0 outside the allowed
    range) and longest corner-to-corner length, for grouping."""

    first = _unit(corners[:, 2] - corners[:, 0])
    second = _unit(corners[:, 1] - corners[:, 3])
    tangent_1 = _unit(first + second)
    normal = _unit(np.cross(tangent_1, _unit(first - second)))
    tangent_2 = _unit(np.cross(normal, tangent_1))
    shapes = np.stack(
        (
            np.einsum("nij,nj->ni", corners, tangent_1),
            np.einsum("nij,nj->ni", corners, tangent_2),
        ),
        axis=-1,
    )
    # Twice the signed corner triangles over the longest corner-to-corner
    # length: the distance of a corner from the line through its neighbours
    # is never smaller.
    after = np.roll(shapes, -1, axis=1) - shapes
    before = np.roll(after, 1, axis=1)
    twice = before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]
    apart = shapes[:, :, None, :] - shapes[:, None, :, :]
    length = np.sqrt((apart * apart).sum(axis=-1)).max(axis=(1, 2))
    width = twice.min(axis=1) / length
    height = np.abs(np.einsum("nij,nj->ni", corners, normal)).max(axis=1)
    usable = (
        np.isfinite(shapes).all(axis=(1, 2))
        & np.isfinite(height)
        & (width >= _PROPORTION * length)
        & (length >= _LENGTH[0])
        & (length <= _LENGTH[1])
    )
    return shapes, height, np.where(usable, width, 0.0), length


class _Shape:
    """One group of equal facets and its local stiffness, formed on first use."""

    def __init__(self, relative: bytes, facets: int) -> None:
        self._relative = relative
        self._made: Any = None
        self._left = facets  # distinct facets still to come
        self.formed = 0

    def local_stiffness(self, element: Any, material: Any) -> Optional[tuple]:
        if self._made is None:
            try:
                self._made = self._form(element, material)
            except Exception:  # noqa: BLE001 - each facet then reports its own
                self._made = False
        return self._made or None

    def passed(self) -> None:
        """One distinct facet is done, formed here or not."""
        self._left -= 1
        if self._left <= 0:
            self._made = False  # after the last one hold no matrices

    def _form(self, element: Any, material: Any) -> Any:
        from . import e4_pl_element as q4

        points = np.frombuffer(self._relative, dtype=float).reshape(4, 3)
        frame, local, _warpage = q4.equation7_frame(points)
        constitutive, drill_stiffness = element._constitutive_and_drill_stiffness(material, frame)
        made = q4._planar_local_stiffness(
            local,
            q4._coefficients(local),
            constitutive,
            drill_stiffness,
            element.pl_stabilization,
            element.hourglass_stabilization,
            False,
        )
        certificate = made[3]
        if not (
            certificate["relative_backward_error"]
            <= _CERTIFICATION_MARGIN * certificate["relative_backward_error_limit"]
        ):
            return False
        # The solve was certified on the shared coordinates; say so.
        return (*made[:3], {**certificate, "disposition": "CERTIFIED_ON_EQUAL_SHAPE"})


class ShapeReuse:
    """The groups of one assembly request."""

    def __init__(self, facets: dict[int, tuple]) -> None:
        self._facets = facets
        #: Facets formed here less the local formations they needed.
        self.reused = 0

    def components(self, element: Any, material: Any, cache_key: tuple) -> Optional[dict[str, Any]]:
        """The components of *element*, or ``None`` to compute them as usual."""

        entry = self._facets.get(id(element))
        if entry is None:
            return None
        try:
            return self._components(entry, element, material, cache_key)
        finally:
            # The caller asks once per cache key: it then holds the result,
            # or computes it, or stops at its error.
            entry[0].passed()

    def _components(
        self, entry: tuple, element: Any, material: Any, cache_key: tuple
    ) -> Optional[dict[str, Any]]:
        from . import e4_pl_element as q4

        shape, relative, corners, known, scalars = entry
        if material is not known or cache_key[_SHAPE] != relative or _key_scalars(cache_key) != scalars:
            return None
        q4._validate_q4_quadrature_authority(element)
        frame, local, warpage = q4.equation7_frame(corners)
        if warpage > element.planar_tolerance:
            return None
        c = q4._coefficients(local)
        determinants = [c["jc"], *(q4._jacobian(c, r, s)[4] for r, s in q4._GAUSS)]
        if min(determinants) <= 1.0e-12 * q4._local_jacobian_scale(local):
            return None
        shared = shape.local_stiffness(element, material)
        if shared is None:
            return None
        core, pl, hourglass, numerical, total = q4._planar_global_stiffness(frame, *shared[:3], False)
        self.reused += shape.formed > 0
        shape.formed += 1
        return {
            "core": core,
            "physical": core,
            "pl": pl,
            "hourglass": hourglass,
            "numerical": numerical,
            "total": total,
            "frame": frame,
            "jacobian_centre": c["jc"],
            "mixed_condensed": True,
            "legacy_fallback": False,
            "warped_direct": False,
            "warped_formulation": "planar_e4_pl",
            "warpage_ratio": warpage,
            "stationary_solve_policy_id": q4.STATIONARY_SOLVE_POLICY_ID,
            "stationary_solve_diagnostics": shared[3],
        }


_SCALARS = (
    "thickness",
    "drilling_stabilization",
    "hourglass_stabilization",
    "material_angle_deg",
    "director_polarity",
    "pl_stabilization",
    "planar_tolerance",
    "warped_formulation",
)


def _key_scalars(cache_key: tuple) -> tuple:
    """The ``_SCALARS`` as the element's cache key holds them."""
    return (*cache_key[6:10], cache_key[13], *cache_key[18:21])


def prepare(model: Any, items: Sequence[tuple[Any, Any]], mesh: Any) -> Optional[ShapeReuse]:
    """Group the qualified ``(id, element)`` *items* still to be computed.

    ``None`` when there are too few, or when anything the grouping would have
    to read is not a plain stored value.
    """

    from .e4_pl_element import (
        QualifiedE4PLShellElement,
        _q4_all_exact_type,
        _reads_plain_q4_stiffness_inputs,
    )
    from .fe_core import FEMesh

    if len(items) < MIN_ELEMENTS or type(mesh) is not FEMesh:
        return None
    owned_mesh = object.__getattribute__(mesh, "__dict__")
    owned_model = object.__getattribute__(model, "__dict__")
    for owned in (owned_mesh, owned_model):
        if type(owned) is not dict or not _q4_all_exact_type(owned, str):
            return None
    nodes, materials = owned_mesh.get("nodes"), owned_model.get("materials")
    if (
        not isinstance(nodes, dict)
        or not isinstance(materials, dict)
        or not _q4_all_exact_type(dict.keys(nodes), int)
        or not _q4_all_exact_type(dict.keys(materials), str)
        or not _plain_counter(owned_mesh.get("_qualified_direct_state_token"))
    ):
        return None

    elements, corners, plain, cold = [], [], [], 0
    known: dict[str, Any] = {}
    for _element_id, element in items:
        if type(element) is not QualifiedE4PLShellElement:
            return None
        points = _corner_coordinates(element, nodes)
        if points is None:
            return None
        owned = object.__getattribute__(element, "__dict__")
        elements.append(element)
        corners.append(points)
        if not _plain_element(element):
            plain.append(None)
            continue
        warm = owned.get("_qualified_components") is not None
        cold += not warm
        name = owned.get("material_name")
        if warm or type(name) is not str or not name:
            plain.append(None)
            continue
        if name not in known:
            material = dict.get(materials, name)
            if material is None:  # as ``FEModel.get_material``
                material = dict.get(materials, "default")
            known[name] = (
                material
                if _plain_material(material)
                and _reads_plain_q4_stiffness_inputs(mesh, material, element)
                else None
            )
        plain.append(known[name])
    if cold < MIN_ELEMENTS:
        return None

    points = np.array(corners, dtype=float)
    with np.errstate(all="ignore"):
        relative = points - np.mean(points, axis=1, keepdims=True)
    raw = [row.tobytes() for row in relative]
    # Elements of bitwise equal relative coordinates may share one cache key.
    # If one of them is left out all are, so that the first does not decide.
    left_out = {raw[row] for row, material in enumerate(plain) if material is None}
    rows = [row for row in range(len(elements)) if raw[row] not in left_out]
    if len(rows) < 2:
        return None
    scalars = {
        row: tuple(object.__getattribute__(elements[row], "__dict__")[name] for name in _SCALARS)
        for row in rows
    }
    distinct: dict[tuple, int] = {}
    for row in rows:
        distinct.setdefault((id(plain[row]), scalars[row], raw[row]), row)
    first = np.fromiter(distinct.values(), dtype=int, count=len(distinct))
    tolerance = np.array([scalars[row][6] for row in first])
    thickness = np.array([scalars[row][0] for row in first])
    with np.errstate(all="ignore"):
        shapes, height, width, length = _local_shapes(relative[first])
        # Well inside the planarity limit, so that the exact warpage agrees.
        usable = (
            (width > 0.0)
            & (height <= 0.25 * tolerance * length)
            & (thickness >= _THICKNESS[0] * length)
            & (thickness <= _THICKNESS[1] * length)
        )
        # Buckets a few limits wide.  Equal facets on two sides of a bucket
        # edge are only a missed reuse.
        quantum = 2.0 ** np.ceil(np.log2(np.where(usable, 1.09 * width, 1.0))) * (
            4.0 * _RELATIVE_LIMIT
        )
        buckets = np.round(shapes / quantum[:, None, None]) + 0.0

    groups: dict[tuple, list[int]] = {}
    for index, key in enumerate(distinct):
        if usable[index]:
            groups.setdefault((key[0], key[1], quantum[index], buckets[index].tobytes()), []).append(index)
    keys = list(distinct)

    def order(index: int) -> tuple:
        return tuple(np.frombuffer(keys[index][2])), keys[index][2]

    chosen: dict[tuple, _Shape] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        source = min(members, key=order)
        equal = [
            index
            for index in members
            if float(np.abs(shapes[index] - shapes[source]).max())
            <= _RELATIVE_LIMIT * min(float(width[index]), float(width[source]))
        ]
        if len(equal) > 1:
            shape = _Shape(keys[source][2], len(equal))
            for index in equal:
                chosen[keys[index]] = shape
    if not chosen:
        return None
    facets = {}
    for row in rows:
        shape = chosen.get((id(plain[row]), scalars[row], raw[row]))
        if shape is not None:
            facets[id(elements[row])] = (shape, raw[row], points[row], plain[row], scalars[row])
    return ShapeReuse(facets)

"""Build many shell elements in one batch.

``create_shell_elements`` gives the same elements as calling
``create_shell_element`` once per specification, at a lower guard cost.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Iterable, List

from .e4_pl_element import _q4_class_authority_window
from .elements import ShellElement, create_shell_element

__all__ = ["create_shell_elements"]

_REQUIRED_KEYS = ("element_id", "node_ids")


def create_shell_elements(specs: Iterable[Mapping[str, Any]]) -> List[ShellElement]:
    """Create shell elements from keyword mappings, in one guarded batch.

    Each item of ``specs`` is a mapping of the keyword arguments of
    :func:`create_shell_element`: ``element_id`` and ``node_ids`` are required,
    ``material_name``, ``formulation`` and the element options (``thickness``,
    ``reference_normal`` ...) are optional.  The result lists the elements in
    the order of ``specs``; each equals what ``create_shell_element(**spec)``
    returns for the same input.  Add them to a model with ``add_element``.

    All specifications are read first.  The constructions then run inside one
    qualified Q4 class-authority window (the owner's G2 cadence, see
    ``e4_pl_element._make_q4_class_authority_window``): the class and
    namespace checks of the qualified Q4 shell run on first use and again when
    the batch ends, instead of twice per element.  Per-element instance,
    quadrature and runtime checks are unchanged.  Elements are returned only
    after that closing check passes; if any construction or the closing check
    raises, the error propagates and no element is returned.

    Limit (the window's trust boundary): a change to a guarded solver class
    made and undone inside one batch is not detected.  A change that is still
    present when the batch ends is refused.
    """

    requests = []
    for spec in specs:
        if not isinstance(spec, Mapping):
            raise TypeError(
                "create_shell_elements specifications must be mappings of "
                "create_shell_element keyword arguments"
            )
        request = dict(spec)
        missing = [key for key in _REQUIRED_KEYS if key not in request]
        if missing:
            raise TypeError(
                "shell specification is missing " + ", ".join(missing)
            )
        requests.append(request)

    built: List[ShellElement] = []
    with _q4_class_authority_window():
        for request in requests:
            built.append(create_shell_element(**request))
    return built

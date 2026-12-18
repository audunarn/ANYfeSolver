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


def create_shell_elements(specs: Iterable[Mapping[str, Any]]) -> List[ShellElement]:
    """Create shell elements from keyword mappings, in one guarded batch.

    Each item of ``specs`` is a mapping of the keyword arguments of
    :func:`create_shell_element` (``element_id``, ``node_ids``,
    ``material_name``, ``formulation``, ``thickness``, ``reference_normal``
    ...).  The specifications are read and built one at a time, in order, so
    the result and any error equal those of the loop
    ``[create_shell_element(**dict(spec)) for spec in specs]``.  Add the
    returned elements to a model with ``add_element``.

    The loop runs inside one qualified Q4 class-authority window (the owner's
    G2 cadence, see ``e4_pl_element._make_q4_class_authority_window``): the
    qualified Q4 class and namespace checks run on their first use and again
    when the batch ends, instead of before and after every Q4 construction.
    Per-element instance, quadrature and runtime checks, and the checks of
    every other shell formulation, are unchanged.  The elements are returned
    only after the closing check passes; if a construction or the closing
    check raises, the error propagates and no element is returned.

    Limits (the window's trust boundary): a change to a class guarded by the
    qualified Q4 checks that is made and undone between two of its checks
    inside one batch may go undetected; a change still present when the batch ends is refused if the
    batch used a qualified Q4 guard (built a qualified Q4 shell, or caller
    code inside the batch called a guarded qualified Q4 method).  A batch that
    uses no qualified Q4 guard runs no Q4 class check, exactly as one-by-one
    construction of other formulations.  Caller code
    that runs inside the batch (spec iteration, conversion hooks of option
    values) is inside the window: a qualified Q4 it builds itself is accepted
    by the window's earlier check, and the batch still raises at its end if the
    change persists.  When the closing check refuses, the qualified Q4
    elements built in the batch have their derived caches dropped by the
    window, as a per-call refusal drops those of the refused element.

    Stated limits of this guarantee:

    * A change to a guarded class that is made and restored between two guard
      checks may go undetected.
    * Caller code running inside the batch may keep elements it builds itself,
      even if the batch then refuses.
    * Exception tracebacks, including chained causes, may hold partly
      constructed elements, as in one-by-one construction.
    * The batch does not control when caller-owned objects (``specs`` itself,
      spec mappings and their values) are finalised; their finalisers may run
      after the window closes.
    * ANYfeSolver's classes, descriptors, guard machinery and finalisers are
      trusted.  Replacing them at run time is unsupported.
    """

    built: List[ShellElement] = []
    try:
        with _q4_class_authority_window():
            # The same protocol calls as the reference loop: one iter(), then
            # next() and dict() per item.
            iterator = spec = None
            try:
                iterator = iter(specs)
                while True:
                    try:
                        spec = next(iterator)
                    except StopIteration:
                        break
                    built.append(create_shell_element(**dict(spec)))
            finally:
                # As in the reference loop, each spec stays referenced until
                # the next one is requested.  Release the iterator and the last
                # spec while the window is still open, on success and on
                # failure, so the traceback of a failed batch does not keep
                # them alive.
                iterator = spec = None
    except BaseException:
        # The elements of a failed batch must not reach the caller through the
        # result list in the traceback's frame locals.
        built.clear()
        raise
    return built

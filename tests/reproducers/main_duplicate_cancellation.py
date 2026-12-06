"""Standalone reproducer: main reports a mechanism hidden by cancelling duplicates as resolved.

Run against any checkout: ``python tests/reproducers/main_duplicate_cancellation.py``
(with that checkout's ``src`` on PYTHONPATH). Entry (6, 6) is stored as
2^56, -1, -2^56, 1: exactly 0, so DOF 6 is a mechanism; floating summation
gives 1.

Expected output on main 4f15493: ``resolved`` (false pass). KNOWN DEFECT, kept on
the two-stage branch (owner, "limit the input", 2026-12-05): a noncanonical K is
not admitted to the two-stage path and gets main's classifier without a budget,
so both lines print main's ``resolved``, with or without PyPardiso.
"""
import numpy as np
from scipy import sparse

import anyfesolver.inertia_relief as ir

data = np.r_[2.**56, -1., -2.**56, 1., 1.]
indices = np.r_[6, 6, 6, 6, 7]
indptr = np.r_[np.zeros(7, dtype=int), 4, 5]
K = sparse.csr_matrix((data, indices, indptr), shape=(8, 8))
result = ir._mechanism_check(K.copy(), np.eye(8, 6), np.ones(8), None)
print("exact entry (6, 6):", sum(int(v) for v in data[:4]), "floating sum:", K.toarray()[6, 6])
print("mechanism check:", result["status"], result.get("refusal", ""))
if hasattr(ir, "_STAGE1_APPLICATION_BUDGET"):
    ir._STAGE1_APPLICATION_BUDGET = 0
    result = ir._mechanism_check(K.copy(), np.eye(8, 6), np.ones(8), None)
    print("after a forced handover:", result["status"], result.get("refusal", ""))

"""Standalone reproducer: main's mechanism classifier false-passes nearly dependent rigid columns.

Run against any checkout: ``python tests/reproducers/main_near_dependent_rigid.py``
(with that checkout's ``src`` on PYTHONPATH). On main 4f15493 the classifier is
``_mechanism_check``; on the two-stage branch it is stage 1,
``_lanczos_mechanism_check`` (unchanged), whose verdicts stand. Codex astra r2:
six full-rank but nearly dependent rigid columns (R[:, 1] - R[:, 0] = 1e-26 e_3);
QR cannot recover span(R), and the exact elastic complement holds -0.5.

Expected output on main and in stage 1: ``resolved`` with minimum ~4e-11 (false
pass). Stage 2 refuses (rigid modes numerically dependent). Not fixed in stage 1
by contract; a confined fix would refuse when sigma_min of the normalized rigid
columns is below a threshold, before Lanczos (owner decision).
"""
import numpy as np
from scipy import sparse

import anyfesolver.inertia_relief as ir

R = np.zeros((8, 6))
R[:2, :2] = 1.
R[2, 1] = 1e-26
R[3:7, 2:] = np.eye(4)
K = np.diag([0., 0., 4e-11, 0., 0., 0., 0., 1.])
K[:2, :2] = [[-.25, .25], [.25, -.25]]
K = sparse.csr_matrix(K)

stage1 = getattr(ir, "_lanczos_mechanism_check", None)
main = (lambda: stage1(K, R, np.ones(8), None, 10**9)) if stage1 else (lambda: ir._mechanism_check(K, R, np.ones(8), None))
result = main()
print("main classifier:", result["status"], result.get("minimum_eigenvalue"))
print("exact complement eigenvalue along (1,-1)/sqrt(2):", K[0, 0]-K[0, 1])
if hasattr(ir, "_certified_mechanism_check"):
    certificate = ir._certified_mechanism_check(K, R, np.ones(8), None)
    print("stage 2 certificate:", certificate["status"], certificate.get("error"))

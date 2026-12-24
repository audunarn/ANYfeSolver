# Linear inertia relief

`solve_inertia_relief` computes the constant rigid acceleration of a free body,
balances its applied load with mass-derived inertial loads, and solves for the
elastic deformation in the accelerating frame. It supports one connected
free-free linear beam/shell assembly, including homogeneous internal MPCs.

```python
from anyfesolver import solve_inertia_relief

result = solve_inertia_relief(model, load_case)
if result.converged:
    print(result.acceleration_at_center_of_mass)  # global m/s²
    print(result.angular_acceleration)           # global rad/s²
    elastic = result.recover()                  # existing stress/strain recovery
else:
    print(result.status, result.error, result.diagnostics)
```

The full signature is:

```python
solve_inertia_relief(
    model, load_case=None, *, reference_point=None, session=None,
    resource_config=None, cancellation_token=None, progress_callback=None,
) -> InertiaReliefResult
```

## Physical equations and coordinates

The six physical columns of `R` are ordered `Tx, Ty, Tz, Rx, Ry, Rz`. At reference
point `O`, a nodal acceleration is `a_O + alpha × (x - O)`, with nodal angular
acceleration `alpha`. Using the canonical assembled mass matrix:

```text
G = R.T M R
G a = R.T F
F_inertia = -M R a
F_effective = F + F_inertia
```

The reference defaults to the centre of mass. An explicit finite global
`reference_point=(x,y,z)` changes the reported translational acceleration and
moment reference; it preserves physical acceleration fields, inertial loads and
elastic strains. The solve uses a centred generalized-coordinate congruence of
the full coupled rigid-inertia equation, avoiding large global-origin moments.
Section rotary inertia, generalized-section mass coupling, point masses and the
model's consistent/lumped selection all enter the same `M`. In particular, the
default two-node beam uses its existing lumped formulation unless its section
selects `consistent_mass=True`. Inertia relief does not change that selection.

After homogeneous MPC reduction `u=Tq`, the existing augmented nullspace solve
enforces `Q.T q=0`. `Q` is an orthonormal gauge basis, and its coefficients are
not physical accelerations. Reported displacements describe elastic deformation
in this gauge; they do not include an integrated free-flight trajectory.

## Admission, status and recovery

Physical supports, nonzero affine offsets, constraints removing rigid directions,
disconnected/isolated nodes, solid models, native nonlinear configurations,
follower pressure and load-case-only `added_node_masses` are rejected with
`InertiaReliefError`. Attach physical point masses through `model.add_point_mass`.
The native-element exclusion does not exclude a reference-linear profile merely
because it shares a shell-family name. The current public S3 factory selects the
linear V2D profile; supply its authoritative `reference_normal`. Manufactured
shell acceptance covers that S3 profile and E4-PL Q4 elements. Dormant native
total-Lagrangian prototypes retain their exclusion.
Beam-to-shell couplings are admitted in both forms, to one shell node
(`CoupledBeamShellElement`) and interpolated over several
(`InterpolatedBeamShellMPCElement`). A coupling whose offset does not match the node
positions resists a rigid rotation and is refused like any other restraint.
Both declared and directly assigned point masses must be finite, nonnegative and
reference existing nodes. Total mass must be positive and all six rigid-inertia
directions numerically resolved. Semidefinite full mass matrices are permitted;
the algorithm never inverts the full `M`.

Numerical failure returns a nonconverged result whose `displacements` is `None`.
For example, `unresolved_elastic_stiffness` identifies an additional/negative/unresolved
elastic stiffness mode, or an unconverged bounded Lanczos classification. No
artificial support or physical stiffness is introduced to make a case pass.
The rank-six lift used by the classifier is solely a numerical spectral device.
Stage 1 requires a scaled elastic lower margin above `1e-12` with eigenpair
residual at most `1e-13`; stage 2 requires a certified lower bound of the smallest
scaled elastic eigenvalue above `1e-12` (and refuses up to about `2e-12`). A more
ill-conditioned valid structure can therefore be refused.

Mechanism classification has two stages (`diagnostics["mechanism"]["decided_by"]`).

Stage 1 (`stage1_lanczos`, method `scaled_projected_lanczos`) is main's
classifier, unchanged: unshifted restarted Lanczos for the smallest eigenvalue of
the lifted operator (workspace up to 256 columns, at most 2000 ARPACK
iterations). It runs under a budget of 8,000 operator applications, the final
residual application included (a verdict that would need application 8,001 hands
over). A stage-1 refusal stands; an exhausted budget hands over to stage 2.

A stage-1 pass needs a second search to agree (2026-12-24, owner approved). ARPACK
can lose an elastic eigenvalue that is exactly zero: its convergence test is
relative to the eigenvalue, so that mode never counts as converged, and the search
reports the next one. A body with a mechanism then passed, at any size. The second
search runs the same Lanczos method and limits, from another start vector, on the
operator plus 2^-10 times the identity, and takes the 2^-10 off its eigenvalue
again. If it does not pass the same two limits as above, the body is refused;
`first_search_eigenvalue` and `first_search_applications` then hold what the first
search reported. If it agrees, the first search's fields are reported unchanged,
with `second_search_eigenvalue` and `second_search_applications`. A second search
that settles nothing (no convergence, or a residual above its limit) hands over to
stage 2 like an exhausted budget, and without a budget the body is refused. The
budget applies to each search on its own, so a pass may use up to twice 8,000
applications. No limit changed, but a sound body can now be refused where it passed
before if the eigenvalue computed by the second search exceeds the gate by no more
than its residual, which happens for a true eigenvalue within about `1e-15` of the
gate, or if the second search does not settle. Two
agreeing searches are strong evidence, not a proof; only stage 2 proves a bound.
Measured on main: every inertia-relief test model except the two 3,078-DOF
refined bars needs at most 898 applications, 150-DOF thin shell panels need
338-7,325, the refined bars need 25,474 (resolved) and 27,138 (refused), and
folded or flat S355 plates of 294 DOFs and more did not finish within 40,000.
Stage 1 does not prove that its eigenvalue is the smallest (for example, nearly
dependent rigid columns can pass; see `tests/reproducers/main_near_dependent_rigid.py`).

Stage 2 (`stage2_certificate`, method `bordered_inertia_count_at_gate`,
`stage1_application_budget`; design B, owner decisions D1-D4 of 2026-12-04) answers
the gate predicate directly with one inertia count; it computes no eigenvalue,
eigenpair or Lanczos iteration (`operator_applications` 0).

Input limit (owner, "limit the input", 2026-12-05). Admission is decided first, before
any budgeted run (`_stage2_admission`), from the arrays themselves (scipy's cached
`has_sorted_indices`/`has_canonical_format` flags are never read or trusted) and
without writing anything to `K`. Admitted is only: exactly `csr_matrix` or
`csr_array` (no subclass); square and nonempty; `data` native float64, `indices` and
`indptr` native int32 or int64; each a writeable, aligned, contiguous 1-D plain
`ndarray` that owns its memory or is a slice of a plain `ndarray` that does (scipy's
`prune` leaves such slices in every assembled `K_red`, the tripod's included); the
three arrays not overlapping; `indptr` of length `n + 1`, from 0, monotone, ending at
the common length of `indices` and `data`; column indices in range and strictly
increasing in every row (sorted, no duplicates); finite `data`. **Any other input
behaves exactly as main**: main's classifier without a budget, on the caller's object
itself (so main's in-place coalescing and main's errors are reproduced), with
`decided_by` `stage1_lanczos` and the reason in `stage2_inadmissible`; it never sees a
budgeted run or anything of stage 2. An admitted `K` is replaced, for both stages and
the rerun, by a twin: a new object of `K`'s type over read-only views of its arrays
(or private copies scipy's constructor makes, for example when it narrows int64
indices of a `csr_matrix`), marked canonical; stage 1 on the twin computes exactly
what main's classifier computes on `K`.

Order (owner contract, 2026-12-05). Stage 1 runs first on the twin and nothing of
stage 2 runs until its budget is exhausted: no import of `pypardiso`, no environment
write, no MKL call. Every case stage 1 decides within the budget is main's result
(same verdict and fields plus `decided_by` and the second search's fields, no added
import, environment change or warning), unless the second search refuses it.

Large bodies: certificate first (2026-12-23). For an admitted `K` of 20,000 free DOFs
or more (`_CERTIFICATE_FIRST_DOFS`) without a zero-stiffness row outside the rigid
span, the certificate runs before stage 1. Only `resolved` is used from that run
(`decided_by` `stage2_certificate`, `certificate_first` true,
`stage1_application_budget` 0). After any other outcome, a refusal included,
stage 1 runs under its budget as described above, and if it exhausts the budget
the same stage-2 outcome is reused rather than computed twice. If stage 1 decides,
the stage-2 outcome is reported in `certificate_outcome`. A stage-1 pass does not
stand against a D1 count that contradicts it (2026-12-24, owner approved): the count
proves an elastic eigenvalue at or below the shift plus the three allowances, so a
stage-1 eigenvalue whose lower margin lies above that is not the smallest, and the
body is refused with the certificate's fields and `contradicted_search_eigenvalue`.
A stage-1 eigenvalue inside the refused band is no contradiction and still passes.
A body stage 1 would have refused within its budget passes only when the certificate
proves it. The accepted side effects of
stage 2 (below) then occur without a handover. Smaller bodies are unchanged.

After the handover (`_stage2`), in this order:

1. PARDISO must be usable: installed, `MKL_INTERFACE_LAYER` not ILP64, the MKL layer
   read back as LP64, and one count of the 2-by-2 reference `[[2, 1], [1, -2]]`
   returning exactly (1, 1) with a clean release and a finite check-solve factor
   error bound of at most `1e-12` (a NaN solve makes PARDISO unusable). This exercises the wrapper,
   layer, factorization, check solve and release before any stage-2 verdict can
   stand (so a wrapper without a working `PyPardisoSolver`, a raising wrapper or an
   ILP64 layer never yields D2).
2. The certificate.

One rule covers these outcomes: only `resolved`, the owner's D1 (`refusal`
`D1_refused_band`: a successful count with more than six negative pivots), D2
(`refusal` `D2_magnitude_range`) stand, and only from a run
that raised nothing. Everything else reruns stage 1 **without a budget** (main's
result, `decided_by` `stage1_lanczos`, the reason in `stage2_unavailable`): PARDISO
unavailable or unusable, any exception, allowances over the cap or not finite, a PARDISO failure of any kind
(perturbed pivots, a failed check solve, a factor bound over its limit) and a failed
release of PARDISO's native memory. There are two counts, the 2-by-2 reference of
the usability check and one count of the bordered matrix, and no retry (no other
backend). Main's stage 1 is not bit-reproducible run to run (its
operator-application count varies), so "as on main" means the same code path and
gates, not identical counts.

Side effects accepted after the handover (owner, 2026-12-05; only verdicts are
judged): importing `pypardiso` and loading `mkl_rt`; `PYPARDISO_MKL_RT` set by
`linalg._ensure_mkl_rt_env` (left set when stage 2 then falls back);
`MKL_Set_Interface_Layer` fixing the process-wide MKL interface layer (LP64 or
GNU,LP64, the one the environment selects); MKL's own thread pool and native
memory, including MKL threads beyond `solver_threads` when MKL is loaded inside the
first count; NumPy floating-point warnings (for example underflow under
`np.errstate(under="warn")`) from forming the certified matrix; and the stage-1
rerun's own effects (main's).

KNOWN DEFECT of main (cancelling duplicates; kept, owner 2026-12-05). Main 4f15493
classifies the floating sum of duplicate entries. With cancelling duplicates that sum
can differ materially from the exact sum: entry `(6, 6)` stored as `2^56, -1, -2^56, 1`
is exactly 0 (a mechanism), main sums it as 1 and reports `resolved`
(`tests/reproducers/main_duplicate_cancellation.py`). A noncanonical `K` is outside
the admitted input, so it gets main's path and main's false pass, whatever its size,
budget or PARDISO; the earlier typed refusal (`duplicate_cancellation`) is withdrawn.
Tests that expected the refusal now assert main's verdict and are named
`*known_defect*`.

Notation: `K` the stored reduced stiffness (canonical CSR in stage 2), `D = diag(scale)`, `R` the stored rigid columns,
`W = D^-1 R` (the rigid span), `N` the computed largest absolute row sum of the
formed symmetric matrix (`stiffness_scale`; the gate is relative to this float),
`A* = sym(D K D)/N` in exact arithmetic, `A` the formed float matrix, `V` the float
border (columns of `R/scale`, normalized), `C_X(M)` the compression of `M` onto
span(X)^perp, `u = 2^-53`, `eta = 2^-1074` (it bounds the model's absolute
underflow error 2^-1075; note `2.**-1075` is 0.0 in binary64), gate `g = 1e-12`.

What a `resolved` stage-2 verdict proves (D3; it makes no claim about what stage 1
or main would have returned):

> lambda_min(C_W(A*)) >= `certified_lower_bound` > 1e-12, i.e. the quadratic form
> of `sym(D K D)` exceeds `1e-12 N ||x||^2` on span(W)^perp. Consequently
> `sym(K)` has at most six non-positive eigenvalues and `dim ker(K) <= 6`
> (a null vector `x` has `x' K x = 0`, so `ker(K)` meets the complement only at 0).

It does **not** prove `ker(K) ⊆ span(R)`: that needs `K R = 0` exactly, which no
stage checks (the upstream stiffness-nullspace gate is relative, `1e-10`).
Counterexample: `D = I`, `R = [e1..e6]`, `K = v v'` with `v = e7 + 2^-40 e6`
resolves, yet `e6 - 2^-40 e7` is a null vector outside span(R). This is the same
predicate as main's classifier (smallest eigenvalue of the compression onto the
rigid complement), now certified; the design is sound for that predicate.

Assumptions: (F1) IEEE binary64, round to nearest, with the standard model
`fl(x op y) = (x op y)(1 + d) + e`, `|d| <= u`, `|e| <= 2^-1075`, `d e = 0`, in NumPy,
SciPy, BLAS/LAPACK and MKL in any summation order (FMA allowed); and (D4, PARDISO
backend only) the PARDISO factor's backward error is at most one solve's normwise
backward error times `||B||_inf`. Everything else is proved by the lemmas below.
It is about the stored `K_red` and `R`; forming them is upstream and shared with
stage 1 and the solve. Stage 2 runs only on a canonical `K` and never modifies it.

Procedure:

1. Admission (D2). Finite `K`, finite positive `scale`; the largest absolute row
   sum of `D K D` and of its symmetric part must lie in `[1e-200, 1e200]`, else
   `unresolved` ("Stiffness magnitude out of certified range"). Stage 1 is
   unchanged and still has no such admission. `n = 6` and zero rows outside the
   rigid span are settled by stage 1 before any handover (stage 2 refuses `n <= 6`).
2. Form `A` entry by entry (Lemma A) and the border `V` (Lemma R).
3. Allowances: formation `delta_A`, rigid span `delta_R`; the factor allowance is
   what is left of the cap, `cap - delta_A - delta_R` (cap `1e-12`,
   `allowance_cap`). Shift `t = g (1 + 2^-40) + delta_A + delta_R + allowance`
   (`inertia_shift`, `2e-12` to about 1e-24).
4. One LDL^T count of `B = [[A - t I, V], [V.T, 0]]`: PARDISO Bunch-Kaufman with
   explicit settings and no perturbed pivot, whose factor-error bound must be at
   most `factor_error_limit = allowance/kappa - (u (alpha + t) + eta)`. Any failure
   is "Inertia count unavailable" (`inertia_count_unavailable`) or a bound refusal;
   the dispatcher then runs stage 1 without budget, as for every stage-2 outcome
   other than `resolved`, D1, D2. A pending cancellation is observed before the count.
5. `resolved` iff the negative count is exactly 6 (positive `n`), the factor
   allowance `delta_E = kappa (factor bound + u (alpha + t) + eta)` fits, and
   `certified_lower_bound = t - delta_A - delta_R - delta_E` (rounded down) exceeds
   the gate. A count above 6 refuses: the factored (perturbed) bordered matrix has
   more negative pivots, so the smallest elastic eigenvalue is not proven above the
   gate (it may be up to `t` plus the allowances; no claim that it is below `t`).

Lemmas (each constant derived; `alpha` = an upper bound of `||A||_inf >= ||A||_2`):

- Lemma U (evaluating a bound; class 2b). Scalar bound steps (`delta_R`, the
  allowance, `t`, `phi`, `kappa`, the diagonal term, the factor limit, `delta_E`,
  `nu`, `s`, `sigma_V`, `f`, the Gram rounding, the certified lower bound, the
  backward-error quotient) are evaluated in exact rational arithmetic with outward
  rounding to a float; square roots are rounded outward and checked by squaring
  exactly. Vector reductions (row sums of `delta_A`, `alpha`, `||V||_F^2`,
  `||B||_inf`, and the residual of the backward-error
  bound) are formulas of `+`, `x`, `sqrt` and division by exact floats on
  nonnegative operands. With `p` the largest number of roundings on any
  input-to-result path counted with multiplicity (an intermediate used twice counts
  twice; this is why repeated squaring is not covered by an operation count), `r`
  the total number of roundings and `a` a bound of the factor by which later
  operations scale an absolute error, computed `>= exact (1-u)^p - r eta a`, so
  `exact <= (computed + r eta a)/(1 - p u)` (`_upper`; `_lower` symmetric). Each call
  states its `p`, `r`, `a`: `delta_A` (`p = k + 12`, `a = 1e200 k`, `k` the largest
  row length), `alpha` and `||B||_inf` (`k + 1`), `||V||_F^2` (`6n + 1`), backward
  error numerator (`70`: rows over 64 terms are exactly rounded).
- Lemma A (formation, class 2a). `K` is canonical (one stored value per entry;
  Lemma U amplification `2e200 k`). `p_ij = fl(fl(d_i k_ij) d_j)`; `s = p` if exactly symmetric, else
  `fl(fl(p_ij/2) + fl(p_ji/2))`; `a_ij = fl(s_ij/N)`. Then
  `|a_ij - a*_ij| <= 5u h_ij/N + eta (10 + 2 max d)/N + eta` with
  `h_ij = (|p_ij| + |p_ji|)/2` (three relative roundings and their second-order
  terms, `< 4.01 u`) and the absolute underflow terms: the first product may underflow before it is
  multiplied by the second scale (`max d`), the halving and the division add `eta`
  each. Nonzero only on the pattern of `K + K.T`. `A - A*` is symmetric, so
  `||A - A*||_2 <= ` its largest row sum `= delta_A` (`allowances.formation`). Weyl:
  compressions onto one subspace move by at most `delta_A`.
- Lemma R (rigid span). `V_ij = fl(fl(R_ij/d_i) c_j)` and `W c = D^-1 R diag(c)`
  give `||V - W c||_2 <= f = 2.01 u ||V||_F + sqrt(6n) 1.01 eta (2 + max c)`
  (`rigid_perturbation_bound`). `sigma_min(V) >= sigma_V` (`rigid_sigma_min_bound`)
  from an exact rational Cholesky test of `G - tau I` with `G` (the exactly rounded
  Gram matrix of `V`) and the float `tau` converted exactly (not the rounded
  `fl(G - tau I)`), less the Gram rounding
  `1.01 u (1.01 sqrt(G_ii G_jj) + |G_ij|) + 2 n eta` (Frobenius). For any
  `w = W c y`, `dist(w, span V) <= f ||y|| <= f ||w||/sigma_min(W c)`, so
  `s = f/(sigma_V - f)` bounds the sine of the largest principal angle
  (`rigid_subspace_sine_bound`; `sigma_V <= 2f` or `s >= 0.5` refuses as dependent
  rigid columns). Compressions of a symmetric `M` (`||M||_2 <= alpha`) onto
  complements at sine `s`: for the minimizer `x` of one, `y = P x` has
  `||x - y|| <= s`, `||y||^2 = 1 - ||x - y||^2`, and
  `y'My <= lambda + 2 s alpha + s^2 alpha`; hence
  `|lambda_P - lambda_Q| <= 2 alpha s/(1 - s) = delta_R` (`allowances.rigid_span`).
- Lemma E (count to eigenvalue, the congruence constant). Let `V = Q R_V` (exact
  thin QR) and `[Z, Q]` orthogonal. `T = diag(I, R_V^-1)` maps `B` to the
  orthonormal border; in the basis `[Z, Q, I_6]`,
  `B_Q = L.T diag(C - t I, Gamma) L` exactly, with `C = Z.T A Z`,
  `Gamma = [[Q.T (A - tI) Q, I], [I, 0]]`, `L = [[I, 0], [N, I]]`, `N = [0; Q.T A Z]`
  (the Schur complement of `Gamma` is exactly `C - t I`). `||L^-1||_2 = phi(||N||)`
  with `phi(a) = (a + sqrt(a^2 + 4))/2 <= phi(alpha)`; `Gamma`'s eigenvalues are
  `(g_i +- sqrt(g_i^2 + 4))/2`: six negative, all of modulus at least
  `nu = 2/(alpha + t + sqrt((alpha + t)^2 + 4))` (about 0.6). A perturbation `E` of
  `B` becomes at most `kappa ||E||` on `diag(C - tI, Gamma)` with
  `kappa = phi(alpha)^2/min(1, sigma_V)^2` (`congruence_constant`, about 2.6-2.7 on
  the test models and the tripod; the review's inferred 9-16 is not needed). If
  `C` had an eigenvalue `<= t - delta` with `kappa ||E|| < delta < nu`, the seventh
  smallest eigenvalue of `diag(C - tI, Gamma)` would be `<= -delta`, and by Weyl
  that of the perturbed matrix negative: seven negative pivots. So a count of 6
  for `B + E` proves `lambda_min(C_V(A)) >= t - kappa ||E||`. `E` is the factor's
  backward error plus the rounding of the shifted diagonal (`u (alpha + t) + eta`).
- PARDISO (D4, assumed): `factor_error_bound = BE x ||B||_inf` with `BE` an upper
  bound of the exact normwise backward error of the computed check solve: per row
  with `k_i <= 64` terms `|B x - b|_i <= 1.01 (|fl(B x - b)|_i + gamma_{k_i+1} fl(|B||x|)_i)`;
  longer rows (the dense rigid border) are summed exactly rounded (`math.fsum`),
  `|B x - b|_i <= |r_i| + 1.01 u (m_i + |r_i|)`; plus underflow, over a
  lower bound of `||B||_inf ||x||_inf + ||b||_inf`; any overflow or nonfinite value
  gives `inf` (`inertia_solve_backward_error`, kind
  `assumed_from_solve_backward_error`), checked against `factor_error_limit`.
- Chain: `lambda_min(C_W(A*)) >= lambda_min(C_W(A)) - delta_A >=
  lambda_min(C_V(A)) - delta_A - delta_R >= t - delta_E - delta_A - delta_R > g`.

Result changes against the previous stage 2 (and main where stage 2 runs):
models whose smallest scaled elastic eigenvalue lies in `(1e-12, 2e-12]` (plus
about 1e-24) now refuse (D1); `||D K D||_inf` outside `[1e-200, 1e200]` now refuses
in stage 2 (D2; for example `diag(1e308, 5e307)` and subnormal-range stiffness,
which the previous stage 2 resolved); the subnormal-range false pass of the
previous stage 2 (2-DOF mechanism with `c = 1e-315`) is now refused, as are the
review's mixed-scale underflow case. Input outside the admitted class (any
noncanonical, nonfinite, non-float64 or non-plain `K`) gets main's classifier without
a budget. Within the stage-1 budget, budgeted stage 1 decides as on main. After the
handover, without a usable PARDISO, and with
PARDISO but no clean count (for example perturbed pivots at 3,078 DOFs) stage 1
without a budget decides as on main.

Diagnostics (stage 2): `status`, `method`, `elastic_dimension`, `eigenvalue_gate`,
`operator_applications` (0), `allowance_cap`, `stiffness_scale`,
`rigid_sigma_min_bound`, `rigid_perturbation_bound`, `rigid_subspace_sine_bound`,
`allowances` (`formation`, `rigid_span`, `factor`), `inertia_shift`,
`congruence_constant`, `factor_error_limit`, `inertia_negative`, `inertia_positive`,
`inertia_eigenvalues_below_shift`, `inertia_backend` (`pardiso`),
`factor_error_bound`, `factor_error_bound_kind`, `inertia_solve_backward_error`
(PARDISO), `certified_lower_bound`. Main's `minimum_eigenvalue`,
`eigenpair_residual` and `eigenvalue_lower_margin` are absent on this route (no
eigenpair is computed; `decided_by` names the route). Stage-1 routes may carry
`stage2_unavailable` (reason). Removed against the previous stage 2: `ritz_*`,
`certified_group_size`, `residual_bound_terms`, `factorization_backend*`,
`krylov_dimension`, `max_iterations`, `rigid_lift`, `residual_gate`,
`rigid_basis_orthogonality_bound`, `rigid_subspace_angle_bound`,
`inertia_backend_failures`, `pardiso_unavailable`, `inertia_release_error`.

Measured on the 385,992-DOF floating tripod (saved inputs, 4 threads, PyPardiso
0.4.7, MKL 2026.0.0), after the final fix round: `resolved`, stage 2 in 10.5 s,
process peak working set 2.26 GB (0.36 GB before the call), PARDISO solve backward
error bound 1.4e-17, factor allowance used 1.4e-14, certified lower bound 1.98e-12
(the pre-design-B stage 2 refused this model).
At this size the certificate now runs first, so stage 1 (512 s on this model, without
a verdict) is not run.

Stage 1 observes a pending cancellation before its budget hands over.

Operator-application counts are reported per stage; there is no fixed wall-time
promise, and every operator application observes cancellation. The batch memory
preflight still reserves the stage-1 256-column Lanczos workspace and does not
price the transient stage-2 PARDISO factorization.

`SolveCancelled` propagates from existing cancellation safe points, including
Lanczos iterations. Sparse third-party factorizations remain synchronous; a
pending cancellation is observed immediately after control returns.

`result.recover()` uses the unchanged source model and existing elastic recovery.
It refuses failed or stale results. There are no physical support reactions in
this profile. Internal MPC forces are available separately in
`result.constraint_forces`, computed against the effective load. The full
`K u - F_effective` may contain legitimate MPC forces; its reduced `T.T`
projection measures elastic equilibrium. Gauge multipliers and inertial loads
are not reported as support reactions.

## Known limits

Two gaps in the stage-2 input admission (`_stage2_admission`) are accepted by the
owner as documented limits. Both are review findings, both need a deliberately
constructed object, and no wrong result has been shown for either. For these two
inputs the "Admitted is only" statement above is wider than intended.

1. A `data` array of a float64 dtype with named fields passes the admission
   (`_plain_array` compares the dtype's scalar type, not the whole dtype).
2. A `csr_matrix` subclass whose metaclass compares equal to the admitted types
   passes the `type(K) not in (...)` test, which compares by equality.

## Numerical reporting

The result holds full read-only arrays for displacements, rigid accelerations,
applied loads, inertial loads and effective loads. `to_dict()` produces summary
metadata, including a result case with `analysis_type="inertia_relief"`, physical
accelerations, mass/inertia, reference point, resultants, diagnostics and backend.
The result case also records model revisions and deterministic point-mass and
constraint identity tokens, including direct point-mass dictionary changes.

Force and moment balance are reported separately about the stated reference,
with absolute errors and cancellation-resistant scales from the individual
nodal virtual-work contributions. Dimensionless balance, rigid compatibility,
stiffness-nullspace, acceleration backward error and displacement-gauge gates
are `1e-10`.

For physical-data elastic backward error, translations are scaled with the
radius-of-gyration length and rotations with one. With this diagonal `S`, the
reported error is

```text
||S (Kr q - T.T F_effective)||inf
--------------------------------------------------------------
||S Kr S||inf ||q/S||inf + ||S T.T F||inf + ||S T.T F_inertia||inf
```

Its gate is `1e-10`. The effective-load-only backward error and absolute reduced
equilibrium residual are also reported. When applied and inertial loads cancel
to rounding size (for example uniform free fall), dividing by `F_effective`
alone can give a large relative error despite a roundoff-sized absolute
residual. No load projection or artificial balancing correction is used.

`elastic_load_cancellation_ratio` gives the scaled effective load divided by the
sum of the applied and inertial load scales. A small ratio means a small elastic
signal is being obtained by subtracting large loads. The accepted backward error
is relative to those total input loads; it is not a guarantee of small relative
error in that small elastic signal or in recovered stresses.
No separate warning status is emitted for cancellation alone; callers inspect
the reported ratio when interpreting elastic stresses.

These diagnostics establish numerical solution accuracy for the supplied FE
operators. Mesh-discretization error, constitutive modeling accuracy and the
validity of a quasistatic accelerating-frame approximation require their own
engineering assessment. No centrifugal, gyroscopic, transient, contact,
nonlinear or prestressed equilibrium terms are included in this linear route.

## Repeated solves and scope of evidence

An `AnalysisSession` reuses canonical matrices, reduction, physical rigid-inertia
factorization, mechanism certification and elastic factorization. Acceleration
and inertial loads are recomputed for every load vector. Changing the reporting
reference point reuses the same physical preparation at the centre of mass.
Point-mass dictionary contents participate in mass-cache identity. Other direct
model edits retain the existing revision contract: use model mutation methods
or explicitly advance the corresponding revision after a direct edit.

Element activity retains its separate mass/load contribution policies. If those
policies differ, gravity loads and participating inertia can scale differently;
the acceleration reflects the actual assembled operators. No implicit policy
change makes them equal. The source implementation is covered by focused
analytical, independent dense-reference, lifecycle and refusal tests; it does not
broaden historical element qualification or authorize publication.

See `examples/inertia_relief.py` for a complete free bar example.

## Static batch fast path

Both static batch interfaces accept explicit inertia relief:

```python
from anyfesolver import AnalysisSession, StaticCase, iter_linear_batches, solve_linear_many

with AnalysisSession(model) as session:
    for block in iter_linear_batches(
        model, (StaticCase(str(i), load) for i, load in enumerate(loads)),
        batch_size=32, output_dofs=selected_dofs, session=session,
        inertia_relief=True, reference_point=None,
    ):
        selected_displacements = block.displacements
        for item in block.case_results:
            summary = item["inertia_relief"]
            acceleration = summary["acceleration_at_reference"]
            balance = summary["diagnostics"]

    # Collect all DOFs/columns using the same prepared block engine and session.
    displacements, info = solve_linear_many(model, loads, session=session,
                                             inertia_relief=True)
```

The engine prepares mass, rigid inertia, reduction, mechanism certification and
the augmented nullspace operator once per unchanged session identity. Each block
uses one six-by-many acceleration solve and one elastic matrix-RHS solve; it does
not call the public scalar solver per case. Normal `constraint_mode="auto"` also
selects this nullspace batch route for free-free models in `solve_linear_many`.
An ordinary unbalanced free-free load still fails unless the existing explicit
`allow_unbalanced_free_free=True` option is used. That option cannot be combined
with inertia relief, and inertia relief refuses `constraint_mode="transformation"`.
`reference_point` is valid only when inertia relief is enabled.

Each accepted case has `analysis_type="inertia_relief"` and a JSON-safe
`inertia_relief` summary in both its result and `solver_info`. The summary contains
accelerations at the reference and centre of mass, angular acceleration, mass,
centre of mass, inertia, reference point, force/moment resultants, conditioning,
mass/formulation provenance, balance, mechanism, backward-error and gauge
diagnostics, and units. It omits DOF-sized applied/inertial/effective load and rigid
acceleration vectors; use `solve_inertia_relief` when those full fields are needed.
Selected output alone does not reconstruct full displacements. Explicit recovery
requests reconstruct only the active block and use effective loads for constraint
forces. `reactions` remains empty for inertia relief; internal MPC forces are kept
in `constraint_forces`, separate from gauge multipliers and physical acceleration.
`backend_gauge_error` and `backend_augmented_backward_error` report the raw solve
before displacement gauge cleanup; the existing accepted elastic/gauge gates
describe the final field. Mutating returned metadata cannot change cached plans.

Every column must pass the scalar numerical gates before its block is yielded.
Failure raises `StaticBatchError` without accepted block data, with case identity
where attributable; earlier yielded blocks remain valid. Cancellation propagates
as `SolveCancelled`. Memory preflight includes inertia preparation/load blocks.
It also conservatively reserves Lanczos Krylov/work arrays even when a session
may already hold a certificate. A model-wide preparation failure identifies the
first case as context and reports `scope="model"` for spectral non-success.
Input/callback/consumer model mutations terminate the stream. Caller-owned
sessions remain open; internally owned sessions close on exhaustion, failure or
generator close. Direct point-mass changes between separate calls rebuild the
physical plan; ordinary model changes retain the revision requirements above.

Retain an `AnalysisSession` to reuse preparation and factorizations across calls.
A raw caller-supplied `FactorizationCache` without a retained session preserves
the existing caller-owned-cache behavior: entries are session-specific and cannot
be hit by a newly created session. The caller controls that cache's capacity and
cleanup. Existing session invalidation can clear its cache, so use a dedicated
cache per session when isolation from other analyses is required.

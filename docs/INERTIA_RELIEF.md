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
iterations). It runs under a budget of 8,000 operator applications. Any stage-1
verdict, pass or refusal, stands; only an exhausted budget hands over to stage 2.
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

Availability (programme coordinator, 2026-12-04: no new refusal without PARDISO).
Stage 2 needs a usable PARDISO: PyPardiso installed and an LP64 MKL interface
(`MKL_INTERFACE_LAYER` containing `ILP64`, e.g. `ILP64` or `GNU,ILP64`, refuses).
MKL has no side-effect-free query of the layer in effect, so it is read back from
`mkl_rt` (`MKL_Set_Interface_Layer` with the layer the environment selects, LP64 or
GNU,LP64, which fixes it when still open and otherwise returns the fixed layer)
only immediately before stage 2's first PARDISO call, which would fix the same
layer; a case decided by stage 1 has no MKL side effect. Without a usable PARDISO
stage 1 runs **without a budget**, exactly main's classifier (`decided_by`
`stage1_lanczos`, reason in `stage2_unavailable`). One rule covers stage 2's other
outcomes: stage 2 only ever upgrades to `resolved`; its only refusals that stand are
owner D1 (`refusal` `D1_refused_band`: a successful count with more than six
negative pivots) and D2 (`refusal` `D2_magnitude_range`). Every other outcome is
technical and main's classifier decides without a budget: allowances over the cap
or not finite (e.g. an overflowing formation bound), no count (PARDISO perturbed
pivots or factor bound over its limit, and no dense count), a factor allowance that
does not fit, a PARDISO failure for a non-numerical reason (an ILP64 layer read
back, a missing or broken wrapper: `pardiso_unavailable`, even if a dense count was
obtained) and a PARDISO release failure after a count (`inertia_release_error`).
The wrapper is imported before any MKL environment or interface-layer step, so a
missing or broken wrapper leaves no process-wide MKL effect. The caller's `K` is never modified: stage 1's `abs(K)`
coalesces duplicate CSR entries in place (main 4f15493 does the same), so a
noncanonical `K` is copied for stage 1 and, separately, for stage 2. Main's stage 1 is not
bit-reproducible run to run (its operator-application count varies), so "as on
main" means the same code path and gates, not identical counts.

Deliberate new refusal (duplicate cancellation; a defect in main). Main 4f15493
classifies the floating sum of duplicate CSR entries. With cancelling duplicates
that sum can differ materially from the exact sum: entry `(6, 6)` stored as
`2^56, -1, -2^56, 1` is exactly 0 (a mechanism), main sums it as 1 and reports
`resolved` (`tests/reproducers/main_duplicate_cancellation.py`). Before either
stage, with or without PyPardiso, a noncanonical `K` is now `unresolved` with
`refusal` `duplicate_cancellation` (`decided_by` `input_admission`) when the
largest row or column sum of `D |float sum - exact sum| D` exceeds `1e-12` times
that of the exact matrix. The exact sum is the exactly rounded one
(`math.fsum`). This is the only exception to the "as on main" statements above.
Canonical matrices, entries stored at most twice, exactly summed duplicates and
roundoff-level differences are unaffected. The caller's `K` is not modified.

Notation: `K` the stored reduced stiffness (duplicate CSR entries are summed
exactly by definition), `D = diag(scale)`, `R` the stored rigid columns,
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
stage 1 and the solve. Stage 2 never modifies the caller's `K` (it works on
canonical copies; stage 1's `abs(K)` coalesces duplicates in place as on main, so
the dispatcher passes stage 2 a copy of a noncanonical `K`).

Procedure:

1. Admission (D2). Finite `K`, finite positive `scale`; the largest absolute row
   sum of `D K D` and of its symmetric part must lie in `[1e-200, 1e200]`, else
   `unresolved` ("Stiffness magnitude out of certified range"). Stage 1 is
   unchanged and still has no such admission. `n = 6`: resolved iff the rigid
   columns are proven to span the space (Lemma R), otherwise refused.
2. Form `A` entry by entry (Lemma A) and the border `V` (Lemma R).
3. Allowances: formation `delta_A`, rigid span `delta_R`; the factor allowance is
   what is left of the cap, `cap - delta_A - delta_R` (cap `1e-12`,
   `allowance_cap`). Shift `t = g (1 + 2^-40) + delta_A + delta_R + allowance`
   (`inertia_shift`, `2e-12` to about 1e-24).
4. One LDL^T count of `B = [[A - t I, V], [V.T, 0]]`: PARDISO Bunch-Kaufman with
   explicit settings and no perturbed pivot; otherwise a dense LAPACK LDL^T up to
   order 4000 with a proved factor bound (Lemma F); otherwise "Inertia count
   unavailable" (`inertia_count_unavailable`; the dispatcher then runs stage 1
   without budget, as for every stage-2 outcome other than `resolved`, D1, D2). Each
   backend's factor-error bound must be at most
   `factor_error_limit = allowance/kappa - (u (alpha + t) + eta)`. A pending
   cancellation is observed before each backend.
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
  `||B||_inf`, the residual and Collatz-Wielandt quotient of the backward-error and
  dense bounds) are formulas of `+`, `x`, `sqrt` and division by exact floats on
  nonnegative operands. With `p` the largest number of roundings on any
  input-to-result path counted with multiplicity (an intermediate used twice counts
  twice; this is why repeated squaring is not covered by an operation count), `r`
  the total number of roundings and `a` a bound of the factor by which later
  operations scale an absolute error, computed `>= exact (1-u)^p - r eta a`, so
  `exact <= (computed + r eta a)/(1 - p u)` (`_upper`; `_lower` symmetric). Each call
  states its `p`, `r`, `a`: `delta_A` (`p = k + 12`, `a = 1e200 k`, `k` the largest
  row length), `alpha` and `||B||_inf` (`k + 1`), `||V||_F^2` (`6n + 1`), backward
  error numerator (`70`: rows over 64 terms are exactly rounded), dense quotient
  (`2 n + 40`, `a = 1e30`).
- Lemma A (formation, class 2a). Duplicates: an entry stored as `m > 1` duplicates
  is their computed sum, within `e = 1.01 (m - 1) u sum |duplicates|` of the exact
  sum; the stored allowance is rounded up, `1.02 (m - 1) u fl(sum |.|) + 2 eta >= e`,
  and rescaled as `fl(fl(d_i d_j) e)` (the product of scales first, so an underflow
  is not rescaled; Lemma U amplification `2e200 k max(1, max e)`).
  `p_ij = fl(fl(d_i k_ij) d_j)`; `s = p` if exactly symmetric, else
  `fl(fl(p_ij/2) + fl(p_ji/2))`; `a_ij = fl(s_ij/N)`. Then
  `|a_ij - a*_ij| <= 5u h_ij/N + 1.02 g_ij/N + eta (10 + 2 max d)/N + eta` with
  `h_ij = (|p_ij| + |p_ji|)/2` (three relative roundings and their second-order
  terms, `< 4.01 u`), `g_ij = d_i d_j (e_ij + e_ji)/2` (duplicate bounds `e`), and
  the absolute underflow terms: the first product may underflow before it is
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
- Lemma F (dense factor). For LAPACK's `L` (row-permuted unit lower triangular,
  checked) and block-diagonal `d`, `In(L d L.T) = In(d)` exactly; 2x2 pivots are
  classified by the exact sign of their determinant, zero pivots refuse. With `k_ij`
  the number of structurally nonzero terms of entry `ij` of `(L d) L.T` plus 2
  (zero products add exactly), `|L d L.T - B| <= F`,
  `F = 1.01 gamma_k |L||d||L.T| + 1.01 (|fl(L d L.T) - B| + eta) + 1.01 n eta (2 + 2 max col sum |L|)`,
  and `||E||_2 <= rho(max(F, F.T)) <= max_i (F x)_i/x_i` for positive `x`
  (Collatz-Wielandt; `x` from 20 power steps, floored at 1e-30)
  (`factor_error_bound`, `factor_error_bound_kind` `proved_dense_ldlt`).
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
review's mixed-scale underflow and duplicate-cancellation cases. Without PARDISO
the result is main's (stage 1 without a budget). With PARDISO but no count (for
example perturbed pivots at 3,078 DOFs, where the dense bound exceeds the
allowance) stage 1 without a budget decides as on main.

Diagnostics (stage 2): `status`, `method`, `elastic_dimension`, `eigenvalue_gate`,
`operator_applications` (0), `allowance_cap`, `stiffness_scale`,
`rigid_sigma_min_bound`, `rigid_perturbation_bound`, `rigid_subspace_sine_bound`,
`allowances` (`formation`, `rigid_span`, `factor`), `inertia_shift`,
`congruence_constant`, `factor_error_limit`, `inertia_negative`, `inertia_positive`,
`inertia_eigenvalues_below_shift`, `inertia_backend`, `inertia_backend_failures`,
`factor_error_bound`, `factor_error_bound_kind`, `inertia_solve_backward_error`
(PARDISO), `certified_lower_bound`. Main's `minimum_eigenvalue`,
`eigenpair_residual` and `eigenvalue_lower_margin` are absent on this route (no
eigenpair is computed; `decided_by` names the route). Stage-1 routes may carry
`stage2_unavailable` (reason). Removed against the previous stage 2: `ritz_*`,
`certified_group_size`, `residual_bound_terms`, `factorization_backend*`,
`krylov_dimension`, `max_iterations`, `rigid_lift`, `residual_gate`,
`rigid_basis_orthogonality_bound`, `rigid_subspace_angle_bound`.

Measured on the 385,992-DOF floating tripod (saved inputs, 4 threads, PyPardiso
0.4.7, MKL 2026.0.0), after the final fix round: `resolved`, stage 2 in 10.5 s,
process peak working set 2.26 GB (0.36 GB before the call), PARDISO solve backward
error bound 1.4e-17, factor allowance used 1.4e-14, certified lower bound 1.98e-12
(the pre-design-B stage 2 refused this model).
Stage 1 still spends its budget first.

Stage 1 observes a pending cancellation before its budget hands over.

Operator-application counts are reported per stage; there is no fixed wall-time
promise, and every operator application observes cancellation. The batch memory
preflight still reserves the stage-1 256-column Lanczos workspace and does not
price the transient stage-2 factorization (dense fallback: several order-squared
arrays, at most order 4,006).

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

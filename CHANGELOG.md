# Changelog

All notable changes to this project are documented in this file. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## 0.11.3 - 2026-12-29 (allocated by pm-assist; additive, not breaking)

- **rng:** `AbstractStream::new(buffer_len, a, b, refill)` draws `uniform`, `gaussian` and `exponential` samples (f64) from numbers a closure supplies (`vsldNewAbstractStream`); a panic in the closure reaches the caller. Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64 (2 new tests): a 64-element buffer is refilled and consumed in order across two 500-sample `uniform` calls, `gaussian` and `exponential` give plausible moments, and a panic is resumed. UNMEASURED: other distributions, f32 and integer abstract streams (not wrapped), skip-ahead / leapfrog (not exposed), ilp64, Windows, macOS.
- **rng:** choose the generation method: `Stream::{gaussian,gaussian_mv}_with_method` (`GaussianMethod`: Box-Muller, Box-Muller 2, ICDF), `lognormal_with_method` (`LognormalMethod`, `Accuracy`), `poisson_with_method` (`PoissonMethod`: PTPE, POISNORM) and `{uniform,exponential,weibull,rayleigh,gamma,beta}_with_accuracy`. The existing methods are unchanged (they still pass method `0`). Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64 (1 new test): every variant is accepted for f64 and gives a plausible mean; only the Gaussian variants are checked to differ (or not) from the default. UNMEASURED: f32, whether `Accurate` or the other methods change any output, quasi-random streams, ilp64, Windows, macOS.
- **rng:** `Stream::family_member(brng, member, seed)` selects one of the MT2203 (6024) or Wichmann-Hill (273) generators. Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64: members `0`, `1` and the last give different sequences, member `6024` / `273` is rejected. UNMEASURED: statistical independence, other members, ilp64, Windows, macOS.
- **dss:** `Dss::<Complex64>::solve_complex_conjugate_transpose()` solves `Aᴴ X = B` (`MKL_DSS_CONJUGATE_SOLVE`); it rejects `SolveOptions::transpose`, which did not change the result. Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, double precision ONLY, one 2x2 non-symmetric complex matrix with 2 right-hand sides (1 new test, which also checks `transpose` gives `Aᵀ` on complex data). UNMEASURED: Hermitian and complex-symmetric structures, Complex32, ilp64, Windows, macOS.

## 0.11.2 - 2026-12-28 (allocated by pm-assist; fix, not breaking)

- **rng:** In 0.2.0 to 0.7.1 (all yanked), 0.8.1, 0.8.3, 0.9.0 and 0.9.2, `BasicRng::Rdrand` returned a predictable pseudo-random sequence instead of hardware random numbers; it now uses the hardware source and ignores the seed.

## 0.11.1 - 2026-12-28 (allocated by pm-assist; additive, not breaking)

- **rng:** `SummaryStats::order_statistics()` returns each variable's observations sorted ascending (`VSL_SS_ORDER_STATS`, `p x n`, same layout as the input). Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, f64 ONLY (2 variables, 6 observations, 1 new test). UNMEASURED: f32, weights, `NaN` input, ilp64, Windows, macOS.
- **rng:** `SummaryStats::skewness_kurtosis()` returns `SkewKurt { skewness, kurtosis }` per variable (`VSL_SS_SKEWNESS` / `VSL_SS_KURTOSIS`); the wrapper registers the raw and central moment buffers oneMKL needs and discards them. Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, f64 ONLY, one variable `[1, 2, 3, 4, 10]` (1 new test in `rng_summary_stats`): skewness = `m3 / s^3` = 0.8145870119269027 and kurtosis = `m4 / s^4 - 3` = -1.2156799999999988 (excess kurtosis), where `m3`, `m4` are central moments divided by `n` and `s^2` is the `n - 1` variance. UNMEASURED: f32, weights, several variables, constant data (zero variance), ilp64, Windows, macOS.
- **dss:** `SolveStep` (`Forward` / `Diagonal` / `Backward`) with `Dss::solve_real_step` and `Dss::solve_complex_step` (Complex64) run one stage of a factored solve. Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, double precision ONLY: the three steps in turn match the full solve on 3x3 SPD, symmetric indefinite and non-symmetric real matrices (the last with 2 right-hand sides), and give the known solution of a 2x2 complex non-symmetric system (6 new tests). Less accurate than the full solve on a 3x3 symmetric indefinite matrix with a zero diagonal: off by about 1.2e-7 (lp64 and ilp64 alike), full solve residual about 1e-15. UNMEASURED: a single stage's output on its own, whether the zero-diagonal case really used 2x2 pivots, combining a step with transpose or refinement (not exposed), the conjugate solve flag (not wrapped), Complex32, ilp64, Windows, macOS.

## 0.11.0 - 2026-12-27 (allocated by pm-assist; additive for callers, **Breaking** for external implementors of `SsScalar`)

- **rng:** `SummaryStats::covariance_correlation()` returns a `CovCor { mean, covariance, correlation }` (full row-major `p x p` matrices, `n - 1` divisor) via `vsl?SSEditCovCor`; `SsScalar` (a public, unsealed trait) gains the required method `ss_edit_cov_cor`: **breaking** for code outside the crate that implements it (none known); additive for every caller of `SummaryStats`. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, f64 ONLY (2 variables, 5 observations; 1 new test in `rng_summary_stats`): means, covariances and off-diagonal correlations match a hand computation; oneMKL leaves the variances on the correlation diagonal, so the wrapper sets that diagonal to 1 where the variance is nonzero. UNMEASURED: f32, weights, a zero-variance variable, larger `p`, packed / triangular storage (not exposed), ilp64, Windows, macOS.

## 0.10.5 - 2026-12-26 (allocated by pm-assist; additive, not breaking)

- **data-fitting:** `LookupInterpolant1d` wraps `DF_LOOKUP_INTERPOLANT` (shipped in 0.10.4 but omitted from its entry below): values at exact knots in any site order; any other site, including outside the range, returns `VslStatus(-1022)` (`DF_ERROR_BAD_SITE`). Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, f64 ONLY.
- dev-dependency `approx` 0.5 -> 0.7 (tests only; no public API change).

## 0.10.4 - 2026-12-25 (allocated by pm-assist; additive, not breaking)

- **data-fitting:** `StepFunction1d` / `StepContinuity { Right, Left }` wrap the step-wise constant interpolants (`DF_CR_STEPWISE_CONST_INTERPOLANT` / `DF_CL_...`). Additive. `df?Construct1D` is NOT called (it rejects the `DF_PP_STD` order with `DF_ERROR_BAD_SPLINE_ORDER`, measured; the reference says these types skip it). Measured on oneMKL 2026.2, WSL Linux x86_64 lp64: values at and between knots for both sides (f64), plus f32 smoke and argument checks (3 new tests in `data_fitting_step`). UNMEASURED: sites outside the knot range, integration / derivatives, ilp64, Windows, macOS.
- **dss:** `Ordering` (`Auto` / `Option1` / `Metis` / `MetisOpenMp`) with `Dss::reorder_with`, `Dss::reorder_with_permutation` (`MKL_DSS_MY_ORDER`), and `SolveOptions { refinement, transpose }` with `solve_real_with` / `solve_complex_with` (Complex64). Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, f64 ONLY: all four orderings and a reversed user permutation solve a 3x3 SPD system, refinement on / off / default and a transpose solve agree with known solutions on a 3x3 non-symmetric matrix (3 new tests in `dss`). UNMEASURED: Complex64 `solve_complex_with`, Complex32, ilp64, Windows, macOS, larger matrices (does the ordering change fill?), forward / diagonal / backward / conjugate partial solves (not wrapped).
- docs: ROADMAP records that the opaque `FILE` fix (#64) was built and run only against the 2026.2 pip headers; the 2026.3 headers that triggered it were not available here.

## 0.10.3 - 2026-12-21 (allocated by pm-assist; additive, not breaking)

- **feast:** `feast::rci::FeastRciSession<T>` wraps the reverse-communication interface `?feast_srci` / `?feast_hrci` for `f32`, `f64`, `Complex32`, `Complex64`: `new(n, emin, emax, m0)`, `fpm_mut()`, `step()` returning a `FeastRciAction` (`Factorize`, `Solve`, `FactorizeAdjoint`, `SolveAdjoint` for Hermitian problems, `MultiplyA`, `MultiplyB`, `Done`) with the column range from `fpm[23]` / `fpm[24]`, and `finish()`. Additive: no new methods on `FeastReal` / `FeastComplex`. Protocol taken from the Intel oneMKL 2026.2 Developer Reference. `step()` re-enters the solver when it returns `ijob = -2` with `info = 0` (observed after the first refinement loop; not in the reference text I could extract). Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, f64 / Complex64 ONLY: a real generalized problem (B = 2I) and a complex Hermitian standard problem, each driven with a hand-written dense solver, find the expected eigenvalues (3 new tests in `feast_rci`). UNMEASURED: f32 / Complex32, ilp64, Windows, macOS, sparse or iterative solves.

## 0.10.2 - 2026-12-20 (allocated by pm-assist; additive and source-compatible, not breaking)

- **fft:** correction to 0.10.1: `RealPackedFftPlan` (out-of-place, added in 0.10.1) duplicated the format enum of the existing in-place `PackedRealFftPlan`; `PackedFormat` is now a type alias of `RealPackedFormat` (same variants `Ccs` / `Pack` / `Perm`, source-compatible), `RealPackedFormat` gains `packed_len`, and the two plans cross-reference each other in their docs. 0.10.1's changelog line did not mention that `PackedRealFftPlan` already covered the in-place 1-D case.

## 0.10.1 - 2026-12-19 (allocated by pm-assist; additive, not breaking)

- **fft:** `RealPackedFftPlan` / `PackedFormat { Ccs, Pack, Perm }`: 1-D out-of-place real transforms whose spectrum is a real array in MKL's packed formats (`DFTI_CCS_FORMAT` / `DFTI_PACK_FORMAT` / `DFTI_PERM_FORMAT` with `DFTI_COMPLEX_REAL` storage), plus `PackedFormat::packed_len`. Additive. Measured on oneMKL 2026.2, WSL Linux x86_64 lp64, f64 ONLY: each format agrees element for element with the CCE `RealFftPlan` for n = 1, 2, 5, 6, 7, 8, 16 and round-trips to `n * x` (2 new tests in `fft_packed`). UNMEASURED: f32, in-place, N-D, ilp64, Windows, macOS.
- docs: ROADMAP FEAST rows record banded generalized as done (#65).

## 0.10.0 - 2026-12-18 (allocated by pm-assist; **Breaking** for external implementors of FeastReal / FeastComplex)

- **feast:** `gen_eigh_real_banded` / `gen_eigh_complex_banded` wrap `?feast_sbgv` / `?feast_hbgv`, the generalized problem `A x = λ B x` with `A` and `B` in LAPACK band storage (`kla`/`lda`, `klb`/`ldb`). `FeastReal` / `FeastComplex` gain the required methods `feast_banded_gen_real` / `feast_banded_gen_complex`: **breaking** for code outside the crate that implements these unsealed traits (none known); for every caller of the free functions additive. Tests (f64 / Complex64): a 3x3 real pencil and a 2x2 Hermitian pencil, plus argument rejection. `kla` / `klb` of 0 are rejected: MKL `?feast_sbgv` with `klb = 0` died with SIGFPE (oneMKL 2026.2, WSL Linux), so a diagonal `B` is stored with one zero off-diagonal. UNMEASURED: f32 / Complex32, ilp64, Windows, macOS; no guard-page probe of the new extents.

## 0.9.2 - 2026-12-18 (allocated by pm-assist; onemkl-sys build fix for MKL 2026.3, not breaking)

- **onemkl-sys:** builds against current oneMKL (2026.3); `build.rs` treats the C `FILE` stream type as opaque. New CI workflow `mkl-latest.yml` builds `onemkl-sys` against the newest apt MKL on sys changes and weekly.

## 0.9.1 - 2026-12-17 (allocated by pm-assist)

- CI: the `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (no Docker Hub pull).

## 0.9.0 - 2026-12-01 (**Breaking** for external implementors of `FeastReal` / `FeastComplex`; otherwise additive)

- **feast:** `gen_eigh_real_csr` / `gen_eigh_complex_csr` wrap `?feast_scsrgv` / `?feast_hcsrgv`, the generalized problem `A x = λ B x` with `A` and `B` in 1-based CSR (both row pointers and index arrays checked as for `eigh_real_csr`). `FeastReal` / `FeastComplex` gain the required methods `feast_csr_gen_real` / `feast_csr_gen_complex`: **breaking** for code outside the crate that implements these unsealed traits (none known); for every caller of the free functions additive. Measured on oneMKL 2026.2, Windows x86_64 lp64, f64 / Complex64 ONLY: eigenvalues of a 3x3 tridiagonal pencil and a 2x2 Hermitian pencil exact to 1e-8, a too-small `m0_estimate` returns `LapackComputationFailure { info: 3 }`, a malformed `B` returns `Err` (5 new tests in `feast_extras`). UNMEASURED: f32 / Complex32, ilp64, Linux, macOS; no guard-page probe of the new extents.

## 0.8.3 - 2026-11-29 (PM-allocated; additive)

- **data fitting (additive):** `LinearSpline1d` and `QuadraticSpline1d` gain `interpolate_derivatives` (orders 0..=1 and 0..=2) and `interpolate_derivatives_with_callbacks` (call-back `out` is site-major, orders ascending, as for the cubic spline). Measured on oneMKL 2026.2 under WSL (Linux) ONLY: values exact, an interior call-back writing site-major reproduces the library result (3 new tests). UNMEASURED: ilp64, f32, Windows, macOS.
- **lint hygiene (no behaviour change):** the 21 bare `#[allow(missing_docs)]` (one also `clippy::missing_safety_doc`) on the per-precision dispatch traits now carry a `reason`; 3 `non_*` allows remain, all in the generated `onemkl-sys/src/lib.rs`. ROADMAP W1c.

## 0.8.2 - 2026-11-28 (PM-allocated; docs only: no code change; written by pm-assist)

- `SAFE-API-AUDIT-per-version.md`: the per-version table of the safe-API memory-safety audit. STATIC, NOT RUN: a read of the published `.crate` source of 25 versions (0.1.0 .. 0.6.11): every probed fn is UNCHECKED in every one (first affected 0.1.0, last affected 0.6.11); the runtime measurements are on oneMKL 2026.2 under WSL (Linux) only, at 0.6.8 = 0.6.11 (md5-identical) and 0.8.1. Yank of the affected versions is CireSnave's (board 528), decided by him, not by this change.

## 0.8.1 - 2026-11-28 (PM-allocated; CHANGELOG-only: no code change; written by pm-assist)

- The 0.8.0 entry gains its "What 0.7.1 left" bullet (what 0.7.1 did and did not fix, and the affected versions 0.1.0 .. 0.7.1 for the items fixed in 0.8.0). 0.8.0 was never published; 0.8.1 is the 0.8 release.

## 0.8.0 - 2026-11-28 (PM-allocated; **Breaking**; written by pm-assist from the diff and the lane's READY)

- **Breaking (safe-API memory safety):** `blas::gemm_batch`, `gemv_batch`, `trsm_batch`, `pardiso::pardiso_64_raw` and `Pardiso::export` become `unsafe fn` (they take raw pointers or sizes the wrapper cannot check). `data_fitting::DataFittingScalar` is sealed. `SearchExArgs`, `IntegrateExArgs` and `InterpolateExArgs` become `#[non_exhaustive]`. Callers: the lane's git grep over fuel and cpufish found 0 callers (control: `onemkl::` in 3 files each); other repos not searched by the lane.
- **Measured:** oneMKL 2026.2 under WSL (Linux x86_64) ONLY. `gemm_batch` with a null pointer SEGFAULTS on bcf7f80 (measured). `pardiso_64_raw` and `Pardiso::export` are NOT measured as faults: made `unsafe` on the static reading only. lp64 82 tests ok, the ilp64 CI feature set 82 ok, clippy clean. Windows and macOS UNMEASURED.
- **What 0.7.1 left:** 0.7.1 fixed the `lapack` / `blas` / `sparse` / `dss` / `pardiso` / `ilu` / `feast` / `iss` families; it did NOT fix `gemm_batch` (and `gemv_batch` / `trsm_batch`: raw pointer arrays in safe fns; null-pointer `gemm_batch` is a measured FAULT on the published 0.6.11 AND 0.7.1, oneMKL 2026.2 under WSL (Linux) ONLY), nor `pardiso_64_raw`, `Pardiso::export`, the `*ExArgs` structs or `DataFittingScalar` (static reading only, not measured as faults). They are fixed here (breaking). Affected versions for these items: 0.1.0 .. 0.7.1 (0.1.0 and 0.2.0 by source read only; `gemm_batch` measured on 0.6.11 and 0.7.1 only). So for these items the last published version before the fix is 0.7.1, not 0.6.11. Table: `SAFE-API-AUDIT-per-version.md`.
- **Yank of ALL affected versions and a GHSA are CireSnave board 526 B / 527, decided after the audit, not by this PR.**

## 0.7.1 - 2026-11-28 (PM-allocated; safe-API memory safety: no signature change: a patch; written by pm-assist from the diff and the lane's audit)

- **Fixed (safe-API memory safety):** the safe wrappers of `lapack`, `blas` (level2, extensions, packed, compact), `sparse`, `dss`, `pardiso`, `preconditioners` (ilu), `feast` and `iss` now check slice lengths, leading dimensions, strides and index ranges before the FFI call and return `Err`. Measured on oneMKL 2026.2 under WSL (Linux x86_64) ONLY, one probe process per case, against the unfixed `origin/main` bcf7f80 (= 0.7.0 development): 32 FAULT (SIGSEGV/abort), 22 ACCEPTED (the unfixed call returned `Ok` for invalid input; no fault observed, not counted as a measured hole), 6 already `Err`; after the fix all 60 probes return `Err`; 82 test binaries green. Windows and macOS are UNMEASURED. `docs/SAFE-API-AUDIT.md` has the table.
- **Affected versions:** for the modules listed above the published 0.6.8 and 0.6.11 `.crate` sources are byte-identical to bcf7f80 (md5 per file), so the measured results hold for 0.6.8 and 0.6.11; earlier published versions differ per file (static identity only, `SAFE-API-AUDIT-versions.txt`): NOT yet run. **Yank of ALL affected versions and a GHSA are CireSnave board 526 B / 527, decided after the audit, not by this PR.**

## 0.7.0 - 2026-11-27 (PM-allocated; **Breaking** for code that names `InterpolateExArgs`; otherwise additive; written by pm-assist from the diff and the lane's READY)

- **Breaking:** `data_fitting::InterpolateExArgs` is `pub` with all-`pub` fields and no `#[non_exhaustive]`, and `DataFittingScalar` is an unsealed `pub` trait whose `df_interpolate_ex_1d` takes it: `#[doc(hidden)]` hides only the documentation, so adding the fields `dorder` and `orders` breaks any struct literal of it or exhaustive pattern on it (the lane confirmed it can be named and built). Nothing in the repository constructs it outside the crate.

- **data fitting:** derivative orders for the `InterpolateEx1D` call-backs (`CubicSpline1d` only): `InterpolationPieces` (`#[non_exhaustive]`) gains `orders` and the new method `interpolate_derivatives_with_callbacks`; the `#[doc(hidden)]` plumbing struct `InterpolateExArgs` gains `dorder` and `orders` (not part of the documented API). Additive: a patch on 0.6.x pre-1.0. WSL: 8 ok in the call-backs test binary, clippy `-D warnings` and fmt clean. UNMEASURED by the lane: ilp64, f32, Windows and macOS.

## 0.6.11 - 2026-11-27 (PM-allocated; docs only (ROADMAP), no Rust change; written by pm-assist from the diff)

- **ROADMAP:** the W1b row (macOS cross clippy) marked done with measured facts at f1a76733 (3 allows, 0 `dead_code`); the PR body states f1a76733 was not validated by a push run (a dropped event, per pm-kernels), so the first main run after this merge is where the macOS cross clippy jobs are read by name.

## 0.6.10 - 2026-11-27 (PM-allocated; CI only, no Rust change; written by pm-assist from the diff)

- **CI:** cross-TARGET clippy jobs for `x86_64-apple-darwin` and `aarch64-apple-darwin` (a Linux runner, the vendored bindings, `-D warnings`), NOT required yet. The lane read both jobs green by name on the head (all 17 runs success); a real macOS host is UNMEASURED.

## 0.6.9 - 2026-11-27 (PM-allocated; CI only, no Rust change; written by pm-assist from the diff)

- **CI:** the vacuous `cargo clippy (REPORT-ONLY, not required)` job is deleted (it was never a required context; the required `cargo clippy (Linux, -D warnings)` and `(target x86_64-pc-windows-msvc, cross, -D warnings)` jobs from 0.6.8 replace it); the ROADMAP clippy row is rewritten as done.

## 0.6.8 - 2026-11-27 (PM-allocated; CI and one fix in `InterpolateEx1D` search call-backs; written by pm-assist from the diff)

- **Fixed:** `run_search_callback` (data fitting, `InterpolateEx1D` search call-backs) read `cells` / `exact` after a NEGATIVE status that the call-back never wrote, so a stale `exact == 1` turned the call-back's `-5` into a bogus `SearchCell`; a negative status is now returned as it came, without reading them (test `negative_status_is_the_error_positive_status_is_a_typed_error` plus a deterministic unit test that fails before and passes after). **First affected version: 0.6.6 (never published; the same code is in the published 0.6.7).** Found by the new required Intel oneAPI CI job; a wrong error value, not a memory-safety defect (no yank asked).

- **CI:** `cargo clippy (Linux, -D warnings)` and `cargo clippy (target x86_64-pc-windows-msvc, cross from Linux, -D warnings)` jobs (the old REPORT-ONLY clippy job is kept), plus a report-only step counting `too_many_arguments` with the source allows overridden (ROADMAP row W1). The lane read both new jobs green by name on the head; control PRs #50/#51 (scratch drafts, do not merge) show the cross job lints `cfg(windows)` code.

## 0.6.7 - 2026-11-27 (PM-allocated; lint-only, no behaviour change; written by pm-assist from the diff)

- `cargo clippy -D warnings` clean: 28 findings fixed across 14 files (Linux and Windows measured; aarch64 and macOS clippy UNMEASURED) and 7 narrow `#[allow(..., reason = ..)]` kept for cfg-dependent conversions (`MKL_INT` i32/i64, the bindgen enum type u32/i32) and one test literal (`approx_constant`). Lane: WSL clippy exit 0 and 77 tests ok before the final merge of main; Windows clippy no lint output at 21f3110; WSL not re-run after that merge.

## 0.6.6 - 2026-11-27 (PM-allocated; additive: InterpolateEx1D wrapped, function values with search_cb and the le/re/interior callbacks)

### Added

- `CubicSpline1d`, `LinearSpline1d` and `QuadraticSpline1d` `::interpolate_with_search_callback(sites, callback)` (`df?InterpolateEx1D` with its `search_cb`; function values only). Same call-back contract and checks as `IntegrateCallbacks::search`: exact cells are checked against the knots before oneMKL uses them (unchecked, an out-of-range cell gave silent zeros with status 0 on oneMKL 2026.2, `df_search3.c`), a positive call-back status is `Error::SearchCallbackStatus`, a negative one an error, a panic is resumed. Also `::interpolate_with_callbacks(sites, InterpolateCallbacks)` with `InterpolateCallbacks::{new, left, right, interior, search}` and `InterpolationPieces` (the `le_cb` / `re_cb` / `i_cb` interpolation call-backs of the same routine, function values only). Measured on oneMKL 2026.2 (`tools/size-probes/df_interp_cb.c`): each call-back runs once with the sites of its region (left of the first breakpoint / inside, endpoints included / right of the last) in the order passed, cells are 0-based (0 left, `nx - 2` right), results land at the sites' positions also for unsorted sites, a negative status is the routine's error, a positive one is returned with the result kept. Derivative orders are not wrapped: with two orders the result layout across regions was not a plain per-site layout.

## 0.6.5 - 2026-11-27 (PM-allocated; additive: ILP64 package 4 of 4, tests, examples, CI and docs: the ILP64 CI step arrives; MKL_INT is i32 under lp64: no change)

### Added

- ILP64 support for `onemkl` (package 4 of 4, with 0.6.1 to 0.6.4): `--features ilp64` now builds the safe wrappers against bindings generated from the ILP64 headers; `onemkl/build.rs` no longer refuses it. Tests and the `solve_linear_system` example spell their integers as `MKL_INT`, so they compile under both interfaces. CI replaces the refusal check with `cargo test (ilp64)` in the `build + test (Ubuntu, Intel oneAPI MKL)` job (the job that installs `intel-oneapi-mkl-devel`, which carries the `mkl_intel_ilp64` libraries); its first run is unproven. A binary crate may enable `ilp64`; a library crate must not (feature unification would change the public types for every dependent). Under the default `lp64` nothing changes for callers.

## 0.6.4 - 2026-11-27 (PM-allocated; additive: ILP64 package 3b of 4, data_fitting, rng convolution and summary_stats; MKL_INT is i32 under lp64: no change)

### Changed

- ILP64 package 3b of 4 (`docs/ILP64-DESIGN.md`): `data_fitting` and `rng/{mod,summary_stats,convolution}` spell extents, strides, dimensions and statuses as `MKL_INT` instead of `c_int` / `i32`. `MKL_INT` is `i32` under the default `lp64` interface, so no public signature changes for callers (checked: the unchanged tests and examples compile and pass under `lp64`). The `ilp64` feature is still refused by `onemkl/build.rs` until package 4. `aarch64-apple-darwin` is a type-check against box-local stub headers, not Apple's SDK.

## 0.6.3 - 2026-11-27 (PM-allocated; additive: ILP64 package 3a of 4, feast, pde and optim; MKL_INT is i32 under lp64: no change)

### Changed

- ILP64 package 3a of 4 (`docs/ILP64-DESIGN.md`): `feast`, `pde` and `optim` spell extents, indices, found-eigenvalue counts and statuses as `MKL_INT` instead of `c_int` / `i32`. `MKL_INT` is `i32` under the default `lp64` interface, so no public signature changes for callers (checked: the unchanged tests and examples compile and pass under `lp64`). Error payloads use `util::status_i32`. The `ilp64` feature is still refused by `onemkl/build.rs` until package 4. Not checked: `aarch64-apple-darwin` (bindgen on the build box cannot find `stddef.h` for that target).

## 0.6.2 - 2026-11-27 (PM-allocated; additive: ILP64 package 2 of 4, sparse, pardiso, dss, iss, preconditioners and util; MKL_INT is i32 under lp64: no change)

### Changed

- ILP64 package 2 of 4 (`docs/ILP64-DESIGN.md`): `sparse/`, `pardiso`, `dss`, `iss` and `preconditioners` spell every extent, index, `MKL_INT`-typed handle parameter and status as `MKL_INT` instead of `c_int` / `i32`. `MKL_INT` is `i32` under the default `lp64` interface, so no public signature changes for callers (checked: the unchanged tests and examples compile and pass against this library under `lp64`). `util::status_i32` saturates an `MKL_INT` status into the `i32` payload of `Error`. The `ilp64` feature is still refused by `onemkl/build.rs` until package 4.

## 0.6.1 - 2026-11-27 (PM-allocated; additive: ILP64 package 1 of 4, blas and lapack; MKL_INT is i32 under lp64: no change)

### Changed

- ILP64 package 1 of 4 (`docs/ILP64-DESIGN.md`, `lane/ilp64-int`): `blas/` and `lapack/` spell every extent, stride, `ipiv`, `info`, `isuppz`, `itype`, found-eigenvalue count and compact-format size as `MKL_INT` instead of `c_int` / `i32`. `MKL_INT` is `i32` under the default `lp64` interface, so no public signature changes for callers (checked: main's own tests and examples, unchanged, compile and pass against this library under `lp64`: 77 test result lines ok, 0 failed, 75 test binaries). `LapackIllegalArgument` / `LapackComputationFailure` keep their `i32` fields and saturate a value that does not fit under `ilp64`. The `ilp64` feature is still refused by `onemkl/build.rs` until package 4.

## 0.6.0 - 2026-11-27 (PM-allocated; BREAKING: non_exhaustive Error/IntegrateCallbacks/SearchRequest/IntegrationPieces, checked search call-backs)

### Added

- `QuadraticSpline1d::find_cells_with_callback` (`df?SearchCellsEx1D`; additive), same contract as the cubic and linear ones. Measured on oneMKL 2026.2 (4 tests, WSL rig): 1-based exact cells used as given and called once; 0-based exact cells come back shifted (vacuity control); approximate guesses refined; status -5 is `VslStatus(-5)`, 3 a warning with cells kept.
- `IntegrateCallbacks::search` (the `search_cb` of `df?IntegrateEx1D`) with builder methods `IntegrateCallbacks::{new, left, right, interior, search}`. Measured on oneMKL 2026.2 (`df_search3.c`): it is called twice (left limits, then right); unguarded, an out-of-range exact cell gives integrals of 0 with status 0 and a positive status is swallowed, so both are now typed errors (below). `InterpolateEx1D` stays unwrapped (ROADMAP).

- `SummaryStats::with_weights` (observation weights for `mean` and `variance`). Measured on oneMKL 2026.2 (`tools/size-probes/ss7.c`, 4 tests incl. a vacuity mutant): mean `sum(w x)/W`, variance `sum(w (x-mean)^2)/(W - sum(w^2)/W)`; oneMKL accepts a negative weight (mean 5.8333 on the probe data) and all-zero weights (mean 0) with status 0, so the wrapper refuses negative, non-finite, all-zero and too-few weights as `InvalidArgument`. `SsScalar` gains the required method `weight_value` (breaking for outside implementors; the trait has only the `f32` and `f64` impls).

- `SummaryStats::partial_covariance(&[PartialRole])` and `PartialRole`, `PartialCovCor` (`vsl?SSEditPartialCovCor`). Measured on oneMKL 2026.2 (`tools/size-probes/ss9.c`, 3 tests incl. a vacuity mutant): the covariance equals `S_YY - S_YZ S_ZZ^-1 S_ZY` (n - 1) computed independently; results are `ny x ny` row-major; oneMKL leaves the partial variance (not 1) on the partial-correlation diagonal, documented on the field; -4073 for no-target role arrays is refused before the call. `SsScalar` gains the required method `ss_edit_partial_cov_cor`.

### Changed

- **BREAKING (one time; pm-assist numbers it):** to stop paying a breaking release per field, `Error`, `IntegrateCallbacks`, `SearchRequest` and `IntegrationPieces` are now `#[non_exhaustive]` (construct `IntegrateCallbacks` with `IntegrateCallbacks::new()` and its builder methods, no struct literal or `..Default::default()`; match `Error` with a wildcard arm). New fields and variants are additive from here on.
- **BREAKING:** search call-backs (`find_cells_with_callback` on all three splines and `IntegrateCallbacks::search`) are checked: a cell declared exact (`exact[i] == 1`, or any cell when the call-back returns `DF_STATUS_EXACT_RESULT`) must satisfy `0 <= cell <= nx` and contain its site, else `Error::SearchCell { index, cell, max_cell }` before oneMKL uses it (before: wrong cells were returned or integrated silently, e.g. integrals 0 with status 0 for cell 99); a positive call-back status is now `Error::SearchCallbackStatus` (before: kept as a warning in `find_cells_with_callback`, swallowed by oneMKL in `IntegrateEx1D`). `DataFittingScalar` now requires `PartialOrd`; `integrate_with_callbacks` takes `&'a self` with `IntegrateCallbacks<'a, T>`.

### Not wrapped (measured)

- Pooled / group covariance: `tools/size-probes/ss8.c` shows `vsl?SSEditPooledCovariance` accepted but compute fails with -4044 because the storage format cannot be set (`vsl?SSEditTask` ids 29, 34 and 20 return -3 while `VSL_SS_ED_MEAN` returns 0). ROADMAP row.

### Documentation

- `docs/ILP64-DESIGN.md`: error classes, options and recommendation for ILP64 in the safe wrappers (no code; the `ilp64` feature is still refused).

## 0.5.2 - 2026-11-27 (PM-allocated; additive)

### Added

- `CubicSpline1d::find_cells_with_callback` and `LinearSpline1d::find_cells_with_callback` (`df?SearchCellsEx1D` with a user-defined search call-back; additive), with `SearchRequest`, `SearchCallback`, `DF_STATUS_EXACT_RESULT`. Measured on oneMKL 2026.2 (`tools/size-probes/df_search.c`): the call-back is called once with every site, **cells are 1-based in this build** (an exact call-back must return 1-based cells; 0-based ones come back shifted; `exact[i] = 0` lets the library refine), a negative call-back status is the routine's error, a positive one a warning with the cells kept. `docs/DATA-FITTING-FACTS.md`: the cell-indexing bullet that said 0-based is replaced by the measured 1-based rule. Also measured (`df_search2.c`, not wrapped): inside `IntegrateEx1D` the search call-back runs twice (left limits, `limit_type_flag` 0; right limits, 1), inside `InterpolateEx1D` once with `library_params` NULL. Not measured: a search call-back returning wrong cells inside those two routines; `QuadraticSpline1d` has no such method.

## 0.5.1 - 2026-11-27 (PM-allocated; no call that succeeded before now fails or differs)

### Changed

- `SummaryStats::robust_covariance_tbs` returns `InvalidArgument` when `n <= 2 * p` (oneMKL fails with -4002 there; measured p = 3, n = 6, `tools/size-probes/ss5.c`) (it returned the oneMKL status -4002 as an error before, so no call that worked changes; counts 0 to 6 parameters all computed on oneMKL 2026.2, so there is no parameter-count check); its doc now lists the four TBS parameters and defaults from the oneMKL 2026.0 reference. The BACON third parameter is a stopping criterion (oneMKL default 0.005), not an initial subset fraction as the old comment said; `bacon_default_params()` keeps passing 0.05, so results do not change (doc only). Not measured: BACON's flagged set against a known-answer dataset.
- `SummaryStats::stream_quantiles` never worked: it asked oneMKL for `VSL_SS_METHOD_FAST` (refused, -4029). It now uses `VSL_SS_METHOD_SQUANTS_ZW`, requires exactly one parameter (the accuracy, in (0, 1)) and returns `InvalidArgument` otherwise; measured on oneMKL 2026.2 (`tools/size-probes/ss6.c`): 0.25 / 0.5 / 0.9 of 1000 distinct values came back 0.25 / 0.497 / 0.898 at accuracy 0.01. The parameter layout is from the probe, not from the Application Notes.

## 0.5.0 - 2026-11-27 (PM-allocated; BREAKING)

### Changed (breaking)

- `summary_stats::impute_missing(&mut data, p, n, &ImputeOptions)` replaces `SummaryStats::impute_missing` and `impute_default_params`, which never worked (-4054 / -4051 / -4063). Root cause, three faults: the `params` layout is `{em_iter, da_iter, tolerance, m, missing_count}` (we sent the method id first); missing cells are recognised by the `VSL_SS_DNAN` / `VSL_SS_SNAN` bit pattern, not by `NAN`; and the simulated-values buffer (`m * k`) was null. The new function counts the cells marked `SsScalar::MISSING`, takes the data by `&mut` (oneMKL rewrites the marked cells), and returns the `k * m` simulated values and the DA parameter estimates. `SsScalar` gains `MISSING`, `is_missing`, `from_f64`. Verified on oneMKL 2026.2 (Linux, `tools/size-probes/ss4.c`): compute -4063 with `NAN`-valued marker, 0 with the bit pattern and the documented layout. Not measured: initial estimates and priors (left at defaults), statistical quality of the draws, storage orders other than variable-major.

## 0.4.16 - 2026-11-27 (allocated by pm-assist; the ilp64 feature is refused by build.rs (measured ~590 type errors with real bindgen), corr_exec extents verified, ROADMAP row for SummaryStats::impute_missing)

### Changed

- `onemkl/build.rs` stops the `ilp64` feature with one message (measured: the safe wrappers do not type-check against ILP64 bindings, about 590 errors) instead of hundreds of type errors; CI checks the message. `corr_exec` extents verified by guard-page probe (same rule as convolution). Docs and tools otherwise; `SummaryStats::impute_missing` is documented as not working with its shipped arguments (ROADMAP row).

## 0.4.15 - 2026-11-27 (allocated by pm-assist; W1 closes: every too_many_arguments allow carries a reason, 50 no-op allows removed, 4 private fns restructured; no API change)

### Changed

- The last bare `#[allow(clippy::too_many_arguments)]` are gone: 9 more raw C-mirror declarations, 6 published wrappers and 2 test mirrors carry a `reason`; 4 private functions take a parameter struct instead (`PackArgs`, `FeastStatus`, `CsrRef`; no API change); 50 allows on functions clippy does not flag were removed; the trait-level allow on `HelmholtzScalar` is split into one reasoned allow per method. No behaviour change.

## 0.4.14 - 2026-11-27 (allocated by pm-assist; reasons on 171 too_many_arguments allows: W1 chunks 1-3, no behaviour change)

### Changed

- `#[allow(clippy::too_many_arguments)]` now carry a `reason` on 171 more functions: 111 raw `cblas_*`, `lapacke_*`, compact, packed, data fitting, FEAST, RNG, summary statistics, sparse and VM trait declarations that mirror a C function (argument count checked against the installed oneMKL headers; count only, not types or order) and 60 published safe wrappers ("stable public surface": same name and argument count since the cited release tag). No behaviour change. Tools in `tools/w1/`, table in `docs/W1-TOO-MANY-ARGUMENTS.md`.

## 0.4.13 - 2026-11-27 (allocated by pm-assist; docs only: W1 classification table of the 196 flagged functions)

### Changed

- `docs/W1-TOO-MANY-ARGUMENTS.md`: first-pass classification of the 196 functions flagged by `clippy::too_many_arguments` (124 raw FFI methods, 68 published safe wrappers, 4 private), and the ROADMAP row W1 corrected (the "impl allows do nothing" hypothesis is not supported). Docs only.

## 0.4.12 - 2026-11-27 (allocated by pm-assist; additive: QuadraticSpline1d; Subbotin writes order*n coefficients, the wrapper sizes by the measured extent)

### Added

- `data_fitting::QuadraticSpline1d` (`with_midpoint_value`: default quadratic fixed by one value, `DF_BC_Q_VAL`; `subbotin` / `subbotin_with_knots`: Subbotin quadratic with free ends and a knot array); additive. Measured: the Subbotin spline writes `order * n` coefficients, not the documented `order * (n - 1)`, and does not pass through the breakpoints.

## 0.4.11 - 2026-11-27 (allocated by pm-assist; additive: integrate_with_callbacks, df?IntegrateEx1D)

### Added

- `data_fitting::CubicSpline1d::integrate_with_callbacks` and `LinearSpline1d::integrate_with_callbacks` (`df?IntegrateEx1D`; `IntegrateCallbacks`, `IntegrationPieces`): user-defined integration for the left, right and interior parts of an interval; call-back cells are 1-based as oneMKL passes them, a negative call-back status is an error and a positive one a warning with the result kept, a panic in a call-back is resumed after the call; additive. One counted `#[allow(clippy::too_many_arguments)]` with a reason on the C call-back trampoline (C mirror).

## 0.4.10 - 2026-11-27 (allocated by pm-assist; additive: CubicSpline1d::hyman with free-end)

### Added

- `data_fitting::CubicSpline1d::hyman` (`DF_PP_HYMAN`, free-end conditions; keeps monotone data monotone, unlike the not-a-knot variant); additive.

## 0.4.9 - 2026-11-27 (allocated by pm-assist; docs and tools: Data Fitting facts note, df_probe3.c)

### Added

- `docs/DATA-FITTING-FACTS.md` and `tools/size-probes/df_probe3.c`: Data Fitting facts read from the Intel reference (credited) and measured on oneMKL 2026.2 (call-back regions, 1-based cells, status pass-through; Hyman, default-quadratic and Subbotin conditions). Docs and tools only; no behaviour change.

## 0.4.8 - 2026-11-27 (allocated by pm-assist; additive: LinearSpline1d)

### Added

- `data_fitting::LinearSpline1d` (piecewise-linear interpolant: `new`, `interpolate`, `integrate`); additive.

## 0.4.7 - 2026-11-26 (allocated by pm-assist; additive: FftWorkspace, DFTI_WORKSPACE)

### Added

- `fft::FftWorkspace` and `FftPlan::complex_nd_with_workspace` / `RealFftPlan::real_nd_with_workspace` / `workspace()` (`DFTI_WORKSPACE`); additive. ROADMAP records that `DFTI_ORDERING` is accepted but gave identical results (nothing observable to wrap).

## 0.4.6 - 2026-11-26 (allocated by pm-assist; docs and tools: guard-page probes, verified-extent docs)

### Changed

- `feast` and `summary_stats` `# Safety` docs now give guard-page-verified extents for the FEAST csr/banded/general-dense calls and the robust-covariance, outlier-weight and stream-quantile calls (oneMKL 2026.2); new probes under `tools/size-probes/` (`feast2.c`, `ss2.c`, `fft_flags.c`) and provenance notes. Docs and tools only; no behaviour change.

## 0.4.5 - 2026-11-26 (allocated by pm-assist; additive: interpolate_derivatives, find_cells)

### Added

- `data_fitting::CubicSpline1d::interpolate_derivatives` (value and derivatives at sites, `dorder` selection) and `find_cells` (`DF_CELL`, MKL's 1-based cell indices converted to 0-based); additive.

## 0.4.4 - 2026-11-26 (allocated by pm-assist; build script guard for ilp64 with vendored bindings, CI job)

### Changed

- `onemkl-sys` build script: `--features ilp64` together with the vendored bindings (`DOCS_RS` or `ONEMKL_SYS_USE_VENDORED_BINDINGS`) now stops with a message naming the requirement (ILP64 needs bindings generated from the ILP64 headers; the vendored ones are LP64-only) instead of hundreds of integer-width type errors in `onemkl`. CI checks the message.

## 0.4.3 - 2026-11-26 (allocated by pm-assist; SPDX headers, comments only)

### Changed

- `SPDX-License-Identifier: MIT OR Apache-2.0` header on the 111 hand-written `.rs` files; `THIRD-PARTY-NOTICES.md` and an origin header on `onemkl-sys/src/vendored_bindings.rs` (bindgen output derived from Intel headers: not under this repository's licence, so it carries no SPDX line). Comments and docs only; no behaviour change.

## 0.4.2 - 2026-11-26 (allocated by pm-assist; HOTFIX: Windows build of fft.rs)

### Fixed

- Windows build: `fft::check_dfti` passed a 4-byte `c_long` status to `Error::DftiStatus(i64)` (E0308 on `x86_64-pc-windows-msvc`; 0.4.1 does not compile there). The status is now widened explicitly, and every DFTI length, stride and count in `fft` is typed `onemkl_sys::MKL_LONG` (the interface layer's own `MKL_LONG`) instead of `c_long`, which differs under `ilp64` on Windows.

### Added

- CI: a `cargo check` job for `x86_64-pc-windows-msvc`, `x86_64-apple-darwin` and `aarch64-apple-darwin` from a Linux runner (vendored bindings), so a platform-only type error is caught before main.

## 0.4.1 - 2026-11-26 (allocated by pm-assist; lint waivers, no behaviour change)

### Changed

- Six `#[allow(clippy::too_many_arguments)]`, each on one function with a `reason` (C mirrors: `blas::level2::tpmv`/`tpsv`, their `cblas_tpmv`/`cblas_tpsv` trait declarations, `blas::compact::geqrf`; public surface published since 0.1.0: `pardiso` `solve_multi`); approved by CireSnave as a standing OK (board 512). No behaviour change.
- Removed the no-op `#![allow(dead_code)]` from `onemkl-sys` (0 warnings without it).
- CI: the report-only clippy job also prints the `too_many_arguments` count with the source allows overridden (row W1).

## 0.4.0 - 2026-11-26 (allocated by pm-assist; BREAKING: optim::solve_trnls_bounded takes TrnlsBounds)

### Changed

- **BREAKING:** `optim::solve_trnls_bounded` takes the bounds as one `optim::TrnlsBounds { lower, upper }` argument instead of two separate slices (clippy `too_many_arguments`; pre-1.0, so a minor-as-major bump). Migration: `solve_trnls_bounded(n, m, &mut x, &lower, &upper, opts, f, j)` becomes `solve_trnls_bounded(n, m, &mut x, TrnlsBounds { lower: &lower, upper: &upper }, opts, f, j)`.
- `# Safety` sections for the `feast`, `pde` and `data_fitting` unsafe trait methods, stating real preconditions; verified sizes are marked, the rest are marked unverified (completes the Safety docs begun in 0.3.14).
- 29 clippy lints fixed with no behaviour change (`larfg` and `heevr` take `T: Default` in the generics instead of a where clause).

## 0.3.15 - 2026-11-26 (allocated by pm-assist; docs only)

### Changed

- `# Safety` sections for the `blas` (scalar, compact, packed, jit), `sparse` and `rng` unsafe trait methods, stating real preconditions; sizes verified against the installed oneMKL headers or by measurement are marked, the rest are marked unverified (continues the 0.3.14 docs; no behaviour change).

## 0.3.14 - 2026-11-26 (allocated by pm-assist; docs only)

### Changed

- Every `unsafe` trait method now has a `# Safety` section stating its real preconditions (extents, leading dimensions, aliasing, pointer retention, status handling); sizes verified against the installed oneMKL headers or by measurement are marked, the rest are marked unverified. `blas::packed` docs now say `gemm_pack_get_size` returns bytes.

## 0.3.13 - 2026-11-26 (allocated by pm-assist; docs only)

### Added

- `.github/CODEOWNERS` and `docs/PATENT-SWEEP.md` (portfolio ownership and patent-sweep records). No code change.

## 0.3.12 - 2026-11-26 (allocated by pm-assist)

### Changed

- Whole tree formatted with `cargo fmt --all` (mechanical, no behaviour change; 86 files).

### Added

- CI: `cargo fmt --check` job, a report-only `cargo clippy` job (6 `too_many_arguments` findings remain pending a decision on allows) and the advisory coderipper portfolio job.

## 0.3.11 - 2026-11-26 (allocated by pm-assist)

### Fixed

- **Affected: onemkl 0.1.0 to 0.3.10 (every published version).** `data_fitting::CubicSpline1d::hermite` silently returned wrong values (no error) for `DF_PP_HERMITE` splines: it passed all `n` knot slopes as MKL's `ic` array, but oneMKL takes the two end slopes as boundary-condition values (`DF_BC_1ST_LEFT_DER | DF_BC_1ST_RIGHT_DER`) and `ic` only the `n - 2` interior slopes, so every slope was read one knot off (exact slopes of `x^3` gave first-cell coefficients `0 6 -9 4` instead of `0 0 0 1`). Fixed by passing the interior slopes as `ic` and the end slopes as boundary conditions. The earlier test only checked the knots, which the wrong spline still hits; it is now checked at non-knot sites against an independent cubic Hermite evaluation. A two-knot Hermite spline, which oneMKL rejects at construction, now returns `Error::InvalidArgument` (an existing variant; the signature is unchanged). Reach: crates.io lists one reverse dependency of onemkl, fuel-mkl-cpu-backend 0.47.32, and fuel `main` has no `data_fitting` use. No security advisory is filed.

## 0.3.10 - 2026-11-26 (allocated by pm-assist)

### Added

- FFT slice 1 (onemkl#14, ROADMAP): N-D strided complex `StridedFftPlan`, N-D strided real `StridedRealFftPlan`, in-place real `InPlaceRealFftPlan` and `StridedBatchedRealFftPlan` over the existing plan family, with tests under `onemkl/tests/fft_*`. Additive only; not breaking.

## 0.3.9 - 2026-11-25 (allocated by pm-assist)

### Added

- Optional feature `half`: `Scalar` and `RealScalar` for `half::f16`, and typed `blas::mixed_precision::f16::{gemm_f16_f32, hgemm}` over the existing `u16` GEMMs. Not done, by design: `level3::gemm` over f16 (it needs `BlasScalar`, ~30 cblas methods, and oneMKL has no f16 level-1/2 routines). Tests `blas_f16_typed` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1 pip, row-major NoTrans 3x4x5): `gemm_f16_f32` equals an f32 reference exactly on f16-exact data; `hgemm` within 2% (f16 rounding; accumulation precision unmeasured); a sibling test shows the reference differs for a transposed B. Not exercised: column-major, transposes, `ld > rows`, Windows, macOS, OpenMP/TBB, ILP64.

## 0.3.8 - 2026-11-24 (allocated by pm-assist)

### Added

- `fft::PackedRealFftPlan<T>` and `fft::RealPackedFormat` (`Ccs` / `Pack` / `Perm`): 1-D in-place real FFT using the packed real-array spectrum layouts (`DFTI_PACKED_FORMAT`), with optional scales. Checked against a naive DFT for n = 4, 8, 9, 15, both layouts' even/odd cases, and a scaled round trip (Linux x86_64, WSL, oneMKL 2026.2.1, `cargo test -p onemkl --features fft --test fft_packed`: 3 passed). Not run: Windows, macOS, N-D packed transforms, f32 numerics.

- `fft::BatchedFftPlan<T>`: in-place batch of `howmany` 1-D complex transforms with a per-transform distance and an element stride (`DFTI_NUMBER_OF_TRANSFORMS`, `DFTI_{INPUT,OUTPUT}_{DISTANCE,STRIDES}`); overlapping layouts are rejected. Checked against a naive DFT (n = 8, 9, 10; distance padding verified untouched; stride 1-3; scaled round trip) on Linux x86_64 (WSL, oneMKL 2026.2.1, `--test fft_batched`: 5 passed). Not run: Windows, macOS, f32, out-of-place batches, interleaved layouts.

- `fft::BatchedRealFftPlan<T>`: out-of-place batch of 1-D real transforms (real <-> CCE complex) with separate real and complex distances. oneMKL's input / output distances are per direction, so the plan holds a forward and a backward descriptor with the two distances swapped (a single descriptor read the backward complex input with the real distance and gave wrong values: found by the round-trip test). Checked against a naive DFT (n = 8, 9, 10, eps 1e-9; padding on both sides untouched; scaled round trip) on Linux x86_64 (WSL, oneMKL 2026.2.1, `--test fft_batched_real`: 4 passed). Not run: Windows, macOS, f32, strided or in-place real batches.

## 0.3.7 - 2026-11-23 (allocated by pm-assist)

### Fixed

- `onemkl-sys` build: `bindgen` regains its `runtime` feature (kept `default-features = false`, so `prettyplease` stays dropped). Without it `clang-sys` linked libclang into the build script, which failed to start on machines without libclang (Windows `STATUS_DLL_NOT_FOUND` 0xc0000135; needed a `libclang-dev` CI workaround). With it libclang is dlopen'd only when bindgen runs. Evidence (Windows, no libclang.dll): `DOCS_RS=1 cargo build -p onemkl-sys` exits 101/0xc0000135 on 0.3.6 and exits 0 with this change; `cargo tree -e features` shows `clang-sys feature "runtime"` 0 -> 1. The CI `libclang-dev` step stays: bindgen still needs libclang when it runs. Not run: the syn-3/prost-build stuck-lock scratch crate, Linux/macOS.

## 0.3.6 - 2026-11-23 (allocated by pm-assist)

### Fixed

- `onemkl-sys` build: `bindgen` is now built with `default-features = false` (feature `logging` only), which drops its `prettyplease` dependency. A lock that pairs `syn` 3 with `prettyplease` 0.2 (held there by, e.g., `prost-build` 0.14.4) made bindgen 0.73.2 fail to compile (`E0277: syn::file::File: ParseQuote` at bindgen `lib.rs:1017`). Reproduced in a scratch crate (bindgen 0.73 + prost-build =0.14.4, lock edited to bindgen->syn 3 + prettyplease 0.2.37: fails; with this change: builds); `onemkl-sys` built on Linux (WSL, oneMKL 2026.2.1). The generated bindings are now unformatted. Not run: Windows, macOS, docs.rs.

### Added

- `pde::SphericalHelmholtz` (`?_sph_p`): fast Helmholtz solver `Δ_S u - q·u = F` on the full unit sphere surface (periodic in phi, theta 0..pi). The documentation pages for `?_init_sph_p` could not be read (every release returned only the site sidebar), so the convention was measured on oneMKL 2026.2.1 (pip, Linux x86_64, LP64): argument order `(ap, bp, at, bt)`; the solver matrix measured from unit-ring inputs is `h_t²·sin(t_j)·(-Δ_h + q)` with the conservative theta stencil built from averaged node sines and weight 1 on the pole rows (exact match at 9x9), which the wrapper turns into the documented-style equation. Test `pde_trig`: a sum of Y_1^0, Y_2^1 and Y_2^2 with `q=3` converges at second order (error 2.7e-2, 6.8e-3, 1.7e-3, 4.3e-4 for np/nt = 16/8 to 128/64). The phi-mode term for m >= 1 was validated only through that convergence test, not measured separately. Not wrapped or exercised: the non-periodic `?_sph_np`, partial spheres (the domain is fixed to the full sphere), `f32`, `q = 0`, other MKL versions, Windows, macOS, OpenMP/TBB, ILP64; `dpar` size is the documented-by-search formula padded 4x plus 200, not taken from the vendor docs.
- `link-rt` linkage (single dynamic library, `mkl_rt`) for `onemkl-sys`/`onemkl`, with `service::set_interface_layer` and `service::set_threading_layer` (`MKL_Set_Interface_Layer` / `MKL_Set_Threading_Layer`). Test `service_rt` (Linux x86_64, LP64, oneMKL 2026.2.1 pip, `--no-default-features --features lp64,threading-sequential,link-rt`): setting LP64 and the sequential layer succeed before first use, `max_threads()` is 1 and `version_string()` works; enabling `link-dynamic` together with `link-rt` is rejected by the build script. `link-rt` with the MPI-dependent domains is rejected. Not exercised: Windows (`mkl_rt.lib`), macOS, ILP64, the OpenMP/TBB/GNU layers, setting a layer after MKL has initialised (returns an error by construction, not measured), and the default build on this commit beyond the existing test suite.
- `blas::compact::getrinp` (`mkl_?getrinp_compact`, `f32`/`f64`): in-place inverse of matrices factored by `getrfnp`, workspace allocated from MKL's query. Test `getrinp_inverts_lu_factored_matrices` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1, AVX pack, column-major, two 2x2 matrices): both inverses match hand-computed values at 1e-12. `f32`, complex types, larger sizes, other packs and layouts not exercised.
- `lapack::larft` and `lapack::larfb` (`LAPACKE_?larft` / `LAPACKE_?larfb`) for `f32`, `f64`, `Complex32`, `Complex64`, with `ReflectorDirection` / `ReflectorStorage`. Test `larft_and_larfb_reproduce_the_qr_r_factor` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1, `f64`, column-major, 3x2): `T` from `larft` has the `geqrf` taus on its diagonal, and `larfb` applying `Qᵀ` (`Side::Left`, forward, columnwise) to a copy of `A` reproduces `geqrf`'s `R` to 1e-12 with zeros below. The complex types compile but are not run; row-major, `Side::Right`, backward and rowwise storage, and `Trans` variants other than the one tested are not exercised.
- `lapack::lacgv` and `lapack::lacrm` (`LAPACKE_?lacgv` / `LAPACKE_?lacrm`) for `Complex32` / `Complex64` via the new `ComplexAuxScalar` trait. Tests (Linux x86_64, LP64, sequential, oneMKL 2026.2.1, `Complex64`): `lacgv` conjugates exactly the strided elements (`n=2`, `incx=2`); `lacrm` matches a hand-computed 2x2 product in row-major. `Complex32`, negative `incx`, column-major and non-square `m x n` not exercised.
- `lapack::sytrf`, `lapack::syconv` and `SyconvWay` (`LAPACKE_?sytrf` / `LAPACKE_?syconv`) for `f32`, `f64`, `Complex32`, `Complex64` (symmetric, not Hermitian) via the new `SymConvScalar` trait. Test `lapack_auxiliary::syconv_roundtrip_all_variants` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1 pip, `f64` only, 4x4 zero-diagonal matrix so Bunch-Kaufman takes 2x2 pivots; upper/lower x row/column-major): `Convert` changes the buffer and leaves non-zero off-diagonal `D` entries in `e`, `Revert` restores the `sytrf` output exactly. Not exercised: `f32` and complex types, the numerical content of `A` and `e` after `Convert` against a reference, larger sizes, Windows, macOS, OpenMP/TBB, ILP64.
- `optim::TrnlsSession` (`TrnlsStep`, `TrnlsCheck`): step-by-step driver of `dtrnlsp_*` where the caller runs the reverse-communication loop, plus `TrnlsSession::check` (`dtrnlsp_check`, raw six-entry `info`). Test `optim_session` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1 pip): a 2x2 line fit driven step by step reaches (1, 1) to 1e-6; `check` returns all-zero `info` for valid data and a non-zero `info` for a NaN Jacobian entry (the meaning of the individual `info` entries was not decoded or pinned). Measured gotcha: the `rci` state variable must persist between calls (resetting it to 0 made MKL request the residual forever). `f64` only; the bounded (`trnlspbc`) variant has no session form. Not exercised: Windows, macOS, OpenMP/TBB, ILP64.
- `optim::TrnlsBoundedSession`: the `dtrnlspbc_*` counterpart of `TrnlsSession` (owns `x` and the bounds; `step`, `check` via `dtrnlspbc_check`). Tests in `optim_session` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1 pip): an active upper bound is respected, the residual drops from its start value, and the session's final `x` equals `solve_trnls_bounded`'s to 1e-8 (same loop, so this pins the session plumbing, not MKL's accuracy); on that toy problem MKL stops after 1 iteration at (1.0, 0.49975), short of the true constrained optimum (1.75, 0.5), which the tests do not claim. `check` flags a NaN Jacobian; `info` entries still undecoded. `f64` only. Not exercised: Windows, macOS, OpenMP/TBB, ILP64.
- Tests only (no API change): `vm_f32` (f32 `tanh/exp/sin/cos/ln/sqrt/add/sub/mul/div` vs std at 1e-6, `fmax`/`fmin` f32+f64, NaN operand ignored by both, NaN only if both NaN, signed zero unmeasured), `blas_gemm_f32` (sgemm, both layouts x 4 transposes vs a naive loop), `blas_fortran_gemm_map` (the Fortran `?gemm_` -> onemkl mapping: column-major `with_lda`, `'N'|'T'|'C'` -> `Transpose`; f32/f64 3x3 transpose pairs and f16 `hgemm` 2x2 pairs on 3x4x5 data with ld > rows, padding of C checked untouched; three seeded wrong mappings are rejected or give different numbers). Finding pinned by test: `hgemm` requires `cols*ld` elements per operand, stricter than Fortran's `(cols-1)*ld+rows`. Linux x86_64, LP64, sequential, oneMKL 2026.2.1 pip; Windows, macOS, OpenMP/TBB, ILP64 not run.
- `pde::SphericalPatchHelmholtz` (`?_sph_np`): Helmholtz `Δ_S u - q·u = F` on a sphere patch `[ap,bp] x [at,bt]` (`0 < at < bt < pi`, no pole) with Dirichlet data on all four sides. Measured on oneMKL 2026.2.1 (pip, Linux x86_64, LP64, sequential) by unit-input probes at np=6, nt=4 on two domains: argument order `(ap, bp, at, bt)`; the interior block of the solver matrix is the inverse of the same `hθ²·sinθ·(-Δ_h+q)` operator as `?_sph_p` with Dirichlet φ ends (dense-model agreement 1e-15); MKL's boundary rows/columns are decoupled lines (`j=0,nt` pass `f` through, `i=0,np` solved as θ-only problems; the `i=np` line also carries `4hθ²/(sinθ·hφ²)` extra on the diagonal), so the wrapper does the Dirichlet lift itself. Test `pde_trig` (same platform): an arbitrary grid function with non-zero boundary is recovered to 1e-10 after applying the discrete operator and solving; spherical-harmonic sum on [0.3,2.0]x[0.6,2.4], q=3, error 2.2e-3, 5.5e-4, 1.4e-4, 3.5e-5 for np/nt 16/8 to 128/64 (second order); `f32` at 64/32 under 2e-3; mutant (dropping the φ-side lift term) fails all three solver tests. Not exercised: the pole-including sphere (`at=0`), odd `np`, Neumann-like ends (none offered), `q=0`, the meaning of MKL's own boundary-line output (never used), other MKL versions, Windows, macOS, OpenMP/TBB, ILP64. Includes the Dirichlet theta data being lifted by the wrapper rather than by MKL: MKL's documentation pages could not be read, so every behavioural statement here is measured, not documented.
- Test `loaded_mkl_path` (Linux only): reads `/proc/self/maps` and fails with `STALE MKL: loaded libs from <dir> but expected under <dir>` when the loaded `libmkl*` directory is not the (symlink-resolved) `MKLROOT/lib`; a deliberately wrong root must fail first (control). Measured on the WSL rig: loaded `/root/mklenv/lib` (pip mkl 2026.2, build 20260915) via `/root/mklroot/lib` symlinks. Windows (`GetModuleFileNameW`) and macOS not implemented.

## 0.3.5 - 2026-11-22

### Added

- `blas::compact`: `trsm`, `potrf`, `getrfnp` and `geqrf` (`mkl_?trsm_compact`, `mkl_?potrf_compact`, `mkl_?getrfnp_compact`, `mkl_?geqrf_compact`) for `f32`/`f64`, with buffer-length checks against `get_size`. Test `blas_compact_factor` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1, AVX pack, column-major, `nm` 1-2, 2x2 matrices): hand-computed lower-triangular solve, Cholesky and no-pivot LU match at 1e-12; 2x2 QR matches |R| entries at 1e-12 (tau contents unchecked). Complex types not wrapped; row-major, larger sizes, SSE/AVX-512 packs, Windows, macOS, OpenMP/TBB, ILP64 not exercised.
- `pde::Helmholtz2D` (`d_/s_helmholtz_2d`): 2-D Cartesian Helmholtz/Poisson solver `Δu - q·u = f` with Dirichlet, Neumann (outward normal derivative) and periodic sides. Test `pde_trig` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1 pip): sin·sin solution on the unit square converges at second order (error ratio 3.5-4.5 from n=32 to 64, q=0 and q=3), and u = x²-y²+1 with non-zero Dirichlet data on a 2x1 rectangle, nx=16, ny=8, is reproduced to 1e-9. Measured MKL behaviour the wrapper corrects for: the library returns `(-Δ+q)⁻¹ f / hy²` (opposite sign and scaled by 1/hy² against the documented convention, fitted to 10 digits on 8 domain/q combinations at n=8) and applies no Dirichlet boundary lift (interior stayed exactly 0 for every placement of the data tried); the wrapper rescales by `-hy²` and moves boundary data to the right-hand side. Neumann and periodic (same platform): a raw 2-D probe of 8 boundary combinations x 3 domains fitted a dense reference exactly (periodic: same 1/hy² scale; Neumann: ghost-point operator with MKL weighting Neumann boundary rows by 2, so the wrapper halves the right-hand side there); MKL ignores boundary-data arrays, so the wrapper applies Dirichlet `g/h²` and Neumann `2g/h` lifts itself. Tests: exact reproduction of a quadratic with non-zero Neumann data (2-D, `q=3`, D x N, 16x8; 3-D D x N x D, 8x8x4, to 1e-9) and second-order convergence for periodic x Dirichlet, all-Neumann (2-D) and periodic x Dirichlet x Neumann (3-D). `f32` (same platform): 2-D Dirichlet x Neumann with `q=3` and 3-D all-Dirichlet reproduce polynomials to 2e-3 (single precision; periodic/Neumann 3-D `f32` untested). Not exercised: spherical solvers, 3-D raw Neumann/periodic probe (validated only through the tests above), other MKL versions, Windows, macOS, OpenMP/TBB, ILP64.
- `pde::Helmholtz3D` (`d_/s_helmholtz_3d`): 3-D counterpart of `Helmholtz2D` with the same boundary types. Test `pde_trig` (same platform as above): sin·sin·sin converges at second order (ratio 3.5-4.5 from n=16 to 32, q=0 and q=3) and u = x²-y²+z²+xyz+1 with non-zero face data on a 2x1x1 box, 16x8x4, is reproduced to 1e-9. MKL's 3-D result is `(-Δ+q)⁻¹ f / hz²` (fitted exactly on 5 box/q combinations at n=8) with no boundary lift; the wrapper corrects both. Not exercised: Neumann/periodic, spherical solvers, other MKL versions, Windows, macOS, OpenMP/TBB, ILP64; the `dpar` size is padded generously, not taken from MKL's documented formula.

## 0.3.4 - 2026-11-21

### Added

- `optim`: `numerical_jacobian_central` (`djacobix`, central differences) with a closure residual; a panic in the closure is caught in the callback and re-raised after MKL returns. Unlike the existing `numerical_jacobian` it gives MKL an owned copy of `x`. Test `optim_jacobix` (Linux x86_64, LP64, sequential, oneMKL 2026.2.1): output is column-major `m x n` and matches the analytic Jacobian within 1e-5 at `eps = 1e-8`. Single precision (`sjacobix`) not wrapped; Windows, macOS, OpenMP/TBB, ILP64 not exercised.

### Changed

- `optim::numerical_jacobian` now gives MKL an owned copy of `x`. Before, `x.as_ptr()` from a shared `&[f64]` was passed to `djacobi_init` and MKL perturbed it in place (undefined behaviour in Rust's model). No wrong result was observed before or after (oneMKL 2026.2.1, Linux x86_64, debug and release: closure sees the perturbed `x`, Jacobian matches analytic within 1e-6); this is a soundness fix, not a behaviour fix. New test `optim_numerical_jacobian`.

- `optim::djacobi_with_callback` likewise gives MKL an owned copy of `x` (same soundness reasoning, not measured separately). `numerical_jacobian` frees its RCI handle on a panicking residual (RAII guard). `m * n` is overflow-checked (`DimensionOverflow`) in the optim Jacobian routines instead of wrapping on 32-bit targets (tests use `m = usize::MAX`; 32-bit itself not run). `numerical_jacobian_central`: the residual must be `Send` and is serialised by a mutex, and MKL's output buffer is zeroed before it becomes a `&mut [f64]`; OpenMP/TBB layers not exercised, so the concurrency guard is by construction, not measured.

## 0.3.3 - 2026-11-20

### Added

- `service`: `set_xerbla_handler` (`mkl_set_xerbla`) and `set_progress_handler` (`mkl_set_progress`): safe, process-global handlers (plain `fn` pointers behind `extern "C"` trampolines; a panicking handler is caught, not unwound into MKL). `None` restores the entry MKL had before the first install. Tests `service_xerbla` and `service_progress` (one test each, own process). Measured on oneMKL 2026.2.1, Linux x86_64, LP64, sequential: `xerbla` receives the positive argument position (`2`) while the routine's `info` is `-2`; a 512x512 `dpotrf` makes 16 progress callbacks, and returning `Stop` ends it after one with `info = -1002`. Windows, macOS, OpenMP/TBB and ILP64 not exercised; routines other than `dpotrf` not checked for progress callbacks.

## 0.3.2 - 2026-11-20

### Added

- `service`: conditional numerical reproducibility (CBWR): `CbwrBranch`, `CbwrError`, `cbwr_set(branch)`, `cbwr_set_strict(branch)`, `cbwr_branch`, `cbwr_strict`, `cbwr_auto_branch` over `MKL_CBWR_Set` / `MKL_CBWR_Get` / `MKL_CBWR_Get_Auto_Branch`. Only branches present in the oneMKL 2026.2.1 headers are exposed. New test `onemkl/tests/service_cbwr.rs` (Linux x86_64, LP64, sequential; it checks the default (off) state, set, query and the `ModeLocked` late-set error (needs the `blas` feature to force a dispatch), not bit-reproducibility across CPUs). On that build `cbwr_auto_branch` returns `Auto` itself.

## 0.3.1 - 2026-11-19

### Changed

- Removed the unused `thiserror` dependency from `onemkl` (nothing in `onemkl/src` referenced it; the crate builds without it).
- New test `onemkl/tests/vml_accuracy_mode.rs` pins the VML accuracy mode: `onemkl` never calls `vmlSetMode`, so `vm` functions run in the thread default, which the test asserts is `VML_HA` (oneMKL 2026.2.1, Linux, LP64; Windows not exercised).
- ROADMAP: completeness wording and the per-routine-test criterion are marked UNVERIFIED, and each domain is mapped to its test files.

## 0.3.0 - 2026-11-18

### Breaking (pre-1.0 minor bump)

- `onemkl-sys`: the bindgen 0.72 -> 0.73 bump removed the `Copy` and `Clone` derives from two opaque handle structs, `sparse_matrix` and `DFTI_DESCRIPTOR` (they are zero-sized `_unused: [u8; 0]` types; the `*_t` / `*_HANDLE` pointer aliases are unchanged). Checked by generating `bindings.rs` with bindgen 0.72.1 (origin/main) and 0.73.2 (this branch) against oneMKL 2026.2.1 and diffing: 78 differing lines, which are the generator banner, those two derive lines, and `#[allow(unused_imports)] use super::*;` added inside 36 constant modules. No function, type name or signature changed. `onemkl` was not diffed with a tool; a search of `onemkl/src` finds no use of `sparse_matrix` or `DFTI_DESCRIPTOR` other than via the `sparse_matrix_t` / `DFTI_DESCRIPTOR_HANDLE` aliases.

### Fixed

- Linux dynamic builds: a crate that depends on `onemkl-sys` and runs its own test binary no longer dies at load with `undefined symbol: mkl_blas_dgemm` (issue #3). `onemkl-sys` now references one symbol from `libmkl_core` and one from the threading layer, so `--as-needed` keeps both in `DT_NEEDED` for every dependent; no `RUSTFLAGS` workaround is needed. Verified with a downstream crate against oneMKL 2026.2.1 (sequential, LP64, dynamic); the OpenMP and TBB layers, ILP64 and Windows were not exercised.

### Changed

- `bindgen` 0.72 -> 0.73 (resolves 0.73.2); nothing blocked it.
- CI gains a `cargo deny` job (`deny.toml`, `all-features = true`).
- README gains a claim-to-command table; the ROADMAP test count is re-measured (373 passed, 5 ignored; it said 170).

## 0.2.2 - 2026-10-31

### Changed

- Docs only, no code change. ROADMAP gains an "Ownership" section: Bonefish owns this project ("Bonefish owns oneMKL/oneAPI in our software ecosystem." (CireSnave, board 329, ruled 2026-10-30, recorded by the portfolio PM)), and the SYCL/DPC++ interface lives in `ThinkersJournal/bonefish`. The "DPC++ / SYCL APIs" out-of-scope entry now names Bonefish instead of "name and owner pending", and no longer says the sibling project depends on `onemkl-sys` (`bonefish-sys` does not). README points to Bonefish.
- The version number is a placeholder for the portfolio PM, who allocates it at the gate.

## 0.2.1 - 2026-10-30

### Changed

- ROADMAP: the "DPC++ / SYCL APIs" non-goal is withdrawn for the portfolio. It stays out of these two crates (it needs the oneAPI DPC++ compiler) and is planned as a separate sibling project for Intel GPUs. Documentation and version only; no code change.

## 0.2.0 - 2026-05-14

### Changed (minor-bump compatibility notes)

- `Error` gained a new `AllocationFailure` variant; downstream code
  matching exhaustively on `Error` needs a wildcard arm or to
  enumerate the new variant.
- `BasicRng` gained four new variants (`Sobol`, `Niederreiter`,
  `Ars5`, `Rdrand`); same caveat for exhaustive matches.
- `MKL_ENABLE_AVX`, `MKL_ENABLE_AVX512_MIC`, and
  `MKL_ENABLE_AVX512_MIC_E1` no longer appear in the `IsaLevel`
  enum — newer MKL releases (≥ 2026) drop the corresponding
  symbols, and the values they accepted are subsumed by `Sse42` /
  `Avx2` / `Avx512` / `Avx10`.

### Added — second-pass ML-focused surface expansion

- **`Stream` distribution coverage** rounded out with the
  distributions ML training and inference actually reach for:
  - `gumbel(out, displacement, scale)` (min-Gumbel — negate samples
    for the max-Gumbel used in Gumbel-softmax),
  - `laplace(out, displacement, scale)`,
  - `rayleigh(out, displacement, scale)`,
  - `chi_square(out, ndf)`,
  - `gaussian_mv(out, dimen, MatrixStorage, mean, cov_factor)` for
    multivariate normal sampling from a Cholesky factor (full /
    packed / diagonal storage),
  - `truncated_normal(out, mean, sigma, lo, hi)` (and
    `truncated_normal_f32`) via rejection sampling on top of
    `gaussian`,
  - `dirichlet(out, alpha)` derived from a sequence of `gamma`
    draws,
  - `multinomial(out, ntrial, p)` and `categorical(out, p)` for
    LLM-style token sampling,
  - `geometric(out, p)`, `hypergeometric(out, lot, marked, sample)`,
    `neg_binomial(out, a, p)`.
- **Quasi-random sequences** via `Stream::quasi_random(brng,
  dimension)` plus new `BasicRng::Sobol`, `Niederreiter`, `Ars5`,
  `Rdrand` variants. Standard primitive for Quasi-Monte Carlo
  integration, Bayesian optimization, and MC dropout uncertainty.
- **Mixed-precision iterative-refinement LAPACK** in
  `lapack`: `iter_refine_gesv_f64`, `iter_refine_posv_f64`,
  `iter_refine_gesv_c64`, `iter_refine_posv_c64` (wrap
  `LAPACKE_dsgesv` / `LAPACKE_dsposv` / `LAPACKE_zcgesv` /
  `LAPACKE_zcposv`). Returns an `IterRefineOutcome` with the
  refinement iteration count.
- **Sparse SYRK and SYPR** on `SparseMatrix<T>`: `syrk(op)` for
  `op(A)·op(A)ᵀ` (Gram matrix / normal equations) and
  `sypr(op, B, descrB)` for the symmetric triple product
  `op(A)·B·op(A)ᵀ` (GNN message passing, reduced-order models).
- **Summary-stats preprocessing extensions** on `SummaryStats<T>`:
  `quantiles(orders)`, `stream_quantiles(orders, params)`
  (Zhang-Wang streaming estimator), `robust_covariance_tbs(params)`
  (Tukey biweight S-estimator), `outliers_bacon(params)` for
  per-observation outlier weights, and `impute_missing(params)` for
  NaN-marked imputation. Sensible defaults via
  `SummaryStats::<f64>::bacon_default_params()` and
  `SummaryStats::<f64>::impute_default_params()`.
- **Service module expansion**:
  - `AlignedBuffer<T>` — owned `MKL_malloc`-backed buffer with
    user-specified alignment, `Deref<Target = [T]>` access, freed
    via `MKL_free` on drop. SIMD-aligned (e.g. 64-byte for
    AVX-512) tensor backing without copies.
  - `ThreadCountGuard` — RAII guard that sets the calling thread's
    local MKL thread count on construction and restores it on
    drop.
  - `enable_instructions(IsaLevel)` with an `IsaLevel` enum
    covering `Sse42`, `Avx`, `Avx2`, `Avx512`, `Avx10`, and all
    the enabled-N variants — wraps `MKL_Enable_Instructions`.
  - `cpu_clocks()`, `cpu_frequency_ghz()`, `max_cpu_frequency_ghz()`
    for per-call timing diagnostics.
- **New error variant** `Error::AllocationFailure` for
  `MKL_malloc`-style failures.

### Added — every major oneMKL domain has a safe Rust wrapper

#### BLAS and BLAS-like extensions (`blas`)

- Level 1 / 2 / 3 covering all universal, real-only, and complex-only
  routines, including banded and packed variants.
- Strided batched: `gemm_batch_strided`, `trsm_batch_strided`,
  `gemv_batch_strided`, `dgmm_batch_strided`, `axpy_batch_strided`,
  `copy_batch_strided`, `gemm3m_batch_strided`.
- Pointer-array batched: `gemm_batch`, `gemv_batch`, `trsm_batch`
  with matching `*BatchGroup` structs that flatten group descriptors
  into MKL's parallel parameter arrays.
- Mixed-precision GEMMs in `blas::mixed_precision`: `gemm_bf16_f32`,
  `gemm_f16_f32`, `gemm_e5m2_f32`, `gemm_e4m3_f32`, `gemm_s8u8_s32`,
  `gemm_s16_s32`, `hgemm`. Inputs are taken as raw bit-pattern
  slices so callers can integrate with whatever bf16 / fp16 / fp8
  representation they already use.
- JIT GEMM in `blas::jit`: `JitGemm<T>` for f32 / f64 / Complex32 /
  Complex64 with runtime-specialized small kernels and
  `JitStatus::{Compiled, Fallback}` introspection.
- Pack / compute API in `blas::packed`: `PackedMatrix<T>` plus
  `gemm_compute_packed_a` / `gemm_compute_packed_b` for amortized
  packing across many GEMMs.
- Compact BLAS in `blas::compact`: SIMD-packed batched GEMM with
  `gepack` / `geunpack` / `gemm` / `get_size` and three pack widths
  (Sse / Avx / Avx512).
- Out-of-place / in-place transpose, axpby, omatcopy, omatadd.

#### LAPACK (`lapack`)

- Linear solvers (general, symmetric, Hermitian, banded, packed, PD).
- Least squares and QR (`gels`, `gelsd`, `geqrf`, `gelqf`, `orgqr`,
  `ungqr`).
- Eigenvalue and SVD (`syev`, `heev`, `geev_real`, `geev_complex`,
  `gesdd`, `gesvd`).
- Generalized eigenvalue (`sygv`, `hegv`, `ggev_real`,
  `ggev_complex`).
- Divide-and-conquer + RRR (`syevd`, `heevd`, `syevr`, `heevr`).
- Auxiliary: `lacpy`, `lange`, `gecon`, `laswp`, `larfg`.

#### Sparse BLAS (`sparse`)

- `SparseMatrix<T>` with constructors for CSR / COO / CSC / BSR.
- Inspector-Executor: `mv` / `mm` / `trsv` / `optimize`, plus
  Sparse QR via `qr_factor` / `qr_solve`.
- Format conversion (`copy`, `convert_csr`, `convert_csc`,
  `convert_coo`, `convert_bsr`, `order`) and analysis-stage hint
  setters (`set_mv_hint`, `set_mm_hint`, `set_sv_hint`).
- Sparse arithmetic: `add`, `spmm`, `spmmd`.
- Iterative-solver primitives: `dot_mv`, `symgs`, `symgs_mv`.

#### Sparse direct solvers

- PARDISO (`pardiso`): factor + solve, multi-RHS, cached
  factorization, diagonal extraction (`with_diagonal_enabled` /
  `get_diagonal`), save / restore handle (`save_handle` /
  `load_handle` / `delete_handle_files`), low-level `export`,
  user-supplied `perm`, low-level `pardiso_64_raw` for the always-
  64-bit interface, `set_pardiso_pivot_callback` for custom pivot
  logic.
- DSS (`dss`): real and complex factor / solve, multi-RHS, statistics
  readout (timing / memory / determinant / inertia).

#### Iterative sparse solvers (`iss`)

- Closure-driven `solve_cg` and `solve_fgmres` returning `IssResult`
  with iterations, residual norms, and `IssStopReason`.
- User-driven step-by-step API: `CgSession` / `FgmresSession` with
  `step` returning an `RciAction` enum.

#### Preconditioners (`preconditioners`)

- ILU0 and ILUT factorization plus `apply_ilu` for the two-step
  triangular solve.

#### Eigensolvers (`feast`)

- Dense / CSR / banded standard problems and dense generalized
  problem, real and complex.

#### FFT (`fft`)

- 1-D / 2-D / 3-D / N-D complex transforms, in-place and out-of-place.
- Real-input transforms with CCE storage.
- Configurable forward / backward scaling (`*_with_scales`
  constructors).

#### Random numbers and statistics (`rng`)

- VSL `Stream` RAII type with all major BRNGs.
- Continuous and discrete distributions.
- 1-D convolution / correlation tasks (`Conv1d`, `Corr1d`).
- Multivariate summary statistics (`SummaryStats` with `mean`,
  `variance`, `min`, `max`, `sum`).

#### Vector math (`vm`)

- All major function families (transcendental, trigonometric,
  hyperbolic, special, rounding) with elementwise vector operations.

#### Optimization (`optim`)

- Trust-region nonlinear least squares (`solve_trnls`) and bound-
  constrained variant (`solve_trnls_bounded`), each returning
  `TrnlsResult` with iteration count, stopping criterion, and
  initial / final residual norms.
- RCI numerical Jacobian and low-level `djacobi_with_callback` for
  direct-FFI Jacobian computation.

#### Data fitting (`data_fitting`)

- Cubic splines: natural, Bessel, Akima, Hermite — all interpolatable
  and integrable.

#### PDE support (`pde`)

- Trigonometric transforms: Sine, Cosine, four staggered variants
  for spectral PDE solvers.

#### Service (`service`)

- Version, threading, memory, verbose mode, finalize.

### Build infrastructure

- Two-crate workspace: `onemkl-sys` (raw bindgen FFI) and `onemkl`
  (safe wrappers).
- Per-domain Cargo features all enabled by default; downstream
  callers can `default-features = false` and pick exactly what they
  need.
- Build configuration features: `lp64` / `ilp64` (interface),
  `threading-sequential` / `threading-intel-openmp` /
  `threading-tbb`, `link-dynamic` / `link-static`.
- MPI-gated domains as opt-in features: `cluster-sparse-solver`,
  `cdft`, `scalapack`, `blacs`, `pblas`.

### Documentation

- Crate-level rustdoc with a use-case-oriented orientation guide.
- Per-module rustdoc on every public domain.
- `examples/` directory with five runnable programs:
  `solve_linear_system`, `sparse_cg`, `fft_signal`,
  `quantized_inference`, `transformer_qkv_projection`.
- README with feature table and minimal example.
- `ROADMAP.md` tracking coverage tiers per domain.

### Known gaps

These are wrapped at the FFI level via `onemkl::sys` but lack a
high-level safe wrapper:

- FFT alternate real-input storage formats (CCS / PACK / PERM) —
  CCE format is fully wrapped.
- PARDISO Schur complement extraction — the `export` method is
  exposed but the exact MKL call sequence for Schur output is
  finicky enough that it currently crashes inside MKL.
- High-level `Pardiso64<T>` state-managed wrapper — only the
  low-level `pardiso_64_raw` is wrapped.
- Sparse `mkl_sparse_sp2m` (with request flags) and `_syprd`.

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended Eigensolver — the FEAST contour-integration eigensolver.
//!
//! FEAST finds all eigenvalues and eigenvectors of a Hermitian /
//! symmetric matrix that lie inside a user-specified search interval
//! `[emin, emax]`. It is competitive with traditional QR-based solvers
//! when only a sub-range of the spectrum is needed.
//!
//! The wrappers below cover the standard problem `A x = λ x` for
//! dense, sparse-CSR, and banded `A`, plus the generalized problem
//! `A x = λ B x` for dense and sparse-CSR `A` / `B`. The reverse-communication
//! interface (`?feast_srci` / `?feast_hrci`) is in [`rci`].

pub mod rci;

use core::ffi::c_char;

use num_complex::{Complex32, Complex64};
use onemkl_sys::{self as sys, MKL_INT};

use crate::enums::UpLo;
use crate::error::{Error, Result};
use crate::util::status_i32;

/// Result of a FEAST solve.
#[derive(Debug, Clone)]
pub struct FeastResult<T, R> {
    /// Eigenvalues in `[emin, emax]`. Length is the number of
    /// converged eigenvalues `m`.
    pub eigenvalues: Vec<R>,
    /// Eigenvectors corresponding to `eigenvalues`. Each column is one
    /// eigenvector; the matrix is column-major with leading dimension
    /// `n` (the matrix order). Total length: `n * m`.
    pub eigenvectors: Vec<T>,
    /// Number of converged eigenvalues.
    pub m: usize,
    /// Relative trace error reported by FEAST.
    pub epsout: R,
    /// Number of refinement loops used.
    pub loop_count: MKL_INT,
    /// Per-eigenpair residuals. Length matches eigenvalues.
    pub residuals: Vec<R>,
}

/// Real symmetric dense FEAST solver: returns eigenvalues of `A` in
/// `[emin, emax]`.
///
/// `m0_estimate` is an upper bound on the number of eigenvalues
/// expected in the interval; the algorithm may use less. A common
/// choice is `m0_estimate = 2 * estimate`. The buffers below are
/// sized to `m0_estimate` and trimmed to the actual count on return.
pub fn eigh_real_dense<T: FeastReal>(
    uplo: UpLo,
    a: &[T],
    n: usize,
    lda: usize,
    emin: T,
    emax: T,
    m0_estimate: usize,
) -> Result<FeastResult<T, T>> {
    check_feast_dims(n, m0_estimate)?;
    if lda < n {
        return Err(Error::InvalidArgument("lda must be at least n"));
    }
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let lda_i: MKL_INT = lda.try_into().map_err(|_| Error::DimensionOverflow)?;
    if a.len() < lda * n {
        return Err(Error::InvalidArgument("A buffer is smaller than lda * n"));
    }
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;

    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };

    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T> = vec![T::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero(); n * m0_estimate];
    let mut residuals: Vec<T> = vec![T::zero(); m0_estimate];

    unsafe {
        T::feast_dense_real(
            &uplo_c,
            &n_i,
            a.as_ptr(),
            &lda_i,
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }

    // info == 0 → success.
    // info == 1 → "no eigenvalue found" (warning); treat as success-with-empty.
    // info > 1 → genuine failure.
    if !(0..=1).contains(&info) {
        return Err(Error::LapackComputationFailure {
            info: status_i32(info),
        });
    }
    let m = m_actual.max(0) as usize;
    eigenvalues.truncate(m);
    residuals.truncate(m);
    eigenvectors.truncate(n * m);
    Ok(FeastResult {
        eigenvalues,
        eigenvectors,
        m,
        epsout,
        loop_count,
        residuals,
    })
}

/// Complex Hermitian dense FEAST solver.
pub fn eigh_complex_dense<T: FeastComplex>(
    uplo: UpLo,
    a: &[T],
    n: usize,
    lda: usize,
    emin: T::Real,
    emax: T::Real,
    m0_estimate: usize,
) -> Result<FeastResult<T, T::Real>> {
    check_feast_dims(n, m0_estimate)?;
    if lda < n {
        return Err(Error::InvalidArgument("lda must be at least n"));
    }
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let lda_i: MKL_INT = lda.try_into().map_err(|_| Error::DimensionOverflow)?;
    if a.len() < lda * n {
        return Err(Error::InvalidArgument("A buffer is smaller than lda * n"));
    }
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;

    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };

    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::Real::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero_complex(); n * m0_estimate];
    let mut residuals: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];

    unsafe {
        T::feast_dense_complex(
            &uplo_c,
            &n_i,
            a.as_ptr(),
            &lda_i,
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }

    // info == 0 → success.
    // info == 1 → "no eigenvalue found" (warning); treat as success-with-empty.
    // info > 1 → genuine failure.
    if !(0..=1).contains(&info) {
        return Err(Error::LapackComputationFailure {
            info: status_i32(info),
        });
    }
    let m = m_actual.max(0) as usize;
    eigenvalues.truncate(m);
    residuals.truncate(m);
    eigenvectors.truncate(n * m);
    Ok(FeastResult {
        eigenvalues,
        eigenvectors,
        m,
        epsout,
        loop_count,
        residuals,
    })
}

/// Real symmetric CSR FEAST solver. Wraps `?feast_scsrev`.
///
/// `sa`, `isa`, `jsa` are 1-based CSR storage of `A`. The wrapper
/// stores only the upper or lower triangle as selected by `uplo`.
#[allow(
    clippy::too_many_arguments,
    reason = "stable public surface: published since v0.1.0 with 8 arguments; changing the signature breaks consumers"
)]
pub fn eigh_real_csr<T: FeastReal>(
    uplo: UpLo,
    n: usize,
    sa: &[T],
    isa: &[MKL_INT],
    jsa: &[MKL_INT],
    emin: T,
    emax: T,
    m0_estimate: usize,
) -> Result<FeastResult<T, T>> {
    if isa.len() != n + 1 {
        return Err(Error::InvalidArgument("isa must have length n + 1"));
    }
    if jsa.len() != sa.len() {
        return Err(Error::InvalidArgument(
            "jsa and sa must have the same length",
        ));
    }
    check_feast_dims(n, m0_estimate)?;
    crate::util::validate_compressed(isa, jsa, 1, n, n)?;
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T> = vec![T::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero(); n * m0_estimate];
    let mut residuals: Vec<T> = vec![T::zero(); m0_estimate];

    unsafe {
        T::feast_csr_real(
            &uplo_c,
            &n_i,
            sa.as_ptr(),
            isa.as_ptr(),
            jsa.as_ptr(),
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_real_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Complex Hermitian CSR FEAST solver. Wraps `?feast_hcsrev`.
#[allow(
    clippy::too_many_arguments,
    reason = "stable public surface: published since v0.1.0 with 8 arguments; changing the signature breaks consumers"
)]
pub fn eigh_complex_csr<T: FeastComplex>(
    uplo: UpLo,
    n: usize,
    sa: &[T],
    isa: &[MKL_INT],
    jsa: &[MKL_INT],
    emin: T::Real,
    emax: T::Real,
    m0_estimate: usize,
) -> Result<FeastResult<T, T::Real>> {
    if isa.len() != n + 1 {
        return Err(Error::InvalidArgument("isa must have length n + 1"));
    }
    if jsa.len() != sa.len() {
        return Err(Error::InvalidArgument(
            "jsa and sa must have the same length",
        ));
    }
    check_feast_dims(n, m0_estimate)?;
    crate::util::validate_compressed(isa, jsa, 1, n, n)?;
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::Real::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero_complex(); n * m0_estimate];
    let mut residuals: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];

    unsafe {
        T::feast_csr_complex(
            &uplo_c,
            &n_i,
            sa.as_ptr(),
            isa.as_ptr(),
            jsa.as_ptr(),
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_complex_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Real symmetric banded FEAST solver. Wraps `?feast_sbev`.
///
/// `kla` is the number of subdiagonals (or superdiagonals — must be
/// equal because `A` is symmetric). The matrix `a` is stored in LAPACK
/// band format with leading dimension `lda >= kla + 1`.
#[allow(
    clippy::too_many_arguments,
    reason = "stable public surface: published since v0.1.0 with 8 arguments; changing the signature breaks consumers"
)]
pub fn eigh_real_banded<T: FeastReal>(
    uplo: UpLo,
    n: usize,
    kla: usize,
    a: &[T],
    lda: usize,
    emin: T,
    emax: T,
    m0_estimate: usize,
) -> Result<FeastResult<T, T>> {
    if a.len() < lda * n {
        return Err(Error::InvalidArgument("A buffer is smaller than lda * n"));
    }
    check_feast_dims(n, m0_estimate)?;
    if kla >= n || lda < kla + 1 {
        return Err(Error::InvalidArgument("need kla < n and lda >= kla + 1"));
    }
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let kla_i: MKL_INT = kla.try_into().map_err(|_| Error::DimensionOverflow)?;
    let lda_i: MKL_INT = lda.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T> = vec![T::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero(); n * m0_estimate];
    let mut residuals: Vec<T> = vec![T::zero(); m0_estimate];

    unsafe {
        T::feast_banded_real(
            &uplo_c,
            &n_i,
            &kla_i,
            a.as_ptr(),
            &lda_i,
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_real_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Complex Hermitian banded FEAST solver. Wraps `?feast_hbev`.
#[allow(
    clippy::too_many_arguments,
    reason = "stable public surface: published since v0.1.0 with 8 arguments; changing the signature breaks consumers"
)]
pub fn eigh_complex_banded<T: FeastComplex>(
    uplo: UpLo,
    n: usize,
    kla: usize,
    a: &[T],
    lda: usize,
    emin: T::Real,
    emax: T::Real,
    m0_estimate: usize,
) -> Result<FeastResult<T, T::Real>> {
    if a.len() < lda * n {
        return Err(Error::InvalidArgument("A buffer is smaller than lda * n"));
    }
    check_feast_dims(n, m0_estimate)?;
    if kla >= n || lda < kla + 1 {
        return Err(Error::InvalidArgument("need kla < n and lda >= kla + 1"));
    }
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let kla_i: MKL_INT = kla.try_into().map_err(|_| Error::DimensionOverflow)?;
    let lda_i: MKL_INT = lda.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::Real::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero_complex(); n * m0_estimate];
    let mut residuals: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];

    unsafe {
        T::feast_banded_complex(
            &uplo_c,
            &n_i,
            &kla_i,
            a.as_ptr(),
            &lda_i,
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_complex_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Real symmetric generalized dense FEAST solver: solves
/// `A x = λ B x` with `A` symmetric and `B` symmetric positive
/// definite. Wraps `?feast_sygv`.
#[allow(
    clippy::too_many_arguments,
    reason = "stable public surface: published since v0.1.0 with 9 arguments; changing the signature breaks consumers"
)]
pub fn gen_eigh_real_dense<T: FeastReal>(
    uplo: UpLo,
    n: usize,
    a: &[T],
    lda: usize,
    b: &[T],
    ldb: usize,
    emin: T,
    emax: T,
    m0_estimate: usize,
) -> Result<FeastResult<T, T>> {
    if a.len() < lda * n || b.len() < ldb * n {
        return Err(Error::InvalidArgument(
            "A or B buffer is smaller than its leading dimension * n",
        ));
    }
    check_feast_dims(n, m0_estimate)?;
    if lda < n || ldb < n {
        return Err(Error::InvalidArgument("lda and ldb must be at least n"));
    }
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let lda_i: MKL_INT = lda.try_into().map_err(|_| Error::DimensionOverflow)?;
    let ldb_i: MKL_INT = ldb.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T> = vec![T::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero(); n * m0_estimate];
    let mut residuals: Vec<T> = vec![T::zero(); m0_estimate];

    unsafe {
        T::feast_dense_gen_real(
            &uplo_c,
            &n_i,
            a.as_ptr(),
            &lda_i,
            b.as_ptr(),
            &ldb_i,
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_real_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Complex Hermitian generalized dense FEAST solver: solves
/// `A x = λ B x` with `A` Hermitian and `B` Hermitian positive
/// definite. Wraps `?feast_hegv`.
#[allow(
    clippy::too_many_arguments,
    reason = "stable public surface: published since v0.1.0 with 9 arguments; changing the signature breaks consumers"
)]
pub fn gen_eigh_complex_dense<T: FeastComplex>(
    uplo: UpLo,
    n: usize,
    a: &[T],
    lda: usize,
    b: &[T],
    ldb: usize,
    emin: T::Real,
    emax: T::Real,
    m0_estimate: usize,
) -> Result<FeastResult<T, T::Real>> {
    if a.len() < lda * n || b.len() < ldb * n {
        return Err(Error::InvalidArgument(
            "A or B buffer is smaller than its leading dimension * n",
        ));
    }
    check_feast_dims(n, m0_estimate)?;
    if lda < n || ldb < n {
        return Err(Error::InvalidArgument("lda and ldb must be at least n"));
    }
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let lda_i: MKL_INT = lda.try_into().map_err(|_| Error::DimensionOverflow)?;
    let ldb_i: MKL_INT = ldb.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::Real::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero_complex(); n * m0_estimate];
    let mut residuals: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];

    unsafe {
        T::feast_dense_gen_complex(
            &uplo_c,
            &n_i,
            a.as_ptr(),
            &lda_i,
            b.as_ptr(),
            &ldb_i,
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_complex_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Real symmetric generalized banded FEAST solver: solves `A x = λ B x`
/// with `A` symmetric and `B` symmetric positive definite, both in
/// LAPACK band storage. Wraps `?feast_sbgv`.
///
/// `kla` / `klb` are the numbers of sub- (equivalently super-) diagonals
/// of `A` / `B`, and `lda >= kla + 1`, `ldb >= klb + 1`. Storage for
/// `uplo = Full` carries both triangles, so MKL then needs
/// `lda >= 2 * kla + 1` (and likewise `ldb`); a smaller value is rejected
/// by MKL through `info`. `kla` and `klb` must be at least 1 (a diagonal
/// matrix is stored with one zero off-diagonal): `klb = 0` crashed MKL
/// with SIGFPE when measured. Interval and `m0_estimate` semantics are as for
/// [`gen_eigh_real_csr`].
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors ?feast_sbgv: two band matrices, the search interval and the subspace size"
)]
pub fn gen_eigh_real_banded<T: FeastReal>(
    uplo: UpLo,
    n: usize,
    kla: usize,
    a: &[T],
    lda: usize,
    klb: usize,
    b: &[T],
    ldb: usize,
    emin: T,
    emax: T,
    m0_estimate: usize,
) -> Result<FeastResult<T, T>> {
    check_gen_banded(n, (kla, a.len(), lda), (klb, b.len(), ldb), m0_estimate)?;
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let kla_i: MKL_INT = kla.try_into().map_err(|_| Error::DimensionOverflow)?;
    let lda_i: MKL_INT = lda.try_into().map_err(|_| Error::DimensionOverflow)?;
    let klb_i: MKL_INT = klb.try_into().map_err(|_| Error::DimensionOverflow)?;
    let ldb_i: MKL_INT = ldb.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T> = vec![T::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero(); n * m0_estimate];
    let mut residuals: Vec<T> = vec![T::zero(); m0_estimate];

    unsafe {
        T::feast_banded_gen_real(
            &uplo_c,
            &n_i,
            &kla_i,
            a.as_ptr(),
            &lda_i,
            &klb_i,
            b.as_ptr(),
            &ldb_i,
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_real_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Complex Hermitian generalized banded FEAST solver: solves
/// `A x = λ B x` with `A` Hermitian and `B` Hermitian positive definite,
/// both in LAPACK band storage. Wraps `?feast_hbgv`. Storage and the
/// meaning of `m0_estimate` are as for [`gen_eigh_real_banded`].
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors ?feast_hbgv: two band matrices, the search interval and the subspace size"
)]
pub fn gen_eigh_complex_banded<T: FeastComplex>(
    uplo: UpLo,
    n: usize,
    kla: usize,
    a: &[T],
    lda: usize,
    klb: usize,
    b: &[T],
    ldb: usize,
    emin: T::Real,
    emax: T::Real,
    m0_estimate: usize,
) -> Result<FeastResult<T, T::Real>> {
    check_gen_banded(n, (kla, a.len(), lda), (klb, b.len(), ldb), m0_estimate)?;
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let kla_i: MKL_INT = kla.try_into().map_err(|_| Error::DimensionOverflow)?;
    let lda_i: MKL_INT = lda.try_into().map_err(|_| Error::DimensionOverflow)?;
    let klb_i: MKL_INT = klb.try_into().map_err(|_| Error::DimensionOverflow)?;
    let ldb_i: MKL_INT = ldb.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::Real::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero_complex(); n * m0_estimate];
    let mut residuals: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];

    unsafe {
        T::feast_banded_gen_complex(
            &uplo_c,
            &n_i,
            &kla_i,
            a.as_ptr(),
            &lda_i,
            &klb_i,
            b.as_ptr(),
            &ldb_i,
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_complex_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Argument checks shared by the generalized banded drivers: each band
/// buffer holds `ld * n` elements with `ld >= kl + 1` and `kl < n`.
fn check_gen_banded(
    n: usize,
    a: (usize, usize, usize),
    b: (usize, usize, usize),
    m0: usize,
) -> Result<()> {
    check_feast_dims(n, m0)?;
    let (kla, alen, lda) = a;
    let (klb, blen, ldb) = b;
    // kla = 0 / klb = 0 (a purely diagonal band) is rejected: MKL's
    // ?feast_sbgv raised SIGFPE for klb = 0 (measured, oneMKL 2026.2,
    // Linux); store a diagonal matrix with one zero off-diagonal instead.
    if kla == 0 || klb == 0 || kla >= n || klb >= n || lda < kla + 1 || ldb < klb + 1 {
        return Err(Error::InvalidArgument(
            "need 1 <= kla, klb < n and lda >= kla + 1, ldb >= klb + 1",
        ));
    }
    if lda.checked_mul(n).is_none_or(|need| alen < need) {
        return Err(Error::InvalidArgument("A buffer is smaller than lda * n"));
    }
    if ldb.checked_mul(n).is_none_or(|need| blen < need) {
        return Err(Error::InvalidArgument("B buffer is smaller than ldb * n"));
    }
    Ok(())
}

/// Real symmetric generalized CSR FEAST solver: solves `A x = λ B x`
/// with `A` symmetric and `B` symmetric positive definite. Wraps
/// `?feast_scsrgv`.
///
/// `sa`, `isa`, `jsa` and `sb`, `isb`, `jsb` are 1-based CSR storage of
/// `A` and `B`; only the triangle selected by `uplo` is read from either.
/// MKL rejects a `B` that is only semidefinite (non-zero `info`), so
/// massless degrees of freedom must be reduced out of a modal problem
/// first.
///
/// FEAST returns every eigenvalue in `[emin, emax]`, ascending, with
/// their count `m`; it does not find "the `k` lowest". A caller that
/// wants a fixed count widens the interval until `m` is large enough.
/// `m0_estimate` must be at least the number of eigenvalues in the
/// interval: if it is too small FEAST reports `info = 3`, surfaced as
/// [`Error::LapackComputationFailure`], and the call can be repeated
/// with a larger subspace.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors ?feast_scsrgv: two CSR triplets, the search interval and the subspace size"
)]
pub fn gen_eigh_real_csr<T: FeastReal>(
    uplo: UpLo,
    n: usize,
    sa: &[T],
    isa: &[MKL_INT],
    jsa: &[MKL_INT],
    sb: &[T],
    isb: &[MKL_INT],
    jsb: &[MKL_INT],
    emin: T,
    emax: T,
    m0_estimate: usize,
) -> Result<FeastResult<T, T>> {
    check_gen_csr(n, (isa, jsa, sa.len()), (isb, jsb, sb.len()), m0_estimate)?;
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T> = vec![T::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero(); n * m0_estimate];
    let mut residuals: Vec<T> = vec![T::zero(); m0_estimate];

    unsafe {
        T::feast_csr_gen_real(
            &uplo_c,
            &n_i,
            sa.as_ptr(),
            isa.as_ptr(),
            jsa.as_ptr(),
            sb.as_ptr(),
            isb.as_ptr(),
            jsb.as_ptr(),
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_real_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// Complex Hermitian generalized CSR FEAST solver: solves
/// `A x = λ B x` with `A` Hermitian and `B` Hermitian positive definite.
/// Wraps `?feast_hcsrgv`. Storage and the meaning of `m0_estimate` are
/// as for [`gen_eigh_real_csr`].
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors ?feast_hcsrgv: two CSR triplets, the search interval and the subspace size"
)]
pub fn gen_eigh_complex_csr<T: FeastComplex>(
    uplo: UpLo,
    n: usize,
    sa: &[T],
    isa: &[MKL_INT],
    jsa: &[MKL_INT],
    sb: &[T],
    isb: &[MKL_INT],
    jsb: &[MKL_INT],
    emin: T::Real,
    emax: T::Real,
    m0_estimate: usize,
) -> Result<FeastResult<T, T::Real>> {
    check_gen_csr(n, (isa, jsa, sa.len()), (isb, jsb, sb.len()), m0_estimate)?;
    let n_i: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
    let m0_i: MKL_INT = m0_estimate
        .try_into()
        .map_err(|_| Error::DimensionOverflow)?;
    let mut fpm: [MKL_INT; 128] = [0; 128];
    unsafe { sys::feastinit(fpm.as_mut_ptr()) };
    let uplo_c: c_char = uplo.as_char() as c_char;
    let mut epsout = T::Real::zero();
    let mut loop_count: MKL_INT = 0;
    let mut m_actual: MKL_INT = 0;
    let mut info: MKL_INT = 0;
    let mut m0_inout: MKL_INT = m0_i;
    let mut eigenvalues: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];
    let mut eigenvectors: Vec<T> = vec![T::zero_complex(); n * m0_estimate];
    let mut residuals: Vec<T::Real> = vec![T::Real::zero(); m0_estimate];

    unsafe {
        T::feast_csr_gen_complex(
            &uplo_c,
            &n_i,
            sa.as_ptr(),
            isa.as_ptr(),
            jsa.as_ptr(),
            sb.as_ptr(),
            isb.as_ptr(),
            jsb.as_ptr(),
            fpm.as_mut_ptr(),
            &mut epsout,
            &mut loop_count,
            &emin,
            &emax,
            &mut m0_inout,
            eigenvalues.as_mut_ptr(),
            eigenvectors.as_mut_ptr(),
            &mut m_actual,
            residuals.as_mut_ptr(),
            &mut info,
        );
    }
    finish_complex_result(
        FeastStatus {
            info,
            m_actual,
            epsout,
            loop_count,
        },
        n,
        eigenvalues,
        eigenvectors,
        residuals,
    )
}

/// What a FEAST driver reports besides the buffers (`info`, the eigenvalue
/// count found, the last residual norm and the refinement loop count).
struct FeastStatus<R> {
    info: MKL_INT,
    m_actual: MKL_INT,
    epsout: R,
    loop_count: MKL_INT,
}

fn finish_real_result<T: FeastReal>(
    status: FeastStatus<T>,
    n: usize,
    mut eigenvalues: Vec<T>,
    mut eigenvectors: Vec<T>,
    mut residuals: Vec<T>,
) -> Result<FeastResult<T, T>> {
    let FeastStatus {
        info,
        m_actual,
        epsout,
        loop_count,
    } = status;
    if !(0..=1).contains(&info) {
        return Err(Error::LapackComputationFailure {
            info: status_i32(info),
        });
    }
    let m = m_actual.max(0) as usize;
    eigenvalues.truncate(m);
    residuals.truncate(m);
    eigenvectors.truncate(n * m);
    Ok(FeastResult {
        eigenvalues,
        eigenvectors,
        m,
        epsout,
        loop_count,
        residuals,
    })
}

fn finish_complex_result<T: FeastComplex>(
    status: FeastStatus<T::Real>,
    n: usize,
    mut eigenvalues: Vec<T::Real>,
    mut eigenvectors: Vec<T>,
    mut residuals: Vec<T::Real>,
) -> Result<FeastResult<T, T::Real>> {
    let FeastStatus {
        info,
        m_actual,
        epsout,
        loop_count,
    } = status;
    if !(0..=1).contains(&info) {
        return Err(Error::LapackComputationFailure {
            info: status_i32(info),
        });
    }
    let m = m_actual.max(0) as usize;
    eigenvalues.truncate(m);
    residuals.truncate(m);
    eigenvectors.truncate(n * m);
    Ok(FeastResult {
        eigenvalues,
        eigenvectors,
        m,
        epsout,
        loop_count,
        residuals,
    })
}

// =====================================================================
// Trait wiring
// =====================================================================

/// Real scalar types supported by FEAST dense drivers.
#[allow(
    missing_docs,
    reason = "dispatch trait: per-precision shims over the oneMKL routine of the same name; the documented surface is the free function that calls them"
)]
pub trait FeastReal: Copy + 'static {
    fn zero() -> Self;
    /// Raw `feast_dense_real` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the search interval, `emin < emax`).
    /// `a` must be valid for reads of `lda * n` elements (column-major, `lda >= n` pointed to by `lda`), at least the triangle selected by `uplo`; real symmetric (or Hermitian per the type).
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// **Verified** by guard-page probe (smallest buffer for which the call did not fault: `a`: n * n (uplo = F), `e`: m0, `x`: n * m0, `res`: m0 elements, n = 20, m0 = 10, via `dfeast_syev`; oneMKL 2026.2, Linux x86_64). Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_syev argument for argument"
    )]
    unsafe fn feast_dense_real(
        uplo: *const c_char,
        n: *const MKL_INT,
        a: *const Self,
        lda: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self,
        loop_: *mut MKL_INT,
        emin: *const Self,
        emax: *const Self,
        m0: *mut MKL_INT,
        e: *mut Self,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self,
        info: *mut MKL_INT,
    );

    /// Raw `feast_csr_real` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the search interval, `emin < emax`).
    /// `sa`, `isa`, `jsa` describe an `n x n` CSR matrix (1-based, as FEAST requires): `isa` must hold `n + 1` entries, `jsa` and `sa` `isa[n] - 1` entries; only the triangle selected by `uplo` is read; `sa`, `isa`, `jsa` must be readable for those lengths.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// **Verified** by guard-page probe (`tools/size-probes/feast2.c`, smallest buffer for which the call did not fault, n = 20, m0 = 10, tridiagonal matrix, via `dfeast_scsrev`; oneMKL 2026.2, Linux x86_64): `sa` and `jsa`: nnz of the stored triangle (58 for uplo = F, 39 for uplo = U), `isa`: n + 1, `e`: m0, `x`: n * m0, `res`: m0 elements.
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_scsrev argument for argument"
    )]
    unsafe fn feast_csr_real(
        uplo: *const c_char,
        n: *const MKL_INT,
        sa: *const Self,
        isa: *const MKL_INT,
        jsa: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self,
        loop_: *mut MKL_INT,
        emin: *const Self,
        emax: *const Self,
        m0: *mut MKL_INT,
        e: *mut Self,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self,
        info: *mut MKL_INT,
    );

    /// Raw `feast_banded_real` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the search interval, `emin < emax`).
    /// `a` must be valid for reads of `lda * n` elements in LAPACK band storage with `kla` (pointed to) super/sub-diagonals, `lda >= kla + 1`.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// **Verified** by guard-page probe (`tools/size-probes/feast2.c`, smallest buffer for which the call did not fault, n = 20, kla = 1, m0 = 10, via `dfeast_sbev`; oneMKL 2026.2, Linux x86_64): `a`: lda * n (40 for uplo = U or L with lda = 2, 60 for uplo = F with lda = 3), `e`: m0, `x`: n * m0, `res`: m0 elements.
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_sbev argument for argument"
    )]
    unsafe fn feast_banded_real(
        uplo: *const c_char,
        n: *const MKL_INT,
        kla: *const MKL_INT,
        a: *const Self,
        lda: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self,
        loop_: *mut MKL_INT,
        emin: *const Self,
        emax: *const Self,
        m0: *mut MKL_INT,
        e: *mut Self,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self,
        info: *mut MKL_INT,
    );

    /// Raw `feast_banded_gen_real` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the search interval, `emin < emax`).
    /// `a` and `b` must be valid for reads of `lda * n` and `ldb * n` elements in LAPACK band storage with `kla` / `klb` (pointed to) super/sub-diagonals, `lda >= kla + 1`, `ldb >= klb + 1`; `b` positive definite.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// Extents are unverified (from MKL documentation; no guard-page probe).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_sbgv argument for argument"
    )]
    unsafe fn feast_banded_gen_real(
        uplo: *const c_char,
        n: *const MKL_INT,
        kla: *const MKL_INT,
        a: *const Self,
        lda: *const MKL_INT,
        klb: *const MKL_INT,
        b: *const Self,
        ldb: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self,
        loop_: *mut MKL_INT,
        emin: *const Self,
        emax: *const Self,
        m0: *mut MKL_INT,
        e: *mut Self,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self,
        info: *mut MKL_INT,
    );

    /// Raw `feast_dense_gen_real` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the search interval, `emin < emax`).
    /// `a` and `b` must be valid for reads of `lda * n` and `ldb * n` elements (column-major, `lda`, `ldb >= n`), `b` symmetric positive definite; only the triangle selected by `uplo` is read.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// **Verified** by guard-page probe (`tools/size-probes/feast2.c`, smallest buffer for which the call did not fault, n = 20, m0 = 10, uplo = F, B = I, via `dfeast_sygv`; oneMKL 2026.2, Linux x86_64): `a` and `b`: n * n elements each (lda = ldb = n).
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_sygv argument for argument"
    )]
    unsafe fn feast_dense_gen_real(
        uplo: *const c_char,
        n: *const MKL_INT,
        a: *const Self,
        lda: *const MKL_INT,
        b: *const Self,
        ldb: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self,
        loop_: *mut MKL_INT,
        emin: *const Self,
        emax: *const Self,
        m0: *mut MKL_INT,
        e: *mut Self,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self,
        info: *mut MKL_INT,
    );

    /// Raw `feast_csr_gen_real` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the search interval, `emin < emax`).
    /// `sa`, `isa`, `jsa` and `sb`, `isb`, `jsb` each describe an `n x n` CSR matrix (1-based, as FEAST requires): `isa` / `isb` hold `n + 1` entries, `jsa` and `sa` `isa[n] - 1` entries, `jsb` and `sb` `isb[n] - 1` entries; only the triangle selected by `uplo` is read; `b` symmetric positive definite.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_scsrgv argument for argument"
    )]
    unsafe fn feast_csr_gen_real(
        uplo: *const c_char,
        n: *const MKL_INT,
        sa: *const Self,
        isa: *const MKL_INT,
        jsa: *const MKL_INT,
        sb: *const Self,
        isb: *const MKL_INT,
        jsb: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self,
        loop_: *mut MKL_INT,
        emin: *const Self,
        emax: *const Self,
        m0: *mut MKL_INT,
        e: *mut Self,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self,
        info: *mut MKL_INT,
    );
}

macro_rules! impl_feast_real {
    ($ty:ty,
        syev=$syev:ident, scsrev=$scsrev:ident,
        sbev=$sbev:ident, sbgv=$sbgv:ident, sygv=$sygv:ident, scsrgv=$scsrgv:ident
    ) => {
        impl FeastReal for $ty {
            fn zero() -> Self {
                0.0
            }
            unsafe fn feast_dense_real(
                uplo: *const c_char,
                n: *const MKL_INT,
                a: *const Self,
                lda: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self,
                loop_: *mut MKL_INT,
                emin: *const Self,
                emax: *const Self,
                m0: *mut MKL_INT,
                e: *mut Self,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$syev(
                        uplo, n, a, lda, fpm, epsout, loop_, emin, emax, m0, e, x, m, res, info,
                    )
                }
            }
            unsafe fn feast_csr_real(
                uplo: *const c_char,
                n: *const MKL_INT,
                sa: *const Self,
                isa: *const MKL_INT,
                jsa: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self,
                loop_: *mut MKL_INT,
                emin: *const Self,
                emax: *const Self,
                m0: *mut MKL_INT,
                e: *mut Self,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$scsrev(
                        uplo, n, sa, isa, jsa, fpm, epsout, loop_, emin, emax, m0, e, x, m, res,
                        info,
                    )
                }
            }
            unsafe fn feast_banded_real(
                uplo: *const c_char,
                n: *const MKL_INT,
                kla: *const MKL_INT,
                a: *const Self,
                lda: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self,
                loop_: *mut MKL_INT,
                emin: *const Self,
                emax: *const Self,
                m0: *mut MKL_INT,
                e: *mut Self,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$sbev(
                        uplo, n, kla, a, lda, fpm, epsout, loop_, emin, emax, m0, e, x, m, res,
                        info,
                    )
                }
            }
            unsafe fn feast_banded_gen_real(
                uplo: *const c_char,
                n: *const MKL_INT,
                kla: *const MKL_INT,
                a: *const Self,
                lda: *const MKL_INT,
                klb: *const MKL_INT,
                b: *const Self,
                ldb: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self,
                loop_: *mut MKL_INT,
                emin: *const Self,
                emax: *const Self,
                m0: *mut MKL_INT,
                e: *mut Self,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$sbgv(
                        uplo, n, kla, a, lda, klb, b, ldb, fpm, epsout, loop_, emin, emax, m0, e,
                        x, m, res, info,
                    )
                }
            }
            unsafe fn feast_dense_gen_real(
                uplo: *const c_char,
                n: *const MKL_INT,
                a: *const Self,
                lda: *const MKL_INT,
                b: *const Self,
                ldb: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self,
                loop_: *mut MKL_INT,
                emin: *const Self,
                emax: *const Self,
                m0: *mut MKL_INT,
                e: *mut Self,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$sygv(
                        uplo, n, a, lda, b, ldb, fpm, epsout, loop_, emin, emax, m0, e, x, m, res,
                        info,
                    )
                }
            }
            unsafe fn feast_csr_gen_real(
                uplo: *const c_char,
                n: *const MKL_INT,
                sa: *const Self,
                isa: *const MKL_INT,
                jsa: *const MKL_INT,
                sb: *const Self,
                isb: *const MKL_INT,
                jsb: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self,
                loop_: *mut MKL_INT,
                emin: *const Self,
                emax: *const Self,
                m0: *mut MKL_INT,
                e: *mut Self,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$scsrgv(
                        uplo, n, sa, isa, jsa, sb, isb, jsb, fpm, epsout, loop_, emin, emax, m0, e,
                        x, m, res, info,
                    )
                }
            }
        }
    };
}

impl_feast_real!(
    f32,
    syev = sfeast_syev,
    scsrev = sfeast_scsrev,
    sbev = sfeast_sbev,
    sbgv = sfeast_sbgv,
    sygv = sfeast_sygv,
    scsrgv = sfeast_scsrgv
);
impl_feast_real!(
    f64,
    syev = dfeast_syev,
    scsrev = dfeast_scsrev,
    sbev = dfeast_sbev,
    sbgv = dfeast_sbgv,
    sygv = dfeast_sygv,
    scsrgv = dfeast_scsrgv
);

/// Complex scalar types supported by FEAST drivers.
#[allow(
    missing_docs,
    reason = "dispatch trait: per-precision shims over the oneMKL routine of the same name; the documented surface is the free function that calls them"
)]
pub trait FeastComplex: Copy + 'static {
    /// The matching real scalar type (used for eigenvalues, residuals,
    /// and the search interval `[emin, emax]`).
    type Real: FeastReal;
    fn zero_complex() -> Self;
    /// Raw `feast_dense_complex` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the real search interval, `emin < emax`).
    /// `a` must be valid for reads of `lda * n` elements (column-major, `lda >= n`), the Hermitian matrix; at least the triangle selected by `uplo` is read.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_heev argument for argument"
    )]
    unsafe fn feast_dense_complex(
        uplo: *const c_char,
        n: *const MKL_INT,
        a: *const Self,
        lda: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self::Real,
        loop_: *mut MKL_INT,
        emin: *const Self::Real,
        emax: *const Self::Real,
        m0: *mut MKL_INT,
        e: *mut Self::Real,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self::Real,
        info: *mut MKL_INT,
    );

    /// Raw `feast_csr_complex` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the real search interval, `emin < emax`).
    /// `sa`, `isa`, `jsa` describe an `n x n` Hermitian CSR matrix (1-based): `isa` holds `n + 1` entries, `jsa` and `sa` `isa[n] - 1` entries; only the triangle selected by `uplo` is read.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_hcsrev argument for argument"
    )]
    unsafe fn feast_csr_complex(
        uplo: *const c_char,
        n: *const MKL_INT,
        sa: *const Self,
        isa: *const MKL_INT,
        jsa: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self::Real,
        loop_: *mut MKL_INT,
        emin: *const Self::Real,
        emax: *const Self::Real,
        m0: *mut MKL_INT,
        e: *mut Self::Real,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self::Real,
        info: *mut MKL_INT,
    );

    /// Raw `feast_banded_complex` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the real search interval, `emin < emax`).
    /// `a` must be valid for reads of `lda * n` elements in LAPACK band storage with `kla` (pointed to) super/sub-diagonals, `lda >= kla + 1`.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_hbev argument for argument"
    )]
    unsafe fn feast_banded_complex(
        uplo: *const c_char,
        n: *const MKL_INT,
        kla: *const MKL_INT,
        a: *const Self,
        lda: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self::Real,
        loop_: *mut MKL_INT,
        emin: *const Self::Real,
        emax: *const Self::Real,
        m0: *mut MKL_INT,
        e: *mut Self::Real,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self::Real,
        info: *mut MKL_INT,
    );

    /// Raw `feast_banded_gen_complex` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the search interval, `emin < emax`).
    /// `a` and `b` must be valid for reads of `lda * n` and `ldb * n` elements in LAPACK band storage with `kla` / `klb` (pointed to) super/sub-diagonals, `lda >= kla + 1`, `ldb >= klb + 1`; `b` positive definite.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// Extents are unverified (from MKL documentation; no guard-page probe).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_hbgv argument for argument"
    )]
    unsafe fn feast_banded_gen_complex(
        uplo: *const c_char,
        n: *const MKL_INT,
        kla: *const MKL_INT,
        a: *const Self,
        lda: *const MKL_INT,
        klb: *const MKL_INT,
        b: *const Self,
        ldb: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self::Real,
        loop_: *mut MKL_INT,
        emin: *const Self::Real,
        emax: *const Self::Real,
        m0: *mut MKL_INT,
        e: *mut Self::Real,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self::Real,
        info: *mut MKL_INT,
    );

    /// Raw `feast_dense_gen_complex` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the real search interval, `emin < emax`).
    /// `a` and `b` must be valid for reads of `lda * n` and `ldb * n` elements (column-major, `lda`, `ldb >= n`), `b` Hermitian positive definite; only the triangle selected by `uplo` is read.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_hegv argument for argument"
    )]
    unsafe fn feast_dense_gen_complex(
        uplo: *const c_char,
        n: *const MKL_INT,
        a: *const Self,
        lda: *const MKL_INT,
        b: *const Self,
        ldb: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self::Real,
        loop_: *mut MKL_INT,
        emin: *const Self::Real,
        emax: *const Self::Real,
        m0: *mut MKL_INT,
        e: *mut Self::Real,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self::Real,
        info: *mut MKL_INT,
    );

    /// Raw `feast_csr_gen_complex` call.
    ///
    /// # Safety
    ///
    /// `uplo` points to one `c_char` (`U`, `L` or `F`); `n` to one `MKL_INT` (matrix order, >= 1). `fpm` must point to the 128-entry FEAST parameter array (initialised with `feastinit`, entries editable as documented; **verified**: `feastinit` overwrote exactly entries 0..=127 of a 512-entry sentinel buffer and nothing beyond, oneMKL 2026.2, Linux x86_64) and is read and written. `epsout`, `loop_` and `m` each point to one writable scalar; `emin` and `emax` to one readable `Real` each (the real search interval, `emin < emax`).
    /// `sa`, `isa`, `jsa` and `sb`, `isb`, `jsb` each describe an `n x n` Hermitian CSR matrix (1-based): `isa` / `isb` hold `n + 1` entries, `jsa` and `sa` `isa[n] - 1` entries, `jsb` and `sb` `isb[n] - 1` entries; only the triangle selected by `uplo` is read; `b` Hermitian positive definite.
    /// `m0` points to one `MKL_INT` (the initial subspace size, `1 <= m0 <= n`). `e` must be valid for writes of `m0` `Real` values; `x` for reads (initial guess when `fpm[4] == 1`) and writes of `n * m0` elements (column-major, leading dimension `n`); `res` for writes of `m0` `Real` values; `info` for one `MKL_INT`. None of the output buffers may overlap each other or the inputs.
    /// On return `*info` holds the FEAST status (0 success; non-zero warnings/errors) and `*m` the number of eigenvalues found; only the first `*m` entries of `e`, `res` and the first `*m` columns of `x` are meaningful. The MKL library must be linked and usable.
    /// Extents not listed as verified in this block are unverified (from MKL documentation).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_hcsrgv argument for argument"
    )]
    unsafe fn feast_csr_gen_complex(
        uplo: *const c_char,
        n: *const MKL_INT,
        sa: *const Self,
        isa: *const MKL_INT,
        jsa: *const MKL_INT,
        sb: *const Self,
        isb: *const MKL_INT,
        jsb: *const MKL_INT,
        fpm: *mut MKL_INT,
        epsout: *mut Self::Real,
        loop_: *mut MKL_INT,
        emin: *const Self::Real,
        emax: *const Self::Real,
        m0: *mut MKL_INT,
        e: *mut Self::Real,
        x: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self::Real,
        info: *mut MKL_INT,
    );
}

macro_rules! impl_feast_complex {
    ($ty:ty, $real:ty,
        heev=$heev:ident, hcsrev=$hcsrev:ident,
        hbev=$hbev:ident, hbgv=$hbgv:ident, hegv=$hegv:ident, hcsrgv=$hcsrgv:ident
    ) => {
        impl FeastComplex for $ty {
            type Real = $real;
            fn zero_complex() -> Self {
                <$ty>::new(0.0, 0.0)
            }
            unsafe fn feast_dense_complex(
                uplo: *const c_char,
                n: *const MKL_INT,
                a: *const Self,
                lda: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self::Real,
                loop_: *mut MKL_INT,
                emin: *const Self::Real,
                emax: *const Self::Real,
                m0: *mut MKL_INT,
                e: *mut Self::Real,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self::Real,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$heev(
                        uplo,
                        n,
                        a.cast(),
                        lda,
                        fpm,
                        epsout,
                        loop_,
                        emin,
                        emax,
                        m0,
                        e,
                        x.cast(),
                        m,
                        res,
                        info,
                    )
                }
            }
            unsafe fn feast_csr_complex(
                uplo: *const c_char,
                n: *const MKL_INT,
                sa: *const Self,
                isa: *const MKL_INT,
                jsa: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self::Real,
                loop_: *mut MKL_INT,
                emin: *const Self::Real,
                emax: *const Self::Real,
                m0: *mut MKL_INT,
                e: *mut Self::Real,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self::Real,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$hcsrev(
                        uplo,
                        n,
                        sa.cast(),
                        isa,
                        jsa,
                        fpm,
                        epsout,
                        loop_,
                        emin,
                        emax,
                        m0,
                        e,
                        x.cast(),
                        m,
                        res,
                        info,
                    )
                }
            }
            unsafe fn feast_banded_complex(
                uplo: *const c_char,
                n: *const MKL_INT,
                kla: *const MKL_INT,
                a: *const Self,
                lda: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self::Real,
                loop_: *mut MKL_INT,
                emin: *const Self::Real,
                emax: *const Self::Real,
                m0: *mut MKL_INT,
                e: *mut Self::Real,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self::Real,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$hbev(
                        uplo,
                        n,
                        kla,
                        a.cast(),
                        lda,
                        fpm,
                        epsout,
                        loop_,
                        emin,
                        emax,
                        m0,
                        e,
                        x.cast(),
                        m,
                        res,
                        info,
                    )
                }
            }
            unsafe fn feast_banded_gen_complex(
                uplo: *const c_char,
                n: *const MKL_INT,
                kla: *const MKL_INT,
                a: *const Self,
                lda: *const MKL_INT,
                klb: *const MKL_INT,
                b: *const Self,
                ldb: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self::Real,
                loop_: *mut MKL_INT,
                emin: *const Self::Real,
                emax: *const Self::Real,
                m0: *mut MKL_INT,
                e: *mut Self::Real,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self::Real,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$hbgv(
                        uplo,
                        n,
                        kla,
                        a.cast(),
                        lda,
                        klb,
                        b.cast(),
                        ldb,
                        fpm,
                        epsout,
                        loop_,
                        emin,
                        emax,
                        m0,
                        e,
                        x.cast(),
                        m,
                        res,
                        info,
                    )
                }
            }
            unsafe fn feast_dense_gen_complex(
                uplo: *const c_char,
                n: *const MKL_INT,
                a: *const Self,
                lda: *const MKL_INT,
                b: *const Self,
                ldb: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self::Real,
                loop_: *mut MKL_INT,
                emin: *const Self::Real,
                emax: *const Self::Real,
                m0: *mut MKL_INT,
                e: *mut Self::Real,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self::Real,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$hegv(
                        uplo,
                        n,
                        a.cast(),
                        lda,
                        b.cast(),
                        ldb,
                        fpm,
                        epsout,
                        loop_,
                        emin,
                        emax,
                        m0,
                        e,
                        x.cast(),
                        m,
                        res,
                        info,
                    )
                }
            }
            unsafe fn feast_csr_gen_complex(
                uplo: *const c_char,
                n: *const MKL_INT,
                sa: *const Self,
                isa: *const MKL_INT,
                jsa: *const MKL_INT,
                sb: *const Self,
                isb: *const MKL_INT,
                jsb: *const MKL_INT,
                fpm: *mut MKL_INT,
                epsout: *mut Self::Real,
                loop_: *mut MKL_INT,
                emin: *const Self::Real,
                emax: *const Self::Real,
                m0: *mut MKL_INT,
                e: *mut Self::Real,
                x: *mut Self,
                m: *mut MKL_INT,
                res: *mut Self::Real,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$hcsrgv(
                        uplo,
                        n,
                        sa.cast(),
                        isa,
                        jsa,
                        sb.cast(),
                        isb,
                        jsb,
                        fpm,
                        epsout,
                        loop_,
                        emin,
                        emax,
                        m0,
                        e,
                        x.cast(),
                        m,
                        res,
                        info,
                    )
                }
            }
        }
    };
}

impl_feast_complex!(
    Complex32,
    f32,
    heev = cfeast_heev,
    hcsrev = cfeast_hcsrev,
    hbev = cfeast_hbev,
    hbgv = cfeast_hbgv,
    hegv = cfeast_hegv,
    hcsrgv = cfeast_hcsrgv
);
impl_feast_complex!(
    Complex64,
    f64,
    heev = zfeast_heev,
    hcsrev = zfeast_hcsrev,
    hbev = zfeast_hbev,
    hbgv = zfeast_hbgv,
    hegv = zfeast_hegv,
    hcsrgv = zfeast_hcsrgv
);

/// FEAST requires `n >= 1` and `1 <= m0 <= n`; the eigenvector and
/// eigenvalue buffers are sized from these.
fn check_feast_dims(n: usize, m0: usize) -> Result<()> {
    if n == 0 || m0 == 0 || m0 > n {
        return Err(Error::InvalidArgument(
            "FEAST requires n >= 1 and 1 <= m0_estimate <= n",
        ));
    }
    Ok(())
}

/// One 1-based CSR matrix as the generalized drivers take it: the row
/// pointer, the column indices and the length of the value array.
type CsrShape<'a> = (&'a [MKL_INT], &'a [MKL_INT], usize);

/// The checks of the generalized CSR drivers: `A` and `B` are each an
/// `n x n` 1-based CSR matrix whose value and index arrays agree in
/// length, and the subspace fits the order.
fn check_gen_csr(n: usize, a: CsrShape<'_>, b: CsrShape<'_>, m0: usize) -> Result<()> {
    for (ptr, idx, values) in [a, b] {
        if ptr.len() != n + 1 {
            return Err(Error::InvalidArgument("isa and isb must have length n + 1"));
        }
        if idx.len() != values {
            return Err(Error::InvalidArgument(
                "jsa / sa and jsb / sb must have the same length",
            ));
        }
    }
    check_feast_dims(n, m0)?;
    crate::util::validate_compressed(a.0, a.1, 1, n, n)?;
    crate::util::validate_compressed(b.0, b.1, 1, n, n)?;
    Ok(())
}

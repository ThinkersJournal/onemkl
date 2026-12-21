// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse-communication interface of the Extended Eigensolver
//! (`?feast_srci` for real symmetric, `?feast_hrci` for complex Hermitian
//! problems).
//!
//! The solver never sees the matrices. Each call to
//! [`FeastRciSession::step`] returns the next operation it needs, you perform
//! it on your own data structures, and you call `step` again, until
//! [`FeastRciAction::Done`]. The problem is `A x = lambda B x`; for the
//! standard problem `B` is the identity (the solver may still ask for
//! `B * Q`, which you then answer with a copy).
//!
//! The protocol follows the oneMKL 2026.2 Developer Reference
//! ("Extended Eigensolver RCI Interface Description"): at each contour
//! point `ze` you factorize `ze*B - A` ([`Factorize`](FeastRciAction::Factorize)),
//! solve with it ([`Solve`](FeastRciAction::Solve)), and multiply `A` or `B`
//! by columns of the current subspace. Complex Hermitian problems may also
//! ask for the conjugate-transpose factorization and solve.

use num_complex::{Complex, Complex32, Complex64};
use onemkl_sys::{self as sys, MKL_INT};

use super::check_feast_dims;
use crate::error::{Error, Result};
use crate::util::status_i32;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for num_complex::Complex32 {}
    impl Sealed for num_complex::Complex64 {}
}

/// Scalar types of the RCI solver: `f32` / `f64` (real symmetric,
/// `?feast_srci`) and `Complex32` / `Complex64` (complex Hermitian,
/// `?feast_hrci`). Sealed.
#[allow(
    missing_docs,
    reason = "sealed dispatch trait: per-precision shims over ?feast_srci / ?feast_hrci; the documented surface is FeastRciSession"
)]
pub trait FeastRciScalar: sealed::Sealed + Copy + 'static {
    /// Real type of eigenvalues, residuals and the interval.
    type Real: Copy + PartialOrd + 'static;
    /// Whether the problem is complex Hermitian (adjoint jobs 20 / 21 can occur).
    const HERMITIAN: bool;
    fn zero() -> Self;
    fn real_zero() -> Self::Real;
    fn czero() -> Complex<Self::Real>;

    /// Raw RCI call.
    ///
    /// # Safety
    ///
    /// `work`, `q` (and for the real case `aq`, `sq`) point to `n * m0`, `n * m0`, `m0 * m0`
    /// elements; `workc` to `n * m0` complex elements; `lambda` and `res` to `m0` reals;
    /// `fpm` to the 128-entry parameter array; every other pointer to one valid scalar.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature ?feast_srci / ?feast_hrci argument for argument"
    )]
    unsafe fn call(
        ijob: *mut MKL_INT,
        n: *const MKL_INT,
        ze: *mut Complex<Self::Real>,
        work: *mut Self,
        workc: *mut Complex<Self::Real>,
        aq: *mut Self,
        sq: *mut Self,
        fpm: *mut MKL_INT,
        epsout: *mut Self::Real,
        loop_: *mut MKL_INT,
        emin: *const Self::Real,
        emax: *const Self::Real,
        m0: *mut MKL_INT,
        lambda: *mut Self::Real,
        q: *mut Self,
        m: *mut MKL_INT,
        res: *mut Self::Real,
        info: *mut MKL_INT,
    );
}

macro_rules! impl_rci {
    ($ty:ty, $real:ty, $herm:expr, $zero:expr, $func:ident) => {
        impl FeastRciScalar for $ty {
            type Real = $real;
            const HERMITIAN: bool = $herm;
            fn zero() -> Self {
                $zero
            }
            fn real_zero() -> $real {
                0.0
            }
            fn czero() -> Complex<$real> {
                Complex::new(0.0, 0.0)
            }
            unsafe fn call(
                ijob: *mut MKL_INT,
                n: *const MKL_INT,
                ze: *mut Complex<$real>,
                work: *mut Self,
                workc: *mut Complex<$real>,
                aq: *mut Self,
                sq: *mut Self,
                fpm: *mut MKL_INT,
                epsout: *mut $real,
                loop_: *mut MKL_INT,
                emin: *const $real,
                emax: *const $real,
                m0: *mut MKL_INT,
                lambda: *mut $real,
                q: *mut Self,
                m: *mut MKL_INT,
                res: *mut $real,
                info: *mut MKL_INT,
            ) {
                unsafe {
                    sys::$func(
                        ijob,
                        n,
                        ze.cast(),
                        work.cast(),
                        workc.cast(),
                        aq.cast(),
                        sq.cast(),
                        fpm,
                        epsout,
                        loop_,
                        emin,
                        emax,
                        m0,
                        lambda,
                        q.cast(),
                        m,
                        res,
                        info,
                    )
                }
            }
        }
    };
}

impl_rci!(f32, f32, false, 0.0, sfeast_srci);
impl_rci!(f64, f64, false, 0.0, dfeast_srci);
impl_rci!(Complex32, f32, true, Complex32::new(0.0, 0.0), cfeast_hrci);
impl_rci!(Complex64, f64, true, Complex64::new(0.0, 0.0), zfeast_hrci);

/// What the solver needs next. Perform it, then call
/// [`FeastRciSession::step`] again.
pub enum FeastRciAction<'a, T: FeastRciScalar> {
    /// The iteration has ended. Call [`FeastRciSession::finish`]: a non-zero
    /// `info` (for example `3`, subspace too small) is reported there.
    Done,
    /// `ijob = 10`: factorize `ze * B - A` for this contour point.
    Factorize {
        /// Contour point.
        ze: Complex<T::Real>,
    },
    /// `ijob = 11`: solve `(ze * B - A) Y = rhs` for `columns` right-hand
    /// sides (`rhs` is column-major, `n` rows) and overwrite `rhs` with `Y`.
    Solve {
        /// Contour point (the one given to the last `Factorize`).
        ze: Complex<T::Real>,
        /// `n * columns` complex right-hand sides, overwritten with the solution.
        rhs: &'a mut [Complex<T::Real>],
        /// Number of columns in `rhs`.
        columns: usize,
    },
    /// `ijob = 20` (complex Hermitian only): factorize `(ze * B - A)^H`.
    /// May be answered by doing nothing if the `Factorize` factorization can
    /// solve the adjoint system (see `SolveAdjoint`).
    FactorizeAdjoint {
        /// Contour point.
        ze: Complex<T::Real>,
    },
    /// `ijob = 21` (complex Hermitian only): solve `(ze * B - A)^H Y = rhs`.
    SolveAdjoint {
        /// Contour point.
        ze: Complex<T::Real>,
        /// `n * columns` complex right-hand sides, overwritten with the solution.
        rhs: &'a mut [Complex<T::Real>],
        /// Number of columns in `rhs`.
        columns: usize,
    },
    /// `ijob = 30`: `dst <- A * src` for `columns` columns (column-major, `n` rows).
    MultiplyA {
        /// Subspace columns to multiply.
        src: &'a [T],
        /// Receives `A * src`.
        dst: &'a mut [T],
        /// Number of columns.
        columns: usize,
    },
    /// `ijob = 40`: `dst <- B * src` for `columns` columns (column-major, `n` rows).
    MultiplyB {
        /// Subspace columns to multiply.
        src: &'a [T],
        /// Receives `B * src`.
        dst: &'a mut [T],
        /// Number of columns.
        columns: usize,
    },
}

/// A FEAST reverse-communication session: owns the solver's workspace and
/// the search interval; you supply the linear algebra through
/// [`step`](Self::step).
pub struct FeastRciSession<T: FeastRciScalar> {
    n: usize,
    m0: usize,
    ijob: MKL_INT,
    ze: Complex<T::Real>,
    work: Vec<T>,
    workc: Vec<Complex<T::Real>>,
    aq: Vec<T>,
    sq: Vec<T>,
    fpm: [MKL_INT; 128],
    epsout: T::Real,
    loop_count: MKL_INT,
    emin: T::Real,
    emax: T::Real,
    m0_inout: MKL_INT,
    lambda: Vec<T::Real>,
    q: Vec<T>,
    m_actual: MKL_INT,
    res: Vec<T::Real>,
    info: MKL_INT,
}

impl<T: FeastRciScalar> FeastRciSession<T> {
    /// Starts a session for an `n x n` problem searching `[emin, emax]` with
    /// an initial subspace of `m0_estimate` columns (`1 <= m0_estimate <= n`;
    /// at least the number of eigenvalues in the interval).
    pub fn new(n: usize, emin: T::Real, emax: T::Real, m0_estimate: usize) -> Result<Self> {
        check_feast_dims(n, m0_estimate)?;
        if emin.partial_cmp(&emax) != Some(core::cmp::Ordering::Less) {
            return Err(Error::InvalidArgument("FEAST requires emin < emax"));
        }
        let _: MKL_INT = n.try_into().map_err(|_| Error::DimensionOverflow)?;
        let m0_i: MKL_INT = m0_estimate
            .try_into()
            .map_err(|_| Error::DimensionOverflow)?;
        let nm = n.checked_mul(m0_estimate).ok_or(Error::DimensionOverflow)?;
        let mm = m0_estimate * m0_estimate;
        let mut fpm: [MKL_INT; 128] = [0; 128];
        unsafe { sys::feastinit(fpm.as_mut_ptr()) };
        Ok(Self {
            n,
            m0: m0_estimate,
            ijob: -1,
            ze: T::czero(),
            work: vec![T::zero(); nm],
            workc: vec![T::czero(); nm],
            aq: vec![T::zero(); mm],
            sq: vec![T::zero(); mm],
            fpm,
            epsout: T::real_zero(),
            loop_count: 0,
            emin,
            emax,
            m0_inout: m0_i,
            lambda: vec![T::real_zero(); m0_estimate],
            q: vec![T::zero(); nm],
            m_actual: 0,
            res: vec![T::real_zero(); m0_estimate],
            info: 0,
        })
    }

    /// The 128-entry FEAST parameter array (`fpm`), for tuning before the
    /// first [`step`](Self::step) (contour points, tolerance, ...). Entries
    /// 23 and 24 (0-based) are written by the solver while it runs.
    pub fn fpm_mut(&mut self) -> &mut [MKL_INT; 128] {
        &mut self.fpm
    }

    /// Advances the solver and returns the next operation it needs.
    ///
    /// The borrowed buffers belong to the session: finish the operation
    /// before calling `step` again.
    pub fn step(&mut self) -> Result<FeastRciAction<'_, T>> {
        let n_i = self.n as MKL_INT;
        // ijob = -2 (observed, undocumented, with info = 0) is an internal
        // re-entry state: call again without user work, as the loop
        // `while ijob != 0` in Intel's pseudocode does.
        let mut reentries = 0;
        loop {
            unsafe {
                T::call(
                    &mut self.ijob,
                    &n_i,
                    &mut self.ze,
                    self.work.as_mut_ptr(),
                    self.workc.as_mut_ptr(),
                    self.aq.as_mut_ptr(),
                    self.sq.as_mut_ptr(),
                    self.fpm.as_mut_ptr(),
                    &mut self.epsout,
                    &mut self.loop_count,
                    &self.emin,
                    &self.emax,
                    &mut self.m0_inout,
                    self.lambda.as_mut_ptr(),
                    self.q.as_mut_ptr(),
                    &mut self.m_actual,
                    self.res.as_mut_ptr(),
                    &mut self.info,
                );
            }
            if self.ijob == -2 && self.info == 0 && reentries < 8 {
                reentries += 1;
                continue;
            }
            break;
        }
        let n = self.n;
        let ze = self.ze;
        // fpm(24), fpm(25) (1-based): first column and column count.
        let first = usize::try_from(self.fpm[23]).unwrap_or(0).saturating_sub(1);
        let cols = usize::try_from(self.fpm[24]).unwrap_or(0);
        let range = |first: usize, cols: usize, m0: usize| -> Result<(usize, usize)> {
            if cols == 0 || first + cols > m0 {
                return Err(Error::InvalidArgument(
                    "FEAST RCI reported a column range outside the subspace",
                ));
            }
            Ok((n * first, n * (first + cols)))
        };
        match self.ijob {
            0 => Ok(FeastRciAction::Done),
            10 => Ok(FeastRciAction::Factorize { ze }),
            11 => {
                let columns = if (1..=self.m0).contains(&cols) {
                    cols
                } else {
                    self.m0
                };
                Ok(FeastRciAction::Solve {
                    ze,
                    rhs: &mut self.workc[..n * columns],
                    columns,
                })
            }
            20 if T::HERMITIAN => Ok(FeastRciAction::FactorizeAdjoint { ze }),
            21 if T::HERMITIAN => {
                let columns = if (1..=self.m0).contains(&cols) {
                    cols
                } else {
                    self.m0
                };
                Ok(FeastRciAction::SolveAdjoint {
                    ze,
                    rhs: &mut self.workc[..n * columns],
                    columns,
                })
            }
            30 => {
                let (a, b) = range(first, cols, self.m0)?;
                Ok(FeastRciAction::MultiplyA {
                    src: &self.q[a..b],
                    dst: &mut self.work[a..b],
                    columns: cols,
                })
            }
            40 => {
                let (a, b) = range(first, cols, self.m0)?;
                Ok(FeastRciAction::MultiplyB {
                    src: &self.q[a..b],
                    dst: &mut self.work[a..b],
                    columns: cols,
                })
            }
            _ => Err(Error::LapackComputationFailure {
                info: status_i32(self.info),
            }),
        }
    }

    /// Ends the session after [`FeastRciAction::Done`] and returns the
    /// eigenpairs found in `[emin, emax]`.
    pub fn finish(self) -> Result<super::FeastResult<T, T::Real>> {
        if self.ijob != 0 {
            return Err(Error::InvalidArgument(
                "finish called before the solver reported Done",
            ));
        }
        if !(0..=1).contains(&self.info) {
            return Err(Error::LapackComputationFailure {
                info: status_i32(self.info),
            });
        }
        let m = self.m_actual.max(0) as usize;
        let mut eigenvalues = self.lambda;
        let mut residuals = self.res;
        let mut eigenvectors = self.q;
        eigenvalues.truncate(m);
        residuals.truncate(m);
        eigenvectors.truncate(self.n * m);
        Ok(super::FeastResult {
            eigenvalues,
            eigenvectors,
            m,
            epsout: self.epsout,
            loop_count: self.loop_count,
            residuals,
        })
    }
}

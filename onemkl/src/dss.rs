// SPDX-License-Identifier: MIT OR Apache-2.0
//! Direct Sparse Solver (DSS) — alternative interface to oneMKL PARDISO
//! with a slightly more verbose but cleaner API.
//!
//! The flow is:
//!
//! 1. [`Dss::new`] creates a handle.
//! 2. [`Dss::define_structure`] supplies the matrix sparsity pattern.
//! 3. [`Dss::reorder`] permutes for fill reduction.
//! 4. [`Dss::factor_real`] / [`factor_complex`](Dss::factor_complex)
//!    performs numerical factorization.
//! 5. [`Dss::solve_real`] / [`solve_complex`](Dss::solve_complex)
//!    solves with one or more right-hand sides.
//!
//! Drop frees the handle.

use core::marker::PhantomData;
use core::ptr;
use std::ffi::CString;

use num_complex::{Complex32, Complex64};
use onemkl_sys::{self as sys, MKL_INT};

use crate::error::{Error, Result};
use crate::util::status_i32;

/// Symmetry pattern of a sparse matrix passed to DSS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Symmetry {
    /// `MKL_DSS_NON_SYMMETRIC` — general structure.
    NonSymmetric,
    /// `MKL_DSS_SYMMETRIC` — values and structure are symmetric.
    Symmetric,
    /// `MKL_DSS_SYMMETRIC_STRUCTURE` — values may differ but pattern matches.
    SymmetricStructure,
    /// Complex variant of `NonSymmetric`.
    NonSymmetricComplex,
    /// Complex variant of `Symmetric`.
    SymmetricComplex,
    /// Complex variant of `SymmetricStructure`.
    SymmetricStructureComplex,
}

impl Symmetry {
    #[inline]
    fn as_opt(self) -> MKL_INT {
        let v = match self {
            Self::NonSymmetric => sys::MKL_DSS_NON_SYMMETRIC,
            Self::Symmetric => sys::MKL_DSS_SYMMETRIC,
            Self::SymmetricStructure => sys::MKL_DSS_SYMMETRIC_STRUCTURE,
            Self::NonSymmetricComplex => sys::MKL_DSS_NON_SYMMETRIC_COMPLEX,
            Self::SymmetricComplex => sys::MKL_DSS_SYMMETRIC_COMPLEX,
            Self::SymmetricStructureComplex => sys::MKL_DSS_SYMMETRIC_STRUCTURE_COMPLEX,
        };
        v as MKL_INT
    }
}

/// Definiteness option passed to [`Dss::factor_real`] /
/// [`factor_complex`](Dss::factor_complex).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Definite {
    /// `MKL_DSS_POSITIVE_DEFINITE`.
    PositiveDefinite,
    /// `MKL_DSS_INDEFINITE` (default for symmetric/non-symmetric real).
    Indefinite,
    /// `MKL_DSS_HERMITIAN_POSITIVE_DEFINITE`.
    HermitianPositiveDefinite,
    /// `MKL_DSS_HERMITIAN_INDEFINITE`.
    HermitianIndefinite,
}

impl Definite {
    #[inline]
    fn as_opt(self) -> MKL_INT {
        let v = match self {
            Self::PositiveDefinite => sys::MKL_DSS_POSITIVE_DEFINITE,
            Self::Indefinite => sys::MKL_DSS_INDEFINITE,
            Self::HermitianPositiveDefinite => sys::MKL_DSS_HERMITIAN_POSITIVE_DEFINITE,
            Self::HermitianIndefinite => sys::MKL_DSS_HERMITIAN_INDEFINITE,
        };
        v as MKL_INT
    }
}

/// Fill-reducing ordering used by [`Dss::reorder_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Ordering {
    /// MKL's default minimum-degree ordering (`MKL_DSS_AUTO_ORDER`).
    #[default]
    Auto,
    /// `MKL_DSS_OPTION1_ORDER`.
    Option1,
    /// METIS nested dissection (`MKL_DSS_METIS_ORDER`).
    Metis,
    /// Parallel METIS (`MKL_DSS_METIS_OPENMP_ORDER`).
    MetisOpenMp,
}

impl Ordering {
    fn as_opt(self) -> MKL_INT {
        (match self {
            Self::Auto => sys::MKL_DSS_AUTO_ORDER,
            Self::Option1 => sys::MKL_DSS_OPTION1_ORDER,
            Self::Metis => sys::MKL_DSS_METIS_ORDER,
            Self::MetisOpenMp => sys::MKL_DSS_METIS_OPENMP_ORDER,
        }) as MKL_INT
    }
}

/// Options for [`Dss::solve_real_with`] / [`Dss::solve_complex_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SolveOptions {
    /// `Some(true)` forces iterative refinement on, `Some(false)` off,
    /// `None` leaves MKL's default.
    pub refinement: Option<bool>,
    /// Solve `Aᵀ X = B` instead of `A X = B` (`MKL_DSS_TRANSPOSE_SOLVE`).
    pub transpose: bool,
}

impl SolveOptions {
    fn as_opt(self) -> MKL_INT {
        let mut o = sys::MKL_DSS_DEFAULTS;
        match self.refinement {
            Some(true) => o |= sys::MKL_DSS_REFINEMENT_ON,
            Some(false) => o |= sys::MKL_DSS_REFINEMENT_OFF,
            None => {}
        }
        if self.transpose {
            o |= sys::MKL_DSS_TRANSPOSE_SOLVE;
        }
        o as MKL_INT
    }
}

/// One stage of a factored solve, for [`Dss::solve_real_step`] and
/// [`Dss::solve_complex_step`].
///
/// Running `Forward`, `Diagonal` and `Backward` in that order, each one
/// taking the previous output as its right-hand side, matched the full solve
/// of `A X = B` on the small matrices in `tests/dss.rs` (oneMKL 2026.2).
/// What one stage returns on its own depends on the factorization oneMKL
/// chose; see the oneMKL DSS reference.
///
/// The steps can be less accurate than [`Dss::solve_real`]: for a symmetric
/// indefinite matrix with a zero diagonal (3x3) the composed result was off
/// by about `1.2e-7` while the full solve was accurate to rounding. Check the
/// residual if the matrix may need pivoting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolveStep {
    /// `MKL_DSS_FORWARD_SOLVE`.
    Forward,
    /// `MKL_DSS_DIAGONAL_SOLVE`.
    Diagonal,
    /// `MKL_DSS_BACKWARD_SOLVE`.
    Backward,
}

impl SolveStep {
    fn as_opt(self) -> MKL_INT {
        (match self {
            Self::Forward => sys::MKL_DSS_FORWARD_SOLVE,
            Self::Diagonal => sys::MKL_DSS_DIAGONAL_SOLVE,
            Self::Backward => sys::MKL_DSS_BACKWARD_SOLVE,
        }) as MKL_INT
    }
}

/// Index base for input CSR arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IndexBase {
    /// Zero-based (set internally via `MKL_DSS_ZERO_BASED_INDEXING`).
    Zero,
    /// One-based (DSS default).
    #[default]
    One,
}

/// Owned DSS solver handle.
pub struct Dss<T> {
    handle: sys::_MKL_DSS_HANDLE_t,
    // DSS may keep the pointers it is given across later phases, so the
    // structure and values it reads are copied into buffers owned by this
    // handle (heap addresses are stable when the `Dss` moves).
    row_ptr: Vec<MKL_INT>,
    col_idx: Vec<MKL_INT>,
    vals_real: Vec<f64>,
    vals_cplx: Vec<Complex64>,
    n: usize,
    nnz: usize,
    complex: bool,
    defined: bool,
    _marker: PhantomData<T>,
}

unsafe impl<T> Send for Dss<T> {}

impl<T> Dss<T> {
    /// Create a fresh DSS handle.
    pub fn new() -> Result<Self> {
        let mut handle: sys::_MKL_DSS_HANDLE_t = ptr::null_mut();
        let opt: MKL_INT = sys::MKL_DSS_DEFAULTS as MKL_INT;
        let status = unsafe { sys::dss_create_(&mut handle, &opt) };
        check_dss(status)?;
        Ok(Self {
            handle,
            row_ptr: Vec::new(),
            col_idx: Vec::new(),
            vals_real: Vec::new(),
            vals_cplx: Vec::new(),
            n: 0,
            nnz: 0,
            complex: false,
            defined: false,
            _marker: PhantomData,
        })
    }

    /// Provide the matrix sparsity pattern. `row_ptr` is the CSR row
    /// pointer; `col_idx` is the column indices.
    pub fn define_structure(
        &mut self,
        symmetry: Symmetry,
        rows: usize,
        cols: usize,
        row_ptr: &[MKL_INT],
        col_idx: &[MKL_INT],
        indexing: IndexBase,
    ) -> Result<()> {
        let mut opt: MKL_INT = symmetry.as_opt();
        if matches!(indexing, IndexBase::Zero) {
            opt |= sys::MKL_DSS_ZERO_BASED_INDEXING as MKL_INT;
        }
        if rows != cols {
            return Err(Error::InvalidArgument("DSS requires a square matrix"));
        }
        let base: MKL_INT = if matches!(indexing, IndexBase::Zero) {
            0
        } else {
            1
        };
        let nnz_us = crate::util::validate_compressed(row_ptr, col_idx, base, rows, cols)?;
        let nnz: MKL_INT = nnz_us.try_into().map_err(|_| Error::DimensionOverflow)?;
        let nrows: MKL_INT = rows.try_into().map_err(|_| Error::DimensionOverflow)?;
        let ncols: MKL_INT = cols.try_into().map_err(|_| Error::DimensionOverflow)?;
        self.row_ptr = row_ptr.to_vec();
        self.col_idx = col_idx[..nnz_us].to_vec();
        let status = unsafe {
            sys::dss_define_structure_(
                &mut self.handle,
                &opt,
                self.row_ptr.as_ptr(),
                &nrows,
                &ncols,
                self.col_idx.as_ptr(),
                &nnz,
            )
        };
        check_dss(status)?;
        self.n = rows;
        self.nnz = nnz_us;
        self.complex = matches!(
            symmetry,
            Symmetry::NonSymmetricComplex
                | Symmetry::SymmetricComplex
                | Symmetry::SymmetricStructureComplex
        );
        self.defined = true;
        Ok(())
    }

    /// `values` must hold the `nnz` entries of the defined structure and
    /// the matrix kind must match the element type.
    fn check_factor(&self, len: usize, want_complex: bool) -> Result<()> {
        if !self.defined {
            return Err(Error::InvalidArgument(
                "define_structure must be called before factoring",
            ));
        }
        if self.complex != want_complex {
            return Err(Error::InvalidArgument(
                "the Symmetry given to define_structure does not match the element type",
            ));
        }
        if len < self.nnz {
            return Err(Error::InvalidArgument(
                "values must hold one entry per stored matrix element",
            ));
        }
        Ok(())
    }

    /// `b` and `x` must hold `n * nrhs` entries (`nrhs` ≥ 0).
    fn check_solve(&self, b_len: usize, x_len: usize, nrhs: MKL_INT) -> Result<()> {
        if !self.defined {
            return Err(Error::InvalidArgument(
                "define_structure must be called before solving",
            ));
        }
        let nrhs: usize = nrhs
            .try_into()
            .map_err(|_| Error::InvalidArgument("nrhs must be non-negative"))?;
        let need = self.n.checked_mul(nrhs).ok_or(Error::DimensionOverflow)?;
        if b_len < need || x_len < need {
            return Err(Error::InvalidArgument(
                "b and x must each hold n * nrhs entries",
            ));
        }
        Ok(())
    }

    /// Reorder the matrix for fill-in reduction.
    pub fn reorder(&mut self) -> Result<()> {
        let opt: MKL_INT = sys::MKL_DSS_DEFAULTS as MKL_INT;
        let perm: [MKL_INT; 0] = [];
        let status = unsafe { sys::dss_reorder_(&mut self.handle, &opt, perm.as_ptr()) };
        check_dss(status)
    }

    /// Reorder with a chosen fill-reducing [`Ordering`].
    pub fn reorder_with(&mut self, ordering: Ordering) -> Result<()> {
        let opt = ordering.as_opt();
        let perm: [MKL_INT; 0] = [];
        let status = unsafe { sys::dss_reorder_(&mut self.handle, &opt, perm.as_ptr()) };
        check_dss(status)
    }

    /// Reorder with a caller-supplied permutation (`MKL_DSS_MY_ORDER`).
    ///
    /// `perm` must hold `n` entries and is passed to MKL unchanged (use the
    /// same index base as given to [`define_structure`](Self::define_structure)).
    pub fn reorder_with_permutation(&mut self, perm: &[MKL_INT]) -> Result<()> {
        if perm.len() != self.n {
            return Err(Error::InvalidArgument("perm must hold n entries"));
        }
        let opt = sys::MKL_DSS_MY_ORDER as MKL_INT;
        let status = unsafe { sys::dss_reorder_(&mut self.handle, &opt, perm.as_ptr()) };
        check_dss(status)
    }

    /// Time spent in the reorder phase, in seconds.
    pub fn reorder_time(&mut self) -> Result<f64> {
        Ok(self.read_statistics("ReorderTime", 1)?[0])
    }

    /// Time spent in the factor phase, in seconds.
    pub fn factor_time(&mut self) -> Result<f64> {
        Ok(self.read_statistics("FactorTime", 1)?[0])
    }

    /// Time spent in the solve phase, in seconds.
    pub fn solve_time(&mut self) -> Result<f64> {
        Ok(self.read_statistics("SolveTime", 1)?[0])
    }

    /// Peak memory used by the solver, in kilobytes.
    pub fn peak_memory_kb(&mut self) -> Result<f64> {
        Ok(self.read_statistics("Peakmem", 1)?[0])
    }

    /// Memory used to store the factor, in kilobytes.
    pub fn factor_memory_kb(&mut self) -> Result<f64> {
        Ok(self.read_statistics("Factormem", 1)?[0])
    }

    /// Memory used during the solve phase, in kilobytes.
    pub fn solve_memory_kb(&mut self) -> Result<f64> {
        Ok(self.read_statistics("Solvemem", 1)?[0])
    }

    /// Floating-point operation count of the factorization.
    pub fn flops(&mut self) -> Result<f64> {
        Ok(self.read_statistics("Flops", 1)?[0])
    }

    /// Determinant of the factored matrix in mantissa/power-of-ten
    /// form: `det(A) = mantissa × 10^pow`. The mantissa carries the
    /// sign. Wraps the `Determinant` statistic.
    pub fn determinant(&mut self) -> Result<DssDeterminant> {
        let v = self.read_statistics("Determinant", 2)?;
        Ok(DssDeterminant {
            pow: v[0],
            mantissa: v[1],
        })
    }

    /// Inertia of a symmetric indefinite matrix — count of positive,
    /// negative, and zero eigenvalues of the factored matrix. Only
    /// valid after factorization with [`Definite::Indefinite`] or
    /// [`Definite::HermitianIndefinite`].
    pub fn inertia(&mut self) -> Result<DssInertia> {
        let v = self.read_statistics("Inertia", 3)?;
        Ok(DssInertia {
            positive: v[0] as i64,
            negative: v[1] as i64,
            zero: v[2] as i64,
        })
    }

    fn read_statistics(&mut self, name: &str, count: usize) -> Result<Vec<f64>> {
        let opt: MKL_INT = sys::MKL_DSS_DEFAULTS as MKL_INT;
        let name_c = CString::new(name)
            .map_err(|_| Error::InvalidArgument("statistic name contains a null byte"))?;
        let mut out: Vec<f64> = vec![0.0; count];
        let status = unsafe {
            sys::dss_statistics_(&mut self.handle, &opt, name_c.as_ptr(), out.as_mut_ptr())
        };
        check_dss(status)?;
        Ok(out)
    }
}

/// Determinant of a factored matrix, returned by
/// [`Dss::determinant`]: `det(A) = mantissa × 10^pow`. The mantissa is
/// signed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DssDeterminant {
    /// Power-of-ten exponent of the determinant.
    pub pow: f64,
    /// Signed mantissa of the determinant.
    pub mantissa: f64,
}

/// Inertia of a symmetric indefinite matrix, returned by
/// [`Dss::inertia`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DssInertia {
    /// Number of positive eigenvalues.
    pub positive: i64,
    /// Number of zero eigenvalues (i.e. nullity).
    pub zero: i64,
    /// Number of negative eigenvalues.
    pub negative: i64,
}

impl Dss<f64> {
    /// Numerical factorization of a real matrix with the supplied
    /// definiteness hint.
    pub fn factor_real(&mut self, definite: Definite, values: &[f64]) -> Result<()> {
        self.check_factor(values.len(), false)?;
        let opt: MKL_INT = definite.as_opt();
        self.vals_real = values[..self.nnz].to_vec();
        let status = unsafe {
            sys::dss_factor_real_(&mut self.handle, &opt, self.vals_real.as_ptr().cast())
        };
        check_dss(status)
    }

    /// Solve `A * X = B` for real `B`. `b` and `x` are interpreted as
    /// `n × nrhs` column-major matrices.
    pub fn solve_real(&mut self, b: &[f64], nrhs: MKL_INT, x: &mut [f64]) -> Result<()> {
        self.solve_real_with(SolveOptions::default(), b, nrhs, x)
    }

    /// [`solve_real`](Self::solve_real) with [`SolveOptions`].
    pub fn solve_real_with(
        &mut self,
        options: SolveOptions,
        b: &[f64],
        nrhs: MKL_INT,
        x: &mut [f64],
    ) -> Result<()> {
        self.check_solve(b.len(), x.len(), nrhs)?;
        if self.complex {
            return Err(Error::InvalidArgument(
                "solve_real on a structure defined with a complex Symmetry",
            ));
        }
        let opt: MKL_INT = options.as_opt();
        let status = unsafe {
            sys::dss_solve_real_(
                &mut self.handle,
                &opt,
                b.as_ptr().cast(),
                &nrhs,
                x.as_mut_ptr().cast(),
            )
        };
        check_dss(status)
    }

    /// Run one [`SolveStep`] of the solve for real `B`. Sizes are as for
    /// [`solve_real`](Self::solve_real).
    pub fn solve_real_step(
        &mut self,
        step: SolveStep,
        b: &[f64],
        nrhs: MKL_INT,
        x: &mut [f64],
    ) -> Result<()> {
        self.check_solve(b.len(), x.len(), nrhs)?;
        if self.complex {
            return Err(Error::InvalidArgument(
                "solve_real_step on a structure defined with a complex Symmetry",
            ));
        }
        let opt = step.as_opt();
        let status = unsafe {
            sys::dss_solve_real_(
                &mut self.handle,
                &opt,
                b.as_ptr().cast(),
                &nrhs,
                x.as_mut_ptr().cast(),
            )
        };
        check_dss(status)
    }
}

impl Dss<Complex64> {
    /// Numerical factorization of a complex matrix.
    pub fn factor_complex(&mut self, definite: Definite, values: &[Complex64]) -> Result<()> {
        self.check_factor(values.len(), true)?;
        let opt: MKL_INT = definite.as_opt();
        self.vals_cplx = values[..self.nnz].to_vec();
        let status = unsafe {
            sys::dss_factor_complex_(&mut self.handle, &opt, self.vals_cplx.as_ptr().cast())
        };
        check_dss(status)
    }

    /// Solve `A * X = B` for complex `B`.
    pub fn solve_complex(
        &mut self,
        b: &[Complex64],
        nrhs: MKL_INT,
        x: &mut [Complex64],
    ) -> Result<()> {
        self.solve_complex_with(SolveOptions::default(), b, nrhs, x)
    }

    /// [`solve_complex`](Self::solve_complex) with [`SolveOptions`].
    pub fn solve_complex_with(
        &mut self,
        options: SolveOptions,
        b: &[Complex64],
        nrhs: MKL_INT,
        x: &mut [Complex64],
    ) -> Result<()> {
        self.check_solve(b.len(), x.len(), nrhs)?;
        if !self.complex {
            return Err(Error::InvalidArgument(
                "solve_complex on a structure defined with a real Symmetry",
            ));
        }
        let opt: MKL_INT = options.as_opt();
        let status = unsafe {
            sys::dss_solve_complex_(
                &mut self.handle,
                &opt,
                b.as_ptr().cast(),
                &nrhs,
                x.as_mut_ptr().cast(),
            )
        };
        check_dss(status)
    }

    /// Solve `Aᴴ X = B`, with `Aᴴ` the conjugate transpose of the factored
    /// matrix (`MKL_DSS_CONJUGATE_SOLVE`).
    ///
    /// `options.transpose` must be `false`: oneMKL 2026.2 returned the same
    /// `Aᴴ` solution with and without it, so it is rejected, not ignored.
    pub fn solve_complex_conjugate_transpose(
        &mut self,
        options: SolveOptions,
        b: &[Complex64],
        nrhs: MKL_INT,
        x: &mut [Complex64],
    ) -> Result<()> {
        self.check_solve(b.len(), x.len(), nrhs)?;
        if !self.complex {
            return Err(Error::InvalidArgument(
                "solve_complex_conjugate_transpose on a structure defined with a real Symmetry",
            ));
        }
        if options.transpose {
            return Err(Error::InvalidArgument(
                "solve_complex_conjugate_transpose does not take SolveOptions::transpose",
            ));
        }
        let opt = options.as_opt() | sys::MKL_DSS_CONJUGATE_SOLVE as MKL_INT;
        let status = unsafe {
            sys::dss_solve_complex_(
                &mut self.handle,
                &opt,
                b.as_ptr().cast(),
                &nrhs,
                x.as_mut_ptr().cast(),
            )
        };
        check_dss(status)
    }

    /// Run one [`SolveStep`] of the solve for complex `B`.
    pub fn solve_complex_step(
        &mut self,
        step: SolveStep,
        b: &[Complex64],
        nrhs: MKL_INT,
        x: &mut [Complex64],
    ) -> Result<()> {
        self.check_solve(b.len(), x.len(), nrhs)?;
        if !self.complex {
            return Err(Error::InvalidArgument(
                "solve_complex_step on a structure defined with a real Symmetry",
            ));
        }
        let opt = step.as_opt();
        let status = unsafe {
            sys::dss_solve_complex_(
                &mut self.handle,
                &opt,
                b.as_ptr().cast(),
                &nrhs,
                x.as_mut_ptr().cast(),
            )
        };
        check_dss(status)
    }
}

impl Dss<Complex32> {
    /// Numerical factorization of a complex (single-precision) matrix.
    ///
    /// DSS has no single-precision entry point: the values are widened to
    /// double precision before the call.
    pub fn factor_complex(&mut self, definite: Definite, values: &[Complex32]) -> Result<()> {
        self.check_factor(values.len(), true)?;
        let opt: MKL_INT = definite.as_opt();
        self.vals_cplx = values[..self.nnz]
            .iter()
            .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
            .collect();
        let status = unsafe {
            sys::dss_factor_complex_(&mut self.handle, &opt, self.vals_cplx.as_ptr().cast())
        };
        check_dss(status)
    }

    /// Solve `A * X = B` for complex (single-precision) `B`.
    pub fn solve_complex(
        &mut self,
        b: &[Complex32],
        nrhs: MKL_INT,
        x: &mut [Complex32],
    ) -> Result<()> {
        self.check_solve(b.len(), x.len(), nrhs)?;
        if !self.complex {
            return Err(Error::InvalidArgument(
                "solve_complex on a structure defined with a real Symmetry",
            ));
        }
        let need = self.n * (nrhs as usize);
        let b64: Vec<Complex64> = b[..need]
            .iter()
            .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
            .collect();
        let mut x64 = vec![Complex64::new(0.0, 0.0); need];
        let opt: MKL_INT = sys::MKL_DSS_DEFAULTS as MKL_INT;
        let status = unsafe {
            sys::dss_solve_complex_(
                &mut self.handle,
                &opt,
                b64.as_ptr().cast(),
                &nrhs,
                x64.as_mut_ptr().cast(),
            )
        };
        check_dss(status)?;
        for (dst, src) in x[..need].iter_mut().zip(&x64) {
            *dst = Complex32::new(src.re as f32, src.im as f32);
        }
        Ok(())
    }
}

impl<T> Drop for Dss<T> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let opt: MKL_INT = sys::MKL_DSS_DEFAULTS as MKL_INT;
            unsafe {
                let _ = sys::dss_delete_(&self.handle, &opt);
            }
        }
    }
}

#[inline]
fn check_dss(status: MKL_INT) -> Result<()> {
    // DSS uses MKL_DSS_SUCCESS = 0 for success.
    if status == 0 {
        Ok(())
    } else {
        Err(Error::PardisoStatus(status_i32(status)))
    }
}

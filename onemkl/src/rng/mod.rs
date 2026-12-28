// SPDX-License-Identifier: MIT OR Apache-2.0
//! Random number generation via the Vector Statistical Library (VSL).
//!
//! oneMKL's VSL exposes a family of basic pseudo-random number
//! generators (BRNGs) plus distribution wrappers (`vsRngGaussian`,
//! `viRngPoisson`, etc.). This module wraps them in an idiomatic
//! [`Stream`] type that owns a `VSLStreamStatePtr` and releases it on
//! drop.
//!
//! ```no_run
//! use onemkl::rng::{Stream, BasicRng};
//!
//! let mut s = Stream::new(BasicRng::Mt19937, 42).unwrap();
//! let mut buf = [0.0_f64; 1000];
//! s.uniform(&mut buf, 0.0, 1.0).unwrap();
//! ```

use core::ffi::c_int;
use core::ptr;
use onemkl_sys::MKL_INT;

use onemkl_sys::{self as sys, VSLStreamStatePtr};

use crate::error::{Error, Result};
use crate::util::dim_to_mkl_int;

mod abstract_stream;
pub mod convolution;
pub mod summary_stats;

pub use abstract_stream::AbstractStream;

/// Basic random number generators supported by oneMKL VSL.
///
/// Pick one for [`Stream::new`]. Most users want
/// [`Mt19937`](Self::Mt19937) (Mersenne Twister) for general work or
/// [`Philox4x32x10`](Self::Philox4x32x10) for highly parallel use.
///
/// [`Sobol`](Self::Sobol) and [`Niederreiter`](Self::Niederreiter) are
/// quasi-random (low-discrepancy) sequences rather than pseudo-random
/// generators. They require a dimension and must be created with
/// [`Stream::quasi_random`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BasicRng {
    /// 31-bit multiplicative congruential generator.
    Mcg31,
    /// 59-bit multiplicative congruential generator.
    Mcg59,
    /// L'Ecuyer's combined multiple recursive generator.
    Mrg32k3a,
    /// Mersenne Twister (period 2^19937 − 1).
    Mt19937,
    /// MT2203 — a set of 6024 independent Mersenne-Twister-like
    /// generators useful for parallel work.
    Mt2203,
    /// Counter-based Philox 4×32-10.
    Philox4x32x10,
    /// Counter-based ARS-5 (AES-based, requires AES-NI).
    Ars5,
    /// R250 generator.
    R250,
    /// SIMD-oriented Fast Mersenne Twister.
    Sfmt19937,
    /// Wichmann-Hill generator.
    Wh,
    /// Sobol low-discrepancy quasi-random sequence. Use with
    /// [`Stream::quasi_random`] to set the dimension.
    Sobol,
    /// Niederreiter low-discrepancy quasi-random sequence. Use with
    /// [`Stream::quasi_random`] to set the dimension.
    Niederreiter,
    /// Hardware `RDRAND` instruction. Non-deterministic: the seed given
    /// to [`Stream::new`] is ignored.
    Rdrand,
    /// Non-deterministic generator backed by hardware entropy
    /// (`RDRAND`-style). Re-tries up to
    /// [`VSL_BRNG_NONDETERM_NRETRIES`](onemkl_sys::VSL_BRNG_NONDETERM_NRETRIES)
    /// times on failure.
    NonDeterm,
}

impl BasicRng {
    #[inline]
    fn as_brng(self) -> MKL_INT {
        let v = match self {
            Self::Mcg31 => sys::VSL_BRNG_MCG31,
            Self::Mcg59 => sys::VSL_BRNG_MCG59,
            Self::Mrg32k3a => sys::VSL_BRNG_MRG32K3A,
            Self::Mt19937 => sys::VSL_BRNG_MT19937,
            Self::Mt2203 => sys::VSL_BRNG_MT2203,
            Self::Philox4x32x10 => sys::VSL_BRNG_PHILOX4X32X10,
            Self::Ars5 => sys::VSL_BRNG_ARS5,
            Self::R250 => sys::VSL_BRNG_R250,
            Self::Sfmt19937 => sys::VSL_BRNG_SFMT19937,
            Self::Wh => sys::VSL_BRNG_WH,
            Self::Sobol => sys::VSL_BRNG_SOBOL,
            Self::Niederreiter => sys::VSL_BRNG_NIEDERR,
            // `VSL_BRNG_RDRAND` is not a generator id: it is the seed value
            // that selects the RDRAND source of the non-deterministic BRNG.
            Self::Rdrand => sys::VSL_BRNG_NONDETERM,
            Self::NonDeterm => sys::VSL_BRNG_NONDETERM,
        };
        v as MKL_INT
    }

    /// True if this BRNG is a quasi-random sequence rather than a
    /// pseudo-random generator. Quasi-random streams must be created
    /// via [`Stream::quasi_random`] with an explicit dimension.
    #[inline]
    #[must_use]
    pub fn is_quasi_random(self) -> bool {
        matches!(self, Self::Sobol | Self::Niederreiter)
    }
}

/// Storage layout for the covariance Cholesky factor passed to
/// [`Stream::gaussian_mv`].
///
/// All variants expect a *Cholesky factor* `T` such that `T·Tᵀ`
/// equals the desired covariance — not the covariance matrix itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatrixStorage {
    /// Full `dimen × dimen` Cholesky factor in column-major layout
    /// (`dimen²` elements).
    Full,
    /// Lower-triangular Cholesky factor in packed column-major layout
    /// (`dimen·(dimen + 1) / 2` elements).
    Packed,
    /// Diagonal entries only — equivalent to independent univariate
    /// Gaussians with the given per-axis standard deviations
    /// (`dimen` elements).
    Diagonal,
}

impl MatrixStorage {
    #[inline]
    fn as_int(self) -> MKL_INT {
        let v = match self {
            Self::Full => sys::VSL_MATRIX_STORAGE_FULL,
            Self::Packed => sys::VSL_MATRIX_STORAGE_PACKED,
            Self::Diagonal => sys::VSL_MATRIX_STORAGE_DIAGONAL,
        };
        v as MKL_INT
    }

    fn factor_len(self, dimen: usize) -> usize {
        match self {
            Self::Full => dimen * dimen,
            Self::Packed => dimen * (dimen + 1) / 2,
            Self::Diagonal => dimen,
        }
    }
}

/// Transformation used by the Gaussian generators.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum GaussianMethod {
    /// Box-Muller, one output per pair of uniforms. What
    /// [`Stream::gaussian`] uses.
    #[default]
    BoxMuller,
    /// Box-Muller producing both outputs of each pair.
    BoxMuller2,
    /// Inverse cumulative distribution function: one uniform per output,
    /// so it keeps the structure of quasi-random streams.
    Icdf,
}

impl GaussianMethod {
    fn code(self) -> MKL_INT {
        let v = match self {
            Self::BoxMuller => sys::VSL_RNG_METHOD_GAUSSIAN_BOXMULLER,
            Self::BoxMuller2 => sys::VSL_RNG_METHOD_GAUSSIAN_BOXMULLER2,
            Self::Icdf => sys::VSL_RNG_METHOD_GAUSSIAN_ICDF,
        };
        v as MKL_INT
    }

    fn mv_code(self) -> MKL_INT {
        let v = match self {
            Self::BoxMuller => sys::VSL_RNG_METHOD_GAUSSIANMV_BOXMULLER,
            Self::BoxMuller2 => sys::VSL_RNG_METHOD_GAUSSIANMV_BOXMULLER2,
            Self::Icdf => sys::VSL_RNG_METHOD_GAUSSIANMV_ICDF,
        };
        v as MKL_INT
    }
}

/// Transformation used by the lognormal generator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum LognormalMethod {
    /// Box-Muller. What [`Stream::lognormal`] uses.
    #[default]
    BoxMuller2,
    /// Inverse cumulative distribution function.
    Icdf,
}

/// Algorithm used by the Poisson generator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PoissonMethod {
    /// Table-lookup / acceptance (PTPE). What [`Stream::poisson`] uses.
    #[default]
    Ptpe,
    /// Through a Gaussian approximation for large `lambda`.
    Poisnorm,
}

/// oneMKL's accuracy flag (`VSL_RNG_METHOD_ACCURACY_FLAG`) for the
/// continuous generators that have one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Accuracy {
    /// The default, faster method.
    #[default]
    Standard,
    /// Keeps results within the distribution's definitional range at
    /// some cost in speed.
    Accurate,
}

impl Accuracy {
    fn apply(self, method: u32) -> MKL_INT {
        let flag = match self {
            Self::Standard => 0,
            Self::Accurate => sys::VSL_RNG_METHOD_ACCURACY_FLAG,
        };
        (method | flag) as MKL_INT
    }
}

/// An owned VSL stream. Release the underlying generator state on
/// drop.
///
/// `Send` but not `Sync` — random number generation is stateful and
/// non-reentrant. To use the same stream across threads, wrap in a
/// `Mutex` or use [`leapfrog`](Self::leapfrog) /
/// [`skip_ahead`](Self::skip_ahead) to derive independent streams.
pub struct Stream {
    handle: VSLStreamStatePtr,
}

// SAFETY: VSL stream state is heap-allocated and not tied to any
// particular thread; the C library is happy to be moved between
// threads as long as no two access it concurrently.
unsafe impl Send for Stream {}

impl Stream {
    /// Create a new stream backed by the given BRNG and seeded with
    /// `seed`.
    ///
    /// For quasi-random sequences (`Sobol`, `Niederreiter`) use
    /// [`Self::quasi_random`] instead — they need a dimension, not a
    /// scalar seed.
    pub fn new(brng: BasicRng, seed: u32) -> Result<Self> {
        if brng.is_quasi_random() {
            return Err(Error::InvalidArgument(
                "use Stream::quasi_random for Sobol / Niederreiter",
            ));
        }
        let seed = match brng {
            BasicRng::Rdrand => sys::MKL_UINT::from(sys::VSL_BRNG_RDRAND),
            _ => sys::MKL_UINT::from(seed),
        };
        Self::with_id(brng.as_brng(), seed)
    }

    /// Create a stream from one member of a generator family:
    /// [`BasicRng::Mt2203`] has members `0..6024` and [`BasicRng::Wh`]
    /// has members `0..273`. Different members give independent
    /// streams, so each thread or task can take its own. Member 0 is
    /// the stream [`Self::new`] creates.
    pub fn family_member(brng: BasicRng, member: u32, seed: u32) -> Result<Self> {
        let members = match brng {
            BasicRng::Mt2203 => 6024,
            BasicRng::Wh => 273,
            _ => {
                return Err(Error::InvalidArgument(
                    "Stream::family_member requires Mt2203 or Wh",
                ));
            }
        };
        if member >= members {
            return Err(Error::InvalidArgument(
                "generator family member out of range",
            ));
        }
        Self::with_id(
            brng.as_brng() + member as MKL_INT,
            sys::MKL_UINT::from(seed),
        )
    }

    fn with_id(brng: MKL_INT, seed: sys::MKL_UINT) -> Result<Self> {
        let mut handle: VSLStreamStatePtr = ptr::null_mut();
        let status = unsafe { sys::vslNewStream(&mut handle, brng, seed) };
        check_vsl(status)?;
        Ok(Self { handle })
    }

    /// Create a quasi-random stream backed by Sobol or Niederreiter
    /// with the given dimension.
    ///
    /// Quasi-random sequences fill space more uniformly than
    /// pseudo-random samples (low discrepancy) at the cost of being
    /// deterministic. They're standard for Quasi-Monte Carlo
    /// integration, Bayesian optimization, and MC dropout uncertainty
    /// estimates.
    ///
    /// `dimension` must be `>= 1`. Each draw from the underlying
    /// uniform distribution produces `dimension` correlated values in
    /// `[0, 1)`, so distribution calls should target a buffer length
    /// that's a multiple of `dimension`.
    pub fn quasi_random(brng: BasicRng, dimension: u32) -> Result<Self> {
        if !brng.is_quasi_random() {
            return Err(Error::InvalidArgument(
                "Stream::quasi_random requires Sobol or Niederreiter",
            ));
        }
        if dimension == 0 {
            return Err(Error::InvalidArgument(
                "quasi-random dimension must be >= 1",
            ));
        }
        let mut handle: VSLStreamStatePtr = ptr::null_mut();
        let params = [dimension];
        let status = unsafe {
            sys::vslNewStreamEx(
                &mut handle,
                brng.as_brng(),
                params.len() as MKL_INT,
                params.as_ptr(),
            )
        };
        check_vsl(status)?;
        Ok(Self { handle })
    }

    /// Skip the first `nskip` numbers in the stream. Useful for
    /// parallel decomposition.
    pub fn skip_ahead(&mut self, nskip: i64) -> Result<()> {
        let status = unsafe { sys::vslSkipAheadStream(self.handle, nskip) };
        check_vsl(status)
    }

    /// Re-cast as the leapfrog'th generator out of `nstreams`. Each
    /// resulting stream draws every `nstreams`-th element of the
    /// original sequence.
    pub fn leapfrog(&mut self, leap_index: MKL_INT, nstreams: MKL_INT) -> Result<()> {
        let status = unsafe { sys::vslLeapfrogStream(self.handle, leap_index, nstreams) };
        check_vsl(status)
    }

    /// Raw pointer to the underlying state — for advanced use only.
    /// Borrowed for the lifetime of `&mut self`.
    #[inline]
    #[must_use]
    pub fn as_handle(&mut self) -> VSLStreamStatePtr {
        self.handle
    }

    // -----------------------------------------------------------------
    // Continuous distributions
    // -----------------------------------------------------------------

    /// Fill `out` with samples uniformly distributed on `[a, b)`.
    pub fn uniform<T: RngFloat>(&mut self, out: &mut [T], a: T, b: T) -> Result<()> {
        self.uniform_with_accuracy(Accuracy::Standard, out, a, b)
    }

    /// [`Self::uniform`] with a chosen [`Accuracy`].
    pub fn uniform_with_accuracy<T: RngFloat>(
        &mut self,
        accuracy: Accuracy,
        out: &mut [T],
        a: T,
        b: T,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            T::rng_uniform(
                accuracy.apply(sys::VSL_RNG_METHOD_UNIFORM_STD),
                self.handle,
                n,
                out.as_mut_ptr(),
                a,
                b,
            )
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Normal(mean, sigma)`.
    pub fn gaussian<T: RngFloat>(&mut self, out: &mut [T], mean: T, sigma: T) -> Result<()> {
        self.gaussian_with_method(GaussianMethod::BoxMuller, out, mean, sigma)
    }

    /// [`Self::gaussian`] with a chosen [`GaussianMethod`].
    pub fn gaussian_with_method<T: RngFloat>(
        &mut self,
        method: GaussianMethod,
        out: &mut [T],
        mean: T,
        sigma: T,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            T::rng_gaussian(method.code(), self.handle, n, out.as_mut_ptr(), mean, sigma)
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from the exponential distribution with
    /// displacement `displacement` and scale `beta`
    /// (mean = displacement + beta).
    pub fn exponential<T: RngFloat>(
        &mut self,
        out: &mut [T],
        displacement: T,
        beta: T,
    ) -> Result<()> {
        self.exponential_with_accuracy(Accuracy::Standard, out, displacement, beta)
    }

    /// [`Self::exponential`] with a chosen [`Accuracy`].
    pub fn exponential_with_accuracy<T: RngFloat>(
        &mut self,
        accuracy: Accuracy,
        out: &mut [T],
        displacement: T,
        beta: T,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            T::rng_exponential(
                accuracy.apply(sys::VSL_RNG_METHOD_EXPONENTIAL_ICDF),
                self.handle,
                n,
                out.as_mut_ptr(),
                displacement,
                beta,
            )
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Lognormal(mean, sigma, displacement, scale)`.
    /// `mean` and `sigma` describe the underlying normal; `displacement`
    /// shifts and `scale` scales the exponentiated value.
    pub fn lognormal<T: RngFloat>(
        &mut self,
        out: &mut [T],
        mean: T,
        sigma: T,
        displacement: T,
        scale: T,
    ) -> Result<()> {
        self.lognormal_with_method(
            LognormalMethod::BoxMuller2,
            Accuracy::Standard,
            out,
            mean,
            sigma,
            displacement,
            scale,
        )
    }

    /// [`Self::lognormal`] with a chosen [`LognormalMethod`] and [`Accuracy`].
    #[allow(clippy::too_many_arguments)]
    pub fn lognormal_with_method<T: RngFloat>(
        &mut self,
        method: LognormalMethod,
        accuracy: Accuracy,
        out: &mut [T],
        mean: T,
        sigma: T,
        displacement: T,
        scale: T,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            T::rng_lognormal(
                accuracy.apply(method as u32),
                self.handle,
                n,
                out.as_mut_ptr(),
                mean,
                sigma,
                displacement,
                scale,
            )
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Cauchy(displacement, scale)`.
    pub fn cauchy<T: RngFloat>(&mut self, out: &mut [T], displacement: T, scale: T) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status =
            unsafe { T::rng_cauchy(0, self.handle, n, out.as_mut_ptr(), displacement, scale) };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Weibull(alpha, displacement, beta)`.
    pub fn weibull<T: RngFloat>(
        &mut self,
        out: &mut [T],
        alpha: T,
        displacement: T,
        beta: T,
    ) -> Result<()> {
        self.weibull_with_accuracy(Accuracy::Standard, out, alpha, displacement, beta)
    }

    /// [`Self::weibull`] with a chosen [`Accuracy`].
    pub fn weibull_with_accuracy<T: RngFloat>(
        &mut self,
        accuracy: Accuracy,
        out: &mut [T],
        alpha: T,
        displacement: T,
        beta: T,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            T::rng_weibull(
                accuracy.apply(sys::VSL_RNG_METHOD_WEIBULL_ICDF),
                self.handle,
                n,
                out.as_mut_ptr(),
                alpha,
                displacement,
                beta,
            )
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Gamma(alpha, displacement, beta)`.
    pub fn gamma<T: RngFloat>(
        &mut self,
        out: &mut [T],
        alpha: T,
        displacement: T,
        beta: T,
    ) -> Result<()> {
        self.gamma_with_accuracy(Accuracy::Standard, out, alpha, displacement, beta)
    }

    /// [`Self::gamma`] with a chosen [`Accuracy`].
    pub fn gamma_with_accuracy<T: RngFloat>(
        &mut self,
        accuracy: Accuracy,
        out: &mut [T],
        alpha: T,
        displacement: T,
        beta: T,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            T::rng_gamma(
                accuracy.apply(sys::VSL_RNG_METHOD_GAMMA_GNORM),
                self.handle,
                n,
                out.as_mut_ptr(),
                alpha,
                displacement,
                beta,
            )
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Beta(p, q, displacement, scale)`.
    pub fn beta<T: RngFloat>(
        &mut self,
        out: &mut [T],
        p: T,
        q: T,
        displacement: T,
        scale: T,
    ) -> Result<()> {
        self.beta_with_accuracy(Accuracy::Standard, out, p, q, displacement, scale)
    }

    /// [`Self::beta`] with a chosen [`Accuracy`].
    pub fn beta_with_accuracy<T: RngFloat>(
        &mut self,
        accuracy: Accuracy,
        out: &mut [T],
        p: T,
        q: T,
        displacement: T,
        scale: T,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            T::rng_beta(
                accuracy.apply(sys::VSL_RNG_METHOD_BETA_CJA),
                self.handle,
                n,
                out.as_mut_ptr(),
                p,
                q,
                displacement,
                scale,
            )
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Gumbel(displacement, scale)` —
    /// specifically the **min-stable** (Type I extreme value for
    /// minima) parameterization MKL exposes, with PDF
    /// `(1/β)·exp((x−a)/β)·exp(−exp((x−a)/β))` and mean `a − γβ`.
    ///
    /// For the **max-Gumbel** (mean `a + γβ`) used in the
    /// Gumbel-softmax trick for differentiable categorical sampling,
    /// negate the samples: draw `min_gumbel(0, 1)` then take `-x` to
    /// get `max_gumbel(0, 1)`.
    pub fn gumbel<T: RngFloat>(&mut self, out: &mut [T], displacement: T, scale: T) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status =
            unsafe { T::rng_gumbel(0, self.handle, n, out.as_mut_ptr(), displacement, scale) };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Laplace(displacement, scale)`
    /// (double-exponential). Common as a heavy-tailed prior and in
    /// L1-regularized models.
    pub fn laplace<T: RngFloat>(&mut self, out: &mut [T], displacement: T, scale: T) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status =
            unsafe { T::rng_laplace(0, self.handle, n, out.as_mut_ptr(), displacement, scale) };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Rayleigh(displacement, scale)`.
    pub fn rayleigh<T: RngFloat>(
        &mut self,
        out: &mut [T],
        displacement: T,
        scale: T,
    ) -> Result<()> {
        self.rayleigh_with_accuracy(Accuracy::Standard, out, displacement, scale)
    }

    /// [`Self::rayleigh`] with a chosen [`Accuracy`].
    pub fn rayleigh_with_accuracy<T: RngFloat>(
        &mut self,
        accuracy: Accuracy,
        out: &mut [T],
        displacement: T,
        scale: T,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            T::rng_rayleigh(
                accuracy.apply(sys::VSL_RNG_METHOD_RAYLEIGH_ICDF),
                self.handle,
                n,
                out.as_mut_ptr(),
                displacement,
                scale,
            )
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from a chi-square distribution with
    /// `ndf` degrees of freedom.
    pub fn chi_square<T: RngFloat>(&mut self, out: &mut [T], ndf: i32) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe { T::rng_chi_square(0, self.handle, n, out.as_mut_ptr(), ndf) };
        check_vsl(status)
    }

    /// Fill `out` with samples from a `dimen`-dimensional multivariate
    /// normal distribution with mean `mean` and covariance
    /// `cov_factor · cov_factorᵀ`.
    ///
    /// `out` is filled with `out.len() / dimen` samples, each
    /// `dimen` values long, packed contiguously. `mean` must have
    /// length `dimen`. `cov_factor` is the Cholesky factor of the
    /// covariance matrix; its expected length depends on `storage`:
    ///
    /// - [`MatrixStorage::Full`] → `dimen² ` (column-major).
    /// - [`MatrixStorage::Packed`] → `dimen·(dimen + 1) / 2`.
    /// - [`MatrixStorage::Diagonal`] → `dimen` (independent axes).
    ///
    /// To draw from a covariance `C` directly, factor it first with
    /// LAPACK `?potrf` and pass the resulting lower-triangular factor.
    pub fn gaussian_mv<T: RngFloat>(
        &mut self,
        out: &mut [T],
        dimen: usize,
        storage: MatrixStorage,
        mean: &[T],
        cov_factor: &[T],
    ) -> Result<()> {
        self.gaussian_mv_with_method(
            GaussianMethod::BoxMuller,
            out,
            dimen,
            storage,
            mean,
            cov_factor,
        )
    }

    /// [`Self::gaussian_mv`] with a chosen [`GaussianMethod`].
    pub fn gaussian_mv_with_method<T: RngFloat>(
        &mut self,
        method: GaussianMethod,
        out: &mut [T],
        dimen: usize,
        storage: MatrixStorage,
        mean: &[T],
        cov_factor: &[T],
    ) -> Result<()> {
        if dimen == 0 {
            return Err(Error::InvalidArgument("dimen must be >= 1"));
        }
        if !out.len().is_multiple_of(dimen) {
            return Err(Error::InvalidArgument(
                "out.len() must be a multiple of dimen",
            ));
        }
        if mean.len() != dimen {
            return Err(Error::InvalidArgument("mean must have length dimen"));
        }
        if cov_factor.len() != storage.factor_len(dimen) {
            return Err(Error::InvalidArgument(
                "cov_factor length must match storage layout for dimen",
            ));
        }
        let n_samples = dim_to_mkl_int(out.len() / dimen)?;
        let dimen_i = dim_to_mkl_int(dimen)?;
        let status = unsafe {
            T::rng_gaussian_mv(
                method.mv_code(),
                self.handle,
                n_samples,
                out.as_mut_ptr(),
                dimen_i,
                storage.as_int(),
                mean.as_ptr(),
                cov_factor.as_ptr(),
            )
        };
        check_vsl(status)
    }

    // -----------------------------------------------------------------
    // Derived distributions (rejection sampling / composition)
    // -----------------------------------------------------------------

    /// Fill `out` with samples from a normal distribution truncated to
    /// `[lo, hi]`. Common for weight initialization (e.g. Glorot/He
    /// with a ±2σ cutoff).
    ///
    /// Implemented via rejection sampling on top of [`Self::gaussian`].
    /// Efficient when the bounds are loose; for very tight bounds
    /// consider an inverse-CDF formulation instead.
    pub fn truncated_normal(
        &mut self,
        out: &mut [f64],
        mean: f64,
        sigma: f64,
        lo: f64,
        hi: f64,
    ) -> Result<()> {
        if lo.partial_cmp(&hi) != Some(core::cmp::Ordering::Less) {
            return Err(Error::InvalidArgument("require lo < hi"));
        }
        if sigma.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
            return Err(Error::InvalidArgument("sigma must be > 0"));
        }
        rejection_truncated_normal_f64(self, out, mean, sigma, lo, hi)
    }

    /// `f32` counterpart of [`Self::truncated_normal`].
    pub fn truncated_normal_f32(
        &mut self,
        out: &mut [f32],
        mean: f32,
        sigma: f32,
        lo: f32,
        hi: f32,
    ) -> Result<()> {
        if lo.partial_cmp(&hi) != Some(core::cmp::Ordering::Less) {
            return Err(Error::InvalidArgument("require lo < hi"));
        }
        if sigma.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
            return Err(Error::InvalidArgument("sigma must be > 0"));
        }
        rejection_truncated_normal_f32(self, out, mean, sigma, lo, hi)
    }

    /// Fill `out` with samples from a `Dirichlet(alpha)` distribution.
    ///
    /// `alpha.len()` is the simplex dimension `k`. `out` is filled
    /// with `out.len() / k` samples, each a `k`-vector summing to 1.
    /// `out.len()` must be a multiple of `k`.
    ///
    /// Implemented via the standard recipe: draw `k` independent
    /// `Gamma(αᵢ, 1)` and normalize. Used in Bayesian mixture models,
    /// LDA, RLHF reward modeling, and stick-breaking constructions.
    pub fn dirichlet(&mut self, out: &mut [f64], alpha: &[f64]) -> Result<()> {
        let k = alpha.len();
        if k == 0 {
            return Err(Error::InvalidArgument("alpha must be non-empty"));
        }
        if alpha
            .iter()
            .any(|&a| a.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater))
        {
            return Err(Error::InvalidArgument("every alpha entry must be > 0"));
        }
        if !out.len().is_multiple_of(k) {
            return Err(Error::InvalidArgument(
                "out.len() must be a multiple of alpha.len()",
            ));
        }
        for row in out.chunks_exact_mut(k) {
            for (slot, &a) in row.iter_mut().zip(alpha) {
                let mut one = [0.0_f64; 1];
                self.gamma(&mut one, a, 0.0, 1.0)?;
                *slot = one[0];
            }
            let sum: f64 = row.iter().sum();
            if sum.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
                // Re-draw with a tiny perturbation to avoid div-by-zero
                // from underflow when alpha is very small.
                for slot in row.iter_mut() {
                    *slot += f64::MIN_POSITIVE;
                }
            }
            let s: f64 = row.iter().sum();
            for slot in row.iter_mut() {
                *slot /= s;
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Discrete distributions (i32 outputs)
    // -----------------------------------------------------------------

    /// Fill `out` with integers uniformly distributed on `[a, b)`.
    pub fn uniform_int(&mut self, out: &mut [i32], a: i32, b: i32) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe { sys::viRngUniform(0, self.handle, n, out.as_mut_ptr(), a, b) };
        check_vsl(status)
    }

    /// Fill `out` with `Bernoulli(p)` samples (0 or 1).
    pub fn bernoulli(&mut self, out: &mut [i32], p: f64) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe { sys::viRngBernoulli(0, self.handle, n, out.as_mut_ptr(), p) };
        check_vsl(status)
    }

    /// Fill `out` with `Binomial(ntrial, p)` samples.
    pub fn binomial(&mut self, out: &mut [i32], ntrial: i32, p: f64) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe { sys::viRngBinomial(0, self.handle, n, out.as_mut_ptr(), ntrial, p) };
        check_vsl(status)
    }

    /// Fill `out` with `Poisson(lambda)` samples.
    pub fn poisson(&mut self, out: &mut [i32], lambda: f64) -> Result<()> {
        self.poisson_with_method(PoissonMethod::Ptpe, out, lambda)
    }

    /// [`Self::poisson`] with a chosen [`PoissonMethod`].
    pub fn poisson_with_method(
        &mut self,
        method: PoissonMethod,
        out: &mut [i32],
        lambda: f64,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            sys::viRngPoisson(method as MKL_INT, self.handle, n, out.as_mut_ptr(), lambda)
        };
        check_vsl(status)
    }

    /// Fill `out` with `Geometric(p)` samples — the number of failures
    /// before the first success when each trial succeeds with
    /// probability `p`.
    pub fn geometric(&mut self, out: &mut [i32], p: f64) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe { sys::viRngGeometric(0, self.handle, n, out.as_mut_ptr(), p) };
        check_vsl(status)
    }

    /// Fill `out` with `Hypergeometric(lot_size, marked, sample_size)`
    /// samples — the number of marked items observed when drawing
    /// `sample_size` items without replacement from a population of
    /// `lot_size` containing `marked` marked items.
    pub fn hypergeometric(
        &mut self,
        out: &mut [i32],
        lot_size: i32,
        marked: i32,
        sample_size: i32,
    ) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe {
            sys::viRngHypergeometric(
                0,
                self.handle,
                n,
                out.as_mut_ptr(),
                lot_size,
                marked,
                sample_size,
            )
        };
        check_vsl(status)
    }

    /// Fill `out` with samples from the negative binomial distribution
    /// with shape parameter `a` (the number of successful trials in
    /// the Polya / Pascal parameterization) and success probability
    /// `p`. Useful as an overdispersed Poisson replacement and in
    /// count-data regression.
    pub fn neg_binomial(&mut self, out: &mut [i32], a: f64, p: f64) -> Result<()> {
        let n = dim_to_mkl_int(out.len())?;
        let status = unsafe { sys::viRngNegBinomial(0, self.handle, n, out.as_mut_ptr(), a, p) };
        check_vsl(status)
    }

    /// Fill `out` with samples from `Multinomial(ntrial, p)`.
    ///
    /// `p` is the probability vector over `k = p.len()` categories
    /// and must sum to 1 (numerically). Each call draws
    /// `out.len() / k` independent samples; each sample is a `k`-long
    /// count vector summing to `ntrial`. `out.len()` must therefore
    /// be a multiple of `k`.
    ///
    /// For LLM-style token sampling (one draw, position of the
    /// non-zero entry), use `ntrial = 1` and post-process — or build
    /// on top of this with a thin "categorical" helper.
    pub fn multinomial(&mut self, out: &mut [i32], ntrial: i32, p: &[f64]) -> Result<()> {
        let k = p.len();
        if k == 0 {
            return Err(Error::InvalidArgument("p must be non-empty"));
        }
        if !out.len().is_multiple_of(k) {
            return Err(Error::InvalidArgument(
                "out.len() must be a multiple of p.len()",
            ));
        }
        if ntrial < 0 {
            return Err(Error::InvalidArgument("ntrial must be >= 0"));
        }
        let n_samples = dim_to_mkl_int(out.len() / k)?;
        let k_i: c_int = k.try_into().map_err(|_| Error::DimensionOverflow)?;
        let status = unsafe {
            sys::viRngMultinomial(
                0,
                self.handle,
                n_samples,
                out.as_mut_ptr(),
                ntrial,
                k_i,
                p.as_ptr(),
            )
        };
        check_vsl(status)
    }

    /// Sample categorical indices in `0..p.len()` according to the
    /// probability vector `p`. `out[i]` is the chosen category index
    /// for sample `i`. Built on top of [`Self::multinomial`] with
    /// `ntrial = 1`.
    ///
    /// This is the typical "draw the next token" primitive for LLM
    /// inference.
    pub fn categorical(&mut self, out: &mut [i32], p: &[f64]) -> Result<()> {
        let k = p.len();
        if k == 0 {
            return Err(Error::InvalidArgument("p must be non-empty"));
        }
        let n = out.len();
        let mut counts = vec![0_i32; n * k];
        self.multinomial(&mut counts, 1, p)?;
        for (i, slot) in out.iter_mut().enumerate() {
            let row = &counts[i * k..(i + 1) * k];
            *slot = row
                .iter()
                .position(|&c| c == 1)
                .map(|j| j as i32)
                .unwrap_or(0);
        }
        Ok(())
    }
}

#[inline]
fn rejection_truncated_normal_f64(
    stream: &mut Stream,
    out: &mut [f64],
    mean: f64,
    sigma: f64,
    lo: f64,
    hi: f64,
) -> Result<()> {
    let mut filled = 0_usize;
    let mut scratch = vec![0.0_f64; out.len()];
    // Cap the number of refill passes so a tight truncation can't loop
    // forever. 64 passes accept anything down to ~10⁻²⁰ acceptance ratio.
    for _ in 0..64 {
        if filled == out.len() {
            return Ok(());
        }
        let need = out.len() - filled;
        let buf = &mut scratch[..need];
        stream.gaussian(buf, mean, sigma)?;
        for &x in buf.iter() {
            if x >= lo && x <= hi {
                out[filled] = x;
                filled += 1;
                if filled == out.len() {
                    return Ok(());
                }
            }
        }
    }
    Err(Error::InvalidArgument(
        "truncated_normal rejection rate too high — tighten sigma or widen [lo, hi]",
    ))
}

#[inline]
fn rejection_truncated_normal_f32(
    stream: &mut Stream,
    out: &mut [f32],
    mean: f32,
    sigma: f32,
    lo: f32,
    hi: f32,
) -> Result<()> {
    let mut filled = 0_usize;
    let mut scratch = vec![0.0_f32; out.len()];
    for _ in 0..64 {
        if filled == out.len() {
            return Ok(());
        }
        let need = out.len() - filled;
        let buf = &mut scratch[..need];
        stream.gaussian(buf, mean, sigma)?;
        for &x in buf.iter() {
            if x >= lo && x <= hi {
                out[filled] = x;
                filled += 1;
                if filled == out.len() {
                    return Ok(());
                }
            }
        }
    }
    Err(Error::InvalidArgument(
        "truncated_normal rejection rate too high — tighten sigma or widen [lo, hi]",
    ))
}

impl Clone for Stream {
    fn clone(&self) -> Self {
        let mut handle: VSLStreamStatePtr = ptr::null_mut();
        let status = unsafe { sys::vslCopyStream(&mut handle, self.handle) };
        if status != 0 {
            panic!("vslCopyStream failed (status {status})");
        }
        Self { handle }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle was obtained from vslNewStream (or
            // vslCopyStream) and is owned by this Stream.
            unsafe {
                let _ = sys::vslDeleteStream(&mut self.handle);
            }
        }
    }
}

// =====================================================================
// Trait wiring
// =====================================================================

/// Floating-point scalar types supported by the VSL distribution
/// generators ([`f32`] and [`f64`]).
#[allow(
    missing_docs,
    reason = "dispatch trait: per-precision shims over the oneMKL routine of the same name; the documented surface is the free function that calls them"
)]
pub trait RngFloat: Copy + 'static {
    /// Raw `rng_uniform` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `a < b` (the interval `[a, b)`).
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_uniform(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        a: Self,
        b: Self,
    ) -> c_int;
    /// Raw `rng_gaussian` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `sigma > 0`; `mean` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_gaussian(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        mean: Self,
        sigma: Self,
    ) -> c_int;
    /// Raw `rng_exponential` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `beta > 0` (scale); `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_exponential(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        displacement: Self,
        beta: Self,
    ) -> c_int;
    /// Raw `rng_lognormal` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `sigma > 0` and `scale > 0`; `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature v?RngLognormal argument for argument"
    )]
    unsafe fn rng_lognormal(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        mean: Self,
        sigma: Self,
        displacement: Self,
        scale: Self,
    ) -> c_int;
    /// Raw `rng_cauchy` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `scale > 0`; `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_cauchy(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        displacement: Self,
        scale: Self,
    ) -> c_int;
    /// Raw `rng_weibull` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `alpha > 0` (shape) and `beta > 0` (scale); `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_weibull(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        alpha: Self,
        displacement: Self,
        beta: Self,
    ) -> c_int;
    /// Raw `rng_gamma` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `alpha > 0` (shape) and `beta > 0` (scale); `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_gamma(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        alpha: Self,
        displacement: Self,
        beta: Self,
    ) -> c_int;
    /// Raw `rng_beta` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `p > 0`, `q > 0` and `scale > 0`; `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature v?RngBeta argument for argument"
    )]
    unsafe fn rng_beta(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        p: Self,
        q: Self,
        displacement: Self,
        scale: Self,
    ) -> c_int;
    /// Raw `rng_gumbel` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `scale > 0`; `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_gumbel(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        displacement: Self,
        scale: Self,
    ) -> c_int;
    /// Raw `rng_laplace` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `scale > 0`; `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_laplace(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        displacement: Self,
        scale: Self,
    ) -> c_int;
    /// Raw `rng_rayleigh` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `scale > 0`; `displacement` any finite value.
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_rayleigh(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        displacement: Self,
        scale: Self,
    ) -> c_int;
    /// Raw `rng_chi_square` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` created by `vslNewStream*` (and not yet deleted). The call advances its state, so no other thread may use the same stream during the call (VSL streams are not synchronised).
    /// `method` must be a method constant valid for this distribution; `n` must be non-negative.
    /// `r` must be valid for writes of `n` consecutive elements (contents need not be initialised; all `n` are overwritten on success); no Rust reference to that buffer may be live during the call.
    /// Parameters: `ndf > 0` (degrees of freedom).
    /// A non-zero return is the VSL status; `r` may be partially written on failure.
    unsafe fn rng_chi_square(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        ndf: c_int,
    ) -> c_int;
    /// Raw `rng_gaussian_mv` call.
    ///
    /// # Safety
    ///
    /// `stream` must be a live `VSLStreamStatePtr` (not yet deleted) and not used by another thread during the call.
    /// `method` must be valid for the multivariate Gaussian generator; `n` is the number of vectors (non-negative) and `dimen >= 1` the dimension.
    /// `r` must be valid for writes of `n * dimen` elements, laid out as `n` consecutive vectors of length `dimen`.
    /// `mean` must be valid for reads of `dimen` elements. `cov_factor` must be valid for reads of the Cholesky-style factor `T` of the covariance, stored per `mstorage` (full `dimen x dimen`, packed triangular `dimen * (dimen + 1) / 2`, or diagonal `dimen`), with `mstorage` one of the matching `VSL_MATRIX_STORAGE_*` constants.
    /// `r`, `mean` and `cov_factor` must not overlap. A non-zero return is the VSL status; `r` may be partially written on failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the oneMKL C signature v?RngGaussianMV argument for argument"
    )]
    unsafe fn rng_gaussian_mv(
        method: MKL_INT,
        stream: VSLStreamStatePtr,
        n: onemkl_sys::MKL_INT,
        r: *mut Self,
        dimen: MKL_INT,
        mstorage: MKL_INT,
        mean: *const Self,
        cov_factor: *const Self,
    ) -> c_int;
}

macro_rules! impl_rng_float {
    ($ty:ty,
        uniform=$uniform:ident, gaussian=$gaussian:ident,
        exponential=$exp:ident, lognormal=$logn:ident,
        cauchy=$cauchy:ident, weibull=$weibull:ident,
        gamma=$gamma:ident, beta=$beta:ident,
        gumbel=$gumbel:ident, laplace=$laplace:ident,
        rayleigh=$rayleigh:ident, chi_square=$chi_square:ident,
        gaussian_mv=$gmv:ident,
    ) => {
        impl RngFloat for $ty {
            unsafe fn rng_uniform(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                a: Self,
                b: Self,
            ) -> c_int {
                unsafe { sys::$uniform(method, stream, n, r, a, b) }
            }
            unsafe fn rng_gaussian(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                mean: Self,
                sigma: Self,
            ) -> c_int {
                unsafe { sys::$gaussian(method, stream, n, r, mean, sigma) }
            }
            unsafe fn rng_exponential(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                displacement: Self,
                beta: Self,
            ) -> c_int {
                unsafe { sys::$exp(method, stream, n, r, displacement, beta) }
            }
            unsafe fn rng_lognormal(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                mean: Self,
                sigma: Self,
                displacement: Self,
                scale: Self,
            ) -> c_int {
                unsafe { sys::$logn(method, stream, n, r, mean, sigma, displacement, scale) }
            }
            unsafe fn rng_cauchy(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                displacement: Self,
                scale: Self,
            ) -> c_int {
                unsafe { sys::$cauchy(method, stream, n, r, displacement, scale) }
            }
            unsafe fn rng_weibull(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                alpha: Self,
                displacement: Self,
                beta: Self,
            ) -> c_int {
                unsafe { sys::$weibull(method, stream, n, r, alpha, displacement, beta) }
            }
            unsafe fn rng_gamma(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                alpha: Self,
                displacement: Self,
                beta: Self,
            ) -> c_int {
                unsafe { sys::$gamma(method, stream, n, r, alpha, displacement, beta) }
            }
            unsafe fn rng_beta(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                p: Self,
                q: Self,
                displacement: Self,
                scale: Self,
            ) -> c_int {
                unsafe { sys::$beta(method, stream, n, r, p, q, displacement, scale) }
            }
            unsafe fn rng_gumbel(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                displacement: Self,
                scale: Self,
            ) -> c_int {
                unsafe { sys::$gumbel(method, stream, n, r, displacement, scale) }
            }
            unsafe fn rng_laplace(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                displacement: Self,
                scale: Self,
            ) -> c_int {
                unsafe { sys::$laplace(method, stream, n, r, displacement, scale) }
            }
            unsafe fn rng_rayleigh(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                displacement: Self,
                scale: Self,
            ) -> c_int {
                unsafe { sys::$rayleigh(method, stream, n, r, displacement, scale) }
            }
            unsafe fn rng_chi_square(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                ndf: c_int,
            ) -> c_int {
                unsafe { sys::$chi_square(method, stream, n, r, ndf) }
            }
            unsafe fn rng_gaussian_mv(
                method: MKL_INT,
                stream: VSLStreamStatePtr,
                n: onemkl_sys::MKL_INT,
                r: *mut Self,
                dimen: MKL_INT,
                mstorage: MKL_INT,
                mean: *const Self,
                cov_factor: *const Self,
            ) -> c_int {
                unsafe { sys::$gmv(method, stream, n, r, dimen, mstorage, mean, cov_factor) }
            }
        }
    };
}

impl_rng_float!(
    f32,
    uniform = vsRngUniform,
    gaussian = vsRngGaussian,
    exponential = vsRngExponential,
    lognormal = vsRngLognormal,
    cauchy = vsRngCauchy,
    weibull = vsRngWeibull,
    gamma = vsRngGamma,
    beta = vsRngBeta,
    gumbel = vsRngGumbel,
    laplace = vsRngLaplace,
    rayleigh = vsRngRayleigh,
    chi_square = vsRngChiSquare,
    gaussian_mv = vsRngGaussianMV,
);

impl_rng_float!(
    f64,
    uniform = vdRngUniform,
    gaussian = vdRngGaussian,
    exponential = vdRngExponential,
    lognormal = vdRngLognormal,
    cauchy = vdRngCauchy,
    weibull = vdRngWeibull,
    gamma = vdRngGamma,
    beta = vdRngBeta,
    gumbel = vdRngGumbel,
    laplace = vdRngLaplace,
    rayleigh = vdRngRayleigh,
    chi_square = vdRngChiSquare,
    gaussian_mv = vdRngGaussianMV,
);

#[inline]
fn check_vsl(status: c_int) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::VslStatus(status))
    }
}

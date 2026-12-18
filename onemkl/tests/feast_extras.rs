// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "feast")]

//! Verify FEAST CSR, banded, and generalized (dense and CSR) variants.

use approx::assert_abs_diff_eq;
use num_complex::Complex64;

use onemkl::UpLo;
use onemkl::feast::{
    eigh_complex_banded, eigh_complex_csr, eigh_real_banded, eigh_real_csr,
    gen_eigh_complex_banded, gen_eigh_complex_csr, gen_eigh_complex_dense, gen_eigh_real_banded,
    gen_eigh_real_csr, gen_eigh_real_dense,
};
use onemkl_sys::MKL_INT;

#[test]
fn real_csr_diagonal() {
    // diag(1, 2, 5) in 1-based CSR upper triangle.
    let isa = vec![1, 2, 3, 4];
    let jsa = vec![1, 2, 3];
    let sa = vec![1.0_f64, 2.0, 5.0];
    let res = eigh_real_csr::<f64>(UpLo::Upper, 3, &sa, &isa, &jsa, 1.5, 4.5, 3).unwrap();
    assert_eq!(res.m, 1);
    assert_abs_diff_eq!(res.eigenvalues[0], 2.0, epsilon = 1e-8);
}

#[test]
fn complex_csr_hermitian() {
    // Hermitian [[2, 1+i], [1-i, 3]] — eigenvalues 1 and 4.
    // 1-based upper-triangular CSR.
    let isa = vec![1, 3, 4];
    let jsa = vec![1, 2, 2];
    let sa = vec![
        Complex64::new(2.0, 0.0),
        Complex64::new(1.0, 1.0),
        Complex64::new(3.0, 0.0),
    ];
    let res = eigh_complex_csr::<Complex64>(UpLo::Upper, 2, &sa, &isa, &jsa, 0.5, 1.5, 2).unwrap();
    assert_eq!(res.m, 1);
    assert_abs_diff_eq!(res.eigenvalues[0], 1.0, epsilon = 1e-8);
}

#[test]
fn real_banded_tridiagonal() {
    // Symmetric tridiagonal A:
    //   [[2, -1, 0],
    //    [-1, 2, -1],
    //    [ 0, -1, 2]]
    // Eigenvalues: 2 - sqrt(2), 2, 2 + sqrt(2) ≈ 0.586, 2.0, 3.414.
    // kla = 1 (one super-diagonal). LAPACK upper band format,
    // column-major, lda = kla + 1 = 2:
    //   col 0: [unused,         a(0,0)=2]   → [_, 2]
    //   col 1: [a(0,1)=-1,      a(1,1)=2]   → [-1, 2]
    //   col 2: [a(1,2)=-1,      a(2,2)=2]   → [-1, 2]
    let kla = 1;
    let lda = kla + 1; // 2
    let a = vec![
        0.0_f64, 2.0, // col 0
        -1.0, 2.0, // col 1
        -1.0, 2.0, // col 2
    ];
    let res = eigh_real_banded::<f64>(UpLo::Upper, 3, kla, &a, lda, 1.5, 2.5, 3).unwrap();
    assert_eq!(res.m, 1);
    assert_abs_diff_eq!(res.eigenvalues[0], 2.0, epsilon = 1e-8);
}

#[test]
fn complex_banded_hermitian() {
    // Hermitian [[2, 1+i], [1-i, 3]] in band format with kla = 1, upper.
    // For UPPER format with band size kla=1:
    //   row 0 (super-diagonal): a(1,2) = 1+i
    //   row 1 (diagonal):       a(1,1)=2, a(2,2)=3
    // Stored column-major: col 0 = [unused, 2], col 1 = [1+i, 3].
    let kla = 1;
    let lda = kla + 1; // 2
    let a = vec![
        Complex64::new(0.0, 0.0), // unused (super-diagonal of column 0)
        Complex64::new(2.0, 0.0), // diagonal (1,1)
        Complex64::new(1.0, 1.0), // super-diagonal (1,2)
        Complex64::new(3.0, 0.0), // diagonal (2,2)
    ];
    let res = eigh_complex_banded::<Complex64>(UpLo::Upper, 2, kla, &a, lda, 0.5, 1.5, 2).unwrap();
    assert_eq!(res.m, 1);
    assert_abs_diff_eq!(res.eigenvalues[0], 1.0, epsilon = 1e-8);
}

#[test]
fn real_generalized_dense() {
    // A = diag(2, 8); B = diag(1, 4).
    // A x = λ B x → λ = a_ii / b_ii = 2, 2.
    // Range [1.5, 2.5] → both eigenvalues fall in range.
    let a = vec![2.0_f64, 0.0, 0.0, 8.0];
    let b = vec![1.0_f64, 0.0, 0.0, 4.0];
    let res = gen_eigh_real_dense::<f64>(UpLo::Upper, 2, &a, 2, &b, 2, 1.5, 2.5, 2).unwrap();
    assert_eq!(res.m, 2);
    assert_abs_diff_eq!(res.eigenvalues[0], 2.0, epsilon = 1e-8);
    assert_abs_diff_eq!(res.eigenvalues[1], 2.0, epsilon = 1e-8);
}

#[test]
fn complex_generalized_dense() {
    // A = diag(2, 8); B = diag(1, 4) — same trick, complex storage.
    let a = vec![
        Complex64::new(2.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(8.0, 0.0),
    ];
    let b = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(4.0, 0.0),
    ];
    let res =
        gen_eigh_complex_dense::<Complex64>(UpLo::Upper, 2, &a, 2, &b, 2, 1.5, 2.5, 2).unwrap();
    assert_eq!(res.m, 2);
    assert_abs_diff_eq!(res.eigenvalues[0], 2.0, epsilon = 1e-8);
    assert_abs_diff_eq!(res.eigenvalues[1], 2.0, epsilon = 1e-8);
}

/// Values, row pointer and column indices of a 1-based CSR matrix.
type Csr = (Vec<f64>, Vec<MKL_INT>, Vec<MKL_INT>);

/// 1-based upper-triangle CSR of the 3x3 tridiagonal `[-1, 2, -1]`
/// matrix (eigenvalues `2 - √2`, `2`, `2 + √2`) and of `B = 2 I`.
fn tridiagonal_and_two_identity() -> (Csr, Csr) {
    let a = (
        vec![2.0, -1.0, 2.0, -1.0, 2.0],
        vec![1, 3, 5, 6],
        vec![1, 2, 2, 3, 3],
    );
    let b = (vec![2.0, 2.0, 2.0], vec![1, 2, 3, 4], vec![1, 2, 3]);
    (a, b)
}

#[test]
fn real_generalized_csr() {
    // A x = λ (2 I) x → λ = (2 - √2) / 2, 1, (2 + √2) / 2, ascending.
    let ((sa, isa, jsa), (sb, isb, jsb)) = tridiagonal_and_two_identity();

    let one = gen_eigh_real_csr::<f64>(
        UpLo::Upper,
        3,
        &sa,
        &isa,
        &jsa,
        &sb,
        &isb,
        &jsb,
        0.9,
        1.1,
        3,
    )
    .unwrap();
    assert_eq!(one.m, 1);
    assert_abs_diff_eq!(one.eigenvalues[0], 1.0, epsilon = 1e-8);

    let all = gen_eigh_real_csr::<f64>(
        UpLo::Upper,
        3,
        &sa,
        &isa,
        &jsa,
        &sb,
        &isb,
        &jsb,
        0.0,
        2.0,
        3,
    )
    .unwrap();
    assert_eq!(all.m, 3);
    assert_eq!(all.eigenvectors.len(), 3 * 3);
    let half_root_two = core::f64::consts::SQRT_2 / 2.0;
    assert_abs_diff_eq!(all.eigenvalues[0], 1.0 - half_root_two, epsilon = 1e-8);
    assert_abs_diff_eq!(all.eigenvalues[1], 1.0, epsilon = 1e-8);
    assert_abs_diff_eq!(all.eigenvalues[2], 1.0 + half_root_two, epsilon = 1e-8);
}

#[test]
fn real_generalized_csr_subspace_too_small_is_an_error() {
    // Three eigenvalues in the interval, a subspace of one: FEAST reports
    // info = 3 and the wrapper returns it instead of unusable values.
    let ((sa, isa, jsa), (sb, isb, jsb)) = tridiagonal_and_two_identity();
    let err = gen_eigh_real_csr::<f64>(
        UpLo::Upper,
        3,
        &sa,
        &isa,
        &jsa,
        &sb,
        &isb,
        &jsb,
        0.0,
        2.0,
        1,
    )
    .unwrap_err();
    assert!(
        matches!(err, onemkl::Error::LapackComputationFailure { info: 3 }),
        "{err:?}"
    );
}

#[test]
fn real_generalized_csr_rejects_malformed_b() {
    let ((sa, isa, jsa), (sb, _, jsb)) = tridiagonal_and_two_identity();
    // The row pointer of B ends past its three stored entries.
    let isb: Vec<MKL_INT> = vec![1, 2, 3, 40];
    assert!(
        gen_eigh_real_csr::<f64>(
            UpLo::Upper,
            3,
            &sa,
            &isa,
            &jsa,
            &sb,
            &isb,
            &jsb,
            0.0,
            2.0,
            3
        )
        .is_err()
    );
    // A row pointer of the wrong length.
    let isb: Vec<MKL_INT> = vec![1, 2, 3];
    assert!(
        gen_eigh_real_csr::<f64>(
            UpLo::Upper,
            3,
            &sa,
            &isa,
            &jsa,
            &sb,
            &isb,
            &jsb,
            0.0,
            2.0,
            3
        )
        .is_err()
    );
}

#[test]
fn complex_generalized_csr() {
    // Hermitian A = [[2, 1+i], [1-i, 3]] (eigenvalues 1 and 4), B = 2 I:
    // λ = 0.5 and 2. 1-based upper-triangular CSR.
    let isa = vec![1, 3, 4];
    let jsa = vec![1, 2, 2];
    let sa = vec![
        Complex64::new(2.0, 0.0),
        Complex64::new(1.0, 1.0),
        Complex64::new(3.0, 0.0),
    ];
    let isb = vec![1, 2, 3];
    let jsb = vec![1, 2];
    let sb = vec![Complex64::new(2.0, 0.0), Complex64::new(2.0, 0.0)];
    let res = gen_eigh_complex_csr::<Complex64>(
        UpLo::Upper,
        2,
        &sa,
        &isa,
        &jsa,
        &sb,
        &isb,
        &jsb,
        0.0,
        3.0,
        2,
    )
    .unwrap();
    assert_eq!(res.m, 2);
    assert_abs_diff_eq!(res.eigenvalues[0], 0.5, epsilon = 1e-8);
    assert_abs_diff_eq!(res.eigenvalues[1], 2.0, epsilon = 1e-8);
}

#[test]
fn real_generalized_banded() {
    // A = tridiag(-1, 2, -1) (kla = 1, upper band), B = 2 I (klb = 0):
    // λ = (2 - √2) / 2, 1, (2 + √2) / 2.
    let a = vec![0.0_f64, 2.0, -1.0, 2.0, -1.0, 2.0];
    let b = vec![0.0_f64, 2.0, 0.0, 2.0, 0.0, 2.0];
    let res = gen_eigh_real_banded::<f64>(UpLo::Upper, 3, 1, &a, 2, 1, &b, 2, 0.9, 1.1, 3).unwrap();
    assert_eq!(res.m, 1);
    assert_abs_diff_eq!(res.eigenvalues[0], 1.0, epsilon = 1e-8);
}

#[test]
fn complex_generalized_banded() {
    // Hermitian [[2, 1+i], [1-i, 3]] (eigenvalues 1 and 4) with B = 2 I:
    // λ = 0.5 and 2.
    let a = vec![
        Complex64::new(0.0, 0.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(1.0, 1.0),
        Complex64::new(3.0, 0.0),
    ];
    let z = Complex64::new(0.0, 0.0);
    let d = Complex64::new(2.0, 0.0);
    let b = vec![z, d, z, d];
    let res = gen_eigh_complex_banded::<Complex64>(UpLo::Upper, 2, 1, &a, 2, 1, &b, 2, 1.5, 2.5, 2)
        .unwrap();
    assert_eq!(res.m, 1);
    assert_abs_diff_eq!(res.eigenvalues[0], 2.0, epsilon = 1e-8);
}

#[test]
fn generalized_banded_rejects_bad_arguments() {
    let a = vec![0.0_f64, 2.0, -1.0, 2.0, -1.0, 2.0];
    let b = vec![2.0_f64, 2.0, 2.0];
    // B buffer shorter than ldb * n.
    assert!(
        gen_eigh_real_banded::<f64>(UpLo::Upper, 3, 1, &a, 2, 0, &b[..2], 1, 0.9, 1.1, 3).is_err()
    );
    // klb = 0 (MKL raises SIGFPE on it) is rejected before the call.
    assert!(gen_eigh_real_banded::<f64>(UpLo::Upper, 3, 1, &a, 2, 0, &b, 1, 0.9, 1.1, 3).is_err());
    // klb >= n.
    assert!(gen_eigh_real_banded::<f64>(UpLo::Upper, 3, 1, &a, 2, 3, &b, 4, 0.9, 1.1, 3).is_err());
    // ldb < klb + 1.
    assert!(gen_eigh_real_banded::<f64>(UpLo::Upper, 3, 1, &a, 2, 1, &b, 1, 0.9, 1.1, 3).is_err());
}

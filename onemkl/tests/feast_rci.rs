// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "feast")]

//! Drive the FEAST reverse-communication interface with hand-written dense
//! linear algebra and check the eigenvalues against known values.

use approx::assert_abs_diff_eq;
use num_complex::Complex64;

use onemkl::feast::rci::{FeastRciAction, FeastRciSession};

/// Solves `M Y = rhs` in place (`n x n` complex `m`, `columns` right-hand
/// sides) by Gaussian elimination with partial pivoting.
fn solve(n: usize, m: &[Complex64], rhs: &mut [Complex64], columns: usize) {
    let mut a = m.to_vec();
    let mut b = rhs[..n * columns].to_vec();
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[i + k * n].norm().total_cmp(&a[j + k * n].norm()))
            .unwrap();
        if p != k {
            for c in 0..n {
                a.swap(k + c * n, p + c * n);
            }
            for c in 0..columns {
                b.swap(k + c * n, p + c * n);
            }
        }
        for i in k + 1..n {
            let f = a[i + k * n] / a[k + k * n];
            for c in k..n {
                let t = a[k + c * n];
                a[i + c * n] -= f * t;
            }
            for c in 0..columns {
                let t = b[k + c * n];
                b[i + c * n] -= f * t;
            }
        }
    }
    for c in 0..columns {
        for k in (0..n).rev() {
            let mut v = b[k + c * n];
            for j in k + 1..n {
                v -= a[k + j * n] * b[j + c * n];
            }
            b[k + c * n] = v / a[k + k * n];
        }
    }
    rhs[..n * columns].copy_from_slice(&b);
}

fn pencil(
    n: usize,
    a: &[Complex64],
    b: &[Complex64],
    ze: Complex64,
    adjoint: bool,
) -> Vec<Complex64> {
    let mut m: Vec<Complex64> = (0..n * n).map(|i| ze * b[i] - a[i]).collect();
    if adjoint {
        let mut t = m.clone();
        for r in 0..n {
            for c in 0..n {
                t[r + c * n] = m[c + r * n].conj();
            }
        }
        m = t;
    }
    m
}

fn matmul_cols<T: Copy>(
    n: usize,
    mat: &[Complex64],
    src: &[T],
    dst: &mut [T],
    columns: usize,
    to: impl Fn(T) -> Complex64,
    from: impl Fn(Complex64) -> T,
) {
    for c in 0..columns {
        for r in 0..n {
            let mut v = Complex64::new(0.0, 0.0);
            for k in 0..n {
                v += mat[r + k * n] * to(src[k + c * n]);
            }
            dst[r + c * n] = from(v);
        }
    }
}

#[test]
fn real_symmetric_generalized_rci() {
    // A = tridiag(-1, 2, -1), B = 2 I: lambda = (2 - sqrt 2) / 2, 1, (2 + sqrt 2) / 2.
    let n = 3;
    let c = |x: f64| Complex64::new(x, 0.0);
    let a: Vec<Complex64> = [2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0]
        .map(c)
        .to_vec();
    let b: Vec<Complex64> = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0]
        .map(c)
        .to_vec();
    let mut s = FeastRciSession::<f64>::new(n, 0.1, 1.2, 3).unwrap();
    let mut steps = 0;
    loop {
        steps += 1;
        assert!(steps < 10_000, "RCI loop did not end");
        match s.step().unwrap() {
            FeastRciAction::Done => break,
            FeastRciAction::Factorize { .. } => {}
            FeastRciAction::Solve { ze, rhs, columns } => solve(
                n,
                &pencil(n, &a, &b, Complex64::new(ze.re, ze.im), false),
                rhs,
                columns,
            ),
            FeastRciAction::MultiplyA { src, dst, columns } => {
                matmul_cols(n, &a, src, dst, columns, c, |z| z.re)
            }
            FeastRciAction::MultiplyB { src, dst, columns } => {
                matmul_cols(n, &b, src, dst, columns, c, |z| z.re)
            }
            _ => panic!("unexpected action for a real problem"),
        }
    }
    let res = s.finish().unwrap();
    assert_eq!(res.m, 2);
    assert_abs_diff_eq!(
        res.eigenvalues[0],
        (2.0 - 2.0_f64.sqrt()) / 2.0,
        epsilon = 1e-8
    );
    assert_abs_diff_eq!(res.eigenvalues[1], 1.0, epsilon = 1e-8);
}

#[test]
fn complex_hermitian_standard_rci() {
    // Hermitian [[2, 1+i], [1-i, 3]] (eigenvalues 1 and 4), B = I.
    let n = 2;
    let z = Complex64::new;
    // Column-major.
    let a = vec![z(2.0, 0.0), z(1.0, -1.0), z(1.0, 1.0), z(3.0, 0.0)];
    let b = vec![z(1.0, 0.0), z(0.0, 0.0), z(0.0, 0.0), z(1.0, 0.0)];
    let mut s = FeastRciSession::<Complex64>::new(n, 0.5, 2.5, 2).unwrap();
    let mut steps = 0;
    loop {
        steps += 1;
        assert!(steps < 10_000, "RCI loop did not end");
        match s.step().unwrap() {
            FeastRciAction::Done => break,
            FeastRciAction::Factorize { .. } | FeastRciAction::FactorizeAdjoint { .. } => {}
            FeastRciAction::Solve { ze, rhs, columns } => {
                solve(n, &pencil(n, &a, &b, ze, false), rhs, columns)
            }
            FeastRciAction::SolveAdjoint { ze, rhs, columns } => {
                solve(n, &pencil(n, &a, &b, ze, true), rhs, columns)
            }
            FeastRciAction::MultiplyA { src, dst, columns } => {
                matmul_cols(n, &a, src, dst, columns, |x| x, |x| x)
            }
            FeastRciAction::MultiplyB { src, dst, columns } => {
                matmul_cols(n, &b, src, dst, columns, |x| x, |x| x)
            }
        }
    }
    let res = s.finish().unwrap();
    assert_eq!(res.m, 1);
    assert_abs_diff_eq!(res.eigenvalues[0], 1.0, epsilon = 1e-8);
}

#[test]
fn rci_rejects_bad_arguments() {
    assert!(FeastRciSession::<f64>::new(0, 0.0, 1.0, 1).is_err());
    assert!(FeastRciSession::<f64>::new(3, 0.0, 1.0, 4).is_err());
    assert!(FeastRciSession::<f64>::new(3, 1.0, 1.0, 2).is_err());
    let s = FeastRciSession::<f64>::new(3, 0.0, 1.0, 2).unwrap();
    assert!(s.finish().is_err());
}

// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "dss")]

//! Verify DSS direct sparse solver wrappers.

use approx::assert_abs_diff_eq;

use num_complex::Complex64;
use onemkl::dss::{Definite, Dss, IndexBase, Ordering, SolveOptions, SolveStep, Symmetry};

#[test]
fn solve_real_3x3_spd() {
    // SPD matrix:
    //   [[ 4, -1,  0],
    //    [-1,  4, -1],
    //    [ 0, -1,  4]]
    // 1-based CSR upper triangle (DSS convention for symmetric):
    let row_ptr = vec![1, 3, 5, 6];
    let col_idx = vec![1, 2, 2, 3, 3];
    let values = vec![4.0_f64, -1.0, 4.0, -1.0, 4.0];

    let mut dss = Dss::<f64>::new().unwrap();
    dss.define_structure(
        Symmetry::Symmetric,
        3,
        3,
        &row_ptr,
        &col_idx,
        IndexBase::One,
    )
    .unwrap();
    dss.reorder().unwrap();
    dss.factor_real(Definite::PositiveDefinite, &values)
        .unwrap();

    // x_true = [1, 1, 1] → b = A * x = [3, 2, 3]
    let b = vec![3.0_f64, 2.0, 3.0];
    let mut x = vec![0.0_f64; 3];
    dss.solve_real(&b, 1, &mut x).unwrap();
    assert_abs_diff_eq!(x[0], 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[1], 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[2], 1.0, epsilon = 1e-10);
}

#[test]
fn solve_two_rhs() {
    let row_ptr = vec![1, 3, 5, 6];
    let col_idx = vec![1, 2, 2, 3, 3];
    let values = vec![4.0_f64, -1.0, 4.0, -1.0, 4.0];

    let mut dss = Dss::<f64>::new().unwrap();
    dss.define_structure(
        Symmetry::Symmetric,
        3,
        3,
        &row_ptr,
        &col_idx,
        IndexBase::One,
    )
    .unwrap();
    dss.reorder().unwrap();
    dss.factor_real(Definite::PositiveDefinite, &values)
        .unwrap();

    // Two RHS, column-major.
    // X_true = [[1, 2], [1, 2], [1, 2]]
    // B = A * X_true = [[3, 6], [2, 4], [3, 6]]
    let b = vec![3.0_f64, 2.0, 3.0, 6.0, 4.0, 6.0];
    let mut x = vec![0.0_f64; 6];
    dss.solve_real(&b, 2, &mut x).unwrap();
    assert_abs_diff_eq!(x[0], 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[1], 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[2], 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[3], 2.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[4], 2.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[5], 2.0, epsilon = 1e-10);
}

#[test]
fn statistics_after_factor() {
    // Tridiagonal: tridiag(-1, 4, -1); determinant of 3x3 case is
    // 4 * (4*4 - 1) - (-1) * (-4 - 0) = 4*15 - 4 = 56.
    //
    // 1-based upper-triangular CSR.
    let row_ptr = vec![1, 3, 5, 6];
    let col_idx = vec![1, 2, 2, 3, 3];
    let values = vec![4.0_f64, -1.0, 4.0, -1.0, 4.0];

    let mut dss = Dss::<f64>::new().unwrap();
    dss.define_structure(
        Symmetry::Symmetric,
        3,
        3,
        &row_ptr,
        &col_idx,
        IndexBase::One,
    )
    .unwrap();
    dss.reorder().unwrap();
    dss.factor_real(Definite::Indefinite, &values).unwrap();

    // Time / memory / flops are non-negative but otherwise environment-dependent.
    assert!(dss.factor_time().unwrap() >= 0.0);
    assert!(dss.peak_memory_kb().unwrap() >= 0.0);
    assert!(dss.factor_memory_kb().unwrap() >= 0.0);
    assert!(dss.flops().unwrap() >= 0.0);

    let det = dss.determinant().unwrap();
    let recovered = det.mantissa * 10.0_f64.powf(det.pow);
    assert_abs_diff_eq!(recovered, 56.0, epsilon = 1e-8);
}

#[test]
fn inertia_for_indefinite_matrix() {
    // Tridiagonal mostly-positive matrix that is still indefinite. Use
    // diag(2, 0, -3) connected via small off-diagonals so DSS doesn't
    // shortcut to a diagonal-matrix path.
    //   [[ 2,  1,  0],
    //    [ 1,  0,  1],
    //    [ 0,  1, -3]]
    // Eigenvalues are roughly { 2.30, -3.13, -0.17 } → 1 positive, 2 negative.
    let row_ptr = vec![1, 3, 5, 6];
    let col_idx = vec![1, 2, 2, 3, 3];
    let values = vec![2.0_f64, 1.0, 0.0, 1.0, -3.0];

    let mut dss = Dss::<f64>::new().unwrap();
    dss.define_structure(
        Symmetry::Symmetric,
        3,
        3,
        &row_ptr,
        &col_idx,
        IndexBase::One,
    )
    .unwrap();
    dss.reorder().unwrap();
    dss.factor_real(Definite::Indefinite, &values).unwrap();

    let inertia = dss.inertia().unwrap();
    assert_eq!(inertia.positive + inertia.negative + inertia.zero, 3);
    assert_eq!(inertia.positive, 1);
    assert_eq!(inertia.negative, 2);
    assert_eq!(inertia.zero, 0);
}

fn spd_dss() -> Dss<f64> {
    let row_ptr = vec![1, 3, 5, 6];
    let col_idx = vec![1, 2, 2, 3, 3];
    let mut dss = Dss::<f64>::new().unwrap();
    dss.define_structure(
        Symmetry::Symmetric,
        3,
        3,
        &row_ptr,
        &col_idx,
        IndexBase::One,
    )
    .unwrap();
    dss
}

#[test]
fn every_ordering_gives_the_same_solution() {
    let values = vec![4.0_f64, -1.0, 4.0, -1.0, 4.0];
    let b = vec![3.0_f64, 2.0, 3.0];
    for ordering in [
        Ordering::Auto,
        Ordering::Option1,
        Ordering::Metis,
        Ordering::MetisOpenMp,
    ] {
        let mut dss = spd_dss();
        dss.reorder_with(ordering).unwrap();
        dss.factor_real(Definite::PositiveDefinite, &values)
            .unwrap();
        let mut x = vec![0.0_f64; 3];
        dss.solve_real(&b, 1, &mut x).unwrap();
        for v in &x {
            assert_abs_diff_eq!(*v, 1.0, epsilon = 1e-10);
        }
    }
}

#[test]
fn user_permutation_and_bad_length() {
    let values = vec![4.0_f64, -1.0, 4.0, -1.0, 4.0];
    let b = vec![3.0_f64, 2.0, 3.0];
    let mut dss = spd_dss();
    assert!(dss.reorder_with_permutation(&[1, 2]).is_err());
    dss.reorder_with_permutation(&[3, 2, 1]).unwrap();
    dss.factor_real(Definite::PositiveDefinite, &values)
        .unwrap();
    let mut x = vec![0.0_f64; 3];
    dss.solve_real(&b, 1, &mut x).unwrap();
    for v in &x {
        assert_abs_diff_eq!(*v, 1.0, epsilon = 1e-10);
    }
}

#[test]
fn refinement_flag_and_transpose_solve() {
    // A = [[2,1,0],[0,3,1],[1,0,4]] (non-symmetric), 1-based CSR.
    let row_ptr = vec![1, 3, 5, 7];
    let col_idx = vec![1, 2, 2, 3, 1, 3];
    let values = vec![2.0_f64, 1.0, 3.0, 1.0, 1.0, 4.0];
    let mut dss = Dss::<f64>::new().unwrap();
    dss.define_structure(
        Symmetry::NonSymmetric,
        3,
        3,
        &row_ptr,
        &col_idx,
        IndexBase::One,
    )
    .unwrap();
    dss.reorder().unwrap();
    dss.factor_real(Definite::Indefinite, &values).unwrap();

    // x = [1, 2, 3]: A x = [4, 9, 13], A^T x = [5, 7, 14].
    for refinement in [None, Some(true), Some(false)] {
        let mut x = vec![0.0_f64; 3];
        let opts = SolveOptions {
            refinement,
            transpose: false,
        };
        dss.solve_real_with(opts, &[4.0, 9.0, 13.0], 1, &mut x)
            .unwrap();
        assert_abs_diff_eq!(x[0], 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(x[1], 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(x[2], 3.0, epsilon = 1e-10);
    }
    let mut x = vec![0.0_f64; 3];
    let opts = SolveOptions {
        refinement: None,
        transpose: true,
    };
    dss.solve_real_with(opts, &[5.0, 7.0, 14.0], 1, &mut x)
        .unwrap();
    assert_abs_diff_eq!(x[0], 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[1], 2.0, epsilon = 1e-10);
    assert_abs_diff_eq!(x[2], 3.0, epsilon = 1e-10);
}

const STEPS: [SolveStep; 3] = [SolveStep::Forward, SolveStep::Diagonal, SolveStep::Backward];

/// Forward, diagonal and backward in turn must equal the full solve.
fn check_steps(
    symmetry: Symmetry,
    definite: Definite,
    row_ptr: &[onemkl_sys::MKL_INT],
    col_idx: &[onemkl_sys::MKL_INT],
    values: &[f64],
    b: &[f64],
    tolerance: f64,
) {
    let mut dss = Dss::<f64>::new().unwrap();
    dss.define_structure(symmetry, 3, 3, row_ptr, col_idx, IndexBase::One)
        .unwrap();
    dss.reorder().unwrap();
    dss.factor_real(definite, values).unwrap();
    let nrhs = (b.len() / 3) as onemkl_sys::MKL_INT;
    let mut full = vec![0.0_f64; b.len()];
    dss.solve_real(b, nrhs, &mut full).unwrap();
    let mut cur = b.to_vec();
    for step in STEPS {
        let mut next = vec![0.0_f64; b.len()];
        dss.solve_real_step(step, &cur, nrhs, &mut next).unwrap();
        cur = next;
    }
    for (a, f) in cur.iter().zip(&full) {
        assert_abs_diff_eq!(*a, *f, epsilon = tolerance);
    }
}

#[test]
fn partial_solves_compose_spd() {
    check_steps(
        Symmetry::Symmetric,
        Definite::PositiveDefinite,
        &[1, 3, 5, 6],
        &[1, 2, 2, 3, 3],
        &[4.0, -1.0, 4.0, -1.0, 4.0],
        &[3.0, 2.0, 3.0],
        1e-10,
    );
}

#[test]
fn partial_solves_compose_indefinite() {
    check_steps(
        Symmetry::Symmetric,
        Definite::Indefinite,
        &[1, 3, 5, 6],
        &[1, 2, 2, 3, 3],
        &[2.0, 1.0, 0.0, 1.0, -3.0],
        &[1.0, 2.0, 3.0],
        1e-10,
    );
}

#[test]
fn partial_solves_compose_non_symmetric() {
    check_steps(
        Symmetry::NonSymmetric,
        Definite::Indefinite,
        &[1, 3, 5, 7],
        &[1, 2, 2, 3, 1, 3],
        &[2.0, 1.0, 3.0, 1.0, 1.0, 4.0],
        // Two right-hand sides, column-major.
        &[4.0, 9.0, 13.0, 3.0, -1.0, 2.0],
        1e-10,
    );
}

/// Zero diagonal with strong off-diagonals. Here the steps are less accurate
/// than the full solve: on oneMKL 2026.2 the intermediate values reach about
/// 4e8 and the composed result is off by about 1.2e-7.
#[test]
fn partial_solves_compose_zero_diagonal() {
    check_steps(
        Symmetry::Symmetric,
        Definite::Indefinite,
        &[1, 4, 6, 7],
        &[1, 2, 3, 2, 3, 3],
        &[0.0, 2.0, 1.0, 0.0, 1.0, 0.0],
        &[1.0, 2.0, 3.0],
        1e-6,
    );
}

#[test]
fn partial_solves_compose_complex() {
    let c = Complex64::new;
    let mut dss = Dss::<Complex64>::new().unwrap();
    dss.define_structure(
        Symmetry::NonSymmetricComplex,
        2,
        2,
        &[1, 3, 4],
        &[1, 2, 2],
        IndexBase::One,
    )
    .unwrap();
    dss.reorder().unwrap();
    dss.factor_complex(
        Definite::Indefinite,
        &[c(2.0, 1.0), c(1.0, -1.0), c(3.0, 2.0)],
    )
    .unwrap();
    // x = [1, i] gives b = [(2+i) + (1-i)i, (3+2i)i] = [3+2i, -2+3i].
    let mut cur = vec![c(3.0, 2.0), c(-2.0, 3.0)];
    for step in STEPS {
        let mut next = vec![c(0.0, 0.0); 2];
        dss.solve_complex_step(step, &cur, 1, &mut next).unwrap();
        cur = next;
    }
    assert_abs_diff_eq!(cur[0].re, 1.0, epsilon = 1e-10);
    assert_abs_diff_eq!(cur[0].im, 0.0, epsilon = 1e-10);
    assert_abs_diff_eq!(cur[1].re, 0.0, epsilon = 1e-10);
    assert_abs_diff_eq!(cur[1].im, 1.0, epsilon = 1e-10);
}

/// Both step methods refuse a structure of the other number type. The
/// structure is defined first, so the refusal comes from the type check.
#[test]
fn partial_solves_reject_the_wrong_number_type() {
    let row_ptr = [1, 2, 3];
    let col_idx = [1, 2];

    let mut cplx = Dss::<Complex64>::new().unwrap();
    cplx.define_structure(
        Symmetry::NonSymmetric,
        2,
        2,
        &row_ptr,
        &col_idx,
        IndexBase::One,
    )
    .unwrap();
    let b = [Complex64::new(1.0, 0.0); 2];
    let mut x = b;
    let err = cplx
        .solve_complex_step(SolveStep::Forward, &b, 1, &mut x)
        .unwrap_err();
    assert!(err.to_string().contains("real Symmetry"), "{err}");

    let mut real = Dss::<f64>::new().unwrap();
    real.define_structure(
        Symmetry::NonSymmetricComplex,
        2,
        2,
        &row_ptr,
        &col_idx,
        IndexBase::One,
    )
    .unwrap();
    let b = [1.0_f64; 2];
    let mut x = b;
    let err = real
        .solve_real_step(SolveStep::Forward, &b, 1, &mut x)
        .unwrap_err();
    assert!(err.to_string().contains("complex Symmetry"), "{err}");

    let mut short = [0.0_f64; 2];
    assert!(
        spd_dss()
            .solve_real_step(SolveStep::Forward, &[1.0, 2.0, 3.0], 1, &mut short)
            .is_err()
    );
}

#[test]
fn complex_transpose_and_conjugate_transpose_solves() {
    let c = Complex64::new;
    // A = [[2+i, 1-i], [0, 3+2i]], x = [1, i] and [i, 1] (column-major).
    let mut dss = Dss::<Complex64>::new().unwrap();
    dss.define_structure(
        Symmetry::NonSymmetricComplex,
        2,
        2,
        &[1, 3, 4],
        &[1, 2, 2],
        IndexBase::One,
    )
    .unwrap();
    dss.reorder().unwrap();
    dss.factor_complex(
        Definite::Indefinite,
        &[c(2.0, 1.0), c(1.0, -1.0), c(3.0, 2.0)],
    )
    .unwrap();
    let want = [c(1.0, 0.0), c(0.0, 1.0), c(0.0, 1.0), c(1.0, 0.0)];
    let check = |x: &[Complex64]| {
        for (got, want) in x.iter().zip(&want) {
            assert_abs_diff_eq!(got.re, want.re, epsilon = 1e-10);
            assert_abs_diff_eq!(got.im, want.im, epsilon = 1e-10);
        }
    };
    let transposed = SolveOptions {
        transpose: true,
        ..Default::default()
    };
    let mut x = [c(0.0, 0.0); 4];

    // A^T x
    let b = [c(2.0, 1.0), c(-1.0, 2.0), c(-1.0, 2.0), c(4.0, 3.0)];
    dss.solve_complex_with(transposed, &b, 2, &mut x).unwrap();
    check(&x);

    // A^H x
    let b = [c(2.0, -1.0), c(3.0, 4.0), c(1.0, 2.0), c(2.0, -1.0)];
    for refinement in [None, Some(true), Some(false)] {
        let options = SolveOptions {
            refinement,
            ..Default::default()
        };
        x = [c(0.0, 0.0); 4];
        dss.solve_complex_conjugate_transpose(options, &b, 2, &mut x)
            .unwrap();
        check(&x);
    }

    let err = dss
        .solve_complex_conjugate_transpose(transposed, &b, 2, &mut x)
        .unwrap_err();
    assert!(err.to_string().contains("transpose"), "{err}");
}

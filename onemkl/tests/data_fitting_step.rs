// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "data-fitting")]

//! `StepFunction1d` (`DF_CR_` / `DF_CL_STEPWISE_CONST_INTERPOLANT`).

use onemkl::data_fitting::{LookupInterpolant1d, StepContinuity, StepFunction1d};

fn knots() -> (Vec<f64>, Vec<f64>) {
    (vec![0.0, 1.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0])
}

const SITES: [f64; 7] = [0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 4.0];

#[test]
fn right_continuous_takes_the_value_of_the_left_knot() {
    let (x, y) = knots();
    let s = StepFunction1d::new(x, y, StepContinuity::Right).unwrap();
    // [x_i, x_{i+1}) -> y_i; the last knot returns its own value.
    assert_eq!(
        s.interpolate(&SITES).unwrap(),
        [10.0, 10.0, 20.0, 20.0, 30.0, 30.0, 40.0]
    );
}

#[test]
fn left_continuous_takes_the_value_of_the_right_knot() {
    let (x, y) = knots();
    let s = StepFunction1d::new(x, y, StepContinuity::Left).unwrap();
    // (x_{i-1}, x_i] -> y_i; the first knot returns its own value.
    assert_eq!(
        s.interpolate(&SITES).unwrap(),
        [10.0, 20.0, 20.0, 30.0, 30.0, 40.0, 40.0]
    );
}

#[test]
fn f32_and_argument_checks() {
    let s = StepFunction1d::new(
        vec![0.0_f32, 1.0, 2.0],
        vec![1.0, 2.0, 3.0],
        StepContinuity::Right,
    )
    .unwrap();
    assert_eq!(s.interpolate(&[0.5, 1.5]).unwrap(), [1.0, 2.0]);
    assert!(StepFunction1d::new(vec![0.0_f64], vec![1.0], StepContinuity::Right).is_err());
    assert!(StepFunction1d::new(vec![0.0_f64, 1.0], vec![1.0], StepContinuity::Left).is_err());
}

#[test]
fn lookup_returns_y_at_exact_knots_and_rejects_other_sites() {
    let (x, y) = knots();
    let s = LookupInterpolant1d::new(x.clone(), y).unwrap();
    assert_eq!(s.interpolate(&x).unwrap(), [10.0, 20.0, 30.0, 40.0]);
    // Order of the sites does not matter.
    assert_eq!(
        s.interpolate(&[4.0, 3.0, 1.0, 0.0]).unwrap(),
        [40.0, 30.0, 20.0, 10.0]
    );
    // Anything that is not a knot is DF_ERROR_BAD_SITE (-1022).
    assert!(s.interpolate(&[0.5]).is_err());
    assert!(s.interpolate(&[-1.0, 5.0]).is_err());
}

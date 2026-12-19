// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg(feature = "fft")]

//! Verify the packed real-spectrum FFT formats (CCS / PACK / PERM) against the
//! CCE plan, which they must agree with element for element.

use approx::assert_abs_diff_eq;
use num_complex::Complex64;

use onemkl::fft::{PackedFormat, RealFftPlan, RealPackedFftPlan};

fn signal(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 7 + 3) % 11) as f64 - 4.5 + 0.25 * (i as f64))
        .collect()
}

/// The packed layout of `spec` (the CCE spectrum, `n / 2 + 1` bins).
fn expected(format: PackedFormat, n: usize, spec: &[Complex64]) -> Vec<f64> {
    let pairs = |out: &mut Vec<f64>| {
        for x in &spec[1..=(n - 1) / 2] {
            out.push(x.re);
            out.push(x.im);
        }
    };
    let mut out = Vec::new();
    match format {
        PackedFormat::Ccs => {
            for x in spec {
                out.push(x.re);
                out.push(x.im);
            }
        }
        PackedFormat::Pack => {
            out.push(spec[0].re);
            pairs(&mut out);
            if n.is_multiple_of(2) && n >= 2 {
                out.push(spec[n / 2].re);
            }
        }
        PackedFormat::Perm => {
            out.push(spec[0].re);
            if n.is_multiple_of(2) && n >= 2 {
                out.push(spec[n / 2].re);
            }
            pairs(&mut out);
        }
    }
    out
}

#[test]
fn packed_formats_match_cce_and_round_trip() {
    for format in [PackedFormat::Ccs, PackedFormat::Pack, PackedFormat::Perm] {
        for n in [1_usize, 2, 5, 6, 7, 8, 16] {
            let x = signal(n);
            let mut cce = RealFftPlan::<f64>::real_1d(n).unwrap();
            let mut spec = vec![Complex64::new(0.0, 0.0); cce.complex_len()];
            cce.forward(&x, &mut spec).unwrap();

            let mut plan = RealPackedFftPlan::<f64>::new(n, format).unwrap();
            assert_eq!(plan.packed_len(), format.packed_len(n));
            let mut packed = vec![0.0_f64; plan.packed_len()];
            plan.forward(&x, &mut packed).unwrap();
            let want = expected(format, n, &spec);
            assert_eq!(want.len(), packed.len(), "{format:?} n={n}");
            for (g, w) in packed.iter().zip(&want) {
                assert_abs_diff_eq!(*g, *w, epsilon = 1e-9);
            }

            let mut back = vec![0.0_f64; n];
            plan.backward(&packed, &mut back).unwrap();
            for (b, orig) in back.iter().zip(&x) {
                assert_abs_diff_eq!(*b, *orig * n as f64, epsilon = 1e-9);
            }
        }
    }
}

#[test]
fn packed_plan_rejects_bad_sizes() {
    assert!(RealPackedFftPlan::<f64>::new(0, PackedFormat::Pack).is_err());
    let mut plan = RealPackedFftPlan::<f64>::new(8, PackedFormat::Ccs).unwrap();
    assert_eq!(plan.packed_len(), 10);
    let x = vec![0.0; 8];
    assert!(plan.forward(&x[..7], &mut [0.0; 10]).is_err());
    assert!(plan.forward(&x, &mut [0.0; 9]).is_err());
    assert!(plan.backward(&[0.0; 9], &mut [0.0; 8]).is_err());
    assert!(plan.backward(&[0.0; 10], &mut [0.0; 7]).is_err());
}

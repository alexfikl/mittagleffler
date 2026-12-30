// SPDX-FileCopyrightText: 2024 Alexandru Fikl <alexfikl@gmail.com>
// SPDX-License-Identifier: MIT

use num::complex::c64;
use rand::prelude::*;

mod reference_data;
use mittagleffler::{GarrappaMittagLeffler, MittagLeffler, MittagLefflerAlgorithm};
use reference_data::MATHEMATICA_RESULTS;

#[test]
fn test_special_cases_vs_algorithm() {
    let ml = GarrappaMittagLeffler::new(None);
    let known_alpha_beta = [
        (1.0, 1.0),
        (1.0, 2.0),
        (2.0, 1.0),
        (2.0, 2.0),
        (3.0, 1.0),
        (4.0, 1.0),
    ];
    let zs = [
        c64(0.0, 0.0),
        c64(0.1, 0.0),
        c64(-1.0, 0.0),
        c64(1.0, 0.0),
        c64(2.0, 0.0),
        c64(0.3, -0.7),
    ];

    for (alpha, beta) in known_alpha_beta {
        for &z in &zs {
            let result = z.mittag_leffler(alpha, beta).unwrap();
            let reference = ml.evaluate(z, alpha, beta).unwrap();

            let error = (result - reference).norm();
            let tolerance = 1.0e-10 * reference.norm().max(1.0);
            assert!(
                error < tolerance,
                "E({alpha}, {beta}; {z}) = {result}, algorithm = {reference} \
                 (error {error:.8e}, tolerance {tolerance:.8e})",
            );
        }
    }
}

#[test]
fn test_special_cases_precision() {
    let alpha = 1.0;
    let beta = 2.0;

    // Reference values E_{1,2}(z) = (exp(z) - 1) / z computed with mpmath at
    // 100 decimal digits and rounded to f64. The following code was used
    // ```python
    // import mpmath as mp
    //
    // points = [
    //     mp.mpf(-1.0e-12),
    //     mp.mpf(-1.0e-8),
    //     mp.mpf(-1.0e-4),
    //     mp.mpf(1.0e-4),
    //     mp.mpf(1.0),
    //     mp.mpc(1.0e-8, -2.0e-8),
    //     mp.mpc(0.07, 0.07),
    //     mp.mpc(0.09, 0.04),
    //     mp.mpc(-0.05, 0.08),
    //     mp.mpc(0.0, 0.09),
    //     mp.mpc(0.11, 0.02),
    //     mp.mpc(0.24, 0.05),
    //     mp.mpc(0.26, 0.02),
    //     mp.mpc(0.5, -0.25),
    // ]
    //
    // for z in points:
    //     val = (mp.exp(z) - 1) / z
    //     print(f"c64({float(val.real)!r}, {float(val.imag)!r})")
    // ```

    let cases = [
        (c64(-1.0e-12, 0.0), c64(0.9999999999995, 0.0)),
        (c64(-1.0e-8, 0.0), c64(0.999999995, 0.0)),
        (c64(-1.0e-4, 0.0), c64(0.999950001666625, 0.0)),
        (c64(1.0e-4, 0.0), c64(1.0000500016667084, 0.0)),
        (c64(1.0, 0.0), c64(1.7182818284590453, 0.0)),
        (
            c64(1.0e-8, -2.0e-8),
            c64(1.000000005, -1.0000000066666666e-8),
        ),
        (
            c64(0.07, 0.07),
            c64(1.0349706069977707, 0.03666190714106617),
        ),
        (
            c64(0.09, 0.04),
            c64(1.0460956218696318, 0.021238624608038253),
        ),
        (
            c64(-0.05, 0.08),
            c64(0.9743843816738457, 0.03867084360921667),
        ),
        (
            c64(0.0, 0.09),
            c64(0.9986505466445672, 0.044969633200063856),
        ),
        (
            c64(0.11, 0.02),
            c64(1.0570009530305944, 0.010764127341564168),
        ),
        (
            c64(0.24, 0.05),
            c64(1.1297054842254206, 0.029377926074368555),
        ),
        (
            c64(0.26, 0.02),
            c64(1.1419576745166458, 0.011914303990197845),
        ),
        (
            c64(0.5, -0.25),
            c64(1.282266566654548, -0.17466705682944547),
        ),
    ];

    for (z, expected) in cases {
        let result = z.mittag_leffler(alpha, beta).unwrap();
        let error = (result - expected).norm();
        let tolerance = 2.0e-15 * expected.norm().max(1.0);

        assert!(
            error < tolerance,
            "E(1, 2; {z}) = {result}, expected {expected} \
             (error {error:.8e}, tolerance {tolerance:.8e})",
        );
    }
}

#[test]
fn test_nonfinite_inputs() {
    let ml = GarrappaMittagLeffler::new(None);
    let inf = f64::INFINITY;
    let nan = f64::NAN;

    let inputs = [
        (c64(inf, 0.0), 1.0, 1.0),
        (c64(0.0, -inf), 1.0, 1.0),
        (c64(nan, 0.0), 1.0, 1.0),
        (c64(1.0, 0.0), inf, 1.0),
        (c64(1.0, 0.0), nan, 1.0),
        (c64(1.0, 0.0), 1.0, inf),
        (c64(1.0, 0.0), 1.0, nan),
    ];
    for (z, alpha, beta) in inputs {
        assert!(ml.evaluate(z, alpha, beta).is_none());
        assert!(z.mittag_leffler(alpha, beta).is_none());
    }

    for eps in [0.0, -1.0, nan, inf] {
        let ml = GarrappaMittagLeffler::new(Some(eps));
        assert!(ml.evaluate(c64(1.0, 0.0), 1.0, 1.0).is_none());
    }
}

#[test]
fn test_alpha_zero() {
    let cases = [
        (c64(0.5, 0.0), 1.0, c64(2.0, 0.0)),
        (c64(2.0, 0.0), 1.0, c64(-1.0, 0.0)),
        (c64(0.5, 0.0), 3.0, c64(1.0, 0.0)),
        (c64(0.5, 0.5), 1.0, c64(1.0, 1.0)),
    ];
    for (z, beta, expected) in cases {
        let result = z.mittag_leffler(0.0, beta).unwrap();
        let error = (result - expected).norm();
        assert!(
            error < 1.0e-14,
            "E(0, {beta}; {z}) = {result}, expected {expected} (error {error:.8e})",
        );
    }

    let result = c64(1.0, 0.0).mittag_leffler(0.0, 1.0).unwrap();
    assert!(
        result.re.is_infinite() && result.re.is_sign_positive() && result.im == 0.0,
        "E(0, 1; 1) = {result}",
    );
}

#[test]
fn test_param() {
    let ml = GarrappaMittagLeffler::new(None);
    assert!(ml.eps > f64::EPSILON);
    assert!(ml.fac >= 1.0);
    assert!(ml.p_eps > f64::EPSILON);
    assert!(ml.q_eps > f64::EPSILON);
    assert!(!ml.conservative_error_analysis);
}

#[test]
fn test_vs_exponential() {
    let mut rng = StdRng::from_seed([42; 32]);

    let (a, b) = (0.0, 10.0);
    let alpha = 1.0;
    let beta = 1.0;
    let eps = 5.0 * f64::EPSILON;
    let ml = GarrappaMittagLeffler::new(Some(eps));

    // test real only
    for _ in 0..512 {
        let z = c64(a + (b - a) * rng.random::<f64>(), 0.0);
        let result = ml.evaluate(z, alpha, beta).unwrap();
        let e_ref = z.exp();

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }

    // test complex
    for _ in 0..512 {
        let z = c64(
            a + (b - a) * rng.random::<f64>(),
            a + (b - a) * rng.random::<f64>(),
        );
        let result = ml.evaluate(z, alpha, beta).unwrap();
        let e_ref = z.exp();

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }
}

#[test]
fn test_vs_cosine() {
    let mut rng = StdRng::from_seed([42; 32]);

    let (a, b) = (0.0, 10.0);
    let alpha = 2.0;
    let beta = 1.0;
    let eps = 5.0 * f64::EPSILON;
    let ml = GarrappaMittagLeffler::new(Some(eps));

    // test real only
    for _ in 0..512 {
        let z = c64(a + (b - a) * rng.random::<f64>(), 0.0);
        let result = ml.evaluate(-z.powi(2), alpha, beta).unwrap();
        let e_ref = z.cos();

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }

    // test complex
    for _ in 0..512 {
        let z = c64(
            a + (b - a) * rng.random::<f64>(),
            a + (b - a) * rng.random::<f64>(),
        );
        let result = ml.evaluate(-z.powi(2), alpha, beta).unwrap();
        let e_ref = z.cos();

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }
}

#[test]
fn test_vs_hyperbolic_cosine() {
    let mut rng = StdRng::from_seed([42; 32]);

    let (a, b) = (0.0, 100.0);
    let alpha = 2.0;
    let beta = 1.0;
    let eps = 5.0 * f64::EPSILON;
    let ml = GarrappaMittagLeffler::new(Some(eps));

    // test real only
    for _ in 0..512 {
        let z = c64(a + (b - a) * rng.random::<f64>(), 0.0);
        let result = ml.evaluate(z, alpha, beta).unwrap();
        let e_ref = z.sqrt().cosh();

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }

    // test complex
    for _ in 0..512 {
        let z = c64(
            a + (b - a) * rng.random::<f64>(),
            a + (b - a) * rng.random::<f64>(),
        );
        let result = ml.evaluate(z, alpha, beta).unwrap();
        let e_ref = z.sqrt().cosh();

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }
}

#[test]
fn test_vs_exponential_inv() {
    let mut rng = StdRng::from_seed([42; 32]);

    let (a, b) = (0.0, 10.0);
    let alpha = 1.0;
    let beta = 2.0;
    let eps = 5.0 * f64::EPSILON;
    let ml = GarrappaMittagLeffler::new(Some(eps));

    // test real only
    for _ in 0..512 {
        let z = c64(a + (b - a) * rng.random::<f64>(), 0.0);
        let result = ml.evaluate(z, alpha, beta).unwrap();
        let e_ref = (z.exp() - 1.0) / z;

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }

    // test complex
    for _ in 0..512 {
        let z = c64(
            a + (b - a) * rng.random::<f64>(),
            a + (b - a) * rng.random::<f64>(),
        );
        let result = ml.evaluate(z, alpha, beta).unwrap();
        let e_ref = (z.exp() - 1.0) / z;

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }
}

#[test]
fn test_vs_hyperbolic_sine() {
    let mut rng = StdRng::from_seed([42; 32]);

    let (a, b) = (0.0, 10.0);
    let alpha = 2.0;
    let beta = 2.0;
    let eps = 5.0 * f64::EPSILON;
    let ml = GarrappaMittagLeffler::new(Some(eps));

    // test real only
    for _ in 0..512 {
        let z = c64(a + (b - a) * rng.random::<f64>(), 0.0);
        let result = ml.evaluate(z, alpha, beta).unwrap();
        let e_ref = z.sqrt().sinh() / z.sqrt();

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }

    // test complex
    for _ in 0..512 {
        let z = c64(
            a + (b - a) * rng.random::<f64>(),
            a + (b - a) * rng.random::<f64>(),
        );
        let result = ml.evaluate(z, alpha, beta).unwrap();
        let e_ref = z.sqrt().sinh() / z.sqrt();

        let error = (result - e_ref).norm();
        let rtol = 100.0 * eps * e_ref.norm();
        assert!(
            error < rtol,
            "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
        );
    }
}

#[test]
fn test_vs_mathematica() {
    let eps = 1.0e-5;

    for result in MATHEMATICA_RESULTS {
        let alpha = result.alpha;
        let beta = result.beta;

        for (z, e_ref) in result.z.iter().zip(result.result.iter()) {
            let result = z.mittag_leffler(alpha, beta).unwrap();
            println!("z: {z}");

            // FIXME: All mathematica results seem to be accurate to 8-ish
            // digits. Not quite sure what the problem is..
            let error = (result - e_ref).norm();
            let rtol = 10.0 * eps * e_ref.norm();
            assert!(
                error < rtol,
                "Result {result} Reference {e_ref} Error {error:.8e} (rtol {rtol:.8e})",
            );
        }
    }
}

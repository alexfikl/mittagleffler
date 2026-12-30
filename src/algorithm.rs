// SPDX-FileCopyrightText: 2024 Alexandru Fikl <alexfikl@gmail.com>
// SPDX-License-Identifier: MIT

use num::complex::Complex64;

// {{{ evaluate

/// An algorithm used to evaluate the Mittag-Leffler function.
pub trait MittagLefflerAlgorithm {
    /// Evaluate the Mittag-Leffler function $E_{\alpha, \beta}(z)$.
    ///
    /// Note that this function does not need to evaluate the function to
    /// machine precision. Consult each implementation for its accuracy guarantees.
    ///
    /// If the algorithm cannot compute the Mittag-Leffler function for a given
    /// set of $(\alpha, \beta)$ or in a region of the complex plane, then *None*
    /// is returned instead.
    fn evaluate(&self, z: Complex64, alpha: f64, beta: f64) -> Option<Complex64>;
}

// }}}

// {{{ known values

// NOTE: the Taylor series for the E_{1, 2}(z) function for small z is given by
//      E_{1, 2}(z) = sum_{n = 0}^\infty z^n / (n + 1)!
// Taking |z| < 0.25 and truncating at n = 10 terms gives a truncation error
// of about 5.0e-16, balancing the cancellation error in (exp(z) - 1) / z at
// the cutoff.
//
// NOTE: |z| = 0.25 was chosen to balance the error inside and outside the disk
// at n = 10 terms, i.e.
//      (inside) ~ (outside)    <=>     r^(n + 1)/(n + 2)! ~ eps / r
//                               =>     r = (eps * (n + 2)!)^(1 / (n + 2))
// For eps ~ f64::EPSILON, we get r ~ 0.26.
const MITTAG_LEFFLER_12_TAYLOR_EPS: f64 = 0.25;
const MITTAG_LEFFLER_12_TAYLOR_TERMS: usize = 10;

pub fn mittag_leffler_special(z: Complex64, alpha: f64, beta: f64) -> Option<Complex64> {
    if !alpha.is_finite() || !beta.is_finite() || !z.re.is_finite() || !z.im.is_finite() {
        return None;
    }

    let eps = f64::EPSILON;

    // NOTE: this also handles some divisions by zero in the special cases below
    if z.norm() < eps {
        return Some(Complex64::new(special::Gamma::gamma(beta).recip(), 0.0));
    }

    if alpha.abs() < eps {
        let zm1 = 1.0 - z;
        if zm1.re == 0.0 && zm1.im == 0.0 {
            return Some(Complex64::new(f64::INFINITY, 0.0));
        }
        return Some(1.0 / zm1 / special::Gamma::gamma(beta));
    }

    if (beta - 1.0).abs() < eps {
        if (alpha - 1.0).abs() < eps {
            return Some(z.exp());
        } else if (alpha - 2.0).abs() < eps {
            return Some(z.sqrt().cosh());
        } else if (alpha - 3.0).abs() < eps {
            let z3 = z.cbrt();
            return Some(
                (z3.exp() + 2.0 * (-z3 / 2.0).exp() * (3.0_f64.sqrt() / 2.0 * z3).cos()) / 3.0,
            );
        } else if (alpha - 4.0).abs() < eps {
            let z4 = z.sqrt().sqrt();
            return Some((z4.cos() + z4.cosh()) / 2.0);
        }

        // FIXME: alpha = 0.5 is also known to be `exp(z^2) * erfc(-z)`, but we
        // cannot evaluate the complex `erfc` function at the moment.
    }

    if (beta - 2.0).abs() < eps {
        if (alpha - 1.0).abs() < eps {
            // NOTE: E_{1, 2}(z) = (z.exp() - 1) / z, which can have some
            // catastrophic cancellations for small z. To work around that we
            // 1. Use `expm1` if z is real.
            // 2. Use a Taylor expansion if z is sufficiently small.
            // 3. Evaluate the expression as is otherwise.

            if z.im == 0.0 {
                let x = z.re;
                return Some(Complex64::new(x.exp_m1() / x, 0.0));
            }

            if z.norm() < MITTAG_LEFFLER_12_TAYLOR_EPS {
                let mut sum = Complex64::new(1.0, 0.0);
                let mut term = Complex64::new(1.0, 0.0);
                for n in 1..=MITTAG_LEFFLER_12_TAYLOR_TERMS {
                    term = term * z / ((n + 1) as f64);
                    sum += term;
                }
                return Some(sum);
            }

            return Some((z.exp() - 1.0) / z);
        } else if (alpha - 2.0).abs() < eps {
            let z2 = z.sqrt();
            return Some(z2.sinh() / z2);
        }
    }

    None
}

// }}}

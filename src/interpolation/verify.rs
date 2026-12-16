//! Full Hasse-derivative verification (`debug_assert!` and differential test oracle).

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::{Polynomial, binomial};

use crate::error::Error;
use crate::interpolation::MatrixView;

fn hasse_eval_univariate<F: FieldBuffer>(
    polynomial: &Polynomial<F>,
    x: Elem<F>,
    u: usize,
) -> Elem<F> {
    let count = polynomial.coefficient_count();
    if u >= count {
        return Elem::<F>::ZERO;
    }
    let mut acc = Elem::<F>::ZERO;
    for degree in (u..count).rev() {
        if !acc.is_zero() {
            acc = acc.mul(x);
        }
        let coeff = polynomial.coefficient(degree);
        if !coeff.is_zero() {
            let factor = binomial::<F>(degree, u);
            if !factor.is_zero() {
                acc = acc.add(coeff.mul(factor));
            }
        }
    }
    acc
}

/// Evaluate the bivariate Hasse derivative `D_{X,Y}^{[u, v]} Q(x, y)` using `binomial::<F>`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn hasse_eval<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    x: Elem<F>,
    y: Elem<F>,
    u: usize,
    v: usize,
) -> Elem<F> {
    if v >= rows.len() {
        return Elem::<F>::ZERO;
    }
    let mut acc = Elem::<F>::ZERO;
    for (offset, row) in rows[v..].iter().enumerate().rev() {
        if !acc.is_zero() {
            acc = acc.mul(y);
        }
        if row.is_zero() {
            continue;
        }
        let y_factor = binomial::<F>(v + offset, v);
        if y_factor.is_zero() {
            continue;
        }
        let inner = hasse_eval_univariate(row, x, u);
        if !inner.is_zero() {
            acc = acc.add(inner.mul(y_factor));
        }
    }
    acc
}

/// Return `true` if `rows` vanishes to Hasse multiplicity at least `multiplicity` at `(x, y)`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn verify_hasse_point<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    x: Elem<F>,
    y: Elem<F>,
    multiplicity: usize,
) -> bool {
    for total in 0..multiplicity {
        for u in 0..=total {
            let v = total - u;
            if !hasse_eval(rows, x, y, u, v).is_zero() {
                return false;
            }
        }
    }
    true
}

/// Verify that `rows` is nonzero and satisfies every `(symbol, multiplicity)` constraint in `matrix`.
///
/// # Errors
///
/// Reserved for future fallible extensions; verified dimensions never fail.
///
/// # Panics
///
/// Panics if `points.len() != matrix.rows()`.
#[allow(clippy::unnecessary_wraps)]
#[track_caller]
pub fn verify_hasse_rows<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    points: &[Elem<F>],
    matrix: MatrixView<'_, F>,
) -> Result<bool, Error> {
    assert_eq!(
        points.len(),
        matrix.rows(),
        "verify_hasse_rows: points length {} does not match matrix rows {}",
        points.len(),
        matrix.rows()
    );
    if !rows.iter().any(|row| !row.is_zero()) {
        return Ok(false);
    }
    for (coord, &x) in points.iter().enumerate() {
        let Some(row_entries) = matrix.row(coord) else {
            continue;
        };
        for entry in row_entries {
            if !verify_hasse_point(rows, x, entry.symbol, entry.multiplicity) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Verify that `rows` is nonzero and vanishes to uniform `multiplicity` at `(points[i], values[i])`.
///
/// # Errors
///
/// Reserved for future fallible extensions; verified dimensions never fail.
///
/// # Panics
///
/// Panics if `points.len() != values.len()`.
#[allow(clippy::unnecessary_wraps)]
#[track_caller]
pub fn verify_hasse_uniform<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    points: &[Elem<F>],
    values: &[Elem<F>],
    multiplicity: usize,
) -> Result<bool, Error> {
    assert_eq!(
        points.len(),
        values.len(),
        "verify_hasse_uniform: points length {} does not match values length {}",
        points.len(),
        values.len()
    );
    if !rows.iter().any(|row| !row.is_zero()) {
        return Ok(false);
    }
    if multiplicity == 0 {
        return Ok(true);
    }
    for (&x, &y) in points.iter().zip(values.iter()) {
        if !verify_hasse_point(rows, x, y, multiplicity) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Compute the maximum `(1, y_weight)`-weighted degree across nonzero rows of `rows`.
///
/// # Panics
///
/// Panics if a row's weighted degree overflows `usize`.
#[must_use]
pub fn actual_weighted_degree<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    y_weight: usize,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (y_deg, row) in rows.iter().enumerate() {
        let Some(x_deg) = row.degree() else {
            continue;
        };
        let weighted = y_deg
            .checked_mul(y_weight)
            .and_then(|base| base.checked_add(x_deg))
            .expect("actual_weighted_degree: weighted degree overflows usize");
        best = Some(best.map_or(weighted, |prev| prev.max(weighted)));
    }
    best
}

/// Return the highest `b` with `!rows[b].is_zero()`, or `None` if all rows are zero.
#[allow(dead_code)]
#[must_use]
pub(crate) fn actual_y_degree<F: FieldBuffer>(rows: &[Polynomial<F>]) -> Option<usize> {
    rows.iter().rposition(|row| !row.is_zero())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FiniteField};
    use poly_ring::poly::{BivariatePolynomial, Polynomial};

    use super::{
        actual_weighted_degree, actual_y_degree, hasse_eval, verify_hasse_point, verify_hasse_rows,
        verify_hasse_uniform,
    };
    use crate::interpolation::{MatrixView, Multiplicity};

    type Gf256 = FiniteField<2, 8, BinaryPoly<{ AES }>>;
    type Gf3 = FiniteField<3, 1>;

    fn gf256(value: u8) -> Elem<Gf256> {
        Elem::<Gf256>::from_raw(value)
    }

    fn m31(value: u32) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw(value)
    }

    fn gf3(value: u64) -> Elem<Gf3> {
        Elem::<Gf3>::from_raw(value)
    }

    #[test]
    fn hasse_eval_matches_bivariate_discrepancy_across_characteristics() {
        let rows_m31 = vec![
            Polynomial::<Mersenne31>::from_coefficients(&[m31(3), m31(7), m31(11), m31(5), m31(2)])
                .unwrap(),
            Polynomial::<Mersenne31>::zero(),
            Polynomial::<Mersenne31>::from_coefficients(&[m31(13), m31(1), m31(4)]).unwrap(),
            Polynomial::<Mersenne31>::from_coefficients(&[m31(9), m31(6)]).unwrap(),
            Polynomial::<Mersenne31>::from_coefficients(&[m31(17)]).unwrap(),
        ];
        let bi_m31 = BivariatePolynomial::from_y_coefficients(rows_m31.clone());
        let x = m31(19);
        let y = m31(23);
        for u in 0..=6 {
            for v in 0..=5 {
                assert_eq!(
                    hasse_eval(&rows_m31, x, y, u, v),
                    bi_m31.hasse_discrepancy(x, y, u, v)
                );
            }
        }
        // Check x = 0 and y = 0 boundaries.
        for u in 0..=5 {
            for v in 0..=5 {
                assert_eq!(
                    hasse_eval(&rows_m31, Elem::ZERO, Elem::ZERO, u, v),
                    rows_m31.get(v).map_or(Elem::ZERO, |row| row.coefficient(u))
                );
            }
        }

        let rows_gf3 = vec![
            Polynomial::<Gf3>::from_coefficients(&[gf3(1), gf3(2), gf3(0), gf3(2), gf3(1), gf3(2)])
                .unwrap(),
            Polynomial::<Gf3>::from_coefficients(&[gf3(2), gf3(1), gf3(1), gf3(1)]).unwrap(),
            Polynomial::<Gf3>::from_coefficients(&[gf3(0), gf3(2)]).unwrap(),
            Polynomial::<Gf3>::from_coefficients(&[gf3(1), gf3(2), gf3(1)]).unwrap(),
            Polynomial::<Gf3>::from_coefficients(&[gf3(2)]).unwrap(),
        ];
        let bi_gf3 = BivariatePolynomial::from_y_coefficients(rows_gf3.clone());
        for u in 0..=6 {
            for v in 0..=5 {
                assert_eq!(
                    hasse_eval(&rows_gf3, gf3(2), gf3(1), u, v),
                    bi_gf3.hasse_discrepancy(gf3(2), gf3(1), u, v)
                );
            }
        }

        let rows_gf256 = vec![
            Polynomial::<Gf256>::from_coefficients(&[gf256(5), gf256(9), gf256(0x1b), gf256(0x73)])
                .unwrap(),
            Polynomial::<Gf256>::from_coefficients(&[gf256(0x22), gf256(0x41)]).unwrap(),
            Polynomial::<Gf256>::from_coefficients(&[gf256(0x80), gf256(1), gf256(0x55)]).unwrap(),
            Polynomial::<Gf256>::from_coefficients(&[gf256(3)]).unwrap(),
        ];
        let bi_gf256 = BivariatePolynomial::from_y_coefficients(rows_gf256.clone());
        for u in 0..=4 {
            for v in 0..=4 {
                assert_eq!(
                    hasse_eval(&rows_gf256, gf256(0xa3), gf256(0x5c), u, v),
                    bi_gf256.hasse_discrepancy(gf256(0xa3), gf256(0x5c), u, v)
                );
            }
        }
    }

    #[test]
    fn high_order_power_vanishes_exactly_by_binomial_rule() {
        // In GF(3), Q(X, Y) = (X - 2)^3 * (Y - 1)^2 has multiplicity 5 at (2, 1),
        // because C(3, u) mod 3 vanishes for u = 1, 2 and C(2, v) mod 3 vanishes for v = 1!
        // Specifically Q(X, Y) = (X^3 - 2) * (Y^2 + Y + 1) over GF(3).
        let x_cube_minus_2 =
            Polynomial::<Gf3>::from_coefficients(&[gf3(1), gf3(0), gf3(0), gf3(1)]).unwrap();
        let rows = vec![
            x_cube_minus_2.clone(),
            x_cube_minus_2.clone(),
            x_cube_minus_2,
        ];
        assert!(verify_hasse_point(&rows, gf3(2), gf3(1), 5));
        assert!(!verify_hasse_point(&rows, gf3(2), gf3(1), 6));
        // Hasse [3, 2] derivative must be 1.
        assert_eq!(hasse_eval(&rows, gf3(2), gf3(1), 3, 2), gf3(1));
    }

    #[test]
    fn verify_hasse_rows_and_uniform_reject_all_zero_and_bad_points() {
        let zero_rows: Vec<Polynomial<Gf256>> = vec![Polynomial::zero(), Polynomial::zero()];
        let points = [gf256(1), gf256(2)];
        let values = [gf256(4), gf256(5)];
        let offsets = [0, 0, 0];
        let empty_matrix = MatrixView::<Gf256>::new_validated(&offsets, &[], 0, 0);

        assert!(!verify_hasse_rows(&zero_rows, &points, empty_matrix).unwrap());
        assert!(!verify_hasse_uniform(&zero_rows, &points, &values, 0).unwrap());

        let one = vec![Polynomial::<Gf256>::one().unwrap()];
        assert!(verify_hasse_rows(&one, &points, empty_matrix).unwrap());
        assert!(verify_hasse_uniform(&one, &points, &values, 0).unwrap());
        assert!(!verify_hasse_uniform(&one, &points, &values, 1).unwrap());

        // Construct Q(X, Y) = (Y - 4)*(Y - 5) at x=1,2 and check matrix verification.
        let q = vec![
            Polynomial::<Gf256>::from_coefficients(&[gf256(4).mul(gf256(5))]).unwrap(),
            Polynomial::<Gf256>::from_coefficients(&[gf256(4).add(gf256(5))]).unwrap(),
            Polynomial::<Gf256>::one().unwrap(),
        ];
        let entries = [
            Multiplicity {
                symbol: gf256(4),
                multiplicity: 1,
            },
            Multiplicity {
                symbol: gf256(5),
                multiplicity: 1,
            },
        ];
        let mat = MatrixView::new_validated(&[0, 2, 2], &entries, 2, 2);
        assert!(verify_hasse_rows(&q, &points, mat).unwrap());
        let bad_entries = [Multiplicity {
            symbol: gf256(6),
            multiplicity: 1,
        }];
        let bad_mat = MatrixView::new_validated(&[0, 1, 1], &bad_entries, 1, 1);
        assert!(!verify_hasse_rows(&q, &points, bad_mat).unwrap());
    }

    #[test]
    fn degree_inspectors_handle_trailing_zeros_and_all_zero() {
        let empty: Vec<Polynomial<Mersenne31>> = Vec::new();
        assert_eq!(actual_y_degree(&empty), None);
        assert_eq!(actual_weighted_degree(&empty, 3), None);

        let all_zero = vec![Polynomial::<Mersenne31>::zero(); 3];
        assert_eq!(actual_y_degree(&all_zero), None);
        assert_eq!(actual_weighted_degree(&all_zero, 3), None);

        let rows = vec![
            Polynomial::<Mersenne31>::from_coefficients(&[m31(1); 8]).unwrap(), // x_deg = 7 -> wdeg 7
            Polynomial::<Mersenne31>::from_coefficients(&[m31(2); 6]).unwrap(), // x_deg = 5 -> 5 + 3 = 8
            Polynomial::<Mersenne31>::from_coefficients(&[m31(3); 2]).unwrap(), // x_deg = 1 -> 1 + 6 = 7
            Polynomial::<Mersenne31>::zero(),
        ];
        assert_eq!(actual_y_degree(&rows), Some(2));
        assert_eq!(actual_weighted_degree(&rows, 3), Some(8));
        assert_eq!(actual_weighted_degree(&rows, 0), Some(7));
    }
}

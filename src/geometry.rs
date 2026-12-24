//! Internal geometry checks and coordinate validation helpers.

use core::cmp::Ordering;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::error::Error;

/// Checked `a * b` mapped to [`Error::GeometryOverflow`].
#[inline]
pub(crate) fn checked_mul(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked `a + b` mapped to [`Error::GeometryOverflow`].
#[inline]
pub(crate) fn checked_add(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked `a - b` mapped to [`Error::GeometryOverflow`].
#[allow(dead_code)]
#[inline]
pub(crate) fn checked_sub(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_sub(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked element byte size `count * elem_size` mapped to [`Error::GeometryOverflow`].
#[allow(dead_code)]
#[inline]
pub(crate) fn checked_bytes(
    count: usize,
    elem_size: usize,
    resource: &'static str,
) -> Result<usize, Error> {
    checked_mul(count, elem_size, resource)
}

/// Checked binomial `n * (n + 1) / 2`.
#[inline]
pub(crate) fn checked_triangular(n: usize, resource: &'static str) -> Result<usize, Error> {
    if n == 0 {
        return Ok(0);
    }
    let next = checked_add(n, 1, resource)?;
    let (even, odd) = if n.is_multiple_of(2) {
        (n / 2, next)
    } else {
        (next / 2, n)
    };
    checked_mul(even, odd, resource)
}

/// Validate explicit support points (panic on out-of-range or duplicate erasure indices).
#[track_caller]
pub(crate) fn validate_erasures(code_length: usize, erasures: &[usize]) {
    for (idx, &pos) in erasures.iter().enumerate() {
        assert!(
            pos < code_length,
            "decode_erasures_into: erasure index {pos} out of bounds for code length {code_length}"
        );
        for &prev in &erasures[..idx] {
            assert!(
                prev != pos,
                "decode_erasures_into: duplicate erasure index {pos}"
            );
        }
    }
}

/// Compare two normalized univariate polynomials in canonical coefficient-index order.
#[allow(dead_code)]
#[must_use]
pub(crate) fn compare_polynomials<F: FieldBuffer>(
    left: &Polynomial<F>,
    right: &Polynomial<F>,
) -> Ordering {
    let shared = left.coefficient_count().min(right.coefficient_count());
    for degree in 0..shared {
        let ordering = left
            .coefficient(degree)
            .to_index()
            .cmp(&right.coefficient(degree).to_index());
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    left.coefficient_count().cmp(&right.coefficient_count())
}

/// Construct `prod_i (X - anchors[i])^multiplicity` over any finite field.
pub(crate) fn build_vanishing_with_multiplicity<F: FieldBuffer>(
    anchors: &[Elem<F>],
    multiplicity: usize,
) -> Result<Polynomial<F>, Error> {
    let mut vanishing = Polynomial::<F>::one()?;
    let mut factor = Polynomial::<F>::zero();
    let mut next = Polynomial::<F>::zero();
    for &alpha in anchors {
        factor.set_zero();
        factor.set_coefficient(0, alpha.neg())?;
        factor.set_coefficient(1, Elem::<F>::ONE)?;
        for _ in 0..multiplicity {
            vanishing.multiply_into(&factor, &mut next)?;
            core::mem::swap(&mut vanishing, &mut next);
        }
    }
    Ok(vanishing)
}

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;

    use fgf::{
        Elem, FiniteField,
        binary::{AES, Polynomial as BinPoly},
        prime::Mersenne31,
    };
    use poly_ring::poly::Polynomial;

    use super::{
        checked_add, checked_bytes, checked_mul, checked_sub, checked_triangular,
        compare_polynomials, validate_erasures,
    };
    use crate::error::Error;

    type Gf8 = FiniteField<2, 8, BinPoly<AES>>;

    fn gf8(value: u8) -> Elem<Gf8> {
        Elem::<Gf8>::from_raw(value)
    }

    fn poly(coeffs: &[u8]) -> Polynomial<Gf8> {
        let elems: alloc::vec::Vec<_> = coeffs.iter().copied().map(gf8).collect();
        Polynomial::from_coefficients(&elems).expect("small test polynomial")
    }

    #[test]
    fn checked_arithmetic_reports_exact_results_and_overflow() {
        assert_eq!(checked_mul(6, 7, "mul"), Ok(42));
        assert_eq!(
            checked_mul(usize::MAX, 2, "mul"),
            Err(Error::GeometryOverflow { resource: "mul" })
        );

        assert_eq!(checked_add(6, 7, "add"), Ok(13));
        assert_eq!(
            checked_add(usize::MAX, 1, "add"),
            Err(Error::GeometryOverflow { resource: "add" })
        );

        assert_eq!(checked_sub(13, 6, "sub"), Ok(7));
        assert_eq!(
            checked_sub(5, 6, "sub"),
            Err(Error::GeometryOverflow { resource: "sub" })
        );

        assert_eq!(checked_bytes(12, 4, "bytes"), Ok(48));
        assert_eq!(checked_bytes(0, usize::MAX, "bytes"), Ok(0));
        assert_eq!(
            checked_bytes(usize::MAX, 2, "bytes"),
            Err(Error::GeometryOverflow { resource: "bytes" })
        );

        assert_eq!(checked_triangular(0, "tri"), Ok(0));
        assert_eq!(checked_triangular(1, "tri"), Ok(1));
        assert_eq!(checked_triangular(4, "tri"), Ok(10));
        assert_eq!(checked_triangular(5, "tri"), Ok(15));
        assert_eq!(
            checked_triangular(usize::MAX, "tri"),
            Err(Error::GeometryOverflow { resource: "tri" })
        );
    }

    #[test]
    fn validate_erasures_accepts_empty_and_distinct_in_range() {
        validate_erasures(0, &[]);
        validate_erasures(8, &[]);
        validate_erasures(8, &[7, 0, 3]);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn validate_erasures_panics_on_out_of_bounds_index() {
        validate_erasures(4, &[1, 4]);
    }

    #[test]
    #[should_panic(expected = "duplicate erasure index")]
    fn validate_erasures_panics_on_duplicate_index() {
        validate_erasures(4, &[2, 1, 2]);
    }

    #[test]
    fn compare_polynomials_orders_canonically() {
        let zero = Polynomial::<Gf8>::zero();
        let c1 = poly(&[1]);
        let c2 = poly(&[2]);
        let p_1_2 = poly(&[1, 2]);
        let p_2_1 = poly(&[2, 1]);
        let p_1_5 = poly(&[1, 5]);

        assert_eq!(compare_polynomials(&zero, &zero), Ordering::Equal);
        assert_eq!(compare_polynomials(&zero, &c1), Ordering::Less);
        assert_eq!(compare_polynomials(&c1, &zero), Ordering::Greater);
        assert_eq!(compare_polynomials(&c1, &c2), Ordering::Less);
        assert_eq!(compare_polynomials(&c1, &p_1_2), Ordering::Less);
        assert_eq!(compare_polynomials(&p_1_2, &c1), Ordering::Greater);
        assert_eq!(compare_polynomials(&p_1_2, &p_1_5), Ordering::Less);
        assert_eq!(compare_polynomials(&p_1_5, &p_2_1), Ordering::Less);
        assert_eq!(compare_polynomials(&p_2_1, &p_2_1), Ordering::Equal);

        let m_a = Polynomial::<Mersenne31>::from_coefficients(&[
            Elem::<Mersenne31>::from_raw(5),
            Elem::<Mersenne31>::from_raw(2),
        ])
        .unwrap();
        let m_b = Polynomial::<Mersenne31>::from_coefficients(&[
            Elem::<Mersenne31>::from_raw(10),
            Elem::<Mersenne31>::from_raw(1),
        ])
        .unwrap();
        assert_eq!(compare_polynomials(&m_a, &m_b), Ordering::Less);
    }
}

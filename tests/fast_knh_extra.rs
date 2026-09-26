//! Fast-KNH backend: success paths, scratch reuse, and capacity reporting.
//!
//! The divide-and-conquer KNH backend must satisfy the same Hasse constraints
//! as Koetter on shared uniform problems; these tests pin that differential
//! property plus the scratch lifecycle (default, reuse, capacity).

#![cfg(feature = "internals")]

use fgf::Gf8B;
use fgf::field::{Elem, Field};
use gs_engine::{
    FastKnhScratch, GsParameters, ParameterLimits, interpolate_fast_knh, interpolate_fast_knh_into,
    interpolate_koetter,
};
use poly_ring::BivariatePolynomial;

const LIMITS: ParameterLimits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);

fn gf8(value: u8) -> <Gf8B as Field>::Elem {
    Gf8B::decode(&[value])
}

fn assert_hasse(
    parameters: GsParameters,
    points: &[<Gf8B as Field>::Elem],
    values: &[<Gf8B as Field>::Elem],
    polynomial: &BivariatePolynomial<Gf8B>,
) {
    for point_index in 0..parameters.code_length() {
        for total_order in 0..parameters.multiplicity() {
            for y_order in 0..=total_order {
                let x_order = total_order - y_order;
                assert!(
                    polynomial
                        .hasse_discrepancy(
                            points[point_index],
                            values[point_index],
                            x_order,
                            y_order,
                        )
                        .is_zero()
                );
            }
        }
    }
}

#[test]
fn fast_knh_matches_koetter_candidates_on_a_shared_problem() {
    let parameters = GsParameters::new::<Gf8B>(7, 2, 2, 1, 2, 4, LIMITS).unwrap();
    let points: Vec<_> = (1..=7).map(gf8).collect();
    let values: Vec<_> = points
        .iter()
        .copied()
        .map(|point| point.square().add(gf8(3)))
        .collect();

    let fast = interpolate_fast_knh::<Gf8B>(parameters, &points, &values).unwrap();
    let koetter = interpolate_koetter::<Gf8B>(parameters, &points, &values).unwrap();
    assert!(!fast.is_zero());
    assert_hasse(parameters, &points, &values, &fast);
    assert_hasse(parameters, &points, &values, &koetter);

    // Reused scratch reproduces the one-shot result exactly.
    let mut scratch = FastKnhScratch::new();
    let mut output = BivariatePolynomial::zero();
    interpolate_fast_knh_into::<Gf8B>(parameters, &points, &values, &mut scratch, &mut output)
        .unwrap();
    assert_eq!(output, fast);
    assert!(scratch.capacity() > 0);

    // Default-constructed scratch behaves identically.
    let mut default_scratch: FastKnhScratch<Gf8B> = FastKnhScratch::default();
    let mut default_out = BivariatePolynomial::zero();
    interpolate_fast_knh_into::<Gf8B>(
        parameters,
        &points,
        &values,
        &mut default_scratch,
        &mut default_out,
    )
    .unwrap();
    assert_eq!(default_out, fast);
}

#[test]
fn fast_knh_validates_inputs_before_interpolating() {
    let parameters = GsParameters::new::<Gf8B>(7, 2, 2, 1, 2, 4, LIMITS).unwrap();
    let points: Vec<_> = (1..=7).map(gf8).collect();
    let values: Vec<_> = points.iter().copied().map(|point| point.square()).collect();
    let mut scratch = FastKnhScratch::new();
    let mut output = BivariatePolynomial::zero();
    assert!(matches!(
        interpolate_fast_knh_into::<Gf8B>(
            parameters,
            &points[..6],
            &values,
            &mut scratch,
            &mut output
        ),
        Err(gs_engine::InterpolationError::LengthMismatch { .. })
    ));
    let mut duplicate = points.clone();
    duplicate[3] = duplicate[0];
    assert!(matches!(
        interpolate_fast_knh::<Gf8B>(parameters, &duplicate, &values),
        Err(gs_engine::InterpolationError::DuplicatePoint { .. })
    ));
}

#[test]
fn fast_knh_matches_koetter_on_a_second_geometry() {
    // A higher-multiplicity problem exercises the multi-constraint lower set
    // (d_x, d_y) traversal rather than the single-constraint path above.
    let parameters = GsParameters::new::<Gf8B>(7, 2, 2, 2, 3, 9, LIMITS).unwrap();
    let points: Vec<_> = (1..=7).map(gf8).collect();
    let values: Vec<_> = points
        .iter()
        .copied()
        .map(|point| point.square().add(gf8(5)))
        .collect();
    let fast = interpolate_fast_knh::<Gf8B>(parameters, &points, &values).unwrap();
    let koetter = interpolate_koetter::<Gf8B>(parameters, &points, &values).unwrap();
    assert_hasse(parameters, &points, &values, &fast);
    // Both backends admit the same constant candidates within radius.
    let candidates = |interpolation: &BivariatePolynomial<Gf8B>| {
        (0u8..=u8::MAX)
            .filter(|raw| {
                let candidate =
                    poly_ring::Polynomial::<Gf8B>::from_coefficients(&[gf8(*raw)]).unwrap();
                let distance = points
                    .iter()
                    .zip(&values)
                    .filter(|(point, value)| candidate.evaluate(**point) != **value)
                    .count();
                distance <= parameters.target_radius()
                    && interpolation.has_root(&candidate).unwrap()
            })
            .count()
    };
    assert_eq!(candidates(&fast), candidates(&koetter));
}

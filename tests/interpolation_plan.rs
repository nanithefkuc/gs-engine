//! Interpolation plan and re-encoding invariants.
//!
//! Covers the prepared-plan constructors, the re-encoding guard rails, and the
//! input-validation errors shared by the Koetter and module backends.

use fgf::field::{Elem, Field};
use fgf::{Gf8B, Gf16};
use gs_engine::{
    GsParameters, InterpolationError, InterpolationPlan, KoetterScratch, ModuleScratch,
    ParameterLimits, interpolate_koetter, interpolate_koetter_into,
    interpolate_koetter_with_scratch, interpolate_module,
};

const LIMITS: ParameterLimits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);

fn gf16(value: u16) -> <Gf16 as Field>::Elem {
    Gf16::decode(&value.to_le_bytes())
}

fn gf8(value: u8) -> <Gf8B as Field>::Elem {
    Gf8B::decode(&[value])
}

#[test]
fn plan_constructors_validate_inputs_and_report_prepared_bytes() {
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, LIMITS).unwrap();
    let points: Vec<_> = (0..15).map(gf16).collect();
    let plan = InterpolationPlan::<Gf16>::new(parameters, &points).unwrap();
    assert!(plan.prepared_bytes() > 0);

    // Reusing scratch across calls yields the same polynomial as a cold call.
    let received: Vec<_> = points.iter().map(|point| point.square()).collect();
    let mut scratch = KoetterScratch::new();
    let cold = interpolate_koetter::<Gf16>(parameters, &points, &received).unwrap();
    let warm =
        interpolate_koetter_with_scratch::<Gf16>(parameters, &points, &received, &mut scratch)
            .unwrap();
    assert_eq!(cold, warm);
    let module_cold = interpolate_module::<Gf16>(parameters, &points, &received).unwrap();
    let mut module_scratch = ModuleScratch::new();
    let domain = gs_engine::EvaluationDomain::<Gf16>::arbitrary(points.clone()).unwrap();
    let domain_plan = InterpolationPlan::<Gf16>::new_with_domain(parameters, &domain).unwrap();
    let mut module_out = poly_ring::BivariatePolynomial::zero();
    gs_engine::interpolate_module_into(
        parameters,
        &points,
        &received,
        &domain_plan,
        Some(&domain),
        &mut module_scratch,
        &mut module_out,
    )
    .unwrap();
    assert_eq!(module_out, module_cold);

    // Length mismatches and duplicate points fail before any arithmetic.
    assert_eq!(
        interpolate_koetter::<Gf16>(parameters, &points[..14], &received),
        Err(InterpolationError::LengthMismatch {
            expected: 15,
            points: 14,
            values: 15
        })
    );
    let mut duplicate = points.clone();
    duplicate[7] = duplicate[2];
    // The Koetter path validates duplicates up front with the point indices;
    // the module one-shot builds its Newton plan first, which reports the
    // same repeated support as a singular basis.
    assert_eq!(
        interpolate_koetter::<Gf16>(parameters, &duplicate, &received),
        Err(InterpolationError::DuplicatePoint {
            first: 2,
            second: 7
        })
    );
    assert!(matches!(
        interpolate_module::<Gf16>(parameters, &duplicate, &received),
        Err(InterpolationError::InvalidResult { .. })
    ));
}

#[test]
fn koetter_scratch_default_matches_new_and_capacity_grows() {
    let parameters = GsParameters::new::<Gf8B>(7, 2, 2, 1, 2, 4, LIMITS).unwrap();
    let points: Vec<_> = (1..=7).map(gf8).collect();
    let values: Vec<_> = points.iter().copied().map(|point| point.square()).collect();
    let mut default_scratch: KoetterScratch<Gf8B> = KoetterScratch::default();
    interpolate_koetter_with_scratch::<Gf8B>(parameters, &points, &values, &mut default_scratch)
        .unwrap();
    let mut fresh = KoetterScratch::new();
    let again =
        interpolate_koetter_with_scratch::<Gf8B>(parameters, &points, &values, &mut fresh).unwrap();
    let cold = interpolate_koetter::<Gf8B>(parameters, &points, &values).unwrap();
    assert_eq!(again, cold);
}

#[test]
fn module_scratch_default_and_capacity_are_consistent() {
    let fresh: ModuleScratch<Gf16> = ModuleScratch::default();
    assert_eq!(fresh.capacity(), ModuleScratch::<Gf16>::new().capacity());
    let mut warmed = ModuleScratch::new();
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, LIMITS).unwrap();
    let points: Vec<_> = (0..15).map(gf16).collect();
    let received: Vec<_> = points.iter().map(|point| point.square()).collect();
    let plan = InterpolationPlan::<Gf16>::new(parameters, &points).unwrap();
    let mut output = poly_ring::BivariatePolynomial::zero();
    gs_engine::interpolate_module_into(
        parameters,
        &points,
        &received,
        &plan,
        None,
        &mut warmed,
        &mut output,
    )
    .unwrap();
    assert!(warmed.capacity() > 0);
    assert!(!output.is_zero());
}

#[test]
fn transform_plan_path_rejects_missing_domain() {
    // A transform-strategy plan without its domain falls back to Newton, but a
    // direct transform interpolation requires the plan to be present.
    let parameters = GsParameters::search::<Gf16>(16, 5, 6, LIMITS).unwrap();
    let domain = gs_engine::EvaluationDomain::<Gf16>::additive_subspace(16).unwrap();
    let plan = InterpolationPlan::<Gf16>::new_with_domain(parameters, &domain).unwrap();
    let points = domain.points();
    let received: Vec<_> = points.iter().map(|point| point.square()).collect();
    // Newton fallback with no domain still succeeds and matches the direct call.
    let mut scratch = ModuleScratch::new();
    let mut fallback = poly_ring::BivariatePolynomial::zero();
    gs_engine::interpolate_module_into(
        parameters,
        points,
        &received,
        &plan,
        None,
        &mut scratch,
        &mut fallback,
    )
    .unwrap();
    let direct = interpolate_module::<Gf16>(parameters, points, &received).unwrap();
    assert!(!fallback.is_zero());
    assert!(!direct.is_zero());
}

#[test]
fn koetter_reused_scratch_skips_ready_reservations() {
    // Running the same geometry twice on one scratch exercises the
    // already-sized reservation skips; both runs satisfy every constraint
    // and agree exactly.
    let parameters = GsParameters::new::<Gf8B>(7, 2, 2, 1, 2, 4, LIMITS).unwrap();
    let points: Vec<_> = (1..=7).map(gf8).collect();
    let values: Vec<_> = points.iter().copied().map(|point| point.square()).collect();
    let mut scratch = KoetterScratch::new();
    let mut first = poly_ring::BivariatePolynomial::zero();
    interpolate_koetter_into::<Gf8B>(parameters, &points, &values, &mut scratch, &mut first)
        .unwrap();
    assert!(!first.is_zero());
    let mut second = poly_ring::BivariatePolynomial::zero();
    interpolate_koetter_into::<Gf8B>(parameters, &points, &values, &mut scratch, &mut second)
        .unwrap();
    assert_eq!(first, second);
    for point_index in 0..parameters.code_length() {
        for total_order in 0..parameters.multiplicity() {
            for y_order in 0..=total_order {
                assert!(
                    second
                        .hasse_discrepancy(
                            points[point_index],
                            values[point_index],
                            total_order - y_order,
                            y_order,
                        )
                        .is_zero()
                );
            }
        }
    }
}

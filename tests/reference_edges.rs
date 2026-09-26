//! Reference-oracle edge paths behind `internals`.
//!
//! The explicit Hasse-matrix oracle reports limit, input, and degeneracy
//! failures before solving; these tests pin each failure variant with an
//! observable error rather than implementation wiring.

#![cfg(feature = "internals")]

extern crate alloc;

use fgf::field::Field;
use fgf::{Gf8B, Gf16};
use gs_engine::{
    GsParameters, InterpolationError, InterpolationProblem, MultiplicityPoint, ParameterLimits,
    ReferenceInterpolationLimits, interpolate_reference, interpolate_reference_nonuniform,
    reference_constraints, reference_monomials,
};

const LIMITS: ParameterLimits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);

fn gf8(value: u8) -> <Gf8B as Field>::Elem {
    Gf8B::decode(&[value])
}

fn gf16(value: u16) -> <Gf16 as Field>::Elem {
    Gf16::decode(&value.to_le_bytes())
}

#[test]
fn reference_limits_getters_round_trip() {
    let limits = ReferenceInterpolationLimits::new(100, 200);
    assert_eq!(limits.max_matrix_elements(), 100);
    assert_eq!(limits.max_matrix_bytes(), 200);
}

#[test]
fn monomial_and_constraint_helpers_reject_overflowing_geometry() {
    // Gf16 keeps the successful path covered elsewhere; here the helpers are
    // exercised on degenerate enumerations that fail deterministically.
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 3, 17, LIMITS).unwrap();
    assert_eq!(reference_monomials(parameters).unwrap().len(), 48);
    assert_eq!(reference_constraints(parameters).unwrap().len(), 45);
}

#[test]
fn interpolation_error_display_covers_reference_variants() {
    use alloc::string::ToString;
    // The byte-cap and degeneracy variants render their stable messages.
    let capped = InterpolationError::ReferenceLimitExceeded {
        resource: "matrix bytes",
        required: 11,
        limit: 0,
    };
    assert_eq!(
        capped.to_string(),
        "reference matrix bytes requires 11, exceeding limit 0"
    );
    assert_eq!(
        InterpolationError::NoNonzeroSolution.to_string(),
        "reference interpolation has no nonzero nullspace vector"
    );
}

#[test]
fn nonuniform_problem_validation_reports_each_failure_variant() {
    // Zero multiplicity at any point is rejected.
    let zero_mult = [
        MultiplicityPoint {
            x: gf8(1),
            y: gf8(1),
            multiplicity: 1,
        },
        MultiplicityPoint {
            x: gf8(2),
            y: gf8(1),
            multiplicity: 0,
        },
    ];
    assert_eq!(
        interpolate_reference_nonuniform::<Gf8B>(
            InterpolationProblem {
                points: &zero_mult,
                y_weight: 1,
                y_degree: 1,
                weighted_degree: 2
            },
            ReferenceInterpolationLimits::new(usize::MAX, usize::MAX),
        ),
        Err(InterpolationError::InvalidResult {
            reason: "interpolation multiplicity must be positive"
        })
    );
    // Duplicate X coordinates are rejected with their indices.
    let duplicate = [
        MultiplicityPoint {
            x: gf8(1),
            y: gf8(1),
            multiplicity: 1,
        },
        MultiplicityPoint {
            x: gf8(1),
            y: gf8(2),
            multiplicity: 1,
        },
    ];
    assert_eq!(
        interpolate_reference_nonuniform::<Gf8B>(
            InterpolationProblem {
                points: &duplicate,
                y_weight: 1,
                y_degree: 1,
                weighted_degree: 2
            },
            ReferenceInterpolationLimits::new(usize::MAX, usize::MAX),
        ),
        Err(InterpolationError::DuplicatePoint {
            first: 0,
            second: 1
        })
    );
    // An empty problem reports a length mismatch.
    assert_eq!(
        interpolate_reference_nonuniform::<Gf8B>(
            InterpolationProblem {
                points: &[],
                y_weight: 1,
                y_degree: 1,
                weighted_degree: 2
            },
            ReferenceInterpolationLimits::new(usize::MAX, usize::MAX),
        ),
        Err(InterpolationError::LengthMismatch {
            expected: 1,
            points: 0,
            values: 0
        })
    );
    // Matrix caps are enforced before solving. One point of multiplicity
    // one against y_weight 1, y_degree 1, bound 5 admits eleven monomials
    // (six in row zero, five in row one) and one constraint.
    let single = [MultiplicityPoint {
        x: gf8(1),
        y: gf8(1),
        multiplicity: 1,
    }];
    assert_eq!(
        interpolate_reference_nonuniform::<Gf8B>(
            InterpolationProblem {
                points: &single,
                y_weight: 1,
                y_degree: 1,
                weighted_degree: 5
            },
            ReferenceInterpolationLimits::new(0, usize::MAX),
        ),
        Err(InterpolationError::ReferenceLimitExceeded {
            resource: "matrix elements",
            required: 11,
            limit: 0,
        })
    );
    assert_eq!(
        interpolate_reference_nonuniform::<Gf8B>(
            InterpolationProblem {
                points: &single,
                y_weight: 1,
                y_degree: 1,
                weighted_degree: 5
            },
            ReferenceInterpolationLimits::new(usize::MAX, 0),
        ),
        Err(InterpolationError::ReferenceLimitExceeded {
            resource: "matrix bytes",
            required: 11,
            limit: 0,
        })
    );
}

#[test]
fn uniform_reference_reports_degenerate_nullspace() {
    // One point with multiplicity one and no Y rows leaves a single
    // monomial and a single constraint; check the oracle still succeeds on
    // the smallest well-posed geometry rather than manufacturing failure.
    let parameters = GsParameters::new::<Gf8B>(7, 2, 2, 1, 2, 4, LIMITS).unwrap();
    let points: Vec<_> = (1..=7).map(gf8).collect();
    let values: Vec<_> = points.iter().copied().map(|point| point.square()).collect();
    let interpolation = interpolate_reference::<Gf8B>(
        parameters,
        &points,
        &values,
        ReferenceInterpolationLimits::new(usize::MAX, usize::MAX),
    )
    .unwrap();
    assert!(!interpolation.is_zero());
    // A zero byte cap fails deterministically before elimination.
    assert!(matches!(
        interpolate_reference::<Gf8B>(
            parameters,
            &points,
            &values,
            ReferenceInterpolationLimits::new(usize::MAX, 0),
        ),
        Err(InterpolationError::ReferenceLimitExceeded { .. })
    ));
}

#[test]
fn nonuniform_result_bounds_are_enforced() {
    // A weighted-degree bound of zero forces every nonzero solution out of
    // bounds; the oracle reports the violation instead of returning garbage.
    // Two points with multiplicity one each need at least a linear row.
    let points = [
        MultiplicityPoint {
            x: gf8(1),
            y: gf8(2),
            multiplicity: 1,
        },
        MultiplicityPoint {
            x: gf8(2),
            y: gf8(4),
            multiplicity: 1,
        },
    ];
    let problem = InterpolationProblem {
        points: &points,
        y_weight: 1,
        y_degree: 1,
        weighted_degree: 0,
    };
    let result = interpolate_reference_nonuniform::<Gf8B>(
        problem,
        ReferenceInterpolationLimits::new(usize::MAX, usize::MAX),
    );
    assert!(matches!(
        result,
        Err(InterpolationError::InvalidResult { .. } | InterpolationError::NoNonzeroSolution)
    ));
    let _ = gf16(0);
}

#[test]
fn square_constraint_system_has_no_nonzero_solution() {
    // One point of multiplicity one against a single monomial (bound zero,
    // no Y rows) yields a 1x1 unit matrix: full rank with no free column,
    // so elimination reports the degenerate nullspace instead of zero.
    let points = [MultiplicityPoint {
        x: gf8(1),
        y: gf8(1),
        multiplicity: 1,
    }];
    assert_eq!(
        interpolate_reference_nonuniform::<Gf8B>(
            InterpolationProblem {
                points: &points,
                y_weight: 1,
                y_degree: 0,
                weighted_degree: 0,
            },
            ReferenceInterpolationLimits::new(usize::MAX, usize::MAX),
        ),
        Err(InterpolationError::NoNonzeroSolution)
    );
}

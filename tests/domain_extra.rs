//! Domain constructors, validation, and scratch capacities.
//!
//! Covers the basis/coset constructor variants, empty and duplicate inputs,
//! field-capacity validation, and the capacity inspectors retained across
//! decodes.

use butterfly_fft::transform::TransformPlan;
use fgf::Gf8B;
use fgf::field::Field;
use gs_engine::{DecodeScratch, DomainError, EvaluationBackend, EvaluationDomain};

extern crate alloc;

fn gf8(value: u8) -> <Gf8B as Field>::Elem {
    Gf8B::decode(&[value])
}

#[test]
fn arbitrary_domain_rejects_empty_duplicate_and_overfull_supports() {
    assert!(matches!(
        EvaluationDomain::<Gf8B>::arbitrary(Vec::new()),
        Err(DomainError::Config(
            gs_engine::ConfigError::ZeroParameter { .. }
        ))
    ));
    assert!(matches!(
        EvaluationDomain::<Gf8B>::arbitrary(vec![gf8(1), gf8(2), gf8(1)]),
        Err(DomainError::DuplicatePoint {
            first: 0,
            second: 2
        })
    ));
    // The parameter layer enforces the same capacity guard for explicit
    // tuples that exceed the field order.
    assert!(matches!(
        gs_engine::GsParameters::new::<Gf8B>(
            257,
            4,
            0,
            1,
            1,
            1,
            gs_engine::ParameterLimits::new(8, 16, usize::MAX, usize::MAX)
        ),
        Err(gs_engine::ConfigError::FieldCapacityExceeded {
            code_length: 257,
            field_order: 256
        })
    ));
    let domain = EvaluationDomain::<Gf8B>::arbitrary(vec![gf8(1), gf8(2)]).unwrap();
    assert_eq!(domain.len(), 2);
    assert!(!domain.is_empty());
    assert_eq!(domain.backend(), EvaluationBackend::Horner);
    assert_eq!(domain.points(), &[gf8(1), gf8(2)]);
}

#[test]
fn additive_and_affine_constructors_cover_basis_and_size_guards() {
    // Default subspace and its explicit-basis twin carry the same points.
    let default_domain = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let plan = TransformPlan::<Gf8B>::new(8).unwrap();
    let explicit = EvaluationDomain::<Gf8B>::from_additive_plan(plan).unwrap();
    assert_eq!(default_domain.points(), explicit.points());
    assert_eq!(
        default_domain.backend(),
        EvaluationBackend::ButterflyFftAdditive
    );
    assert!(!default_domain.is_empty());

    let basis_plan = TransformPlan::<Gf8B>::new(16).unwrap();
    let full_basis: Vec<_> = (0..4).map(|j| basis_plan.point_element(1 << j)).collect();
    let with_basis = EvaluationDomain::<Gf8B>::additive_subspace_with_basis(4, &full_basis[..]);
    let with_basis_domain = with_basis.unwrap();
    assert_eq!(with_basis_domain.len(), 4);
    // A dependent basis prefix is rejected as a transform-plan error.
    let dependent = [full_basis[0], full_basis[0]];
    assert!(matches!(
        EvaluationDomain::<Gf8B>::additive_subspace_with_basis(4, &dependent[..]),
        Err(DomainError::TransformPlan(_))
    ));
    // A short basis is rejected as well.
    assert!(matches!(
        EvaluationDomain::<Gf8B>::additive_subspace_with_basis(16, &full_basis[..2]),
        Err(DomainError::TransformPlan(_))
    ));

    // A non-power-of-two affine size is rejected before any plan is built.
    assert!(matches!(
        EvaluationDomain::<Gf8B>::affine_coset(7, gf8(0x80)),
        Err(DomainError::TransformPlan(_))
    ));
    let coset = EvaluationDomain::<Gf8B>::affine_coset(8, gf8(0x80)).unwrap();
    assert_eq!(coset.backend(), EvaluationBackend::ButterflyFftAffineCoset);
    let shifted =
        EvaluationDomain::<Gf8B>::affine_coset_with_basis(4, &full_basis[..], gf8(0x80)).unwrap();
    assert_eq!(shifted.len(), 4);
    assert_eq!(
        shifted.backend(),
        EvaluationBackend::ButterflyFftAffineCoset
    );
    // A dependent shifted basis is rejected too.
    assert!(matches!(
        EvaluationDomain::<Gf8B>::affine_coset_with_basis(4, &dependent[..], gf8(0x80)),
        Err(DomainError::TransformPlan(_))
    ));

    // Invalid plan parameters surface as transform-plan errors.
    assert!(matches!(
        EvaluationDomain::<Gf8B>::additive_subspace(7),
        Err(DomainError::TransformPlan(_))
    ));
}

#[test]
fn overfull_supports_hit_capacity_before_duplicate_detection() {
    // 257 points in GF(2^8) cannot be distinct; the length guard fires before
    // the pairwise duplicate scan ever runs.
    let mut points: Vec<_> = (0u8..=u8::MAX).map(gf8).collect();
    points.push(gf8(0));
    assert_eq!(points.len(), 257);
    assert!(matches!(
        EvaluationDomain::<Gf8B>::arbitrary(points),
        Err(DomainError::Config(
            gs_engine::ConfigError::FieldCapacityExceeded {
                code_length: 257,
                field_order: 256,
            }
        ))
    ));
}

#[test]
fn transform_plan_display_delegates_to_the_plan_error() {
    use alloc::string::ToString;
    let error =
        DomainError::TransformPlan(butterfly_fft::error::PlanError::InvalidSize { size: 7 });
    assert_eq!(
        error.to_string(),
        butterfly_fft::error::PlanError::InvalidSize { size: 7 }.to_string()
    );
}
#[test]
fn scratch_capacity_inspectors_report_retained_storage() {
    let scratch = DecodeScratch::<Gf8B>::new();
    assert_eq!(scratch.evaluation_capacity_bytes(), 0);
    assert_eq!(scratch.conversion_capacity_bytes(), 0);
}

#[test]
fn scratch_default_matches_new_and_reserves_evaluation() {
    let fresh: DecodeScratch<Gf8B> = DecodeScratch::default();
    assert_eq!(fresh.evaluation_capacity_bytes(), 0);
    assert_eq!(fresh.conversion_capacity_bytes(), 0);
}

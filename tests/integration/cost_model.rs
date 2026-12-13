//! Cost-model selectors: constructor/getter coverage and decision behavior.
//!
//! The selectors are pure functions of small cost keys; these tests pin the
//! constructor and getter surface, the re-encoding rate/length gate, and the
//! interpolation work-score arithmetic.

use gs_engine::cost::{interpolation_work, root_work};
use gs_engine::{
    BackendClass, DomainClass, EvaluationBackend, InterpolationBackend, InterpolationCostKey,
    ProductBackend, ProductCostKey, ReencodeCostKey, RootBackend, RootCostKey, ScoringBackend,
    ScoringCostKey, select_interpolation, select_product, select_reencode, select_root,
    select_scoring,
};

const SCALAR: BackendClass = BackendClass::new(1, true);
const SIMD: BackendClass = BackendClass::new(64, false);

#[test]
fn backend_class_constructor_and_getters_round_trip() {
    assert_eq!(BackendClass::new(1, true).lane_bytes(), 1);
    assert!(BackendClass::new(1, true).is_scalar());
    assert_eq!(BackendClass::new(64, false).lane_bytes(), 64);
    assert!(!BackendClass::new(64, false).is_scalar());
    assert!(BackendClass::detect::<fgf::Gf16>().lane_bytes() > 0);
}

#[test]
fn domain_class_maps_each_evaluation_backend() {
    assert_eq!(
        DomainClass::from(EvaluationBackend::Horner),
        DomainClass::Arbitrary
    );
    assert_eq!(
        DomainClass::from(EvaluationBackend::ButterflyFftAdditive),
        DomainClass::Additive
    );
    assert_eq!(
        DomainClass::from(EvaluationBackend::ButterflyFftAffineCoset),
        DomainClass::Affine
    );
}

#[test]
fn interpolation_selector_switches_at_the_module_crossover() {
    let base = InterpolationCostKey {
        field_bytes: 2,
        backend: SIMD,
        domain: DomainClass::Additive,
        points: gs_engine::MODULE_INTERPOLATION_CROSSOVER,
        multiplicity: 2,
        y_degree: 4,
        weighted_degree: 17,
        prepared: true,
    };
    assert_eq!(select_interpolation(base), InterpolationBackend::Module);
    assert_eq!(
        select_interpolation(InterpolationCostKey {
            points: base.points - 1,
            ..base
        }),
        InterpolationBackend::Koetter
    );
}

#[test]
fn scoring_and_product_selectors_follow_their_crossovers() {
    let small = ScoringCostKey {
        points: 1,
        candidates: 1,
        total_coefficients: 2,
        backend: SIMD,
    };
    assert_eq!(select_scoring(small), ScoringBackend::Horner);
    let large = ScoringCostKey {
        points: usize::MAX / 2,
        candidates: 64,
        total_coefficients: usize::MAX / 2,
        backend: SIMD,
    };
    assert_eq!(select_scoring(large), ScoringBackend::ButterflyFft);

    let tiny_field = ProductCostKey {
        left_coefficients: 100,
        right_coefficients: 100,
        output_coefficients: usize::MAX,
        batch: 32,
        field_order: 256,
        backend: SIMD,
    };
    assert_eq!(select_product(tiny_field), ProductBackend::Schoolbook);
    let large_product = ProductCostKey {
        left_coefficients: 100,
        right_coefficients: 100,
        output_coefficients: usize::MAX,
        batch: 32,
        field_order: 65_536,
        backend: SIMD,
    };
    assert_eq!(select_product(large_product), ProductBackend::Afft);
    let small_product = ProductCostKey {
        output_coefficients: 1,
        ..large_product
    };
    assert_eq!(select_product(small_product), ProductBackend::Schoolbook);
}

#[test]
fn root_selector_honors_backend_adaptation_and_crossover() {
    let adaptive = RootCostKey {
        weighted_coefficients: usize::MAX,
        y_degree: 4,
        target_precision: 16,
        backend: SCALAR,
        roth_ruckenstein_crossover: 20_000,
        backend_adaptive: true,
    };
    assert_eq!(select_root(adaptive), RootBackend::RothRuckenstein);
    let non_adaptive = RootCostKey {
        backend_adaptive: false,
        ..adaptive
    };
    assert_eq!(select_root(non_adaptive), RootBackend::Alekhnovich);
    let small = RootCostKey {
        weighted_coefficients: 7,
        ..non_adaptive
    };
    assert_eq!(select_root(small), RootBackend::RothRuckenstein);
}

#[test]
fn reencode_selector_gates_on_length_rate_and_work_scores() {
    // Below the minimum code length, re-encoding is never selected.
    let tiny = ReencodeCostKey {
        field_bytes: 2,
        backend: SIMD,
        code_length: gs_engine::REENCODE_MIN_CODE_LENGTH - 1,
        message_length: gs_engine::REENCODE_MIN_CODE_LENGTH - 2,
        multiplicity: 2,
        y_degree: 4,
    };
    assert!(!select_reencode(tiny));
    // Degenerate message lengths (empty or full-rate) stay direct.
    let empty = ReencodeCostKey {
        code_length: 64,
        message_length: 0,
        ..tiny
    };
    assert!(!select_reencode(empty));
    let full_rate = ReencodeCostKey {
        code_length: 64,
        message_length: 64,
        ..tiny
    };
    assert!(!select_reencode(full_rate));
    // High rate at sufficient length selects re-encoding; low rate does not.
    let high = ReencodeCostKey {
        code_length: 64,
        message_length: 60,
        ..tiny
    };
    assert!(select_reencode(high));
    let low = ReencodeCostKey {
        code_length: 64,
        message_length: 8,
        ..tiny
    };
    assert!(!select_reencode(low));
    // The crossover constants are the documented 3/4 rate gate at length 32.
    assert_eq!(gs_engine::REENCODE_RATE_NUMERATOR, 3);
    assert_eq!(gs_engine::REENCODE_RATE_DENOMINATOR, 4);
    assert_eq!(gs_engine::REENCODE_MIN_CODE_LENGTH, 32);

    assert_eq!(interpolation_work(45, 5, 4), 45 * 5 * 4);
    assert_eq!(interpolation_work(0, 5, 4), 0);
    assert_eq!(root_work(4, 5, 2), 5 * 5 * 5 * 2);
    assert_eq!(root_work(0, 1, 1), 1);
}

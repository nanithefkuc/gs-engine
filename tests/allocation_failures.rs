//! Allocation-failure paths via a threshold-refusing global allocator.
//!
//! The allocator grants every request until a case arms refusal, then fails
//! every further allocation by returning null. `Vec::try_reserve` observes
//! the refusal and the crate's `AllocationFailed` branch executes
//! deterministically on small inputs in milliseconds. Each case asserts the
//! documented caller-observable error variant, never allocator internals.
//!
//! This target uses a custom harness (`harness = false`, see `Cargo.toml`)
//! instead of the built-in test runner: refusal is process-global, and the
//! built-in runner's main thread allocates concurrently (result reporting,
//! output capture), which would abort inside the allocator. The custom `main`
//! runs every case serially on one thread, so refusal windows never overlap
//! any concurrent allocation. Each case builds its inputs with allocation
//! enabled, arms refusal only around the single fallible call, restores
//! allocation before asserting, and reports failures without allocating
//! while refused.

use std::alloc::{GlobalAlloc, Layout, System};

use fgf::Gf16;
use fgf::field::Field;
use gs_engine::{
    ConfigError, DecodeError, DecodeScratch, EvaluationDomain, GsParameters, GsPlan,
    InterpolationError, InterpolationPlan, KoetterScratch, ModuleScratch, ParameterLimits,
    interpolate_koetter, interpolate_module,
};
use poly_ring::AlekhnovichLimits;

const PARAMETER_LIMITS: ParameterLimits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
const ROOT_LIMITS: AlekhnovichLimits =
    AlekhnovichLimits::new(10_000_000, 1_000_000, usize::MAX, usize::MAX, 256);

/// When set, every nonzero allocation fails by returning null.
static REFUSING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct RefusingAllocator;

unsafe impl GlobalAlloc for RefusingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // Zero-sized layouts never allocate; refuse nothing spuriously.
        if layout.size() == 0 {
            // SAFETY: zero-sized request forwarded unchanged to the system allocator.
            return unsafe { System.alloc(layout) };
        }
        if REFUSING.load(std::sync::atomic::Ordering::SeqCst) {
            core::ptr::null_mut()
        } else {
            // SAFETY: the layout is forwarded unchanged to the system allocator.
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: pointers handed out by `alloc` above came from the system
        // allocator with the same layout; nulls never reach `dealloc`.
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // `realloc` with a nonzero new size allocates; refuse it consistently.
        if new_size != 0 && REFUSING.load(std::sync::atomic::Ordering::SeqCst) {
            return core::ptr::null_mut();
        }
        // SAFETY: the pointer came from the system allocator and the layout
        // is forwarded unchanged.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: RefusingAllocator = RefusingAllocator;

fn deny() {
    REFUSING.store(true, std::sync::atomic::Ordering::SeqCst);
}

fn allow() {
    REFUSING.store(false, std::sync::atomic::Ordering::SeqCst);
}

fn gf16(value: u16) -> <Gf16 as Field>::Elem {
    Gf16::decode(&value.to_le_bytes())
}

fn domain_of(points: Vec<<Gf16 as Field>::Elem>) -> EvaluationDomain<Gf16> {
    EvaluationDomain::arbitrary(points).unwrap()
}

fn small_parameters() -> GsParameters {
    GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, PARAMETER_LIMITS).unwrap()
}

fn small_points() -> Vec<<Gf16 as Field>::Elem> {
    (0..15).map(gf16).collect()
}

fn small_received(points: &[<Gf16 as Field>::Elem]) -> Vec<<Gf16 as Field>::Elem> {
    points.iter().map(|point| point.square()).collect()
}

fn is_allocation_failure(error: &DecodeError) -> bool {
    matches!(
        error,
        DecodeError::Config(ConfigError::AllocationFailed { .. })
            | DecodeError::Interpolation(InterpolationError::Config(
                ConfigError::AllocationFailed { .. }
            ))
            | DecodeError::Interpolation(InterpolationError::Polynomial(_))
            | DecodeError::Polynomial(_)
            | DecodeError::Roots(poly_ring::RootError::Polynomial(_))
    )
}

fn is_interpolation_allocation_failure(error: &InterpolationError) -> bool {
    matches!(
        error,
        InterpolationError::Config(ConfigError::AllocationFailed { .. })
            | InterpolationError::Polynomial(_)
    )
}

fn domain_construction_reports_allocation_failure() {
    // The transform-backed constructors reserve the point buffer up front;
    // under refusal they report the documented allocation failure. The
    // transform plan itself is built before refusal (its tables use
    // infallible allocation by design).
    use butterfly_fft::transform::TransformPlan;
    let plan = TransformPlan::<Gf16>::new(16).unwrap();
    deny();
    let result = EvaluationDomain::<Gf16>::from_additive_plan(plan);
    allow();
    let error = result.unwrap_err();
    assert!(matches!(
        error,
        gs_engine::DomainError::Config(ConfigError::AllocationFailed { .. })
    ));
}

fn koetter_interpolation_reports_allocation_failure() {
    let parameters = small_parameters();
    let points = small_points();
    let received = small_received(&points);
    deny();
    let result = interpolate_koetter::<Gf16>(parameters, &points, &received);
    allow();
    // `try_reserve` failure surfaces as `AllocationFailed`; polynomial
    // temporaries that cannot reserve surface as the ring config error the
    // interpolation layer documents. Both are caller-observable; accept both.
    let error = result.unwrap_err();
    assert!(is_interpolation_allocation_failure(&error));
}

fn module_interpolation_reports_allocation_failure() {
    let parameters = small_parameters();
    let points = small_points();
    let received = small_received(&points);
    deny();
    let result = interpolate_module::<Gf16>(parameters, &points, &received);
    allow();
    let error = result.unwrap_err();
    assert!(is_interpolation_allocation_failure(&error));
}

fn interpolation_plan_construction_reports_allocation_failure() {
    let parameters = small_parameters();
    let points = small_points();
    deny();
    let result = InterpolationPlan::<Gf16>::new(parameters, &points);
    allow();
    let error = result.unwrap_err();
    assert!(is_interpolation_allocation_failure(&error));
}

fn decoder_plan_construction_reports_allocation_failure() {
    let parameters = small_parameters();
    let points = small_points();
    let domain = domain_of(points);
    deny();
    let result = GsPlan::new(parameters, domain, ROOT_LIMITS);
    allow();
    let error = result.unwrap_err();
    assert!(matches!(
        error,
        DecodeError::Config(ConfigError::AllocationFailed { .. })
            | DecodeError::Interpolation(InterpolationError::Config(
                ConfigError::AllocationFailed { .. }
            ))
            | DecodeError::Domain(_)
            | DecodeError::Polynomial(_)
    ));
}

fn prepare_scratch_reports_allocation_failure() {
    let parameters = small_parameters();
    let points = small_points();
    let domain = domain_of(points);
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    deny();
    let result = plan.prepare_scratch(&mut scratch, &mut output);
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
}

fn koetter_scratch_reuse_reports_allocation_failure() {
    // A fresh scratch under refusal reaches the growth checks rather than
    // cold construction with pre-sized buffers.
    let parameters = small_parameters();
    let points = small_points();
    let received = small_received(&points);
    let mut scratch = KoetterScratch::<Gf16>::new();
    deny();
    let mut output = poly_ring::BivariatePolynomial::zero();
    let result = gs_engine::interpolate_koetter_into(
        parameters,
        &points,
        &received,
        &mut scratch,
        &mut output,
    );
    allow();
    let error = result.unwrap_err();
    assert!(is_interpolation_allocation_failure(&error));
}

fn module_scratch_reuse_reports_allocation_failure() {
    let parameters = small_parameters();
    let points = small_points();
    let received = small_received(&points);
    let plan = InterpolationPlan::<Gf16>::new(parameters, &points).unwrap();
    let mut scratch = ModuleScratch::<Gf16>::new();
    deny();
    let mut output = poly_ring::BivariatePolynomial::zero();
    let result = gs_engine::interpolate_module_into(
        parameters,
        &points,
        &received,
        &plan,
        None,
        &mut scratch,
        &mut output,
    );
    allow();
    let error = result.unwrap_err();
    assert!(is_interpolation_allocation_failure(&error));
}

fn decode_scored_into_reports_allocation_failure() {
    // A cold decode under refusal fails inside interpolation (module path),
    // before scoring; the error is the documented allocation failure.
    let parameters = small_parameters();
    let points = small_points();
    let received = small_received(&points);
    let domain = domain_of(points);
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    let mut distances = Vec::new();
    deny();
    let result = plan.decode_scored_into(&received, &mut scratch, &mut output, &mut distances);
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
}

fn horner_scoring_reports_allocation_failure() {
    // Scoring reserves its output and distance buffers up front; driving the
    // forced-Horner strategy directly under refusal executes those branches
    // without entering the transform or root-extraction paths.
    use gs_engine::ScoringStrategy;
    use gs_engine::score_candidates_with_strategy;
    let points = small_points();
    let domain = domain_of(points[..8].to_vec());
    let received = vec![gf16(3); 8];
    let candidate = poly_ring::Polynomial::<Gf16>::from_coefficients(&[gf16(3)]).unwrap();
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    deny();
    let result = score_candidates_with_strategy(
        &domain,
        &received,
        core::slice::from_ref(&candidate),
        0,
        ScoringStrategy::Horner,
        &mut scratch,
        &mut output,
    );
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
}

fn butterfly_fft_scoring_reports_allocation_failure() {
    // Forced butterfly-FFT scoring reserves its packed-evaluation and
    // conversion buffers up front; under refusal the failure surfaces as
    // the documented allocation failure before any transform executes.
    use gs_engine::ScoringStrategy;
    use gs_engine::score_candidates_with_strategy;
    let domain = EvaluationDomain::<Gf16>::additive_subspace(64).unwrap();
    let candidate =
        |value: u16| poly_ring::Polynomial::<Gf16>::from_coefficients(&[gf16(value)]).unwrap();
    let candidates = [candidate(1), candidate(2), candidate(3), candidate(4)];
    let received = vec![gf16(1); 64];
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    deny();
    let result = score_candidates_with_strategy(
        &domain,
        &received,
        &candidates,
        64,
        ScoringStrategy::ButterflyFft,
        &mut scratch,
        &mut output,
    );
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
}

fn transposed_horner_scoring_reports_allocation_failure() {
    // More candidates than points takes the transposed Horner loop, whose
    // shared distance buffer grows once up front; a pre-grown output skips
    // the dispatch reservation so refusal lands on that growth instead.
    use gs_engine::ScoringStrategy;
    use gs_engine::score_candidates_with_strategy;
    let points = small_points();
    let domain = domain_of(points[..8].to_vec());
    let received = vec![gf16(3); 8];
    let candidates: Vec<poly_ring::Polynomial<Gf16>> = (0..20u16)
        .map(|value| poly_ring::Polynomial::<Gf16>::from_coefficients(&[gf16(value)]).unwrap())
        .collect();
    let mut scratch = DecodeScratch::new();
    let mut output: Vec<poly_ring::Polynomial<Gf16>> = Vec::with_capacity(20);
    deny();
    let result = score_candidates_with_strategy(
        &domain,
        &received,
        &candidates,
        8,
        ScoringStrategy::Horner,
        &mut scratch,
        &mut output,
    );
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
}

fn scored_decode_after_oversized_warmup_reports_allocation_failure() {
    // Warming the shared scratch on a larger geometry retains capacity
    // everywhere, so a smaller decode under refusal passes interpolation
    // and root extraction without growing and reaches the scoring-stage
    // distance reservation, which reports the documented allocation
    // failure and clears both buffers.
    let limits = PARAMETER_LIMITS;
    let big_params = GsParameters::search::<Gf16>(64, 8, 6, limits).unwrap();
    let big_points: Vec<_> = (0..64u16).map(gf16).collect();
    let big_domain = domain_of(big_points.clone());
    let big_plan = GsPlan::new(big_params, big_domain, ROOT_LIMITS).unwrap();
    let big_message =
        poly_ring::Polynomial::<Gf16>::from_coefficients(&[gf16(7), gf16(11)]).unwrap();
    let big_received = big_message.evaluate_many(&big_points).unwrap();
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    big_plan
        .decode_into(&big_received, &mut scratch, &mut output)
        .unwrap();
    assert!(output.contains(&big_message));

    let parameters = small_parameters();
    let points = small_points();
    let received = small_received(&points);
    let domain = domain_of(points);
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();
    let mut output = Vec::new();
    plan.decode_into(&received, &mut scratch, &mut output)
        .unwrap();
    assert!(!output.is_empty());
    let mut distances = Vec::new();
    deny();
    let result = plan.decode_scored_into(&received, &mut scratch, &mut output, &mut distances);
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
    assert!(output.is_empty());
    assert!(distances.is_empty());
}

fn prepare_scratch_output_reserve_reports_allocation_failure() {
    // A scratch warmed by preparation retains root-candidate capacity, so a
    // second preparation with fresh output under refusal passes the
    // candidate reservation and fails on the decoded-candidate output
    // reservation instead.
    let parameters = small_parameters();
    let points = small_points();
    let domain = domain_of(points);
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    plan.prepare_scratch(&mut scratch, &mut output).unwrap();
    assert!(output.capacity() >= parameters.y_degree());
    let mut output = Vec::new();
    deny();
    let result = plan.prepare_scratch(&mut scratch, &mut output);
    allow();
    let error = result.unwrap_err();
    assert!(matches!(
        error,
        DecodeError::Config(ConfigError::AllocationFailed { .. })
    ));
}

fn fast_knh_product_tree_reports_allocation_failure() {
    // The product-tree reservation precedes the weighted-degree one, so a
    // fresh scratch under refusal reports the tree failure deterministically.
    use gs_engine::FastKnhScratch;
    use gs_engine::interpolate_fast_knh_into;
    let parameters = GsParameters::new::<fgf::Gf8B>(7, 2, 2, 1, 2, 4, PARAMETER_LIMITS).unwrap();
    let points: Vec<_> = (1u8..=7).map(|value| fgf::Gf8B::decode(&[value])).collect();
    let values: Vec<_> = points.iter().copied().map(|point| point.square()).collect();
    let mut scratch = FastKnhScratch::<fgf::Gf8B>::new();
    let mut output = poly_ring::BivariatePolynomial::zero();
    deny();
    let result = interpolate_fast_knh_into(parameters, &points, &values, &mut scratch, &mut output);
    allow();
    let error = result.unwrap_err();
    assert!(is_interpolation_allocation_failure(&error));
}

fn reference_monomials_report_allocation_failure() {
    // The monomial enumeration reserves its output up front with no
    // infallible prefix allocation, so refusal reports the documented
    // allocation failure.
    let parameters = small_parameters();
    deny();
    let result = gs_engine::reference_monomials(parameters);
    allow();
    let error = result.unwrap_err();
    assert!(matches!(
        error,
        InterpolationError::Config(ConfigError::AllocationFailed { .. })
    ));
}

fn reference_oracle_reports_allocation_failure() {
    // The explicit reference matrix is reserved through the checked geometry
    // helper, so driving the full oracle under refusal surfaces the
    // allocation failure instead of solving.
    let parameters = GsParameters::new::<fgf::Gf8B>(7, 2, 2, 1, 2, 4, PARAMETER_LIMITS).unwrap();
    let points: Vec<_> = (1u8..=7).map(|value| fgf::Gf8B::decode(&[value])).collect();
    let values: Vec<_> = points.iter().copied().map(|point| point.square()).collect();
    deny();
    let result = gs_engine::interpolate_reference::<fgf::Gf8B>(
        parameters,
        &points,
        &values,
        gs_engine::ReferenceInterpolationLimits::new(usize::MAX, usize::MAX),
    );
    allow();
    let error = result.unwrap_err();
    assert!(is_interpolation_allocation_failure(&error));
}

fn additive_prepare_scratch_reports_allocation_failure() {
    // Transform domains reserve evaluation scratch during preparation; under
    // refusal that reservation reports the documented failure.
    let parameters = GsParameters::search::<Gf16>(16, 4, 6, PARAMETER_LIMITS).unwrap();
    let domain = EvaluationDomain::<Gf16>::additive_subspace(16).unwrap();
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    deny();
    let result = plan.prepare_scratch(&mut scratch, &mut output);
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
}

fn reencode_decode_reports_allocation_failure() {
    // The factor-reduced path interpolates its helper first; a fresh scratch
    // under refusal fails there with the documented error before any
    // factor-reduced arithmetic runs.
    let parameters = small_parameters();
    let points = small_points();
    let received = small_received(&points);
    let domain = domain_of(points);
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS)
        .unwrap()
        .with_reencode(true)
        .unwrap();
    assert!(plan.uses_reencode());
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    deny();
    let result = plan.decode_into(&received, &mut scratch, &mut output);
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
    assert!(output.is_empty());
}

fn transform_module_interpolation_reports_allocation_failure() {
    // The inverse-transform received-word path reserves its row buffers up
    // front; a fresh scratch under refusal fails there, and the failure
    // propagates through the module entry point.
    let parameters = GsParameters::search::<Gf16>(16, 4, 6, PARAMETER_LIMITS).unwrap();
    let domain = EvaluationDomain::<Gf16>::additive_subspace(16).unwrap();
    let points = domain.points().to_vec();
    let received: Vec<_> = points.iter().copied().map(|point| point.square()).collect();
    let plan = InterpolationPlan::<Gf16>::new_with_domain(parameters, &domain).unwrap();
    let mut scratch = ModuleScratch::<Gf16>::new();
    let mut output = poly_ring::BivariatePolynomial::zero();
    deny();
    let result = gs_engine::interpolate_module_into(
        parameters,
        &points,
        &received,
        &plan,
        Some(&domain),
        &mut scratch,
        &mut output,
    );
    allow();
    let error = result.unwrap_err();
    assert!(is_interpolation_allocation_failure(&error));
}

fn butterfly_fft_scoring_with_grown_output_reports_allocation_failure() {
    // A pre-grown output skips the dispatch reservation, so refusal lands on
    // the packed-evaluation growth inside the butterfly-FFT scorer.
    use gs_engine::ScoringStrategy;
    use gs_engine::score_candidates_with_strategy;
    let domain = EvaluationDomain::<Gf16>::additive_subspace(64).unwrap();
    let candidate =
        |value: u16| poly_ring::Polynomial::<Gf16>::from_coefficients(&[gf16(value)]).unwrap();
    let candidates = [candidate(1), candidate(2), candidate(3), candidate(4)];
    let received = vec![gf16(1); 64];
    let mut scratch = DecodeScratch::new();
    let mut output: Vec<poly_ring::Polynomial<Gf16>> = Vec::with_capacity(4);
    deny();
    let result = score_candidates_with_strategy(
        &domain,
        &received,
        &candidates,
        64,
        ScoringStrategy::ButterflyFft,
        &mut scratch,
        &mut output,
    );
    allow();
    let error = result.unwrap_err();
    assert!(is_allocation_failure(&error));
}

fn parameter_search_without_allocation_reports_capacity_or_success() {
    // Parameter search is pure checked arithmetic with no heap reservation,
    // so it succeeds even under refusal; this pins that observable behavior
    // (no allocation, no panic) rather than an error variant.
    deny();
    let result = GsParameters::search::<Gf16>(15, 4, 6, PARAMETER_LIMITS);
    allow();
    let parameters = result.unwrap();
    assert!(parameters.code_length() == 15);
}

fn main() {
    // Serial, single-threaded: refusal is process-global and must never
    // overlap any concurrent allocation.
    let cases: &[(&str, fn())] = &[
        (
            "domain_construction_reports_allocation_failure",
            domain_construction_reports_allocation_failure,
        ),
        (
            "koetter_interpolation_reports_allocation_failure",
            koetter_interpolation_reports_allocation_failure,
        ),
        (
            "module_interpolation_reports_allocation_failure",
            module_interpolation_reports_allocation_failure,
        ),
        (
            "interpolation_plan_construction_reports_allocation_failure",
            interpolation_plan_construction_reports_allocation_failure,
        ),
        (
            "decoder_plan_construction_reports_allocation_failure",
            decoder_plan_construction_reports_allocation_failure,
        ),
        (
            "prepare_scratch_reports_allocation_failure",
            prepare_scratch_reports_allocation_failure,
        ),
        (
            "koetter_scratch_reuse_reports_allocation_failure",
            koetter_scratch_reuse_reports_allocation_failure,
        ),
        (
            "module_scratch_reuse_reports_allocation_failure",
            module_scratch_reuse_reports_allocation_failure,
        ),
        (
            "decode_scored_into_reports_allocation_failure",
            decode_scored_into_reports_allocation_failure,
        ),
        (
            "horner_scoring_reports_allocation_failure",
            horner_scoring_reports_allocation_failure,
        ),
        (
            "butterfly_fft_scoring_reports_allocation_failure",
            butterfly_fft_scoring_reports_allocation_failure,
        ),
        (
            "transposed_horner_scoring_reports_allocation_failure",
            transposed_horner_scoring_reports_allocation_failure,
        ),
        (
            "scored_decode_after_oversized_warmup_reports_allocation_failure",
            scored_decode_after_oversized_warmup_reports_allocation_failure,
        ),
        (
            "prepare_scratch_output_reserve_reports_allocation_failure",
            prepare_scratch_output_reserve_reports_allocation_failure,
        ),
        (
            "fast_knh_product_tree_reports_allocation_failure",
            fast_knh_product_tree_reports_allocation_failure,
        ),
        (
            "reference_monomials_report_allocation_failure",
            reference_monomials_report_allocation_failure,
        ),
        (
            "reference_oracle_reports_allocation_failure",
            reference_oracle_reports_allocation_failure,
        ),
        (
            "additive_prepare_scratch_reports_allocation_failure",
            additive_prepare_scratch_reports_allocation_failure,
        ),
        (
            "reencode_decode_reports_allocation_failure",
            reencode_decode_reports_allocation_failure,
        ),
        (
            "transform_module_interpolation_reports_allocation_failure",
            transform_module_interpolation_reports_allocation_failure,
        ),
        (
            "butterfly_fft_scoring_with_grown_output_reports_allocation_failure",
            butterfly_fft_scoring_with_grown_output_reports_allocation_failure,
        ),
        (
            "parameter_search_without_allocation_reports_capacity_or_success",
            parameter_search_without_allocation_reports_capacity_or_success,
        ),
    ];
    let mut failures = 0;
    for (name, case) in cases {
        let result = std::panic::catch_unwind(*case);
        match result {
            Ok(()) => println!("ok: {name}"),
            Err(_) => {
                failures += 1;
                println!("FAILED: {name}");
            }
        }
    }
    if failures > 0 {
        println!("{failures} case(s) failed");
        std::process::exit(1);
    }
    println!("all {} cases passed", cases.len());
}

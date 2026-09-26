//! Candidate scoring: empty sets, transposed Horner path, and FFT guards.
//!
//! The scorer filters candidates by exact Hamming distance. These tests cover
//! the early empty-candidate return, the transposed Horner path taken when
//! candidates outnumber points, and the forced-strategy guards that require a
//! transform domain.

#![cfg(feature = "internals")]

use butterfly_fft::kernel::ButterflyKernels;
use fgf::field::Field;
use fgf::{Gf8B, Gf16};
use gs_engine::{
    DecodeError, DecodeScratch, EvaluationDomain, ScoringStrategy, score_candidates_with_strategy,
};
use poly_ring::Polynomial;

fn element<F: Field>(value: u64) -> F::Elem {
    F::decode(&value.to_le_bytes()[..F::BYTES])
}

fn candidate<F: ButterflyKernels>(degree: usize, seed: usize) -> Polynomial<F> {
    let coefficients: Vec<_> = (0..=degree)
        .map(|index| element::<F>((seed * 251 + index * 17 + 1) as u64))
        .collect();
    Polynomial::from_coefficients(&coefficients).unwrap()
}

#[test]
fn empty_candidates_clear_output_without_scoring() {
    let domain = EvaluationDomain::<Gf16>::additive_subspace(16).unwrap();
    let received = vec![element::<Gf16>(1); domain.len()];
    let mut output = vec![candidate::<Gf16>(2, 9)];
    score_candidates_with_strategy(
        &domain,
        &received,
        &[],
        0,
        ScoringStrategy::Auto,
        &mut DecodeScratch::new(),
        &mut output,
    )
    .unwrap();
    assert!(output.is_empty());

    // Forced strategies agree on the empty input as well.
    for strategy in [ScoringStrategy::Horner, ScoringStrategy::ButterflyFft] {
        let mut output = vec![candidate::<Gf16>(2, 9)];
        score_candidates_with_strategy(
            &domain,
            &received,
            &[],
            0,
            strategy,
            &mut DecodeScratch::new(),
            &mut output,
        )
        .unwrap();
        assert!(output.is_empty());
    }
}

#[test]
fn horner_transposed_path_scores_more_candidates_than_points() {
    // Eight points with ten constant candidates: the scorer takes the
    // transposed loop (candidates outer would repeat point scans) and keeps
    // exactly the candidates within radius.
    let points: Vec<_> = (1u8..=8).map(|value| Gf8B::decode(&[value])).collect();
    let domain = EvaluationDomain::<Gf8B>::arbitrary(points.clone()).unwrap();
    let candidates: Vec<_> = (0u8..10)
        .map(|value| Polynomial::<Gf8B>::from_coefficients(&[Gf8B::decode(&[value])]).unwrap())
        .collect();
    let received = vec![Gf8B::decode(&[3]); points.len()];
    let mut horner = Vec::new();
    score_candidates_with_strategy(
        &domain,
        &received,
        &candidates,
        0,
        ScoringStrategy::Horner,
        &mut DecodeScratch::new(),
        &mut horner,
    )
    .unwrap();
    assert_eq!(horner.len(), 1);
    assert_eq!(
        horner[0],
        Polynomial::<Gf8B>::from_coefficients(&[Gf8B::decode(&[3])]).unwrap()
    );

    // A generous radius keeps every candidate, proving the transposed loop
    // records distances for all of them rather than stopping early.
    let mut all = Vec::new();
    score_candidates_with_strategy(
        &domain,
        &received,
        &candidates,
        points.len(),
        ScoringStrategy::Horner,
        &mut DecodeScratch::new(),
        &mut all,
    )
    .unwrap();
    assert_eq!(all, candidates);
}

#[test]
fn forced_butterfly_fft_requires_a_transform_domain() {
    let points: Vec<_> = (1u8..=8).map(|value| Gf8B::decode(&[value])).collect();
    let domain = EvaluationDomain::<Gf8B>::arbitrary(points).unwrap();
    let candidates = vec![candidate::<Gf8B>(1, 5)];
    let received = vec![Gf8B::decode(&[0]); 8];
    // Forcing the FFT path on an arbitrary domain fails at the plan guard;
    // the error is the documented internal invariant, not a silent fallback.
    let error = score_candidates_with_strategy(
        &domain,
        &received,
        &candidates,
        8,
        ScoringStrategy::ButterflyFft,
        &mut DecodeScratch::new(),
        &mut Vec::new(),
    )
    .unwrap_err();
    assert!(matches!(error, DecodeError::InternalInvariant { .. }));
}

#[test]
fn butterfly_fft_rejects_candidates_beyond_the_transform_size() {
    let domain = EvaluationDomain::<Gf16>::additive_subspace(8).unwrap();
    let oversized = candidate::<Gf16>(8, 11);
    assert!(oversized.coefficient_count() > domain.len());
    let received = vec![element::<Gf16>(0); domain.len()];
    let error = score_candidates_with_strategy(
        &domain,
        &received,
        &[oversized],
        8,
        ScoringStrategy::ButterflyFft,
        &mut DecodeScratch::new(),
        &mut Vec::new(),
    )
    .unwrap_err();
    assert!(matches!(error, DecodeError::InternalInvariant { .. }));
}

#[test]
fn reused_output_slots_are_overwritten_not_appended() {
    let domain = EvaluationDomain::<Gf16>::additive_subspace(16).unwrap();
    let first = candidate::<Gf16>(2, 1);
    let received = first.evaluate_many(domain.points()).unwrap();
    let second = candidate::<Gf16>(2, 2);
    let mut output = vec![second.clone(), second.clone()];
    score_candidates_with_strategy(
        &domain,
        &received,
        core::slice::from_ref(&first),
        0,
        ScoringStrategy::Horner,
        &mut DecodeScratch::new(),
        &mut output,
    )
    .unwrap();
    // The stale two-entry output is truncated to the single accepted
    // candidate, with the first slot overwritten in place.
    assert_eq!(output, vec![first]);
}

use fgf::field::Field;
use fgf::{Gf8B, Gf16};
use gs_engine::{
    DecodeError, DecodeScratch, DomainError, EvaluationBackend, EvaluationDomain, GsParameters,
    GsPlan, ParameterLimits,
};
use poly_ring::{AlekhnovichLimits, Polynomial};

const ROOT_LIMITS: AlekhnovichLimits =
    AlekhnovichLimits::new(10_000_000, 1_000_000, usize::MAX, usize::MAX, 256);

fn gf8(value: u8) -> <Gf8B as Field>::Elem {
    Gf8B::decode(&[value])
}

fn gf16(value: u16) -> <Gf16 as Field>::Elem {
    Gf16::decode(&value.to_le_bytes())
}

fn polynomial<F: fgf::kernel::FieldKernels>(coefficients: &[F::Elem]) -> Polynomial<F> {
    Polynomial::from_coefficients(coefficients).unwrap()
}

fn distance<F: fgf::kernel::FieldKernels>(
    candidate: &Polynomial<F>,
    points: &[F::Elem],
    received: &[F::Elem],
) -> usize {
    points
        .iter()
        .zip(received)
        .filter(|&(point, symbol)| candidate.evaluate(*point) != *symbol)
        .count()
}

#[test]
fn decodes_six_errors_beyond_unique_radius_for_15_5_rs() {
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, parameter_limits).unwrap();
    let points: Vec<_> = (0..15).map(gf16).collect();
    let message = polynomial::<Gf16>(&[
        gf16(0x1234),
        gf16(0xabcd),
        gf16(0x0108),
        gf16(0xbeef),
        gf16(0x2222),
    ]);
    let mut received = message.evaluate_many(&points).unwrap();
    for (offset, value) in received[9..].iter_mut().enumerate() {
        *value = value.add(gf16((offset + 1) as u16));
    }

    let domain = EvaluationDomain::arbitrary(points.clone()).unwrap();
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();
    let mut scratch = DecodeScratch::new();
    let mut candidates = Vec::new();
    let count = plan
        .decode_into(&received, &mut scratch, &mut candidates)
        .unwrap();

    assert_eq!(count, candidates.len());
    assert!(candidates.contains(&message));
    assert!(
        candidates
            .iter()
            .all(|candidate| distance(candidate, &points, &received) <= 6)
    );

    let second_message = polynomial::<Gf16>(&[
        gf16(0x4444),
        gf16(0x3333),
        gf16(0x0201),
        gf16(0x7777),
        gf16(0x9999),
    ]);
    let mut second_received = second_message.evaluate_many(&points).unwrap();
    for (offset, value) in second_received[9..].iter_mut().enumerate() {
        *value = value.add(gf16((offset + 19) as u16));
    }
    let mut fresh = Vec::new();
    plan.decode_into(&second_received, &mut scratch, &mut candidates)
        .unwrap();
    plan.decode_into(&second_received, &mut DecodeScratch::new(), &mut fresh)
        .unwrap();
    assert_eq!(candidates, fresh);
    assert!(candidates.contains(&second_message));
}

#[test]
fn forced_reencode_matches_direct_on_wide_y_geometry() {
    // An `ell > s` geometry exercises the factor-reduced rows above the
    // multiplicity (exact `Psi` division during reconstruction) and the
    // Lucas-parity-skipped binomial terms; the forced re-encoding list must
    // match the direct path exactly on corrupted words.
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, parameter_limits).unwrap();
    assert!(parameters.y_degree() > parameters.multiplicity());
    let points: Vec<_> = (0..15).map(gf16).collect();
    let message = polynomial::<Gf16>(&[
        gf16(0x1234),
        gf16(0xabcd),
        gf16(0x0108),
        gf16(0xbeef),
        gf16(0x2222),
    ]);
    let mut received = message.evaluate_many(&points).unwrap();
    for (offset, value) in received[9..].iter_mut().enumerate() {
        *value = value.add(gf16((offset + 1) as u16));
    }
    let plan = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points.clone()).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let forced = plan.clone().with_reencode(true).unwrap();
    assert!(forced.uses_reencode());
    let mut direct_out = Vec::new();
    plan.decode_into(&received, &mut DecodeScratch::new(), &mut direct_out)
        .unwrap();
    let mut forced_out = Vec::new();
    forced
        .decode_into(&received, &mut DecodeScratch::new(), &mut forced_out)
        .unwrap();
    assert_eq!(forced_out, direct_out);
    assert!(forced_out.contains(&message));
    assert!(
        forced_out
            .iter()
            .all(|candidate| distance(candidate, &points, &received) <= 6)
    );
}

#[test]
fn forced_reencode_matches_direct_at_high_multiplicity() {
    // A high-multiplicity tuple (`s = 6`) drives the reduced-module rows
    // through both the `G_rem` and `Psi` prefactor arms across many `Y`
    // rows; the forced re-encoding list must match the direct path exactly.
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::search::<Gf16>(15, 5, 6, parameter_limits).unwrap();
    assert!(parameters.multiplicity() >= 3);
    assert!(parameters.y_degree() > parameters.multiplicity());
    let points: Vec<_> = (0..15).map(gf16).collect();
    let message = polynomial::<Gf16>(&[gf16(3), gf16(17), gf16(29), gf16(43), gf16(71), gf16(113)]);
    let mut received = message.evaluate_many(&points).unwrap();
    for (offset, value) in received[9..].iter_mut().enumerate() {
        *value = value.add(gf16((offset + 31) as u16));
    }
    let plan = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points.clone()).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let forced = plan.clone().with_reencode(true).unwrap();
    assert!(forced.uses_reencode());
    let mut direct_out = Vec::new();
    plan.decode_into(&received, &mut DecodeScratch::new(), &mut direct_out)
        .unwrap();
    let mut forced_out = Vec::new();
    forced
        .decode_into(&received, &mut DecodeScratch::new(), &mut forced_out)
        .unwrap();
    assert_eq!(forced_out, direct_out);
    assert!(forced_out.contains(&message));
}

#[test]
fn scored_decode_matches_decode_and_records_exact_distances() {
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, parameter_limits).unwrap();
    let points: Vec<_> = (0..15).map(gf16).collect();
    let message = polynomial::<Gf16>(&[
        gf16(0x1234),
        gf16(0xabcd),
        gf16(0x0108),
        gf16(0xbeef),
        gf16(0x2222),
    ]);
    let mut received = message.evaluate_many(&points).unwrap();
    for (offset, value) in received[9..].iter_mut().enumerate() {
        *value = value.add(gf16((offset + 1) as u16));
    }

    let domain = EvaluationDomain::arbitrary(points.clone()).unwrap();
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();
    let mut scratch = DecodeScratch::new();

    // The scored candidates and their order match the plain decode exactly.
    let mut plain = Vec::new();
    plan.decode_into(&received, &mut scratch, &mut plain)
        .unwrap();
    let mut scored = Vec::new();
    let mut distances = Vec::new();
    let count = plan
        .decode_scored_into(&received, &mut scratch, &mut scored, &mut distances)
        .unwrap();
    assert_eq!(count, scored.len());
    assert_eq!(scored, plain);

    // Each recorded distance is the exact Hamming distance of its candidate,
    // parallel to `scored`, and within the target radius.
    assert_eq!(distances.len(), scored.len());
    for (candidate, &recorded) in scored.iter().zip(&distances) {
        assert_eq!(recorded, distance(candidate, &points, &received));
        assert!(recorded <= 6);
    }
    assert!(scored.contains(&message));

    // A shorter candidate list on a second word truncates the distance sink to
    // the new length rather than leaving stale entries.
    let clean = message.evaluate_many(&points).unwrap();
    plan.decode_scored_into(&clean, &mut scratch, &mut scored, &mut distances)
        .unwrap();
    assert_eq!(distances.len(), scored.len());
    for (candidate, &recorded) in scored.iter().zip(&distances) {
        assert_eq!(recorded, distance(candidate, &points, &clean));
    }

    // A received-length mismatch clears both buffers before returning.
    assert_eq!(
        plan.decode_scored_into(&[gf16(0); 3], &mut scratch, &mut scored, &mut distances),
        Err(DecodeError::ReceivedLength {
            expected: 15,
            got: 3,
        })
    );
    assert!(scored.is_empty());
    assert!(distances.is_empty());
}

#[test]
fn small_gf8_decode_matches_every_bounded_polynomial_and_butterfly_fft() {
    let parameter_limits = ParameterLimits::new(4, 8, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf8B>(4, 0, 2, 1, 2, 1, parameter_limits).unwrap();
    let butterfly_fft_domain = EvaluationDomain::<Gf8B>::additive_subspace(4).unwrap();
    let points = butterfly_fft_domain.points().to_vec();
    let received = [gf8(7), gf8(7), gf8(9), gf8(9)];

    let arbitrary_plan = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points.clone()).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let butterfly_fft_plan = GsPlan::new(parameters, butterfly_fft_domain, ROOT_LIMITS).unwrap();
    assert_eq!(arbitrary_plan.domain().backend(), EvaluationBackend::Horner);
    assert_eq!(
        butterfly_fft_plan.domain().backend(),
        EvaluationBackend::ButterflyFftAdditive
    );

    let mut exhaustive = Vec::new();
    for value in u8::MIN..=u8::MAX {
        let candidate = polynomial::<Gf8B>(&[gf8(value)]);
        if distance(&candidate, &points, &received) <= parameters.target_radius() {
            exhaustive.push(candidate);
        }
    }
    let mut arbitrary = Vec::new();
    let mut accelerated = Vec::new();
    let mut arbitrary_scratch = DecodeScratch::new();
    let mut accelerated_scratch = DecodeScratch::new();
    arbitrary_plan
        .decode_into(&received, &mut arbitrary_scratch, &mut arbitrary)
        .unwrap();
    butterfly_fft_plan
        .decode_into(&received, &mut accelerated_scratch, &mut accelerated)
        .unwrap();

    assert_eq!(arbitrary, exhaustive);
    assert_eq!(accelerated, exhaustive);
    assert_eq!(accelerated.len(), 2);
}

#[test]
fn affine_coset_scoring_matches_horner() {
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::search::<Gf8B>(8, 2, 3, parameter_limits).unwrap();
    let coset = EvaluationDomain::<Gf8B>::affine_coset(8, gf8(0x80)).unwrap();
    let points = coset.points().to_vec();
    let message = polynomial::<Gf8B>(&[gf8(11), gf8(29), gf8(47)]);
    let mut received = message.evaluate_many(&points).unwrap();
    for (offset, value) in received[5..].iter_mut().enumerate() {
        *value = value.add(gf8((offset + 1) as u8));
    }

    let arbitrary = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let accelerated = GsPlan::new(parameters, coset, ROOT_LIMITS).unwrap();
    assert_eq!(
        accelerated.domain().backend(),
        EvaluationBackend::ButterflyFftAffineCoset
    );
    let mut arbitrary_roots = Vec::new();
    let mut accelerated_roots = Vec::new();
    arbitrary
        .decode_into(&received, &mut DecodeScratch::new(), &mut arbitrary_roots)
        .unwrap();
    accelerated
        .decode_into(&received, &mut DecodeScratch::new(), &mut accelerated_roots)
        .unwrap();

    assert_eq!(accelerated_roots, arbitrary_roots);
    assert!(accelerated_roots.contains(&message));
}

#[test]
fn plan_accessors_and_scratch_preparation_cover_the_decoded_geometry() {
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, parameter_limits).unwrap();
    let points: Vec<_> = (0..15).map(gf16).collect();
    let domain = EvaluationDomain::arbitrary(points.clone()).unwrap();
    let plan = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();

    assert_eq!(plan.parameters(), parameters);
    assert_eq!(plan.domain().points(), points.as_slice());
    assert_eq!(plan.root_limits(), ROOT_LIMITS);
    assert!(!plan.uses_reencode());

    // Preparing scratch reserves candidate capacity implied by the plan.
    let mut scratch = DecodeScratch::new();
    let mut output = Vec::new();
    plan.prepare_scratch(&mut scratch, &mut output).unwrap();
    assert!(output.capacity() >= parameters.y_degree());

    // Preparing twice is idempotent, and decoding after preparation matches a
    // cold decode exactly.
    let message = polynomial::<Gf16>(&[gf16(3), gf16(1), gf16(4)]);
    let received = message.evaluate_many(&points).unwrap();
    plan.prepare_scratch(&mut scratch, &mut output).unwrap();
    let mut cold = Vec::new();
    plan.decode_into(&received, &mut DecodeScratch::new(), &mut cold)
        .unwrap();
    plan.decode_into(&received, &mut scratch, &mut output)
        .unwrap();
    assert_eq!(output, cold);
    assert!(output.contains(&message));

    // Forcing re-encoding on and off changes the path but not the list.
    let reencoded = plan.clone().with_reencode(true).unwrap();
    assert!(reencoded.uses_reencode());
    let mut reencoded_out = Vec::new();
    reencoded
        .decode_into(&received, &mut DecodeScratch::new(), &mut reencoded_out)
        .unwrap();
    assert_eq!(reencoded_out, output);
    let direct = reencoded.with_reencode(false).unwrap();
    assert!(!direct.uses_reencode());
}

#[test]
fn root_limit_failure_clears_output_before_returning() {
    // A zero output-root budget makes root extraction fail on any nonzero
    // interpolation polynomial; the decode clears stale output first.
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, parameter_limits).unwrap();
    let points: Vec<_> = (0..15).map(gf16).collect();
    let message = polynomial::<Gf16>(&[gf16(3), gf16(1), gf16(4)]);
    let received = message.evaluate_many(&points).unwrap();
    let plan = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points).unwrap(),
        poly_ring::AlekhnovichLimits::new(10_000_000, 1_000_000, usize::MAX, usize::MAX, 0),
    )
    .unwrap();
    let mut output = vec![message.clone()];
    let error = plan
        .decode_into(&received, &mut DecodeScratch::new(), &mut output)
        .unwrap_err();
    assert!(matches!(error, DecodeError::Roots(_)));
    assert!(output.is_empty());
}

#[test]
fn reencode_override_toggles_the_factor_reduced_path() {
    // A high-rate geometry decodes identically with the override on or off;
    // the toggle itself is the observable contract.
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::search::<Gf8B>(8, 5, 1, parameter_limits).unwrap();
    let points: Vec<_> = (0..8u8).map(gf8).collect();
    let message = polynomial::<Gf8B>(&[gf8(11), gf8(29), gf8(47)]);
    let received = message.evaluate_many(&points).unwrap();
    let plan: GsPlan<Gf8B> = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let forced = plan.clone().with_reencode(true).unwrap();
    assert!(forced.uses_reencode());
    let mut forced_out = Vec::new();
    forced
        .decode_into(&received, &mut DecodeScratch::new(), &mut forced_out)
        .unwrap();
    let direct = forced.with_reencode(false).unwrap();
    assert!(!direct.uses_reencode());
    let mut direct_out = Vec::new();
    direct
        .decode_into(&received, &mut DecodeScratch::new(), &mut direct_out)
        .unwrap();
    assert_eq!(forced_out, direct_out);
    assert!(direct_out.contains(&message));
}

#[test]
fn failed_decodes_clear_stale_output_before_returning() {
    let parameter_limits = ParameterLimits::new(4, 8, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf8B>(4, 0, 2, 1, 2, 1, parameter_limits).unwrap();
    let plan = GsPlan::new(
        parameters,
        EvaluationDomain::<Gf8B>::additive_subspace(4).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    // A length mismatch clears pre-existing output entries.
    let mut output = vec![polynomial::<Gf8B>(&[gf8(99)])];
    assert_eq!(
        plan.decode_into(&[gf8(0); 3], &mut DecodeScratch::new(), &mut output),
        Err(DecodeError::ReceivedLength {
            expected: 4,
            got: 3
        })
    );
    assert!(output.is_empty());
}

#[test]
fn sequential_batch_decode_matches_word_by_word_and_rejects_mismatch() {
    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, parameter_limits).unwrap();
    let points: Vec<_> = (0..15).map(gf16).collect();
    let message = polynomial::<Gf16>(&[gf16(3), gf16(1), gf16(4)]);
    let clean = message.evaluate_many(&points).unwrap();
    let mut corrupted = clean.clone();
    for (offset, value) in corrupted[9..].iter_mut().enumerate() {
        *value = value.add(gf16((offset + 1) as u16));
    }
    let plan = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();

    let words: Vec<Vec<<Gf16 as fgf::field::Field>::Elem>> = vec![clean.clone(), corrupted.clone()];
    let received: Vec<&[<Gf16 as fgf::field::Field>::Elem]> =
        words.iter().map(Vec::as_slice).collect();
    let mut scratches: Vec<DecodeScratch<Gf16>> =
        (0..words.len()).map(|_| DecodeScratch::new()).collect();
    let mut outputs: Vec<Vec<Polynomial<Gf16>>> = (0..words.len()).map(|_| Vec::new()).collect();
    let total = plan
        .decode_batch_into(&received, &mut scratches, &mut outputs)
        .unwrap();
    assert_eq!(total, outputs[0].len() + outputs[1].len());
    assert!(outputs[0].contains(&message));
    assert!(outputs[1].contains(&message));

    // Per-word decoding produces the same lists in the same order.
    for (index, word) in words.iter().enumerate() {
        let mut single = Vec::new();
        plan.decode_into(word, &mut DecodeScratch::new(), &mut single)
            .unwrap();
        assert_eq!(outputs[index], single);
    }

    // Mismatched scratch/output slices are rejected before any work runs.
    let mut short_scratches: Vec<DecodeScratch<Gf16>> = vec![DecodeScratch::new()];
    let mut short_outputs: Vec<Vec<Polynomial<Gf16>>> = vec![Vec::new(), Vec::new()];
    assert_eq!(
        plan.decode_batch_into(&received, &mut short_scratches, &mut short_outputs),
        Err(DecodeError::BatchLengthMismatch {
            received: 2,
            scratches: 1,
            outputs: 2
        })
    );
}

#[test]
fn empty_candidate_list_clears_distances_without_scoring() {
    // This received word admits no candidate within the target radius: every
    // extracted root is filtered by its Hamming distance, so both buffers
    // end empty instead of retaining stale entries.
    let parameter_limits = ParameterLimits::new(4, 8, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf8B>(4, 0, 1, 1, 2, 2, parameter_limits).unwrap();
    let plan: GsPlan<Gf8B> = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(vec![gf8(0), gf8(1), gf8(2), gf8(3)]).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let received = vec![gf8(0), gf8(0), gf8(0x40), gf8(0x80)];
    let mut output = vec![polynomial::<Gf8B>(&[gf8(99)])];
    let mut distances = vec![7usize, 8, 9];
    let count = plan
        .decode_scored_into(
            &received,
            &mut DecodeScratch::new(),
            &mut output,
            &mut distances,
        )
        .unwrap();
    assert_eq!(count, 0);
    assert!(output.is_empty());
    assert!(distances.is_empty());
}

#[test]
fn large_high_rate_decode_auto_selects_reencoding() {
    // A 32-point high-rate geometry exercises the automatic re-encoding
    // selector and the prepared re-encoding storage outside the `std`-gated
    // differential suite, so every coverage pass sees the factor-reduced
    // path.
    use fgf::Gf32;

    fn element32(value: u64) -> <Gf32 as fgf::field::Field>::Elem {
        <Gf32 as fgf::field::Field>::decode(
            &value.to_le_bytes()[..<Gf32 as fgf::field::Field>::BYTES],
        )
    }

    let parameter_limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let parameters = GsParameters::search::<Gf32>(32, 23, 4, parameter_limits).unwrap();
    let points: Vec<<Gf32 as fgf::field::Field>::Elem> = (0..32u64).map(element32).collect();
    let message = Polynomial::<Gf32>::from_coefficients(&[element32(7), element32(11)]).unwrap();
    let received = message.evaluate_many(&points).unwrap();
    let plan: GsPlan<Gf32> = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    assert!(plan.uses_reencode());
    assert!(plan.prepared_bytes() > 0);
    let mut output = Vec::new();
    plan.decode_into(&received, &mut DecodeScratch::new(), &mut output)
        .unwrap();
    assert!(output.contains(&message));
}

#[test]
fn domain_and_received_lengths_are_validated() {
    assert!(matches!(
        EvaluationDomain::<Gf8B>::arbitrary(vec![gf8(1), gf8(2), gf8(1)]),
        Err(DomainError::DuplicatePoint {
            first: 0,
            second: 2,
        })
    ));

    let parameter_limits = ParameterLimits::new(4, 8, usize::MAX, usize::MAX);
    let parameters = GsParameters::new::<Gf8B>(4, 0, 2, 1, 2, 1, parameter_limits).unwrap();
    let short_domain = EvaluationDomain::<Gf8B>::arbitrary(vec![gf8(0), gf8(1)]).unwrap();
    assert!(matches!(
        GsPlan::new(parameters, short_domain, ROOT_LIMITS),
        Err(DecodeError::Domain(DomainError::LengthMismatch {
            expected: 4,
            got: 2,
        }))
    ));

    let plan = GsPlan::new(
        parameters,
        EvaluationDomain::<Gf8B>::additive_subspace(4).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let mut output = vec![polynomial::<Gf8B>(&[gf8(99)])];
    assert_eq!(
        plan.decode_into(&[gf8(0); 3], &mut DecodeScratch::new(), &mut output),
        Err(DecodeError::ReceivedLength {
            expected: 4,
            got: 3,
        })
    );
    assert!(output.is_empty());
}

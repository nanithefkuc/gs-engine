//! Scratch capacity inspectors behind `internals`.
//!
//! A warmed decode retains interpolation, root, and module storage; these
//! tests pin the capacity inspectors benches use to size that storage.

#![cfg(feature = "internals")]

use fgf::field::Field;
use fgf::{Gf8B, Gf16, Gf32};
use gs_engine::{DecodeScratch, EvaluationDomain, GsParameters, GsPlan, ParameterLimits};
use poly_ring::{AlekhnovichLimits, Polynomial};

const ROOT_LIMITS: AlekhnovichLimits =
    AlekhnovichLimits::new(10_000_000, 1_000_000, usize::MAX, usize::MAX, 256);
const PARAMETER_LIMITS: ParameterLimits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);

fn gf16(value: u16) -> <Gf16 as Field>::Elem {
    Gf16::decode(&value.to_le_bytes())
}

fn element32(value: u64) -> <Gf32 as Field>::Elem {
    <Gf32 as Field>::decode(&value.to_le_bytes()[..Gf32::BYTES])
}

#[test]
fn warmed_decode_retains_root_and_module_capacity() {
    let parameters = GsParameters::new::<Gf16>(15, 4, 6, 2, 4, 17, PARAMETER_LIMITS).unwrap();
    let points: Vec<_> = (0..15).map(gf16).collect();
    let message = Polynomial::<Gf16>::from_coefficients(&[gf16(3), gf16(1), gf16(4)]).unwrap();
    let received = message.evaluate_many(&points).unwrap();
    let plan = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let mut scratch = DecodeScratch::new();
    assert_eq!(scratch.root_candidate_capacity(), 0);
    assert_eq!(scratch.root_extraction_capacity(), 0);
    assert_eq!(scratch.module_capacity(), 0);
    let mut output = Vec::new();
    plan.decode_into(&received, &mut scratch, &mut output)
        .unwrap();
    assert!(output.contains(&message));
    assert!(scratch.root_candidate_capacity() > 0);
    assert!(scratch.root_extraction_capacity() > 0);
    assert!(scratch.module_capacity() > 0);
}

#[test]
fn reencode_decode_retains_reencode_capacity() {
    // A large high-rate geometry auto-selects the factor-reduced path, which
    // warms the re-encoding scratch.
    let parameters = GsParameters::search::<Gf32>(32, 23, 4, PARAMETER_LIMITS).unwrap();
    let points: Vec<<Gf32 as Field>::Elem> = (0..32u64).map(element32).collect();
    let domain = EvaluationDomain::<Gf32>::arbitrary(points.clone()).unwrap();
    let plan: GsPlan<Gf32> = GsPlan::new(parameters, domain, ROOT_LIMITS).unwrap();
    assert!(plan.uses_reencode());
    let message = Polynomial::<Gf32>::from_coefficients(&[element32(7), element32(11)]).unwrap();
    let received = message.evaluate_many(&points).unwrap();
    let mut scratch = DecodeScratch::new();
    assert_eq!(scratch.reencode_capacity(), 0);
    let mut output = Vec::new();
    plan.decode_into(&received, &mut scratch, &mut output)
        .unwrap();
    assert!(output.contains(&message));
    assert!(scratch.reencode_capacity() > 0);
}

#[test]
fn gf8_decode_warms_scratch_deterministically() {
    let parameters = GsParameters::new::<Gf8B>(7, 2, 2, 1, 2, 4, PARAMETER_LIMITS).unwrap();
    let points: Vec<_> = (1u8..=7u8).map(|value| Gf8B::decode(&[value])).collect();
    let message =
        Polynomial::<Gf8B>::from_coefficients(&[Gf8B::decode(&[5]), Gf8B::decode(&[9])]).unwrap();
    let received = message.evaluate_many(&points).unwrap();
    let plan: GsPlan<Gf8B> = GsPlan::new(
        parameters,
        EvaluationDomain::arbitrary(points).unwrap(),
        ROOT_LIMITS,
    )
    .unwrap();
    let mut first = DecodeScratch::new();
    let mut second = DecodeScratch::new();
    let mut first_out = Vec::new();
    let mut second_out = Vec::new();
    plan.decode_into(&received, &mut first, &mut first_out)
        .unwrap();
    plan.decode_into(&received, &mut second, &mut second_out)
        .unwrap();
    assert_eq!(first_out, second_out);
    assert_eq!(
        first.root_candidate_capacity(),
        second.root_candidate_capacity()
    );
    assert_eq!(first.module_capacity(), second.module_capacity());
}

//! Integration tests for multiplicity-weighted Hermite Guruswami–Sudan decoding.

use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::error::Error;
use gs_engine::gs::{self, CandidateOrder, HermiteDecoder, Selection};
use gs_engine::params::{GsParams, HermiteParams, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;

type Gf16 = FiniteField<2, 4, BinaryPoly<0b10011>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<{ AES }>>;
type Gf17 = FiniteField<17, 1>;

fn generous() -> Limits {
    Limits::new(16, 32, 32_768, usize::MAX, usize::MAX, 1_000_000, 64)
}

fn encode_jets<F: FieldBuffer>(points: &[Elem<F>], m: usize, msg: &Polynomial<F>) -> Vec<Elem<F>> {
    let mut jets = Vec::with_capacity(points.len() * m);
    for &alpha in points {
        for u in 0..m {
            jets.push(msg.evaluate_hasse(alpha, u));
        }
    }
    jets
}

fn corrupt_blocks<F: FieldBuffer>(jets: &[Elem<F>], m: usize, blocks: &[usize]) -> Vec<Elem<F>> {
    let mut rx = jets.to_vec();
    for &idx in blocks {
        rx[idx * m] = rx[idx * m].add(Elem::<F>::ONE);
    }
    rx
}

#[test]
fn hermite_gf256_recovers_strictly_beyond_unique_radius_and_rejects_beyond_list_radius() {
    // N = 16, m = 2, k = 6 -> unique radius = floor((16 - 3) / 2) = 6; Johnson radius = 9.
    let points: Vec<_> = (0_u128..16)
        .map(|i| Elem::<Gf256>::from_index(i).unwrap())
        .collect();
    let domain = EvaluationDomain::<Gf256>::arbitrary(points).unwrap();
    let limits = generous();
    let params = HermiteParams::search(16, 2, 6, 9, limits).unwrap();
    assert_eq!(params.guaranteed_radius(), 9);

    let bin_dec = HermiteDecoder::new_binary(&domain, params, limits)
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    let gen_dec = HermiteDecoder::new(&domain, params, limits)
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    assert_eq!(bin_dec.params(), params);
    assert_eq!(bin_dec.points().len(), 16);
    assert_eq!(bin_dec.resources().max_candidates(), params.y_degree());

    let msg = Polynomial::<Gf256>::from_coefficients(&[
        Elem::<Gf256>::from_raw(3),
        Elem::<Gf256>::from_raw(17),
        Elem::<Gf256>::from_raw(0x42),
        Elem::<Gf256>::from_raw(9),
        Elem::<Gf256>::from_raw(0xA5),
        Elem::<Gf256>::from_raw(1),
    ])
    .unwrap();
    let jets = encode_jets(bin_dec.points(), 2, &msg);
    let rx_9 = corrupt_blocks(&jets, 2, &[0, 2, 4, 6, 8, 10, 12, 14, 15]);

    let mut ws = bin_dec.workspace().unwrap();
    let mut list_bin = bin_dec.candidate_list().unwrap();
    let rep_bin = bin_dec.decode_into(&rx_9, &mut ws, &mut list_bin).unwrap();
    assert!(rep_bin.candidates() >= 1);
    assert_eq!(rep_bin.active(), 16);
    assert_eq!(rep_bin.erasures(), 0);
    assert!(rep_bin.weighted_degree() <= params.weighted_degree());
    assert!(rep_bin.roots_examined() >= rep_bin.candidates());
    assert!(list_bin.iter().any(|c| c.polynomial() == &msg));

    let mut list_gen = gen_dec.candidate_list().unwrap();
    gen_dec.decode_into(&rx_9, &mut ws, &mut list_gen).unwrap();
    let collect = |l: &gs_engine::list::CandidateList<Gf256>| -> Vec<_> {
        l.iter().map(|c| c.polynomial().clone()).collect()
    };
    assert_eq!(collect(&list_bin), collect(&list_gen));

    // Adding constant 1 to the 0-th jet leaves the derivative unchanged, so `msg + 1`
    // agrees with all 11 shifted blocks (distance 5 <= 9) and MUST be recovered!
    let rx_11_shifted = corrupt_blocks(&jets, 2, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    let msg_plus_one = msg.add(&Polynomial::<Gf256>::one().unwrap()).unwrap();
    let rep_11_shifted = bin_dec
        .decode_into(&rx_11_shifted, &mut ws, &mut list_bin)
        .unwrap();
    assert_eq!(rep_11_shifted.candidates(), 1);
    assert_eq!(list_bin.get(0).unwrap().polynomial(), &msg_plus_one);

    // Distinct per-block corruptions on both jet coordinates move away from every
    // codeword within radius 9 -> rejected under WithinRadius.
    let mut rx_far = jets.clone();
    for (idx, block) in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        .into_iter()
        .enumerate()
    {
        rx_far[block * 2] = rx_far[block * 2].add(Elem::<Gf256>::from_raw((idx as u8) * 19 + 5));
        rx_far[block * 2 + 1] =
            rx_far[block * 2 + 1].add(Elem::<Gf256>::from_raw((idx as u8) * 7 + 3));
    }
    let rep_far = bin_dec
        .decode_into(&rx_far, &mut ws, &mut list_bin)
        .unwrap();
    assert_eq!(rep_far.candidates(), 0);
    assert!(list_bin.is_empty());

    // Selection::AllRoots still passes without filtering.
    let all_dec = HermiteDecoder::new_binary(
        &EvaluationDomain::<Gf256>::arbitrary(
            (0_u128..16)
                .map(|i| Elem::<Gf256>::from_index(i).unwrap())
                .collect(),
        )
        .unwrap(),
        params,
        limits,
    )
    .unwrap()
    .with_selection(Selection::AllRoots);
    let _ = all_dec.decode_into(&rx_9, &mut ws, &mut list_bin).unwrap();
    assert!(list_bin.iter().any(|c| c.polynomial() == &msg));
}

#[test]
fn hermite_gf16_and_gf17_recover_beyond_half_distance() {
    let limits = generous();

    // GF(16): N = 12, m = 2, k = 5 -> unique radius = floor((12 - 3)/2) = 4; Johnson allows radius = 6.
    let pts16: Vec<_> = (0_u128..12)
        .map(|i| Elem::<Gf16>::from_index(i).unwrap())
        .collect();
    let p16 = HermiteParams::search(12, 2, 5, 6, limits).unwrap();
    let d16 = HermiteDecoder::new_binary(&EvaluationDomain::arbitrary(pts16).unwrap(), p16, limits)
        .unwrap();
    let msg16 = Polynomial::<Gf16>::from_coefficients(&[
        Elem::<Gf16>::from_raw(2),
        Elem::<Gf16>::from_raw(7),
        Elem::<Gf16>::from_raw(11),
        Elem::<Gf16>::from_raw(3),
        Elem::<Gf16>::from_raw(14),
    ])
    .unwrap();
    let rx16 = corrupt_blocks(
        &encode_jets(d16.points(), 2, &msg16),
        2,
        &[0, 2, 4, 6, 8, 10],
    );
    let mut ws16 = d16.workspace().unwrap();
    let mut list16 = d16.candidate_list().unwrap();
    let rep16 = d16.decode_into(&rx16, &mut ws16, &mut list16).unwrap();
    assert!(rep16.candidates() >= 1);
    assert!(list16.iter().any(|c| c.polynomial() == &msg16));

    // GF(17): N = 12, m = 2, k = 4 -> unique radius = floor((12 - 2)/2) = 5; Johnson allows radius = 7.
    let pts17: Vec<_> = (0_u64..12).map(Elem::<Gf17>::from_raw).collect();
    let p17 = HermiteParams::search(12, 2, 4, 7, limits).unwrap();
    let d17 =
        HermiteDecoder::new(&EvaluationDomain::arbitrary(pts17).unwrap(), p17, limits).unwrap();
    let msg17 = Polynomial::<Gf17>::from_coefficients(&[
        Elem::<Gf17>::from_raw(5),
        Elem::<Gf17>::from_raw(12),
        Elem::<Gf17>::from_raw(1),
        Elem::<Gf17>::from_raw(9),
    ])
    .unwrap();
    let rx17 = corrupt_blocks(
        &encode_jets(d17.points(), 2, &msg17),
        2,
        &[1, 3, 5, 7, 9, 10, 11],
    );
    let mut ws17 = d17.workspace().unwrap();
    let mut list17 = d17.candidate_list().unwrap();
    let rep17 = d17.decode_into(&rx17, &mut ws17, &mut list17).unwrap();
    assert!(rep17.candidates() >= 1);
    assert!(list17.iter().any(|c| c.polynomial() == &msg17));
}

#[test]
fn hermite_handles_block_erasures_and_matches_gs_when_m1() {
    let limits = generous();
    let pts: Vec<_> = (0_u128..16)
        .map(|i| Elem::<Gf256>::from_index(i).unwrap())
        .collect();
    let dom = EvaluationDomain::<Gf256>::arbitrary(pts.clone()).unwrap();
    let hp = HermiteParams::search(16, 2, 6, 6, limits).unwrap();
    let dec = HermiteDecoder::new_binary(&dom, hp, limits).unwrap();
    let msg = Polynomial::<Gf256>::from_coefficients(&[
        Elem::<Gf256>::from_raw(1),
        Elem::<Gf256>::from_raw(5),
        Elem::<Gf256>::from_raw(9),
        Elem::<Gf256>::from_raw(13),
        Elem::<Gf256>::from_raw(21),
        Elem::<Gf256>::from_raw(34),
    ])
    .unwrap();
    let jets = encode_jets(dec.points(), 2, &msg);
    let rx = corrupt_blocks(&jets, 2, &[0, 2, 5, 8, 11, 13, 14, 15]);
    let mut ws = dec.workspace().unwrap();
    let mut list = dec.candidate_list().unwrap();

    // Erase 2 corrupted blocks + 1 clean block -> 13 active blocks, 6 remaining errors -> feasible!
    let rep = dec
        .decode_erasures_into(&rx, &[0, 2, 1], &mut ws, &mut list)
        .unwrap();
    assert_eq!(rep.active(), 13);
    assert_eq!(rep.erasures(), 3);
    assert!(list.iter().any(|c| c.polynomial() == &msg));

    // Empty erasures path delegates to full decode.
    let rep_empty = dec
        .decode_erasures_into(&jets, &[], &mut ws, &mut list)
        .unwrap();
    assert_eq!(rep_empty.erasures(), 0);
    assert!(list.iter().any(|c| c.polynomial() == &msg));

    // Excessive erasures leave output untouched and return InsufficientSupport.
    let prev: Vec<_> = list.iter().map(|c| c.polynomial().clone()).collect();
    let erasures_many: Vec<usize> = (0..14).collect();
    let err = dec
        .decode_erasures_into(&rx, &erasures_many, &mut ws, &mut list)
        .unwrap_err();
    assert_eq!(
        err,
        Error::InsufficientSupport {
            active: 4,
            dimension: 6,
        }
    );
    assert_eq!(
        list.iter()
            .map(|c| c.polynomial().clone())
            .collect::<Vec<_>>(),
        prev
    );

    // m = 1 matches gs::Decoder identically.
    let gs_p = GsParams::search(16, 5, 6, limits).unwrap();
    let h1_p = HermiteParams::search(16, 1, 5, 6, limits).unwrap();
    let gs_dec = gs::Decoder::new_binary(
        EvaluationDomain::arbitrary(pts.clone()).unwrap(),
        gs_p,
        limits,
    )
    .unwrap();
    let h1_dec =
        HermiteDecoder::new_binary(&EvaluationDomain::arbitrary(pts).unwrap(), h1_p, limits)
            .unwrap();
    let msg5 = Polynomial::<Gf256>::from_coefficients(&[
        Elem::<Gf256>::from_raw(3),
        Elem::<Gf256>::from_raw(6),
        Elem::<Gf256>::from_raw(12),
        Elem::<Gf256>::from_raw(24),
        Elem::<Gf256>::from_raw(48),
    ])
    .unwrap();
    let rx5 = corrupt_blocks(
        &encode_jets(gs_dec.points(), 1, &msg5),
        1,
        &[1, 4, 7, 10, 12, 15],
    );
    let mut gs_ws = gs_dec.workspace().unwrap();
    let mut gs_list = gs_dec.candidate_list().unwrap();
    let mut h1_ws = h1_dec.workspace().unwrap();
    let mut h1_list = h1_dec.candidate_list().unwrap();
    gs_dec.decode_into(&rx5, &mut gs_ws, &mut gs_list).unwrap();
    h1_dec.decode_into(&rx5, &mut h1_ws, &mut h1_list).unwrap();
    assert_eq!(
        gs_list
            .iter()
            .map(|c| c.polynomial().clone())
            .collect::<Vec<_>>(),
        h1_list
            .iter()
            .map(|c| c.polynomial().clone())
            .collect::<Vec<_>>()
    );
}

#[test]
fn hermite_report_params_limits_and_e3_panics() {
    let pts: Vec<_> = (0_u128..16)
        .map(|i| Elem::<Gf256>::from_index(i).unwrap())
        .collect();
    let dom = EvaluationDomain::<Gf256>::arbitrary(pts).unwrap();
    let limits = generous();
    let hp = HermiteParams::search(16, 2, 6, 9, limits).unwrap();
    let dec = HermiteDecoder::new_binary(&dom, hp, limits).unwrap();
    let msg = Polynomial::<Gf256>::from_coefficients(&[Elem::<Gf256>::ONE]).unwrap();
    let jets = encode_jets(dec.points(), 2, &msg);
    let mut ws = dec.workspace().unwrap();
    let mut list = dec.candidate_list().unwrap();
    let rep = dec.decode_into(&jets, &mut ws, &mut list).unwrap();
    assert_eq!(rep.params(), hp);

    // Tight max_constraints triggers ResourceLimit in HermiteParams::search.
    let tight = Limits::new(16, 32, 1, usize::MAX, usize::MAX, 1_000_000, 64);
    assert!(matches!(
        HermiteParams::search(16, 2, 6, 9, tight),
        Err(Error::ResourceLimit {
            resource: "constraints",
            ..
        }) | Err(Error::NoFeasibleParameters { .. })
    ));

    // E3 mismatched domain / received-jet length panics.
    let short_dom = EvaluationDomain::<Gf256>::arbitrary(
        (0_u128..8)
            .map(|i| Elem::<Gf256>::from_index(i).unwrap())
            .collect(),
    )
    .unwrap();
    assert!(std::panic::catch_unwind(|| HermiteDecoder::new(&short_dom, hp, limits)).is_err());
    assert!(
        std::panic::catch_unwind(|| HermiteDecoder::new_binary(&short_dom, hp, limits)).is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = dec.decode_into(&jets[..jets.len() - 1], &mut ws, &mut list);
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = dec.decode_erasures_into(&jets[..jets.len() - 1], &[], &mut ws, &mut list);
        }))
        .is_err()
    );
}

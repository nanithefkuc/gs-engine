//! Deterministic Common-Random-Number BI-AWGN simulation verifying that soft
//! Kotter-Vardy decoding strictly outperforms hard-decision Guruswami-Sudan
//! on matched Reed-Solomon frames with zero invalid-codeword false accepts.

use fgf::binary::Polynomial as BinaryPoly;
use fgf::{Elem, FieldElem, FiniteField};
use gs_engine::gs::{self, CandidateOrder};
use gs_engine::kv::{self, Assignment, Budget, Config};
use gs_engine::list::Metrics;
use gs_engine::params::{GsParams, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;
use softmetric::channel::awgn_llr_into;
use softmetric::qary::QarySlab;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};

type Gf16Bin = FiniteField<2, 4, BinaryPoly<0x13>>;

#[test]
fn biawgn_crn_soft_kv_beats_hard_gs_with_zero_false_accepts() {
    let n = 16usize;
    let k = 6usize;
    let code_rate = (k as f64) / (n as f64);
    let limits = Limits::new(16, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);

    let domain = EvaluationDomain::<Gf16Bin>::additive_subspace(n).unwrap();

    // Hard GS decoder at maximum Johnson radius = 6 (`RS(16, 6)` has Johnson ~7.05) ranked by Distance.
    let gs_params = GsParams::search(n, k, 6, limits).unwrap();
    let gs_dec = gs::Decoder::new_binary(domain.clone(), gs_params, limits)
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    let mut gs_ws = gs_dec.workspace().unwrap();
    let mut gs_list = gs_dec.candidate_list().unwrap();

    // Soft KV decoder over matched domain & frames.
    let kv_cfg = Config::new(k, Budget::Cost(84), Assignment::ProportionalFill);
    let kv_dec = kv::Decoder::new_binary(domain, kv_cfg, limits).unwrap();
    let mut kv_ws = kv_dec.workspace().unwrap();
    let mut kv_list = kv_dec.candidate_list().unwrap();

    let master_seed = Seed::new(0x5EED_475F_A110_C001);
    let eb_n0_db = 2.25;
    let num_frames = 300u64;

    let mut gs_frame_errors = 0usize;
    let mut kv_frame_errors = 0usize;
    let mut gs_list_misses = 0usize;
    let mut kv_list_misses = 0usize;

    let mut tx_bits = vec![0u8; n * 4];
    let mut rx_f32 = vec![0.0_f32; n * 4];
    let mut bit_llrs = vec![0.0_f32; n * 4];
    let mut raw_qary_ll = vec![0.0_f32; n * 16];
    let mut hard_rx = vec![Elem::<Gf16Bin>::ZERO; n];

    for frame in 0..num_frames {
        // Deterministic frame-varied message polynomial of degree < k.
        let mut msg_coeffs = Vec::with_capacity(k);
        let mut state = frame.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        for _ in 0..k {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            msg_coeffs.push(Elem::<Gf16Bin>::from_index(u128::from(state % 16)).unwrap());
        }
        let msg = Polynomial::from_coefficients(&msg_coeffs).unwrap();
        let cw: Vec<_> = kv_dec.points().iter().map(|&x| msg.evaluate(x)).collect();

        // Unpack 4 bits per GF(16) symbol (LSB first).
        for (sym_i, &sym) in cw.iter().enumerate() {
            let val = usize::try_from(sym.to_index()).unwrap();
            for b in 0..4 {
                tx_bits[sym_i * 4 + b] = u8::try_from((val >> b) & 1).unwrap();
            }
        }

        // Common-random-number channel realization per frame.
        let key = master_seed.frame(FrameAddress { link: 1, frame });
        let mut biawgn = BiAwgn::from_eb_n0_db(key, eb_n0_db, code_rate).unwrap();
        biawgn
            .apply_into(Bits::unpacked(&tx_bits), &mut rx_f32)
            .unwrap();
        awgn_llr_into(&rx_f32, biawgn.variance(), &mut bit_llrs);

        // Compute exact bit-summed unnormalized symbol log-likelihoods over GF(16).
        for sym_i in 0..n {
            let l0 = bit_llrs[sym_i * 4];
            let l1 = bit_llrs[sym_i * 4 + 1];
            let l2 = bit_llrs[sym_i * 4 + 2];
            let l3 = bit_llrs[sym_i * 4 + 3];
            for cand_sym in 0..16usize {
                let mut ll = 0.0_f32;
                if (cand_sym & 1) != 0 {
                    ll -= l0;
                }
                if (cand_sym & 2) != 0 {
                    ll -= l1;
                }
                if (cand_sym & 4) != 0 {
                    ll -= l2;
                }
                if (cand_sym & 8) != 0 {
                    ll -= l3;
                }
                raw_qary_ll[sym_i * 16 + cand_sym] = ll;
            }
        }

        let slab = QarySlab::<Gf16Bin>::from_log_likelihoods(&raw_qary_ll).unwrap();
        slab.hard_into(&mut hard_rx);

        // Decode matched frame on both hard GS and soft KV.
        gs_dec
            .decode_into(&hard_rx, &mut gs_ws, &mut gs_list)
            .unwrap();
        kv_dec
            .decode_into(slab.as_view(), &mut kv_ws, &mut kv_list)
            .unwrap();

        // Zero invalid-codeword false accepts check on emitted candidates.
        for cand in gs_list.iter() {
            assert!(
                cand.polynomial().degree().is_none_or(|d| d < k),
                "GS candidate degree >= k"
            );
            let Metrics::Hard { distance } = cand.metrics() else {
                panic!("expected hard GS metric");
            };
            let actual_dist = gs_dec
                .points()
                .iter()
                .zip(&hard_rx)
                .filter(|&(&x, &r)| cand.polynomial().evaluate(x) != r)
                .count();
            assert_eq!(distance, actual_dist);
            assert!(distance <= gs_params.radius());
        }
        for cand in kv_list.iter() {
            assert!(
                cand.polynomial().degree().is_none_or(|d| d < k),
                "KV candidate degree >= k"
            );
            match cand.metrics() {
                Metrics::Soft { distance, .. } => {
                    let actual_dist = kv_dec
                        .points()
                        .iter()
                        .zip(&hard_rx)
                        .filter(|&(&x, &r)| cand.polynomial().evaluate(x) != r)
                        .count();
                    assert_eq!(distance, actual_dist);
                }
                other => panic!("expected soft KV metric, got {other:?}"),
            }
        }

        let gs_top_ok = gs_list.get(0).is_some_and(|c| c.polynomial() == &msg);
        let kv_top_ok = kv_list.get(0).is_some_and(|c| c.polynomial() == &msg);
        if !gs_top_ok {
            gs_frame_errors += 1;
        }
        if !kv_top_ok {
            kv_frame_errors += 1;
        }
        if !gs_list.iter().any(|c| c.polynomial() == &msg) {
            gs_list_misses += 1;
        }
        if !kv_list.iter().any(|c| c.polynomial() == &msg) {
            kv_list_misses += 1;
        }
    }

    assert!(
        gs_frame_errors > 0 && kv_list_misses <= gs_list_misses,
        "sweep must stay in nontrivial waterfall regime: gs_fer={gs_frame_errors}, kv_fer={kv_frame_errors}"
    );
    assert!(
        kv_frame_errors < gs_frame_errors,
        "soft KV FER ({kv_frame_errors}/{num_frames}) must be strictly below hard GS FER ({gs_frame_errors}/{num_frames})"
    );
}

//! Batch decoding tests: sequential equivalence, mixed Ok/Err transactionality,
//! Rayon parallelism, `Send + Sync` invariants, and length/geometry panics.

use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::Mersenne31;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::error::Error;
use gs_engine::gs;
use gs_engine::interpolation::{self, Interpolator};
use gs_engine::kv::{self, Assignment, Budget, Config};
use gs_engine::list::CandidateList;
use gs_engine::params::{GsParams, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;
use softmetric::qary::{QarySlab, QaryView};

type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;

fn encode<F: FieldBuffer>(points: &[Elem<F>], msg: &Polynomial<F>) -> Vec<Elem<F>> {
    points.iter().map(|&x| msg.evaluate(x)).collect()
}

fn snapshot<F: FieldBuffer>(list: &CandidateList<F>) -> Vec<(Vec<u8>, String)> {
    list.iter()
        .map(|c| {
            (
                c.polynomial().as_packed().to_vec(),
                format!("{:?}", c.metrics()),
            )
        })
        .collect()
}

#[test]
fn compile_time_send_sync_bounds() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<gs::Decoder<Gf8B>>();
    assert_send_sync::<gs::Workspace<Gf8B>>();
    assert_send_sync::<kv::Decoder<Gf8B>>();
    assert_send_sync::<kv::Workspace<Gf8B>>();
    assert_send_sync::<Interpolator<Gf8B>>();
    assert_send_sync::<interpolation::Workspace<Gf8B>>();
    assert_send_sync::<CandidateList<Gf8B>>();

    assert_send_sync::<gs::Decoder<Mersenne31>>();
    assert_send_sync::<gs::Workspace<Mersenne31>>();
    assert_send_sync::<kv::Decoder<Mersenne31>>();
    assert_send_sync::<kv::Workspace<Mersenne31>>();
}

#[test]
fn gs_batch_sequential_matches_single_and_preserves_on_error() {
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let domain = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let params = GsParams::search(16, 5, 6, limits).unwrap();
    let decoder = gs::Decoder::new_binary(domain, params, limits).unwrap();

    let msg0 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(1).unwrap(),
        Elem::<Gf8B>::from_index(2).unwrap(),
        Elem::<Gf8B>::from_index(3).unwrap(),
        Elem::<Gf8B>::from_index(4).unwrap(),
        Elem::<Gf8B>::from_index(5).unwrap(),
    ])
    .unwrap();
    let msg1 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(10).unwrap(),
        Elem::<Gf8B>::from_index(20).unwrap(),
        Elem::<Gf8B>::from_index(30).unwrap(),
        Elem::<Gf8B>::from_index(40).unwrap(),
        Elem::<Gf8B>::from_index(50).unwrap(),
    ])
    .unwrap();

    let mut f0 = encode(decoder.points(), &msg0);
    for p in [0, 3, 6, 9, 12, 15] {
        f0[p] = f0[p].add(Elem::<Gf8B>::ONE);
    }
    let mut f1 = encode(decoder.points(), &msg1);
    for p in [1, 4, 7, 10] {
        f1[p] = f1[p].add(Elem::<Gf8B>::from_index(7).unwrap());
    }
    let f2 = encode(decoder.points(), &msg0);

    let frames: Vec<&[Elem<Gf8B>]> = vec![&f0, &f1, &f2];
    let mut seq_ws: Vec<_> = (0..3).map(|_| decoder.workspace().unwrap()).collect();
    let mut seq_out: Vec<_> = (0..3).map(|_| decoder.candidate_list().unwrap()).collect();
    let mut seq_res: Vec<Result<gs::Report, Error>> = vec![Err(Error::NoInformation); 3];

    decoder.decode_batch_into(&frames, &mut seq_ws, &mut seq_out, &mut seq_res);

    let mut single_ws = decoder.workspace().unwrap();
    let mut single_out = decoder.candidate_list().unwrap();
    for (idx, frame) in frames.iter().enumerate() {
        let expected_rep = decoder
            .decode_into(frame, &mut single_ws, &mut single_out)
            .unwrap();
        assert_eq!(seq_res[idx].as_ref().unwrap(), &expected_rep);
        assert_eq!(snapshot(&seq_out[idx]), snapshot(&single_out));
    }

    // Empty batch succeeds as no-op.
    let empty_in: [&[Elem<Gf8B>]; 0] = [];
    let mut empty_ws: [gs::Workspace<Gf8B>; 0] = [];
    let mut empty_out: [CandidateList<Gf8B>; 0] = [];
    let mut empty_res: [Result<gs::Report, Error>; 0] = [];
    decoder.decode_batch_into(&empty_in, &mut empty_ws, &mut empty_out, &mut empty_res);

    // Mixed Ok / Err batch transactionality via tight output root cap on frame 1.
    let tight_limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 0);
    let tight_dec = gs::Decoder::new_binary(
        EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap(),
        params,
        tight_limits,
    )
    .unwrap();
    let mut mixed_out = vec![
        decoder.candidate_list().unwrap(),
        decoder.candidate_list().unwrap(),
    ];
    decoder
        .decode_into(&f2, &mut single_ws, &mut mixed_out[1])
        .unwrap();
    let preserved = snapshot(&mixed_out[1]);
    let mut mixed_ws = vec![
        tight_dec.workspace().unwrap(),
        tight_dec.workspace().unwrap(),
    ];
    let mut mixed_res: Vec<Result<gs::Report, Error>> = vec![Err(Error::NoInformation); 2];
    let mixed_in: Vec<&[Elem<Gf8B>]> = vec![&f0, &f1];
    tight_dec.decode_batch_into(&mixed_in, &mut mixed_ws, &mut mixed_out, &mut mixed_res);
    assert!(matches!(mixed_res[0], Err(Error::ResourceLimit { .. })));
    assert!(matches!(mixed_res[1], Err(Error::ResourceLimit { .. })));
    assert_eq!(snapshot(&mixed_out[1]), preserved);
}

#[test]
fn kv_batch_sequential_mixed_ok_err_transactional() {
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let domain = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let cfg = Config::new(5, Budget::Cost(48), Assignment::Greedy).with_retained_symbols(4);
    let decoder = kv::Decoder::new_binary(domain, cfg, limits).unwrap();

    let msg0 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(3).unwrap(),
        Elem::<Gf8B>::from_index(7).unwrap(),
        Elem::<Gf8B>::from_index(11).unwrap(),
        Elem::<Gf8B>::from_index(15).unwrap(),
        Elem::<Gf8B>::from_index(19).unwrap(),
    ])
    .unwrap();
    let cw0 = encode(decoder.points(), &msg0);
    let slab_ok0 = QarySlab::<Gf8B>::certain(&cw0).unwrap();
    let slab_uniform = QarySlab::<Gf8B>::uniform(16).unwrap();
    let mut noisy_ll = vec![-8.0_f32; 16 * 256];
    for (i, &sym) in cw0.iter().enumerate() {
        let s = usize::try_from(sym.to_index()).unwrap();
        if i < 3 {
            noisy_ll[i * 256 + ((s + 1) % 256)] = 0.0;
            noisy_ll[i * 256 + s] = -0.25;
        } else {
            noisy_ll[i * 256 + s] = 0.0;
        }
    }
    let slab_ok2 = QarySlab::<Gf8B>::from_log_likelihoods(&noisy_ll).unwrap();

    let inputs: Vec<QaryView<'_, Gf8B>> = vec![
        slab_ok0.as_view(),
        slab_uniform.as_view(),
        slab_ok2.as_view(),
    ];
    let mut wss: Vec<_> = (0..3).map(|_| decoder.workspace().unwrap()).collect();
    let mut outs: Vec<_> = (0..3).map(|_| decoder.candidate_list().unwrap()).collect();
    // Seed slot 1 with known decoded content to check transactional preservation on Err(NoInformation).
    decoder
        .decode_into(slab_ok0.as_view(), &mut wss[1], &mut outs[1])
        .unwrap();
    let slot1_before = snapshot(&outs[1]);

    let mut single_ws = decoder.workspace().unwrap();
    let mut single_out = decoder.candidate_list().unwrap();
    let seed_rep = decoder
        .decode_into(slab_ok0.as_view(), &mut single_ws, &mut single_out)
        .unwrap();
    let mut results = vec![Ok(seed_rep), Ok(seed_rep), Ok(seed_rep)];

    decoder.decode_batch_into(&inputs, &mut wss, &mut outs, &mut results);

    assert_eq!(
        results[0],
        decoder.decode_into(inputs[0], &mut single_ws, &mut single_out)
    );
    assert_eq!(snapshot(&outs[0]), snapshot(&single_out));
    assert_eq!(results[1], Err(Error::NoInformation));
    assert_eq!(snapshot(&outs[1]), slot1_before);
    assert_eq!(
        results[2],
        decoder.decode_into(inputs[2], &mut single_ws, &mut single_out)
    );
    assert_eq!(snapshot(&outs[2]), snapshot(&single_out));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_batches_match_sequential_byte_for_byte() {
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let domain = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let gs_params = GsParams::search(16, 5, 6, limits).unwrap();
    let gs_dec = gs::Decoder::new_binary(domain.clone(), gs_params, limits).unwrap();
    let kv_dec = kv::Decoder::new_binary(
        domain,
        Config::new(5, Budget::Cost(60), Assignment::ProportionalFill).with_retained_symbols(4),
        limits,
    )
    .unwrap();

    let batch_count = 36usize;
    let mut gs_bufs = Vec::with_capacity(batch_count);
    let mut kv_slabs = Vec::with_capacity(batch_count);

    for b in 0..batch_count {
        let msg = Polynomial::<Gf8B>::from_coefficients(&[
            Elem::<Gf8B>::from_index(((b * 3 + 1) % 256) as u128).unwrap(),
            Elem::<Gf8B>::from_index(((b * 5 + 2) % 256) as u128).unwrap(),
            Elem::<Gf8B>::from_index(((b * 7 + 3) % 256) as u128).unwrap(),
            Elem::<Gf8B>::from_index(((b * 11 + 4) % 256) as u128).unwrap(),
            Elem::<Gf8B>::from_index(((b * 13 + 5) % 256) as u128).unwrap(),
        ])
        .unwrap();
        let cw = encode(gs_dec.points(), &msg);
        let mut rx = cw.clone();
        for e in 0..(b % 7) {
            let pos = (b * 3 + e * 2) % 16;
            rx[pos] = rx[pos].add(Elem::<Gf8B>::ONE);
        }
        gs_bufs.push(rx);

        if b % 11 == 5 {
            kv_slabs.push(QarySlab::<Gf8B>::uniform(16).unwrap());
        } else {
            let mut ll = vec![-7.0_f32; 16 * 256];
            for (i, &sym) in cw.iter().enumerate() {
                let s = usize::try_from(sym.to_index()).unwrap();
                if i < (b % 5) {
                    ll[i * 256 + ((s + 1) % 256)] = 0.0;
                    ll[i * 256 + s] = -0.35;
                } else {
                    ll[i * 256 + s] = 0.0;
                }
            }
            kv_slabs.push(QarySlab::<Gf8B>::from_log_likelihoods(&ll).unwrap());
        }
    }

    // Check small (3) and large (36) batches for GS.
    for count in [3usize, batch_count] {
        let inputs: Vec<&[Elem<Gf8B>]> = gs_bufs[..count].iter().map(Vec::as_slice).collect();
        let mut ws_seq: Vec<_> = (0..count).map(|_| gs_dec.workspace().unwrap()).collect();
        let mut ws_par: Vec<_> = (0..count).map(|_| gs_dec.workspace().unwrap()).collect();
        let mut out_seq: Vec<_> = (0..count)
            .map(|_| gs_dec.candidate_list().unwrap())
            .collect();
        let mut out_par: Vec<_> = (0..count)
            .map(|_| gs_dec.candidate_list().unwrap())
            .collect();
        let mut res_seq: Vec<Result<gs::Report, Error>> = vec![Err(Error::NoInformation); count];
        let mut res_par: Vec<Result<gs::Report, Error>> = vec![Err(Error::NoInformation); count];

        gs_dec.decode_batch_into(&inputs, &mut ws_seq, &mut out_seq, &mut res_seq);
        gs_dec.decode_batch_par_into(&inputs, &mut ws_par, &mut out_par, &mut res_par);

        assert_eq!(res_seq, res_par);
        for (a, b) in out_seq.iter().zip(out_par.iter()) {
            assert_eq!(snapshot(a), snapshot(b));
        }
    }

    // Check small (3) and large (36) batches for KV (including NoInformation frame).
    for count in [3usize, batch_count] {
        let inputs: Vec<QaryView<'_, Gf8B>> =
            kv_slabs[..count].iter().map(QarySlab::as_view).collect();
        let mut ws_seq: Vec<_> = (0..count).map(|_| kv_dec.workspace().unwrap()).collect();
        let mut ws_par: Vec<_> = (0..count).map(|_| kv_dec.workspace().unwrap()).collect();
        let mut out_seq: Vec<_> = (0..count)
            .map(|_| kv_dec.candidate_list().unwrap())
            .collect();
        let mut out_par: Vec<_> = (0..count)
            .map(|_| kv_dec.candidate_list().unwrap())
            .collect();
        let mut res_seq: Vec<Result<kv::Report, Error>> = vec![Err(Error::NoInformation); count];
        let mut res_par: Vec<Result<kv::Report, Error>> = vec![Err(Error::NoInformation); count];

        kv_dec.decode_batch_into(&inputs, &mut ws_seq, &mut out_seq, &mut res_seq);
        kv_dec.decode_batch_par_into(&inputs, &mut ws_par, &mut out_par, &mut res_par);

        assert_eq!(res_seq, res_par);
        for (a, b) in out_seq.iter().zip(out_par.iter()) {
            assert_eq!(snapshot(a), snapshot(b));
        }
    }
}

#[test]
#[should_panic(expected = "workspaces length")]
fn gs_batch_panics_on_mismatched_workspaces_len() {
    let limits = Limits::new(4, 8, 512, 100_000, 100_000, 1000, 16);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(8, 3, 2, limits).unwrap();
    let dec = gs::Decoder::new(dom, params, limits).unwrap();
    let f = vec![Elem::<Gf8B>::ZERO; 8];
    let inputs = [f.as_slice(), f.as_slice()];
    let mut wss = [dec.workspace().unwrap()];
    let mut outs = [dec.candidate_list().unwrap(), dec.candidate_list().unwrap()];
    let mut res: [Result<gs::Report, Error>; 2] =
        [Err(Error::NoInformation), Err(Error::NoInformation)];
    dec.decode_batch_into(&inputs, &mut wss, &mut outs, &mut res);
}

#[test]
#[should_panic(expected = "outputs length")]
fn gs_batch_panics_on_mismatched_outputs_len() {
    let limits = Limits::new(4, 8, 512, 100_000, 100_000, 1000, 16);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(8, 3, 2, limits).unwrap();
    let dec = gs::Decoder::new(dom, params, limits).unwrap();
    let f = vec![Elem::<Gf8B>::ZERO; 8];
    let inputs = [f.as_slice()];
    let mut wss = [dec.workspace().unwrap()];
    let mut outs: [CandidateList<Gf8B>; 0] = [];
    let mut res: [Result<gs::Report, Error>; 1] = [Err(Error::NoInformation)];
    dec.decode_batch_into(&inputs, &mut wss, &mut outs, &mut res);
}

#[test]
#[should_panic(expected = "results length")]
fn gs_batch_panics_on_mismatched_results_len() {
    let limits = Limits::new(4, 8, 512, 100_000, 100_000, 1000, 16);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(8, 3, 2, limits).unwrap();
    let dec = gs::Decoder::new(dom, params, limits).unwrap();
    let f = vec![Elem::<Gf8B>::ZERO; 8];
    let inputs = [f.as_slice()];
    let mut wss = [dec.workspace().unwrap()];
    let mut outs = [dec.candidate_list().unwrap()];
    let mut res: [Result<gs::Report, Error>; 0] = [];
    dec.decode_batch_into(&inputs, &mut wss, &mut outs, &mut res);
}

#[test]
#[should_panic(expected = "does not match domain length")]
fn gs_batch_panics_on_invalid_frame_length() {
    let limits = Limits::new(4, 8, 512, 100_000, 100_000, 1000, 16);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(8, 3, 2, limits).unwrap();
    let dec = gs::Decoder::new(dom, params, limits).unwrap();
    let f_bad = vec![Elem::<Gf8B>::ZERO; 7];
    let inputs = [f_bad.as_slice()];
    let mut wss = [dec.workspace().unwrap()];
    let mut outs = [dec.candidate_list().unwrap()];
    let mut res: [Result<gs::Report, Error>; 1] = [Err(Error::NoInformation)];
    dec.decode_batch_into(&inputs, &mut wss, &mut outs, &mut res);
}

#[test]
#[should_panic(expected = "does not match domain length")]
fn kv_batch_panics_on_invalid_frame_rows() {
    let limits = Limits::new(4, 8, 512, 100_000, 100_000, 1000, 16);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let dec = kv::Decoder::new(
        dom,
        Config::new(3, Budget::Sum(12), Assignment::Greedy),
        limits,
    )
    .unwrap();
    let slab_bad = QarySlab::<Gf8B>::uniform(7).unwrap();
    let inputs = [slab_bad.as_view()];
    let mut wss = [dec.workspace().unwrap()];
    let mut outs = [dec.candidate_list().unwrap()];
    let mut res = [Err(Error::NoInformation)];
    dec.decode_batch_into(&inputs, &mut wss, &mut outs, &mut res);
}

#[cfg(feature = "parallel")]
#[test]
#[should_panic(expected = "does not match domain length")]
fn gs_par_batch_panics_on_invalid_frame_length() {
    let limits = Limits::new(4, 8, 512, 100_000, 100_000, 1000, 16);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(8, 3, 2, limits).unwrap();
    let dec = gs::Decoder::new(dom, params, limits).unwrap();
    let f_bad = vec![Elem::<Gf8B>::ZERO; 7];
    let inputs = [f_bad.as_slice()];
    let mut wss = [dec.workspace().unwrap()];
    let mut outs = [dec.candidate_list().unwrap()];
    let mut res: [Result<gs::Report, Error>; 1] = [Err(Error::NoInformation)];
    dec.decode_batch_par_into(&inputs, &mut wss, &mut outs, &mut res);
}

#[cfg(feature = "parallel")]
#[test]
#[should_panic(expected = "does not match domain length")]
fn kv_par_batch_panics_on_invalid_frame_rows() {
    let limits = Limits::new(4, 8, 512, 100_000, 100_000, 1000, 16);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let dec = kv::Decoder::new(
        dom,
        Config::new(3, Budget::Sum(12), Assignment::Greedy),
        limits,
    )
    .unwrap();
    let slab_bad = QarySlab::<Gf8B>::uniform(5).unwrap();
    let inputs = [slab_bad.as_view()];
    let mut wss = [dec.workspace().unwrap()];
    let mut outs = [dec.candidate_list().unwrap()];
    let mut res = [Err(Error::NoInformation)];
    dec.decode_batch_par_into(&inputs, &mut wss, &mut outs, &mut res);
}

//! Fail-closed backend tier verification and cross-field SIMD smoke decoding.
//!
//! When `GS_ENGINE_REQUIRE_TIER` is set, asserts that `fgf` resolves the exact
//! requested SIMD tier for the host and the core field types rather than
//! silently downgrading.

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::binary::{AES, Polynomial as BinaryPoly, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::Mersenne31;
    use fgf::{Backend, FiniteField};

    type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    let Ok(requested) = std::env::var("GS_ENGINE_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown GS_ENGINE_REQUIRE_TIER `{requested}`"));

    assert_eq!(
        fgf::backend(),
        tier,
        "fgf host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf8B>(),
        tier,
        "Gf8B resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf8B>().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf16>(),
        tier,
        "Gf16 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf16>().name()
    );
    let expected_m31 = match tier {
        Backend::V3GfniCrypto => Backend::V3,
        other => other,
    };
    assert_eq!(
        fgf::backend_for::<Mersenne31>(),
        expected_m31,
        "Mersenne31 resolves `{}` but `{}` was expected for `{requested}`",
        fgf::backend_for::<Mersenne31>().name(),
        expected_m31.name()
    );
}

#[cfg(feature = "simd")]
#[test]
fn cross_field_simd_smoke_decode() {
    use butterfly_fft::ntt::NttPlan;
    use fgf::binary::{AES, Polynomial as BinaryPoly, Rijndael16};
    use fgf::extension::Extension;
    use fgf::prime::{Goldilocks, Mersenne31};
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
    use gs_engine::gs;
    use gs_engine::params::{GsParams, Limits};
    use poly_ring::eval::EvaluationDomain;
    use poly_ring::poly::Polynomial;

    type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    let limits = Limits::new(8, 16, 4096, 1_000_000, 4_000_000, 100_000, 32);

    fn smoke_gs<F: FieldBuffer>(
        decoder: &gs::Decoder<F>,
        msg: &Polynomial<F>,
        err_positions: &[usize],
    ) {
        let mut received: Vec<Elem<F>> =
            decoder.points().iter().map(|&x| msg.evaluate(x)).collect();
        for &pos in err_positions {
            received[pos] = received[pos].add(Elem::<F>::ONE);
        }
        let mut ws = decoder.workspace().expect("workspace");
        let mut list = decoder.candidate_list().expect("candidate list");
        let report = decoder
            .decode_into(&received, &mut ws, &mut list)
            .expect("smoke decode");
        assert!(report.candidates() >= 1);
        assert!(list.iter().any(|c| c.polynomial() == msg));
    }

    // GF(2^8) binary subspace
    let gf8_dom = EvaluationDomain::<Gf8B>::additive_subspace(16).expect("gf8 domain");
    let gf8_params = GsParams::search(16, 5, 5, limits).expect("gf8 params");
    let gf8_dec = gs::Decoder::new_binary(gf8_dom, gf8_params, limits).expect("gf8 decoder");
    let gf8_msg = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(1).unwrap(),
        Elem::<Gf8B>::from_index(7).unwrap(),
        Elem::<Gf8B>::from_index(19).unwrap(),
        Elem::<Gf8B>::from_index(42).unwrap(),
        Elem::<Gf8B>::from_index(99).unwrap(),
    ])
    .unwrap();
    smoke_gs(&gf8_dec, &gf8_msg, &[0, 3, 6, 10, 14]);

    // GF(2^16) tower arbitrary domain
    let gf16_pts: Vec<Elem<Gf16>> = (1_u128..=15)
        .map(|i| Elem::<Gf16>::from_index(i * 257).unwrap())
        .collect();
    let gf16_dom = EvaluationDomain::<Gf16>::arbitrary(gf16_pts).expect("gf16 domain");
    let gf16_params = GsParams::search(15, 5, 5, limits).expect("gf16 params");
    let gf16_dec = gs::Decoder::new_binary(gf16_dom, gf16_params, limits).expect("gf16 decoder");
    let gf16_msg = Polynomial::<Gf16>::from_coefficients(&[
        Elem::<Gf16>::from_index(0x0102).unwrap(),
        Elem::<Gf16>::from_index(0x1357).unwrap(),
        Elem::<Gf16>::from_index(0x2468).unwrap(),
        Elem::<Gf16>::from_index(0xabcd).unwrap(),
        Elem::<Gf16>::from_index(0x00ef).unwrap(),
    ])
    .unwrap();
    smoke_gs(&gf16_dec, &gf16_msg, &[1, 4, 7, 11, 13]);

    // Mersenne31 arbitrary domain
    let m31_pts: Vec<Elem<Mersenne31>> = (1_u32..=12).map(Elem::<Mersenne31>::from_raw).collect();
    let m31_dom = EvaluationDomain::<Mersenne31>::arbitrary(m31_pts).expect("m31 domain");
    let m31_params = GsParams::search(12, 4, 4, limits).expect("m31 params");
    let m31_dec = gs::Decoder::new(m31_dom, m31_params, limits).expect("m31 decoder");
    let m31_msg = Polynomial::<Mersenne31>::from_coefficients(&[
        Elem::<Mersenne31>::from_raw(11),
        Elem::<Mersenne31>::from_raw(29),
        Elem::<Mersenne31>::from_raw(47),
        Elem::<Mersenne31>::from_raw(61),
    ])
    .unwrap();
    smoke_gs(&m31_dec, &m31_msg, &[0, 4, 8, 11]);

    // Goldilocks NTT coset
    let gl_plan = NttPlan::<Goldilocks>::new(16);
    let gl_params = GsParams::search(16, 5, 5, limits).expect("gl params");
    let gl_dec = gs::Decoder::new_ntt(gl_plan, Elem::<Goldilocks>::from_raw(7), gl_params, limits)
        .expect("gl decoder");
    let gl_msg = Polynomial::<Goldilocks>::from_coefficients(&[
        Elem::<Goldilocks>::from_raw(3),
        Elem::<Goldilocks>::from_raw(17),
        Elem::<Goldilocks>::from_raw(31),
        Elem::<Goldilocks>::from_raw(99),
        Elem::<Goldilocks>::from_raw(5),
    ])
    .unwrap();
    smoke_gs(&gl_dec, &gl_msg, &[1, 5, 7, 10, 15]);
}

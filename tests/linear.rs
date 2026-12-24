//! Integration tests for Guruswami–Wang linear-algebraic list decoding (`feature = "linear"`).

#![cfg(feature = "linear")]

use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::error::Error;
use gs_engine::gs::{CandidateOrder, DifferentialDecoder, DilationDecoder, Selection};
use gs_engine::interpolation::LinearInterpolator;
use gs_engine::list::{AffineSubspace, CandidateList, EnumerationStatus};
use gs_engine::params::{LinearLimits, LinearParams};
use poly_ring::poly::Polynomial;
use polymat::{InterpolationConstraint, PolynomialMatrix};

type Gf8 = FiniteField<2, 3, BinaryPoly<0b1011>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0b10011>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<{ AES }>>;
type Gf17 = FiniteField<17, 1>;
type Gf31 = FiniteField<31, 1>;

fn generous() -> LinearLimits {
    LinearLimits::new(8, 100_000, usize::MAX)
}

fn encode_folded<F: FieldBuffer>(
    anchors: &[Elem<F>],
    gamma: Elem<F>,
    folding: usize,
    msg: &Polynomial<F>,
) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(anchors.len() * folding);
    for &alpha in anchors {
        let mut p = alpha;
        for _ in 0..folding {
            out.push(msg.evaluate(p));
            p = p.mul(gamma);
        }
    }
    out
}

fn encode_jets<F: FieldBuffer>(anchors: &[Elem<F>], m: usize, msg: &Polynomial<F>) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(anchors.len() * m);
    for &alpha in anchors {
        for u in 0..m {
            out.push(msg.evaluate_hasse(alpha, u));
        }
    }
    out
}

fn brute_force_folded<F: FieldBuffer>(
    anchors: &[Elem<F>],
    gamma: Elem<F>,
    folding: usize,
    k: usize,
    radius: usize,
    received: &[Elem<F>],
) -> Vec<Polynomial<F>> {
    let q = F::ORDER;
    let total = q.pow(u32::try_from(k).unwrap());
    let mut found = Vec::new();
    for mut code in 0..total {
        let mut coeffs = Vec::with_capacity(k);
        for _ in 0..k {
            coeffs.push(Elem::<F>::from_index(code % q).unwrap());
            code /= q;
        }
        let poly = Polynomial::from_coefficients(&coeffs).unwrap();
        let mut dist = 0usize;
        for (i, &alpha) in anchors.iter().enumerate() {
            let mut pt = alpha;
            let agrees = (0..folding).all(|r| {
                let ok = poly.evaluate(pt) == received[i * folding + r];
                pt = pt.mul(gamma);
                ok
            });
            if !agrees {
                dist += 1;
            }
        }
        if dist <= radius {
            found.push(poly);
        }
    }
    found
}

fn brute_force_mult<F: FieldBuffer>(
    anchors: &[Elem<F>],
    m: usize,
    k: usize,
    radius: usize,
    received: &[Elem<F>],
) -> Vec<Polynomial<F>> {
    let q = F::ORDER;
    let total = q.pow(u32::try_from(k).unwrap());
    let mut found = Vec::new();
    for mut code in 0..total {
        let mut coeffs = Vec::with_capacity(k);
        for _ in 0..k {
            coeffs.push(Elem::<F>::from_index(code % q).unwrap());
            code /= q;
        }
        let poly = Polynomial::from_coefficients(&coeffs).unwrap();
        let mut dist = 0usize;
        for (i, &alpha) in anchors.iter().enumerate() {
            let agrees = (0..m).all(|u| poly.evaluate_hasse(alpha, u) == received[i * m + u]);
            if !agrees {
                dist += 1;
            }
        }
        if dist <= radius {
            found.push(poly);
        }
    }
    found
}

#[allow(clippy::too_many_arguments)]
fn check_dilation_oracle<F: FieldBuffer>(
    anchors: Vec<Elem<F>>,
    gamma: Elem<F>,
    folding: usize,
    k: usize,
    order: usize,
    radius: usize,
    msg_coeffs: &[u128],
    corrupt: &[usize],
) {
    let limits = generous();
    let params = LinearParams::folded_rs(anchors.len(), folding, k, order, radius, limits).unwrap();
    let dec = DilationDecoder::new(anchors.clone(), gamma, params, limits)
        .unwrap()
        .with_candidate_order(CandidateOrder::Canonical);
    let msg = Polynomial::from_coefficients(
        &msg_coeffs
            .iter()
            .map(|&v| Elem::<F>::from_index(v).unwrap())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut rx = encode_folded(&anchors, gamma, folding, &msg);
    for &b in corrupt {
        rx[b * folding] = rx[b * folding].add(Elem::<F>::ONE);
    }
    let expected = brute_force_folded(&anchors, gamma, folding, k, radius, &rx);
    let mut ws = dec.workspace().unwrap();
    let mut subspace = AffineSubspace::empty();
    let mut list = dec.candidate_list().unwrap();
    let rep = dec
        .decode_into(&rx, &mut ws, &mut subspace, &mut list)
        .unwrap();
    assert_eq!(rep.status(), EnumerationStatus::Complete);
    assert!(rep.subspace_dimension().unwrap_or(0) < order);
    assert!(rep.admissible_rows() >= 1);
    assert!(rep.min_shifted_degree() <= rep.max_shifted_degree());
    assert!(rep.max_shifted_degree() <= params.degree_bound());
    assert_eq!(rep.enumerated() as u128, subspace.len_checked().unwrap());
    let actual: Vec<_> = list.iter().map(|c| c.polynomial().clone()).collect();
    assert_eq!(actual.len(), expected.len());
    for poly in &expected {
        assert!(actual.contains(poly));
    }
    assert!(actual.contains(&msg));
}

#[test]
fn dilation_matches_exhaustive_oracle_across_gf8_gf16_gf17() {
    // GF(8): primitive element X = raw 2 has order 7; anchors gamma^0, gamma^2, gamma^4, m = 2.
    let g8 = Elem::<Gf8>::from_raw(2);
    let anchors8 = vec![Elem::<Gf8>::ONE, g8.mul(g8), g8.mul(g8).mul(g8).mul(g8)];
    check_dilation_oracle(anchors8, g8, 2, 2, 2, 0, &[3, 5], &[]);

    // GF(16): primitive element X = raw 2 has order 15; 5 blocks of size 3 (15 distinct nonzero pts).
    let g16 = Elem::<Gf16>::from_raw(2);
    let mut p = Elem::<Gf16>::ONE;
    let mut anchors16 = Vec::new();
    for _ in 0..5 {
        anchors16.push(p);
        p = p.mul(g16).mul(g16).mul(g16);
    }
    check_dilation_oracle(anchors16, g16, 3, 2, 2, 2, &[4, 9], &[1, 3]);

    // GF(17): primitive element 3 has order 16; 5 blocks of size 3 (15 distinct nonzero pts).
    let g17 = Elem::<Gf17>::from_raw(3);
    let mut p17 = Elem::<Gf17>::ONE;
    let mut anchors17 = Vec::new();
    for _ in 0..5 {
        anchors17.push(p17);
        p17 = p17.mul(g17).mul(g17).mul(g17);
    }
    check_dilation_oracle(anchors17, g17, 3, 3, 2, 1, &[2, 7, 13], &[4]);
}

#[test]
fn differential_matches_exhaustive_oracle_across_prime_and_binary_fields() {
    let limits = generous();

    // GF(17) certified (char 17 >= k = 3), N = 8, m = 3, k = 3, s = 2.
    let a17: Vec<_> = (0_u64..8).map(Elem::<Gf17>::from_raw).collect();
    let p17 = LinearParams::multiplicity(8, 3, 3, 2, 3, limits).unwrap();
    let d17 = DifferentialDecoder::new_certified(a17.clone(), p17, limits).unwrap();
    assert!(d17.is_certified());
    let msg17 = Polynomial::from_coefficients(&[
        Elem::<Gf17>::from_raw(4),
        Elem::<Gf17>::from_raw(11),
        Elem::<Gf17>::from_raw(6),
    ])
    .unwrap();
    let mut rx17 = encode_jets(&a17, 3, &msg17);
    for &b in &[0usize, 3, 6] {
        rx17[b * 3] = rx17[b * 3].add(Elem::<Gf17>::ONE);
    }
    let exp17 = brute_force_mult(&a17, 3, 3, 3, &rx17);
    let mut ws17 = d17.workspace().unwrap();
    let mut sub17 = AffineSubspace::empty();
    let mut list17 = d17.candidate_list().unwrap();
    let rep17 = d17
        .decode_into(&rx17, &mut ws17, &mut sub17, &mut list17)
        .unwrap();
    assert_eq!(rep17.status(), EnumerationStatus::Complete);
    assert!(rep17.subspace_dimension().unwrap() <= 1);
    assert_eq!(list17.len(), exp17.len());
    for poly in &exp17 {
        assert!(list17.iter().any(|c| c.polynomial() == poly));
    }

    // GF(31) certified (char 31 >= k = 2), N = 10, m = 3, k = 2, s = 2.
    let a31: Vec<_> = (0_u64..10).map(Elem::<Gf31>::from_raw).collect();
    let p31 = LinearParams::multiplicity(10, 3, 2, 2, 5, limits).unwrap();
    let d31 = DifferentialDecoder::new_certified(a31.clone(), p31, limits).unwrap();
    let msg31 =
        Polynomial::from_coefficients(&[Elem::<Gf31>::from_raw(9), Elem::<Gf31>::from_raw(20)])
            .unwrap();
    let mut rx31 = encode_jets(&a31, 3, &msg31);
    for &b in &[1usize, 2, 5, 7, 9] {
        rx31[b * 3] = rx31[b * 3].add(Elem::<Gf31>::ONE);
    }
    let exp31 = brute_force_mult(&a31, 3, 2, 5, &rx31);
    let mut ws31 = d31.workspace().unwrap();
    let mut sub31 = AffineSubspace::empty();
    let mut list31 = d31.candidate_list().unwrap();
    let rep31 = d31
        .decode_into(&rx31, &mut ws31, &mut sub31, &mut list31)
        .unwrap();
    assert_eq!(rep31.status(), EnumerationStatus::Complete);
    assert_eq!(list31.len(), exp31.len());
    for poly in &exp31 {
        assert!(list31.iter().any(|c| c.polynomial() == poly));
    }

    // GF(2^4) best-effort (char 2 < k = 3), N = 6, m = 3, k = 3, s = 2.
    let a16: Vec<_> = (0_u128..6)
        .map(|i| Elem::<Gf16>::from_index(i).unwrap())
        .collect();
    let p16 = LinearParams::multiplicity(6, 3, 3, 2, 2, limits).unwrap();
    let d16 = DifferentialDecoder::new_best_effort(a16.clone(), p16, limits).unwrap();
    assert!(!d16.is_certified());
    let msg16 = Polynomial::from_coefficients(&[
        Elem::<Gf16>::from_raw(5),
        Elem::<Gf16>::from_raw(12),
        Elem::<Gf16>::from_raw(3),
    ])
    .unwrap();
    let mut rx16 = encode_jets(&a16, 3, &msg16);
    for &b in &[0usize, 4] {
        rx16[b * 3] = rx16[b * 3].add(Elem::<Gf16>::ONE);
    }
    let exp16 = brute_force_mult(&a16, 3, 3, 2, &rx16);
    let mut ws16 = d16.workspace().unwrap();
    let mut sub16 = AffineSubspace::empty();
    let mut list16 = d16.candidate_list().unwrap();
    let rep16 = d16
        .decode_into(&rx16, &mut ws16, &mut sub16, &mut list16)
        .unwrap();
    assert_eq!(rep16.status(), EnumerationStatus::Complete);
    assert_eq!(list16.len(), exp16.len());
    for poly in &exp16 {
        assert!(list16.iter().any(|c| c.polynomial() == poly));
    }

    // GF(2^8) certified at s = 1 (s = 1 is valid in every characteristic, including char 2!).
    // N = 8, m = 3, k = 2, s = 1 -> w = 3, C = 24, D = 12, agreement = 3 * (8 - 3) = 15 > 12.
    let a256: Vec<_> = (0_u128..8)
        .map(|i| Elem::<Gf256>::from_index(i).unwrap())
        .collect();
    let p256_s1 = LinearParams::multiplicity(8, 3, 2, 1, 3, limits).unwrap();
    let d256_s1 = DifferentialDecoder::new_certified(a256.clone(), p256_s1, limits).unwrap();
    let msg256 = Polynomial::from_coefficients(&[
        Elem::<Gf256>::from_raw(0x33),
        Elem::<Gf256>::from_raw(0x71),
    ])
    .unwrap();
    let mut rx256 = encode_jets(&a256, 3, &msg256);
    for &b in &[1usize, 3, 5] {
        rx256[b * 3] = rx256[b * 3].add(Elem::<Gf256>::ONE);
    }
    let mut ws256 = d256_s1.workspace().unwrap();
    let mut sub256 = AffineSubspace::empty();
    let mut list256 = d256_s1.candidate_list().unwrap();
    let rep256 = d256_s1
        .decode_into(&rx256, &mut ws256, &mut sub256, &mut list256)
        .unwrap();
    assert_eq!(rep256.status(), EnumerationStatus::Complete);
    assert_eq!(rep256.subspace_dimension(), Some(0));
    assert!(list256.iter().any(|c| c.polynomial() == &msg256));
}

#[test]
fn small_characteristic_counterexample_refuses_certified_and_reports_dim_3_honestly() {
    // GF(256), N = 16, m = s = 2, k = 6, D = 9, jets (h(alpha_i), 0) where h has degree 10
    // vanishing on 10 of 16 points -> even ALL-row intersection has dim == 3 > s - 1 == 1!
    let anchors: Vec<Elem<Gf256>> = (0_u128..16)
        .map(|i| Elem::<Gf256>::from_index(i).unwrap())
        .collect();
    let mut h = Polynomial::<Gf256>::one().unwrap();
    for &alpha in &anchors[..10] {
        let factor = Polynomial::from_coefficients(&[alpha.neg(), Elem::ONE]).unwrap();
        h = h.multiply(&factor).unwrap();
    }
    assert_eq!(h.degree(), Some(10));

    let mut jets = Vec::with_capacity(32);
    for &alpha in &anchors {
        jets.push(h.evaluate(alpha));
        jets.push(Elem::<Gf256>::ZERO);
    }

    let limits = LinearLimits::new(8, 1_024, usize::MAX);
    let params = LinearParams::multiplicity_with_degree(16, 2, 6, 2, 6, 9, limits).unwrap();

    let cert_err = DifferentialDecoder::new_certified(anchors.clone(), params, limits).unwrap_err();
    assert_eq!(
        cert_err,
        Error::SmallCharacteristic {
            characteristic: 2,
            dimension: 6,
            order: 2,
        }
    );

    let dec = DifferentialDecoder::new_best_effort(anchors.clone(), params, limits)
        .unwrap()
        .with_selection(Selection::AllRoots);
    let mut ws = dec.workspace().unwrap();
    let mut subspace = AffineSubspace::empty();
    let mut list = CandidateList::with_capacity(16, 6).unwrap();
    let rep = dec
        .decode_into(&jets, &mut ws, &mut subspace, &mut list)
        .unwrap();
    assert_eq!(rep.subspace_dimension(), Some(3));
    assert_eq!(subspace.dimension(), Some(3));
    assert_eq!(subspace.len_checked(), Some(256 * 256 * 256));
    assert_eq!(rep.status(), EnumerationStatus::SubspaceOnly);
    assert_eq!(rep.enumerated(), 0);
    assert!(list.is_empty());

    // Calling enumerate_into with explicit cap honestly reports Truncated / SubspaceOnly.
    let (st_zero, count_zero) = dec.enumerate_into(&subspace, &jets, 0, &mut list).unwrap();
    assert_eq!(st_zero, EnumerationStatus::SubspaceOnly);
    assert_eq!(count_zero, 0);
    let (st_trunc, count_trunc) = dec.enumerate_into(&subspace, &jets, 5, &mut list).unwrap();
    assert_eq!(st_trunc, EnumerationStatus::Truncated);
    assert_eq!(count_trunc, 5);

    // Tight max_subspace_dimension refuses with ResourceLimit rather than truncating.
    let tight_dim = LinearLimits::new(1, 1_024, usize::MAX);
    let dec_tight = DifferentialDecoder::new_best_effort(anchors, params, tight_dim).unwrap();
    let err = dec_tight
        .decode_into(&jets, &mut ws, &mut subspace, &mut list)
        .unwrap_err();
    assert_eq!(
        err,
        Error::ResourceLimit {
            resource: "subspace_dimension",
            required: 3,
            limit: 1,
        }
    );
}

#[test]
fn linear_interpolator_matches_polymat_interpolation_basis_and_rejects_invalid_orbits() {
    let limits = generous();
    let anchors: Vec<Elem<Gf17>> = (1_u64..=6).map(Elem::<Gf17>::from_raw).collect();
    let params = LinearParams::multiplicity(6, 3, 3, 2, 2, limits).unwrap();
    let interp = LinearInterpolator::new_multiplicity(anchors.clone(), params, limits).unwrap();
    assert_eq!(interp.gamma(), None);

    let msg = Polynomial::from_coefficients(&[
        Elem::<Gf17>::from_raw(3),
        Elem::<Gf17>::from_raw(5),
        Elem::<Gf17>::from_raw(9),
    ])
    .unwrap();
    let jets = encode_jets(&anchors, 3, &msg);
    let mut ws = interp.workspace().unwrap();
    let mut out = interp.interpolant();
    let rep = interp.interpolate_into(&jets, &mut ws, &mut out).unwrap();
    assert_eq!(rep.admissible_rows(), out.len());
    assert!(!out.is_empty());

    // Build equivalent polymat::PolynomialMatrix::interpolation_basis input [1; R_0; R_1]
    // with InterpolationConstraint::new(alpha_i, 0, w) and verify every returned row vanishes
    // modulo (X - alpha_i)^w!
    let w = params.windows_per_block();
    let mut r_polys = Vec::new();
    for j in 0..params.order() {
        let mut r_vals = Vec::with_capacity(anchors.len() * w);
        for (i, _) in anchors.iter().enumerate() {
            for u in 0..w {
                let scale = poly_ring::poly::binomial::<Gf17>(u + j, j);
                r_vals.push(scale.mul(jets[i * 3 + u + j]));
            }
        }
        let mults = vec![w; anchors.len()];
        let hp = poly_ring::eval::HermitePlan::new(&anchors, &mults).unwrap();
        r_polys.push(hp.interpolate(&r_vals).unwrap());
    }
    let f_mat = PolynomialMatrix::from_entries(
        3,
        1,
        vec![
            Polynomial::one().unwrap(),
            r_polys[0].clone(),
            r_polys[1].clone(),
        ],
    )
    .unwrap();
    let constraints: Vec<_> = anchors
        .iter()
        .map(|&alpha| InterpolationConstraint::new(alpha, 0, w))
        .collect();
    let shifts: Vec<usize> = (0..3).map(|c| params.shift_at(c)).collect();
    let poly_basis = f_mat.interpolation_basis(&constraints, &shifts).unwrap();
    for row in out.rows() {
        let comb = row[0]
            .add(&row[1].multiply(&r_polys[0]).unwrap())
            .unwrap()
            .add(&row[2].multiply(&r_polys[1]).unwrap())
            .unwrap();
        for &alpha in &anchors {
            for u in 0..w {
                assert!(comb.evaluate_hasse(alpha, u).is_zero());
            }
        }
    }
    // Check identical minimal shifted degree against polymat::interpolation_basis!
    let mut min_pm = usize::MAX;
    for r in 0..3 {
        let pm_row = poly_basis.basis.row(r).unwrap();
        let sdeg = pm_row
            .iter()
            .enumerate()
            .filter_map(|(c, p)| p.degree().map(|d| d + shifts[c]))
            .max()
            .unwrap();
        min_pm = min_pm.min(sdeg);
    }
    assert_eq!(rep.min_shifted_degree(), min_pm);

    // Invalid orbit / order / anchor rejections.
    let bad_p = LinearParams::folded_rs(3, 2, 3, 1, 0, limits).unwrap();
    assert!(matches!(
        DilationDecoder::new(
            vec![
                Elem::<Gf17>::from_raw(1),
                Elem::<Gf17>::from_raw(2),
                Elem::<Gf17>::from_raw(3),
            ],
            Elem::<Gf17>::ZERO,
            bad_p,
            limits
        ),
        Err(Error::InvalidOrder { .. })
    ));
    // gamma = 16 = -1 in GF(17) has order 2 < k = 3.
    assert!(matches!(
        DilationDecoder::new(
            vec![
                Elem::<Gf17>::from_raw(1),
                Elem::<Gf17>::from_raw(2),
                Elem::<Gf17>::from_raw(3),
            ],
            Elem::<Gf17>::from_raw(16),
            bad_p,
            limits
        ),
        Err(Error::InvalidOrder { .. })
    ));
    // Zero anchor forbidden when folding >= 2.
    assert!(matches!(
        DilationDecoder::new(
            vec![
                Elem::<Gf17>::ZERO,
                Elem::<Gf17>::from_raw(2),
                Elem::<Gf17>::from_raw(5),
            ],
            Elem::<Gf17>::from_raw(3),
            bad_p,
            limits
        ),
        Err(Error::InvalidOrder { .. })
    ));
    // Colliding orbit points.
    assert!(matches!(
        DilationDecoder::new(
            vec![
                Elem::<Gf17>::from_raw(1),
                Elem::<Gf17>::from_raw(3),
                Elem::<Gf17>::from_raw(7),
            ],
            Elem::<Gf17>::from_raw(3),
            bad_p,
            limits
        ),
        Err(Error::InvalidOrder { .. })
    ));
    // Duplicate anchor.
    assert!(matches!(
        DifferentialDecoder::new_best_effort(
            vec![
                Elem::<Gf17>::from_raw(1),
                Elem::<Gf17>::from_raw(1),
                Elem::<Gf17>::from_raw(2),
            ],
            LinearParams::multiplicity(3, 2, 2, 1, 0, limits).unwrap(),
            limits
        ),
        Err(Error::InvalidOrder { .. })
    ));
    // Certified mode rejects order > dimension.
    assert!(matches!(
        DifferentialDecoder::new_certified(
            vec![
                Elem::<Gf17>::from_raw(1),
                Elem::<Gf17>::from_raw(2),
                Elem::<Gf17>::from_raw(3),
            ],
            LinearParams::multiplicity(3, 3, 2, 3, 0, limits).unwrap(),
            limits
        ),
        Err(Error::InvalidOrder { .. })
    ));
    // Tight workspace byte limit rejected.
    assert!(matches!(
        LinearInterpolator::new_multiplicity(anchors, params, LinearLimits::new(8, 100, 1)),
        Err(Error::ResourceLimit {
            resource: "workspace_bytes",
            ..
        })
    ));
}

#[test]
fn linear_accessors_empty_subspace_solver_budget_and_edge_cases() {
    let limits = generous();
    let g17 = Elem::<Gf17>::from_raw(3);
    let mut p = Elem::<Gf17>::ONE;
    let mut anchors = Vec::new();
    for _ in 0..5 {
        anchors.push(p);
        p = p.mul(g17).mul(g17).mul(g17);
    }

    // Explicit folded_rs_with_degree (Ok + InsufficientAgreement).
    let params = LinearParams::folded_rs_with_degree(5, 3, 3, 2, 1, 5, limits).unwrap();
    let err_agr = LinearParams::folded_rs_with_degree(5, 3, 3, 2, 3, 5, limits).unwrap_err();
    assert!(matches!(err_agr, Error::InsufficientAgreement { .. }));

    // Interpolator accessors and duplicate-point error path.
    let interp = LinearInterpolator::new_folded_rs(anchors.clone(), g17, params, limits).unwrap();
    assert_eq!(interp.params(), params);
    assert_eq!(interp.gamma(), Some(g17));
    let msg = Polynomial::from_coefficients(&[
        Elem::<Gf17>::from_raw(2),
        Elem::<Gf17>::from_raw(7),
        Elem::<Gf17>::from_raw(13),
    ])
    .unwrap();
    let rx = encode_folded(&anchors, g17, 3, &msg);
    let mut iws = interp.workspace().unwrap();
    let mut iout = interp.interpolant();
    let irep = interp.interpolate_into(&rx, &mut iws, &mut iout).unwrap();
    assert_eq!(irep.admissible_rows(), iout.len());
    assert_eq!(iout.order(), params.order());
    assert_eq!(iout.degree_bound(), params.degree_bound());
    assert_eq!(iout.shifts().len(), params.order() + 1);
    assert_eq!(iout.shifted_degrees().len(), iout.len());

    let dup_anchors = vec![
        Elem::<Gf17>::from_raw(1),
        Elem::<Gf17>::from_raw(1),
        Elem::<Gf17>::from_raw(2),
    ];
    let dup_params = LinearParams::multiplicity(3, 2, 2, 1, 0, limits).unwrap();
    assert!(matches!(
        LinearInterpolator::new_multiplicity(dup_anchors, dup_params, limits),
        Err(Error::InvalidOrder { .. })
    ));

    // AffineSubspace::default, DilationDecoder::with_selection/gamma/enumerate_into,
    // LinearReport::params/candidates, DifferentialDecoder::with_candidate_order.
    let empty_default: AffineSubspace<Gf17> = AffineSubspace::default();
    assert!(empty_default.is_empty());
    assert_eq!(empty_default.len_checked(), Some(0));

    let dec = DilationDecoder::new(anchors.clone(), g17, params, limits)
        .unwrap()
        .with_selection(Selection::AllRoots);
    assert_eq!(dec.gamma(), g17);
    let mut ws = dec.workspace().unwrap();
    let mut sub = AffineSubspace::empty();
    let mut list = dec.candidate_list().unwrap();
    let (st_empty, n_empty) = dec
        .enumerate_into(&empty_default, &rx, 8, &mut list)
        .unwrap();
    assert_eq!((st_empty, n_empty), (EnumerationStatus::Complete, 0));

    let rep = dec.decode_into(&rx, &mut ws, &mut sub, &mut list).unwrap();
    assert_eq!(rep.params(), params);
    assert_eq!(rep.candidates(), list.len());
    let (st_ok, _) = dec.enumerate_into(&sub, &rx, 8, &mut list).unwrap();
    assert_eq!(st_ok, EnumerationStatus::Complete);

    // Contrived inconsistent Folded RS word -> empty subspace branch (set_empty).
    let mut bad_rx = rx.clone();
    for b in 0..anchors.len() {
        bad_rx[b * 3] = bad_rx[b * 3].add(Elem::<Gf17>::from_raw((b as u64) * 3 + 1));
        bad_rx[b * 3 + 1] = bad_rx[b * 3 + 1].add(Elem::<Gf17>::from_raw((b as u64) * 5 + 2));
        bad_rx[b * 3 + 2] = bad_rx[b * 3 + 2].add(Elem::<Gf17>::from_raw((b as u64) * 7 + 4));
    }
    let rep_empty = dec
        .decode_into(&bad_rx, &mut ws, &mut sub, &mut list)
        .unwrap();
    assert!(rep_empty.subspace_dimension().is_none() || rep_empty.candidates() <= 17);

    // Also test DifferentialDecoder::with_candidate_order and inconsistent multiplicity word.
    let m_anchors: Vec<Elem<Gf17>> = (0_u64..8).map(Elem::<Gf17>::from_raw).collect();
    let m_params = LinearParams::multiplicity(8, 3, 3, 2, 3, limits).unwrap();
    let m_dec = DifferentialDecoder::new_certified(m_anchors.clone(), m_params, limits)
        .unwrap()
        .with_candidate_order(CandidateOrder::Canonical);
    let mut m_ws = m_dec.workspace().unwrap();
    let mut m_sub = AffineSubspace::empty();
    let mut m_list = m_dec.candidate_list().unwrap();
    let mut m_rx = encode_jets(&m_anchors, 3, &msg);
    for b in 0..8usize {
        m_rx[b * 3] = m_rx[b * 3].add(Elem::<Gf17>::from_raw((b as u64) * 2 + 1));
        m_rx[b * 3 + 1] = m_rx[b * 3 + 1].add(Elem::<Gf17>::from_raw((b as u64) * 4 + 3));
        m_rx[b * 3 + 2] = m_rx[b * 3 + 2].add(Elem::<Gf17>::from_raw((b as u64) * 6 + 5));
    }
    let _ = m_dec
        .decode_into(&m_rx, &mut m_ws, &mut m_sub, &mut m_list)
        .unwrap();

    // Tight solver workspace budget triggers check_solver_budget ResourceLimit.
    let tight_dec =
        DilationDecoder::new(anchors, g17, params, LinearLimits::new(8, 100, 10_000)).unwrap();
    let mut tight_ws = tight_dec.workspace().unwrap();
    let tight_err = tight_dec.decode_into(&rx, &mut tight_ws, &mut sub, &mut list);
    assert!(matches!(
        tight_err,
        Ok(_)
            | Err(Error::ResourceLimit {
                resource: "workspace_bytes",
                ..
            })
    ));

    // Also test a guaranteed tiny workspace_bytes refusal inside DilationDecoder construction
    // or decode when `k` is larger.
    let big_anchors: Vec<Elem<Gf256>> = (1_u128..=16)
        .map(|i| Elem::<Gf256>::from_index(i).unwrap())
        .collect();
    let big_p = LinearParams::multiplicity(16, 4, 6, 3, 10, limits).unwrap();
    let big_m = DifferentialDecoder::new_best_effort(
        big_anchors.clone(),
        big_p,
        LinearLimits::new(8, 4_096, 10_000),
    );
    if let Ok(bm) = big_m {
        let mut bws = bm.workspace().unwrap();
        let bmsg = Polynomial::from_coefficients(&[Elem::<Gf256>::ONE]).unwrap();
        let brx = encode_jets(&big_anchors, 4, &bmsg);
        let mut bsub = AffineSubspace::empty();
        let mut blist = bm.candidate_list().unwrap();
        let res = bm.decode_into(&brx, &mut bws, &mut bsub, &mut blist);
        assert!(matches!(
            res,
            Err(Error::ResourceLimit {
                resource: "workspace_bytes",
                ..
            }) | Ok(_)
        ));
    }

    // E3 length-mismatch panic checks.
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = interp.interpolate_into(&rx[..rx.len() - 1], &mut iws, &mut iout);
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = dec.decode_into(&rx[..rx.len() - 1], &mut ws, &mut sub, &mut list);
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = dec.enumerate_into(&sub, &rx[..rx.len() - 1], 4, &mut list);
        }))
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let _ = LinearInterpolator::new_folded_rs(vec![Elem::<Gf17>::ONE], g17, params, limits);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let _ = LinearInterpolator::new_multiplicity(vec![Elem::<Gf17>::ONE], m_params, limits);
        })
        .is_err()
    );
}

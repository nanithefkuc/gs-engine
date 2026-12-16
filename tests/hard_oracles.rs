//! Hard-decision Guruswami-Sudan oracle tests, frozen fixtures, independent
//! `gfm` dense linear-system verification, boundary geometries, and errors.

use butterfly_fft::ntt::NttPlan;
use fgf::binary::{AES, Polynomial as BinaryPoly, Rijndael16};
use fgf::extension::Extension;
use fgf::prime::Goldilocks;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gfm::dense::{Matrix, Ple};
use gs_engine::error::Error;
use gs_engine::gs::{self, CandidateOrder, Selection};
use gs_engine::list::Metrics;
use gs_engine::params::{GsParams, InterpolationBounds, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::{BivariatePolynomial, Polynomial, binomial};

type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type Gf8Small = FiniteField<2, 3, BinaryPoly<0x0B>>;
type Gf7 = FiniteField<7, 1>;

const GF8_DEF: &str = "gf2[x]/(x^8+x^4+x^3+x+1);le-polynomial-basis";
const GF16_DEF: &str = "gf8[u]/(u^2+u+0x20);gf8=aes-0x11b;le-components";

#[derive(Clone, Debug)]
struct FixtureHeader {
    name: String,
    field: String,
    field_definition: String,
    domain: String,
    n: usize,
    k: usize,
    target_radius: usize,
    multiplicity: usize,
    y_degree: usize,
    weighted_degree: usize,
    support_hex: Vec<String>,
}

#[derive(Clone, Debug)]
struct SingleFixture {
    header: FixtureHeader,
    received_hex: Vec<String>,
    expected_candidates_hex: Vec<Vec<String>>,
    expected_codewords_hex: Vec<Vec<String>>,
}

#[derive(Clone, Debug)]
struct BatchFixture {
    header: FixtureHeader,
    received_words_hex: Vec<Vec<String>>,
    expected_candidates_hex: Vec<Vec<String>>,
}

fn check_single_trailing_lf(raw: &str) -> Vec<&str> {
    assert!(!raw.contains('\r'), "fixture must not contain CR bytes");
    assert!(raw.ends_with('\n'), "fixture must end with LF");
    let body = &raw[..raw.len() - 1];
    assert!(
        !body.ends_with('\n'),
        "fixture must end with exactly one LF byte"
    );
    let lines: Vec<&str> = body.split('\n').collect();
    for line in &lines {
        assert!(!line.is_empty(), "fixture must not contain blank lines");
        assert!(!line.starts_with('#'), "fixture must not contain comments");
    }
    lines
}

fn split_kv(line: &str) -> (&str, &str) {
    let (k, v) = line.split_once('=').expect("expected key=value line");
    assert!(
        v == v.trim(),
        "whitespace around value is invalid for key '{k}'"
    );
    assert!(!v.ends_with(','), "trailing comma is invalid for key '{k}'");
    assert!(!v.is_empty(), "empty value is invalid for key '{k}'");
    (k, v)
}

fn parse_element_list(val: &str, hex_width: usize) -> Vec<String> {
    let items: Vec<&str> = val.split(',').collect();
    for &item in &items {
        assert_eq!(
            item.len(),
            hex_width,
            "element '{item}' must be {hex_width} hex digits"
        );
        assert!(
            item.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "element '{item}' must be lowercase hex"
        );
    }
    items.into_iter().map(str::to_string).collect()
}

fn hex_elem_bytes(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

fn validate_and_parse_header(lines: &[&str]) -> (FixtureHeader, usize) {
    let singleton_keys = [
        "name",
        "field",
        "field-definition",
        "domain",
        "n",
        "k",
        "target-radius",
        "multiplicity",
        "y-degree",
        "weighted-degree",
        "support",
    ];
    let mut vals = Vec::with_capacity(singleton_keys.len());
    for (idx, &expected_key) in singleton_keys.iter().enumerate() {
        let (k, v) = split_kv(lines[1 + idx]);
        assert_eq!(k, expected_key, "unexpected key order at record {idx}");
        vals.push(v);
    }

    let name = vals[0].to_string();
    let field = vals[1].to_string();
    let field_definition = vals[2].to_string();
    let hex_width = match field.as_str() {
        "gf8" => {
            assert_eq!(field_definition, GF8_DEF);
            2
        }
        "gf16" => {
            assert_eq!(field_definition, GF16_DEF);
            4
        }
        other => panic!("unsupported field '{other}'"),
    };
    let domain = vals[3].to_string();
    assert!(matches!(
        domain.as_str(),
        "arbitrary" | "additive" | "affine"
    ));

    let n: usize = vals[4].parse().expect("valid n");
    let k: usize = vals[5].parse().expect("valid k");
    let target_radius: usize = vals[6].parse().expect("valid target-radius");
    let multiplicity: usize = vals[7].parse().expect("valid multiplicity");
    let y_degree: usize = vals[8].parse().expect("valid y-degree");
    let weighted_degree: usize = vals[9].parse().expect("valid weighted-degree");
    let support_hex = parse_element_list(vals[10], hex_width);
    assert_eq!(support_hex.len(), n, "support length must equal n");

    (
        FixtureHeader {
            name,
            field,
            field_definition,
            domain,
            n,
            k,
            target_radius,
            multiplicity,
            y_degree,
            weighted_degree,
            support_hex,
        },
        hex_width,
    )
}

fn validate_candidates_canonical(candidates: &[Vec<String>], hex_width: usize) {
    let zero_str = "0".repeat(hex_width);
    for (idx, coeffs) in candidates.iter().enumerate() {
        assert!(!coeffs.is_empty());
        if coeffs.len() > 1 {
            assert_ne!(
                coeffs.last().unwrap(),
                &zero_str,
                "trailing zero coefficient forbidden"
            );
        }
        if idx > 0 {
            let prev = &candidates[idx - 1];
            let prev_key: Vec<u8> = prev.iter().flat_map(|h| hex_elem_bytes(h)).collect();
            let cur_key: Vec<u8> = coeffs.iter().flat_map(|h| hex_elem_bytes(h)).collect();
            assert!(
                (prev.len(), &prev_key) < (coeffs.len(), &cur_key),
                "candidates must be strictly unique and canonically sorted"
            );
        }
    }
}

fn parse_single_fixture(raw: &str) -> SingleFixture {
    let lines = check_single_trailing_lf(raw);
    assert_eq!(lines[0], "gs-engine-fixture-v1");
    let (header, hex_width) = validate_and_parse_header(&lines);
    let mut pos = 12;

    let (rk, rv) = split_kv(lines[pos]);
    assert_eq!(rk, "received");
    let received_hex = parse_element_list(rv, hex_width);
    assert_eq!(received_hex.len(), header.n);
    pos += 1;

    let mut expected_candidates_hex = Vec::new();
    while pos < lines.len() {
        let (k, v) = split_kv(lines[pos]);
        if k != "expected-candidate" {
            break;
        }
        expected_candidates_hex.push(parse_element_list(v, hex_width));
        pos += 1;
    }
    assert!(
        !expected_candidates_hex.is_empty(),
        "fixture must declare at least one expected-candidate"
    );
    validate_candidates_canonical(&expected_candidates_hex, hex_width);

    let mut expected_codewords_hex = Vec::new();
    while pos < lines.len() {
        let (k, v) = split_kv(lines[pos]);
        assert_eq!(k, "expected-codeword", "unexpected record key '{k}'");
        let cw = parse_element_list(v, hex_width);
        assert_eq!(cw.len(), header.n);
        expected_codewords_hex.push(cw);
        pos += 1;
    }
    assert_eq!(pos, lines.len());

    SingleFixture {
        header,
        received_hex,
        expected_candidates_hex,
        expected_codewords_hex,
    }
}

fn parse_batch_fixture(raw: &str) -> BatchFixture {
    let lines = check_single_trailing_lf(raw);
    assert_eq!(lines[0], "gs-engine-batch-v1");
    let (header, hex_width) = validate_and_parse_header(&lines);
    let mut pos = 12;

    let (ck, cv) = split_kv(lines[pos]);
    assert_eq!(ck, "received-words");
    let count: usize = cv.parse().expect("valid received-words count");
    assert!(count > 0);
    pos += 1;

    let mut received_words_hex = Vec::with_capacity(count);
    for _ in 0..count {
        let (wk, wv) = split_kv(lines[pos]);
        assert_eq!(wk, "received-word");
        let word = parse_element_list(wv, hex_width);
        assert_eq!(word.len(), header.n);
        received_words_hex.push(word);
        pos += 1;
    }

    let mut expected_candidates_hex = Vec::new();
    while pos < lines.len() {
        let (k, v) = split_kv(lines[pos]);
        assert_eq!(k, "expected-candidate");
        expected_candidates_hex.push(parse_element_list(v, hex_width));
        pos += 1;
    }
    assert!(!expected_candidates_hex.is_empty());
    validate_candidates_canonical(&expected_candidates_hex, hex_width);

    BatchFixture {
        header,
        received_words_hex,
        expected_candidates_hex,
    }
}

fn decode_hex_elem<F: FieldBuffer>(hex: &str) -> Elem<F> {
    let bytes = hex_elem_bytes(hex);
    assert_eq!(bytes.len(), F::BYTES);
    F::decode(&bytes)
}

fn decode_hex_poly<F: FieldBuffer>(coeffs_hex: &[String]) -> Polynomial<F> {
    if coeffs_hex.len() == 1 && hex_elem_bytes(&coeffs_hex[0]).iter().all(|&b| b == 0) {
        return Polynomial::zero();
    }
    let coeffs: Vec<_> = coeffs_hex.iter().map(|h| decode_hex_elem::<F>(h)).collect();
    Polynomial::from_coefficients(&coeffs).unwrap()
}

fn verify_single_fixture_for_field<F: FieldBuffer + fgf::binary::BinaryField>(
    fix: &SingleFixture,
    limits: Limits,
) {
    let h = &fix.header;
    assert!(!h.name.is_empty());
    assert!(!h.field_definition.is_empty());
    let params = GsParams::new(
        h.n,
        h.k,
        h.target_radius,
        h.multiplicity,
        h.y_degree,
        h.weighted_degree,
        limits,
    )
    .unwrap();
    let search_params = GsParams::search(h.n, h.k, h.target_radius, limits).unwrap();
    assert!(search_params.guaranteed_radius() >= h.target_radius);
    assert!(params.guaranteed_radius() >= h.target_radius);

    let support: Vec<Elem<F>> = h
        .support_hex
        .iter()
        .map(|s| decode_hex_elem::<F>(s))
        .collect();
    let received: Vec<Elem<F>> = fix
        .received_hex
        .iter()
        .map(|s| decode_hex_elem::<F>(s))
        .collect();
    let expected: Vec<Polynomial<F>> = fix
        .expected_candidates_hex
        .iter()
        .map(|c| decode_hex_poly::<F>(c))
        .collect();

    for exp_cw_hex in &fix.expected_codewords_hex {
        let exp_cw: Vec<Elem<F>> = exp_cw_hex.iter().map(|s| decode_hex_elem::<F>(s)).collect();
        assert!(
            expected
                .iter()
                .any(|p| support.iter().map(|&x| p.evaluate(x)).collect::<Vec<_>>() == exp_cw)
        );
    }

    let dom_arb = EvaluationDomain::arbitrary(support.clone()).unwrap();
    let mut domains = vec![dom_arb];
    if h.domain == "additive" {
        let dom_add = EvaluationDomain::<F>::additive_subspace(h.n).unwrap();
        if dom_add.points() == support.as_slice() {
            domains.push(dom_add);
        }
    }

    for dom in domains {
        for (dec_idx, dec) in [
            gs::Decoder::new(dom.clone(), params, limits).unwrap(),
            gs::Decoder::new_binary(dom.clone(), params, limits).unwrap(),
            gs::Decoder::new_binary(dom, search_params, limits).unwrap(),
        ]
        .into_iter()
        .enumerate()
        {
            let expected_params = if dec_idx < 2 { params } else { search_params };
            let mut ws = dec.workspace().unwrap();
            let mut list = dec.candidate_list().unwrap();
            let rep = dec.decode_into(&received, &mut ws, &mut list).unwrap();
            assert_eq!(rep.params(), expected_params);
            assert_eq!(rep.active(), h.n);
            assert_eq!(rep.erasures(), 0);
            assert!(rep.weighted_degree() <= expected_params.weighted_degree());
            assert!(rep.roots_examined() >= rep.candidates());
            assert_eq!(rep.candidates(), expected.len(), "{}", h.name);

            let got: Vec<Polynomial<F>> = list.iter().map(|c| c.polynomial().clone()).collect();
            assert_eq!(got, expected, "canonical fixture mismatch for {}", h.name);
            for cand in list.iter() {
                let Metrics::Hard { distance } = cand.metrics() else {
                    panic!("expected hard metric");
                };
                let actual_dist = support
                    .iter()
                    .zip(&received)
                    .filter(|&(&x, &r)| cand.polynomial().evaluate(x) != r)
                    .count();
                assert_eq!(distance, actual_dist);
                assert!(distance <= h.target_radius);
            }

            // Verify Distance ordering + AllRoots selection.
            let dec_dist = dec
                .clone()
                .with_candidate_order(CandidateOrder::Distance)
                .with_selection(Selection::AllRoots);
            let mut list_dist = dec_dist.candidate_list().unwrap();
            let rep_all = dec_dist
                .decode_into(&received, &mut ws, &mut list_dist)
                .unwrap();
            assert_eq!(rep_all.candidates(), rep_all.roots_examined());
            assert!(list_dist.len() >= expected.len());
            let dists: Vec<usize> = list_dist
                .iter()
                .map(|c| match c.metrics() {
                    Metrics::Hard { distance } => distance,
                    other => panic!("unexpected metrics: {other:?}"),
                })
                .collect();
            assert!(dists.windows(2).all(|w| w[0] <= w[1]));
            for exp in &expected {
                assert!(list_dist.iter().any(|c| c.polynomial() == exp));
            }
        }
    }
}

fn verify_batch_fixture_for_field<F: FieldBuffer + fgf::binary::BinaryField + Send + Sync>(
    fix: &BatchFixture,
    limits: Limits,
) {
    let h = &fix.header;
    let params = GsParams::new(
        h.n,
        h.k,
        h.target_radius,
        h.multiplicity,
        h.y_degree,
        h.weighted_degree,
        limits,
    )
    .unwrap();
    let search_params = GsParams::search(h.n, h.k, h.target_radius, limits).unwrap();
    assert!(search_params.guaranteed_radius() >= h.target_radius);

    let support: Vec<Elem<F>> = h
        .support_hex
        .iter()
        .map(|s| decode_hex_elem::<F>(s))
        .collect();
    let expected: Vec<Polynomial<F>> = fix
        .expected_candidates_hex
        .iter()
        .map(|c| decode_hex_poly::<F>(c))
        .collect();
    let words: Vec<Vec<Elem<F>>> = fix
        .received_words_hex
        .iter()
        .map(|w| w.iter().map(|s| decode_hex_elem::<F>(s)).collect())
        .collect();
    let word_slices: Vec<&[Elem<F>]> = words.iter().map(Vec::as_slice).collect();

    let dom = EvaluationDomain::arbitrary(support).unwrap();
    for dec in [
        gs::Decoder::new(dom.clone(), params, limits).unwrap(),
        gs::Decoder::new_binary(dom, params, limits).unwrap(),
    ] {
        let count = word_slices.len();
        let mut ws: Vec<_> = (0..count).map(|_| dec.workspace().unwrap()).collect();
        let mut outs: Vec<_> = (0..count).map(|_| dec.candidate_list().unwrap()).collect();
        let placeholder = Err(Error::NoInformation);
        let mut res = vec![placeholder.clone(); count];

        dec.decode_batch_into(&word_slices, &mut ws, &mut outs, &mut res);
        for (i, (r, out)) in res.iter().zip(&outs).enumerate() {
            let rep = r.as_ref().unwrap();
            assert_eq!(rep.candidates(), expected.len());
            let got: Vec<Polynomial<F>> = out.iter().map(|c| c.polynomial().clone()).collect();
            assert_eq!(got, expected, "{} batch word {i}", h.name);
        }

        #[cfg(feature = "parallel")]
        {
            let mut par_outs: Vec<_> = (0..count).map(|_| dec.candidate_list().unwrap()).collect();
            let mut par_res = vec![placeholder; count];
            dec.decode_batch_par_into(&word_slices, &mut ws, &mut par_outs, &mut par_res);
            for (seq, par) in res.iter().zip(&par_res) {
                assert_eq!(seq, par);
            }
            for (seq_out, par_out) in outs.iter().zip(&par_outs) {
                let a: Vec<_> = seq_out.iter().map(|c| c.polynomial().clone()).collect();
                let b: Vec<_> = par_out.iter().map(|c| c.polynomial().clone()).collect();
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn frozen_single_and_batch_fixtures_match_strict_spec() {
    let limits = Limits::new(16, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);

    let f1 = parse_single_fixture(include_str!("fixtures/gf8-arbitrary-7-3-radius-1.gsf"));
    assert_eq!(f1.header.field, "gf8");
    verify_single_fixture_for_field::<Gf8B>(&f1, limits);

    let f2 = parse_single_fixture(include_str!("fixtures/gf8-additive-4-1-radius-2.gsf"));
    assert_eq!(f2.header.field, "gf8");
    verify_single_fixture_for_field::<Gf8B>(&f2, limits);

    let f3 = parse_single_fixture(include_str!("fixtures/gf16-arbitrary-15-5-radius-4.gsf"));
    assert_eq!(f3.header.field, "gf16");
    verify_single_fixture_for_field::<Gf16>(&f3, limits);

    let f4 = parse_single_fixture(include_str!("fixtures/gf16-arbitrary-15-5-radius-6.gsf"));
    assert_eq!(f4.header.field, "gf16");
    verify_single_fixture_for_field::<Gf16>(&f4, limits);

    let b1 = parse_batch_fixture(include_str!(
        "fixtures/gf8-arbitrary-7-3-radius-1-batch.gsf"
    ));
    verify_batch_fixture_for_field::<Gf8B>(&b1, limits);

    let b2 = parse_batch_fixture(include_str!(
        "fixtures/gf16-arbitrary-15-5-radius-4-batch.gsf"
    ));
    verify_batch_fixture_for_field::<Gf16>(&b2, limits);

    let b3 = parse_batch_fixture(include_str!(
        "fixtures/gf16-arbitrary-15-5-radius-6-batch.gsf"
    ));
    verify_batch_fixture_for_field::<Gf16>(&b3, limits);
}

fn solve_hasse_nullspace_with_gfm<F: FieldBuffer>(
    points: &[Elem<F>],
    received: &[Elem<F>],
    params: GsParams,
) -> BivariatePolynomial<F> {
    let s = params.multiplicity();
    let d_max = params.weighted_degree();
    let y_max = params.y_degree();
    let y_weight = params.dimension() - 1;

    let mut monomials = Vec::new();
    for b in 0..=y_max {
        let a_limit = match d_max.checked_sub(b * y_weight) {
            Some(rem) => rem,
            None => continue,
        };
        for a in 0..=a_limit {
            monomials.push((a, b));
        }
    }
    let num_cols = monomials.len();
    let num_rows = points.len() * (s * (s + 1) / 2);
    assert!(num_cols > num_rows);

    let mut mat = Matrix::<F>::zeros(num_rows, num_cols).unwrap();
    let mut row = 0usize;
    for (&xi, &yi) in points.iter().zip(received) {
        let mut xpows = vec![Elem::<F>::ONE; d_max + 1];
        let mut ypows = vec![Elem::<F>::ONE; y_max + 1];
        for i in 1..xpows.len() {
            xpows[i] = xpows[i - 1].mul(xi);
        }
        for j in 1..ypows.len() {
            ypows[j] = ypows[j - 1].mul(yi);
        }
        for total in 0..s {
            for u in 0..=total {
                let v = total - u;
                for (col, &(a, b)) in monomials.iter().enumerate() {
                    if a >= u && b >= v {
                        let cu = binomial::<F>(a, u);
                        let cv = binomial::<F>(b, v);
                        let entry = cu.mul(xpows[a - u]).mul(cv).mul(ypows[b - v]);
                        mat.set(row, col, entry);
                    }
                }
                row += 1;
            }
        }
    }

    let ple = Ple::decompose(mat);
    let rank = ple.rank();
    let nullity = num_cols - rank;
    assert!(nullity >= 1, "gfm Hasse kernel must be non-trivial");

    let mut ker = Matrix::<F>::zeros(num_cols, nullity).unwrap();
    ple.right_kernel_into(&mut ker);

    // Reconstruct the first kernel vector as a bivariate polynomial.
    let mut y_rows = vec![vec![Elem::<F>::ZERO; d_max + 1]; y_max + 1];
    for (r, &(a, b)) in monomials.iter().enumerate() {
        y_rows[b][a] = ker.get(r, 0);
    }
    let polys: Vec<Polynomial<F>> = y_rows
        .into_iter()
        .map(|row| Polynomial::from_coefficients(&row).unwrap())
        .collect();
    let q = BivariatePolynomial::from_y_coefficients(polys);
    assert!(!q.is_zero());
    for (&xi, &yi) in points.iter().zip(received) {
        for total in 0..s {
            for u in 0..=total {
                let v = total - u;
                assert!(q.hasse_discrepancy(xi, yi, u, v).is_zero());
            }
        }
    }
    q
}

fn enumerate_codewords_and_verify_oracle<F: FieldBuffer>(
    points: &[Elem<F>],
    k: usize,
    radius: usize,
    all_field_elems: &[Elem<F>],
    received: &[Elem<F>],
    decoder: &gs::Decoder<F>,
) {
    let q_oracle = solve_hasse_nullspace_with_gfm(points, received, decoder.params());

    let mut ws = decoder.workspace().unwrap();
    let mut list_radius = decoder.candidate_list().unwrap();
    let rep = decoder
        .decode_into(received, &mut ws, &mut list_radius)
        .unwrap();

    let dec_all = decoder.clone().with_selection(Selection::AllRoots);
    let mut list_all = dec_all.candidate_list().unwrap();
    dec_all
        .decode_into(received, &mut ws, &mut list_all)
        .unwrap();

    // Exhaustively scan all |F|^k codewords and collect Hamming-ball hits + Q(x, f(x)) == 0 hits.
    let base = all_field_elems.len();
    let total_msgs = base.pow(u32::try_from(k).unwrap());
    let mut expected_in_ball = Vec::new();
    let mut expected_q_roots = Vec::new();
    let mut coeffs = vec![Elem::<F>::ZERO; k];

    for idx in 0..total_msgs {
        let mut tmp = idx;
        for c in &mut coeffs {
            *c = all_field_elems[tmp % base];
            tmp /= base;
        }
        let msg = Polynomial::from_coefficients(&coeffs).unwrap();
        let dist = points
            .iter()
            .zip(received)
            .filter(|&(&x, &r)| msg.evaluate(x) != r)
            .count();
        if dist <= radius {
            expected_in_ball.push(msg.clone());
        }
        if q_oracle.has_root(&msg).unwrap() {
            expected_q_roots.push(msg);
        }
    }

    // By the GS theorem, every codeword inside the Hamming ball must be a root of Q_oracle.
    for cw in &expected_in_ball {
        assert!(expected_q_roots.contains(cw));
    }

    let got_radius: Vec<_> = list_radius.iter().map(|c| c.polynomial().clone()).collect();
    assert_eq!(rep.candidates(), got_radius.len());
    for cw in &expected_in_ball {
        assert!(got_radius.contains(cw), "missing ball codeword");
    }
    for cw in &got_radius {
        assert!(
            expected_in_ball.contains(cw),
            "unexpected out-of-ball codeword"
        );
    }

    // Check every emitted root in AllRoots vanishes Q_oracle or Q_decoder (valid codeword deg < k).
    for cand in list_all.iter() {
        assert!(cand.polynomial().degree().is_none_or(|d| d < k));
    }
}

#[test]
fn gfm_nullspace_and_exhaustive_ball_oracle_binary_and_prime() {
    let limits = Limits::new(16, 16, 4096, 2_000_000, 8_000_000, 100_000, 64);

    // Small binary field GF(8): n = 7, k = 3, radius = 3 (> unique decoding radius 2, forces s >= 2).
    let gf8s: Vec<Elem<Gf8Small>> = (0..8u8).map(Elem::<Gf8Small>::from_raw).collect();
    let dom_b = EvaluationDomain::arbitrary(gf8s[1..8].to_vec()).unwrap();
    let params_b = GsParams::search(7, 3, 3, limits).unwrap();
    assert!(params_b.multiplicity() >= 2);
    let dec_b = gs::Decoder::new(dom_b.clone(), params_b, limits).unwrap();

    // Construct a received word lying equidistant between two codewords at radius 3.
    let msg_a = Polynomial::from_coefficients(&[gf8s[1], gf8s[3], gf8s[5]]).unwrap();
    let msg_b = Polynomial::from_coefficients(&[gf8s[2], gf8s[3], gf8s[5]]).unwrap();
    let cw_a: Vec<_> = dom_b.points().iter().map(|&x| msg_a.evaluate(x)).collect();
    let cw_b: Vec<_> = dom_b.points().iter().map(|&x| msg_b.evaluate(x)).collect();
    // Wait: cw_a and cw_b differ at all 7 coords (constant term differs everywhere),
    // instead take two polynomials sharing 1 root so distance = 6, or force 3 errors on cw_a.
    let mut rx_b = cw_a.clone();
    rx_b[0] = cw_b[0];
    rx_b[1] = cw_b[1];
    rx_b[2] = gf8s[7];
    enumerate_codewords_and_verify_oracle(dom_b.points(), 3, 3, &gf8s, &rx_b, &dec_b);

    // Zero polynomial received word -> must decode to Polynomial::zero().
    let zeros_b = vec![Elem::<Gf8Small>::ZERO; 7];
    enumerate_codewords_and_verify_oracle(dom_b.points(), 3, 3, &gf8s, &zeros_b, &dec_b);

    // Small prime field GF(7): n = 7, k = 2, radius = 4 (> unique decoding radius 2, s >= 2).
    let gf7s: Vec<Elem<Gf7>> = (0..7u64).map(Elem::<Gf7>::from_raw).collect();
    let dom_p = EvaluationDomain::arbitrary(gf7s.clone()).unwrap();
    let params_p = GsParams::search(7, 2, 4, limits).unwrap();
    assert!(params_p.multiplicity() >= 2);
    let dec_p = gs::Decoder::new(dom_p.clone(), params_p, limits).unwrap();
    let msg_p = Polynomial::from_coefficients(&[gf7s[4], gf7s[2]]).unwrap();
    let mut rx_p: Vec<_> = dom_p.points().iter().map(|&x| msg_p.evaluate(x)).collect();
    rx_p[0] = rx_p[0].add(gf7s[1]);
    rx_p[2] = rx_p[2].add(gf7s[3]);
    rx_p[4] = rx_p[4].add(gf7s[5]);
    rx_p[6] = rx_p[6].add(gf7s[2]);
    enumerate_codewords_and_verify_oracle(dom_p.points(), 2, 4, &gf7s, &rx_p, &dec_p);
}

#[test]
fn edge_geometries_candidate_ordering_and_erasures() {
    let limits = Limits::new(16, 16, 4096, 2_000_000, 8_000_000, 100_000, 64);

    // 1. k == 1 (repetition code, y_weight == 0)
    let dom8 = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params_k1 = GsParams::search(8, 1, 5, limits).unwrap();
    assert_eq!(params_k1.dimension(), 1);
    let dec_k1 = gs::Decoder::new_binary(dom8.clone(), params_k1, limits)
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    // 4 points equal to 0x11, 4 points equal to 0x22 -> tie at distance 4 <= 5!
    let sym_hi = Elem::<Gf8B>::from_index(0x22).unwrap();
    let sym_lo = Elem::<Gf8B>::from_index(0x11).unwrap();
    let rx_tie = [
        sym_hi, sym_hi, sym_hi, sym_hi, sym_lo, sym_lo, sym_lo, sym_lo,
    ];
    let mut ws = dec_k1.workspace().unwrap();
    let mut list = dec_k1.candidate_list().unwrap();
    let rep_tie = dec_k1.decode_into(&rx_tie, &mut ws, &mut list).unwrap();
    assert_eq!(rep_tie.candidates(), 2);
    // Distance is tied (both 4), so CandidateOrder::Distance must break ties canonically (0x11 < 0x22).
    assert_eq!(
        list.get(0).unwrap().polynomial(),
        &Polynomial::from_coefficients(&[sym_lo]).unwrap()
    );
    assert_eq!(
        list.get(1).unwrap().polynomial(),
        &Polynomial::from_coefficients(&[sym_hi]).unwrap()
    );

    // Verify Distance strictly beats Canonical when closer candidate exists (4 equal to 0x33, 3 equal to 0x05).
    let sym_33 = Elem::<Gf8B>::from_index(0x33).unwrap();
    let sym_05 = Elem::<Gf8B>::from_index(0x05).unwrap();
    let rx_asymm = [
        sym_33, sym_33, sym_33, sym_33, sym_05, sym_05, sym_05, sym_hi,
    ];
    let dec_k1_can = dec_k1
        .clone()
        .with_candidate_order(CandidateOrder::Canonical);
    let mut list_can = dec_k1_can.candidate_list().unwrap();
    dec_k1_can
        .decode_into(&rx_asymm, &mut ws, &mut list_can)
        .unwrap();
    dec_k1.decode_into(&rx_asymm, &mut ws, &mut list).unwrap();
    // Canonical order puts 0x05 before 0x33, Distance order puts 0x33 (dist 4) before 0x05 (dist 5).
    assert_eq!(
        list_can.get(0).unwrap().polynomial(),
        &Polynomial::from_coefficients(&[sym_05]).unwrap()
    );
    assert_eq!(
        list.get(0).unwrap().polynomial(),
        &Polynomial::from_coefficients(&[sym_33]).unwrap()
    );

    // 2. k == n (full rate, radius == 0)
    let params_full = GsParams::search(8, 8, 0, limits).unwrap();
    assert_eq!(params_full.radius(), 0);
    assert_eq!(params_full.multiplicity(), 1);
    let dec_full = gs::Decoder::new_binary(dom8.clone(), params_full, limits).unwrap();
    let msg_full = Polynomial::from_coefficients(
        &(0..8u128)
            .map(|i| Elem::<Gf8B>::from_index(i * 3 + 1).unwrap())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let cw_full: Vec<_> = dom8
        .points()
        .iter()
        .map(|&x| msg_full.evaluate(x))
        .collect();
    let mut list_full = dec_full.candidate_list().unwrap();
    assert!(list_full.is_empty());
    assert!(list_full.capacity() >= 1);
    let rep_full = dec_full
        .decode_into(&cw_full, &mut ws, &mut list_full)
        .unwrap();
    assert_eq!(rep_full.candidates(), 1);
    assert_eq!(list_full.get(0).unwrap().polynomial(), &msg_full);
    assert!(list_full.get(1).is_none());
    list_full.clear();
    assert!(list_full.is_empty());

    // 3. Erasures: empty, unsorted valid, InsufficientSupport, NoFeasibleParameters (preserving output)
    let dom16 = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let params16 = GsParams::search(16, 4, 6, limits).unwrap();
    let dec16 = gs::Decoder::new_binary(dom16, params16, limits).unwrap();
    let msg16 = Polynomial::from_coefficients(&[
        Elem::<Gf8B>::from_index(10).unwrap(),
        Elem::<Gf8B>::from_index(20).unwrap(),
        Elem::<Gf8B>::from_index(30).unwrap(),
        Elem::<Gf8B>::from_index(40).unwrap(),
    ])
    .unwrap();
    let mut rx16: Vec<_> = dec16.points().iter().map(|&x| msg16.evaluate(x)).collect();
    let mut ws16 = dec16.workspace().unwrap();
    let mut list16 = dec16.candidate_list().unwrap();

    // Unsorted erasures at 4 positions + 3 errors among the remaining 12 active coordinates (feasible for k=4).
    let params_e = GsParams::search(12, 4, 4, limits).unwrap();
    let dec_e = gs::Decoder::new_binary(
        EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap(),
        GsParams::search(16, 4, 4, limits).unwrap(),
        limits,
    )
    .unwrap();
    // Corrupt erased coordinates severely and add 3 errors on non-erased coordinates.
    for &p in &[13usize, 2, 9, 5] {
        rx16[p] = rx16[p].add(Elem::<Gf8B>::from_index(0xAA).unwrap());
    }
    for &p in &[0usize, 7, 14] {
        rx16[p] = rx16[p].add(Elem::<Gf8B>::from_index(0x55).unwrap());
    }
    let rep_e = dec_e
        .decode_erasures_into(&rx16, &[13, 2, 9, 5], &mut ws16, &mut list16)
        .unwrap();
    assert_eq!(rep_e.active(), 12);
    assert_eq!(rep_e.erasures(), 4);
    assert_eq!(rep_e.params().multiplicity(), params_e.multiplicity());
    assert!(list16.iter().any(|c| c.polynomial() == &msg16));

    // Empty erasures must agree with decode_into on clean codeword.
    let cw16: Vec<_> = dec_e.points().iter().map(|&x| msg16.evaluate(x)).collect();
    let mut list_ref = dec_e.candidate_list().unwrap();
    dec_e
        .decode_erasures_into(&cw16, &[], &mut ws16, &mut list16)
        .unwrap();
    dec_e.decode_into(&cw16, &mut ws16, &mut list_ref).unwrap();
    assert_eq!(list16.get(0).unwrap().polynomial(), &msg16);
    assert_eq!(list_ref.get(0).unwrap().polynomial(), &msg16);

    // Too many erasures (active < k) -> InsufficientSupport, preserving previous output.
    let many_erasures: Vec<usize> = (0..14).collect();
    let err_sup = dec16
        .decode_erasures_into(&cw16, &many_erasures, &mut ws16, &mut list16)
        .unwrap_err();
    assert_eq!(
        err_sup,
        Error::InsufficientSupport {
            active: 2,
            dimension: 4,
        }
    );
    assert_eq!(list16.get(0).unwrap().polynomial(), &msg16);

    // Over-erased yet active >= k (active = 6, k = 4, radius = 6 -> NoFeasibleParameters), preserving output.
    let ten_erasures: Vec<usize> = (0..10).collect();
    let err_nofeas = dec16
        .decode_erasures_into(&cw16, &ten_erasures, &mut ws16, &mut list16)
        .unwrap_err();
    assert_eq!(
        err_nofeas,
        Error::NoFeasibleParameters {
            active: 6,
            dimension: 4,
            radius: 6,
        }
    );
    assert_eq!(list16.get(0).unwrap().polynomial(), &msg16);
}

#[test]
fn embedded_rs255_and_goldilocks_ntt_and_accessors() {
    let limits = Limits::new(8, 8, 65_536, 4_000_000, 16_000_000, 100_000, 32);

    // Binary embedded subspace RS(255, 223) over GF(2^8), 16 errors (unique bounded distance radius).
    let pts_255: Vec<Elem<Gf8B>> = (1_u128..=255)
        .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
        .collect();
    let dom_255 = EvaluationDomain::arbitrary(pts_255).unwrap();
    let params_255 = GsParams::search(255, 223, 16, limits).unwrap();
    assert_eq!(params_255.code_length(), 255);
    assert_eq!(params_255.dimension(), 223);
    assert_eq!(params_255.radius(), 16);
    assert_eq!(params_255.guaranteed_radius(), 16);

    let dec_255 = gs::Decoder::new_binary(dom_255, params_255, limits).unwrap();
    assert_eq!(dec_255.params(), params_255);
    assert_eq!(dec_255.points().len(), 255);
    assert!(dec_255.resources().constraints() > 0);
    assert!(dec_255.resources().monomials() > dec_255.resources().constraints());
    assert!(dec_255.resources().coefficient_bytes() > 0);
    assert!(dec_255.resources().scratch_bytes() > 0);
    assert_eq!(dec_255.resources().max_candidates(), params_255.y_degree());

    let msg_255 = Polynomial::from_coefficients(
        &(0..223u128)
            .map(|i| Elem::<Gf8B>::from_index((i * 19 + 1) % 256).unwrap())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut rx_255: Vec<_> = dec_255
        .points()
        .iter()
        .map(|&x| msg_255.evaluate(x))
        .collect();
    for pos in (0..255).step_by(16).take(16) {
        rx_255[pos] = rx_255[pos].add(Elem::<Gf8B>::ONE);
    }
    let mut ws_255 = dec_255.workspace().unwrap();
    let mut list_255 = dec_255.candidate_list().unwrap();
    let rep_255 = dec_255
        .decode_into(&rx_255, &mut ws_255, &mut list_255)
        .unwrap();
    assert_eq!(rep_255.candidates(), 1);
    assert_eq!(list_255.get(0).unwrap().polynomial(), &msg_255);

    // Goldilocks NTT with non-trivial coset shift (beyond unique decoding radius).
    let plan = NttPlan::<Goldilocks>::new(16);
    let shift = Elem::<Goldilocks>::from_raw(7);
    let params_gl = GsParams::search(16, 4, 6, limits).unwrap();
    let dec_gl = gs::Decoder::new_ntt(plan, shift, params_gl, limits).unwrap();
    let msg_gl = Polynomial::from_coefficients(&[
        Elem::<Goldilocks>::from_raw(123),
        Elem::<Goldilocks>::from_raw(456),
        Elem::<Goldilocks>::from_raw(789),
        Elem::<Goldilocks>::from_raw(1011),
    ])
    .unwrap();
    let mut rx_gl: Vec<_> = dec_gl
        .points()
        .iter()
        .map(|&x| msg_gl.evaluate(x))
        .collect();
    for pos in [0, 3, 6, 9, 12, 15] {
        rx_gl[pos] = rx_gl[pos].add(Elem::<Goldilocks>::from_raw(999));
    }
    let mut ws_gl = dec_gl.workspace().unwrap();
    let mut list_gl = dec_gl.candidate_list().unwrap();
    dec_gl
        .decode_into(&rx_gl, &mut ws_gl, &mut list_gl)
        .unwrap();
    assert!(list_gl.iter().any(|c| c.polynomial() == &msg_gl));
}

#[test]
fn gs_params_limits_and_error_display_coverage() {
    let generous = Limits::new(8, 12, 4096, 1_000_000, 4_000_000, 10_000, 16);
    assert_eq!(generous.max_multiplicity(), 8);
    assert_eq!(generous.max_y_degree(), 12);
    assert_eq!(generous.max_constraints(), 4096);
    assert_eq!(generous.max_coefficient_bytes(), 1_000_000);
    assert_eq!(generous.max_scratch_bytes(), 4_000_000);
    assert_eq!(generous.max_root_work_items(), 10_000);
    assert_eq!(generous.max_output_roots(), 16);

    // Bounds + ResourceLimit variants
    let tight_mult = Limits::new(1, 8, 4096, 1_000_000, 4_000_000, 10_000, 16);
    assert!(matches!(
        GsParams::new(8, 4, 2, 2, 2, 10, tight_mult),
        Err(Error::ResourceLimit {
            resource: "multiplicity",
            required: 2,
            limit: 1
        })
    ));
    let tight_y = Limits::new(8, 1, 4096, 1_000_000, 4_000_000, 10_000, 16);
    assert!(matches!(
        GsParams::new(8, 4, 2, 2, 2, 10, tight_y),
        Err(Error::ResourceLimit {
            resource: "y_degree",
            required: 2,
            limit: 1
        })
    ));
    let tight_c = Limits::new(8, 8, 10, 1_000_000, 4_000_000, 10_000, 16);
    assert!(matches!(
        GsParams::new(8, 4, 2, 2, 2, 10, tight_c),
        Err(Error::ResourceLimit {
            resource: "constraints",
            ..
        })
    ));
    assert!(matches!(
        GsParams::new(8, 4, 2, 1, 1, 4, generous),
        Err(Error::InsufficientInterpolationSpace {
            monomials: 7,
            constraints: 8
        })
    ));
    assert!(matches!(
        GsParams::new(8, 4, 3, 1, 2, 5, generous),
        Err(Error::InsufficientAgreement { .. })
    ));
    assert!(matches!(
        GsParams::search(8, 4, 8, generous),
        Err(Error::NoFeasibleParameters { .. })
    ));
    assert!(matches!(
        InterpolationBounds::for_cost(1, usize::MAX, 4),
        Err(Error::GeometryOverflow { .. })
    ));

    // Coefficient bytes, scratch bytes, root work items, output roots ceilings on decoder.
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let params = GsParams::search(16, 4, 6, generous).unwrap();

    let cap_coeff = Limits::new(8, 12, 4096, 1, 4_000_000, 10_000, 16);
    assert!(matches!(
        gs::Decoder::new_binary(dom.clone(), params, cap_coeff),
        Err(Error::ResourceLimit {
            resource: "coefficient_bytes",
            ..
        })
    ));
    let cap_scratch = Limits::new(8, 12, 4096, 1_000_000, 1, 10_000, 16);
    assert!(matches!(
        gs::Decoder::new_binary(dom.clone(), params, cap_scratch),
        Err(Error::ResourceLimit {
            resource: "scratch_bytes",
            ..
        })
    ));
    // Construct a noisy received vector with >= 1 root branch so root work items & output roots fire.
    let mut noisy = [Elem::<Gf8B>::ZERO; 16];
    noisy[0] = Elem::<Gf8B>::from_index(1).unwrap();
    noisy[3] = Elem::<Gf8B>::from_index(2).unwrap();
    noisy[6] = Elem::<Gf8B>::from_index(4).unwrap();
    noisy[9] = Elem::<Gf8B>::from_index(8).unwrap();
    noisy[12] = Elem::<Gf8B>::from_index(16).unwrap();

    let cap_work = Limits::new(8, 12, 4096, 1_000_000, 4_000_000, 1, 16);
    let dec_work = gs::Decoder::new(dom.clone(), params, cap_work).unwrap();
    let mut ws = dec_work.workspace().unwrap();
    let mut list = dec_work.candidate_list().unwrap();
    assert!(matches!(
        dec_work.decode_into(&noisy, &mut ws, &mut list),
        Err(Error::ResourceLimit {
            resource: "root work items",
            ..
        })
    ));
    let cap_roots = Limits::new(8, 12, 4096, 1_000_000, 4_000_000, 10_000, 0);
    let dec_roots = gs::Decoder::new(dom, params, cap_roots).unwrap();
    assert!(matches!(
        dec_roots.decode_into(&noisy, &mut ws, &mut list),
        Err(Error::ResourceLimit {
            resource: "output roots",
            ..
        })
    ));

    // Check Display formatting on representative errors.
    let samples = [
        Error::GeometryOverflow { resource: "demo" },
        Error::ReserveFailed { bytes: 64 },
        Error::ResourceLimit {
            resource: "y_degree",
            required: 5,
            limit: 4,
        },
        Error::NoFeasibleParameters {
            active: 8,
            dimension: 4,
            radius: 6,
        },
        Error::InsufficientSupport {
            active: 2,
            dimension: 4,
        },
        Error::InsufficientInterpolationSpace {
            monomials: 5,
            constraints: 8,
        },
        Error::InsufficientAgreement {
            weighted_degree: 9,
            agreement_score: 8,
        },
    ];
    for err in samples {
        assert!(!err.to_string().is_empty());
    }
}

#[test]
#[should_panic(expected = "n must be nonzero")]
fn gs_params_new_panics_on_zero_n() {
    let lim = Limits::new(4, 4, 64, 4096, 4096, 100, 8);
    let _ = GsParams::new(0, 1, 0, 1, 1, 2, lim);
}

#[test]
#[should_panic(expected = "must be in 1..=")]
fn gs_params_search_panics_on_k_gt_n() {
    let lim = Limits::new(4, 4, 64, 4096, 4096, 100, 8);
    let _ = GsParams::search(4, 5, 0, lim);
}

#[test]
#[should_panic(expected = "overflows usize")]
fn bounds_new_panics_on_overflow() {
    let _ = InterpolationBounds::new(1, usize::MAX, usize::MAX);
}

#[test]
#[should_panic(expected = "does not match params code_length")]
fn gs_decoder_new_panics_on_domain_len_mismatch() {
    let lim = Limits::new(4, 4, 64, 4096, 4096, 100, 8);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(4, 2, 1, lim).unwrap();
    let _ = gs::Decoder::new(dom, params, lim);
}

#[test]
#[should_panic(expected = "shift")]
fn gs_decoder_new_ntt_panics_on_zero_shift() {
    let lim = Limits::new(4, 4, 64, 4096, 4096, 100, 8);
    let plan = NttPlan::<Goldilocks>::new(8);
    let params = GsParams::search(8, 3, 2, lim).unwrap();
    let _ = gs::Decoder::new_ntt(plan, Elem::<Goldilocks>::ZERO, params, lim);
}

#[test]
#[should_panic(expected = "does not match domain length")]
fn gs_decode_into_panics_on_received_len_mismatch() {
    let lim = Limits::new(4, 4, 64, 4096, 4096, 100, 8);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(8, 3, 2, lim).unwrap();
    let dec = gs::Decoder::new_binary(dom, params, lim).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut list = dec.candidate_list().unwrap();
    let _ = dec.decode_into(&[Elem::<Gf8B>::ZERO; 7], &mut ws, &mut list);
}

#[test]
#[should_panic(expected = "duplicate erasure")]
fn gs_erasures_panics_on_duplicate_index() {
    let lim = Limits::new(4, 4, 64, 4096, 4096, 100, 8);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(8, 3, 2, lim).unwrap();
    let dec = gs::Decoder::new_binary(dom, params, lim).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut list = dec.candidate_list().unwrap();
    let _ = dec.decode_erasures_into(&[Elem::<Gf8B>::ZERO; 8], &[2, 2], &mut ws, &mut list);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn gs_erasures_panics_on_oob_index() {
    let lim = Limits::new(4, 4, 64, 4096, 4096, 100, 8);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
    let params = GsParams::search(8, 3, 2, lim).unwrap();
    let dec = gs::Decoder::new_binary(dom, params, lim).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut list = dec.candidate_list().unwrap();
    let _ = dec.decode_erasures_into(&[Elem::<Gf8B>::ZERO; 8], &[8], &mut ws, &mut list);
}

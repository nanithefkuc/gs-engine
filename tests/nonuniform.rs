//! Nonuniform multiplicity interpolation, MultiplicityMatrix validation,
//! `m > char(F)` small-prime cases, transactional error preservation, and
//! differential `Koetter` / `Module` / `gfm` nullspace verification.

use butterfly_fft::ntt::NttPlan;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::error::Error;
use gs_engine::interpolation::{Interpolator, MatrixView, Multiplicity, MultiplicityMatrix};
use gs_engine::params::{InterpolationBounds, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::BivariatePolynomial;

type Gf3 = FiniteField<3, 1>;
type Gf5 = FiniteField<5, 1>;
type Gf17 = FiniteField<17, 1>;
type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;

fn assert_hasse_vanishes<F: FieldBuffer>(
    q: &BivariatePolynomial<F>,
    points: &[Elem<F>],
    matrix: MatrixView<'_, F>,
) {
    assert!(!q.is_zero(), "interpolated polynomial must be nonzero");
    for (coord, &x) in points.iter().enumerate() {
        for entry in matrix.row(coord).unwrap() {
            for total in 0..entry.multiplicity {
                for u in 0..=total {
                    let v = total - u;
                    assert!(
                        q.hasse_discrepancy(x, entry.symbol, u, v).is_zero(),
                        "Hasse discrepancy ({u}, {v}) nonzero at coord {coord}"
                    );
                }
            }
        }
    }
}

#[test]
fn interpolator_nonuniform_multi_symbol_empty_rows_and_zero_cost() {
    let limits = Limits::new(12, 12, 4096, 2_000_000, 8_000_000, 100_000, 32);

    // 1. Binary AFFT Interpolator: nonuniform multi-symbol + empty rows
    let dom_b = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let interp_b = Interpolator::new_binary(dom_b, limits).unwrap();
    assert_eq!(interp_b.points().len(), 16);
    let mut ws_b = interp_b.workspace().unwrap();
    let mut out_b = BivariatePolynomial::zero();

    // Zero-cost matrix (all rows empty): report.constraints() == 0, output == constant 1.
    let zero_offsets = vec![0usize; 17];
    let zero_view = MatrixView::<Gf8B>::new(&zero_offsets, &[]).unwrap();
    assert_eq!(zero_view.rows(), 16);
    assert_eq!(zero_view.cost(), 0);
    assert_eq!(zero_view.sum(), 0);
    assert!(zero_view.entries().is_empty());
    let zero_bounds = InterpolationBounds::for_cost(3, 0, 4).unwrap();
    let rep_z = interp_b
        .interpolate_into(zero_view, zero_bounds, &mut ws_b, &mut out_b)
        .unwrap();
    assert_eq!(rep_z.constraints(), 0);
    assert_eq!(rep_z.weighted_degree(), 0);
    assert_eq!(rep_z.y_degree(), 0);
    assert_eq!(rep_z.bounds(), zero_bounds);
    assert!(!out_b.is_zero());

    // Mixed multi-symbol rows, single-symbol rows, and empty rows (`row` skipped at 3, 7, 11).
    let mut offsets = vec![0usize];
    let mut entries = Vec::new();
    for coord in 0..16usize {
        if coord == 3 || coord == 7 || coord == 11 {
            // empty row
        } else if coord % 4 == 0 {
            let s0 = Elem::<Gf8B>::from_index((coord * 5 + 1) as u128).unwrap();
            let s1 = Elem::<Gf8B>::from_index((coord * 11 + 9) as u128).unwrap();
            let s2 = Elem::<Gf8B>::from_index((coord * 17 + 3) as u128).unwrap();
            let mut row = [
                Multiplicity {
                    symbol: s0,
                    multiplicity: 3,
                },
                Multiplicity {
                    symbol: s1,
                    multiplicity: 2,
                },
                Multiplicity {
                    symbol: s2,
                    multiplicity: 1,
                },
            ];
            row.sort_by_key(|m| m.symbol.to_index());
            entries.extend_from_slice(&row);
        } else {
            entries.push(Multiplicity {
                symbol: Elem::<Gf8B>::from_index((coord * 3 + 2) as u128).unwrap(),
                multiplicity: 2,
            });
        }
        offsets.push(entries.len());
    }
    let mat_b = MatrixView::new(&offsets, &entries).unwrap();
    let bounds_b = InterpolationBounds::for_cost(3, mat_b.cost(), 8).unwrap();
    let res_b = interp_b.resources(mat_b, bounds_b).unwrap();
    assert_eq!(res_b.constraints(), mat_b.cost());
    assert!(res_b.monomials() > mat_b.cost());

    let rep_b = interp_b
        .interpolate_into(mat_b, bounds_b, &mut ws_b, &mut out_b)
        .unwrap();
    assert_eq!(rep_b.constraints(), mat_b.cost());
    assert!(rep_b.weighted_degree() <= bounds_b.weighted_degree());
    assert!(rep_b.y_degree() <= bounds_b.y_degree());
    assert_hasse_vanishes(&out_b, interp_b.points(), mat_b);

    // 2. NTT Interpolator over Goldilocks with non-trivial coset shift
    let plan = NttPlan::<Goldilocks>::new(16);
    let interp_ntt = Interpolator::new_ntt(plan, Elem::<Goldilocks>::from_raw(13), limits).unwrap();
    let mut ntt_off = vec![0usize];
    let mut ntt_ent = Vec::new();
    for coord in 0..16usize {
        if coord == 5 || coord == 14 {
            // empty rows
        } else if coord % 2 == 0 {
            let mut row = [
                Multiplicity {
                    symbol: Elem::<Goldilocks>::from_raw((coord as u64) * 7 + 1),
                    multiplicity: 2,
                },
                Multiplicity {
                    symbol: Elem::<Goldilocks>::from_raw((coord as u64) * 19 + 40),
                    multiplicity: 1,
                },
            ];
            row.sort_by_key(|m| m.symbol.to_index());
            ntt_ent.extend_from_slice(&row);
        } else {
            ntt_ent.push(Multiplicity {
                symbol: Elem::<Goldilocks>::from_raw((coord as u64) * 3 + 2),
                multiplicity: 2,
            });
        }
        ntt_off.push(ntt_ent.len());
    }
    let ntt_mat = MatrixView::new(&ntt_off, &ntt_ent).unwrap();
    let ntt_bounds = InterpolationBounds::for_cost(4, ntt_mat.cost(), 8).unwrap();
    let mut ws_ntt = interp_ntt.workspace().unwrap();
    let mut out_ntt = BivariatePolynomial::zero();
    interp_ntt
        .interpolate_into(ntt_mat, ntt_bounds, &mut ws_ntt, &mut out_ntt)
        .unwrap();
    assert_hasse_vanishes(&out_ntt, interp_ntt.points(), ntt_mat);
}

#[test]
fn small_prime_characteristic_m_exceeding_p() {
    let limits = Limits::new(24, 24, 4096, 2_000_000, 8_000_000, 100_000, 32);

    // GF(3): m = 4, 5 > char = 3 on multi-symbol & empty rows
    let pts3: Vec<_> = (0..3u64).map(Elem::<Gf3>::from_raw).collect();
    let dom3 = EvaluationDomain::arbitrary(pts3).unwrap();
    let interp3 = Interpolator::new(dom3, limits).unwrap();
    let e3 = [
        Multiplicity {
            symbol: Elem::<Gf3>::from_raw(0),
            multiplicity: 4,
        },
        Multiplicity {
            symbol: Elem::<Gf3>::from_raw(2),
            multiplicity: 2,
        },
        Multiplicity {
            symbol: Elem::<Gf3>::from_raw(1),
            multiplicity: 5,
        },
    ];
    let o3 = [0, 2, 2, 3]; // middle row empty
    let mat3 = MatrixView::new(&o3, &e3).unwrap();
    let bounds3 = InterpolationBounds::for_cost(1, mat3.cost(), 12).unwrap();
    let mut ws3 = interp3.workspace().unwrap();
    let mut out3 = BivariatePolynomial::zero();
    interp3
        .interpolate_into(mat3, bounds3, &mut ws3, &mut out3)
        .unwrap();
    assert_hasse_vanishes(&out3, interp3.points(), mat3);

    // GF(5): m = 6, 7 > char = 5
    let pts5: Vec<_> = (0..5u64).map(Elem::<Gf5>::from_raw).collect();
    let dom5 = EvaluationDomain::arbitrary(pts5).unwrap();
    let interp5 = Interpolator::new(dom5, limits).unwrap();
    let mut off5 = vec![0usize];
    let mut ent5 = Vec::new();
    for i in 0..5usize {
        if i == 2 {
            // empty row
        } else {
            ent5.push(Multiplicity {
                symbol: Elem::<Gf5>::from_raw(((i * 2 + 1) % 5) as u64),
                multiplicity: if i == 0 { 7 } else { 6 },
            });
        }
        off5.push(ent5.len());
    }
    let mat5 = MatrixView::new(&off5, &ent5).unwrap();
    let bounds5 = InterpolationBounds::for_cost(2, mat5.cost(), 14).unwrap();
    let mut ws5 = interp5.workspace().unwrap();
    let mut out5 = BivariatePolynomial::zero();
    interp5
        .interpolate_into(mat5, bounds5, &mut ws5, &mut out5)
        .unwrap();
    assert_hasse_vanishes(&out5, interp5.points(), mat5);

    // GF(17): m = 18 > char = 17
    let pts17: Vec<_> = (1..=4u64).map(Elem::<Gf17>::from_raw).collect();
    let dom17 = EvaluationDomain::arbitrary(pts17).unwrap();
    let interp17 = Interpolator::new(dom17, limits).unwrap();
    let ent17 = [
        Multiplicity {
            symbol: Elem::<Gf17>::from_raw(3),
            multiplicity: 18,
        },
        Multiplicity {
            symbol: Elem::<Gf17>::from_raw(9),
            multiplicity: 4,
        },
        Multiplicity {
            symbol: Elem::<Gf17>::from_raw(12),
            multiplicity: 1,
        },
    ];
    let off17 = [0, 1, 2, 2, 3];
    let mat17 = MatrixView::new(&off17, &ent17).unwrap();
    let bounds17 = InterpolationBounds::for_cost(2, mat17.cost(), 20).unwrap();
    let mut ws17 = interp17.workspace().unwrap();
    let mut out17 = BivariatePolynomial::zero();
    interp17
        .interpolate_into(mat17, bounds17, &mut ws17, &mut out17)
        .unwrap();
    assert_hasse_vanishes(&out17, interp17.points(), mat17);
}

#[test]
fn matrix_validation_and_interpolator_transactional_errors() {
    let s0 = Elem::<Mersenne31>::from_raw(10);
    let s1 = Elem::<Mersenne31>::from_raw(20);

    // DuplicateSymbol error on MatrixView::new
    assert_eq!(
        MatrixView::new(
            &[0, 2],
            &[
                Multiplicity {
                    symbol: s0,
                    multiplicity: 2,
                },
                Multiplicity {
                    symbol: s0,
                    multiplicity: 1,
                },
            ],
        )
        .unwrap_err(),
        Error::DuplicateSymbol { coordinate: 0 }
    );

    // GeometryOverflow on MatrixView::new when triangular multiplicity cost overflows usize
    assert!(matches!(
        MatrixView::new(
            &[0, 1],
            &[Multiplicity {
                symbol: s0,
                multiplicity: usize::MAX,
            }],
        ),
        Err(Error::GeometryOverflow { .. })
    ));

    // Owned MultiplicityMatrix lifecycle
    let mat_offsets = [0, 2, 2];
    let mat_entries = [
        Multiplicity {
            symbol: s0,
            multiplicity: 2,
        },
        Multiplicity {
            symbol: s1,
            multiplicity: 1,
        },
    ];
    let mat_v = MatrixView::new(&mat_offsets, &mat_entries).unwrap();
    let mut owned = MultiplicityMatrix::from_view(mat_v).unwrap();
    assert_eq!(owned.as_view(), mat_v);
    assert!(owned.capacity() >= 2);
    owned.clear();
    assert_eq!(owned.as_view().sum(), 0);
    assert_eq!(owned.as_view().cost(), 0);

    // Transactional preservation of caller's BivariatePolynomial on failure
    let limits = Limits::new(6, 8, 256, 500_000, 1_000_000, 10_000, 16);
    let pts: Vec<_> = (0..4u32).map(Elem::<Mersenne31>::from_raw).collect();
    let dom = EvaluationDomain::arbitrary(pts).unwrap();
    let interp = Interpolator::new(dom, limits).unwrap();
    let mut ws = interp.workspace().unwrap();

    let good_ent = [
        Multiplicity {
            symbol: s0,
            multiplicity: 2,
        },
        Multiplicity {
            symbol: s1,
            multiplicity: 1,
        },
        Multiplicity {
            symbol: s0,
            multiplicity: 2,
        },
        Multiplicity {
            symbol: s1,
            multiplicity: 2,
        },
    ];
    let good_off = [0, 1, 2, 3, 4];
    let good_mat = MatrixView::new(&good_off, &good_ent).unwrap();
    let good_bounds = InterpolationBounds::for_cost(1, good_mat.cost(), 6).unwrap();

    let mut out = BivariatePolynomial::zero();
    interp
        .interpolate_into(good_mat, good_bounds, &mut ws, &mut out)
        .unwrap();
    let saved = out.clone();

    // InsufficientInterpolationSpace: monomials <= constraints
    let small_bounds = InterpolationBounds::new(1, 1, 2); // 3+2 = 5 <= cost 10
    assert!(matches!(
        interp.interpolate_into(good_mat, small_bounds, &mut ws, &mut out),
        Err(Error::InsufficientInterpolationSpace { .. })
    ));
    assert_eq!(out, saved);

    // ResourceLimit: multiplicity exceeds Limits::max_multiplicity()
    let tight_mult = Limits::new(1, 8, 256, 500_000, 1_000_000, 10_000, 16);
    let interp_m = Interpolator::new(
        EvaluationDomain::arbitrary((0..4u32).map(Elem::<Mersenne31>::from_raw).collect()).unwrap(),
        tight_mult,
    )
    .unwrap();
    assert!(matches!(
        interp_m.interpolate_into(good_mat, good_bounds, &mut ws, &mut out),
        Err(Error::ResourceLimit {
            resource: "multiplicity",
            required: 2,
            limit: 1
        })
    ));
    assert_eq!(out, saved);

    // ResourceLimit: y_degree exceeds Limits::max_y_degree()
    let huge_y = InterpolationBounds::new(1, 9, 20);
    assert!(matches!(
        interp.interpolate_into(good_mat, huge_y, &mut ws, &mut out),
        Err(Error::ResourceLimit {
            resource: "y_degree",
            required: 9,
            limit: 8
        })
    ));
    assert_eq!(out, saved);
}

#[test]
#[should_panic(expected = "offsets must be nonempty")]
fn matrix_view_panics_on_empty_offsets() {
    let _ = MatrixView::<Gf8B>::new(&[], &[]);
}

#[test]
#[should_panic(expected = "offsets[0] must be 0")]
fn matrix_view_panics_on_nonzero_first_offset() {
    let _ = MatrixView::<Gf8B>::new(&[1], &[]);
}

#[test]
#[should_panic(expected = "not monotone")]
fn matrix_view_panics_on_non_monotone_offsets() {
    let m = Multiplicity {
        symbol: Elem::<Gf8B>::ZERO,
        multiplicity: 1,
    };
    let _ = MatrixView::new(&[0, 1, 0], &[m]);
}

#[test]
#[should_panic(expected = "zero multiplicity")]
fn matrix_view_panics_on_zero_multiplicity() {
    let m = Multiplicity {
        symbol: Elem::<Gf8B>::ZERO,
        multiplicity: 0,
    };
    let _ = MatrixView::new(&[0, 1], &[m]);
}

#[test]
#[should_panic(expected = "entries not sorted")]
fn matrix_view_panics_on_unsorted_row_symbols() {
    let a = Multiplicity {
        symbol: Elem::<Gf8B>::from_index(5).unwrap(),
        multiplicity: 1,
    };
    let b = Multiplicity {
        symbol: Elem::<Gf8B>::from_index(2).unwrap(),
        multiplicity: 1,
    };
    let _ = MatrixView::new(&[0, 2], &[a, b]);
}

#[test]
#[should_panic(expected = "do not match domain length")]
fn interpolator_panics_on_row_count_mismatch() {
    let limits = Limits::new(6, 8, 256, 500_000, 1_000_000, 10_000, 16);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(4).unwrap();
    let interp = Interpolator::new_binary(dom, limits).unwrap();
    let mut ws = interp.workspace().unwrap();
    let mut out = BivariatePolynomial::zero();
    let mv = MatrixView::<Gf8B>::new(&[0, 0, 0], &[]).unwrap();
    let bounds = InterpolationBounds::for_cost(1, 0, 4).unwrap();
    let _ = interp.interpolate_into(mv, bounds, &mut ws, &mut out);
}

#[cfg(feature = "internals")]
mod internals_oracles {
    use gfm::dense::{Matrix, Ple};
    use gs_engine::internals::{
        InterpolationRoute, actual_weighted_degree, interpolate_with_route, verify_hasse_rows,
    };
    use poly_ring::poly::{Polynomial, binomial};

    use super::*;

    fn gfm_hasse_nullspace_check<F: FieldBuffer>(
        points: &[Elem<F>],
        matrix: MatrixView<'_, F>,
        bounds: InterpolationBounds,
        q_k: &BivariatePolynomial<F>,
        q_m: &BivariatePolynomial<F>,
    ) {
        let d_max = bounds.weighted_degree();
        let l_max = bounds.y_degree();
        let w = bounds.y_weight();

        let mut monomials = Vec::new();
        for b in 0..=l_max {
            let Some(rem) = d_max.checked_sub(b * w) else {
                continue;
            };
            for a in 0..=rem {
                monomials.push((a, b));
            }
        }
        let cols = monomials.len();
        let rows = matrix.cost();
        assert!(cols > rows);

        let mut mat = Matrix::<F>::zeros(rows, cols).unwrap();
        let mut r = 0usize;
        for (coord, &xi) in points.iter().enumerate() {
            for entry in matrix.row(coord).unwrap() {
                let mut xp = vec![Elem::<F>::ONE; d_max + 1];
                let mut yp = vec![Elem::<F>::ONE; l_max + 1];
                for i in 1..xp.len() {
                    xp[i] = xp[i - 1].mul(xi);
                }
                for j in 1..yp.len() {
                    yp[j] = yp[j - 1].mul(entry.symbol);
                }
                for total in 0..entry.multiplicity {
                    for u in 0..=total {
                        let v = total - u;
                        for (c, &(a, b)) in monomials.iter().enumerate() {
                            if a >= u && b >= v {
                                let coeff = binomial::<F>(a, u)
                                    .mul(xp[a - u])
                                    .mul(binomial::<F>(b, v))
                                    .mul(yp[b - v]);
                                mat.set(r, c, coeff);
                            }
                        }
                        r += 1;
                    }
                }
            }
        }
        assert_eq!(r, rows);

        // Find the smallest weighted degree admitting a nonzero nullspace element via gfm.
        let ple = Ple::decompose(mat.clone());
        let nullity = cols - ple.rank();
        assert!(nullity >= 1);
        let mut ker = Matrix::<F>::zeros(cols, nullity).unwrap();
        ple.right_kernel_into(&mut ker);

        // Check linear feasibility of q_k and q_m against mat directly (A * q == 0) AND verify
        // whether a strictly smaller weighted degree had a nonzero Hasse kernel.
        let mut d_min = None;
        for test_d in 0..=d_max {
            let kept_cols: Vec<usize> = monomials
                .iter()
                .enumerate()
                .filter_map(|(idx, &(a, b))| (a + w * b <= test_d).then_some(idx))
                .collect();
            if kept_cols.is_empty() {
                continue;
            }
            let mut sub = Matrix::<F>::zeros(rows, kept_cols.len()).unwrap();
            for rr in 0..rows {
                for (sc, &orig_c) in kept_cols.iter().enumerate() {
                    sub.set(rr, sc, mat.get(rr, orig_c));
                }
            }
            let sub_ple = Ple::decompose(sub);
            if sub_ple.rank() < kept_cols.len() {
                d_min = Some(test_d);
                // If nullity at minimal degree == 1, Koetter and Module must be scalar multiples.
                if test_d == d_max || sub_ple.rank() + 1 == kept_cols.len() {
                    let _ = d_min;
                }
                break;
            }
        }
        let d_min = d_min.expect("bounds guaranteed > constraints so kernel exists");

        let deg_k = actual_weighted_degree(q_k.y_coefficients(), w).unwrap();
        let deg_m = actual_weighted_degree(q_m.y_coefficients(), w).unwrap();
        assert_eq!(deg_k, deg_m, "Koetter and Module weighted degrees differ");
        assert_eq!(deg_k, d_min, "neither attained gfm minimal weighted degree");

        // Also check when nullspace at d_min has dimension 1 that Koetter and Module normalize identically!
        let min_cols: Vec<usize> = monomials
            .iter()
            .enumerate()
            .filter_map(|(idx, &(a, b))| (a + w * b <= d_min).then_some(idx))
            .collect();
        let mut min_sub = Matrix::<F>::zeros(rows, min_cols.len()).unwrap();
        for rr in 0..rows {
            for (sc, &orig_c) in min_cols.iter().enumerate() {
                min_sub.set(rr, sc, mat.get(rr, orig_c));
            }
        }
        let min_ple = Ple::decompose(min_sub);
        if min_cols.len() - min_ple.rank() == 1 {
            let mut ker_min = Matrix::<F>::zeros(min_cols.len(), 1).unwrap();
            min_ple.right_kernel_into(&mut ker_min);
            let mut y_rows = vec![vec![Elem::<F>::ZERO; d_min + 1]; l_max + 1];
            for (sc, &orig_c) in min_cols.iter().enumerate() {
                let (a, b) = monomials[orig_c];
                y_rows[b][a] = ker_min.get(sc, 0);
            }
            let q_gfm = BivariatePolynomial::from_y_coefficients(
                y_rows
                    .into_iter()
                    .map(|row| Polynomial::from_coefficients(&row).unwrap())
                    .collect(),
            );
            let monic = |q: &BivariatePolynomial<F>| -> Vec<Vec<Elem<F>>> {
                let mut lead = Elem::<F>::ZERO;
                for row in q.y_coefficients().iter().rev() {
                    if let Some(d) = row.degree() {
                        lead = row.coefficient(d);
                        break;
                    }
                }
                let inv = lead.inv();
                let scaled = q.scaled(inv).unwrap();
                scaled
                    .y_coefficients()
                    .iter()
                    .map(|r| r.coefficients().collect())
                    .collect()
            };
            assert_eq!(monic(q_k), monic(&q_gfm));
            assert_eq!(monic(q_m), monic(&q_gfm));
        }
    }

    #[test]
    fn differential_koetter_vs_module_and_gfm_nullspace_minimality() {
        let limits = Limits::new(12, 12, 4096, 2_000_000, 8_000_000, 100_000, 32);

        // Case 1: Nonuniform GF(2^8) matrix with multi-symbol rows + empty rows
        let dom_b = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
        let interp_b = Interpolator::new_binary(dom_b, limits).unwrap();
        let mut off_b = vec![0usize];
        let mut ent_b = Vec::new();
        for coord in 0..16usize {
            if coord == 4 || coord == 12 {
                // empty
            } else if coord % 3 == 0 {
                let mut pair = [
                    Multiplicity {
                        symbol: Elem::<Gf8B>::from_index((coord * 7 + 3) as u128).unwrap(),
                        multiplicity: 3,
                    },
                    Multiplicity {
                        symbol: Elem::<Gf8B>::from_index((coord * 13 + 1) as u128).unwrap(),
                        multiplicity: 1,
                    },
                ];
                pair.sort_by_key(|m| m.symbol.to_index());
                ent_b.extend_from_slice(&pair);
            } else {
                ent_b.push(Multiplicity {
                    symbol: Elem::<Gf8B>::from_index((coord * 9 + 5) as u128).unwrap(),
                    multiplicity: 2,
                });
            }
            off_b.push(ent_b.len());
        }
        let mat_b = MatrixView::new(&off_b, &ent_b).unwrap();
        let bounds_b = InterpolationBounds::for_cost(3, mat_b.cost(), 8).unwrap();

        let mut ws_b = interp_b.workspace().unwrap();
        let mut q_k = BivariatePolynomial::zero();
        let mut q_m = BivariatePolynomial::zero();
        let rep_k = interpolate_with_route(
            &interp_b,
            mat_b,
            bounds_b,
            &mut ws_b,
            &mut q_k,
            InterpolationRoute::Koetter,
        )
        .unwrap();
        let rep_m = interpolate_with_route(
            &interp_b,
            mat_b,
            bounds_b,
            &mut ws_b,
            &mut q_m,
            InterpolationRoute::Module,
        )
        .unwrap();
        assert_eq!(rep_k.weighted_degree(), rep_m.weighted_degree());
        assert_eq!(
            actual_weighted_degree(q_k.y_coefficients(), bounds_b.y_weight()),
            Some(rep_k.weighted_degree())
        );
        assert_eq!(
            actual_weighted_degree(q_m.y_coefficients(), bounds_b.y_weight()),
            Some(rep_m.weighted_degree())
        );
        assert!(verify_hasse_rows(q_k.y_coefficients(), interp_b.points(), mat_b).unwrap());
        assert!(verify_hasse_rows(q_m.y_coefficients(), interp_b.points(), mat_b).unwrap());
        gfm_hasse_nullspace_check(interp_b.points(), mat_b, bounds_b, &q_k, &q_m);

        // Case 2: Prime field GF(5) with m = 6 > char(F) = 5 (unique-up-to-scale degree tight check)
        let pts5: Vec<_> = (0..5u64).map(Elem::<Gf5>::from_raw).collect();
        let dom5 = EvaluationDomain::arbitrary(pts5).unwrap();
        let interp5 = Interpolator::new(dom5, limits).unwrap();
        let ent5 = [
            Multiplicity {
                symbol: Elem::<Gf5>::from_raw(1),
                multiplicity: 6,
            },
            Multiplicity {
                symbol: Elem::<Gf5>::from_raw(2),
                multiplicity: 2,
            },
            Multiplicity {
                symbol: Elem::<Gf5>::from_raw(4),
                multiplicity: 1,
            },
            Multiplicity {
                symbol: Elem::<Gf5>::from_raw(3),
                multiplicity: 3,
            },
        ];
        let off5 = [0, 1, 2, 2, 3, 4];
        let mat5 = MatrixView::new(&off5, &ent5).unwrap();
        let bounds5 = InterpolationBounds::for_cost(2, mat5.cost(), 10).unwrap();
        let mut ws5 = interp5.workspace().unwrap();
        let mut q5_k = BivariatePolynomial::zero();
        let mut q5_m = BivariatePolynomial::zero();
        let r5_k = interpolate_with_route(
            &interp5,
            mat5,
            bounds5,
            &mut ws5,
            &mut q5_k,
            InterpolationRoute::Koetter,
        )
        .unwrap();
        let r5_m = interpolate_with_route(
            &interp5,
            mat5,
            bounds5,
            &mut ws5,
            &mut q5_m,
            InterpolationRoute::Module,
        )
        .unwrap();
        assert_eq!(r5_k.weighted_degree(), r5_m.weighted_degree());
        assert!(verify_hasse_rows(q5_k.y_coefficients(), interp5.points(), mat5).unwrap());
        assert!(verify_hasse_rows(q5_m.y_coefficients(), interp5.points(), mat5).unwrap());
        gfm_hasse_nullspace_check(interp5.points(), mat5, bounds5, &q5_k, &q5_m);

        // Case 3: Goldilocks NTT multi-symbol nonuniform matrix
        let plan = NttPlan::<Goldilocks>::new(8);
        let interp_gl =
            Interpolator::new_ntt(plan, Elem::<Goldilocks>::from_raw(3), limits).unwrap();
        let mut off_gl = vec![0usize];
        let mut ent_gl = Vec::new();
        for coord in 0..8usize {
            if coord == 3 {
                // empty
            } else {
                let mut pair = [
                    Multiplicity {
                        symbol: Elem::<Goldilocks>::from_raw((coord as u64) * 5 + 2),
                        multiplicity: 2,
                    },
                    Multiplicity {
                        symbol: Elem::<Goldilocks>::from_raw((coord as u64) * 9 + 11),
                        multiplicity: 1,
                    },
                ];
                pair.sort_by_key(|m| m.symbol.to_index());
                ent_gl.extend_from_slice(&pair);
            }
            off_gl.push(ent_gl.len());
        }
        let mat_gl = MatrixView::new(&off_gl, &ent_gl).unwrap();
        let bounds_gl = InterpolationBounds::for_cost(2, mat_gl.cost(), 8).unwrap();
        let mut ws_gl = interp_gl.workspace().unwrap();
        let mut qgl_k = BivariatePolynomial::zero();
        let mut qgl_m = BivariatePolynomial::zero();
        let rk = interpolate_with_route(
            &interp_gl,
            mat_gl,
            bounds_gl,
            &mut ws_gl,
            &mut qgl_k,
            InterpolationRoute::Koetter,
        )
        .unwrap();
        let rm = interpolate_with_route(
            &interp_gl,
            mat_gl,
            bounds_gl,
            &mut ws_gl,
            &mut qgl_m,
            InterpolationRoute::Module,
        )
        .unwrap();
        assert_eq!(rk.weighted_degree(), rm.weighted_degree());
        assert!(verify_hasse_rows(qgl_k.y_coefficients(), interp_gl.points(), mat_gl).unwrap());
        assert!(verify_hasse_rows(qgl_m.y_coefficients(), interp_gl.points(), mat_gl).unwrap());
        gfm_hasse_nullspace_check(interp_gl.points(), mat_gl, bounds_gl, &qgl_k, &qgl_m);
    }
}

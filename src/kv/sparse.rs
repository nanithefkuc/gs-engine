//! Validated sparse log-likelihood coordinate view with explicit omitted backgrounds.

use core::f64::consts::LN_2;

use fgf::{Elem, FieldBuffer, FieldElem};

use crate::error::Error;

/// Prior semantics for symbols omitted from a sparse coordinate row.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Omitted {
    /// Every unlisted symbol has probability `0` (`-inf` log-likelihood).
    Impossible,
    /// Every unlisted symbol shares finite normalized log-likelihood `b <= 0.0`.
    Background(f32),
}

/// One explicit `(symbol, normalized log_likelihood)` entry in [`SparseView`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseSymbol<F: FieldBuffer> {
    /// Field symbol.
    pub symbol: Elem<F>,
    /// Pre-normalized log-likelihood `l <= 0.0` (with row-wise maximum equal to `0.0`).
    pub log_likelihood: f32,
}

/// Borrowed validated coordinate-major sparse view of normalized q-ary log-likelihoods.
#[derive(Clone, Copy, Debug)]
pub struct SparseView<'a, F: FieldBuffer> {
    offsets: &'a [usize],
    entries: &'a [SparseSymbol<F>],
    omitted: &'a [Omitted],
}

impl<'a, F: FieldBuffer> SparseView<'a, F> {
    /// Construct and validate a sparse CSR reliability view.
    ///
    /// Each row's maximum (across `entries` and finite `omitted` background) must equal `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DuplicateSymbol`], [`Error::InvalidReliability`], or [`Error::ImpossibleRow`].
    ///
    /// # Panics
    ///
    /// Panics if `offsets` length disagrees with `omitted.len() + 1`, `offsets[0] != 0`, `offsets`
    /// is non-monotone, or `*offsets.last() != entries.len()`.
    #[track_caller]
    pub fn new(
        offsets: &'a [usize],
        entries: &'a [SparseSymbol<F>],
        omitted: &'a [Omitted],
    ) -> Result<Self, Error> {
        assert_eq!(
            offsets.len(),
            omitted.len() + 1,
            "SparseView::new: offsets length {} must equal omitted length {} + 1",
            offsets.len(),
            omitted.len()
        );
        assert_eq!(
            offsets[0], 0,
            "SparseView::new: offsets[0] must be 0, got {}",
            offsets[0]
        );
        for pair in offsets.windows(2) {
            assert!(
                pair[0] <= pair[1],
                "SparseView::new: offsets must be monotone non-decreasing ({} > {})",
                pair[0],
                pair[1]
            );
        }
        let last_offset = *offsets
            .last()
            .expect("offsets length == omitted.len() + 1 >= 1");
        assert_eq!(
            last_offset,
            entries.len(),
            "SparseView::new: final offset {} must equal entries length {}",
            last_offset,
            entries.len()
        );

        for (coord, (&om, window)) in omitted.iter().zip(offsets.windows(2)).enumerate() {
            let row = &entries[window[0]..window[1]];
            for (idx, item) in row.iter().enumerate() {
                for prev in &row[..idx] {
                    if prev.symbol == item.symbol {
                        return Err(Error::DuplicateSymbol { coordinate: coord });
                    }
                }
            }
            assert!(
                (row.len() as u128) <= F::ORDER,
                "SparseView::new: coordinate {coord} explicit symbol count {} exceeds field order {}",
                row.len(),
                F::ORDER
            );

            let mut row_max = f32::NEG_INFINITY;
            for item in row {
                let ll = item.log_likelihood;
                if ll.is_nan() || ll == f32::INFINITY || ll > 0.0 {
                    return Err(Error::InvalidReliability { coordinate: coord });
                }
                if ll > row_max {
                    row_max = ll;
                }
            }

            match om {
                Omitted::Impossible => {}
                Omitted::Background(bg) => {
                    if !bg.is_finite() || bg > 0.0 {
                        return Err(Error::InvalidReliability { coordinate: coord });
                    }
                    if (row.len() as u128) < F::ORDER && bg > row_max {
                        row_max = bg;
                    }
                }
            }

            if row_max == f32::NEG_INFINITY {
                return Err(Error::ImpossibleRow { coordinate: coord });
            }
            // Exact mathematical zero required (accepts +0.0 and -0.0).
            #[allow(clippy::float_cmp)]
            if row_max != 0.0 {
                return Err(Error::InvalidReliability { coordinate: coord });
            }
        }

        Ok(Self {
            offsets,
            entries,
            omitted,
        })
    }

    /// Coordinate count.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.omitted.len()
    }

    /// Explicit symbols recorded for coordinate `index`.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<&'a [SparseSymbol<F>]> {
        let &start = self.offsets.get(index)?;
        let &end = self.offsets.get(index + 1)?;
        self.entries.get(start..end)
    }

    /// Omitted background policy at coordinate `index`.
    #[must_use]
    pub fn omitted(&self, index: usize) -> Option<Omitted> {
        self.omitted.get(index).copied()
    }

    /// Look up normalized log-likelihood for `symbol` at coordinate `index`.
    #[must_use]
    pub fn log_likelihood(&self, index: usize, symbol: Elem<F>) -> Option<f32> {
        let row = self.row(index)?;
        if let Some(found) = row.iter().find(|entry| entry.symbol == symbol) {
            return Some(found.log_likelihood);
        }
        Some(match self.omitted(index)? {
            Omitted::Impossible => f32::NEG_INFINITY,
            Omitted::Background(value) => value,
        })
    }

    pub(crate) fn is_row_uniform(&self, coordinate: usize) -> bool {
        let row = &self.entries[self.offsets[coordinate]..self.offsets[coordinate + 1]];
        #[allow(clippy::float_cmp)]
        let all_explicit_zero = row.iter().all(|entry| entry.log_likelihood == 0.0);
        if !all_explicit_zero {
            return false;
        }
        if (row.len() as u128) == F::ORDER {
            return true;
        }
        #[allow(clippy::float_cmp)]
        {
            matches!(self.omitted[coordinate], Omitted::Background(bg) if bg == 0.0)
        }
    }

    pub(crate) fn row_mass_and_bg_exp(&self, coordinate: usize) -> (f64, f64) {
        let row = &self.entries[self.offsets[coordinate]..self.offsets[coordinate + 1]];
        let mut mass = 0.0_f64;
        for item in row {
            if item.log_likelihood != f32::NEG_INFINITY {
                mass += exp_f64(f64::from(item.log_likelihood));
            }
        }
        let omitted_count = F::ORDER - (row.len() as u128);
        let bg_exp = match self.omitted[coordinate] {
            Omitted::Background(bg) if omitted_count > 0 => {
                let e = exp_f64(f64::from(bg));
                #[allow(clippy::cast_precision_loss)]
                {
                    mass += (omitted_count as f64) * e;
                }
                e
            }
            Omitted::Impossible | Omitted::Background(_) => 0.0_f64,
        };
        (mass, bg_exp)
    }

    #[allow(dead_code)]
    pub(crate) fn hard_decision(&self, coordinate: usize) -> Elem<F> {
        let row = &self.entries[self.offsets[coordinate]..self.offsets[coordinate + 1]];
        let mut best_idx: Option<u128> = None;
        for item in row {
            #[allow(clippy::float_cmp)]
            if item.log_likelihood == 0.0 {
                let idx = item.symbol.to_index();
                best_idx = Some(match best_idx {
                    Some(prev) => prev.min(idx),
                    None => idx,
                });
            }
        }
        if (row.len() as u128) < F::ORDER {
            #[allow(clippy::float_cmp)]
            if let Omitted::Background(bg) = self.omitted[coordinate]
                && bg == 0.0
            {
                let mut omitted_idx = 0_u128;
                loop {
                    if let Some(prev) = best_idx
                        && omitted_idx >= prev
                    {
                        break;
                    }
                    if !row
                        .iter()
                        .any(|entry| entry.symbol.to_index() == omitted_idx)
                    {
                        best_idx = Some(omitted_idx);
                        break;
                    }
                    omitted_idx += 1;
                }
            }
        }
        let idx = best_idx.expect("validated SparseView row has at least one 0.0 symbol");
        Elem::<F>::from_index(idx).expect("symbol index fits field order")
    }
}

/// Deterministic pure-Rust `no_std` exponential `exp(x)` for nonpositive inputs `x <= 0.0`.
///
/// Uses Cody–Waite range reduction and a 10th-degree Estrin Taylor polynomial matching
/// `softmetric`, returning `0.0` for `x < -105.0` and clamping `x >= 0.0` to `1.0`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn exp_f64(x: f64) -> f64 {
    // Cody-Waite high/low split of ln(2) matching `softmetric`.
    const LOG2_E: f64 = core::f64::consts::LOG2_E;
    const LN2_HI: f64 = LN_2;
    const LN2_LO: f64 = 2.319_046_813_846_299e-17;

    debug_assert!(!x.is_nan(), "exp_f64 input must not be NaN");
    if x < -105.0 {
        return 0.0;
    }
    if x >= 0.0 {
        return 1.0;
    }

    let scaled = x * LOG2_E;
    let k_i32 = (scaled - 0.5) as i32;
    let k = f64::from(k_i32);
    let r = (x - k * LN2_HI) - k * LN2_LO;

    // 10th-degree Taylor polynomial for |r| <= ln(2)/2 evaluated via Estrin's scheme.
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let p01 = 1.0 + r;
    let p23 = 0.5 + r * (1.0 / 6.0);
    let p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
    let p67 = (1.0 / 720.0) + r * (1.0 / 5_040.0);
    let p89 = (1.0 / 40_320.0) + r * (1.0 / 362_880.0);
    let p10 = 1.0 / 3_628_800.0;
    let q03 = p01 + r2 * p23;
    let q47 = p45 + r2 * p67;
    let poly = (q03 + r4 * q47) + r8 * (p89 + r2 * p10);
    let pow2_bits = u64::try_from(1023 + k_i32).unwrap_or(0) << 52;
    poly * f64::from_bits(pow2_bits)
}

#[cfg(test)]
mod tests {
    use fgf::binary::{Normal, Polynomial, Rijndael64};
    use fgf::extension::Extension;
    use fgf::{Elem, Field, FieldElem, FiniteField};

    use super::*;

    type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;
    type Gf4Normal = FiniteField<2, 2, Normal<0x7, 2>>;
    type F5 = FiniteField<5, 1>;
    type Gf64Tower = FiniteField<2, 64, Extension<Rijndael64, 2>>;

    fn elem<F: Field>(idx: u128) -> Elem<F> {
        Elem::<F>::from_index(idx).expect("valid index")
    }

    #[test]
    fn valid_sparse_views_and_lookups() {
        let empty = SparseView::<Gf4>::new(&[0], &[], &[]).expect("empty sparse view");
        assert_eq!(empty.rows(), 0);
        assert!(empty.row(0).is_none());
        assert!(empty.omitted(0).is_none());
        assert!(empty.log_likelihood(0, elem::<Gf4>(0)).is_none());

        // Unsorted explicit symbols, -0.0 max, explicit -inf, finite background, and full-row background.
        let entries = [
            SparseSymbol {
                symbol: elem::<Gf4>(3),
                log_likelihood: -1.5,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(1),
                log_likelihood: -0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: f32::NEG_INFINITY,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: -2.0,
            },
            // Row 1: empty explicit with Background(0.0) (uniform).
            // Row 2: full explicit row (all 4 symbols) where Background(-3.0) applies to 0 omitted symbols.
            SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: -1.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(1),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: -2.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(3),
                log_likelihood: -4.0,
            },
        ];
        let offsets = [0, 4, 4, 8];
        let omitted = [
            Omitted::Impossible,
            Omitted::Background(0.0),
            Omitted::Background(-3.0),
        ];
        let view = SparseView::new(&offsets, &entries, &omitted).expect("valid sparse view");
        assert_eq!(view.rows(), 3);
        assert_eq!(view.log_likelihood(0, elem::<Gf4>(1)), Some(-0.0));
        assert_eq!(
            view.log_likelihood(0, elem::<Gf4>(0)),
            Some(f32::NEG_INFINITY)
        );
        assert_eq!(view.log_likelihood(1, elem::<Gf4>(2)), Some(0.0));
        assert_eq!(view.log_likelihood(2, elem::<Gf4>(3)), Some(-4.0));
        assert!(!view.is_row_uniform(0));
        assert!(view.is_row_uniform(1));
        assert!(!view.is_row_uniform(2));
        assert_eq!(view.hard_decision(0), elem::<Gf4>(1));
        assert_eq!(view.hard_decision(1), elem::<Gf4>(0));
        assert_eq!(view.hard_decision(2), elem::<Gf4>(1));

        let (mass2, bg2) = view.row_mass_and_bg_exp(2);
        assert_eq!(bg2, 0.0);
        let expected2 = 1.0 + exp_f64(-1.0) + exp_f64(-2.0) + exp_f64(-4.0);
        assert!((mass2 - expected2).abs() < 1e-12);
    }

    #[test]
    fn distinguishes_uniform_from_equiprobable_subset_and_deterministic() {
        // Row 0: deterministic (only symbol 2 is possible, rest -inf) -> NOT uniform.
        // Row 1: subset equiprobable (symbols 0 and 2 at 0.0, others -inf) -> NOT uniform.
        // Row 2: all 4 explicit at 0.0 with Impossible -> uniform!
        // Row 3: 1 explicit at 0.0 + Background(0.0) -> uniform!
        // Row 4: 1 explicit at -0.5 + Background(0.0) -> NOT uniform!
        // Row 5: 1 explicit at 0.0 + Background(-0.5) -> NOT uniform!
        let entries = [
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(1),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(3),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: -0.5,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: 0.0,
            },
        ];
        let offsets = [0, 1, 3, 7, 8, 9, 10];
        let omitted = [
            Omitted::Impossible,
            Omitted::Impossible,
            Omitted::Impossible,
            Omitted::Background(0.0),
            Omitted::Background(0.0),
            Omitted::Background(-0.5),
        ];
        let view = SparseView::new(&offsets, &entries, &omitted).expect("valid");
        assert!(!view.is_row_uniform(0));
        assert!(!view.is_row_uniform(1));
        assert!(view.is_row_uniform(2));
        assert!(view.is_row_uniform(3));
        assert!(!view.is_row_uniform(4));
        assert!(!view.is_row_uniform(5));
        assert_eq!(view.hard_decision(0), elem::<Gf4>(2));
        assert_eq!(view.hard_decision(1), elem::<Gf4>(0));
        assert_eq!(view.hard_decision(3), elem::<Gf4>(0));
        assert_eq!(view.hard_decision(4), elem::<Gf4>(0));
        assert_eq!(view.hard_decision(5), elem::<Gf4>(2));
    }

    #[test]
    fn sparse_view_validation_errors() {
        // Duplicate symbol in row 1 (even if total > F::ORDER).
        let dup_entries = [
            SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(1),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: -1.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(3),
                log_likelihood: -2.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: -3.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(1),
                log_likelihood: -4.0,
            },
        ];
        assert_eq!(
            SparseView::new(
                &[0, 1, 6],
                &dup_entries,
                &[Omitted::Impossible, Omitted::Impossible]
            )
            .unwrap_err(),
            Error::DuplicateSymbol { coordinate: 1 }
        );

        // NaN, +inf, > 0.0 in explicit entries.
        for bad in [f32::NAN, f32::INFINITY, 0.25] {
            let entries = [SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: bad,
            }];
            assert_eq!(
                SparseView::new(&[0, 1], &entries, &[Omitted::Impossible]).unwrap_err(),
                Error::InvalidReliability { coordinate: 0 }
            );
        }

        // Invalid Background values: NaN, +inf, -inf, > 0.0.
        for bad_bg in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.1] {
            let entries = [SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: 0.0,
            }];
            assert_eq!(
                SparseView::new(&[0, 1], &entries, &[Omitted::Background(bad_bg)]).unwrap_err(),
                Error::InvalidReliability { coordinate: 0 }
            );
        }

        // Row max < 0.0 (unnormalized).
        let entries = [SparseSymbol {
            symbol: elem::<Gf4>(0),
            log_likelihood: -0.5,
        }];
        assert_eq!(
            SparseView::new(&[0, 1], &entries, &[Omitted::Background(-0.2)]).unwrap_err(),
            Error::InvalidReliability { coordinate: 0 }
        );

        // Full row with all explicit < 0.0 cannot rely on Background(0.0) since 0 symbols are omitted.
        let full_neg = [
            SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: -0.5,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(1),
                log_likelihood: -1.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(2),
                log_likelihood: -1.5,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(3),
                log_likelihood: -2.0,
            },
        ];
        assert_eq!(
            SparseView::new(&[0, 4], &full_neg, &[Omitted::Background(0.0)]).unwrap_err(),
            Error::InvalidReliability { coordinate: 0 }
        );

        // All impossible rows (empty + Impossible, explicit -inf + Impossible).
        assert_eq!(
            SparseView::<Gf4>::new(&[0, 0], &[], &[Omitted::Impossible]).unwrap_err(),
            Error::ImpossibleRow { coordinate: 0 }
        );
        let neg_inf = [SparseSymbol {
            symbol: elem::<Gf4>(0),
            log_likelihood: f32::NEG_INFINITY,
        }];
        assert_eq!(
            SparseView::new(&[0, 1], &neg_inf, &[Omitted::Impossible]).unwrap_err(),
            Error::ImpossibleRow { coordinate: 0 }
        );
    }

    #[test]
    #[should_panic(expected = "offsets length")]
    fn panics_on_wrong_offsets_len() {
        let _ = SparseView::<Gf4>::new(&[0], &[], &[Omitted::Impossible]);
    }

    #[test]
    #[should_panic(expected = "offsets[0]")]
    fn panics_on_nonzero_first_offset() {
        let entries = [SparseSymbol {
            symbol: elem::<Gf4>(0),
            log_likelihood: 0.0,
        }];
        let _ = SparseView::new(&[1, 1], &entries, &[Omitted::Impossible]);
    }

    #[test]
    #[should_panic(expected = "monotone")]
    fn panics_on_non_monotone_offsets() {
        let entries = [SparseSymbol {
            symbol: elem::<Gf4>(0),
            log_likelihood: 0.0,
        }];
        let _ = SparseView::new(
            &[0, 1, 0],
            &entries,
            &[Omitted::Impossible, Omitted::Background(0.0)],
        );
    }

    #[test]
    #[should_panic(expected = "final offset")]
    fn panics_on_mismatched_entries_len() {
        let entries = [SparseSymbol {
            symbol: elem::<Gf4>(0),
            log_likelihood: 0.0,
        }];
        let _ = SparseView::new(&[0, 0], &entries, &[Omitted::Background(0.0)]);
    }

    #[test]
    fn exp_f64_boundaries_and_accuracy() {
        assert_eq!(exp_f64(0.0), 1.0);
        assert_eq!(exp_f64(-0.0), 1.0);
        assert_eq!(exp_f64(5.0), 1.0);
        assert_eq!(exp_f64(-105.5), 0.0);
        assert_eq!(exp_f64(f64::NEG_INFINITY), 0.0);

        // Reference values accurate to < 1e-12 relative error.
        let cases = [
            (-1.0, 0.367_879_441_171_442_33_f64),
            (-0.5, 0.606_530_659_712_633_4_f64),
            (-10.0, 4.539_992_976_248_485_4e-5_f64),
            (-50.0, 1.928_749_847_963_918e-22_f64),
            (-104.0, 6.813_556_821_545_291e-46_f64),
        ];
        for (x, expected) in cases {
            let actual = exp_f64(x);
            let rel = (actual - expected).abs() / expected;
            assert!(rel < 1e-12, "x={x}: actual={actual}, expected={expected}");
        }
        #[cfg(feature = "std")]
        for k in 0..=105 {
            let x = -f64::from(k);
            let actual = exp_f64(x);
            let expected = x.exp();
            let rel = (actual - expected).abs() / expected;
            assert!(
                rel < 1e-12,
                "std sweep x={x}: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn large_field_and_nonstandard_fields() {
        // Order 2^64 exceeds usize on 32-bit and checks (q - explicit_u128) cleanly.
        let s0 = Elem::<Gf64Tower>::from_index(1_u128 << 50).expect("valid index");
        let entries = [SparseSymbol {
            symbol: s0,
            log_likelihood: 0.0,
        }];
        let view =
            SparseView::new(&[0, 1], &entries, &[Omitted::Background(-80.0)]).expect("valid");
        let (mass, bg_exp) = view.row_mass_and_bg_exp(0);
        let expected_bg = exp_f64(-80.0);
        assert!((bg_exp - expected_bg).abs() < 1e-45);
        #[allow(clippy::cast_precision_loss)]
        let expected_mass = 1.0 + ((Gf64Tower::ORDER - 1) as f64) * expected_bg;
        assert!((mass - expected_mass).abs() / expected_mass < 1e-12);
        assert!(!view.is_row_uniform(0));
        assert_eq!(view.hard_decision(0), s0);

        // Prime field F5 and Normal-basis GF(4).
        let f5_entries = [SparseSymbol {
            symbol: elem::<F5>(4),
            log_likelihood: 0.0,
        }];
        let f5_view =
            SparseView::new(&[0, 1], &f5_entries, &[Omitted::Background(0.0)]).expect("valid");
        assert!(f5_view.is_row_uniform(0));
        assert_eq!(f5_view.hard_decision(0), elem::<F5>(0));

        let norm_entries = [SparseSymbol {
            symbol: Elem::<Gf4Normal>::ONE,
            log_likelihood: 0.0,
        }];
        let norm_view =
            SparseView::new(&[0, 1], &norm_entries, &[Omitted::Impossible]).expect("valid");
        assert_eq!(norm_view.hard_decision(0), Elem::<Gf4Normal>::ONE);
    }
}

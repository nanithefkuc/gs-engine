//! Reusable caller-owned curve interpolant `Q(Y) = sum_{j=0..=l} q_j Y^j`.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use funcfield::divisor::Divisor;
use funcfield::function::Function;
use funcfield::space::{Coordinates, RiemannRochSpace};
use poly_ring::poly::binomial;

use crate::curve::filtration::{PreparedFiltration, SolvedInterpolant};
use crate::curve::workspace::reserve_exact_if_needed;
use crate::error::Error;
use crate::interpolation::MatrixView;

/// Reusable container holding a nonzero interpolated curve polynomial
/// `Q(Y) = sum_{j=0..=l} q_j Y^j` with `q_j in L(B - j G)`.
///
/// Reusing a warmed `Interpolant` across repeated
/// [`crate::curve::Interpolator::interpolate_into`] calls performs zero heap
/// allocations (`A4`).
#[derive(Clone)]
pub struct Interpolant<F: FieldBuffer> {
    filtration: Option<Arc<PreparedFiltration<F>>>,
    coeffs: Vec<Elem<F>>,
    active_y_degree: usize,
    effective_degree: usize,
    certified_degree: usize,
    is_nonzero: bool,
}

impl<F: FieldBuffer> fmt::Debug for Interpolant<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Interpolant")
            .field("is_zero", &!self.is_nonzero)
            .field("y_degree", &self.y_degree())
            .field("effective_degree", &self.effective_degree())
            .field("certified_degree", &self.certified_degree())
            .field("coeff_slots", &self.coeffs.len())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Default for Interpolant<F> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<F: FieldBuffer> Interpolant<F> {
    /// Construct an empty (zero) `Interpolant`.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            filtration: None,
            coeffs: Vec::new(),
            active_y_degree: 0,
            effective_degree: 0,
            certified_degree: 0,
            is_nonzero: false,
        }
    }

    pub(crate) fn preallocated(filtration: Arc<PreparedFiltration<F>>) -> Result<Self, Error> {
        let total = filtration.total_cols();
        let mut coeffs = Vec::new();
        reserve_exact_if_needed(&mut coeffs, total, "curve interpolant coefficients")?;
        coeffs.resize(total, Elem::<F>::ZERO);
        Ok(Self {
            filtration: Some(filtration),
            coeffs,
            active_y_degree: 0,
            effective_degree: 0,
            certified_degree: 0,
            is_nonzero: false,
        })
    }

    /// Whether this interpolant is currently zero / unpopulated.
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        !self.is_nonzero
    }

    /// Actual `Y`-degree of `Q(Y)`, or `None` if zero.
    #[must_use]
    pub const fn y_degree(&self) -> Option<usize> {
        if self.is_nonzero {
            Some(self.active_y_degree)
        } else {
            None
        }
    }

    /// Actual filtered degree of `Q(Y)`, or `None` if zero.
    #[must_use]
    pub const fn effective_degree(&self) -> Option<usize> {
        if self.is_nonzero {
            Some(self.effective_degree)
        } else {
            None
        }
    }

    /// Certified agreement degree `b_cert` such that `S_M(f) > b_cert` implies
    /// `Q(f) = 0`, or `None` if zero.
    #[must_use]
    pub const fn certified_degree(&self) -> Option<usize> {
        if self.is_nonzero {
            Some(self.certified_degree)
        } else {
            None
        }
    }

    /// Ambient Riemann–Roch space `L(B_max - j G)` containing the `Y^j`
    /// coefficient `q_j`, or `None` if zero or `j > max_y_degree`.
    #[must_use]
    pub fn y_coefficient_space(&self, j: usize) -> Option<&RiemannRochSpace<F>> {
        if !self.is_nonzero {
            return None;
        }
        self.filtration.as_deref()?.spaces().get(j)
    }

    /// Extract canonical coordinates of `q_j` inside `self.y_coefficient_space(j)`.
    #[must_use]
    pub fn y_coefficient_coordinates(&self, j: usize) -> Option<Coordinates<F>> {
        let filtration = self.filtration.as_deref()?;
        if !self.is_nonzero {
            return None;
        }
        let space = filtration.spaces().get(j)?;
        let dim = space.dimension();
        let mut canon = vec![Elem::<F>::ZERO; dim];
        let adapt = filtration.adapt_coeffs();
        for (col_idx, col) in filtration.columns().iter().enumerate() {
            if col.y_power != j {
                continue;
            }
            let c = self.coeffs[col_idx];
            if c.is_zero() {
                continue;
            }
            if let Some(off) = col.adapt_offset {
                for (m, &w) in adapt[off..off + dim].iter().enumerate() {
                    if !w.is_zero() {
                        canon[m] = canon[m].add(c.mul(w));
                    }
                }
            } else {
                canon[col.basis_index] = canon[col.basis_index].add(c);
            }
        }
        Some(space.coordinates(&canon))
    }

    /// Reconstruct the global function `q_j in L(B - j G)` for coefficient `Y^j`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if global function reconstruction fails.
    pub fn y_coefficient(&self, j: usize) -> Result<Option<Function<F>>, Error> {
        let Some(space) = self.y_coefficient_space(j) else {
            return Ok(None);
        };
        let Some(coords) = self.y_coefficient_coordinates(j) else {
            return Ok(None);
        };
        space
            .reconstruct(&coords)
            .map(Some)
            .map_err(Error::from_funcfield)
    }

    /// Construct the certified target divisor `B` of degree
    /// [`Self::certified_degree`], or `None` if zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if divisor construction fails.
    pub fn target_divisor(&self) -> Result<Option<Divisor<F>>, Error> {
        let Some(filtration) = self.filtration.as_deref() else {
            return Ok(None);
        };
        if !self.is_nonzero {
            return Ok(None);
        }
        filtration
            .divisor_for_degree(self.certified_degree)
            .map(Some)
    }

    /// Verify directly against cached local trivializations that this nonzero
    /// interpolant satisfies every Hasse constraint in `matrix`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`] if `matrix.max_multiplicity()` exceeds
    /// the prepared multiplicity span.
    ///
    /// # Panics
    ///
    /// Panics if `self` is populated and `matrix.rows()` differs from the
    /// prepared code length.
    #[track_caller]
    pub fn verify_hasse(&self, matrix: MatrixView<'_, F>) -> Result<bool, Error> {
        let Some(filtration) = self.filtration.as_deref() else {
            return Ok(false);
        };
        if !self.is_nonzero {
            return Ok(false);
        }
        assert_eq!(
            matrix.rows(),
            filtration.code_length(),
            "curve::Interpolant::verify_hasse: matrix rows {} does not match code length {}",
            matrix.rows(),
            filtration.code_length()
        );
        let max_m = matrix.max_multiplicity();
        if max_m > filtration.max_multiplicity() {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: max_m,
                limit: filtration.max_multiplicity(),
            });
        }
        let shift_0 = filtration.p0_shift(self.certified_degree);
        let cols = filtration.columns();
        let mut y_powers = vec![Elem::<F>::ONE; self.active_y_degree + 1];

        for place_idx in 0..filtration.code_length() {
            let row = matrix.row(place_idx).expect("validated row");
            for entry in row {
                let mult = entry.multiplicity;
                y_powers[0] = Elem::<F>::ONE;
                for d in 1..y_powers.len() {
                    y_powers[d] = y_powers[d - 1].mul(entry.symbol);
                }
                for u in 0..mult {
                    let jet_idx = if place_idx == 0 { shift_0 + u } else { u };
                    for v in 0..(mult - u) {
                        let mut acc = Elem::<F>::ZERO;
                        for (col_idx, col) in cols.iter().enumerate() {
                            let c = self.coeffs[col_idx];
                            if c.is_zero() || col.y_power < v {
                                continue;
                            }
                            let binom = binomial::<F>(col.y_power, v);
                            if binom.is_zero() {
                                continue;
                            }
                            let jet_val = filtration.jet(place_idx, col_idx, jet_idx);
                            if jet_val.is_zero() {
                                continue;
                            }
                            let term = c.mul(binom).mul(y_powers[col.y_power - v]).mul(jet_val);
                            acc = acc.add(term);
                        }
                        if !acc.is_zero() {
                            return Ok(false);
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    pub(crate) fn commit(
        &mut self,
        filtration: &Arc<PreparedFiltration<F>>,
        solved_coeffs: &[Elem<F>],
        solved: SolvedInterpolant,
    ) -> Result<(), Error> {
        let total = filtration.total_cols();
        debug_assert_eq!(solved_coeffs.len(), total);
        if self.coeffs.len() < total {
            reserve_exact_if_needed(&mut self.coeffs, total, "curve interpolant coefficients")?;
            self.coeffs.resize(total, Elem::<F>::ZERO);
        } else {
            self.coeffs.truncate(total);
        }
        self.coeffs[..total].copy_from_slice(solved_coeffs);
        let same_arc = self
            .filtration
            .as_ref()
            .is_some_and(|existing| Arc::ptr_eq(existing, filtration));
        if !same_arc {
            self.filtration = Some(Arc::clone(filtration));
        }
        self.active_y_degree = solved.actual_y_degree;
        self.effective_degree = solved.effective_degree;
        self.certified_degree = solved.certified_degree;
        self.is_nonzero = true;
        Ok(())
    }
}

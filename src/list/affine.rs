//! Affine solution subspace and bounded deterministic enumeration for linear-algebraic decoding.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::error::Error;

/// Completeness status reported after linear-algebraic subspace resolution and enumeration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnumerationStatus {
    /// Every element of the affine solution subspace was enumerated and filtered.
    Complete,
    /// The affine subspace cardinality exceeded `max_candidates`; no candidates were enumerated.
    ///
    /// Inspect the returned [`AffineSubspace`] for the exact origin and basis vectors.
    SubspaceOnly,
    /// Enumeration stopped early at an explicit caller cap while additional subspace elements remain.
    Truncated,
}

/// Affine subspace `f_0 + span_F(v_1, ..., v_d)` inside `F_q[X]_{<k}` (or the empty set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineSubspace<F: FieldBuffer> {
    origin: Option<Polynomial<F>>,
    basis: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> Default for AffineSubspace<F> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<F: FieldBuffer> AffineSubspace<F> {
    /// Construct the empty affine set (representing an inconsistent linear system).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            origin: None,
            basis: Vec::new(),
        }
    }

    /// Construct a nonempty affine subspace `origin + span(basis)`.
    #[must_use]
    pub const fn new(origin: Polynomial<F>, basis: Vec<Polynomial<F>>) -> Self {
        Self {
            origin: Some(origin),
            basis,
        }
    }

    /// Origin polynomial `f_0`, or `None` if the subspace is empty.
    #[must_use]
    pub const fn origin(&self) -> Option<&Polynomial<F>> {
        self.origin.as_ref()
    }

    /// Linearly independent direction polynomials `v_1, ..., v_d`.
    #[must_use]
    pub fn basis(&self) -> &[Polynomial<F>] {
        &self.basis
    }

    /// Whether the solution set is empty (no polynomial satisfies the linear equations).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.origin.is_none()
    }

    /// Affine dimension `d`, or `None` when the solution set is empty.
    #[must_use]
    pub const fn dimension(&self) -> Option<usize> {
        if self.origin.is_some() {
            Some(self.basis.len())
        } else {
            None
        }
    }

    /// Exact cardinality `q^d` when it fits in `u128` (`Some(0)` when empty, `Some(1)` for dimension `0`).
    #[must_use]
    pub fn len_checked(&self) -> Option<u128> {
        if self.origin.is_none() {
            return Some(0);
        }
        let mut count = 1_u128;
        for _ in 0..self.basis.len() {
            count = count.checked_mul(F::ORDER)?;
        }
        Some(count)
    }

    /// Clear to the empty set while retaining basis vector allocation.
    pub(crate) fn set_empty(&mut self) {
        self.origin = None;
        self.basis.clear();
    }

    /// Deterministically iterate up to `max_items` polynomials in little-endian base-`q` coordinate order.
    #[must_use]
    pub fn iter_bounded(&self, max_items: usize) -> AffineSubspaceIter<'_, F> {
        let done = self.origin.is_none() || max_items == 0;
        AffineSubspaceIter {
            origin: self.origin.as_ref(),
            basis: &self.basis,
            coords: if done {
                Vec::new()
            } else {
                vec![0_u128; self.basis.len()]
            },
            remaining: max_items,
            done,
            scratch: Polynomial::zero(),
        }
    }
}

/// Deterministic bounded iterator over elements of an [`AffineSubspace`].
#[derive(Debug)]
pub struct AffineSubspaceIter<'a, F: FieldBuffer> {
    origin: Option<&'a Polynomial<F>>,
    basis: &'a [Polynomial<F>],
    coords: Vec<u128>,
    remaining: usize,
    done: bool,
    scratch: Polynomial<F>,
}

impl<F: FieldBuffer> Iterator for AffineSubspaceIter<'_, F> {
    type Item = Result<Polynomial<F>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.remaining == 0 {
            return None;
        }
        let origin = self.origin?;
        let mut value = Polynomial::<F>::zero();
        if let Err(err) = value.assign_packed(origin.as_packed()) {
            self.done = true;
            return Some(Err(Error::from(err)));
        }
        for (idx, basis_vec) in self.basis.iter().enumerate() {
            let coord = self.coords[idx];
            if coord == 0 || basis_vec.is_zero() {
                continue;
            }
            let Ok(scalar) = Elem::<F>::from_index(coord) else {
                self.done = true;
                return Some(Err(Error::GeometryOverflow {
                    resource: "affine subspace coordinate",
                }));
            };
            if let Err(err) = self.scratch.assign_packed(basis_vec.as_packed()) {
                self.done = true;
                return Some(Err(Error::from(err)));
            }
            self.scratch.scale_assign(scalar);
            if let Err(err) = value.add_assign(&self.scratch) {
                self.done = true;
                return Some(Err(Error::from(err)));
            }
        }
        self.remaining -= 1;

        let mut carry = true;
        for slot in &mut self.coords {
            if !carry {
                break;
            }
            match slot.checked_add(1) {
                Some(next) if next < F::ORDER => {
                    *slot = next;
                    carry = false;
                }
                _ => {
                    *slot = 0;
                }
            }
        }
        if carry {
            self.done = true;
        }
        Some(Ok(value))
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::{Elem, FiniteField};
    use poly_ring::poly::Polynomial;

    use super::{AffineSubspace, EnumerationStatus};

    type Gf5 = FiniteField<5, 1>;

    fn f5(v: u64) -> Elem<Gf5> {
        Elem::<Gf5>::from_raw(v)
    }

    fn poly(coeffs: &[u64]) -> Polynomial<Gf5> {
        let elems: Vec<_> = coeffs.iter().copied().map(f5).collect();
        Polynomial::from_coefficients(&elems).unwrap()
    }

    #[test]
    fn empty_singleton_and_bounded_iteration_behave_cleanly() {
        let empty = AffineSubspace::<Gf5>::empty();
        assert!(empty.is_empty());
        assert_eq!(empty.dimension(), None);
        assert_eq!(empty.origin(), None);
        assert_eq!(empty.basis(), []);
        assert_eq!(empty.len_checked(), Some(0));
        assert_eq!(empty.iter_bounded(10).count(), 0);
        assert_eq!(EnumerationStatus::Complete, EnumerationStatus::Complete);

        let origin = poly(&[2, 1]);
        let singleton = AffineSubspace::new(origin.clone(), Vec::new());
        assert!(!singleton.is_empty());
        assert_eq!(singleton.dimension(), Some(0));
        assert_eq!(singleton.len_checked(), Some(1));
        assert_eq!(singleton.iter_bounded(0).count(), 0);
        let one: Vec<_> = singleton.iter_bounded(5).map(Result::unwrap).collect();
        assert_eq!(one, vec![origin.clone()]);

        let v1 = poly(&[1]);
        let v2 = poly(&[0, 0, 1]);
        let sub = AffineSubspace::new(origin, vec![v1, v2]);
        assert_eq!(sub.dimension(), Some(2));
        assert_eq!(sub.len_checked(), Some(25));
        let full: Vec<_> = sub.iter_bounded(30).map(Result::unwrap).collect();
        assert_eq!(full.len(), 25);
        // Check first 6 items follow little-endian base-5 order.
        for c0 in 0..5u64 {
            assert_eq!(full[usize::try_from(c0).unwrap()], poly(&[(2 + c0) % 5, 1]));
        }
        assert_eq!(full[5], poly(&[2, 1, 1]));

        let partial: Vec<_> = sub.iter_bounded(4).map(Result::unwrap).collect();
        assert_eq!(partial, full[..4]);
    }
}

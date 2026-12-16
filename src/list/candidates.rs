//! Reusable caller-owned candidate polynomial list storage.

use alloc::vec::Vec;

use fgf::FieldBuffer;
use poly_ring::poly::Polynomial;

use crate::error::Error;
use crate::geometry::{checked_mul, compare_polynomials};
use crate::gs::CandidateOrder;
use crate::list::metric::Metrics;

/// One borrowed decoded message candidate and its verification metrics.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a, F: FieldBuffer> {
    polynomial: &'a Polynomial<F>,
    metrics: Metrics,
}

impl<'a, F: FieldBuffer> Candidate<'a, F> {
    #[allow(dead_code)]
    pub(crate) const fn new(polynomial: &'a Polynomial<F>, metrics: Metrics) -> Self {
        Self {
            polynomial,
            metrics,
        }
    }

    /// Borrow the candidate message polynomial `f(X)`.
    #[must_use]
    pub const fn polynomial(&self) -> &'a Polynomial<F> {
        self.polynomial
    }

    /// Verification/scoring metrics recorded for this candidate.
    #[must_use]
    pub const fn metrics(&self) -> Metrics {
        self.metrics
    }
}

/// Caller-owned reusable container of verified message candidates.
#[derive(Clone, Debug)]
pub struct CandidateList<F: FieldBuffer> {
    slots: Vec<Polynomial<F>>,
    metrics: Vec<Metrics>,
    order: Vec<usize>,
    len: usize,
}

impl<F: FieldBuffer> CandidateList<F> {
    /// Preallocate `candidates` candidate slots each retaining capacity for `max_coefficients`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] if allocation fails.
    pub fn with_capacity(candidates: usize, max_coefficients: usize) -> Result<Self, Error> {
        let slot_bytes = checked_vec_bytes::<Polynomial<F>>(candidates, "candidate list slots")?;
        let metric_bytes = checked_vec_bytes::<Metrics>(candidates, "candidate list metrics")?;
        let order_bytes = checked_vec_bytes::<usize>(candidates, "candidate list order")?;
        let coeff_bytes = checked_mul(
            max_coefficients,
            F::BYTES,
            "candidate polynomial coefficients",
        )?;
        if coeff_bytes > isize::MAX as usize {
            return Err(Error::GeometryOverflow {
                resource: "candidate polynomial coefficients",
            });
        }

        let mut slots = Vec::new();
        slots
            .try_reserve_exact(candidates)
            .map_err(|_| Error::ReserveFailed { bytes: slot_bytes })?;
        for _ in 0..candidates {
            let mut poly = Polynomial::<F>::zero();
            poly.resize_coefficients(max_coefficients)?;
            poly.set_zero();
            slots.push(poly);
        }

        let mut metrics = Vec::new();
        metrics
            .try_reserve_exact(candidates)
            .map_err(|_| Error::ReserveFailed {
                bytes: metric_bytes,
            })?;

        let mut order = Vec::new();
        order
            .try_reserve_exact(candidates)
            .map_err(|_| Error::ReserveFailed { bytes: order_bytes })?;

        Ok(Self {
            slots,
            metrics,
            order,
            len: 0,
        })
    }

    /// Number of valid decoded candidates currently stored.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no candidates are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of retained candidate slots.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Clear logical candidate count to zero while preserving retained slot buffers.
    pub fn clear(&mut self) {
        self.len = 0;
        self.order.clear();
        self.metrics.clear();
    }

    /// Borrow candidate at sorted position `index`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<Candidate<'_, F>> {
        let slot = *self.order.get(..self.len)?.get(index)?;
        Some(Candidate {
            polynomial: &self.slots[slot],
            metrics: self.metrics[slot],
        })
    }

    /// Iterate candidates in rank/canonical order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Candidate<'_, F>> {
        self.order[..self.len].iter().map(|&slot| Candidate {
            polynomial: &self.slots[slot],
            metrics: self.metrics[slot],
        })
    }

    #[track_caller]
    pub(crate) fn commit_hard(
        &mut self,
        polys: &[Polynomial<F>],
        indices: &[usize],
        distances: &[usize],
        order_mode: CandidateOrder,
    ) -> Result<(), Error> {
        assert_eq!(
            indices.len(),
            distances.len(),
            "CandidateList::commit_hard: indices length {} does not match distances length {}",
            indices.len(),
            distances.len()
        );
        self.prepare_slots_transactional(polys, indices)?;

        let count = indices.len();
        self.metrics.clear();
        for &distance in distances {
            self.metrics.push(Metrics::Hard { distance });
        }
        self.order.clear();
        self.order.extend(0..count);

        match order_mode {
            CandidateOrder::Canonical => {
                self.order[..count]
                    .sort_unstable_by(|&a, &b| compare_polynomials(&self.slots[a], &self.slots[b]));
            }
            CandidateOrder::Distance => {
                self.order[..count].sort_unstable_by(|&a, &b| {
                    let Metrics::Hard { distance: dist_a } = self.metrics[a] else {
                        unreachable!("commit_hard populates Metrics::Hard");
                    };
                    let Metrics::Hard { distance: dist_b } = self.metrics[b] else {
                        unreachable!("commit_hard populates Metrics::Hard");
                    };
                    dist_a
                        .cmp(&dist_b)
                        .then_with(|| compare_polynomials(&self.slots[a], &self.slots[b]))
                });
            }
        }
        self.len = count;
        Ok(())
    }

    #[track_caller]
    pub(crate) fn commit_soft(
        &mut self,
        polys: &[Polynomial<F>],
        indices: &[usize],
        metrics: &[Metrics],
    ) -> Result<(), Error> {
        assert_eq!(
            indices.len(),
            metrics.len(),
            "CandidateList::commit_soft: indices length {} does not match metrics length {}",
            indices.len(),
            metrics.len()
        );
        for &metric in metrics {
            assert!(
                matches!(metric, Metrics::Soft { .. }),
                "CandidateList::commit_soft: expected Metrics::Soft"
            );
        }
        self.prepare_slots_transactional(polys, indices)?;

        let count = indices.len();
        self.metrics.clear();
        self.metrics.extend_from_slice(metrics);
        self.order.clear();
        self.order.extend(0..count);

        self.order[..count].sort_unstable_by(|&a, &b| {
            let Metrics::Soft {
                distance: dist_a,
                multiplicity_score: mult_a,
                likelihood: score_a,
                ..
            } = self.metrics[a]
            else {
                unreachable!("commit_soft validates Metrics::Soft");
            };
            let Metrics::Soft {
                distance: dist_b,
                multiplicity_score: mult_b,
                likelihood: score_b,
                ..
            } = self.metrics[b]
            else {
                unreachable!("commit_soft validates Metrics::Soft");
            };
            score_b
                .cmp(&score_a)
                .then_with(|| mult_b.cmp(&mult_a))
                .then_with(|| dist_a.cmp(&dist_b))
                .then_with(|| compare_polynomials(&self.slots[a], &self.slots[b]))
        });
        self.len = count;
        Ok(())
    }

    #[track_caller]
    fn prepare_slots_transactional(
        &mut self,
        polys: &[Polynomial<F>],
        indices: &[usize],
    ) -> Result<(), Error> {
        for &idx in indices {
            assert!(
                idx < polys.len(),
                "CandidateList: candidate index {idx} out of bounds for {} polynomials",
                polys.len()
            );
        }
        let count = indices.len();
        if count == 0 {
            return Ok(());
        }

        // Reserve metadata vectors and slot pointer capacity before touching any
        // active polynomial slot so OOM leaves `self` logically and structurally unchanged.
        if self.slots.capacity() < count {
            let slot_bytes = checked_vec_bytes::<Polynomial<F>>(count, "candidate list slots")?;
            self.slots
                .try_reserve_exact(count - self.slots.len())
                .map_err(|_| Error::ReserveFailed { bytes: slot_bytes })?;
        }
        if self.metrics.capacity() < count {
            let metric_bytes = checked_vec_bytes::<Metrics>(count, "candidate list metrics")?;
            self.metrics
                .try_reserve_exact(count - self.metrics.len())
                .map_err(|_| Error::ReserveFailed {
                    bytes: metric_bytes,
                })?;
        }
        if self.order.capacity() < count {
            let order_bytes = checked_vec_bytes::<usize>(count, "candidate list order")?;
            self.order
                .try_reserve_exact(count - self.order.len())
                .map_err(|_| Error::ReserveFailed { bytes: order_bytes })?;
        }

        let existing_slots = self.slots.len();
        let needs_staging = indices.iter().enumerate().any(|(pos, &idx)| {
            pos >= existing_slots
                || polys[idx].as_packed().len() > self.slots[pos].retained_capacity_bytes()
        });

        if !needs_staging {
            for (pos, &idx) in indices.iter().enumerate() {
                self.slots[pos].assign_packed(polys[idx].as_packed())?;
            }
            return Ok(());
        }

        let staged_count = indices
            .iter()
            .enumerate()
            .filter(|&(pos, &idx)| {
                pos >= existing_slots
                    || polys[idx].as_packed().len() > self.slots[pos].retained_capacity_bytes()
            })
            .count();
        let staged_bytes =
            checked_vec_bytes::<(usize, Polynomial<F>)>(staged_count, "candidate staging")?;
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(staged_count)
            .map_err(|_| Error::ReserveFailed {
                bytes: staged_bytes,
            })?;
        for (pos, &idx) in indices.iter().enumerate() {
            if pos >= existing_slots
                || polys[idx].as_packed().len() > self.slots[pos].retained_capacity_bytes()
            {
                let mut poly = Polynomial::<F>::zero();
                poly.assign_packed(polys[idx].as_packed())?;
                staged.push((pos, poly));
            }
        }

        // All allocations succeeded: apply in-capacity updates then swap/push staged slots.
        for (pos, &idx) in indices.iter().enumerate() {
            if pos < existing_slots
                && polys[idx].as_packed().len() <= self.slots[pos].retained_capacity_bytes()
            {
                self.slots[pos].assign_packed(polys[idx].as_packed())?;
            }
        }
        for (pos, poly) in staged {
            if pos < existing_slots {
                self.slots[pos] = poly;
            } else {
                debug_assert_eq!(pos, self.slots.len());
                self.slots.push(poly);
            }
        }
        Ok(())
    }
}

fn checked_vec_bytes<T>(elements: usize, resource: &'static str) -> Result<usize, Error> {
    let bytes = checked_mul(elements, core::mem::size_of::<T>(), resource)?;
    if bytes > isize::MAX as usize {
        return Err(Error::GeometryOverflow { resource });
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::{Elem, FieldElem, FiniteField};

    use super::*;
    use crate::list::ExactScore;

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn elem(v: u128) -> Elem<Gf8> {
        Elem::<Gf8>::from_index(v).expect("valid GF(2^8) index")
    }

    fn poly(coeffs: &[u128]) -> Polynomial<Gf8> {
        let elems: Vec<_> = coeffs.iter().copied().map(elem).collect();
        Polynomial::from_coefficients(&elems).expect("poly creation")
    }

    fn score(neg_logs: &[f32]) -> ExactScore {
        let mut s = ExactScore::ZERO;
        for &v in neg_logs {
            s.add_neg_log_f32(v);
        }
        s
    }

    #[test]
    fn with_capacity_rejects_overflow() {
        assert!(matches!(
            CandidateList::<Gf8>::with_capacity(usize::MAX, 4),
            Err(Error::GeometryOverflow { .. })
        ));
        assert!(matches!(
            CandidateList::<Gf8>::with_capacity(2, usize::MAX),
            Err(Error::GeometryOverflow { .. })
        ));
    }

    #[test]
    fn candidate_list_retains_slots_across_clear_and_commits() {
        let mut list = CandidateList::<Gf8>::with_capacity(4, 5).expect("with_capacity");
        assert_eq!(list.capacity(), 4);
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
        assert!(list.get(0).is_none());

        let polys = [poly(&[5, 1]), poly(&[2, 1]), poly(&[5, 0, 1])];
        list.commit_hard(&polys, &[0, 1, 2], &[2, 2, 1], CandidateOrder::Distance)
            .expect("commit_hard");
        assert_eq!(list.len(), 3);
        assert_eq!(list.capacity(), 4);

        let ordered: Vec<_> = list
            .iter()
            .map(|c| (c.polynomial().clone(), c.metrics()))
            .collect();
        // Distance 1 first (poly[2]), then distance 2 sorted canonically: [2, 1] before [5, 1].
        assert_eq!(
            ordered[0],
            (polys[2].clone(), Metrics::Hard { distance: 1 })
        );
        assert_eq!(
            ordered[1],
            (polys[1].clone(), Metrics::Hard { distance: 2 })
        );
        assert_eq!(
            ordered[2],
            (polys[0].clone(), Metrics::Hard { distance: 2 })
        );

        // Canonical ordering disregards distance.
        list.commit_hard(&polys, &[0, 1, 2], &[2, 2, 1], CandidateOrder::Canonical)
            .expect("commit_hard canonical");
        assert_eq!(list.get(0).unwrap().polynomial(), &polys[1]); // [2, 1]
        assert_eq!(list.get(1).unwrap().polynomial(), &polys[2]); // [5, 0, 1] -> degree 0 is 5, degree 1 is 0 vs 1
        assert_eq!(list.get(2).unwrap().polynomial(), &polys[0]); // [5, 1]

        // Clearing resets logical length while retaining slot capacity.
        list.clear();
        assert!(list.is_empty());
        assert_eq!(list.capacity(), 4);
        assert!(list.get(0).is_none());

        // Subsequent commit exceeding initial capacity & coefficient count grows cleanly.
        let big = [
            poly(&[1]),
            poly(&[2]),
            poly(&[3]),
            poly(&[4]),
            poly(&[1, 2, 3, 4, 5, 6, 7, 8]),
        ];
        list.commit_hard(
            &big,
            &[4, 3, 2, 1, 0],
            &[0, 1, 2, 3, 4],
            CandidateOrder::Canonical,
        )
        .expect("grow commit");
        assert_eq!(list.len(), 5);
        assert_eq!(list.capacity(), 5);
        assert_eq!(list.get(0).unwrap().polynomial(), &big[0]);
        assert_eq!(list.get(1).unwrap().polynomial(), &big[4]);
        assert_eq!(list.get(2).unwrap().polynomial(), &big[1]);
        assert_eq!(list.get(3).unwrap().polynomial(), &big[2]);
        assert_eq!(list.get(4).unwrap().polynomial(), &big[3]);

        // Empty commit clears logical count while preserving capacity and slot buffers.
        list.commit_hard(&big, &[], &[], CandidateOrder::Canonical)
            .expect("empty hard commit");
        assert!(list.is_empty());
        assert_eq!(list.capacity(), 5);
    }

    #[test]
    fn commit_soft_orders_by_likelihood_multiplicity_distance_then_canonical() {
        let polys = [poly(&[9]), poly(&[3]), poly(&[7]), poly(&[4]), poly(&[2])];
        let metrics = [
            // index 0: ll = -1.0, mult = 10, dist = 0, poly [9]
            Metrics::Soft {
                distance: 0,
                multiplicity_score: 10,
                likelihood: score(&[1.0]),
                certified: true,
            },
            // index 1: ll = -1.0, mult = 10, dist = 0, poly [3] -> beats index 0 canonically
            Metrics::Soft {
                distance: 0,
                multiplicity_score: 10,
                likelihood: score(&[1.0]),
                certified: true,
            },
            // index 2: ll = -0.5 (highest), mult = 2, dist = 3
            Metrics::Soft {
                distance: 3,
                multiplicity_score: 2,
                likelihood: score(&[0.5]),
                certified: false,
            },
            // index 3: ll = -1.0, mult = 12 (beats 10), dist = 4
            Metrics::Soft {
                distance: 4,
                multiplicity_score: 12,
                likelihood: score(&[1.0]),
                certified: true,
            },
            // index 4: ll = -1.0, mult = 10, dist = 1 (loses to dist = 0)
            Metrics::Soft {
                distance: 1,
                multiplicity_score: 10,
                likelihood: score(&[1.0]),
                certified: true,
            },
        ];

        let mut list = CandidateList::<Gf8>::with_capacity(5, 4).expect("with_capacity");
        list.commit_soft(&polys, &[0, 1, 2, 3, 4], &metrics)
            .expect("commit_soft");

        let ranked: Vec<_> = list.iter().map(|c| c.polynomial().clone()).collect();
        assert_eq!(
            ranked,
            [
                polys[2].clone(),
                polys[3].clone(),
                polys[1].clone(),
                polys[0].clone(),
                polys[4].clone()
            ]
        );
    }
}

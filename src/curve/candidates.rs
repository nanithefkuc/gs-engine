//! Reusable caller-owned candidate storage for AG curve list decoders.

use alloc::vec::Vec;
use core::cmp::Ordering;

use fgf::{Elem, FieldBuffer, FieldElem};
use funcfield::space::{Coordinates, RiemannRochSpace};

use crate::error::Error;
use crate::geometry::checked_mul;
use crate::gs::CandidateOrder;
use crate::list::Metrics;

/// One borrowed decoded AG candidate: canonical `L(G)` coordinates, evaluated
/// codeword `ev_D(f)`, and verification metrics.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a, F: FieldBuffer> {
    coordinates: &'a [Elem<F>],
    codeword: &'a [Elem<F>],
    metrics: Metrics,
}

impl<'a, F: FieldBuffer> Candidate<'a, F> {
    /// Canonical coordinates in the message space `L(G)`.
    #[must_use]
    pub const fn coordinates(&self) -> &'a [Elem<F>] {
        self.coordinates
    }

    /// Convert canonical coordinates into space-tagged [`Coordinates`] for `space`.
    ///
    /// # Panics
    ///
    /// Panics if `self.coordinates().len() != space.dimension()`.
    #[track_caller]
    #[must_use]
    pub fn to_coordinates(&self, space: &RiemannRochSpace<F>) -> Coordinates<F> {
        space.coordinates(self.coordinates)
    }

    /// Evaluated codeword `ev_D(f)` across the geometry's evaluation places.
    #[must_use]
    pub const fn codeword(&self) -> &'a [Elem<F>] {
        self.codeword
    }

    /// Verification/scoring metrics recorded for this candidate.
    #[must_use]
    pub const fn metrics(&self) -> Metrics {
        self.metrics
    }
}

/// Caller-owned reusable container of verified AG curve list-decoding candidates.
#[derive(Clone, Debug)]
pub struct CandidateList<F: FieldBuffer> {
    dimension: usize,
    code_length: usize,
    coords_buf: Vec<Elem<F>>,
    codewords_buf: Vec<Elem<F>>,
    metrics: Vec<Metrics>,
    order: Vec<usize>,
    len: usize,
    slot_capacity: usize,
}

impl<F: FieldBuffer> CandidateList<F> {
    /// Preallocate storage for up to `candidates` decoded codewords of dimension
    /// `dimension` and length `code_length`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn with_capacity(
        candidates: usize,
        dimension: usize,
        code_length: usize,
    ) -> Result<Self, Error> {
        let coord_elems = checked_mul(candidates, dimension, "curve candidate coordinates")?;
        let cw_elems = checked_mul(candidates, code_length, "curve candidate codewords")?;
        let coord_bytes = checked_vec_bytes::<Elem<F>>(coord_elems, "curve candidate coordinates")?;
        let cw_bytes = checked_vec_bytes::<Elem<F>>(cw_elems, "curve candidate codewords")?;
        let metric_bytes = checked_vec_bytes::<Metrics>(candidates, "curve candidate metrics")?;
        let order_bytes = checked_vec_bytes::<usize>(candidates, "curve candidate order")?;

        let mut coords_buf = Vec::new();
        coords_buf
            .try_reserve_exact(coord_elems)
            .map_err(|_| Error::ReserveFailed { bytes: coord_bytes })?;
        coords_buf.resize(coord_elems, Elem::<F>::ZERO);

        let mut codewords_buf = Vec::new();
        codewords_buf
            .try_reserve_exact(cw_elems)
            .map_err(|_| Error::ReserveFailed { bytes: cw_bytes })?;
        codewords_buf.resize(cw_elems, Elem::<F>::ZERO);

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
            dimension,
            code_length,
            coords_buf,
            codewords_buf,
            metrics,
            order,
            len: 0,
            slot_capacity: candidates,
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

    /// Retained candidate slot capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.slot_capacity
    }

    /// Clear logical candidate count to zero while preserving retained allocations.
    pub fn clear(&mut self) {
        self.len = 0;
        self.order.clear();
        self.metrics.clear();
    }

    /// Borrow candidate at sorted position `index`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<Candidate<'_, F>> {
        let slot = *self.order.get(..self.len)?.get(index)?;
        let c_off = slot * self.dimension;
        let w_off = slot * self.code_length;
        Some(Candidate {
            coordinates: &self.coords_buf[c_off..c_off + self.dimension],
            codeword: &self.codewords_buf[w_off..w_off + self.code_length],
            metrics: self.metrics[slot],
        })
    }

    /// Iterate candidates in rank/canonical order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Candidate<'_, F>> {
        self.order[..self.len].iter().map(|&slot| {
            let c_off = slot * self.dimension;
            let w_off = slot * self.code_length;
            Candidate {
                coordinates: &self.coords_buf[c_off..c_off + self.dimension],
                codeword: &self.codewords_buf[w_off..w_off + self.code_length],
                metrics: self.metrics[slot],
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_hard(
        &mut self,
        dimension: usize,
        code_length: usize,
        coords_flat: &[Elem<F>],
        codewords_flat: &[Elem<F>],
        indices: &[usize],
        distances: &[usize],
        order_mode: CandidateOrder,
    ) -> Result<(), Error> {
        let count = indices.len();
        self.ensure_capacity_transactional(count, dimension, code_length)?;

        for (slot, &idx) in indices.iter().enumerate() {
            let src_c = idx * dimension;
            let dst_c = slot * dimension;
            self.coords_buf[dst_c..dst_c + dimension]
                .copy_from_slice(&coords_flat[src_c..src_c + dimension]);
            let src_w = idx * code_length;
            let dst_w = slot * code_length;
            self.codewords_buf[dst_w..dst_w + code_length]
                .copy_from_slice(&codewords_flat[src_w..src_w + code_length]);
        }
        self.metrics.clear();
        for &distance in distances {
            self.metrics.push(Metrics::Hard { distance });
        }
        self.order.clear();
        self.order.extend(0..count);

        match order_mode {
            CandidateOrder::Canonical => {
                self.order[..count].sort_unstable_by(|&a, &b| {
                    compare_coord_slices(
                        &self.coords_buf[a * dimension..(a + 1) * dimension],
                        &self.coords_buf[b * dimension..(b + 1) * dimension],
                    )
                });
            }
            CandidateOrder::Distance => {
                self.order[..count].sort_unstable_by(|&a, &b| {
                    let Metrics::Hard { distance: dist_a } = self.metrics[a] else {
                        unreachable!("commit_hard writes Metrics::Hard");
                    };
                    let Metrics::Hard { distance: dist_b } = self.metrics[b] else {
                        unreachable!("commit_hard writes Metrics::Hard");
                    };
                    dist_a.cmp(&dist_b).then_with(|| {
                        compare_coord_slices(
                            &self.coords_buf[a * dimension..(a + 1) * dimension],
                            &self.coords_buf[b * dimension..(b + 1) * dimension],
                        )
                    })
                });
            }
        }
        self.len = count;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_soft(
        &mut self,
        dimension: usize,
        code_length: usize,
        coords_flat: &[Elem<F>],
        codewords_flat: &[Elem<F>],
        indices: &[usize],
        metrics: &[Metrics],
    ) -> Result<(), Error> {
        let count = indices.len();
        self.ensure_capacity_transactional(count, dimension, code_length)?;

        for (slot, &idx) in indices.iter().enumerate() {
            let src_c = idx * dimension;
            let dst_c = slot * dimension;
            self.coords_buf[dst_c..dst_c + dimension]
                .copy_from_slice(&coords_flat[src_c..src_c + dimension]);
            let src_w = idx * code_length;
            let dst_w = slot * code_length;
            self.codewords_buf[dst_w..dst_w + code_length]
                .copy_from_slice(&codewords_flat[src_w..src_w + code_length]);
        }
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
                unreachable!("commit_soft writes Metrics::Soft");
            };
            let Metrics::Soft {
                distance: dist_b,
                multiplicity_score: mult_b,
                likelihood: score_b,
                ..
            } = self.metrics[b]
            else {
                unreachable!("commit_soft writes Metrics::Soft");
            };
            score_b
                .cmp(&score_a)
                .then_with(|| mult_b.cmp(&mult_a))
                .then_with(|| dist_a.cmp(&dist_b))
                .then_with(|| {
                    compare_coord_slices(
                        &self.coords_buf[a * dimension..(a + 1) * dimension],
                        &self.coords_buf[b * dimension..(b + 1) * dimension],
                    )
                })
        });
        self.len = count;
        Ok(())
    }

    fn ensure_capacity_transactional(
        &mut self,
        count: usize,
        dimension: usize,
        code_length: usize,
    ) -> Result<(), Error> {
        let need_coords = checked_mul(count, dimension, "curve candidate coordinates")?;
        let need_cw = checked_mul(count, code_length, "curve candidate codewords")?;
        let fast_path = self.dimension == dimension
            && self.code_length == code_length
            && self.slot_capacity >= count
            && self.coords_buf.len() >= need_coords
            && self.codewords_buf.len() >= need_cw
            && self.metrics.capacity() >= count
            && self.order.capacity() >= count;
        if fast_path {
            return Ok(());
        }

        let target_slots = if self.dimension == dimension && self.code_length == code_length {
            self.slot_capacity.max(count)
        } else {
            count
        };
        let staged = Self::with_capacity(target_slots, dimension, code_length)?;
        *self = staged;
        Ok(())
    }
}

pub(crate) fn compare_coord_slices<F: FieldBuffer>(
    left: &[Elem<F>],
    right: &[Elem<F>],
) -> Ordering {
    for (a, b) in left.iter().zip(right.iter()) {
        let ord = a.to_index().cmp(&b.to_index());
        if ord != Ordering::Equal {
            return ord;
        }
    }
    left.len().cmp(&right.len())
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
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::Polynomial as BinPoly;
    use fgf::{Elem, FieldElem, FiniteField};

    use super::*;
    use crate::list::ExactScore;

    type Gf4 = FiniteField<2, 2, BinPoly<0b111>>;

    fn e(v: u128) -> Elem<Gf4> {
        Elem::<Gf4>::from_index(v).unwrap()
    }

    fn score(neg_logs: &[f32]) -> ExactScore {
        let mut s = ExactScore::ZERO;
        for &v in neg_logs {
            s.add_neg_log_f32(v);
        }
        s
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn curve_candidate_list_hard_soft_ordering_growth_and_overflow() {
        assert!(matches!(
            CandidateList::<Gf4>::with_capacity(usize::MAX, 2, 4),
            Err(Error::GeometryOverflow { .. })
        ));
        assert!(matches!(
            CandidateList::<Gf4>::with_capacity(2, usize::MAX, 4),
            Err(Error::GeometryOverflow { .. })
        ));

        let mut list = CandidateList::<Gf4>::with_capacity(2, 2, 3).unwrap();
        assert_eq!(list.capacity(), 2);
        assert!(list.is_empty());
        assert!(format!("{list:?}").contains("CandidateList"));

        // Commit 3 candidates (exceeds initial capacity 2 -> triggers transactional staging).
        let coords = vec![
            e(2),
            e(1), // 0
            e(1),
            e(3), // 1
            e(1),
            e(2), // 2
        ];
        let cws = vec![
            e(0),
            e(0),
            e(0), // 0
            e(1),
            e(1),
            e(1), // 1
            e(2),
            e(2),
            e(2), // 2
        ];
        list.commit_hard(
            2,
            3,
            &coords,
            &cws,
            &[0, 1, 2],
            &[2, 2, 1],
            CandidateOrder::Distance,
        )
        .unwrap();
        assert_eq!(list.len(), 3);
        assert!(list.capacity() >= 3);
        // Distance 1 first (slot 2), then distance 2 sorted canonically: [1, 3] before [2, 1].
        assert_eq!(list.get(0).unwrap().coordinates(), &[e(1), e(2)]);
        assert_eq!(list.get(1).unwrap().coordinates(), &[e(1), e(3)]);
        assert_eq!(list.get(2).unwrap().coordinates(), &[e(2), e(1)]);

        // Canonical ordering ignores distance.
        list.commit_hard(
            2,
            3,
            &coords,
            &cws,
            &[0, 1, 2],
            &[0, 5, 3],
            CandidateOrder::Canonical,
        )
        .unwrap();
        assert_eq!(list.get(0).unwrap().coordinates(), &[e(1), e(2)]);
        assert_eq!(list.get(1).unwrap().coordinates(), &[e(1), e(3)]);
        assert_eq!(list.get(2).unwrap().coordinates(), &[e(2), e(1)]);

        // Soft ordering: likelihood -> multiplicity_score -> distance -> canonical coords.
        let soft_coords = vec![
            e(3),
            e(0), // 0: ll=-1.0, mult=5, dist=1
            e(1),
            e(0), // 1: ll=-1.0, mult=5, dist=1 -> beats 0 canonically
            e(2),
            e(0), // 2: ll=-0.5, mult=1, dist=3 -> highest likelihood
            e(0),
            e(1), // 3: ll=-1.0, mult=7, dist=2 -> beats mult=5
            e(0),
            e(2), // 4: ll=-1.0, mult=5, dist=0 -> beats dist=1
        ];
        let soft_cws = vec![e(0); 5 * 3];
        let soft_metrics = [
            Metrics::Soft {
                distance: 1,
                multiplicity_score: 5,
                likelihood: score(&[1.0]),
                certified: true,
            },
            Metrics::Soft {
                distance: 1,
                multiplicity_score: 5,
                likelihood: score(&[1.0]),
                certified: true,
            },
            Metrics::Soft {
                distance: 3,
                multiplicity_score: 1,
                likelihood: score(&[0.5]),
                certified: false,
            },
            Metrics::Soft {
                distance: 2,
                multiplicity_score: 7,
                likelihood: score(&[1.0]),
                certified: true,
            },
            Metrics::Soft {
                distance: 0,
                multiplicity_score: 5,
                likelihood: score(&[1.0]),
                certified: true,
            },
        ];
        list.commit_soft(
            2,
            3,
            &soft_coords,
            &soft_cws,
            &[0, 1, 2, 3, 4],
            &soft_metrics,
        )
        .unwrap();
        let cloned = list.clone();
        let ranked: Vec<Vec<Elem<Gf4>>> = cloned.iter().map(|c| c.coordinates().to_vec()).collect();
        assert_eq!(
            ranked,
            vec![
                vec![e(2), e(0)],
                vec![e(0), e(1)],
                vec![e(0), e(2)],
                vec![e(1), e(0)],
                vec![e(3), e(0)],
            ]
        );

        // Changing (dimension, code_length) reallocates cleanly.
        let c1 = vec![e(1)];
        let w1 = vec![e(2), e(3)];
        list.commit_hard(1, 2, &c1, &w1, &[0], &[0], CandidateOrder::Canonical)
            .unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list.get(0).unwrap().codeword(), &[e(2), e(3)]);

        list.clear();
        assert!(list.is_empty());
        assert!(list.get(0).is_none());
    }
}

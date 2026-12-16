//! Sparse canonical CSR multiplicity matrices and validated borrowed views.

use alloc::vec::Vec;
use core::cmp::Ordering;

use fgf::{Elem, FieldBuffer, FieldElem};

use crate::error::Error;
use crate::geometry::{checked_add, checked_triangular};

/// One `(symbol, multiplicity)` Hasse constraint entry at an evaluation point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiplicity<F: FieldBuffer> {
    /// Target field symbol `y`.
    pub symbol: Elem<F>,
    /// Positive interpolation multiplicity `m`.
    pub multiplicity: usize,
}

/// Validated canonical CSR view of coordinate-indexed `(symbol, multiplicity)` constraints.
///
/// Within each coordinate row:
/// - `entries` are strictly sorted by canonical [`FieldElem::to_index`] (no duplicates),
/// - all stored multiplicities are strictly positive (zero multiplicities are omitted),
/// - empty coordinate rows are valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixView<'a, F: FieldBuffer> {
    offsets: &'a [usize],
    entries: &'a [Multiplicity<F>],
    cost: usize,
    sum: usize,
}

impl<'a, F: FieldBuffer> MatrixView<'a, F> {
    /// Validate CSR `offsets` (len `rows + 1`) and `entries` into a checked view.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DuplicateSymbol`] if any coordinate contains duplicate symbols,
    /// or [`Error::GeometryOverflow`] if cumulative cost or sum overflows `usize`.
    ///
    /// # Panics
    ///
    /// Panics if `offsets` is empty, `offsets[0] != 0`, `offsets` is non-monotone,
    /// `*offsets.last() != entries.len()`, any entry has multiplicity `0`, or entries
    /// within a row are not ordered ascending by `symbol.to_index()`.
    #[track_caller]
    pub fn new(offsets: &'a [usize], entries: &'a [Multiplicity<F>]) -> Result<Self, Error> {
        assert!(
            !offsets.is_empty(),
            "MatrixView::new: offsets must be nonempty"
        );
        assert_eq!(offsets[0], 0, "MatrixView::new: offsets[0] must be 0");
        for window in offsets.windows(2) {
            assert!(
                window[0] <= window[1],
                "MatrixView::new: offsets are not monotone ({} > {})",
                window[0],
                window[1]
            );
        }
        let expected_len = *offsets.last().expect("offsets checked nonempty");
        assert_eq!(
            expected_len,
            entries.len(),
            "MatrixView::new: final offset {expected_len} does not match entries length {}",
            entries.len()
        );

        let mut cost = 0usize;
        let mut sum = 0usize;
        for (row_idx, window) in offsets.windows(2).enumerate() {
            let row = &entries[window[0]..window[1]];
            let mut prev_idx: Option<u128> = None;
            for entry in row {
                assert!(
                    entry.multiplicity != 0,
                    "MatrixView::new: zero multiplicity at coordinate {row_idx}"
                );
                let sym_idx = entry.symbol.to_index();
                if let Some(prev) = prev_idx {
                    match sym_idx.cmp(&prev) {
                        Ordering::Equal => {
                            return Err(Error::DuplicateSymbol {
                                coordinate: row_idx,
                            });
                        }
                        Ordering::Less => {
                            panic!(
                                "MatrixView::new: entries not sorted ascending at coordinate {row_idx} ({sym_idx} < {prev})"
                            );
                        }
                        Ordering::Greater => {}
                    }
                }
                prev_idx = Some(sym_idx);

                sum = checked_add(sum, entry.multiplicity, "multiplicity sum")?;
                let entry_cost = checked_triangular(entry.multiplicity, "multiplicity cost")?;
                cost = checked_add(cost, entry_cost, "multiplicity cost")?;
            }
        }

        Ok(Self {
            offsets,
            entries,
            cost,
            sum,
        })
    }

    #[allow(dead_code)]
    pub(crate) const fn new_validated(
        offsets: &'a [usize],
        entries: &'a [Multiplicity<F>],
        cost: usize,
        sum: usize,
    ) -> Self {
        Self {
            offsets,
            entries,
            cost,
            sum,
        }
    }

    /// Number of coordinate rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Flat validated CSR entries across all rows.
    #[must_use]
    pub const fn entries(&self) -> &'a [Multiplicity<F>] {
        self.entries
    }

    /// Nonzero constraints at coordinate `index`, or `None` if `index >= rows()`.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<&'a [Multiplicity<F>]> {
        let &start = self.offsets.get(index)?;
        let &end = self.offsets.get(index + 1)?;
        self.entries.get(start..end)
    }

    /// Total number of linear Hasse equations `sum m*(m+1)/2`.
    #[must_use]
    pub const fn cost(&self) -> usize {
        self.cost
    }

    /// Total sum of multiplicities `sum m`.
    #[must_use]
    pub const fn sum(&self) -> usize {
        self.sum
    }

    /// Maximum multiplicity among all nonzero entries, or `0` if empty.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn max_multiplicity(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.multiplicity)
            .max()
            .unwrap_or(0)
    }

    /// Count of coordinate rows containing at least one nonzero entry.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn active_rows(&self) -> usize {
        self.offsets
            .windows(2)
            .filter(|window| window[0] < window[1])
            .count()
    }

    /// Return `Some(m)` if `rows() > 0` and every coordinate row has one entry of multiplicity `m`.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn is_uniform(&self) -> Option<usize> {
        let rows = self.rows();
        if rows == 0 || self.entries.len() != rows {
            return None;
        }
        for window in self.offsets.windows(2) {
            if window[1] - window[0] != 1 {
                return None;
            }
        }
        let first = self.entries.first()?.multiplicity;
        self.entries
            .iter()
            .all(|entry| entry.multiplicity == first)
            .then_some(first)
    }
}

/// Caller-owned reusable sparse multiplicity matrix in canonical CSR layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiplicityMatrix<F: FieldBuffer> {
    offsets: Vec<usize>,
    entries: Vec<Multiplicity<F>>,
    cost: usize,
    sum: usize,
}

impl<F: FieldBuffer> MultiplicityMatrix<F> {
    /// Allocate reusable storage for up to `rows` coordinates and `entries` nonzero terms.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] if storage cannot be reserved.
    pub fn with_capacity(rows: usize, entries: usize) -> Result<Self, Error> {
        let offset_len = rows.checked_add(1).ok_or(Error::GeometryOverflow {
            resource: "multiplicity matrix row offsets",
        })?;
        let offset_bytes = offset_len
            .checked_mul(core::mem::size_of::<usize>())
            .ok_or(Error::GeometryOverflow {
                resource: "multiplicity matrix row offsets",
            })?;
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(offset_len)
            .map_err(|_| Error::ReserveFailed {
                bytes: offset_bytes,
            })?;
        offsets.resize(offset_len, 0);

        let entry_bytes = entries
            .checked_mul(core::mem::size_of::<Multiplicity<F>>())
            .ok_or(Error::GeometryOverflow {
                resource: "multiplicity matrix entries",
            })?;
        let mut entry_buf = Vec::new();
        entry_buf
            .try_reserve_exact(entries)
            .map_err(|_| Error::ReserveFailed { bytes: entry_bytes })?;
        Ok(Self {
            offsets,
            entries: entry_buf,
            cost: 0,
            sum: 0,
        })
    }

    /// Clone a validated [`MatrixView`] into owned storage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn from_view(view: MatrixView<'_, F>) -> Result<Self, Error> {
        let mut out = Self::with_capacity(view.rows(), view.entries().len())?;
        out.offsets.copy_from_slice(view.offsets);
        out.entries.extend_from_slice(view.entries);
        out.cost = view.cost;
        out.sum = view.sum;
        Ok(out)
    }

    /// Borrow an immutable validated view of this matrix.
    #[must_use]
    pub fn as_view(&self) -> MatrixView<'_, F> {
        MatrixView {
            offsets: &self.offsets,
            entries: &self.entries,
            cost: self.cost,
            sum: self.sum,
        }
    }

    /// Reset row counts and entries while preserving retained heap allocations.
    pub fn clear(&mut self) {
        self.offsets.fill(0);
        self.entries.clear();
        self.cost = 0;
        self.sum = 0;
    }

    /// Retained nonzero-entry slot capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    #[allow(dead_code)]
    pub(crate) fn raw_buffers_mut(
        &mut self,
        rows: usize,
    ) -> (
        &mut Vec<usize>,
        &mut Vec<Multiplicity<F>>,
        &mut usize,
        &mut usize,
    ) {
        self.offsets.resize(rows + 1, 0);
        self.entries.clear();
        self.cost = 0;
        self.sum = 0;
        (
            &mut self.offsets,
            &mut self.entries,
            &mut self.cost,
            &mut self.sum,
        )
    }
}

#[cfg(test)]
mod tests {
    use fgf::{
        Elem, FiniteField,
        binary::{AES, Polynomial as BinPoly},
    };

    use super::{MatrixView, Multiplicity, MultiplicityMatrix};
    use crate::error::Error;

    type Gf8 = FiniteField<2, 8, BinPoly<AES>>;

    fn gf8(value: u8) -> Elem<Gf8> {
        Elem::<Gf8>::from_raw(value)
    }

    fn entry(symbol: u8, multiplicity: usize) -> Multiplicity<Gf8> {
        Multiplicity {
            symbol: gf8(symbol),
            multiplicity,
        }
    }

    #[test]
    fn empty_and_all_empty_rows_are_valid_nonuniform() {
        let view = MatrixView::<Gf8>::new(&[0], &[]).unwrap();
        assert_eq!(view.rows(), 0);
        assert_eq!(view.entries().len(), 0);
        assert_eq!(view.cost(), 0);
        assert_eq!(view.sum(), 0);
        assert_eq!(view.max_multiplicity(), 0);
        assert_eq!(view.active_rows(), 0);
        assert_eq!(view.is_uniform(), None);
        assert_eq!(view.row(0), None);

        let empty_rows = MatrixView::<Gf8>::new(&[0, 0, 0], &[]).unwrap();
        assert_eq!(empty_rows.rows(), 2);
        assert_eq!(empty_rows.active_rows(), 0);
        assert_eq!(empty_rows.is_uniform(), None);
        assert_eq!(empty_rows.row(0), Some(&[][..]));
        assert_eq!(empty_rows.row(1), Some(&[][..]));
        assert_eq!(empty_rows.row(2), None);
    }

    #[test]
    fn uniform_and_nonuniform_views_compute_exact_stats_and_helpers() {
        let uniform_entries = [entry(1, 3), entry(7, 3), entry(2, 3)];
        let uniform = MatrixView::<Gf8>::new(&[0, 1, 2, 3], &uniform_entries).unwrap();
        assert_eq!(uniform.rows(), 3);
        assert_eq!(uniform.sum(), 9);
        assert_eq!(uniform.cost(), 18);
        assert_eq!(uniform.max_multiplicity(), 3);
        assert_eq!(uniform.active_rows(), 3);
        assert_eq!(uniform.is_uniform(), Some(3));

        // Same entries length as rows, but one row has 2 entries and one row is empty.
        let skewed_entries = [entry(1, 3), entry(7, 3)];
        let skewed = MatrixView::<Gf8>::new(&[0, 2, 2], &skewed_entries).unwrap();
        assert_eq!(skewed.active_rows(), 1);
        assert_eq!(skewed.is_uniform(), None);

        // Differing multiplicities across 1-entry rows.
        let diff_entries = [entry(1, 3), entry(7, 2)];
        let diff = MatrixView::<Gf8>::new(&[0, 1, 2], &diff_entries).unwrap();
        assert_eq!(diff.sum(), 5);
        assert_eq!(diff.cost(), 6 + 3);
        assert_eq!(diff.max_multiplicity(), 3);
        assert_eq!(diff.is_uniform(), None);

        // Multi-symbol row plus empty row.
        let mixed_entries = [entry(2, 1), entry(5, 4), entry(0, 2)];
        let mixed = MatrixView::<Gf8>::new(&[0, 2, 2, 3], &mixed_entries).unwrap();
        assert_eq!(mixed.rows(), 3);
        assert_eq!(mixed.sum(), 7);
        assert_eq!(mixed.cost(), 1 + 10 + 3);
        assert_eq!(mixed.max_multiplicity(), 4);
        assert_eq!(mixed.active_rows(), 2);
        assert_eq!(mixed.is_uniform(), None);
        assert_eq!(mixed.row(0), Some(&mixed_entries[0..2]));
        assert_eq!(mixed.row(1), Some(&[][..]));
        assert_eq!(mixed.row(2), Some(&mixed_entries[2..3]));

        let mut owned = MultiplicityMatrix::from_view(mixed).unwrap();
        assert_eq!(owned.as_view(), mixed);
        owned.clear();
        assert_eq!(owned.as_view().sum(), 0);
        assert_eq!(owned.as_view().cost(), 0);
        assert!(owned.capacity() >= 3);
    }

    #[test]
    fn duplicate_symbol_and_overflow_return_expected_errors() {
        let dup_entries = [entry(1, 2), entry(5, 1), entry(5, 3)];
        assert_eq!(
            MatrixView::<Gf8>::new(&[0, 1, 3], &dup_entries),
            Err(Error::DuplicateSymbol { coordinate: 1 })
        );

        let single_cost_overflow = [entry(1, usize::MAX)];
        assert_eq!(
            MatrixView::<Gf8>::new(&[0, 1], &single_cost_overflow),
            Err(Error::GeometryOverflow {
                resource: "multiplicity cost",
            })
        );

        let half_pow2 = 1usize << (usize::BITS / 2);
        let accum_cost_overflow = [entry(1, half_pow2), entry(2, half_pow2)];
        assert_eq!(
            MatrixView::<Gf8>::new(&[0, 2], &accum_cost_overflow),
            Err(Error::GeometryOverflow {
                resource: "multiplicity cost",
            })
        );
    }

    #[test]
    #[should_panic(expected = "offsets must be nonempty")]
    fn panics_on_empty_offsets() {
        let _ = MatrixView::<Gf8>::new(&[], &[]);
    }

    #[test]
    #[should_panic(expected = "offsets[0] must be 0")]
    fn panics_on_nonzero_first_offset() {
        let _ = MatrixView::<Gf8>::new(&[1, 1], &[]);
    }

    #[test]
    #[should_panic(expected = "not monotone")]
    fn panics_on_non_monotone_offsets() {
        let entries = [entry(1, 1)];
        let _ = MatrixView::<Gf8>::new(&[0, 1, 0], &entries);
    }

    #[test]
    #[should_panic(expected = "does not match entries length")]
    fn panics_on_mismatched_final_offset() {
        let entries = [entry(1, 1), entry(2, 1)];
        let _ = MatrixView::<Gf8>::new(&[0, 1], &entries);
    }

    #[test]
    #[should_panic(expected = "zero multiplicity")]
    fn panics_on_zero_multiplicity() {
        let entries = [entry(1, 0)];
        let _ = MatrixView::<Gf8>::new(&[0, 1], &entries);
    }

    #[test]
    #[should_panic(expected = "not sorted ascending")]
    fn panics_on_unsorted_row_entries() {
        let entries = [entry(9, 1), entry(2, 1)];
        let _ = MatrixView::<Gf8>::new(&[0, 2], &entries);
    }
}

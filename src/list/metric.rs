//! Exact log-likelihood scores and candidate evaluation metrics.

use core::cmp::Ordering;

/// Exact nonnegative 384-bit negative log-likelihood discrepancy magnitude in units of `2^-149`.
///
/// Public [`Ord`] and [`PartialOrd`] order candidates by log-likelihood (greater is better,
/// i.e., smaller discrepancy magnitude ranks higher), matching `softmetric` log-likelihood conventions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ExactScore {
    neg_magnitude: [u64; 6],
}

impl ExactScore {
    /// Zero log-likelihood discrepancy (highest possible normalized log-likelihood, `0.0`).
    pub(crate) const ZERO: Self = Self {
        neg_magnitude: [0; 6],
    };

    pub(crate) fn add_neg_log_f32(&mut self, neg_log: f32) {
        if neg_log == 0.0 {
            return;
        }
        debug_assert!(neg_log.is_finite() && neg_log > 0.0);
        let bits = neg_log.to_bits();
        let exp = ((bits >> 23) & 0xff) as usize;
        let frac = bits & 0x7f_ffff;
        let (mantissa, shift) = if exp == 0 {
            (u64::from(frac), 0usize)
        } else {
            (u64::from((1_u32 << 23) | frac), exp - 1)
        };
        let word = shift / 64;
        let bit = shift % 64;
        self.add_limb_at(word, mantissa << bit);
        if bit > 0 {
            self.add_limb_at(word + 1, mantissa >> (64 - bit));
        }
    }

    fn add_limb_at(&mut self, idx: usize, value: u64) {
        if value == 0 {
            return;
        }
        debug_assert!(idx < 6, "ExactScore limb index out of bounds");
        let (sum, mut carry) = self.neg_magnitude[idx].overflowing_add(value);
        self.neg_magnitude[idx] = sum;
        let mut cursor = idx + 1;
        while carry && cursor < 6 {
            let (next_sum, next_carry) = self.neg_magnitude[cursor].overflowing_add(1);
            self.neg_magnitude[cursor] = next_sum;
            carry = next_carry;
            cursor += 1;
        }
        debug_assert!(!carry, "ExactScore overflowed 384 bits");
    }

    /// Approximate signed nonpositive log-likelihood value for display or inspection.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn as_f64(&self) -> f64 {
        let mut value = 0.0_f64;
        for &limb in self.neg_magnitude.iter().rev() {
            value = value * 18_446_744_073_709_551_616.0_f64 + (limb as f64);
        }
        if value == 0.0 {
            return 0.0;
        }
        let scale = f64::from_bits((1023_u64 - 149) << 52);
        -(value * scale)
    }
}

impl Ord for ExactScore {
    fn cmp(&self, other: &Self) -> Ordering {
        // Greater log-likelihood corresponds to smaller discrepancy magnitude: compare MSB-first reversed.
        for (&a, &b) in self
            .neg_magnitude
            .iter()
            .rev()
            .zip(other.neg_magnitude.iter().rev())
        {
            match b.cmp(&a) {
                Ordering::Equal => {}
                non_eq => return non_eq,
            }
        }
        Ordering::Equal
    }
}

impl PartialOrd for ExactScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Verification and scoring metrics attached to a decoded candidate polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Metrics {
    /// Hard-decision Guruswami–Sudan metric.
    Hard {
        /// Hamming distance from the received word over active coordinates.
        distance: usize,
    },
    /// Soft-decision Kötter–Vardy metric.
    Soft {
        /// Hamming distance against hard-decision maximum symbols on active informative coordinates.
        distance: usize,
        /// Exact weighted multiplicity score `S_M(f)` on the active multiplicity matrix.
        multiplicity_score: usize,
        /// Exact 6-limb coordinate log-likelihood sum.
        likelihood: ExactScore,
        /// Whether `multiplicity_score > weighted_degree` strictly guarantees list membership.
        certified: bool,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_score_handles_zero_and_neg_zero() {
        let mut score = ExactScore::ZERO;
        score.add_neg_log_f32(0.0);
        score.add_neg_log_f32(-0.0);
        assert_eq!(score, ExactScore::ZERO);
        assert_eq!(score.as_f64().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn exact_score_carries_across_all_limbs_and_orders_correctly() {
        // 2^-149 is 1 ULP in limb[0].
        let tiny = f32::from_bits(1);
        let mut a = ExactScore::ZERO;
        a.add_neg_log_f32(tiny);
        assert_eq!(a.neg_magnitude, [1, 0, 0, 0, 0, 0]);
        assert!(a < ExactScore::ZERO);
        assert_eq!(a.as_f64().to_bits(), (-f64::from(tiny)).to_bits());

        // Force carry across limbs 0 -> 1 -> 2 -> 3 -> 4 -> 5.
        let mut carry = ExactScore {
            neg_magnitude: [u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, 0],
        };
        carry.add_neg_log_f32(tiny);
        assert_eq!(carry.neg_magnitude, [0, 0, 0, 0, 0, 1]);
        assert!(carry < a);

        // Exact discrimination beyond f64 significand precision:
        // 2.0 vs 2.0 + 2^-149 collapse to identical f64 values, yet ExactScore preserves order.
        let mut two = ExactScore::ZERO;
        two.add_neg_log_f32(1.0);
        two.add_neg_log_f32(1.0);
        let mut two_plus_tiny = two;
        two_plus_tiny.add_neg_log_f32(tiny);

        assert_eq!(two.as_f64().to_bits(), (-2.0_f64).to_bits());
        assert_eq!(two_plus_tiny.as_f64().to_bits(), two.as_f64().to_bits());
        assert!(two > two_plus_tiny);

        // Verify extreme normalized f32::MAX additions never overflow 6 limbs.
        let mut huge = ExactScore::ZERO;
        for _ in 0..8 {
            huge.add_neg_log_f32(f32::MAX);
        }
        assert!(huge < two_plus_tiny);
        assert!(huge.as_f64().is_finite() && huge.as_f64() < 0.0);
    }

    #[test]
    fn exact_score_matches_f64_across_normal_and_subnormal_values() {
        let samples = [
            f32::from_bits(1),
            f32::from_bits(0x0040_0000),
            f32::MIN_POSITIVE,
            0.125_f32,
            0.5_f32,
            1.0_f32,
            3.75_f32,
            1024.5_f32,
        ];
        let mut score = ExactScore::ZERO;
        let mut sum_f64 = 0.0_f64;
        for &x in &samples {
            score.add_neg_log_f32(x);
            sum_f64 -= f64::from(x);
        }
        assert_eq!(score.as_f64().to_bits(), sum_f64.to_bits());
    }
}

//! Internal evaluation-domain geometry, binary AFFT capability, and NTT coset plans.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::any::Any;
use core::panic::AssertUnwindSafe;

use butterfly_fft::basis::{conversion_scratch_elements, monomial_to_novel_bytes_scratch};
use butterfly_fft::ntt::{NttPlan, NttScratch};
use butterfly_fft::transform::TransformPlan;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::eval::{DomainScratch, EvaluationDomain, TransformScratch};
use poly_ring::poly::Polynomial;

use crate::error::Error;
use crate::geometry::checked_mul;

/// Erased binary transform & bounded embedded-subspace scoring capability.
pub(crate) trait BinaryCap<F: FieldBuffer>: core::fmt::Debug + Send + Sync {
    fn clone_box(&self) -> Box<dyn BinaryCap<F>>;
    #[allow(dead_code)]
    fn as_any(&self) -> &dyn Any;
    fn evaluate_batch_into(
        &self,
        candidates: &[Polynomial<F>],
        domain_len: usize,
        domain_vanishing: &Polynomial<F>,
        scratch: &mut GeometryScratch<F>,
        out: &mut Vec<Elem<F>>,
    ) -> Result<bool, Error>;
}

#[derive(Clone, Debug)]
struct BinaryCapImpl<F: BinaryField + FieldBuffer> {
    plan: Option<TransformPlan<F>>,
    embed_plan: Option<TransformPlan<F>>,
    gather_indices: Vec<usize>,
    embed_vanishing_packed: Vec<u8>,
}

impl<F: BinaryField + FieldBuffer> BinaryCap<F> for BinaryCapImpl<F> {
    fn clone_box(&self) -> Box<dyn BinaryCap<F>> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn evaluate_batch_into(
        &self,
        candidates: &[Polynomial<F>],
        domain_len: usize,
        domain_vanishing: &Polynomial<F>,
        scratch: &mut GeometryScratch<F>,
        out: &mut Vec<Elem<F>>,
    ) -> Result<bool, Error> {
        let (active_plan, gather) = if let Some(plan) = &self.plan {
            (plan, None)
        } else if let Some(embed_plan) = &self.embed_plan {
            (embed_plan, Some(self.gather_indices.as_slice()))
        } else {
            return Ok(false);
        };

        let c_count = candidates.len();
        let m = active_plan.size();
        let row_len = checked_mul(c_count, F::BYTES, "binary batch evaluation row")?;
        let total_bytes = checked_mul(m, row_len, "binary batch evaluation buffer")?;
        let conv_elems = conversion_scratch_elements(m);
        let conv_bytes = checked_mul(conv_elems, row_len, "binary batch conversion scratch")?;

        ensure_vec_len(
            &mut scratch.batch_rows,
            total_bytes,
            0,
            "binary batch evaluation buffer",
        )?;
        scratch.batch_rows[..total_bytes].fill(0);
        ensure_vec_len(
            &mut scratch.batch_conv,
            conv_bytes,
            0,
            "binary batch conversion scratch",
        )?;

        if gather.is_some() && candidates.iter().any(|p| p.coefficient_count() > m) {
            scratch
                .rem_divisor
                .assign_packed(&self.embed_vanishing_packed)?;
        }

        for (c, candidate) in candidates.iter().enumerate() {
            let poly_ref = if candidate.coefficient_count() > m {
                let divisor = if gather.is_some() {
                    &scratch.rem_divisor
                } else {
                    domain_vanishing
                };
                candidate.div_rem_into(divisor, &mut scratch.rem_quot, &mut scratch.rem_rem)?;
                &scratch.rem_rem
            } else {
                candidate
            };
            let deg_count = poly_ref.coefficient_count().min(m);
            let packed = poly_ref.as_packed();
            let lane_off = c * F::BYTES;
            for deg in 0..deg_count {
                let src_off = deg * F::BYTES;
                let dst_off = deg * row_len + lane_off;
                scratch.batch_rows[dst_off..dst_off + F::BYTES]
                    .copy_from_slice(&packed[src_off..src_off + F::BYTES]);
            }
        }

        monomial_to_novel_bytes_scratch::<F>(
            &mut scratch.batch_rows[..total_bytes],
            row_len,
            active_plan,
            &mut scratch.batch_conv[..conv_bytes],
        );
        active_plan.forward_bytes(&mut scratch.batch_rows[..total_bytes], row_len);

        let total_out = checked_mul(c_count, domain_len, "binary batch evaluation outputs")?;
        reserve_exact_clear(out, total_out, "binary batch evaluation outputs")?;
        if let Some(indices) = gather {
            for c in 0..c_count {
                let lane_off = c * F::BYTES;
                for &pt_idx in indices {
                    let offset = pt_idx * row_len + lane_off;
                    out.push(F::decode(&scratch.batch_rows[offset..offset + F::BYTES]));
                }
            }
        } else {
            debug_assert_eq!(domain_len, m);
            for c in 0..c_count {
                let lane_off = c * F::BYTES;
                for pt_idx in 0..domain_len {
                    let offset = pt_idx * row_len + lane_off;
                    out.push(F::decode(&scratch.batch_rows[offset..offset + F::BYTES]));
                }
            }
        }
        Ok(true)
    }
}

/// Prepared multiplicative NTT coset geometry (`x_i = shift * omega^i`, `G = X^n - shift^n`).
#[derive(Clone, Debug)]
pub(crate) struct NttGeometry<F: FieldBuffer> {
    pub(crate) plan: NttPlan<F>,
    pub(crate) shift: Elem<F>,
    #[allow(dead_code)]
    pub(crate) shift_inv: Elem<F>,
    pub(crate) points: Vec<Elem<F>>,
    pub(crate) vanishing: Polynomial<F>,
    pub(crate) shift_powers: Vec<Elem<F>>,
    pub(crate) shift_inv_powers: Vec<Elem<F>>,
}

/// Unified prepared support geometry backing `Interpolator`, `gs::Decoder`, and `kv::Decoder`.
#[allow(dead_code)]
pub(crate) enum DomainKind<F: FieldBuffer> {
    Evaluation {
        domain: EvaluationDomain<F>,
        vanishing: Polynomial<F>,
        binary: Option<AssertUnwindSafe<Box<dyn BinaryCap<F>>>>,
    },
    Ntt(NttGeometry<F>),
}

impl<F: FieldBuffer> Clone for DomainKind<F> {
    fn clone(&self) -> Self {
        match self {
            Self::Evaluation {
                domain,
                vanishing,
                binary,
            } => Self::Evaluation {
                domain: domain.clone(),
                vanishing: vanishing.clone(),
                binary: binary
                    .as_ref()
                    .map(|cap| AssertUnwindSafe(cap.0.clone_box())),
            },
            Self::Ntt(ntt) => Self::Ntt(ntt.clone()),
        }
    }
}

impl<F: FieldBuffer> core::fmt::Debug for DomainKind<F> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Evaluation { domain, binary, .. } => formatter
                .debug_struct("DomainKind::Evaluation")
                .field("len", &domain.len())
                .field("has_binary", &binary.is_some())
                .finish(),
            Self::Ntt(ntt) => formatter
                .debug_struct("DomainKind::Ntt")
                .field("size", &ntt.plan.size())
                .finish(),
        }
    }
}

/// Cached points and domain operations shared by all constructors.
#[derive(Clone, Debug)]
pub(crate) struct PreparedGeometry<F: FieldBuffer> {
    pub(crate) kind: DomainKind<F>,
}

impl<F: FieldBuffer> PreparedGeometry<F> {
    pub(crate) fn from_domain(domain: EvaluationDomain<F>) -> Result<Self, Error> {
        let vanishing = domain.vanishing_polynomial()?;
        Ok(Self {
            kind: DomainKind::Evaluation {
                domain,
                vanishing,
                binary: None,
            },
        })
    }

    pub(crate) fn from_binary_domain(domain: EvaluationDomain<F>) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let vanishing = domain.vanishing_polynomial()?;
        let plan = domain.transform_plan().cloned();
        let (embed_plan, gather_indices, embed_vanishing_packed) = if plan.is_none() {
            match try_build_embed_plan::<F>(domain.points())? {
                Some(embedded) => (
                    Some(embedded.plan),
                    embedded.gather_indices,
                    embedded.vanishing_packed,
                ),
                None => (None, Vec::new(), Vec::new()),
            }
        } else {
            (None, Vec::new(), Vec::new())
        };
        let cap: Box<dyn BinaryCap<F>> = Box::new(BinaryCapImpl::<F> {
            plan,
            embed_plan,
            gather_indices,
            embed_vanishing_packed,
        });
        Ok(Self {
            kind: DomainKind::Evaluation {
                domain,
                vanishing,
                binary: Some(AssertUnwindSafe(cap)),
            },
        })
    }

    #[track_caller]
    pub(crate) fn from_ntt(plan: NttPlan<F>, shift: Elem<F>) -> Result<Self, Error> {
        assert!(!shift.is_zero(), "new_ntt: coset shift must be nonzero");
        let n = plan.size();
        let mut points = Vec::new();
        points
            .try_reserve_exact(n)
            .map_err(|_| Error::ReserveFailed {
                bytes: n * core::mem::size_of::<Elem<F>>(),
            })?;
        let mut shift_powers = Vec::new();
        let mut shift_inv_powers = Vec::new();
        shift_powers
            .try_reserve_exact(n)
            .and_then(|()| shift_inv_powers.try_reserve_exact(n))
            .map_err(|_| Error::ReserveFailed {
                bytes: 2 * n * core::mem::size_of::<Elem<F>>(),
            })?;
        let root = plan.root();
        let shift_inv = shift.inv();
        let mut cur_point = shift;
        let mut cur_s = Elem::<F>::ONE;
        let mut cur_si = Elem::<F>::ONE;
        for _ in 0..n {
            points.push(cur_point);
            shift_powers.push(cur_s);
            shift_inv_powers.push(cur_si);
            cur_point = cur_point.mul(root);
            cur_s = cur_s.mul(shift);
            cur_si = cur_si.mul(shift_inv);
        }
        let mut vanishing = Polynomial::<F>::zero();
        vanishing.set_coefficient(n, Elem::<F>::ONE)?;
        vanishing.set_coefficient(0, cur_s.neg())?;
        Ok(Self {
            kind: DomainKind::Ntt(NttGeometry {
                plan,
                shift,
                shift_inv,
                points,
                vanishing,
                shift_powers,
                shift_inv_powers,
            }),
        })
    }

    #[must_use]
    pub(crate) fn points(&self) -> &[Elem<F>] {
        match &self.kind {
            DomainKind::Evaluation { domain, .. } => domain.points(),
            DomainKind::Ntt(ntt) => &ntt.points,
        }
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.points().len()
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn vanishing(&self) -> &Polynomial<F> {
        match &self.kind {
            DomainKind::Evaluation { vanishing, .. } => vanishing,
            DomainKind::Ntt(ntt) => &ntt.vanishing,
        }
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn is_ntt(&self) -> bool {
        matches!(self.kind, DomainKind::Ntt(_))
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn has_binary_cap(&self) -> bool {
        matches!(
            self.kind,
            DomainKind::Evaluation {
                binary: Some(_),
                ..
            }
        )
    }

    #[allow(dead_code)]
    #[track_caller]
    pub(crate) fn interpolate_into(
        &self,
        values: &[Elem<F>],
        scratch: &mut GeometryScratch<F>,
        output: &mut Polynomial<F>,
    ) -> Result<(), Error> {
        match &self.kind {
            DomainKind::Evaluation { domain, .. } => {
                domain.interpolate_into(values, &mut scratch.domain, output)?;
                Ok(())
            }
            DomainKind::Ntt(ntt) => {
                let n = ntt.plan.size();
                assert_eq!(
                    values.len(),
                    n,
                    "PreparedGeometry::interpolate_into: values length {} does not match domain length {n}",
                    values.len()
                );
                let byte_len = checked_mul(n, F::BYTES, "NTT interpolation buffer")?;
                ensure_vec_len(
                    &mut scratch.ntt_buf,
                    byte_len,
                    0,
                    "NTT interpolation buffer",
                )?;
                for (index, &value) in values.iter().enumerate() {
                    let offset = index * F::BYTES;
                    F::encode(&mut scratch.ntt_buf[offset..offset + F::BYTES], value);
                }
                let ntt_scratch = ensure_ntt_scratch(
                    &mut scratch.ntt,
                    &mut scratch.ntt_row_len,
                    &mut scratch.ntt_plan_size,
                    &ntt.plan,
                    F::BYTES,
                );
                ntt.plan.inverse_bytes_scratch(
                    &mut scratch.ntt_buf[..byte_len],
                    F::BYTES,
                    ntt_scratch,
                );
                ensure_vec_len(
                    &mut scratch.ntt_elems,
                    n,
                    Elem::<F>::ZERO,
                    "NTT interpolation coefficients",
                )?;
                for (index, &inv_pow) in ntt.shift_inv_powers.iter().enumerate() {
                    let offset = index * F::BYTES;
                    let raw = F::decode(&scratch.ntt_buf[offset..offset + F::BYTES]);
                    scratch.ntt_elems[index] = raw.mul(inv_pow);
                }
                output.assign_coefficients(&scratch.ntt_elems[..n])?;
                Ok(())
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn evaluate_into(
        &self,
        polynomial: &Polynomial<F>,
        scratch: &mut GeometryScratch<F>,
        values: &mut Vec<Elem<F>>,
    ) -> Result<(), Error> {
        match &self.kind {
            DomainKind::Evaluation { domain, .. } => {
                domain.evaluate_into(polynomial, &mut scratch.domain, values)?;
                Ok(())
            }
            DomainKind::Ntt(ntt) => {
                evaluate_ntt_batch_into(ntt, core::slice::from_ref(polynomial), scratch, values)
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn evaluate_batch_into(
        &self,
        candidates: &[Polynomial<F>],
        scratch: &mut GeometryScratch<F>,
        out: &mut Vec<Elem<F>>,
    ) -> Result<bool, Error> {
        if candidates.is_empty() {
            out.clear();
            return Ok(true);
        }
        match &self.kind {
            DomainKind::Ntt(ntt) => {
                evaluate_ntt_batch_into(ntt, candidates, scratch, out)?;
                Ok(true)
            }
            DomainKind::Evaluation {
                domain,
                vanishing,
                binary: Some(cap),
            } => cap
                .0
                .evaluate_batch_into(candidates, domain.len(), vanishing, scratch, out),
            DomainKind::Evaluation { binary: None, .. } => Ok(false),
        }
    }
}

fn evaluate_ntt_batch_into<F: FieldBuffer>(
    ntt: &NttGeometry<F>,
    candidates: &[Polynomial<F>],
    scratch: &mut GeometryScratch<F>,
    out: &mut Vec<Elem<F>>,
) -> Result<(), Error> {
    let n = ntt.plan.size();
    let c_count = candidates.len();
    let row_len = checked_mul(c_count, F::BYTES, "NTT batch evaluation row")?;
    let total_bytes = checked_mul(n, row_len, "NTT batch evaluation buffer")?;
    ensure_vec_len(
        &mut scratch.ntt_buf,
        total_bytes,
        0,
        "NTT batch evaluation buffer",
    )?;
    scratch.ntt_buf[..total_bytes].fill(0);
    ensure_vec_len(
        &mut scratch.ntt_elems,
        n,
        Elem::<F>::ZERO,
        "NTT batch evaluation coefficients",
    )?;

    let shift_pow_n = ntt.shift_powers[n - 1].mul(ntt.shift);
    for (c, candidate) in candidates.iter().enumerate() {
        scratch.ntt_elems[..n].fill(Elem::<F>::ZERO);
        let coeff_count = candidate.coefficient_count();
        let mut block_factor = Elem::<F>::ONE;
        let mut start = 0usize;
        while start < coeff_count {
            let end = (start + n).min(coeff_count);
            for (slot, degree) in (start..end).enumerate() {
                let coeff = candidate.coefficient(degree);
                if !coeff.is_zero() {
                    scratch.ntt_elems[slot] = scratch.ntt_elems[slot].add(coeff.mul(block_factor));
                }
            }
            block_factor = block_factor.mul(shift_pow_n);
            start = end;
        }
        let lane_off = c * F::BYTES;
        for (j, &shift_pow) in ntt.shift_powers.iter().enumerate() {
            let shifted = scratch.ntt_elems[j].mul(shift_pow);
            let offset = j * row_len + lane_off;
            F::encode(&mut scratch.ntt_buf[offset..offset + F::BYTES], shifted);
        }
    }

    let ntt_scratch = ensure_ntt_scratch(
        &mut scratch.ntt,
        &mut scratch.ntt_row_len,
        &mut scratch.ntt_plan_size,
        &ntt.plan,
        row_len,
    );
    ntt.plan
        .forward_bytes_scratch(&mut scratch.ntt_buf[..total_bytes], row_len, ntt_scratch);

    let total_out = checked_mul(c_count, n, "NTT batch evaluation outputs")?;
    reserve_exact_clear(out, total_out, "NTT batch evaluation outputs")?;
    for c in 0..c_count {
        let lane_off = c * F::BYTES;
        for j in 0..n {
            let offset = j * row_len + lane_off;
            out.push(F::decode(&scratch.ntt_buf[offset..offset + F::BYTES]));
        }
    }
    Ok(())
}

fn ensure_ntt_scratch<'a, F: FieldBuffer>(
    slot: &'a mut Option<NttScratch>,
    stored_row_len: &mut usize,
    stored_plan_size: &mut usize,
    plan: &NttPlan<F>,
    row_len: usize,
) -> &'a mut NttScratch {
    if slot.is_none() || *stored_row_len < row_len || *stored_plan_size < plan.size() {
        *slot = Some(plan.scratch(row_len));
        *stored_row_len = row_len;
        *stored_plan_size = plan.size();
    }
    slot.as_mut().expect("NTT scratch initialized")
}

struct EmbeddedPlan<F: BinaryField + FieldBuffer> {
    plan: TransformPlan<F>,
    gather_indices: Vec<usize>,
    vanishing_packed: Vec<u8>,
}

fn try_build_embed_plan<F: BinaryField + FieldBuffer>(
    points: &[Elem<F>],
) -> Result<Option<EmbeddedPlan<F>>, Error> {
    let n = points.len();
    let Some(m) = n.checked_next_power_of_two() else {
        return Ok(None);
    };
    let Some(four_n) = n.checked_mul(4) else {
        return Ok(None);
    };
    if m > four_n || (m as u128) > F::ORDER || m > TransformPlan::<F>::MAX_SIZE {
        return Ok(None);
    }
    let embed_plan = TransformPlan::<F>::new(m);

    let mut seen = Vec::new();
    let seen_bytes = checked_mul(m, core::mem::size_of::<bool>(), "embedded subspace seen")?;
    seen.try_reserve_exact(m)
        .map_err(|_| Error::ReserveFailed { bytes: seen_bytes })?;
    seen.resize(m, false);

    let mut gather_indices = Vec::new();
    let idx_bytes = checked_mul(n, core::mem::size_of::<usize>(), "embedded subspace gather")?;
    gather_indices
        .try_reserve_exact(n)
        .map_err(|_| Error::ReserveFailed { bytes: idx_bytes })?;

    for &pt in points {
        let raw_idx = pt.to_index();
        if raw_idx >= m as u128 {
            return Ok(None);
        }
        let idx = usize::try_from(raw_idx).expect("embedded point index fits usize");
        if embed_plan.point_element(idx) != pt || seen[idx] {
            return Ok(None);
        }
        seen[idx] = true;
        gather_indices.push(idx);
    }

    let vanishing = Polynomial::<F>::from_coefficients(&embed_plan.vanishing_polynomial())?;
    let v_len = vanishing.as_packed().len();
    let mut embed_vanishing_packed = Vec::new();
    embed_vanishing_packed
        .try_reserve_exact(v_len)
        .map_err(|_| Error::ReserveFailed { bytes: v_len })?;
    embed_vanishing_packed.extend_from_slice(vanishing.as_packed());

    Ok(Some(EmbeddedPlan {
        plan: embed_plan,
        gather_indices,
        vanishing_packed: embed_vanishing_packed,
    }))
}

fn ensure_vec_len<T: Copy>(
    buf: &mut Vec<T>,
    required: usize,
    fill: T,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.len() < required {
        let extra = required - buf.len();
        let bytes = checked_mul(required, core::mem::size_of::<T>(), resource)?;
        buf.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
        buf.resize(required, fill);
    }
    Ok(())
}

fn reserve_exact_clear<T>(
    buf: &mut Vec<T>,
    required: usize,
    resource: &'static str,
) -> Result<(), Error> {
    buf.clear();
    if buf.capacity() < required {
        let bytes = checked_mul(required, core::mem::size_of::<T>(), resource)?;
        buf.try_reserve_exact(required)
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    Ok(())
}

/// Reusable scratch buffers associated with [`PreparedGeometry`].
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct GeometryScratch<F: FieldBuffer> {
    pub(crate) domain: DomainScratch<F>,
    pub(crate) transform: TransformScratch,
    pub(crate) ntt: Option<NttScratch>,
    pub(crate) ntt_row_len: usize,
    pub(crate) ntt_plan_size: usize,
    pub(crate) ntt_buf: Vec<u8>,
    pub(crate) ntt_elems: Vec<Elem<F>>,
    pub(crate) batch_rows: Vec<u8>,
    pub(crate) batch_conv: Vec<u8>,
    pub(crate) rem_divisor: Polynomial<F>,
    pub(crate) rem_quot: Polynomial<F>,
    pub(crate) rem_rem: Polynomial<F>,
}

impl<F: FieldBuffer> GeometryScratch<F> {
    pub(crate) fn new() -> Self {
        Self {
            domain: DomainScratch::new(),
            transform: TransformScratch::new(),
            ntt: None,
            ntt_row_len: 0,
            ntt_plan_size: 0,
            ntt_buf: Vec::new(),
            ntt_elems: Vec::new(),
            batch_rows: Vec::new(),
            batch_conv: Vec::new(),
            rem_divisor: Polynomial::zero(),
            rem_quot: Polynomial::zero(),
            rem_rem: Polynomial::zero(),
        }
    }
}

#[cfg(test)]
mod tests {
    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::{Goldilocks, Mersenne31};
    use fgf::{Elem, FieldElem, FiniteField};

    use super::*;

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn gf8(v: u128) -> Elem<Gf8> {
        Elem::<Gf8>::from_index(v).expect("valid GF(2^8) element")
    }

    fn gf8_poly(coeffs: &[u128]) -> Polynomial<Gf8> {
        let elems: Vec<_> = coeffs.iter().copied().map(gf8).collect();
        Polynomial::from_coefficients(&elems).expect("gf8 poly")
    }

    #[test]
    fn embedded_subspace_afft_evaluates_rs_255_in_gf8() {
        // Non-zero elements 1..=255 in permuted order embedded in size-256 subspace.
        let mut pts: Vec<_> = (1_u128..=255).map(gf8).collect();
        pts.reverse();
        let domain = EvaluationDomain::arbitrary(pts).expect("arbitrary 255");
        let geom =
            PreparedGeometry::from_binary_domain(domain.clone()).expect("from_binary_domain");
        assert!(geom.has_binary_cap());

        let high_deg_coeffs: Vec<_> = (0_u128..300).map(|i| (i * 17 + 3) % 256).collect();
        let candidates = [
            Polynomial::<Gf8>::zero(),
            gf8_poly(&[7, 13, 29, 255]),
            gf8_poly(&high_deg_coeffs),
        ];

        let mut scratch = GeometryScratch::new();
        let mut batch_out = Vec::new();
        let handled = geom
            .evaluate_batch_into(&candidates, &mut scratch, &mut batch_out)
            .expect("evaluate_batch_into");
        assert!(handled);
        assert_eq!(batch_out.len(), candidates.len() * 255);

        let mut single = Vec::new();
        for (c, cand) in candidates.iter().enumerate() {
            geom.evaluate_into(cand, &mut scratch, &mut single)
                .expect("evaluate_into");
            assert_eq!(&batch_out[c * 255..(c + 1) * 255], single.as_slice());
        }
    }

    #[test]
    fn direct_transform_plan_and_affine_coset_batch_eval_match_single() {
        let shift = gf8(0x53);
        for domain in [
            EvaluationDomain::<Gf8>::additive_subspace(16).expect("subspace"),
            EvaluationDomain::<Gf8>::affine_coset(16, shift).expect("coset"),
        ] {
            let geom = PreparedGeometry::from_binary_domain(domain).expect("binary geom");
            let high: Vec<_> = (0_u128..25).map(|i| (i * 11 + 5) % 256).collect();
            let candidates = [gf8_poly(&[1, 2, 3]), gf8_poly(&high)];

            let mut scratch = GeometryScratch::new();
            let mut batch_out = Vec::new();
            assert!(
                geom.evaluate_batch_into(&candidates, &mut scratch, &mut batch_out)
                    .expect("batch")
            );
            assert_eq!(batch_out.len(), 32);

            let mut single = Vec::new();
            for (c, cand) in candidates.iter().enumerate() {
                geom.evaluate_into(cand, &mut scratch, &mut single)
                    .expect("single");
                assert_eq!(&batch_out[c * 16..(c + 1) * 16], single.as_slice());
            }
        }
    }

    #[test]
    fn non_embeddable_binary_and_generic_domains_return_false() {
        let non_embed_pts: Vec<_> = (100_u128..108).map(gf8).collect();
        let bin_dom = EvaluationDomain::arbitrary(non_embed_pts).expect("non-embed");
        let bin_geom = PreparedGeometry::from_binary_domain(bin_dom).expect("bin_geom");
        assert!(bin_geom.has_binary_cap());

        let mut scratch = GeometryScratch::new();
        let mut out = Vec::new();
        let candidates = [gf8_poly(&[1, 2, 3]), gf8_poly(&[4, 5])];
        assert!(
            !bin_geom
                .evaluate_batch_into(&candidates, &mut scratch, &mut out)
                .expect("ok false")
        );

        let prime_pts: Vec<_> = (1_u32..=8).map(Elem::<Mersenne31>::from_raw).collect();
        let prime_dom = EvaluationDomain::arbitrary(prime_pts).expect("prime dom");
        let prime_geom = PreparedGeometry::from_domain(prime_dom).expect("prime geom");
        assert!(!prime_geom.has_binary_cap());
        let mut prime_scratch = GeometryScratch::new();
        let mut prime_out = Vec::new();
        let p_cands = [Polynomial::<Mersenne31>::from_coefficients(&[
            Elem::<Mersenne31>::from_raw(3),
            Elem::<Mersenne31>::from_raw(5),
        ])
        .unwrap()];
        assert!(
            !prime_geom
                .evaluate_batch_into(&p_cands, &mut prime_scratch, &mut prime_out)
                .expect("ok false")
        );
    }

    #[test]
    fn ntt_coset_batch_evaluation_and_interpolation_roundtrip() {
        let plan = NttPlan::<Goldilocks>::new(16);
        let shift = Elem::<Goldilocks>::from_raw(7);
        let geom = PreparedGeometry::from_ntt(plan, shift).expect("from_ntt");
        assert!(geom.is_ntt());

        let m = |v: u64| Elem::<Goldilocks>::from_raw(v);
        let high: Vec<_> = (0_u64..35).map(|i| m(i * 13 + 1)).collect();
        let candidates = [
            Polynomial::<Goldilocks>::from_coefficients(&[m(2), m(4), m(6)]).unwrap(),
            Polynomial::<Goldilocks>::from_coefficients(&high).unwrap(),
            Polynomial::<Goldilocks>::zero(),
        ];

        let mut scratch = GeometryScratch::new();
        // Start with single-candidate evaluation (sizes NttScratch to F::BYTES),
        // then grow to 3-candidate batch (resizes NttScratch cleanly), then shrink to 2.
        let mut single = Vec::new();
        geom.evaluate_into(&candidates[0], &mut scratch, &mut single)
            .expect("single eval");
        for (&pt, &val) in geom.points().iter().zip(&single) {
            assert_eq!(val, candidates[0].evaluate(pt));
        }

        let mut batch_out = Vec::new();
        assert!(
            geom.evaluate_batch_into(&candidates, &mut scratch, &mut batch_out)
                .expect("batch eval")
        );
        assert_eq!(batch_out.len(), 3 * 16);
        for (c, cand) in candidates.iter().enumerate() {
            for (j, &pt) in geom.points().iter().enumerate() {
                assert_eq!(batch_out[c * 16 + j], cand.evaluate(pt));
            }
        }

        // Interpolate low-degree candidate back.
        let mut recovered = Polynomial::zero();
        geom.interpolate_into(&batch_out[0..16], &mut scratch, &mut recovered)
            .expect("interpolate_into");
        assert_eq!(recovered, candidates[0]);

        // Smaller subsequent batch reuses scratch without issue.
        assert!(
            geom.evaluate_batch_into(&candidates[..2], &mut scratch, &mut batch_out)
                .expect("smaller batch")
        );
        assert_eq!(batch_out.len(), 2 * 16);
    }
}

//! Bivariate root extraction driver (generic Roth–Ruckenstein and erased binary Alekhnovich).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::any::Any;
use core::fmt;

use fgf::FieldBuffer;
use fgf::binary::BinaryField;
use poly_ring::poly::Polynomial;
use poly_ring::roots::{
    AlekhnovichLimits, AlekhnovichScratch, RothRuckensteinLimits, RothRuckensteinScratch,
    alekhnovich_roots_into, roth_ruckenstein_roots_into,
};

const ROTH_RUCKENSTEIN_CROSSOVER: usize = 20_000;

use crate::error::Error;
use crate::params::Limits;

pub(crate) trait BinaryRootDriver<F: FieldBuffer>: fmt::Debug + Send + Sync {
    fn clone_box(&self) -> Box<dyn BinaryRootDriver<F>>;
    #[allow(dead_code)]
    fn as_any(&self) -> &dyn Any;
    fn extract_into(
        &self,
        rows: &[Polynomial<F>],
        max_degree: usize,
        limits: Limits,
        output: &mut Vec<Polynomial<F>>,
        rr: &mut RothRuckensteinScratch<F>,
    ) -> Result<(), Error>;
}

#[derive(Clone, Copy, Debug)]
struct BinaryAlekhnovichDriver;

impl<F: BinaryField + FieldBuffer> BinaryRootDriver<F> for BinaryAlekhnovichDriver {
    fn clone_box(&self) -> Box<dyn BinaryRootDriver<F>> {
        Box::new(*self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn extract_into(
        &self,
        rows: &[Polynomial<F>],
        max_degree: usize,
        limits: Limits,
        output: &mut Vec<Polynomial<F>>,
        rr: &mut RothRuckensteinScratch<F>,
    ) -> Result<(), Error> {
        let elem_bytes = F::BYTES.max(1);
        let max_coeffs = (limits.max_coefficient_bytes() / elem_bytes)
            .max(limits.max_scratch_bytes() / elem_bytes);
        let max_families = limits.max_root_work_items().saturating_mul(2).max(64);
        let alekh_limits = AlekhnovichLimits::new(
            limits.max_root_work_items(),
            max_families,
            max_coeffs,
            limits.max_scratch_bytes(),
            limits.max_output_roots(),
        );
        if let Some(weighted_size) = compute_weighted_size(rows, max_degree)? {
            if weighted_size > max_coeffs {
                return Err(Error::ResourceLimit {
                    resource: "root extraction intermediate coefficients",
                    required: weighted_size,
                    limit: max_coeffs,
                });
            }
            if weighted_size <= ROTH_RUCKENSTEIN_CROSSOVER {
                let rr_limits = RothRuckensteinLimits::new(
                    limits.max_root_work_items(),
                    limits.max_output_roots(),
                );
                return roth_ruckenstein_roots_into(output, rows, max_degree, rr_limits, rr)
                    .map_err(Error::from_roth_ruckenstein);
            }
        }
        let mut binary_scratch = AlekhnovichScratch::<F>::new();
        alekhnovich_roots_into(output, rows, max_degree, alekh_limits, &mut binary_scratch)
            .map_err(Error::from_alekhnovich)
    }
}

fn compute_weighted_size<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    max_degree: usize,
) -> Result<Option<usize>, Error> {
    let Some(y_degree) = rows.len().checked_sub(1) else {
        return Ok(None);
    };
    if y_degree == 0 {
        return Ok(Some(0));
    }
    let Some(initial_valuation) = rows.iter().filter_map(Polynomial::x_valuation).min() else {
        return Ok(None);
    };
    let mut poly_weighted_degree = 0usize;
    for (j, row) in rows.iter().enumerate() {
        let Some(x_deg) = row.degree() else {
            continue;
        };
        let term = j
            .checked_mul(max_degree)
            .and_then(|w| w.checked_add(x_deg))
            .ok_or(Error::GeometryOverflow {
                resource: "root extraction weighted degree",
            })?;
        poly_weighted_degree = poly_weighted_degree.max(term);
    }
    let composition_degree = poly_weighted_degree - initial_valuation;
    let precision = composition_degree
        .checked_add(1)
        .ok_or(Error::GeometryOverflow {
            resource: "root extraction precision",
        })?;
    let weighted_size = precision
        .checked_mul(rows.len())
        .ok_or(Error::GeometryOverflow {
            resource: "root extraction weighted size",
        })?;
    Ok(Some(weighted_size))
}

#[derive(Debug)]
pub(crate) struct RootConfig<F: FieldBuffer> {
    pub(crate) binary_driver: Option<Box<dyn BinaryRootDriver<F>>>,
}

impl<F: FieldBuffer> Clone for RootConfig<F> {
    fn clone(&self) -> Self {
        Self {
            binary_driver: self.binary_driver.as_ref().map(|drv| drv.clone_box()),
        }
    }
}

impl<F: FieldBuffer> RootConfig<F> {
    pub(crate) const fn generic() -> Self {
        Self {
            binary_driver: None,
        }
    }

    pub(crate) fn binary() -> Self
    where
        F: BinaryField,
    {
        Self {
            binary_driver: Some(Box::new(BinaryAlekhnovichDriver)),
        }
    }
}

#[derive(Debug)]
pub(crate) struct RootScratch<F: FieldBuffer> {
    pub(crate) rr: RothRuckensteinScratch<F>,
    pub(crate) output: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> RootScratch<F> {
    pub(crate) const fn new() -> Self {
        Self {
            rr: RothRuckensteinScratch::new(),
            output: Vec::new(),
        }
    }
}

pub(crate) fn extract_roots_into<F: FieldBuffer>(
    config: &RootConfig<F>,
    rows: &[Polynomial<F>],
    max_degree: usize,
    limits: Limits,
    scratch: &mut RootScratch<F>,
) -> Result<(), Error> {
    if let Some(driver) = config.binary_driver.as_deref() {
        return driver.extract_into(
            rows,
            max_degree,
            limits,
            &mut scratch.output,
            &mut scratch.rr,
        );
    }
    let rr_limits =
        RothRuckensteinLimits::new(limits.max_root_work_items(), limits.max_output_roots());
    roth_ruckenstein_roots_into(
        &mut scratch.output,
        rows,
        max_degree,
        rr_limits,
        &mut scratch.rr,
    )
    .map_err(Error::from_roth_ruckenstein)
}

#[cfg(test)]
mod tests {
    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FieldElem, FiniteField};

    use super::*;

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn gf8(v: u128) -> Elem<Gf8> {
        Elem::<Gf8>::from_index(v).expect("valid GF(2^8) element")
    }

    fn gf8_poly(coeffs: &[u128]) -> Polynomial<Gf8> {
        let elems: Vec<_> = coeffs.iter().copied().map(gf8).collect();
        Polynomial::from_coefficients(&elems).expect("poly")
    }

    fn mul_y_minus<F: FieldBuffer>(
        rows: &[Polynomial<F>],
        root: &Polynomial<F>,
    ) -> Vec<Polynomial<F>> {
        let mut out = alloc::vec![Polynomial::<F>::zero(); rows.len() + 1];
        for (j, row) in rows.iter().enumerate() {
            if row.is_zero() {
                continue;
            }
            out[j + 1].add_assign(row).expect("add Y term");
            let prod = row.multiply(root).expect("mul root");
            out[j].sub_assign(&prod).expect("sub root term");
        }
        out
    }

    #[test]
    fn binary_alekhnovich_matches_generic_rr_on_multiple_roots() {
        let f1 = gf8_poly(&[3, 1, 7, 2]);
        let f2 = gf8_poly(&[9, 0, 4]);
        let over_deg = gf8_poly(&[1, 2, 3, 4, 5, 6]);

        let x_plus_1 = gf8_poly(&[1, 1]);
        let mut rows = alloc::vec![x_plus_1, Polynomial::zero(), Polynomial::one().unwrap()];
        rows = mul_y_minus(&rows, &f1);
        rows = mul_y_minus(&rows, &f2);
        rows = mul_y_minus(&rows, &over_deg);

        let limits = Limits::new(16, 16, 100_000, 1_000_000, 1_000_000, 100_000, 64);

        let generic_cfg = RootConfig::<Gf8>::generic();
        let mut generic_scratch = RootScratch::new();
        extract_roots_into(&generic_cfg, &rows, 3, limits, &mut generic_scratch)
            .expect("generic RR");

        let binary_cfg = RootConfig::<Gf8>::binary();
        let mut binary_scratch = RootScratch::new();
        extract_roots_into(&binary_cfg, &rows, 3, limits, &mut binary_scratch)
            .expect("binary Alekhnovich");

        assert_eq!(generic_scratch.output, binary_scratch.output);
        assert_eq!(binary_scratch.output.len(), 2);
        assert!(binary_scratch.output.contains(&f1));
        assert!(binary_scratch.output.contains(&f2));
        assert!(!binary_scratch.output.contains(&over_deg));

        let mut rows2 = alloc::vec![Polynomial::one().unwrap()];
        rows2 = mul_y_minus(&rows2, &f2);
        extract_roots_into(&binary_cfg, &rows2, 3, limits, &mut binary_scratch)
            .expect("warmed reuse");
        assert_eq!(binary_scratch.output, alloc::vec![f2]);
    }

    #[test]
    fn binary_driver_enforces_resource_limits() {
        let f1 = gf8_poly(&[1, 2, 3]);
        let f2 = gf8_poly(&[4, 5, 6]);
        let mut rows = alloc::vec![Polynomial::one().unwrap()];
        rows = mul_y_minus(&rows, &f1);
        rows = mul_y_minus(&rows, &f2);

        let binary_cfg = RootConfig::<Gf8>::binary();
        let mut scratch = RootScratch::new();

        let tight_roots = Limits::new(16, 16, 100_000, 1_000_000, 1_000_000, 100_000, 1);
        let err = extract_roots_into(&binary_cfg, &rows, 2, tight_roots, &mut scratch)
            .expect_err("output root cap");
        assert!(matches!(err, Error::ResourceLimit { .. }));

        let tight_work = Limits::new(16, 16, 100_000, 1_000_000, 1_000_000, 1, 64);
        let err = extract_roots_into(&binary_cfg, &rows, 2, tight_work, &mut scratch)
            .expect_err("work item cap");
        assert!(matches!(err, Error::ResourceLimit { .. }));

        let tight_bytes = Limits::new(16, 16, 100_000, 2, 2, 100_000, 64);
        let err = extract_roots_into(&binary_cfg, &rows, 2, tight_bytes, &mut scratch)
            .expect_err("byte cap");
        assert!(matches!(err, Error::ResourceLimit { .. }));
    }

    #[test]
    fn generic_driver_extracts_odd_prime_field_roots() {
        let m = |v: u32| Elem::<Mersenne31>::from_raw(v);
        let f1 = Polynomial::<Mersenne31>::from_coefficients(&[m(5), m(11), m(2)]).unwrap();
        let f2 = Polynomial::<Mersenne31>::from_coefficients(&[m(7), m(3)]).unwrap();

        let mut rows = alloc::vec![Polynomial::<Mersenne31>::one().unwrap()];
        rows = mul_y_minus(&rows, &f1);
        rows = mul_y_minus(&rows, &f2);

        let cfg = RootConfig::<Mersenne31>::generic();
        let mut scratch = RootScratch::new();
        let limits = Limits::new(16, 16, 100_000, 1_000_000, 1_000_000, 100_000, 64);
        extract_roots_into(&cfg, &rows, 2, limits, &mut scratch).expect("odd-char RR");

        assert_eq!(scratch.output.len(), 2);
        assert!(scratch.output.contains(&f1));
        assert!(scratch.output.contains(&f2));
    }

    #[test]
    fn binary_driver_exercises_dnc_alekhnovich_above_crossover() {
        let f1 = gf8_poly(&[3, 1, 7]);
        let x_plus_1 = gf8_poly(&[1, 1]);
        let cofactor = alloc::vec![
            x_plus_1,
            Polynomial::zero(),
            Polynomial::zero(),
            Polynomial::zero(),
            Polynomial::zero(),
            Polynomial::one().unwrap(),
        ];
        let rows = mul_y_minus(&cofactor, &f1);

        let cfg = RootConfig::<Gf8>::binary();
        let mut scratch = RootScratch::new();
        let limits = Limits::new(16, 16, 1_000_000, 1_000_000, 32_000_000, 1_000_000, 64);
        extract_roots_into(&cfg, &rows, 600, limits, &mut scratch).expect("D&C Alekhnovich");
        assert_eq!(scratch.output, alloc::vec![f1]);

        let tight_bytes = Limits::new(16, 16, 1_000_000, 1024, 1024, 1_000_000, 64);
        let err = extract_roots_into(&cfg, &rows, 600, tight_bytes, &mut scratch)
            .expect_err("tight root byte budget");
        assert!(matches!(err, Error::ResourceLimit { .. }));

        if fgf::backend_for::<Gf8>() != fgf::Backend::Scalar {
            let tight_scratch = Limits::new(16, 16, 1_000_000, 1_000_000, 1024, 1_000_000, 64);
            let err = extract_roots_into(&cfg, &rows, 600, tight_scratch, &mut scratch)
                .expect_err("D&C scratch budget");
            assert!(matches!(err, Error::ResourceLimit { .. }));
        }
    }

    #[test]
    fn root_scratch_is_send_when_field_is_send() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RootScratch<Gf8>>();
        assert_send_sync::<RootScratch<Mersenne31>>();
    }
}

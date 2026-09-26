//! Validated arbitrary, additive-subspace, and affine-coset domains.

use alloc::vec::Vec;
use core::fmt;

use butterfly_fft::basis::{BitBasis, OrderedBasis};
use butterfly_fft::error::PlanError;
use butterfly_fft::kernel::ButterflyKernels;
use butterfly_fft::transform::TransformPlan;

use crate::ConfigError;

/// Evaluation implementation selected by a validated domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationBackend {
    /// Scalar Horner evaluation at arbitrary points.
    Horner,
    /// butterfly-fft evaluation over an additive subspace.
    ButterflyFftAdditive,
    /// butterfly-fft evaluation over an affine coset.
    ButterflyFftAffineCoset,
}

/// Failure while constructing or matching an evaluation domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainError {
    /// General checked geometry or allocation failure.
    Config(ConfigError),
    /// Two arbitrary evaluation points are equal.
    DuplicatePoint {
        /// Index of the first occurrence.
        first: usize,
        /// Index of the duplicate occurrence.
        second: usize,
    },
    /// A butterfly-fft plan could not represent the requested domain.
    TransformPlan(PlanError),
    /// The domain size does not match the decoder parameters.
    LengthMismatch {
        /// Length required by the parameters.
        expected: usize,
        /// Number of points in the domain.
        got: usize,
    },
}

impl From<ConfigError> for DomainError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<PlanError> for DomainError {
    fn from(error: PlanError) -> Self {
        Self::TransformPlan(error)
    }
}

impl fmt::Display for DomainError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => error.fmt(formatter),
            Self::DuplicatePoint { first, second } => write!(
                formatter,
                "evaluation points at indices {first} and {second} are equal"
            ),
            Self::TransformPlan(error) => error.fmt(formatter),
            Self::LengthMismatch { expected, got } => write!(
                formatter,
                "evaluation domain has {got} points, but decoder parameters require {expected}"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DomainError {}

/// Distinct evaluation points with an optional butterfly-fft execution plan.
#[derive(Clone, Debug)]
pub struct EvaluationDomain<F: ButterflyKernels> {
    points: Vec<F::Elem>,
    kind: DomainKind<F>,
}

#[derive(Clone, Debug)]
enum DomainKind<F: ButterflyKernels> {
    Arbitrary,
    Additive(TransformPlan<F>),
    Affine(TransformPlan<F>),
}

impl<F: ButterflyKernels> EvaluationDomain<F> {
    /// Construct a domain from arbitrary distinct points.
    pub fn arbitrary(points: Vec<F::Elem>) -> Result<Self, DomainError> {
        validate_points::<F>(&points)?;
        Ok(Self {
            points,
            kind: DomainKind::Arbitrary,
        })
    }

    /// Construct the default bit-basis additive subspace of `size` points.
    pub fn additive_subspace(size: usize) -> Result<Self, DomainError> {
        Self::from_additive_plan(TransformPlan::<F>::new(size)?)
    }

    /// Construct an additive subspace from an explicit ordered basis prefix.
    pub fn additive_subspace_with_basis(
        size: usize,
        basis: &[F::Elem],
    ) -> Result<Self, DomainError> {
        Self::from_additive_plan(TransformPlan::<F>::with_basis(size, basis)?)
    }

    /// Construct a default bit-basis affine coset.
    pub fn affine_coset(size: usize, shift: F::Elem) -> Result<Self, DomainError> {
        let plan = if size.is_power_of_two() {
            let basis = OrderedBasis::<F>::prefix(&BitBasis, size.trailing_zeros() as usize);
            TransformPlan::<F>::with_shift(size, &basis, shift)?
        } else {
            return Err(PlanError::InvalidSize { size }.into());
        };
        Self::from_shifted_plan(plan)
    }

    /// Construct an affine coset from an explicit ordered basis prefix.
    pub fn affine_coset_with_basis(
        size: usize,
        basis: &[F::Elem],
        shift: F::Elem,
    ) -> Result<Self, DomainError> {
        Self::from_shifted_plan(TransformPlan::<F>::with_shift(size, basis, shift)?)
    }

    /// Construct from an already prepared unshifted plan.
    pub fn from_additive_plan(plan: TransformPlan<F>) -> Result<Self, DomainError> {
        let mut points = Vec::new();
        reserve_exact::<F::Elem>(&mut points, plan.size(), "additive-domain points")?;
        points.extend((0..plan.size()).map(|index| plan.point_element(index)));
        Ok(Self {
            points,
            kind: DomainKind::Additive(plan),
        })
    }

    /// Construct from an already prepared shifted plan.
    pub fn from_shifted_plan(plan: TransformPlan<F>) -> Result<Self, DomainError> {
        let mut points = Vec::new();
        reserve_exact::<F::Elem>(&mut points, plan.size(), "affine-domain points")?;
        points.extend((0..plan.size()).map(|index| plan.point_element(index)));
        Ok(Self {
            points,
            kind: DomainKind::Affine(plan),
        })
    }

    /// Evaluation points in decoder/transform order.
    #[must_use]
    pub fn points(&self) -> &[F::Elem] {
        &self.points
    }

    /// Number of evaluation points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the domain contains no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Evaluation backend selected by this domain.
    #[must_use]
    pub const fn backend(&self) -> EvaluationBackend {
        match self.kind {
            DomainKind::Arbitrary => EvaluationBackend::Horner,
            DomainKind::Additive(_) => EvaluationBackend::ButterflyFftAdditive,
            DomainKind::Affine(_) => EvaluationBackend::ButterflyFftAffineCoset,
        }
    }

    pub(crate) fn transform_plan(&self) -> Option<&TransformPlan<F>> {
        match &self.kind {
            DomainKind::Arbitrary => None,
            DomainKind::Additive(plan) => Some(plan),
            DomainKind::Affine(plan) => Some(plan),
        }
    }

    pub(crate) fn forward_bytes(
        &self,
        rows: &mut [u8],
        row_len: usize,
    ) -> Result<(), butterfly_fft::error::TransformError> {
        match &self.kind {
            DomainKind::Arbitrary => Ok(()),
            DomainKind::Additive(plan) => plan.forward_bytes(rows, row_len),
            DomainKind::Affine(plan) => plan.forward_bytes(rows, row_len),
        }
    }
}

fn validate_points<F: ButterflyKernels>(points: &[F::Elem]) -> Result<(), DomainError> {
    if points.is_empty() {
        return Err(ConfigError::ZeroParameter {
            parameter: "evaluation-domain length",
        }
        .into());
    }
    if (points.len() as u128) > F::ORDER {
        return Err(ConfigError::FieldCapacityExceeded {
            code_length: points.len(),
            field_order: F::ORDER,
        }
        .into());
    }
    for second in 1..points.len() {
        if let Some(first) = points[..second]
            .iter()
            .position(|point| point == &points[second])
        {
            return Err(DomainError::DuplicatePoint { first, second });
        }
    }
    Ok(())
}

fn reserve_exact<T>(
    values: &mut Vec<T>,
    additional: usize,
    context: &'static str,
) -> Result<(), ConfigError> {
    values
        .try_reserve_exact(additional)
        .map_err(|_| ConfigError::AllocationFailed {
            context,
            elements: additional,
            element_size: core::mem::size_of::<T>(),
        })
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use fgf::Gf8B;
    use fgf::field::Field;

    use super::{EvaluationDomain, reserve_exact};
    use crate::ConfigError;

    fn gf8(value: u8) -> <Gf8B as Field>::Elem {
        Gf8B::decode(&[value])
    }

    #[test]
    fn reserve_exact_reports_unreservable_requests() {
        let mut values: Vec<u8> = Vec::new();
        assert!(matches!(
            reserve_exact(&mut values, usize::MAX, "test buffer"),
            Err(ConfigError::AllocationFailed { .. })
        ));
        reserve_exact(&mut values, 0, "test buffer").unwrap();
    }

    #[test]
    fn forward_bytes_covers_arbitrary_and_affine_domains() {
        let arbitrary = EvaluationDomain::<Gf8B>::arbitrary(vec![gf8(1), gf8(2)]).unwrap();
        let mut rows = vec![0u8; 2 * Gf8B::BYTES];
        arbitrary.forward_bytes(&mut rows, Gf8B::BYTES).unwrap();

        let coset = EvaluationDomain::<Gf8B>::affine_coset(8, gf8(0x80)).unwrap();
        let row_len = 2 * Gf8B::BYTES;
        let mut packed = vec![0u8; coset.len() * row_len];
        coset.forward_bytes(&mut packed, row_len).unwrap();

        let subspace = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
        let mut packed = vec![0u8; subspace.len() * row_len];
        subspace.forward_bytes(&mut packed, row_len).unwrap();
    }
}

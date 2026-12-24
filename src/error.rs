//! Typed error definitions for `gs-engine`.
//!
//! Public errors stay strictly backend-opaque (`A2`) and distinguish layout
//! overflows, allocation refusals, explicit resource caps, parameter
//! infeasibility, and malformed soft/multiplicity inputs cleanly.

use core::error::Error as CoreError;
use core::fmt;

use poly_ring::{
    AlekhnovichError, AllocationError, ArbitraryDomainError, RemainderError, ResourceLimitError,
    RothRuckensteinError,
};
use polymat::{MatrixError, ReduceError};
use softmetric::MetricError;

/// Failure returned by `gs-engine` planning, assignment, interpolation, or decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A byte count, index, monomial count, or buffer layout overflows `usize`.
    GeometryOverflow {
        /// Static description of the overflowing resource.
        resource: &'static str,
    },
    /// Heap buffer reservation failed for `bytes`.
    ReserveFailed {
        /// Requested reservation size in bytes.
        bytes: usize,
    },
    /// Operation demand exceeded a caller-configured [`crate::params::Limits`] bound.
    ResourceLimit {
        /// Name of the bounded resource.
        resource: &'static str,
        /// Required amount for the operation.
        required: usize,
        /// Configured ceiling.
        limit: usize,
    },
    /// No feasible GS `(multiplicity, y_degree, weighted_degree)` exists for the parameters.
    NoFeasibleParameters {
        /// Number of non-erased active coordinates.
        active: usize,
        /// Code dimension `k`.
        dimension: usize,
        /// Requested decoding radius.
        radius: usize,
    },
    /// Non-erased evaluation points do not determine a degree-`< k` message polynomial.
    InsufficientSupport {
        /// Active coordinate count.
        active: usize,
        /// Code dimension `k`.
        dimension: usize,
    },
    /// Candidate bivariate monomial space `A(D, l)` does not strictly exceed constraint cost `C`.
    InsufficientInterpolationSpace {
        /// Available monomial count `A(D, l)`.
        monomials: usize,
        /// Imposed linear constraint count `C`.
        constraints: usize,
    },
    /// Selected GS `(weighted_degree, multiplicity, radius)` cannot certify `radius`-bounded agreement.
    InsufficientAgreement {
        /// Weighted degree bound `D`.
        weighted_degree: usize,
        /// Required multiplicity score `s * (active - radius)`.
        agreement_score: usize,
    },
    /// Duplicate symbol coordinate supplied for the same interpolation point / sparse row.
    DuplicateSymbol {
        /// Coordinate index in `[0, rows)`.
        coordinate: usize,
    },
    /// Soft reliability value is `NaN`, `+inf`, or outside valid finite domain at `coordinate`.
    InvalidReliability {
        /// Coordinate index in `[0, rows)`.
        coordinate: usize,
    },
    /// Every symbol at `coordinate` has zero probability / `-inf` log-likelihood.
    ImpossibleRow {
        /// Coordinate index in `[0, rows)`.
        coordinate: usize,
    },
    /// Configured KV assignment budget could not be satisfied cleanly (e.g. cost cap undershot or empty support).
    UnsatisfiedAssignmentBudget {
        /// Requested assignment budget or total.
        requested: usize,
        /// Assigned total achieved or realizable.
        assigned: usize,
    },
    /// All rows are uninformative (erased/uniform) under a sparse/KV decode call.
    NoInformation,
    /// Supplied algebraic-geometry curve, divisor, or evaluation support is invalid.
    InvalidCurveGeometry {
        /// Static description of the violated curve-geometry requirement.
        reason: &'static str,
    },
    /// Upstream algebraic function-field computation failed.
    CurveComputationFailed {
        /// Static description of the algebraic computation failure.
        reason: &'static str,
    },
    /// Field characteristic is too small to certify the linear-algebraic list-size bound.
    SmallCharacteristic {
        /// Characteristic `p` of the base finite field.
        characteristic: u128,
        /// Code dimension `k`.
        dimension: usize,
        /// Linear-algebraic interpolation order `s`.
        order: usize,
    },
    /// Invalid dilation generator, anchor orbit, folding factor, or interpolation order.
    InvalidOrder {
        /// Static description of the violated order or orbit requirement.
        reason: &'static str,
    },
}

impl fmt::Display for Error {
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GeometryOverflow { resource } => {
                write!(formatter, "geometry overflow computing {resource}")
            }
            Self::ReserveFailed { bytes } => {
                write!(formatter, "failed to reserve {bytes} bytes")
            }
            Self::ResourceLimit {
                resource,
                required,
                limit,
            } => {
                write!(
                    formatter,
                    "{resource} requires {required}, exceeding configured limit {limit}"
                )
            }
            Self::NoFeasibleParameters {
                active,
                dimension,
                radius,
            } => {
                write!(
                    formatter,
                    "no feasible GS parameters for active={active}, k={dimension}, radius={radius}"
                )
            }
            Self::InsufficientSupport { active, dimension } => {
                write!(
                    formatter,
                    "insufficient active support {active} for code dimension {dimension}"
                )
            }
            Self::InsufficientInterpolationSpace {
                monomials,
                constraints,
            } => {
                write!(
                    formatter,
                    "interpolation monomial count {monomials} must exceed constraint cost {constraints}"
                )
            }
            Self::InsufficientAgreement {
                weighted_degree,
                agreement_score,
            } => {
                write!(
                    formatter,
                    "weighted degree {weighted_degree} must be strictly less than agreement score {agreement_score}"
                )
            }
            Self::DuplicateSymbol { coordinate } => {
                write!(formatter, "duplicate symbol at coordinate {coordinate}")
            }
            Self::InvalidReliability { coordinate } => {
                write!(
                    formatter,
                    "invalid soft reliability at coordinate {coordinate}"
                )
            }
            Self::ImpossibleRow { coordinate } => {
                write!(
                    formatter,
                    "all symbols impossible at coordinate {coordinate}"
                )
            }
            Self::UnsatisfiedAssignmentBudget {
                requested,
                assigned,
            } => {
                write!(
                    formatter,
                    "assignment budget {requested} could not be realized (assigned {assigned})"
                )
            }
            Self::NoInformation => {
                write!(formatter, "soft input contains no informative coordinates")
            }
            Self::InvalidCurveGeometry { reason } => {
                write!(formatter, "invalid curve code geometry: {reason}")
            }
            Self::CurveComputationFailed { reason } => {
                write!(formatter, "curve algebraic computation failed: {reason}")
            }
            Self::SmallCharacteristic {
                characteristic,
                dimension,
                order,
            } => {
                write!(
                    formatter,
                    "field characteristic {characteristic} is smaller than dimension {dimension} for certified order {order}"
                )
            }
            Self::InvalidOrder { reason } => {
                write!(
                    formatter,
                    "invalid linear-algebraic order or orbit: {reason}"
                )
            }
        }
    }
}

impl CoreError for Error {}

impl From<AllocationError> for Error {
    fn from(error: AllocationError) -> Self {
        let Some(bytes) = error.elements.checked_mul(error.element_size) else {
            return Self::GeometryOverflow {
                resource: error.context,
            };
        };
        Self::ReserveFailed { bytes }
    }
}

impl From<RemainderError> for Error {
    fn from(error: RemainderError) -> Self {
        match error {
            RemainderError::Allocation(alloc) => Self::from(alloc),
            _ => unreachable!(
                "gs-engine only invokes polynomial division by validated nonzero divisors"
            ),
        }
    }
}

impl From<ArbitraryDomainError> for Error {
    fn from(error: ArbitraryDomainError) -> Self {
        match error {
            ArbitraryDomainError::Allocation(alloc) => Self::from(alloc),
            ArbitraryDomainError::DuplicatePoint(_) => {
                unreachable!("gs-engine validates support points prior to arbitrary interpolation")
            }
            _ => unreachable!("auditable upstream ArbitraryDomainError variant"),
        }
    }
}

impl Error {
    #[allow(dead_code)]
    pub(crate) fn from_matrix_error(
        error: &MatrixError,
        element_bytes: usize,
        entry_bytes: usize,
    ) -> Self {
        match error {
            MatrixError::GeometryOverflow { context } => {
                Self::GeometryOverflow { resource: context }
            }
            MatrixError::AllocationFailed { entries } => {
                let Some(bytes) = entries.checked_mul(entry_bytes) else {
                    return Self::GeometryOverflow {
                        resource: "matrix workspace",
                    };
                };
                Self::ReserveFailed { bytes }
            }
            MatrixError::Polynomial(alloc) => Self::from(*alloc),
            MatrixError::Reduction(ReduceError::AllocationFailed { entries }) => {
                let Some(bytes) =
                    entries.checked_mul(element_bytes.max(core::mem::size_of::<Option<usize>>()))
                else {
                    return Self::GeometryOverflow {
                        resource: "module reduction schedule",
                    };
                };
                Self::ReserveFailed { bytes }
            }
            _ => unreachable!("gs-engine constructs valid matrices and shifts for polymat"),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn from_metric_error(error: &MetricError) -> Self {
        match *error {
            MetricError::InvalidReliability { row, .. } => {
                Self::InvalidReliability { coordinate: row }
            }
            MetricError::ImpossibleRow { row } => Self::ImpossibleRow { coordinate: row },
            MetricError::UnnormalizedRow { row } => Self::InvalidReliability { coordinate: row },
            _ => unreachable!("gs-engine validates view geometry prior to softmetric dispatch"),
        }
    }

    pub(crate) fn from_roth_ruckenstein(error: RothRuckensteinError) -> Self {
        match error {
            RothRuckensteinError::Allocation(alloc) => Self::from(alloc),
            RothRuckensteinError::ResourceLimit(ResourceLimitError {
                resource,
                required,
                limit,
                ..
            }) => Self::ResourceLimit {
                resource: map_root_resource_label(resource),
                required,
                limit,
            },
            RothRuckensteinError::ZeroBivariatePolynomial(_) => {
                unreachable!(
                    "interpolated bivariate polynomial passed to root extraction must be nonzero"
                )
            }
            _ => unreachable!("auditable upstream RothRuckensteinError variant"),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn from_alekhnovich(error: AlekhnovichError) -> Self {
        match error {
            AlekhnovichError::Allocation(alloc) => Self::from(alloc),
            AlekhnovichError::ResourceLimit(ResourceLimitError {
                resource,
                required,
                limit,
                ..
            }) => Self::ResourceLimit {
                resource: map_root_resource_label(resource),
                required,
                limit,
            },
            AlekhnovichError::ZeroBivariatePolynomial(_) => {
                unreachable!(
                    "interpolated bivariate polynomial passed to root extraction must be nonzero"
                )
            }
            _ => unreachable!("auditable upstream AlekhnovichError variant"),
        }
    }

    #[cfg(feature = "curve")]
    #[allow(clippy::needless_pass_by_value)]
    pub(crate) fn from_funcfield(error: funcfield::error::Error) -> Self {
        match error {
            funcfield::error::Error::GeometryOverflow { resource } => {
                Self::GeometryOverflow { resource }
            }
            funcfield::error::Error::ReserveFailed { bytes } => Self::ReserveFailed { bytes },
            funcfield::error::Error::ResourceLimit {
                resource,
                required,
                limit,
            } => Self::ResourceLimit {
                resource,
                required,
                limit,
            },
            funcfield::error::Error::InvalidCurveParameters { reason } => {
                Self::InvalidCurveGeometry { reason }
            }
            funcfield::error::Error::InvalidPolynomial { reason }
            | funcfield::error::Error::SingularModel { reason }
            | funcfield::error::Error::InvalidTower { reason, .. }
            | funcfield::error::Error::UnsupportedField { reason, .. } => {
                Self::CurveComputationFailed { reason }
            }
            _ => Self::CurveComputationFailed {
                reason: "function field computation failed",
            },
        }
    }

    #[cfg(any(feature = "curve", feature = "linear"))]
    pub(crate) const fn from_gfm_capacity(
        _error: gfm::CapacityError,
        resource: &'static str,
    ) -> Self {
        Self::GeometryOverflow { resource }
    }
}

fn map_root_resource_label(upstream: &'static str) -> &'static str {
    if upstream.contains("work item") {
        "root work items"
    } else if upstream.contains("output root") {
        "output roots"
    } else if upstream.contains("scratch") {
        "root extraction scratch bytes"
    } else if upstream.contains("coefficient")
        || upstream.contains("family")
        || upstream.contains("families")
    {
        "root extraction intermediate coefficients"
    } else {
        "root extraction resource"
    }
}

#[cfg(all(test, feature = "curve"))]
mod curve_error_tests {
    use alloc::format;

    use super::Error;

    #[test]
    fn maps_funcfield_and_gfm_errors_cleanly_and_displays() {
        assert_eq!(
            Error::from_funcfield(funcfield::error::Error::GeometryOverflow { resource: "deg" }),
            Error::GeometryOverflow { resource: "deg" }
        );
        assert_eq!(
            Error::from_funcfield(funcfield::error::Error::ReserveFailed { bytes: 64 }),
            Error::ReserveFailed { bytes: 64 }
        );
        assert_eq!(
            Error::from_funcfield(funcfield::error::Error::ResourceLimit {
                resource: "precision",
                required: 10,
                limit: 8,
            }),
            Error::ResourceLimit {
                resource: "precision",
                required: 10,
                limit: 8,
            }
        );
        let invalid = Error::from_funcfield(funcfield::error::Error::InvalidCurveParameters {
            reason: "bad param",
        });
        assert_eq!(
            invalid,
            Error::InvalidCurveGeometry {
                reason: "bad param"
            }
        );
        assert!(format!("{invalid}").contains("bad param"));

        let comp = Error::from_funcfield(funcfield::error::Error::InvalidPolynomial {
            reason: "bad poly",
        });
        assert_eq!(comp, Error::CurveComputationFailed { reason: "bad poly" });
        assert!(format!("{comp}").contains("bad poly"));

        assert!(matches!(
            Error::from_funcfield(funcfield::error::Error::DivisionByZero),
            Error::CurveComputationFailed { .. }
        ));
        let cap_err = gfm::dense::Matrix::<fgf::prime::Mersenne31>::zeros(usize::MAX, 2)
            .expect_err("overflow capacity");
        assert_eq!(
            Error::from_gfm_capacity(cap_err, "dense"),
            Error::GeometryOverflow { resource: "dense" }
        );

        // Exercise Display formatting across all public error variants.
        let samples = [
            Error::GeometryOverflow { resource: "x" },
            Error::ReserveFailed { bytes: 8 },
            Error::ResourceLimit {
                resource: "r",
                required: 2,
                limit: 1,
            },
            Error::NoFeasibleParameters {
                active: 8,
                dimension: 3,
                radius: 7,
            },
            Error::InsufficientSupport {
                active: 2,
                dimension: 3,
            },
            Error::InsufficientInterpolationSpace {
                monomials: 4,
                constraints: 5,
            },
            Error::InsufficientAgreement {
                weighted_degree: 5,
                agreement_score: 5,
            },
            Error::DuplicateSymbol { coordinate: 1 },
            Error::InvalidReliability { coordinate: 2 },
            Error::ImpossibleRow { coordinate: 3 },
            Error::UnsatisfiedAssignmentBudget {
                requested: 10,
                assigned: 4,
            },
            Error::NoInformation,
            Error::InvalidCurveGeometry { reason: "geom" },
            Error::CurveComputationFailed { reason: "comp" },
            Error::SmallCharacteristic {
                characteristic: 2,
                dimension: 6,
                order: 2,
            },
            Error::InvalidOrder { reason: "ord" },
        ];
        for err in &samples {
            assert_ne!(format!("{err}"), "");
        }
    }
}

#[cfg(test)]
mod conversion_tests {
    use poly_ring::{
        AlekhnovichError, AllocationError, ArbitraryDomainError, RemainderError,
        ResourceLimitError, RothRuckensteinError,
    };
    use polymat::{MatrixError, ReduceError};
    use softmetric::MetricError;

    use super::Error;

    #[test]
    fn maps_upstream_allocation_and_matrix_errors() {
        let alloc_small = AllocationError {
            context: "poly",
            elements: 8,
            element_size: 4,
        };
        assert_eq!(Error::from(alloc_small), Error::ReserveFailed { bytes: 32 });

        let overflow_alloc = AllocationError {
            context: "huge",
            elements: usize::MAX,
            element_size: 2,
        };
        assert_eq!(
            Error::from(overflow_alloc),
            Error::GeometryOverflow { resource: "huge" }
        );

        assert_eq!(
            Error::from(RemainderError::Allocation(alloc_small)),
            Error::ReserveFailed { bytes: 32 }
        );
        assert_eq!(
            Error::from(ArbitraryDomainError::Allocation(alloc_small)),
            Error::ReserveFailed { bytes: 32 }
        );

        assert_eq!(
            Error::from_matrix_error(&MatrixError::GeometryOverflow { context: "dims" }, 4, 8),
            Error::GeometryOverflow { resource: "dims" }
        );
        assert_eq!(
            Error::from_matrix_error(&MatrixError::AllocationFailed { entries: 6 }, 4, 8),
            Error::ReserveFailed { bytes: 48 }
        );
        assert_eq!(
            Error::from_matrix_error(
                &MatrixError::AllocationFailed {
                    entries: usize::MAX
                },
                4,
                8
            ),
            Error::GeometryOverflow {
                resource: "matrix workspace"
            }
        );
        assert_eq!(
            Error::from_matrix_error(&MatrixError::Polynomial(alloc_small), 4, 8),
            Error::ReserveFailed { bytes: 32 }
        );
        assert_eq!(
            Error::from_matrix_error(
                &MatrixError::Reduction(ReduceError::AllocationFailed { entries: 4 }),
                4,
                8,
            ),
            Error::ReserveFailed {
                bytes: 4 * 4usize.max(core::mem::size_of::<Option<usize>>()),
            }
        );
        assert_eq!(
            Error::from_matrix_error(
                &MatrixError::Reduction(ReduceError::AllocationFailed {
                    entries: usize::MAX,
                }),
                4,
                8,
            ),
            Error::GeometryOverflow {
                resource: "module reduction schedule"
            }
        );
    }

    #[test]
    fn maps_upstream_metric_and_root_errors() {
        let alloc_small = AllocationError {
            context: "poly",
            elements: 8,
            element_size: 4,
        };
        assert_eq!(
            Error::from_metric_error(&MetricError::InvalidReliability { row: 2, index: 1 }),
            Error::InvalidReliability { coordinate: 2 }
        );
        assert_eq!(
            Error::from_metric_error(&MetricError::ImpossibleRow { row: 3 }),
            Error::ImpossibleRow { coordinate: 3 }
        );
        assert_eq!(
            Error::from_metric_error(&MetricError::UnnormalizedRow { row: 5 }),
            Error::InvalidReliability { coordinate: 5 }
        );

        assert_eq!(
            Error::from_roth_ruckenstein(RothRuckensteinError::Allocation(alloc_small)),
            Error::ReserveFailed { bytes: 32 }
        );
        for (raw, expected) in [
            ("rr work item queue", "root work items"),
            ("rr output root count", "output roots"),
            ("rr scratch workspace", "root extraction scratch bytes"),
            (
                "rr coefficient buffer",
                "root extraction intermediate coefficients",
            ),
            (
                "rr families table",
                "root extraction intermediate coefficients",
            ),
            ("rr mystery limit", "root extraction resource"),
        ] {
            let lim = ResourceLimitError {
                resource: raw,
                required: 9,
                limit: 4,
            };
            assert_eq!(
                Error::from_roth_ruckenstein(RothRuckensteinError::ResourceLimit(lim)),
                Error::ResourceLimit {
                    resource: expected,
                    required: 9,
                    limit: 4,
                }
            );
        }

        assert_eq!(
            Error::from_alekhnovich(AlekhnovichError::Allocation(alloc_small)),
            Error::ReserveFailed { bytes: 32 }
        );
        assert_eq!(
            Error::from_alekhnovich(AlekhnovichError::ResourceLimit(ResourceLimitError {
                resource: "scratch",
                required: 12,
                limit: 8,
            })),
            Error::ResourceLimit {
                resource: "root extraction scratch bytes",
                required: 12,
                limit: 8,
            }
        );
    }
}

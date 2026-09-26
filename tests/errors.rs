//! Error taxonomy: Display coverage and conversion structure.
//!
//! Every `Display` arm delegates to one stable, operation-specific message;
//! every `From` conversion lands in its documented target variant. These tests
//! exercise each arm and each conversion so the taxonomy stays covered.

use gs_engine::params::{interpolation_constraints, interpolation_monomials};
use gs_engine::{
    ConfigError, DecodeError, DomainError, GsParameters, InterpolationError, ParameterLimits,
};

fn renders(error: &impl core::fmt::Display) -> alloc::string::String {
    use alloc::string::ToString;
    error.to_string()
}

extern crate alloc;

#[test]
fn config_error_messages_name_the_failing_parameter() {
    let cases: &[(ConfigError, &str)] = &[
        (
            ConfigError::ZeroParameter {
                parameter: "code length",
            },
            "code length must be nonzero",
        ),
        (
            ConfigError::DegreeOutOfRange {
                max_degree: 15,
                code_length: 15,
            },
            "maximum candidate degree 15 must be below code length 15",
        ),
        (
            ConfigError::RadiusOutOfRange {
                target_radius: 15,
                code_length: 15,
            },
            "target radius 15 must be below code length 15",
        ),
        (
            ConfigError::FieldCapacityExceeded {
                code_length: 300,
                field_order: 256,
            },
            "code length 300 exceeds the field order 256",
        ),
        (
            ConfigError::GeometryOverflow { context: "rows" },
            "rows exceeds the platform's addressable geometry",
        ),
        (
            ConfigError::ResourceLimitExceeded {
                resource: "basis",
                required: 9,
                limit: 4,
            },
            "basis requires 9, exceeding the configured limit 4",
        ),
        (
            ConfigError::InsufficientInterpolationSpace {
                monomials: 45,
                constraints: 45,
            },
            "45 interpolation monomials cannot satisfy 45 constraints",
        ),
        (
            ConfigError::InsufficientAgreement {
                weighted_degree: 18,
                agreement_multiplicity: 18,
            },
            "weighted degree 18 is not below agreement multiplicity 18",
        ),
        (
            ConfigError::NoFeasibleParameters {
                target_radius: 6,
                max_multiplicity: 1,
                max_y_degree: 2,
            },
            "no parameters reach radius 6 with multiplicity <= 1 and Y-degree <= 2",
        ),
        (
            ConfigError::AllocationFailed {
                context: "buffer",
                elements: 8,
                element_size: 2,
            },
            "could not reserve 8 elements of 2 bytes for buffer",
        ),
    ];
    for (error, expected) in cases {
        assert_eq!(renders(error), *expected);
    }
}

#[test]
fn domain_error_messages_name_the_failing_point() {
    assert_eq!(
        renders(&DomainError::DuplicatePoint {
            first: 0,
            second: 2
        }),
        "evaluation points at indices 0 and 2 are equal"
    );
    assert_eq!(
        renders(&DomainError::LengthMismatch {
            expected: 4,
            got: 2
        }),
        "evaluation domain has 2 points, but decoder parameters require 4"
    );
    // Delegation arms forward to the wrapped error without rewording.
    let inner = DomainError::Config(ConfigError::ZeroParameter {
        parameter: "evaluation-domain length",
    });
    assert_eq!(renders(&inner), "evaluation-domain length must be nonzero");
    let limits = ParameterLimits::new(8, 16, usize::MAX, usize::MAX);
    let invalid = GsParameters::new::<fgf::Gf16>(15, 4, 6, 2, 4, 16, limits).unwrap_err();
    assert_eq!(renders(&DomainError::Config(invalid)), renders(&invalid));
}

#[test]
fn decode_error_conversions_land_in_their_documented_variant() {
    let config = DecodeError::from(ConfigError::ZeroParameter {
        parameter: "code length",
    });
    assert!(matches!(
        config,
        DecodeError::Config(ConfigError::ZeroParameter { .. })
    ));
    let domain = DecodeError::from(DomainError::DuplicatePoint {
        first: 0,
        second: 1,
    });
    assert!(matches!(
        domain,
        DecodeError::Domain(DomainError::DuplicatePoint { .. })
    ));
    let interpolation = DecodeError::from(InterpolationError::InvalidResult { reason: "shape" });
    assert!(matches!(
        interpolation,
        DecodeError::Interpolation(InterpolationError::InvalidResult { .. })
    ));
    let poly_config = DecodeError::from(poly_ring::ConfigError::ZeroParameter {
        parameter: "length",
    });
    assert!(matches!(poly_config, DecodeError::Polynomial(_)));
    assert_eq!(renders(&poly_config), "length must be nonzero");
    let poly_direct = DecodeError::from(poly_ring::PolynomialError::Config(
        poly_ring::ConfigError::ZeroParameter { parameter: "width" },
    ));
    assert!(matches!(poly_direct, DecodeError::Polynomial(_)));
    assert_eq!(renders(&poly_direct), "width must be nonzero");
    let transform = DecodeError::from(butterfly_fft::error::TransformError::GeometryOverflow);
    assert!(matches!(transform, DecodeError::Transform(_)));
    assert_eq!(
        renders(&transform),
        renders(&butterfly_fft::error::TransformError::GeometryOverflow)
    );
    // Delegation arms reproduce the wrapped message.
    assert_eq!(
        renders(&DecodeError::Polynomial(
            poly_ring::PolynomialError::Config(poly_ring::ConfigError::ZeroParameter {
                parameter: "length"
            },)
        )),
        "length must be nonzero"
    );
    let roots = DecodeError::from(poly_ring::RootError::ZeroBivariatePolynomial);
    assert!(matches!(roots, DecodeError::Roots(_)));
    assert_eq!(
        renders(&roots),
        "the zero bivariate polynomial has every polynomial as a root"
    );
    assert_eq!(
        renders(&DecodeError::ReceivedLength {
            expected: 4,
            got: 3
        }),
        "received word has length 3, but decoder plan requires 4"
    );
    assert_eq!(
        renders(&DecodeError::InternalInvariant { reason: "shape" }),
        "decoder invariant failed: shape"
    );
    assert_eq!(
        renders(&DecodeError::BatchLengthMismatch {
            received: 4,
            scratches: 3,
            outputs: 4
        }),
        "batch length mismatch: 4 received words, 3 scratches, 4 outputs"
    );
    assert_eq!(
        renders(&DecodeError::Domain(DomainError::TransformPlan(
            butterfly_fft::error::PlanError::InvalidSize { size: 7 }
        ))),
        renders(&butterfly_fft::error::PlanError::InvalidSize { size: 7 })
    );
    // Delegation arms reproduce the wrapped message.
    assert_eq!(renders(&config), "code length must be nonzero");
    assert_eq!(
        renders(&domain),
        "evaluation points at indices 0 and 1 are equal"
    );
    assert_eq!(
        renders(&interpolation),
        "interpolation produced an invalid result: shape"
    );
}

#[test]
fn interpolation_error_messages_name_the_failing_constraint() {
    assert_eq!(
        renders(&InterpolationError::LengthMismatch {
            expected: 15,
            points: 14,
            values: 15
        }),
        "interpolation expected 15 points, got 14 points and 15 values"
    );
    assert_eq!(
        renders(&InterpolationError::DuplicatePoint {
            first: 2,
            second: 7
        }),
        "evaluation points 2 and 7 are equal"
    );
    assert_eq!(
        renders(&InterpolationError::InvalidResult { reason: "shape" }),
        "interpolation produced an invalid result: shape"
    );
    assert_eq!(
        renders(&InterpolationError::ConstraintViolation {
            point_index: 1,
            x_order: 2,
            y_order: 0
        }),
        "interpolation violates constraint (1, 2, 0)"
    );
    let reduce = InterpolationError::from(polymat::ReduceError::DegreeOverflow {
        degree: 3,
        shift: usize::MAX,
    });
    assert!(matches!(reduce, InterpolationError::Reduction(_)));
    assert_eq!(
        renders(&reduce),
        renders(&polymat::ReduceError::DegreeOverflow {
            degree: 3,
            shift: usize::MAX,
        })
    );
    let transform =
        InterpolationError::from(butterfly_fft::error::TransformError::GeometryOverflow);
    assert!(matches!(transform, InterpolationError::Transform(_)));
    assert_eq!(
        renders(&transform),
        renders(&butterfly_fft::error::TransformError::GeometryOverflow)
    );
    let poly_wrapped = InterpolationError::from(poly_ring::PolynomialError::Config(
        poly_ring::ConfigError::ZeroParameter {
            parameter: "length",
        },
    ));
    assert!(matches!(poly_wrapped, InterpolationError::Polynomial(_)));
    let ring_config = InterpolationError::from(poly_ring::ConfigError::ZeroParameter {
        parameter: "length",
    });
    assert!(matches!(ring_config, InterpolationError::Polynomial(_)));
    let config_wrapped = InterpolationError::from(ConfigError::ZeroParameter {
        parameter: "code length",
    });
    assert!(matches!(config_wrapped, InterpolationError::Config(_)));
    assert_eq!(renders(&config_wrapped), "code length must be nonzero");
    assert_eq!(renders(&poly_wrapped), "length must be nonzero");
    assert_eq!(renders(&ring_config), "length must be nonzero");
}

#[test]
fn interpolation_helpers_reject_overflowing_counts() {
    assert!(matches!(
        interpolation_constraints(usize::MAX, usize::MAX),
        Err(ConfigError::GeometryOverflow { .. })
    ));
    assert!(matches!(
        interpolation_monomials(usize::MAX, usize::MAX, 0),
        Err(ConfigError::GeometryOverflow { .. })
    ));
    assert!(matches!(
        interpolation_constraints(0, 1),
        Err(ConfigError::ZeroParameter { .. })
    ));
    assert!(matches!(
        interpolation_constraints(4, 0),
        Err(ConfigError::ZeroParameter { .. })
    ));
}

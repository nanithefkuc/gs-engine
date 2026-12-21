//! Validated AG evaluation-code geometry `C_L(D, G)` and anchor-place selection.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use funcfield::divisor::Divisor;
use funcfield::field::FunctionField;
use funcfield::params::Limits as FuncFieldLimits;
use funcfield::place::{LocalParameter, PlaceKey, RationalPlace};
use funcfield::space::{EvaluationPlan, RiemannRochSpace};
use gfm::dense::Ple;

use crate::error::Error;

/// Validated multipoint algebraic-geometry evaluation code `C_L(D, G)`.
///
/// Guarantees:
/// - `places` is non-empty, all places belong to `space.field()`, and all have
///   distinct [`PlaceKey`]s;
/// - `space.divisor()` has zero coefficient at every place in `places`;
/// - `space.dimension() >= 1`;
/// - the evaluation map `L(G) -> Fq^n` is injective.
#[derive(Clone, Debug)]
pub struct Geometry<F: FieldBuffer> {
    space: RiemannRochSpace<F>,
    places: Vec<RationalPlace<F>>,
    evaluation_plan: EvaluationPlan<F>,
    parameters: Vec<LocalParameter<F>>,
    divisor_degree: usize,
    genus: usize,
}

impl<F: FieldBuffer> Geometry<F> {
    /// Validate `(space, places)` and prepare its evaluation plan and canonical
    /// local uniformizers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveGeometry`] if `places` is empty, contains
    /// duplicates or cross-field places, intersects `supp(G)`, `dim L(G) == 0`,
    /// or evaluation is not injective; or [`Error::ResourceLimit`],
    /// [`Error::ReserveFailed`], or [`Error::GeometryOverflow`] from upstream
    /// preparation.
    pub fn new(
        space: RiemannRochSpace<F>,
        places: Vec<RationalPlace<F>>,
        limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        if places.is_empty() {
            return Err(Error::InvalidCurveGeometry {
                reason: "evaluation support must be nonempty",
            });
        }
        let field = space.field();
        let divisor = space.divisor();
        for place in &places {
            if !field.owns_place(place.as_place()) {
                return Err(Error::InvalidCurveGeometry {
                    reason: "evaluation place belongs to a different function field",
                });
            }
            if divisor.coefficient(place.as_place()) != 0 {
                return Err(Error::InvalidCurveGeometry {
                    reason: "divisor support must be disjoint from evaluation places",
                });
            }
        }
        let mut keys = Vec::new();
        keys.try_reserve_exact(places.len())
            .map_err(|_| Error::ReserveFailed {
                bytes: places
                    .len()
                    .saturating_mul(core::mem::size_of::<&PlaceKey>()),
            })?;
        for place in &places {
            keys.push(place.key());
        }
        keys.sort_unstable();
        if keys.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(Error::InvalidCurveGeometry {
                reason: "evaluation places must be distinct",
            });
        }

        let dimension = space.dimension();
        if dimension == 0 {
            return Err(Error::InvalidCurveGeometry {
                reason: "Riemann-Roch space dimension must be positive",
            });
        }
        let deg_g_i64 = divisor.degree().map_err(Error::from_funcfield)?;
        let divisor_degree =
            usize::try_from(deg_g_i64).map_err(|_| Error::InvalidCurveGeometry {
                reason: "divisor degree must be nonnegative",
            })?;

        let code_length = places.len();
        if code_length < dimension {
            return Err(Error::InvalidCurveGeometry {
                reason: "evaluation map is not injective on L(G)",
            });
        }

        let evaluation_plan = space
            .evaluation_plan(places.clone(), limits)
            .map_err(Error::from_funcfield)?;

        if divisor_degree >= code_length {
            let eval_matrix = evaluation_plan.to_matrix().map_err(Error::from_funcfield)?;
            if Ple::decompose(eval_matrix).rank() != dimension {
                return Err(Error::InvalidCurveGeometry {
                    reason: "evaluation map is not injective on L(G)",
                });
            }
        }

        let mut parameters = Vec::new();
        parameters
            .try_reserve_exact(code_length)
            .map_err(|_| Error::ReserveFailed {
                bytes: code_length.saturating_mul(core::mem::size_of::<LocalParameter<F>>()),
            })?;
        for place in &places {
            parameters.push(
                field
                    .canonical_parameter(place)
                    .map_err(Error::from_funcfield)?,
            );
        }

        let genus = field.genus();
        Ok(Self {
            space,
            places,
            evaluation_plan,
            parameters,
            divisor_degree,
            genus,
        })
    }

    /// Underlying message Riemann–Roch space `L(G)`.
    #[must_use]
    pub const fn space(&self) -> &RiemannRochSpace<F> {
        &self.space
    }

    /// Owning algebraic function field.
    #[must_use]
    pub fn field(&self) -> &FunctionField<F> {
        self.space.field()
    }

    /// Code divisor `G`.
    #[must_use]
    pub const fn divisor(&self) -> &Divisor<F> {
        self.space.divisor()
    }

    /// Ordered evaluation support places `D = P_0 + ... + P_{n-1}`.
    #[must_use]
    pub fn places(&self) -> &[RationalPlace<F>] {
        &self.places
    }

    /// Precomputed evaluation plan for `L(G)` at `places()`.
    #[must_use]
    pub const fn evaluation_plan(&self) -> &EvaluationPlan<F> {
        &self.evaluation_plan
    }

    /// Code length `n = |D|`.
    #[must_use]
    pub fn code_length(&self) -> usize {
        self.places.len()
    }

    /// Code dimension `k = dim L(G)`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.space.dimension()
    }

    /// Curve genus `g`.
    #[must_use]
    pub const fn genus(&self) -> usize {
        self.genus
    }

    /// Nonnegative degree `deg(G)` of the code divisor.
    #[must_use]
    pub const fn divisor_degree(&self) -> usize {
        self.divisor_degree
    }

    /// Goppa designed minimum distance `max(0, n - deg(G))`.
    #[must_use]
    pub fn designed_distance(&self) -> usize {
        self.code_length().saturating_sub(self.divisor_degree)
    }

    pub(crate) fn parameters(&self) -> &[LocalParameter<F>] {
        &self.parameters
    }

    pub(crate) fn place_in_support(&self, key: &PlaceKey) -> bool {
        self.places.iter().any(|p| p.key() == key)
    }
}

/// Choose the deterministic degree-1 rational anchor place `A` for the pinned
/// filtration `B_Delta = B_* + (Delta - deg B_*) A`:
///
/// 1. rational place in `supp(G)` with largest `PlaceKey` (always disjoint from `D`);
/// 2. first rational place outside `D` from `field.infinite_places()` or a
///    bounded small-`x` fibre probe (never calling `field.rational_places()`);
/// 3. fallback `A = places[0] in D` (handled via local trivialization).
pub(crate) fn select_anchor<F: FieldBuffer>(
    geometry: &Geometry<F>,
) -> Result<(RationalPlace<F>, bool), Error> {
    // 1. Largest PlaceKey rational place in supp(G).
    for (place, coeff) in geometry.divisor().terms().iter().rev() {
        if *coeff != 0
            && let Some(rational) = place.as_rational()
        {
            return Ok((rational, false));
        }
    }

    let field = geometry.field();

    // 2a. First rational infinite place outside D.
    for place in field.infinite_places() {
        if let Some(rational) = place.as_rational()
            && !geometry.place_in_support(rational.key())
        {
            return Ok((rational, false));
        }
    }

    // 2b. Bounded small-x fibre probe (never enumerates the full field).
    let probe_limit = F::ORDER.min((geometry.code_length() as u128).saturating_add(64));
    for idx in 0..probe_limit {
        let alpha = Elem::<F>::from_index(idx).expect("idx < F::ORDER");
        let fibre = field.places_above_x(alpha).map_err(Error::from_funcfield)?;
        for place in fibre {
            if let Some(rational) = place.try_into_rational()
                && !geometry.place_in_support(rational.key())
            {
                return Ok((rational, false));
            }
        }
    }

    // 3. All probed rational places lie in D: anchor at P_0 in D.
    Ok((geometry.places()[0].clone(), true))
}

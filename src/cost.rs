//! Private interpolation and decoding route cost models and crossovers (`A2`).
//!
//! Exposed only when re-exported through [`crate::internals`] for calibration and
//! differential tests; stable public APIs never expose route names or thresholds.

/// Interpolation algorithm selected for a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpolationRoute {
    /// Iterative shifted Kötter interpolation with incremental local Hasse jets.
    Koetter,
    /// Triangular layer decomposition followed by shifted weak-Popov module reduction.
    Module,
    /// Uniform Guruswami–Sudan re-encoding via single division `R = Psi * R_tilde + e`.
    UniformReencode,
    /// Factored Kötter–Vardy re-encoding over the top-`k` dominant coordinates.
    FactoredKvReencode,
}

/// Structural features governing general non-uniform [`crate::interpolation::Interpolator`] routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneralCostKey {
    /// Number of domain evaluation points `n`.
    pub code_length: usize,
    /// Bivariate `Y`-degree bound `l`.
    pub y_degree: usize,
    /// Total imposed linear Hasse equation count `C`.
    pub constraints: usize,
    /// Whether the prepared domain uses a fast additive-FFT or NTT plan.
    pub has_structured_domain: bool,
    /// Some uniform multiplicity `s` when all rows share one symbol with multiplicity `s`.
    pub uniform_multiplicity: Option<usize>,
}

/// Structural features governing uniform Guruswami–Sudan [`crate::gs::Decoder`] routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformCostKey {
    /// Active domain length `n`.
    pub code_length: usize,
    /// Message dimension `k`.
    pub dimension: usize,
    /// Uniform interpolation multiplicity `s`.
    pub multiplicity: usize,
    /// Bivariate `Y`-degree bound `l`.
    pub y_degree: usize,
    /// Whether the prepared domain uses a fast additive-FFT or NTT plan.
    pub has_structured_domain: bool,
    /// Whether a prepared uniform re-encoding factorization is available (`k < n` and `s >= 1`).
    pub can_reencode: bool,
}

/// Structural features governing Kötter–Vardy [`crate::kv::Decoder`] routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCostKey {
    /// Code length `n`.
    pub code_length: usize,
    /// Message dimension `k`.
    pub dimension: usize,
    /// Count of coordinate rows carrying at least one nonzero multiplicity.
    pub active_rows: usize,
    /// Bivariate `Y`-degree bound `l`.
    pub y_degree: usize,
    /// Total imposed linear Hasse equation count `C`.
    pub constraints: usize,
    /// Whether the prepared domain uses a fast additive-FFT or NTT plan.
    pub has_structured_domain: bool,
    /// Packed field element size in bytes (`F::BYTES`).
    pub element_bytes: usize,
}

/// Minimum constraint threshold favoring module reduction over Kötter on general matrices.
pub(crate) const GENERAL_MODULE_MIN_CONSTRAINTS: usize = 30;

/// Minimum constraint threshold when a fast structured transform accelerates layer interpolation.
pub(crate) const GENERAL_STRUCTURED_MODULE_MIN_CONSTRAINTS: usize = 24;

/// Minimum `multiplicity * y_degree` product favoring uniform GS re-encoding when `dimension >= 4`.
pub(crate) const UNIFORM_REENCODE_MIN_SL: usize = 4;

/// Minimum constraint threshold favoring factored KV re-encoding on small active supports.
pub(crate) const KV_REENCODE_MIN_CONSTRAINTS: usize = 48;

/// Maximum active coordinate count where factored KV re-encoding outperforms full module reduction.
pub(crate) const KV_REENCODE_MAX_ACTIVE_ROWS: usize = 24;

/// Minimum field element byte width favoring factored KV re-encoding on long codes.
pub(crate) const KV_REENCODE_WIDE_FIELD_MIN_BYTES: usize = 4;

/// Select interpolation route for general [`crate::interpolation::Interpolator`] requests.
#[must_use]
pub const fn select_general_route(key: GeneralCostKey) -> InterpolationRoute {
    if key.y_degree == 0 || key.constraints == 0 {
        return InterpolationRoute::Koetter;
    }
    if key.constraints >= GENERAL_MODULE_MIN_CONSTRAINTS
        || (key.has_structured_domain
            && key.code_length >= 16
            && key.constraints >= GENERAL_STRUCTURED_MODULE_MIN_CONSTRAINTS)
        || (matches!(key.uniform_multiplicity, Some(s) if s >= 2)
            && key.has_structured_domain
            && key.code_length >= 16)
    {
        return InterpolationRoute::Module;
    }
    InterpolationRoute::Koetter
}

/// Select interpolation route for full-support uniform [`crate::gs::Decoder`] calls.
#[must_use]
pub const fn select_uniform_route(key: UniformCostKey) -> InterpolationRoute {
    if key.multiplicity == 0 || key.y_degree == 0 {
        return InterpolationRoute::Koetter;
    }
    let sl = key.multiplicity.saturating_mul(key.y_degree);
    if key.can_reencode
        && key.dimension >= 4
        && key.code_length >= 16
        && sl >= UNIFORM_REENCODE_MIN_SL
    {
        return InterpolationRoute::UniformReencode;
    }
    let s_tri = key
        .multiplicity
        .saturating_mul(key.multiplicity.saturating_add(1))
        / 2;
    let total_cost = key.code_length.saturating_mul(s_tri);
    if total_cost >= GENERAL_MODULE_MIN_CONSTRAINTS
        || (key.has_structured_domain && key.code_length >= 16 && key.multiplicity >= 2)
    {
        return InterpolationRoute::Module;
    }
    InterpolationRoute::Koetter
}

/// Select interpolation route for Kötter–Vardy [`crate::kv::Decoder`] calls.
#[must_use]
pub const fn select_kv_route(key: KvCostKey) -> InterpolationRoute {
    if key.constraints == 0 || key.y_degree == 0 {
        return InterpolationRoute::Koetter;
    }
    if key.active_rows >= key.dimension
        && key.dimension >= 4
        && key.constraints >= KV_REENCODE_MIN_CONSTRAINTS
        && key.active_rows > key.dimension + 4
        && (key.active_rows <= KV_REENCODE_MAX_ACTIVE_ROWS
            || key.element_bytes >= KV_REENCODE_WIDE_FIELD_MIN_BYTES)
    {
        return InterpolationRoute::FactoredKvReencode;
    }
    if key.constraints >= GENERAL_MODULE_MIN_CONSTRAINTS
        || (key.has_structured_domain
            && key.code_length >= 16
            && key.constraints >= GENERAL_STRUCTURED_MODULE_MIN_CONSTRAINTS
            && key.active_rows == key.code_length)
    {
        return InterpolationRoute::Module;
    }
    InterpolationRoute::Koetter
}

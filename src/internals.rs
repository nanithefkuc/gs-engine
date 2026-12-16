//! Feature-gated unstable internals facade (`K5`).
//!
//! Exposes route-forcing helpers, reference Hasse verification, and inspection
//! hooks for differential testing and calibration benchmarks; carries no stability
//! guarantee.

use fgf::FieldBuffer;
use poly_ring::poly::BivariatePolynomial;
use softmetric::qary::QaryView;

use crate::error::Error;
use crate::interpolation::{self, Interpolator, MatrixView};
use crate::kv::{self, SparseView};
use crate::list::CandidateList;
use crate::{gs, params::InterpolationBounds};

pub use crate::cost::{
    GeneralCostKey, InterpolationRoute, KvCostKey, UniformCostKey, select_general_route,
    select_kv_route, select_uniform_route,
};
pub use crate::interpolation::verify::{
    actual_weighted_degree, verify_hasse_rows, verify_hasse_uniform,
};

/// Interpolate a validated `matrix` using an explicit [`InterpolationRoute`].
///
/// Only [`InterpolationRoute::Koetter`] and [`InterpolationRoute::Module`] apply to
/// original-coordinate [`Interpolator`] requests.
///
/// # Errors
///
/// Same error contract as [`Interpolator::interpolate_into`].
#[track_caller]
pub fn interpolate_with_route<F: FieldBuffer>(
    interpolator: &Interpolator<F>,
    matrix: MatrixView<'_, F>,
    bounds: InterpolationBounds,
    workspace: &mut interpolation::Workspace<F>,
    output: &mut BivariatePolynomial<F>,
    route: InterpolationRoute,
) -> Result<interpolation::Report, Error> {
    interpolator.interpolate_with_route_into(matrix, bounds, workspace, output, route)
}

/// Decode a hard-decision GS frame using an explicit [`InterpolationRoute`].
///
/// # Errors
///
/// Same error contract as [`gs::Decoder::decode_into`].
#[track_caller]
pub fn decode_gs_with_route<F: FieldBuffer>(
    decoder: &gs::Decoder<F>,
    received: &[fgf::Elem<F>],
    workspace: &mut gs::Workspace<F>,
    output: &mut CandidateList<F>,
    route: InterpolationRoute,
) -> Result<gs::Report, Error> {
    decoder.decode_with_route_into(received, workspace, output, Some(route))
}

/// Decode a dense soft-decision KV frame using an explicit [`InterpolationRoute`].
///
/// # Errors
///
/// Same error contract as [`kv::Decoder::decode_into`].
#[track_caller]
pub fn decode_kv_with_route<F: FieldBuffer>(
    decoder: &kv::Decoder<F>,
    input: QaryView<'_, F>,
    workspace: &mut kv::Workspace<F>,
    output: &mut CandidateList<F>,
    route: InterpolationRoute,
) -> Result<kv::Report, Error> {
    decoder.decode_with_route_into(input, workspace, output, Some(route))
}

/// Decode a sparse soft-decision KV frame using an explicit [`InterpolationRoute`].
///
/// # Errors
///
/// Same error contract as [`kv::Decoder::decode_sparse_into`].
#[track_caller]
pub fn decode_kv_sparse_with_route<F: FieldBuffer>(
    decoder: &kv::Decoder<F>,
    input: SparseView<'_, F>,
    workspace: &mut kv::Workspace<F>,
    output: &mut CandidateList<F>,
    route: InterpolationRoute,
) -> Result<kv::Report, Error> {
    decoder.decode_sparse_with_route_into(input, workspace, output, Some(route))
}

/// Decode an explicit multiplicity matrix scored against dense [`QaryView`] using an explicit route.
///
/// # Errors
///
/// Same error contract as [`kv::Decoder::decode_matrix_into`].
#[track_caller]
pub fn decode_kv_matrix_with_route<F: FieldBuffer>(
    decoder: &kv::Decoder<F>,
    matrix: MatrixView<'_, F>,
    input: QaryView<'_, F>,
    workspace: &mut kv::Workspace<F>,
    output: &mut CandidateList<F>,
    route: InterpolationRoute,
) -> Result<kv::Report, Error> {
    decoder.decode_matrix_with_route_into(matrix, input, workspace, output, Some(route))
}

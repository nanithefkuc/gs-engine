//! Telemetry report types for curve interpolation and hard/soft list decoding.

use crate::curve::params::Bounds;
use crate::kv::AssignmentReport;

/// Telemetry returned by one call to [`crate::curve::Interpolator::interpolate_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterpolationReport {
    bounds: Bounds,
    constraints: usize,
    effective_degree: usize,
    certified_degree: usize,
    y_degree: usize,
}

impl InterpolationReport {
    pub(crate) const fn new(
        bounds: Bounds,
        constraints: usize,
        effective_degree: usize,
        certified_degree: usize,
        y_degree: usize,
    ) -> Self {
        Self {
            bounds,
            constraints,
            effective_degree,
            certified_degree,
            y_degree,
        }
    }

    /// Active interpolation bounds `(y_degree, degree_bound)`.
    #[must_use]
    pub const fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// Number of Hasse linear constraints satisfied.
    #[must_use]
    pub const fn constraints(&self) -> usize {
        self.constraints
    }

    /// Actual filtered degree of the emitted interpolant.
    #[must_use]
    pub const fn effective_degree(&self) -> usize {
        self.effective_degree
    }

    /// Certified agreement degree `b_cert` such that `S_M(f) > b_cert` implies
    /// `Q(f) = 0` globally in the function field.
    #[must_use]
    pub const fn certified_degree(&self) -> usize {
        self.certified_degree
    }

    /// Actual `Y`-degree of the emitted interpolant.
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }
}

/// Telemetry returned by one curve hard-decision ([`crate::curve::GsDecoder`])
/// or soft-decision ([`crate::curve::KvDecoder`]) decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeReport {
    active: usize,
    erasures: usize,
    bounds: Bounds,
    effective_degree: usize,
    certified_degree: usize,
    y_degree: usize,
    roots_examined: usize,
    candidates: usize,
    certified_candidates: usize,
    assignment: Option<AssignmentReport>,
}

impl DecodeReport {
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        active: usize,
        erasures: usize,
        bounds: Bounds,
        effective_degree: usize,
        certified_degree: usize,
        y_degree: usize,
        roots_examined: usize,
        candidates: usize,
        certified_candidates: usize,
        assignment: Option<AssignmentReport>,
    ) -> Self {
        Self {
            active,
            erasures,
            bounds,
            effective_degree,
            certified_degree,
            y_degree,
            roots_examined,
            candidates,
            certified_candidates,
            assignment,
        }
    }

    /// Count of non-erased active coordinates.
    #[must_use]
    pub const fn active(&self) -> usize {
        self.active
    }

    /// Count of explicitly erased coordinates (`0` for KV calls).
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.erasures
    }

    /// Active interpolation bounds `(y_degree, degree_bound)`.
    #[must_use]
    pub const fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// Actual filtered degree of the interpolated polynomial.
    #[must_use]
    pub const fn effective_degree(&self) -> usize {
        self.effective_degree
    }

    /// Certified agreement degree `b_cert` for this call.
    #[must_use]
    pub const fn certified_degree(&self) -> usize {
        self.certified_degree
    }

    /// Actual `Y`-degree of the interpolated polynomial.
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }

    /// Distinct global roots in `L(G)` found prior to selection/likelihood filtering.
    #[must_use]
    pub const fn roots_examined(&self) -> usize {
        self.roots_examined
    }

    /// Total candidates written into [`crate::curve::CandidateList`].
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }

    /// Count of candidates whose score strictly certifies list membership.
    #[must_use]
    pub const fn certified_candidates(&self) -> usize {
        self.certified_candidates
    }

    /// KV multiplicity assignment statistics (`Some` for KV calls, `None` for GS calls).
    #[must_use]
    pub const fn assignment(&self) -> Option<AssignmentReport> {
        self.assignment
    }
}

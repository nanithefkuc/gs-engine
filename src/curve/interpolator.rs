//! General nonuniform multiplicity curve [`Interpolator`].

use alloc::sync::Arc;

use fgf::FieldBuffer;
use funcfield::divisor::Divisor;
use funcfield::params::Limits as FuncFieldLimits;

use crate::curve::filtration::PreparedFiltration;
use crate::curve::geometry::Geometry;
use crate::curve::interpolant::Interpolant;
use crate::curve::params::Bounds;
use crate::curve::reports::InterpolationReport;
use crate::curve::workspace::{Workspace, check_curve_scratch_budget};
use crate::error::Error;
use crate::interpolation::MatrixView;
use crate::params::Limits;

/// Prepared general nonuniform multiplicity interpolator over a fixed AG curve
/// geometry `C_L(D, G)`.
#[derive(Clone, Debug)]
pub struct Interpolator<F: FieldBuffer> {
    geometry: Geometry<F>,
    filtration: Arc<PreparedFiltration<F>>,
    limits: Limits,
}

impl<F: FieldBuffer> Interpolator<F> {
    /// Construct a curve interpolator using the automatic pinned-anchor
    /// filtration `B_Delta = B_* + (Delta - deg B_*) A` up to `max_bounds` and
    /// `max_multiplicity`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::ReserveFailed`],
    /// [`Error::GeometryOverflow`], or [`Error::CurveComputationFailed`].
    pub fn new(
        geometry: Geometry<F>,
        max_bounds: Bounds,
        max_multiplicity: usize,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        if max_multiplicity > limits.max_multiplicity() {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: max_multiplicity,
                limit: limits.max_multiplicity(),
            });
        }
        if max_bounds.y_degree() > limits.max_y_degree() {
            return Err(Error::ResourceLimit {
                resource: "y_degree",
                required: max_bounds.y_degree(),
                limit: limits.max_y_degree(),
            });
        }
        let filtration = PreparedFiltration::new_pinned(
            &geometry,
            max_bounds,
            max_multiplicity,
            false,
            limits,
            ff_limits,
        )?;
        let max_rows = filtration.max_solver_rows(limits.max_constraints());
        check_curve_scratch_budget::<F>(
            max_rows,
            filtration.total_cols(),
            filtration.max_y_degree(),
            filtration.max_degree_bound(),
            false,
            limits,
        )?;
        Ok(Self {
            geometry,
            filtration: Arc::new(filtration),
            limits,
        })
    }

    /// Construct a curve interpolator targeting an explicit divisor `divisor`
    /// (which may intersect `D` or carry negative coefficients via local
    /// trivialization) up to `max_y_degree` and `max_multiplicity`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveGeometry`], [`Error::ResourceLimit`],
    /// [`Error::ReserveFailed`], [`Error::GeometryOverflow`], or
    /// [`Error::CurveComputationFailed`].
    pub fn with_divisor(
        geometry: Geometry<F>,
        divisor: Divisor<F>,
        max_y_degree: usize,
        max_multiplicity: usize,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        if max_multiplicity > limits.max_multiplicity() {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: max_multiplicity,
                limit: limits.max_multiplicity(),
            });
        }
        if max_y_degree > limits.max_y_degree() {
            return Err(Error::ResourceLimit {
                resource: "y_degree",
                required: max_y_degree,
                limit: limits.max_y_degree(),
            });
        }
        let filtration = PreparedFiltration::new_fixed(
            &geometry,
            divisor,
            max_y_degree,
            max_multiplicity,
            false,
            limits,
            ff_limits,
        )?;
        let max_rows = filtration.max_solver_rows(limits.max_constraints());
        check_curve_scratch_budget::<F>(
            max_rows,
            filtration.total_cols(),
            filtration.max_y_degree(),
            filtration.max_degree_bound(),
            false,
            limits,
        )?;
        Ok(Self {
            geometry,
            filtration: Arc::new(filtration),
            limits,
        })
    }

    /// Underlying validated AG code geometry.
    #[must_use]
    pub const fn geometry(&self) -> &Geometry<F> {
        &self.geometry
    }

    /// Maximum prepared interpolation bounds `(max_y_degree, max_degree_bound)`.
    #[must_use]
    pub fn max_bounds(&self) -> Bounds {
        self.filtration.max_bounds()
    }

    /// Maximum prepared single-entry multiplicity.
    #[must_use]
    pub fn max_multiplicity(&self) -> usize {
        self.filtration.max_multiplicity()
    }

    /// Exact count of prepared basis columns satisfying `bounds`.
    #[must_use]
    pub fn basis_dimension(&self, bounds: Bounds) -> usize {
        self.filtration.active_dimension(bounds)
    }

    /// Allocate a pre-warmed reusable [`Workspace`] sized for this interpolator.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        let max_rows = self
            .filtration
            .max_solver_rows(self.limits.max_constraints());
        Workspace::for_interpolator(
            max_rows,
            self.filtration.total_cols(),
            self.filtration.max_y_degree(),
        )
    }

    /// Allocate a pre-warmed reusable [`Interpolant`] sized for this interpolator.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn interpolant(&self) -> Result<Interpolant<F>, Error> {
        Interpolant::preallocated(Arc::clone(&self.filtration))
    }

    /// Interpolate a deterministic minimum-filtered-degree nonzero polynomial
    /// `Q(Y)` satisfying `matrix` under `bounds` into `output`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::InsufficientInterpolationSpace`],
    /// [`Error::ReserveFailed`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows() != self.geometry().code_length()`.
    #[track_caller]
    pub fn interpolate_into(
        &self,
        matrix: MatrixView<'_, F>,
        bounds: Bounds,
        workspace: &mut Workspace<F>,
        output: &mut Interpolant<F>,
    ) -> Result<InterpolationReport, Error> {
        assert_eq!(
            matrix.rows(),
            self.geometry.code_length(),
            "curve::Interpolator::interpolate_into: matrix rows {} does not match code length {}",
            matrix.rows(),
            self.geometry.code_length()
        );

        let max_m = matrix.max_multiplicity();
        if max_m > self.filtration.max_multiplicity() {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: max_m,
                limit: self.filtration.max_multiplicity(),
            });
        }
        if bounds.y_degree() > self.filtration.max_y_degree() {
            return Err(Error::ResourceLimit {
                resource: "y_degree",
                required: bounds.y_degree(),
                limit: self.filtration.max_y_degree(),
            });
        }
        if bounds.degree_bound() > self.filtration.max_degree_bound() {
            return Err(Error::ResourceLimit {
                resource: "degree_bound",
                required: bounds.degree_bound(),
                limit: self.filtration.max_degree_bound(),
            });
        }
        let constraints = matrix.cost();
        if constraints > self.limits.max_constraints() {
            return Err(Error::ResourceLimit {
                resource: "constraints",
                required: constraints,
                limit: self.limits.max_constraints(),
            });
        }

        let solved = self
            .filtration
            .solve_matrix_into(matrix, bounds, &mut workspace.core)?;
        let total = self.filtration.total_cols();
        output.commit(
            &self.filtration,
            &workspace.core.full_coeffs[..total],
            solved,
        )?;
        Ok(InterpolationReport::new(
            bounds,
            constraints,
            solved.effective_degree,
            solved.certified_degree,
            solved.actual_y_degree,
        ))
    }
}

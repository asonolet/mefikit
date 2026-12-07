//! Field transfer between meshes.
//!
//! This module provides the [`Transfer`] trait and its implementations for transferring fields
//! from a source support (cells or nodes) onto a target support. The geometry-only precompute
//! (locating each target entry in the source mesh) is performed once when a transfer operator is
//! constructed, so the same operator can be reused to evaluate many fields (for example across
//! time steps) as long as the meshes do not change.
//!
//! A transfer may downcast: a field defined on the cells of a source mesh can be transferred
//! onto the cells of a lower-dimensional target mesh embedded in the same space (for example a
//! 3D volume mesh onto a 2D manifold in 3D space, or onto a 1D line or a point cloud).

use crate::mesh::{Dimension, FieldArcD, FieldOwnedD, FieldViewD, UMesh};
use crate::tools::transfer::operator::Support;

/// Nature of a field, governing how its values behave when the supporting entities change.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldNature {
    /// Per-unit-measure field (temperature, density, pressure).
    Intensive,
    /// Integrated quantity (mass, energy).
    ///
    /// For [`TransferMethod::ConservativeP0`](crate::tools::transfer::TransferMethod::ConservativeP0)
    /// the source value is treated as a per-unit-measure density and the result is the integral
    /// over each target cell (the raw measure-weighted sum). The interpolation methods copy or
    /// interpolate the values unchanged.
    Extensive,
}

/// How each target cell's representative sampling point is chosen (fixed at precompute time).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointLocation {
    /// Arithmetic mean of the cell's vertices.
    Centroid,
    /// True region centroid (center of mass).
    Barycenter,
    /// A strictly-interior point.
    StrictInterior,
}

/// A geometry-only precompute for transferring a field from a source support to a target support.
pub trait Transfer {
    /// Evaluates `field` (defined on the source support) at the resolved locations.
    ///
    /// `default` is used for target entries that are not covered by the source mesh. The
    /// `field_nature` parameter lets schemes distinguish intensive and extensive fields.
    fn apply(&self, field: &FieldViewD, field_nature: FieldNature, default: f64) -> FieldOwnedD;

    /// Source support.
    fn src_support(&self) -> Support;

    /// Target support.
    fn tgt_support(&self) -> Support;

    /// Topological dimension of the source support.
    ///
    /// This is derived from [`Self::src_support`]: a cell support yields its dimension and node
    /// support yields [`Dimension::D0`].
    fn src_dim(&self) -> Dimension {
        self.src_support().dimension()
    }

    /// Topological dimension of the target support.
    ///
    /// This is derived from [`Self::tgt_support`]: a cell support yields its dimension and node
    /// support yields [`Dimension::D0`].
    fn tgt_dim(&self) -> Dimension {
        self.tgt_support().dimension()
    }

    /// Evaluates the field and stores it in `target` under `name`.
    ///
    /// Returns the previous field if it existed, or `None` if it did not.
    ///
    /// The target mesh must still match the support the operator was prepared from. Passing a
    /// changed mesh is a programming error, not a recoverable input error.
    fn apply_update(
        &self,
        target: &mut UMesh,
        name: &str,
        field: &FieldViewD,
        field_nature: FieldNature,
        default: f64,
    ) -> Option<FieldArcD>
    where
        Self: Sized,
    {
        let field = self.apply(field, field_nature, default);
        target.update_field(name, field.into_shared())
    }
}

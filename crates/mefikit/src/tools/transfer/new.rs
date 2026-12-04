//! The single entry point for building a transfer operator.
//!
//! Every transfer method reduces to the same sparse operation, so the crate exposes one type,
//! [`super::operator::TransferOperator`], and one constructor, [`TransferOperator::new`], which
//! dispatches to the per-method `prepare` functions. This module depends on all four method
//! submodules (the "new method implementations") and glues them under a single call; it exists
//! apart from `operator` so that the construction logic stays here while the apply-time machinery
//! has no dependency on any specific method.

use super::conservative_p0;
use super::constant_piecewise;
use super::inverse_distance;
use super::moving_least_squares;
use super::operator::{Support, TransferMethod, TransferOperator};
use crate::mesh::UMeshView;

impl TransferOperator {
    /// Builds a transfer operator from `mesh_src` to `mesh_tgt` with the given method.
    ///
    /// The method selects both the coefficient construction and the apply-time behaviour (an
    /// intensive [`TransferMethod::ConservativeP0`] field is normalized by the target cell
    /// measure). Each variant carries exactly the parameters it needs.
    ///
    /// # Panics
    ///
    /// - If `mesh_src` and `mesh_tgt` do not share the same space dimension, or if it is not 2 or 3.
    /// - If `mesh_src` has a lower topological dimension than `mesh_tgt` (upcast is not
    ///   conservative), or if both dimensions are equal but a mesh is not full-dimensional.
    /// - Depending on the method: if a non-empty source/target requirement is not met, if `k` is
    ///   zero, if an exponent/weighting parameter is not positive, or if a cross-dimensional
    ///   [`TransferMethod::ConservativeP0`] receives an unsupported first-order element type.
    pub fn new(mesh_src: &UMeshView, mesh_tgt: &UMeshView, method: TransferMethod) -> Self {
        match method {
            TransferMethod::ConstantPiecewise { point_location } => {
                constant_piecewise::prepare(mesh_src, mesh_tgt, &point_location)
            }
            TransferMethod::ConservativeP0 => conservative_p0::prepare(mesh_src, mesh_tgt),
            TransferMethod::InverseDistance { k, exponent } => {
                inverse_distance::prepare(mesh_src, mesh_tgt, k, exponent)
            }
            TransferMethod::MovingLeastSquares { k, weighting } => {
                moving_least_squares::prepare(mesh_src, mesh_tgt, k, weighting)
            }
        }
    }

    /// Builds a transfer operator with explicit source/target support.
    ///
    /// A [`Support::Cell`] dimension must match the corresponding mesh topological dimension.
    /// [`Support::Node`] is only available for the meshless methods
    /// ([`TransferMethod::InverseDistance`] and [`TransferMethod::MovingLeastSquares`]).
    pub fn new_with_support(
        mesh_src: &UMeshView,
        mesh_tgt: &UMeshView,
        method: TransferMethod,
        src_support: Support,
        tgt_support: Support,
    ) -> Self {
        if let Support::Cell(dimension) = src_support
            && let Some(topological) = mesh_src.topological_dimension()
        {
            assert_eq!(
                dimension, topological,
                "source cell support dimension must match the mesh topological dimension"
            );
        }
        if let Support::Cell(dimension) = tgt_support
            && let Some(topological) = mesh_tgt.topological_dimension()
        {
            assert_eq!(
                dimension, topological,
                "target cell support dimension must match the mesh topological dimension"
            );
        }
        match method {
            TransferMethod::ConstantPiecewise { point_location } => {
                assert!(
                    !matches!(src_support, Support::Node) && !matches!(tgt_support, Support::Node),
                    "ConstantPiecewise does not support node support"
                );
                constant_piecewise::prepare(mesh_src, mesh_tgt, &point_location)
            }
            TransferMethod::ConservativeP0 => {
                assert!(
                    !matches!(src_support, Support::Node) && !matches!(tgt_support, Support::Node),
                    "ConservativeP0 does not support node support"
                );
                conservative_p0::prepare(mesh_src, mesh_tgt)
            }
            TransferMethod::InverseDistance { k, exponent } => {
                inverse_distance::prepare_with_support(
                    mesh_src,
                    mesh_tgt,
                    k,
                    exponent,
                    src_support,
                    tgt_support,
                )
            }
            TransferMethod::MovingLeastSquares { k, weighting } => {
                moving_least_squares::prepare_with_support(
                    mesh_src,
                    mesh_tgt,
                    k,
                    weighting,
                    src_support,
                    tgt_support,
                )
            }
        }
    }
}

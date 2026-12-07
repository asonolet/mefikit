//! A single sparse interpolation/transfer operator shared by all four transfer methods.
//!
//! Every transfer method reduces to the same operation: each target cell is a weighted sum of
//! source cells, `t_j = sum_i w_ji s_i`. What differs from one method to the next is only how the
//! coefficients `w_ji` are obtained at construction time:
//!
//! - [`TransferMethod::ConstantPiecewise`]: one row entry with weight `1.0` pointing at the source
//!   cell containing the sampling point (no entry and the `default` value is kept when nothing is
//!   found).
//! - [`TransferMethod::ConservativeP0`]: one row entry per overlapping source cell, weighted by the
//!   intersection measure in the target dimension. An intensive field is normalized by the target
//!   cell measure after the row is accumulated, an extensive field keeps the raw sum. The source
//!   cells may have the same dimension as the target cells or a higher one (downcast), see
//!   [`super::conservative_downcast`].
//! - [`TransferMethod::InverseDistance`] and [`TransferMethod::MovingLeastSquares`]: exactly `k`
//!   row entries per target point, the interpolation weights over its `k` nearest source points.
//!
//! The coefficients are laid out once in CSR form ([`RowSparse`]) at construction time, so
//! [`Transfer::apply`] is a single sparse matrix-vector product that can be reused for any field
//! as long as the meshes do not change. Each method's `prepare` free function (in the
//! [`super::constant_piecewise`], [`super::conservative_p0`], [`super::inverse_distance`] and
//! [`super::moving_least_squares`] submodules) builds its own coefficients and hands them to
//! [`TransferOperator::build`]; the `k`-nearest-neighbours machinery shared by the two
//! interpolation methods lives in the sibling `meshless` module, which never depends on this one.
//! The mesh plumbing that turns raw `(indices, weights)` point data into [`RowSparse`] blocks
//! ([`point_interpolation`], [`build_row_ptr`]) lives here next to the CSR data they assemble.

use ndarray as nd;
use ndarray::{Axis, concatenate};

use super::transfer_trait::{FieldNature, PointLocation, Transfer};
use crate::mesh::{Dimension, ElementType, FieldArcD, FieldOwnedD, FieldViewD, UMeshView};
use crate::tools::meshless::{DistanceWeighting, target_centroids};

pub(crate) use crate::tools::meshless::validated_dims;

/// The four transfer methods sharing the [`TransferOperator`] machinery.
///
/// Each variant carries exactly the parameters of the method, so building an operator is a single
/// call to [`TransferOperator::new`] without any unused argument. The method only shapes the
/// construction of the coefficients; at apply time it only decides whether an intensive
/// [`TransferMethod::ConservativeP0`] field is normalized by the target cell measure.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TransferMethod {
    /// Piecewise-constant copy of the cell containing a target sampling point.
    ConstantPiecewise {
        /// How the target sampling point is chosen inside each target cell.
        point_location: PointLocation,
    },
    /// Measure-weighted overlap average (`ConservativeP0`).
    ///
    /// Supports same-dimensional full-dimensional transfers and downcasts from higher- to
    /// lower-dimensional cells (3D volume → 2D surface/1D line/0D point, 2D surface →
    /// 1D line/0D point, 1D line → 0D point) in 2D or 3D space.
    ConservativeP0,
    /// Inverse-distance (`k`-nearest-neighbours Shepard) interpolation.
    InverseDistance {
        /// Number of nearest source points gathered per target point.
        k: usize,
        /// Distance exponent: weights scale as `1 / r^exponent`.
        exponent: f64,
    },
    /// Moving least-squares interpolation.
    MovingLeastSquares {
        /// Number of nearest source points used for each local fit.
        k: usize,
        /// Kernel turning the distance to a neighbour into a fit weight.
        weighting: DistanceWeighting,
    },
}

/// Sparse (CSR) interpolation coefficients from the flattened source cells to the target cells of
/// a single target element type.
#[derive(Clone, Debug)]
pub(crate) struct RowSparse {
    /// Measure (area, volume, length, or `1.0` for a point) of each target cell, kept at `1.0`
    /// by the interpolation methods and filled by `ConservativeP0`; used to normalize intensive
    /// fields.
    pub(crate) target_measure: nd::Array1<f64>,
    /// Row pointer: the neighbours of target cell `j` live in `src_idx[row_ptr[j]..row_ptr[j + 1]]`.
    pub(crate) row_ptr: Vec<usize>,
    /// Global index (in the flattened source array) of each contributing source cell.
    pub(crate) src_idx: Vec<usize>,
    /// Interpolation weight / overlap measure of each contribution.
    pub(crate) weights: Vec<f64>,
}

/// Read-only view of one target element type's sparse transfer data.
///
/// `source_indices` are flat indices into the concatenation of the source
/// blocks returned by [`TransferOperator::source_blocks`], in that order.
#[derive(Clone, Copy, Debug)]
pub struct TransferBlock<'a> {
    /// Element type of the target cells described by this block.
    pub target_element_type: ElementType,
    /// Measure of each target cell; `1.0` for the interpolation methods.
    pub target_measure: &'a [f64],
    /// Row start/end offsets into `source_indices` and `weights`.
    pub row_ptr: &'a [usize],
    /// Flat source cell index of each non-zero entry.
    pub source_indices: &'a [usize],
    /// Raw (unnormalized) weight of each non-zero entry.
    pub weights: &'a [f64],
}

/// Source/target support for a transfer: cell (of a given dimension) or node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    /// Cell support of the given topological dimension.
    Cell(Dimension),
    /// Node support (node fields, treated as a vertex block).
    Node,
}

impl Support {
    /// Topological dimension implied by the support.
    ///
    /// A cell support uses its dimension; node support is always zero-dimensional because node
    /// fields are carried by [`ElementType::VERTEX`] elements.
    pub const fn dimension(self) -> Dimension {
        match self {
            Self::Cell(dimension) => dimension,
            Self::Node => Dimension::D0,
        }
    }

    /// Checks that this support is meaningful for `mesh`.
    pub fn validate_for_mesh(self, mesh: &UMeshView) -> Result<(), String> {
        if let Self::Cell(dimension) = self
            && let Some(topological) = mesh.topological_dimension()
            && dimension != topological
        {
            return Err(format!(
                "cell support dimension {dimension:?} does not match the mesh topological \
                 dimension {topological:?}"
            ));
        }
        Ok(())
    }
}

/// A unified sparse transfer operator, shared by all four transfer methods.
///
/// The source support entries (cells or nodes) are flattened over the per-element-type field
/// arrays in `BTreeMap` order, exactly like the concatenation of the field arrays done at apply
/// time, so the global index stored in [`RowSparse::src_idx`] is valid whatever the source
/// element types are.
///
/// Build one with [`TransferOperator::new`] (or directly with the per-method `prepare` functions).
#[derive(Clone, Debug)]
pub struct TransferOperator {
    method: TransferMethod,
    /// Source support (cell or node).
    pub(crate) src_support: Support,
    /// Target support (cell or node).
    pub(crate) tgt_support: Support,
    /// Source element blocks, in the `BTreeMap` element-type order used to flatten the source
    /// field arrays at apply time. The counts are kept so a saved operator can be validated
    /// against a source mesh without rebuilding its coefficients.
    source_blocks: Vec<(ElementType, usize)>,
    /// Sparse interpolation data, grouped by target element type.
    data: Vec<(ElementType, RowSparse)>,
}

impl TransferOperator {
    /// Assembles a [`TransferOperator`] from fully built sparse data; called by the per-method
    /// `prepare` functions in the respective submodules.
    pub(crate) fn build(
        method: TransferMethod,
        src_support: Support,
        tgt_support: Support,
        source_blocks: Vec<(ElementType, usize)>,
        data: Vec<(ElementType, RowSparse)>,
    ) -> Self {
        Self {
            method,
            src_support,
            tgt_support,
            source_blocks,
            data,
        }
    }

    /// The transfer method and its construction parameters.
    pub fn method(&self) -> TransferMethod {
        self.method
    }

    /// Topological dimension of the source support.
    ///
    /// This is derived from the support: [`Support::Cell`] yields its dimension and
    /// [`Support::Node`] yields [`Dimension::D0`].
    pub fn src_dim(&self) -> Dimension {
        self.src_support.dimension()
    }

    /// Topological dimension of the target support.
    ///
    /// This is derived from the support: [`Support::Cell`] yields its dimension and
    /// [`Support::Node`] yields [`Dimension::D0`].
    pub fn tgt_dim(&self) -> Dimension {
        self.tgt_support.dimension()
    }

    /// Source support.
    pub fn src_support(&self) -> Support {
        self.src_support
    }

    /// Target support.
    pub fn tgt_support(&self) -> Support {
        self.tgt_support
    }

    /// Total number of source cells the operator was built from.
    pub fn n_src(&self) -> usize {
        self.source_blocks.iter().map(|(_, n)| *n).sum()
    }

    /// Total number of target cells the operator produces.
    pub fn n_tgt(&self) -> usize {
        self.data
            .iter()
            .map(|(_, rows)| rows.target_measure.len())
            .sum()
    }

    /// Checks that `target` still has the expected number of support nodes.
    ///
    /// Only the node count is compared; the support ids are not stored in the operator, so
    /// callers must ensure the target support is the one the operator was prepared for.
    pub fn validate_target_support(&self, target: &UMeshView) -> Result<(), String> {
        if self.tgt_support == Support::Node {
            let n_support = target.node_support_len();
            if n_support != self.n_tgt() {
                return Err(format!(
                    "the target node support has {n_support} nodes, but this transfer expects {}",
                    self.n_tgt()
                ));
            }
        }
        Ok(())
    }

    /// Source element blocks, in the order used to flatten the source field arrays.
    pub fn source_blocks(&self) -> &[(ElementType, usize)] {
        &self.source_blocks
    }

    /// Target element blocks, in `BTreeMap` element-type order.
    pub fn target_blocks(&self) -> impl Iterator<Item = (ElementType, usize)> + '_ {
        self.data
            .iter()
            .map(|(et, rows)| (*et, rows.target_measure.len()))
    }

    /// Read-only sparse data for one target element type.
    pub fn block(&self, target_element_type: ElementType) -> Option<TransferBlock<'_>> {
        self.data
            .iter()
            .find(|(et, _)| *et == target_element_type)
            .map(|(et, rows)| TransferBlock {
                target_element_type: *et,
                target_measure: rows.target_measure.as_slice().unwrap(),
                row_ptr: &rows.row_ptr,
                source_indices: &rows.src_idx,
                weights: &rows.weights,
            })
    }

    /// Read-only sparse data for every target element type, in `BTreeMap`
    /// element-type order.
    pub fn blocks(&self) -> impl Iterator<Item = TransferBlock<'_>> + '_ {
        self.data.iter().map(|(et, rows)| TransferBlock {
            target_element_type: *et,
            target_measure: rows.target_measure.as_slice().unwrap(),
            row_ptr: &rows.row_ptr,
            source_indices: &rows.src_idx,
            weights: &rows.weights,
        })
    }

    #[cfg(feature = "io")]
    pub(crate) fn data(&self) -> &[(ElementType, RowSparse)] {
        &self.data
    }

    /// Reinterprets the operator support without changing either dimension.
    ///
    /// This is used when an operator built over an implicit `VERTEX` support mesh is exposed as a
    /// node-supported operator. The assertion keeps the dimension invariant: only `Cell(D0)` and
    /// `Node` may be exchanged.
    pub(crate) fn set_support(&mut self, src_support: Support, tgt_support: Support) {
        assert_eq!(
            src_support.dimension(),
            self.src_dim(),
            "source support must preserve the operator dimension"
        );
        assert_eq!(
            tgt_support.dimension(),
            self.tgt_dim(),
            "target support must preserve the operator dimension"
        );
        self.src_support = src_support;
        self.tgt_support = tgt_support;
    }

    /// Wraps raw `(indices, weights)` interpolation data into a full single-element-type operator.
    ///
    /// This is the inverse of the raw point-to-point path: it lets tests build an operator from
    /// coordinates only and evaluate it on flat arrays.
    #[cfg(test)]
    pub(crate) fn from_neighbours(
        src_dim: Dimension,
        tgt_dim: Dimension,
        n_src: usize,
        et: ElementType,
        indices: nd::Array2<usize>,
        weights: nd::Array2<f64>,
    ) -> Self {
        let n_tgt = indices.nrows();
        let k = indices.ncols();
        let mut row_ptr = Vec::with_capacity(n_tgt + 1);
        row_ptr.push(0);
        let mut src_idx = Vec::with_capacity(n_tgt * k);
        let mut flat = Vec::with_capacity(n_tgt * k);
        for j in 0..n_tgt {
            for l in 0..k {
                src_idx.push(indices[[j, l]]);
                flat.push(weights[[j, l]]);
            }
            row_ptr.push(src_idx.len());
        }
        Self {
            method: TransferMethod::MovingLeastSquares {
                k: indices.ncols(),
                weighting: DistanceWeighting::Constant,
            },
            src_support: Support::Cell(src_dim),
            tgt_support: Support::Cell(tgt_dim),
            source_blocks: vec![(et, n_src)],
            data: vec![(
                et,
                RowSparse {
                    target_measure: nd::Array1::ones(n_tgt),
                    row_ptr,
                    src_idx,
                    weights: flat,
                },
            )],
        }
    }

    /// Evaluates the operator on a flat source array for a single target element type.
    #[cfg(test)]
    pub(crate) fn apply_et(&self, et: ElementType, src: &nd::ArrayViewD<f64>) -> nd::ArrayD<f64> {
        let (_, rows) = self.data.iter().find(|(e, _)| *e == et).unwrap();
        self.apply_rows(rows, src, FieldNature::Extensive, 0.0)
    }

    /// Evaluates the operator on a flat source array `src` of shape `(n_src, ...)` against the
    /// sparse rows of one target element type, producing a `(n_tgt, ...)` array.
    fn apply_rows(
        &self,
        rows: &RowSparse,
        src: &nd::ArrayViewD<f64>,
        field_nature: FieldNature,
        default: f64,
    ) -> nd::ArrayD<f64> {
        let n_src = src.shape()[0];
        let expected = self.n_src();
        assert_eq!(
            n_src, expected,
            "The field should have one entry per source cell, got {n_src} for {expected}"
        );
        let n_compo = src.len() / n_src;
        let n_tgt = rows.target_measure.len();

        let mut out_shape = src.raw_dim();
        out_shape[0] = n_tgt;
        let src_view = src.view().into_shape_with_order((n_src, n_compo)).unwrap();

        let normalize = matches!(self.method, TransferMethod::ConservativeP0)
            && field_nature == FieldNature::Intensive;

        let mut tgt = nd::Array::zeros((n_tgt, n_compo));
        for j in 0..n_tgt {
            let (lo, hi) = (rows.row_ptr[j], rows.row_ptr[j + 1]);
            if lo == hi {
                tgt.row_mut(j).fill(default);
                continue;
            }
            let mut row = tgt.row_mut(j);
            for p in lo..hi {
                let w = rows.weights[p];
                nd::Zip::from(&mut row)
                    .and(src_view.row(rows.src_idx[p]))
                    .for_each(|d, &s| {
                        *d += w * s;
                    });
            }
            if normalize {
                let inv = 1.0 / rows.target_measure[j];
                row *= inv;
            }
        }

        tgt.into_shape_with_order(out_shape).unwrap()
    }
}

impl TransferOperator {
    /// Applies the operator to a flat source array whose leading dimension is the concatenation
    /// of the source element blocks in `BTreeMap` element-type order.
    ///
    /// This is the same operation as [`Transfer::apply`] without the per-element-type field
    /// wrapper: the caller provides the source values already flattened in the order returned by
    /// [`TransferOperator::source_blocks`]. It is used by the distributed Python transfer, where
    /// each rank only owns a subset of the source cells.
    pub fn apply_flat(
        &self,
        src: &nd::ArrayViewD<f64>,
        field_nature: FieldNature,
        default: f64,
    ) -> Vec<(ElementType, nd::ArrayD<f64>)> {
        assert_eq!(
            src.shape()[0],
            self.n_src(),
            "The flat source array should have one entry per source cell, got {} for {}",
            src.shape()[0],
            self.n_src()
        );
        self.data
            .iter()
            .map(|(et, rows)| (*et, self.apply_rows(rows, src, field_nature, default)))
            .collect()
    }
}

impl Transfer for TransferOperator {
    fn apply(&self, field: &FieldViewD, field_nature: FieldNature, default: f64) -> FieldOwnedD {
        assert_eq!(
            field.dimension(),
            Some(self.src_dim()),
            "The field should be defined on the source topological dimension {src_dim:?}, got {got:?}",
            src_dim = self.src_dim(),
            got = field.dimension()
        );
        // Concatenate the per-element-type source arrays in the same order used to build the
        // operator (BTreeMap order), so the source indices stored in the rows are valid whatever
        // the source element types are.
        let src_views: Vec<nd::ArrayViewD<f64>> = field.0.values().map(|a| a.view()).collect();
        let src = concatenate(Axis(0), src_views.as_slice()).unwrap();

        FieldOwnedD::new(
            self.apply_flat(&src.view(), field_nature, default)
                .into_iter()
                .collect(),
        )
    }

    fn apply_update(
        &self,
        target: &mut crate::mesh::UMesh,
        name: &str,
        field: &FieldViewD,
        field_nature: FieldNature,
        default: f64,
    ) -> Option<FieldArcD> {
        let result = self.apply(field, field_nature, default);
        if self.tgt_support == Support::Node {
            let values = result
                .0
                .get(&ElementType::VERTEX)
                .expect("a node-target transfer must produce VERTEX values")
                .clone()
                .into_shared();
            let previous = target.node_field(name).map(|field| {
                FieldArcD::new(std::collections::BTreeMap::from([(
                    ElementType::VERTEX,
                    field.values.to_owned().into_shared(),
                )]))
            });
            target
                .set_node_field(name, values)
                .expect("the target mesh does not match the prepared node support");
            return previous;
        }
        target.update_field(name, result.into_shared())
    }

    fn src_support(&self) -> Support {
        self.src_support
    }

    fn tgt_support(&self) -> Support {
        self.tgt_support
    }
}

/// Source element blocks of topological dimension `src_dim`, in `BTreeMap` element-type order.
///
/// This is the order in which the source field arrays are concatenated at apply time, so the
/// counts are also the number of rows expected from each source block.
pub(crate) fn source_blocks(mesh_src: &UMeshView, src_dim: Dimension) -> Vec<(ElementType, usize)> {
    mesh_src
        .blocks()
        .filter(|(et, _)| et.dimension() == src_dim)
        .map(|(et, block)| (*et, block.len()))
        .collect()
}

/// Per-element-type centroids of the target mesh, flattened into a `Vec` of `(indices, weights)`
/// over the `solve` closure, one CSR block per target element type.
pub(crate) fn point_interpolation(
    mesh_tgt: &UMeshView,
    space: usize,
    solve: impl Fn(nd::ArrayView2<f64>) -> (nd::Array2<usize>, nd::Array2<f64>),
) -> Vec<(ElementType, RowSparse)> {
    let mut data = Vec::new();
    for (et, tgt_coords) in target_centroids(mesh_tgt, space) {
        let (ind, wei) = solve(tgt_coords.view());
        data.push((
            et,
            RowSparse {
                target_measure: nd::Array1::ones(ind.nrows()),
                row_ptr: build_row_ptr(&ind),
                src_idx: ind.as_slice().unwrap().to_vec(),
                weights: wei.as_slice().unwrap().to_vec(),
            },
        ));
    }
    data
}

/// Row pointers of a dense `(n_tgt × k)` neighbour array stored in row-major order.
pub(crate) fn build_row_ptr(indices: &nd::Array2<usize>) -> Vec<usize> {
    let n_tgt = indices.nrows();
    let k = indices.ncols();
    let mut row_ptr = Vec::with_capacity(n_tgt + 1);
    row_ptr.push(0);
    for j in 0..n_tgt {
        row_ptr.push((j + 1) * k);
    }
    row_ptr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn support_implies_dimension() {
        assert_eq!(Support::Cell(Dimension::D2).dimension(), Dimension::D2);
        assert_eq!(Support::Cell(Dimension::D0).dimension(), Dimension::D0);
        assert_eq!(Support::Node.dimension(), Dimension::D0);
    }

    #[test]
    #[should_panic(expected = "source support must preserve the operator dimension")]
    fn set_support_rejects_a_dimension_change() {
        let mut operator = TransferOperator::from_neighbours(
            Dimension::D2,
            Dimension::D2,
            3,
            ElementType::QUAD4,
            nd::arr2(&[[0, 1], [2, 2]]),
            nd::arr2(&[[0.25, 0.75], [1.0, 1.0]]),
        );
        operator.set_support(Support::Cell(Dimension::D3), Support::Cell(Dimension::D2));
    }

    #[test]
    fn block_exposes_sparse_data() {
        let operator = TransferOperator::from_neighbours(
            Dimension::D2,
            Dimension::D2,
            3,
            ElementType::QUAD4,
            nd::arr2(&[[0, 1], [2, 2]]),
            nd::arr2(&[[0.25, 0.75], [1.0, 1.0]]),
        );

        let block = operator.block(ElementType::QUAD4).unwrap();
        assert_eq!(block.target_element_type, ElementType::QUAD4);
        assert_eq!(block.target_measure, &[1.0, 1.0]);
        assert_eq!(block.row_ptr, &[0, 2, 4]);
        assert_eq!(block.source_indices, &[0, 1, 2, 2]);
        assert_eq!(block.weights, &[0.25, 0.75, 1.0, 1.0]);
        assert_eq!(operator.blocks().count(), 1);
    }
}

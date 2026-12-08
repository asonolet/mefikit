//! Conservative P0 transfer between meshes of the same 2D/3D space.
//!
//! Each target cell value is the measure-weighted average of the source cell values it overlaps.
//! The source cells may have the same dimension as the target cells (full-dimensional remap) or
//! a higher dimension (downcast): `3D → 2D`, `3D → 1D`, `3D → 0D`, `2D → 1D`, `2D → 0D` and
//! `1D → 0D`. The weight of a source/target pair is the measure of their intersection **in the
//! target dimension** (area for 2D targets, length for 1D targets, counting measure for 0D
//! targets).
//!
//! For an intensive field the accumulated overlap is divided by the target cell measure, so a
//! constant field is reproduced exactly on fully covered target cells (and homogenized over the
//! whole target cell when it is only partially covered). For an extensive field the raw
//! measure-weighted sum is kept: it is the integral of the source field over the target cell.
//!
//! The same-dimensional overlap precompute lives in this module ([`prepare`] and its helpers);
//! the downcast precompute lives in [`super::conservative_downcast`]. The apply-time sparse
//! product is handled by the shared [`super::operator::TransferOperator`].

use std::collections::BTreeMap;

use ndarray::Array1;
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use super::operator::{RowSparse, Support, TransferMethod, TransferOperator, validated_dims};
use crate::element_traits::ElementGeo;
use crate::geometry::{cross2, into_ccw2, signed_area2};
use crate::mesh::{
    Dimension, Element, ElementBlockView, ElementId, ElementLike, ElementType, UMeshView,
};
use crate::tools::spatial_index::{SpatialIndex, SpatiallyIndexable};

/// Builds the conservative P0 operator by intersecting every source/target cell pair.
///
/// When the source and target topological dimensions are equal, both meshes must be
/// full-dimensional (their topological dimension must match the space dimension `D`, which must
/// be 2 or 3): the transfer computes the intersection area (in 2D) or intersection volume (in
/// 3D) of the source and target cells. When the source dimension is greater than the target
/// dimension, the intersection is measured in the target dimension (area for a surface target,
/// length for a line target, counting measure for a point target).
///
/// The cells must be convex: this is always the case for `TRI3`, `QUAD4`, `TET4` and `HEX8`
/// elements, while `PGON` and `PHED` cells are assumed convex. 2D cells embedded in 3D space are
/// assumed planar up to a small tolerance.
///
/// # Panics
///
/// - If `mesh_src` and `mesh_tgt` do not share the same space dimension, or if it is not 2 or 3.
/// - If the source dimension is lower than the target dimension (upcast is not conservative).
/// - If both dimensions are equal but a mesh is not full-dimensional.
/// - If a source or target cell type is not supported by the cross-dimensional path.
/// - If a full-dimensional cell is quadratic: the overlap is computed on straight
///   polygons built from the raw connectivity, which would silently give wrong weights.
pub(crate) fn prepare(mesh_src: &UMeshView, mesh_tgt: &UMeshView) -> TransferOperator {
    let (src_dim, tgt_dim, space) = validated_dims(mesh_src, mesh_tgt, "Conservative P0");
    assert!(
        u8::from(src_dim) >= u8::from(tgt_dim),
        "Conservative P0 cannot transfer from lower-dimensional source cells ({src_dim:?}) to higher-dimensional target cells ({tgt_dim:?}): the source dimension must be greater than or equal to the target dimension"
    );
    if src_dim == tgt_dim {
        prepare_same_dim(mesh_src, mesh_tgt, src_dim, space)
    } else {
        super::conservative_downcast::prepare(mesh_src, mesh_tgt, src_dim, tgt_dim, space)
    }
}

/// Builds the conservative P0 operator for full-dimensional meshes of the same dimension.
fn prepare_same_dim(
    mesh_src: &UMeshView,
    mesh_tgt: &UMeshView,
    src_dim: Dimension,
    space: usize,
) -> TransferOperator {
    assert_eq!(
        u8::from(src_dim) as usize,
        space,
        "Source mesh should be full-dimensional (topological dimension = space dimension), got topological {src_dim:?} in a {space}D space"
    );
    assert_eq!(
        u8::from(mesh_tgt.topological_dimension().unwrap()) as usize,
        space,
        "Target mesh should be full-dimensional (topological dimension = space dimension), got topological {:?} in a {space}D space",
        mesh_tgt.topological_dimension().unwrap()
    );

    // A quadratic cell stores mid-side nodes after its corners. Every overlap helper
    // below treats the connectivity as a straight polygon, so those nodes would become
    // spurious vertices and the weights would be silently wrong. Reject them instead.
    assert!(
        !has_quadratic_cells(mesh_src, src_dim) && !has_quadratic_cells(mesh_tgt, src_dim),
        "Conservative P0 does not support quadratic cells (TRI6, TRI7, QUAD8, QUAD9, QPOLY, \
         TET10, HEX21, WEDGE15)"
    );

    let (src_offsets, src_blocks) = source_offsets(mesh_src, src_dim);

    let data = match space {
        2 => build_overlap_2d(mesh_src, mesh_tgt, &src_offsets),
        3 => build_overlap_3d(mesh_src, mesh_tgt, &src_offsets),
        _ => unreachable!(),
    };
    TransferOperator::build(
        TransferMethod::ConservativeP0,
        Support::Cell(src_dim),
        Support::Cell(src_dim),
        src_blocks,
        data,
    )
}

/// Whether `mesh` has quadratic cells of the given topological dimension.
pub(crate) fn has_quadratic_cells(mesh: &UMeshView, dim: Dimension) -> bool {
    use ElementType::*;
    mesh.elements_of_dim(dim).any(|cell| {
        matches!(
            cell.element_type(),
            TRI6 | TRI7 | QUAD8 | QUAD9 | QPOLY | TET10 | HEX21 | WEDGE15
        )
    })
}

/// Flattens the source blocks of topological dimension `src_dim` in `BTreeMap` element-type
/// order, which is the order used to concatenate the source field arrays at apply time.
///
/// Returns the first global index of each element type together with the source block counts.
pub(crate) fn source_offsets(
    mesh_src: &UMeshView,
    src_dim: Dimension,
) -> (BTreeMap<ElementType, usize>, Vec<(ElementType, usize)>) {
    let mut src_offsets: BTreeMap<ElementType, usize> = BTreeMap::new();
    let mut src_blocks = Vec::new();
    let mut n_src = 0;
    for (et, block) in mesh_src.blocks() {
        if et.dimension() == src_dim {
            src_offsets.insert(*et, n_src);
            src_blocks.push((*et, block.len()));
            n_src += block.len();
        }
    }
    (src_offsets, src_blocks)
}

/// Builds the source-pair overlap areas for all target cells of a 2D mesh.
fn build_overlap_2d(
    mesh_src: &UMeshView,
    mesh_tgt: &UMeshView,
    src_offsets: &BTreeMap<ElementType, usize>,
) -> Vec<(ElementType, RowSparse)> {
    let index = mesh_src.bvh2();
    let mut data = Vec::new();
    for (tgt_et, block) in mesh_tgt.blocks() {
        if tgt_et.dimension() != Dimension::D2 {
            continue;
        }
        let rows = compute_block_overlap_2d(mesh_src, mesh_tgt, src_offsets, &index, block);
        data.push((*tgt_et, rows));
    }
    data
}

/// Builds the source-pair overlap areas for every target cell of a 2D block.
fn compute_block_overlap_2d(
    mesh_src: &UMeshView,
    mesh_tgt: &UMeshView,
    src_offsets: &BTreeMap<ElementType, usize>,
    index: &SpatialIndex<2>,
    block: &ElementBlockView,
) -> RowSparse {
    let compute_row = |elem: Element| {
        let mut pgon: Vec<[f64; 2]> = elem.coords2().copied().collect();
        let a = signed_area2(&pgon);
        let measure = a.abs();
        if a < 0.0 {
            pgon.reverse();
        }

        let [min, max] = elem.bounds2();
        // The BVH stores f32 boxes: inflate the query by a small epsilon so a source cell
        // sharing a boundary with the target cell is never missed by the broad phase. The
        // narrow phase below is exact in f64 and discards any spurious candidate.
        let scale = min
            .iter()
            .chain(max.iter())
            .fold(1.0_f64, |acc, &c| acc.max(c.abs()));
        let eps = 1e-6 * scale;
        let candidates =
            index.in_bounds([min[0] - eps, min[1] - eps], [max[0] + eps, max[1] + eps]);

        let mut src_idx = Vec::new();
        let mut weights = Vec::new();

        for (src_et, indices) in candidates.iter_blocks() {
            if src_et.dimension() != Dimension::D2 {
                continue;
            }
            let offset = src_offsets[src_et];
            for &i in indices {
                let src_elem = mesh_src.element(ElementId::new(*src_et, i));
                let mut src_pgon: Vec<[f64; 2]> = src_elem.coords2().copied().collect();
                into_ccw2(&mut src_pgon);
                let area = convex_intersection_area(&src_pgon, &pgon);
                if area > 1e-15 {
                    src_idx.push(offset + i);
                    weights.push(area);
                }
            }
        }

        OverlapRow {
            measure,
            src_idx,
            weights,
        }
    };

    let rows: Vec<OverlapRow> = block.par_iter(mesh_tgt.coords()).map(compute_row).collect();
    collect_rows(rows)
}

/// Builds the source-pair overlap volumes for all target cells of a 3D mesh.
fn build_overlap_3d(
    mesh_src: &UMeshView,
    mesh_tgt: &UMeshView,
    src_offsets: &BTreeMap<ElementType, usize>,
) -> Vec<(ElementType, RowSparse)> {
    let index = mesh_src.bvh3();
    let mut data = Vec::new();
    for (_, tgt_block) in mesh_tgt.blocks() {
        let tgt_et = tgt_block.element_type();
        if tgt_et.dimension() != Dimension::D3 {
            continue;
        }
        let rows = compute_block_overlap_3d(mesh_src, mesh_tgt, src_offsets, &index, tgt_block);
        data.push((tgt_et, rows));
    }
    data
}

struct OverlapRow {
    measure: f64,
    src_idx: Vec<usize>,
    weights: Vec<f64>,
}

/// Assembles the per-target-cell rows of a block into flat CSR storage.
fn collect_rows(rows: Vec<OverlapRow>) -> RowSparse {
    let n = rows.len();
    let mut target_measure = Array1::zeros(n);
    let mut row_ptr = Vec::with_capacity(n + 1);
    let total_nnz: usize = rows.iter().map(|row| row.src_idx.len()).sum();
    let mut src_idx = Vec::with_capacity(total_nnz);
    let mut weights = Vec::with_capacity(total_nnz);

    row_ptr.push(0);

    for (j, row) in rows.into_iter().enumerate() {
        target_measure[j] = row.measure;
        src_idx.extend(row.src_idx);
        weights.extend(row.weights);
        row_ptr.push(src_idx.len());
    }

    RowSparse {
        target_measure,
        row_ptr,
        src_idx,
        weights,
    }
}

/// Builds the source-pair overlap volumes for every target cell of a 3D block.
fn compute_block_overlap_3d(
    mesh_src: &UMeshView,
    mesh_tgt: &UMeshView,
    src_offsets: &BTreeMap<ElementType, usize>,
    index: &SpatialIndex<3>,
    block: &ElementBlockView,
) -> RowSparse {
    let compute_row = |elem: Element| {
        let tgt_poly = elem.to_polyhedron();
        let measure = tgt_poly.volume();

        let [min, max] = tgt_poly.bounds();
        let scale = min
            .iter()
            .chain(max.iter())
            .fold(1.0_f64, |acc, &c| acc.max(c.abs()));
        let eps = 1e-12 * scale;

        let candidates = index.in_bounds(
            [min[0] - eps, min[1] - eps, min[2] - eps],
            [max[0] + eps, max[1] + eps, max[2] + eps],
        );

        let mut src_idx = Vec::new();
        let mut weights = Vec::new();

        for (src_et, indices) in candidates.0 {
            if src_et.dimension() != Dimension::D3 {
                continue;
            }

            let offset = src_offsets[&src_et];

            for &i in &indices {
                let src_poly = mesh_src.element(ElementId::new(src_et, i)).to_polyhedron();

                // Candidates already come from a BVH AABB query,
                // so clip directly without another AABB rejection.
                let vol = tgt_poly.convex_intersection_volume_impl(&src_poly);

                if vol > 1e-16 {
                    src_idx.push(offset + i);
                    weights.push(vol);
                }
            }
        }

        OverlapRow {
            measure,
            src_idx,
            weights,
        }
    };

    let rows: Vec<OverlapRow> = block.par_iter(mesh_tgt.coords()).map(compute_row).collect();
    collect_rows(rows)
}

/// Area of the intersection of two convex polygons.
fn convex_intersection_area(p: &[[f64; 2]], q: &[[f64; 2]]) -> f64 {
    signed_area2(&clip_convex(p, q)).abs()
}

/// Clips the convex polygon `subject` (CCW) by the convex polygon `clip` (CCW), keeping the part
/// on or to the left of each directed edge of `clip` (Sutherland–Hodgman).
fn clip_convex(subject: &[[f64; 2]], clip: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut output = subject.to_vec();
    for i in 0..clip.len() {
        if output.len() < 3 {
            return Vec::new();
        }
        let (a, b) = (clip[i], clip[(i + 1) % clip.len()]);
        let input = output;
        output = Vec::new();
        for k in 0..input.len() {
            let p = input[k];
            let q = input[(k + 1) % input.len()];
            let p_in = cross2(a, b, p) >= 0.0;
            let q_in = cross2(a, b, q) >= 0.0;
            match (p_in, q_in) {
                (true, true) => output.push(q),
                (true, false) => output.push(segment_intersection(a, b, p, q)),
                (false, true) => {
                    output.push(segment_intersection(a, b, p, q));
                    output.push(q);
                }
                (false, false) => {}
            }
        }
    }
    output
}

/// Intersection point of the segments `[a, b]` and `[p, q]`.
///
/// The segments are assumed to cross; the degenerate collinear case (which never reaches here
/// because collinear points are kept by the inside test) returns `q`.
fn segment_intersection(a: [f64; 2], b: [f64; 2], p: [f64; 2], q: [f64; 2]) -> [f64; 2] {
    let (dax, day) = (b[0] - a[0], b[1] - a[1]);
    let (dpx, dpy) = (q[0] - p[0], q[1] - p[1]);
    let denom = dax * dpy - day * dpx;
    if denom == 0.0 {
        return q;
    }
    let t = ((p[0] - a[0]) * dpy - (p[1] - a[1]) * dpx) / denom;
    [a[0] + t * dax, a[1] + t * day]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use ndarray as nd;

    use crate::geometry::{into_ccw2, signed_area2};
    use crate::mesh::{ElementType, FieldOwnedD, FieldViewD, UMesh};
    use crate::mesh_examples as me;
    use crate::tools::grid::RegularUMeshBuilder;
    use crate::tools::transfer::transfer_trait::{FieldNature, Transfer};

    /// Builds a conservative P0 operator for the common test meshes.
    fn cp0(source: &UMeshView, target: &UMeshView) -> TransferOperator {
        TransferOperator::new(source, target, TransferMethod::ConservativeP0)
    }

    #[test]
    #[should_panic(expected = "does not support quadratic cells")]
    fn conservative_p0_rejects_quadratic_cells() {
        let mut mesh = UMesh::new(
            nd::arr2(&[
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
                [0.5, 0.0],
                [1.0, 0.5],
                [0.5, 1.0],
                [0.0, 0.5],
            ])
            .into_shared(),
        );
        mesh.add_regular_block(
            ElementType::QUAD8,
            nd::arr2(&[[0, 1, 2, 3, 4, 5, 6, 7]]).to_shared(),
            None,
        );
        let _ = cp0(&mesh.view(), &mesh.view());
    }

    fn source_with_field(values: nd::Array<f64, nd::IxDyn>) -> UMesh {
        let mut source = me::make_imesh_2d(1);
        let field = FieldOwnedD::new(BTreeMap::from([(ElementType::QUAD4, values)]));
        source.update_field("f", field.into_shared());
        source
    }

    fn field_view(source: &UMesh) -> FieldViewD<'_> {
        source.field("f", Some(Dimension::D2)).unwrap()
    }

    /// Area of each 2D cell of a mesh, used to check the conservation integrals in tests.
    fn cell_areas(mesh: &UMesh) -> Vec<f64> {
        mesh.elements_of_dim(Dimension::D2)
            .map(|e| {
                let mut pgon: Vec<[f64; 2]> = e.coords2().copied().collect();
                into_ccw2(&mut pgon);
                signed_area2(&pgon).abs()
            })
            .collect()
    }

    /// A constant intensive field is reproduced exactly.
    #[test]
    fn transfer_constant_intensive() {
        let source = source_with_field(nd::array![7.0].into_dyn());
        let target = me::make_imesh_2d(4);
        let op = cp0(&source.view(), &target.view());
        let field = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        let arr = &field.0[&ElementType::QUAD4];
        assert_eq!(arr.shape(), &[16]);
        assert!(arr.iter().all(|&v| v == 7.0));
    }

    /// A vector field (several components per cell) is transferred component-wise.
    #[test]
    fn transfer_vector_field() {
        let mut source = me::make_imesh_2d(1);
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::QUAD4,
            nd::array![[7.0, 3.0]].into_dyn(),
        )]));
        source.update_field("f", field.into_shared());
        let target = me::make_imesh_2d(4);
        let op = cp0(&source.view(), &target.view());
        let field = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        let arr = &field.0[&ElementType::QUAD4];
        assert_eq!(arr.shape(), &[16, 2]);
        assert!(arr.iter().all(|&v| v == 7.0 || v == 3.0));
    }

    /// A nested refined grid: every target cell lies inside a single source cell, so the overlap
    /// ratio is exactly one and each target cell receives the source value.
    #[test]
    fn transfer_nested_ratios() {
        let mut source = me::make_imesh_2d(2);
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::QUAD4,
            nd::array![1.0, 2.0, 3.0, 4.0].into_dyn(),
        )]));
        source.update_field("f", field.into_shared());
        let target = me::make_imesh_2d(4);

        let op = cp0(&source.view(), &target.view());
        let out = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        let arr = &out.0[&ElementType::QUAD4];
        // Target cell (i, j) of a 4×4 grid lies in source cell (i / 2, j / 2).
        let expected: Vec<f64> = (0..16)
            .map(|k| {
                let sx = (k % 4) / 2;
                let sy = (k / 4) / 2;
                [1.0, 2.0, 3.0, 4.0][sy * 2 + sx]
            })
            .collect();
        assert_eq!(arr.iter().copied().collect::<Vec<f64>>(), expected);
    }

    /// The parallel row assembly keeps target cells in order across Rayon chunks: the target
    /// block is large enough (32 x 32 cells) to be split by `par_iter`.
    #[test]
    fn transfer_nested_ratios_parallel() {
        let mut source = me::make_imesh_2d(16);
        let values: Vec<f64> = (1..=256).map(|k| k as f64).collect();
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::QUAD4,
            nd::Array::from_iter(values).into_dyn(),
        )]));
        source.update_field("f", field.into_shared());
        let target = me::make_imesh_2d(32);

        let op = cp0(&source.view(), &target.view());
        let out = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        let arr = &out.0[&ElementType::QUAD4];
        // Target cell (i, j) of a 32×32 grid lies in source cell (i / 2, j / 2) of a 16×16 grid,
        // numbered as sy * 16 + sx with x fastest.
        let expected: Vec<f64> = (0..1024)
            .map(|k| {
                let sx = (k % 32) / 2;
                let sy = (k / 32) / 2;
                (sy * 16 + sx + 1) as f64
            })
            .collect();
        assert_eq!(arr.iter().copied().collect::<Vec<f64>>(), expected);
    }

    /// Partial overlaps are weighted by the overlap ratio: an intensive field averages over the
    /// whole target cell, an extensive field sums the overlapped source quantities.
    #[test]
    fn transfer_partial_overlap() {
        let source = source_with_field(nd::array![7.0].into_dyn());

        // Target cell exactly half of the source cell.
        let mut half = UMesh::new(
            nd::ArcArray2::from_shape_vec((4, 2), vec![0.5, 0.0, 1.0, 0.0, 1.0, 1.0, 0.5, 1.0])
                .unwrap(),
        );
        half.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).to_shared(),
            None,
        );
        let op = cp0(&source.view(), &half.view());
        let int = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        let ext = op.apply(&field_view(&source), FieldNature::Extensive, 0.0);
        assert_eq!(int.0[&ElementType::QUAD4][0], 7.0);
        assert_eq!(ext.0[&ElementType::QUAD4][0], 3.5);

        // Target cell overlapping only a quarter of the source cell.
        let mut quarter = UMesh::new(
            nd::ArcArray2::from_shape_vec((4, 2), vec![0.5, 0.0, 1.5, 0.0, 1.5, 0.5, 0.5, 0.5])
                .unwrap(),
        );
        quarter.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).to_shared(),
            None,
        );
        let op = cp0(&source.view(), &quarter.view());
        let int = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        let ext = op.apply(&field_view(&source), FieldNature::Extensive, 0.0);
        assert_eq!(int.0[&ElementType::QUAD4][0], 3.5);
        assert_eq!(ext.0[&ElementType::QUAD4][0], 1.75);
    }

    /// The transfer is exactly conservative: the integral of the target field equals the integral
    /// of the source field, for a target mesh offset from the source cells.
    #[test]
    fn transfer_mass_conservation() {
        let mut source = me::make_imesh_2d(2);
        let values: Vec<f64> = source
            .elements_of_dim(Dimension::D2)
            .map(|e| {
                let c = e.centroid2();
                1.0 + c[0] + 2.0 * c[1]
            })
            .collect();
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::QUAD4,
            nd::Array::from_iter(values).into_dyn(),
        )]));
        source.update_field("f", field.into_shared());

        // A target grid offset by half a source cell so the overlaps are general.
        let axis: Vec<f64> = (0..15).map(|k| -0.25 + 0.1 * k as f64).collect();
        let target = RegularUMeshBuilder::new()
            .add_axis(axis.clone())
            .add_axis(axis)
            .build();

        let src_total: f64 = field_view(&source)
            .0
            .values()
            .zip(cell_areas(&source))
            .map(|(arr, area)| area * arr.iter().sum::<f64>())
            .sum();

        let op = cp0(&source.view(), &target.view());
        let ext = op.apply(&field_view(&source), FieldNature::Extensive, 0.0);
        let ext_total: f64 = ext.0.values().map(|a| a.sum()).sum();
        assert!(
            (ext_total - src_total).abs() < 1e-9,
            "extensive total {ext_total} != source total {src_total}"
        );

        let int = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        let int_total: f64 = int
            .0
            .values()
            .zip(cell_areas(&target))
            .map(|(arr, area)| area * arr.iter().sum::<f64>())
            .sum();
        assert!(
            (int_total - src_total).abs() < 1e-9,
            "intensive integral {int_total} != source total {src_total}"
        );
    }

    /// Target cells not covered by the source mesh keep the default value.
    #[test]
    fn transfer_default_uncovered() {
        let source = source_with_field(nd::array![7.0].into_dyn());
        let target = RegularUMeshBuilder::new()
            .add_axis(vec![0.0, 1.0, 2.0])
            .add_axis(vec![0.0, 1.0, 2.0])
            .build();
        let op = cp0(&source.view(), &target.view());
        let field = op.apply(&field_view(&source), FieldNature::Intensive, 99.0);
        let arr = &field.0[&ElementType::QUAD4];
        assert_eq!(
            arr.iter().copied().collect::<Vec<f64>>(),
            vec![7.0, 99.0, 99.0, 99.0]
        );
    }

    /// Disjoint meshes produce only default values.
    #[test]
    fn transfer_no_overlap() {
        let source = source_with_field(nd::array![7.0].into_dyn());
        let target = RegularUMeshBuilder::new()
            .add_axis(vec![2.0, 3.0])
            .add_axis(vec![2.0, 3.0])
            .build();
        let op = cp0(&source.view(), &target.view());
        let field = op.apply(&field_view(&source), FieldNature::Intensive, 99.0);
        assert!(field.0[&ElementType::QUAD4].iter().all(|&v| v == 99.0));
    }

    /// A triangular source cell clips the target cells along the hypotenuse.
    #[test]
    fn transfer_triangular_source() {
        let mut source = UMesh::new(
            nd::ArcArray2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).unwrap(),
        );
        source.add_regular_block(ElementType::TRI3, nd::arr2(&[[0, 1, 2]]).to_shared(), None);
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::TRI3,
            nd::array![7.0].into_dyn(),
        )]));
        source.update_field("f", field.into_shared());

        let target = me::make_imesh_2d(4);
        let op = cp0(&source.view(), &target.view());
        let out = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        let arr = &out.0[&ElementType::QUAD4];
        for (k, &v) in arr.iter().enumerate() {
            let i = k % 4;
            let j = k / 4;
            if i + j <= 2 {
                assert_eq!(v, 7.0, "cell ({i}, {j}) should be fully covered");
            } else if i + j >= 4 {
                assert_eq!(v, 0.0, "cell ({i}, {j}) should be outside");
            } else {
                assert!((0.0..7.0).contains(&v), "cell ({i}, {j}) partially covered");
            }
        }
    }

    /// Source cells of several element types are correctly addressed by the overlap matrix.
    #[test]
    fn transfer_mixed_source_types() {
        let mut source = UMesh::new(
            nd::ArcArray2::from_shape_vec(
                (6, 2),
                vec![0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0],
            )
            .unwrap(),
        );
        source.add_regular_block(ElementType::TRI3, nd::arr2(&[[0, 1, 3]]).to_shared(), None);
        source.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[1, 2, 5, 4]]).to_shared(),
            None,
        );
        let field = FieldOwnedD::new(BTreeMap::from([
            (ElementType::TRI3, nd::array![20.0].into_dyn()),
            (ElementType::QUAD4, nd::array![10.0].into_dyn()),
        ]));
        source.update_field("f", field.into_shared());

        let mut target = UMesh::new(
            nd::ArcArray2::from_shape_vec(
                (6, 2),
                vec![0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0],
            )
            .unwrap(),
        );
        target.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 4, 3], [1, 2, 5, 4]]).to_shared(),
            None,
        );

        let op = cp0(&source.view(), &target.view());
        // Left cell overlaps the triangle (area 1/2, extensive 10), right cell the quad (10).
        let ext = op.apply(&field_view(&source), FieldNature::Extensive, 0.0);
        assert_eq!(
            ext.0[&ElementType::QUAD4]
                .iter()
                .copied()
                .collect::<Vec<f64>>(),
            vec![10.0, 10.0]
        );
        let int = op.apply(&field_view(&source), FieldNature::Intensive, 0.0);
        assert_eq!(
            int.0[&ElementType::QUAD4]
                .iter()
                .copied()
                .collect::<Vec<f64>>(),
            vec![10.0, 10.0]
        );
    }

    /// The same operator can evaluate several fields without rebuilding the precompute.
    #[test]
    fn transfer_reuse() {
        let mut source = me::make_imesh_2d(1);
        let f1 = FieldOwnedD::new(BTreeMap::from([(
            ElementType::QUAD4,
            nd::array![7.0].into_dyn(),
        )]));
        let f2 = FieldOwnedD::new(BTreeMap::from([(
            ElementType::QUAD4,
            nd::array![3.0].into_dyn(),
        )]));
        source.update_field("f1", f1.into_shared());
        source.update_field("f2", f2.into_shared());
        let target = me::make_imesh_2d(2);
        let op = cp0(&source.view(), &target.view());
        let r1 = op.apply(
            &source.field("f1", Some(Dimension::D2)).unwrap(),
            FieldNature::Intensive,
            0.0,
        );
        let r2 = op.apply(
            &source.field("f2", Some(Dimension::D2)).unwrap(),
            FieldNature::Intensive,
            0.0,
        );
        assert!(r1.0[&ElementType::QUAD4].iter().all(|&v| v == 7.0));
        assert!(r2.0[&ElementType::QUAD4].iter().all(|&v| v == 3.0));
    }

    /// `apply_update` stores the transferred field on the target mesh.
    #[test]
    fn transfer_apply_update() {
        let source = source_with_field(nd::array![7.0].into_dyn());
        let mut target = me::make_imesh_2d(2);
        let op = cp0(&source.view(), &target.view());
        let old = op.apply_update(
            &mut target,
            "transferred",
            &field_view(&source),
            FieldNature::Intensive,
            0.0,
        );
        assert!(old.is_none());
        let field = target.field("transferred", Some(Dimension::D2)).unwrap();
        assert!(field.0[&ElementType::QUAD4].iter().all(|&v| v == 7.0));
    }

    fn source3d_with_field(values: nd::Array<f64, nd::IxDyn>) -> UMesh {
        let mut source = me::make_imesh_3d(1);
        let field = FieldOwnedD::new(BTreeMap::from([(ElementType::HEX8, values)]));
        source.update_field("f", field.into_shared());
        source
    }

    fn field_view_3d(source: &UMesh) -> FieldViewD<'_> {
        source.field("f", Some(Dimension::D3)).unwrap()
    }

    /// Volume of each 3D cell of a mesh, used to check the conservation integrals in tests.
    fn cell_volumes(mesh: &UMesh) -> Vec<f64> {
        mesh.elements_of_dim(Dimension::D3)
            .map(|e| e.measure3())
            .collect()
    }

    /// Builds a single HEX8 cell whose 8 nodes are enumerated with x fastest, then y, then z.
    fn hex_cell(coords: [[f64; 3]; 8]) -> UMesh {
        let flat: Vec<f64> = coords.iter().copied().flatten().collect();
        let mut mesh = UMesh::new(nd::ArcArray2::from_shape_vec((8, 3), flat).unwrap());
        mesh.add_regular_block(
            ElementType::HEX8,
            nd::arr2(&[[0, 1, 2, 3, 4, 5, 6, 7]]).to_shared(),
            None,
        );
        mesh
    }

    /// A constant intensive field is reproduced exactly by the 3D transfer.
    #[test]
    fn transfer3d_constant_intensive() {
        let source = source3d_with_field(nd::array![7.0].into_dyn());
        let target = me::make_imesh_3d(4);
        let op = cp0(&source.view(), &target.view());
        let field = op.apply(&field_view_3d(&source), FieldNature::Intensive, 0.0);
        let arr = &field.0[&ElementType::HEX8];
        assert_eq!(arr.shape(), &[64]);
        assert!(arr.iter().all(|&v| (v - 7.0).abs() < 1e-10));
    }

    /// A vector field (several components per cell) is transferred component-wise in 3D.
    #[test]
    fn transfer3d_vector_field() {
        let mut source = me::make_imesh_3d(1);
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::HEX8,
            nd::array![[7.0, 3.0]].into_dyn(),
        )]));
        source.update_field("f", field.into_shared());
        let target = me::make_imesh_3d(4);
        let op = cp0(&source.view(), &target.view());
        let field = op.apply(&field_view_3d(&source), FieldNature::Intensive, 0.0);
        let arr = &field.0[&ElementType::HEX8];
        assert_eq!(arr.shape(), &[64, 2]);
        assert!(
            arr.iter()
                .all(|&v| (v - 7.0).abs() < 1e-10 || (v - 3.0).abs() < 1e-10)
        );
    }

    /// A nested refined grid: every target cell lies inside a single source cell, so the
    /// overlap ratio is exactly one and each target cell receives the source value.
    #[test]
    fn transfer3d_nested_ratios() {
        let mut source = me::make_imesh_3d(2);
        let values: Vec<f64> = (0..8).map(|k| (k + 1) as f64).collect();
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::HEX8,
            nd::Array::from_iter(values).into_dyn(),
        )]));
        source.update_field("f", field.into_shared());
        let target = me::make_imesh_3d(4);

        let op = cp0(&source.view(), &target.view());
        let out = op.apply(&field_view_3d(&source), FieldNature::Intensive, 0.0);
        let arr = &out.0[&ElementType::HEX8];
        // Target cell index k = ((z * 4) + y) * 4 + x maps to source (x/2, y/2, z/2) numbered
        // as sz * 4 + sy * 2 + sx.
        let expected: Vec<f64> = (0..64)
            .map(|k| {
                let (z, y, x) = (k / 16, (k % 16) / 4, k % 4);
                (4 * (z / 2) + 2 * (y / 2) + (x / 2) + 1) as f64
            })
            .collect();
        assert_eq!(arr.len(), expected.len());
        for (got, want) in arr.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-10, "got {got}, want {want}");
        }
    }

    /// Partial overlaps are weighted by the overlap ratio: an intensive field averages over the
    /// whole target cell, an extensive field sums the overlapped source quantities.
    #[test]
    fn transfer3d_partial_overlap() {
        let source = source3d_with_field(nd::array![7.0].into_dyn());

        // Target cell exactly half of the source cell in x: [0, 1/2] × [0, 1] × [0, 1].
        let half = hex_cell([
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 1.0],
            [0.5, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]);
        let op = cp0(&source.view(), &half.view());
        let int = op.apply(&field_view_3d(&source), FieldNature::Intensive, 0.0);
        let ext = op.apply(&field_view_3d(&source), FieldNature::Extensive, 0.0);
        assert!((int.0[&ElementType::HEX8][0] - 7.0).abs() < 1e-10);
        assert!((ext.0[&ElementType::HEX8][0] - 3.5).abs() < 1e-10);

        // Target cell overlapping only a quarter of the source cell in x and y.
        let quarter = hex_cell([
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 1.0],
            [0.5, 0.5, 1.0],
            [0.0, 0.5, 1.0],
        ]);
        let op = cp0(&source.view(), &quarter.view());
        let int = op.apply(&field_view_3d(&source), FieldNature::Intensive, 0.0);
        let ext = op.apply(&field_view_3d(&source), FieldNature::Extensive, 0.0);
        assert!((int.0[&ElementType::HEX8][0] - 7.0).abs() < 1e-10);
        assert!((ext.0[&ElementType::HEX8][0] - 1.75).abs() < 1e-10);
    }

    /// The 3D transfer is exactly conservative: for a target mesh offset from the source cells,
    /// the integral of the target field equals the integral of the source field.
    #[test]
    fn transfer3d_mass_conservation() {
        let mut source = me::make_imesh_3d(2);
        let values: Vec<f64> = source
            .elements_of_dim(Dimension::D3)
            .map(|e| {
                let mut sum = [0.0; 3];
                let mut n = 0usize;
                for p in e.coords3() {
                    n += 1;
                    for k in 0..3 {
                        sum[k] += p[k];
                    }
                }
                let c = [sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64];
                1.0 + c[0] + 2.0 * c[1] + 3.0 * c[2]
            })
            .collect();
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::HEX8,
            nd::Array::from_iter(values).into_dyn(),
        )]));
        source.update_field("f", field.into_shared());

        // A target grid offset by a fraction of a source cell so the overlaps are general.
        let axis: Vec<f64> = (0..15).map(|k| -0.25 + 0.1 * k as f64).collect();
        let target = RegularUMeshBuilder::new()
            .add_axis(axis.clone())
            .add_axis(axis.clone())
            .add_axis(axis)
            .build();

        let src_total: f64 = field_view_3d(&source)
            .0
            .values()
            .zip(cell_volumes(&source))
            .map(|(arr, vol)| vol * arr.iter().sum::<f64>())
            .sum();

        let op = cp0(&source.view(), &target.view());
        let ext = op.apply(&field_view_3d(&source), FieldNature::Extensive, 0.0);
        let ext_total: f64 = ext.0.values().map(|a| a.sum()).sum();
        assert!(
            (ext_total - src_total).abs() < 1e-8,
            "extensive total {ext_total} != source total {src_total}"
        );

        let int = op.apply(&field_view_3d(&source), FieldNature::Intensive, 0.0);
        let int_total: f64 = int
            .0
            .values()
            .zip(cell_volumes(&target))
            .map(|(arr, vol)| vol * arr.iter().sum::<f64>())
            .sum();
        assert!(
            (int_total - src_total).abs() < 1e-8,
            "intensive integral {int_total} != source total {src_total}"
        );
    }

    /// Target cells not covered by the source mesh keep the default value.
    #[test]
    fn transfer3d_default_uncovered() {
        let source = source3d_with_field(nd::array![7.0].into_dyn());
        let target = RegularUMeshBuilder::new()
            .add_axis(vec![0.0, 1.0, 2.0])
            .add_axis(vec![0.0, 1.0, 2.0])
            .add_axis(vec![0.0, 1.0, 2.0])
            .build();
        let op = cp0(&source.view(), &target.view());
        let field = op.apply(&field_view_3d(&source), FieldNature::Intensive, 99.0);
        let arr = &field.0[&ElementType::HEX8];
        assert_eq!(arr.shape(), &[8]);
        for (k, &v) in arr.iter().enumerate() {
            let expected = if k == 0 { 7.0 } else { 99.0 };
            assert!((v - expected).abs() < 1e-10, "cell {k}: got {v}");
        }
    }

    /// Disjoint meshes produce only default values.
    #[test]
    fn transfer3d_no_overlap() {
        let source = source3d_with_field(nd::array![7.0].into_dyn());
        let target = RegularUMeshBuilder::new()
            .add_axis(vec![2.0, 3.0])
            .add_axis(vec![2.0, 3.0])
            .add_axis(vec![2.0, 3.0])
            .build();
        let op = cp0(&source.view(), &target.view());
        let field = op.apply(&field_view_3d(&source), FieldNature::Intensive, 99.0);
        assert!(field.0[&ElementType::HEX8].iter().all(|&v| v == 99.0));
    }

    /// A tetrahedral source cell clips the target cells along the diagonal plane.
    #[test]
    fn transfer3d_tetrahedral_source() {
        let mut source = UMesh::new(
            nd::ArcArray2::from_shape_vec(
                (4, 3),
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            )
            .unwrap(),
        );
        source.add_regular_block(
            ElementType::TET4,
            nd::arr2(&[[0, 1, 2, 3]]).to_shared(),
            None,
        );
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::TET4,
            nd::array![7.0].into_dyn(),
        )]));
        source.update_field("f", field.into_shared());

        let target = me::make_imesh_3d(4);
        let op = cp0(&source.view(), &target.view());
        let out = op.apply(&field_view_3d(&source), FieldNature::Intensive, 0.0);
        let arr = &out.0[&ElementType::HEX8];
        for (k, &v) in arr.iter().enumerate() {
            let (i, j, l) = (k % 4, (k / 4) % 4, k / 16);
            let s = i + j + l;
            if s <= 1 {
                assert!(
                    (v - 7.0).abs() < 1e-12,
                    "cell ({i}, {j}, {l}) fully covered: {v}"
                );
            } else if s >= 4 {
                assert_eq!(v, 0.0, "cell ({i}, {j}, {l}) should be outside");
            } else {
                assert!(
                    (0.0..7.0).contains(&v),
                    "cell ({i}, {j}, {l}) partially covered: {v}"
                );
            }
        }
    }

    /// Source cells of several 3D element types are correctly addressed by the overlap matrix.
    #[test]
    fn transfer3d_mixed_source_types() {
        let corners: Vec<[f64; 3]> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
        ];
        let coords: Vec<f64> = corners.iter().copied().flatten().collect();

        let mut source =
            UMesh::new(nd::ArcArray2::from_shape_vec((12, 3), coords.clone()).unwrap());
        source.add_regular_block(
            ElementType::HEX8,
            nd::arr2(&[[0, 1, 2, 3, 4, 5, 6, 7]]).to_shared(),
            None,
        );
        source.add_regular_block(
            ElementType::TET4,
            nd::arr2(&[[8, 9, 10, 11]]).to_shared(),
            None,
        );
        let field = FieldOwnedD::new(BTreeMap::from([
            (ElementType::HEX8, nd::array![10.0].into_dyn()),
            (ElementType::TET4, nd::array![20.0].into_dyn()),
        ]));
        source.update_field("f", field.into_shared());

        // Target cells exactly matching each region: an HEX8 cell that overlaps the source cube
        // (volume 1) and a TET4 cell that overlaps the source tetrahedron (volume 1/6).
        let mut target = UMesh::new(nd::ArcArray2::from_shape_vec((12, 3), coords).unwrap());
        target.add_regular_block(
            ElementType::HEX8,
            nd::arr2(&[[0, 1, 2, 3, 4, 5, 6, 7]]).to_shared(),
            None,
        );
        target.add_regular_block(
            ElementType::TET4,
            nd::arr2(&[[8, 9, 10, 11]]).to_shared(),
            None,
        );

        let src_view = field_view_3d(&source);
        let op = cp0(&source.view(), &target.view());

        let ext = op.apply(&src_view, FieldNature::Extensive, 0.0);
        assert!((ext.0[&ElementType::HEX8][0] - 10.0).abs() < 1e-12);
        assert!((ext.0[&ElementType::TET4][0] - 20.0 / 6.0).abs() < 1e-12);

        let int = op.apply(&src_view, FieldNature::Intensive, 0.0);
        assert!((int.0[&ElementType::HEX8][0] - 10.0).abs() < 1e-12);
        assert!((int.0[&ElementType::TET4][0] - 20.0).abs() < 1e-12);
    }

    /// The same 3D operator can evaluate several fields without rebuilding the precompute.
    #[test]
    fn transfer3d_reuse() {
        let mut source = me::make_imesh_3d(1);
        let f1 = FieldOwnedD::new(BTreeMap::from([(
            ElementType::HEX8,
            nd::array![7.0].into_dyn(),
        )]));
        let f2 = FieldOwnedD::new(BTreeMap::from([(
            ElementType::HEX8,
            nd::array![3.0].into_dyn(),
        )]));
        source.update_field("f1", f1.into_shared());
        source.update_field("f2", f2.into_shared());
        let target = me::make_imesh_3d(2);
        let op = cp0(&source.view(), &target.view());
        let r1 = op.apply(
            &source.field("f1", Some(Dimension::D3)).unwrap(),
            FieldNature::Intensive,
            0.0,
        );
        let r2 = op.apply(
            &source.field("f2", Some(Dimension::D3)).unwrap(),
            FieldNature::Intensive,
            0.0,
        );
        assert!(
            r1.0[&ElementType::HEX8]
                .iter()
                .all(|&v| (v - 7.0).abs() < 1e-10)
        );
        assert!(
            r2.0[&ElementType::HEX8]
                .iter()
                .all(|&v| (v - 3.0).abs() < 1e-10)
        );
    }

    /// `apply_update` stores the transferred field on the 3D target mesh.
    #[test]
    fn transfer3d_apply_update() {
        let source = source3d_with_field(nd::array![7.0].into_dyn());
        let mut target = me::make_imesh_3d(2);
        let op = cp0(&source.view(), &target.view());
        let old = op.apply_update(
            &mut target,
            "transferred",
            &field_view_3d(&source),
            FieldNature::Intensive,
            0.0,
        );
        assert!(old.is_none());
        let field = target.field("transferred", Some(Dimension::D3)).unwrap();
        assert!(
            field.0[&ElementType::HEX8]
                .iter()
                .all(|&v| (v - 7.0).abs() < 1e-10)
        );
    }

    /// An upcast (lower-dimensional source to higher-dimensional target) fails with a clear
    /// message: the conservative transfer cannot invent a measure.
    #[test]
    #[should_panic(expected = "cannot transfer from lower-dimensional source cells")]
    fn transfer_upcast_panics() {
        let mut source = UMesh::new(nd::ArcArray2::from_shape_vec((4, 3), vec![0.0; 12]).unwrap());
        source.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).to_shared(),
            None,
        );
        let target = me::make_imesh_3d(1);
        let _ = cp0(&source.view(), &target.view());
    }

    /// Feeding meshes with different space dimensions fails with a clear message.
    #[test]
    #[should_panic(expected = "same space dimension")]
    fn transfer_space_dim_mismatch_panics() {
        let source = me::make_imesh_2d(1);
        let target = me::make_imesh_3d(1);
        let _ = cp0(&source.view(), &target.view());
    }

    /// An empty source mesh fails with a clear message.
    #[test]
    #[should_panic(expected = "Source mesh should not be empty")]
    fn transfer_empty_source_panics() {
        let source = UMesh::new(nd::ArcArray2::from_shape_vec((0, 2), vec![]).unwrap());
        let target = me::make_imesh_2d(2);
        let _ = cp0(&source.view(), &target.view());
    }

    /// An equal-dimensional but non-full-dimensional transfer (a 2D surface in 3D) is still
    /// rejected: only full-dimensional equal-dimensional transfers use the volumetric path.
    #[test]
    #[should_panic(expected = "Source mesh should be full-dimensional")]
    fn transfer_surface_to_surface_in_3d_panics() {
        let mut source = UMesh::new(nd::ArcArray2::from_shape_vec((4, 3), vec![0.0; 12]).unwrap());
        source.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).to_shared(),
            None,
        );
        let mut target = UMesh::new(nd::ArcArray2::from_shape_vec((4, 3), vec![0.0; 12]).unwrap());
        target.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).to_shared(),
            None,
        );
        let _ = cp0(&source.view(), &target.view());
    }

    /// Remapping a PHED Voronoi cell against itself must reproduce its value exactly: the overlap
    /// volume of a cell with itself equals its own measure. This is a regression test for a
    /// non-planar-face bug in the 3D intersection: a faces slightly warped out of its best-fit
    /// plane was clipped against its own plane and wrongly rejected, so the self-overlap came out
    /// below the cell measure and the intensive remap was not the identity.
    #[test]
    #[cfg(feature = "io")]
    fn transfer_phed_self_remap_is_identity() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/cell80_mesh_27.med"
        ));
        if !path.exists() {
            eprintln!("skipping: data file not present: {}", path.display());
            return;
        }
        let mut m = crate::prelude::read(path).expect("read cell80_mesh_27.med");
        assert_eq!(m.topological_dimension(), Some(Dimension::D3));
        // Only PHED cells in this file.
        let (et, block) = m.blocks().next().unwrap();
        assert!(block.element_type() == ElementType::PHED);
        let _ = et;

        let op = cp0(&m.view(), &m.view());

        // The measure self-remap must equal the cell measure itself: a cell remapped against
        // itself must be a fixed point (overlap / measure == 1).
        crate::tools::measure::Measurable::measure_update(&mut m, "Measure", None);
        let fm = m.field("Measure", Some(Dimension::D3)).unwrap();
        let ref_vol = fm.0[&ElementType::PHED][0];
        let outm = op.apply(&fm, FieldNature::Intensive, 0.0);
        let remapped = outm.0[&ElementType::PHED][0];
        assert!(
            (remapped - ref_vol).abs() < 1e-6 * ref_vol,
            "cell remapped against itself should keep its volume {ref_vol}, got {remapped}"
        );

        // A constant intensive field (value 1.0 per source cell) must also be reproduced exactly.
        let field = FieldOwnedD::new(BTreeMap::from([(
            ElementType::PHED,
            nd::array![1.0].into_dyn(),
        )]));
        m.update_field("constant", field.into_shared());
        let fv = m.field("constant", Some(Dimension::D3)).unwrap();
        let out = op.apply(&fv, FieldNature::Intensive, 0.0);
        let arr = &out.0[&ElementType::PHED];
        assert_eq!(arr.shape(), &[1]);
        assert!(
            (arr[0] - 1.0).abs() < 1e-6,
            "intensive self-remap of a constant field should be 1.0, got {}",
            arr[0]
        );
    }
}

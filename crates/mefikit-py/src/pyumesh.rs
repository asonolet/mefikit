use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{Display, Formatter},
};

use mefikit::{
    mesh::{ElementLike, ElementType, FieldArcD},
    prelude as mf,
    tools::{
        Descendable, Measurable, NodeDuplicates, Overlayable, Reorientable, Transformable,
        fieldexpr::{MeshEvalUpdatable, MeshEvaluable},
    },
};

use std::path::Path;

use numpy::ndarray as nd;
use numpy::{self as np, PyReadonlyArray2};

use super::element::{etype_to_str, str_to_etype};
use crate::pyfield::PyField;
use crate::pyfields::PyFieldsMapping;
use crate::pygroups::PyGroupsMapping;
use crate::pynodefields::PyNodeFieldsMapping;
use crate::pytimeseries::PyTimeSeriesMapping;
use crate::select::{PySelectionResult, extract_selector, selector_to_selection};

fn map_io_err(err: mf::MefikitIOError) -> PyErr {
    match err {
        mf::MefikitIOError::Io(err) => PyOSError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// `(ids, values)` pair returned by `UMesh.node_field`.
type PyNodeField<'py> = (
    Bound<'py, np::PyArray1<usize>>,
    Bound<'py, np::PyArrayDyn<f64>>,
);

#[pyclass(str)]
#[pyo3(name = "UMesh")]
#[derive(PartialEq)]
pub struct PyUMesh {
    pub(crate) inner: mf::UMesh,
}

/// Whether a mesh contains a 2D cell with circular-arc edges.
fn has_quadratic_2d(mesh: &PyUMesh) -> bool {
    mesh.inner.blocks().any(|(et, _)| {
        matches!(
            *et,
            ElementType::TRI6
                | ElementType::TRI7
                | ElementType::QUAD8
                | ElementType::QUAD9
                | ElementType::QPOLY
        )
    })
}

#[derive(IntoPyObject)]
enum PyConnectivity<'py> {
    Regular(Bound<'py, np::PyArray2<usize>>),
    Poly(
        Bound<'py, np::PyArray1<usize>>,
        Bound<'py, np::PyArray1<usize>>,
    ),
}

#[pymethods]
impl PyUMesh {
    #[new]
    fn new(coords: np::PyReadonlyArray2<'_, f64>) -> Self {
        mf::UMesh::new(coords.as_array().to_shared()).into()
    }

    #[classmethod]
    #[pyo3(signature = (source, coords=None, *, dim=None, element_types=None))]
    fn from_mesh(
        _cls: &Bound<'_, pyo3::types::PyType>,
        source: &PyUMesh,
        coords: Option<PyReadonlyArray2<'_, f64>>,
        dim: Option<usize>,
        element_types: Option<Vec<String>>,
    ) -> PyResult<Self> {
        if dim.is_some() && element_types.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Only one of dim and element_types may be provided.",
            ));
        }

        let selected = if let Some(dim) = dim {
            let dimension =
                mf::Dimension::try_from(dim).map_err(pyo3::exceptions::PyValueError::new_err)?;
            Some(
                source
                    .inner
                    .element_types()
                    .copied()
                    .filter(|element_type| element_type.dimension() == dimension)
                    .collect::<BTreeSet<_>>(),
            )
        } else {
            element_types
                .map(|names| {
                    names
                        .into_iter()
                        .map(|name| super::element::try_str_to_etype(&name))
                        .collect::<Result<BTreeSet<_>, _>>()
                        .map_err(pyo3::exceptions::PyValueError::new_err)
                })
                .transpose()?
        };

        let coords = coords.map(|coords| coords.as_array().to_owned().into_shared());
        let result = mf::from_mesh(
            &source.inner.view(),
            coords.as_ref().map(|coords| coords.view()),
            selected.as_ref(),
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(result.into())
    }

    /// Returns a copy owned by python of the array coordinates
    fn coords<'py>(&self, py: Python<'py>) -> Bound<'py, np::PyArray2<f64>> {
        np::PyArray2::from_array(py, &self.inner.coords())
    }

    fn block_types(&self) -> Vec<String> {
        self.inner
            .element_types()
            .map(|&et| etype_to_str(et))
            .collect()
    }

    fn blocks<'py>(&self, py: Python<'py>) -> BTreeMap<String, PyConnectivity<'py>> {
        self.inner
            .blocks()
            .map(|(&et, block)| {
                let et = etype_to_str(et);
                let conn = match &block.connectivity {
                    mf::Connectivity::Regular(c) => {
                        PyConnectivity::Regular(np::PyArray2::from_array(py, c))
                    }
                    mf::Connectivity::Poly(conn) => PyConnectivity::Poly(
                        np::PyArray1::from_array(py, &conn.data),
                        np::PyArray1::from_array(py, &conn.offsets),
                    ),
                };
                (et, conn)
            })
            .collect()
    }

    #[getter]
    fn fields(slf: &Bound<'_, Self>) -> PyFieldsMapping {
        PyFieldsMapping {
            mesh: slf.clone().unbind(),
        }
    }

    #[getter]
    fn node_fields(slf: &Bound<'_, Self>) -> PyNodeFieldsMapping {
        PyNodeFieldsMapping {
            mesh: slf.clone().unbind(),
        }
    }

    #[getter]
    fn time_series(slf: &Bound<'_, Self>) -> PyTimeSeriesMapping {
        PyTimeSeriesMapping {
            mesh: slf.clone().unbind(),
        }
    }

    #[getter]
    fn groups(slf: &Bound<'_, Self>) -> PyGroupsMapping {
        PyGroupsMapping {
            mesh: slf.clone().unbind(),
        }
    }

    fn to_json(&self) -> String {
        serde_json::to_string(&self.inner).unwrap()
    }

    fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(&self.inner).unwrap()
    }

    /// Add a regular block of elements to the mesh.
    #[pyo3(signature = (et, block, fields=None))]
    fn add_regular_block(
        &mut self,
        et: &str,
        block: np::PyReadonlyArray2<'_, usize>,
        fields: Option<BTreeMap<String, np::PyReadonlyArray<'_, f64, nd::IxDyn>>>,
    ) {
        let fields = fields.map(|f| {
            f.iter()
                .map(|(n, f)| (n.to_owned(), f.as_array().to_shared()))
                .collect()
        });
        self.inner
            .add_regular_block(str_to_etype(et), block.as_array().to_shared(), fields);
    }

    /// Add a poly (variable-size) element block to the mesh.
    #[pyo3(signature = (et, conn, offsets, fields=None))]
    fn add_poly_block(
        &mut self,
        et: &str,
        conn: np::PyReadonlyArray1<'_, usize>,
        offsets: np::PyReadonlyArray1<'_, usize>,
        fields: Option<BTreeMap<String, np::PyReadonlyArray<'_, f64, nd::IxDyn>>>,
    ) {
        let fields = fields.map(|f| {
            f.iter()
                .map(|(n, f)| (n.to_owned(), f.as_array().to_shared()))
                .collect()
        });
        self.inner.add_poly_block(
            str_to_etype(et),
            conn.as_array().to_shared(),
            offsets.as_array().to_shared(),
            fields,
        );
    }

    /// Add a field to the mesh.
    fn set_field(
        &mut self,
        name: &str,
        field: BTreeMap<String, np::PyReadonlyArray<'_, f64, nd::IxDyn>>,
    ) {
        let field: BTreeMap<ElementType, _> = field
            .iter()
            .map(|(et, f)| (str_to_etype(et), f.as_array().to_shared()))
            .collect();
        self.inner.update_field(name, FieldArcD::new(field));
    }

    /// Node ids of the optional node-support block, or None.
    fn field_node_ids<'py>(&self, py: Python<'py>) -> Option<Bound<'py, np::PyArray1<usize>>> {
        self.inner
            .field_node_ids()
            .map(|ids| np::PyArray1::from_array(py, &ids))
    }

    /// Create or replace the node-support block from ascending unique node ids.
    fn set_field_nodes(&mut self, ids: Vec<usize>) -> PyResult<()> {
        self.inner
            .set_field_nodes(ids)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Remove the node-support block and all node fields.
    fn remove_field_nodes(&mut self) {
        self.inner.remove_field_nodes();
    }

    /// Names of the fields carried by the node support.
    fn node_field_names(&self) -> Vec<String> {
        self.inner.node_field_names()
    }

    /// Node field as (ids, values), or None when it does not exist.
    fn node_field<'py>(&self, py: Python<'py>, name: &str) -> Option<PyNodeField<'py>> {
        self.inner.node_field(name).map(|field| {
            (
                np::PyArray1::from_array(py, &field.ids),
                np::PyArrayDyn::from_array(py, &field.values),
            )
        })
    }

    /// Set a node field on the existing node support.
    fn set_node_field(
        &mut self,
        name: &str,
        values: np::PyReadonlyArray<'_, f64, nd::IxDyn>,
    ) -> PyResult<()> {
        self.inner
            .set_node_field(name, values.as_array().to_shared().into_dyn())
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Value of node field `name` at a single node (O(log n)), or None.
    fn node_field_at<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        node: usize,
    ) -> Option<Bound<'py, np::PyArrayDyn<f64>>> {
        self.inner
            .node_field_at(name, node)
            .map(|value| np::PyArrayDyn::from_array(py, &value))
    }

    #[staticmethod]
    fn read(path: &str) -> PyResult<Self> {
        let mesh = mf::read(Path::new(path)).map_err(map_io_err)?;
        Ok(mesh.into())
    }

    fn write(&self, path: &str) -> PyResult<()> {
        mf::write(Path::new(path), self.inner.view()).map_err(map_io_err)
    }

    #[pyo3(signature = (src_dim=None, target_dim=None))]
    fn descend(&self, src_dim: Option<usize>, target_dim: Option<usize>) -> Self {
        let src_dim = src_dim.map(|i| i.try_into().unwrap());
        let target_dim = target_dim.map(|i| i.try_into().unwrap());
        self.inner.descend(src_dim, target_dim).into()
    }

    #[pyo3(signature = (src_dim=None, target_dim=None))]
    fn descend_update(
        &mut self,
        src_dim: Option<usize>,
        target_dim: Option<usize>,
    ) -> Option<Self> {
        let src_dim = src_dim.map(|i| i.try_into().unwrap());
        let target_dim = target_dim.map(|i| i.try_into().unwrap());
        self.inner
            .descend_update(src_dim, target_dim)
            .map(|m| m.into())
    }

    #[pyo3(signature = (src_dim=None, target_dim=None))]
    fn boundaries(&self, src_dim: Option<usize>, target_dim: Option<usize>) -> Self {
        let src_dim = src_dim.map(|i| i.try_into().unwrap());
        let target_dim = target_dim.map(|i| i.try_into().unwrap());
        self.inner.boundaries(src_dim, target_dim).into()
    }

    #[pyo3(signature = (src_dim=None, target_dim=None))]
    fn boundaries_update(
        &mut self,
        src_dim: Option<usize>,
        target_dim: Option<usize>,
    ) -> Option<Self> {
        let src_dim = src_dim.map(|i| i.try_into().unwrap());
        let target_dim = target_dim.map(|i| i.try_into().unwrap());
        self.inner
            .boundaries_update(src_dim, target_dim)
            .map(|m| m.into())
    }

    #[pyo3(signature = (src_dim=None, link_dim=None, with_fields=true))]
    fn connected_components(
        &self,
        src_dim: Option<usize>,
        link_dim: Option<usize>,
        with_fields: bool,
    ) -> Vec<Self> {
        let src_dim = src_dim.map(|i| i.try_into().unwrap());
        let link_dim = link_dim.map(|i| i.try_into().unwrap());
        mf::compute_connected_components(&self.inner, src_dim, link_dim, with_fields)
            .into_iter()
            .map(|m| m.into())
            .collect()
    }

    fn measure<'py>(&self, py: Python<'py>) -> BTreeMap<String, Bound<'py, np::PyArray1<f64>>> {
        mf::measure(&self.inner.view(), None)
            .iter()
            .map(|(&et, arr)| (etype_to_str(et), np::PyArray1::from_array(py, arr)))
            .collect()
    }

    fn measure_update(&mut self) {
        self.inner.measure_update("Measure", None);
    }

    // Returns a copy owned by python of the array coordinates
    // fn fields<'py>(&self, py: Python<'py>) -> BTreeMap<String, np::PyField<f64>> {
    //     self.inner
    //         .fields()
    //         .map(|(n, f)| {
    //             let pyf = np::PyArray::from_array(py, f.into());
    //             (n, pyf)
    //         })
    //         .collect()
    // }

    fn crack(&self, cut_mesh: &PyUMesh) -> Self {
        mf::crack(self.inner.clone(), &cut_mesh.inner.view()).into()
    }

    #[pyo3(signature = (reference, eps=1e-12))]
    fn snap(&self, reference: &PyUMesh, eps: f64) -> Self {
        let mut snapped = self.inner.clone();
        snapped.snap_on(&reference.inner.view(), eps);
        snapped.into()
    }

    #[pyo3(signature = (eps=1e-12))]
    fn merge_nodes(&self, eps: f64) -> Self {
        let mut merged = self.inner.clone();
        merged.merge_nodes(eps);
        merged.into()
    }

    /// Returns a new mesh with unused coordinates removed and connectivity renumbered.
    fn remove_unused_coords(&self) -> Self {
        self.inner.remove_unused_coords().into()
    }

    fn extrude(&self, along: &Bound<'_, PyAny>) -> PyResult<Self> {
        let along: Vec<f64> = along.extract()?;
        let new_mesh = mf::extrude(&self.inner.view(), &along);
        Ok(new_mesh.into())
    }

    fn extrude_parallel(&self, along: PyReadonlyArray2<'_, f64>) -> Self {
        let new_mesh = mf::extrude_parallel(&self.inner.view(), along.as_array());
        new_mesh.into()
    }

    fn extrude_curv(&self, along: PyReadonlyArray2<'_, f64>) -> Self {
        let new_mesh = mf::extrude_curv(&self.inner.view(), along.as_array());
        new_mesh.into()
    }

    /// Slices the mesh with a plane (3D) or a line (2D).
    ///
    /// The hyperplane is defined by a point `origin` and a `normal`: in 3D it is the
    /// plane through `origin` with normal `normal`; in 2D it is the line through
    /// `origin` normal to `normal`. A 3D mesh produces a 2D `PGON` mesh embedded in
    /// 3D, a 2D mesh produces a 1D `SEG2` mesh.
    ///
    /// Quadratic cells are handled on a best-effort basis using their corner nodes only. The
    /// mesh must be full-dimensional in its space; a 2D surface embedded in 3D is rejected.
    #[pyo3(signature = (origin, normal))]
    fn slice(&self, origin: Vec<f64>, normal: Vec<f64>) -> PyResult<Self> {
        check_slice_args(self.inner.space_dimension(), &origin, &normal, "normal")?;
        check_slice_mesh_dimension(
            self.inner.space_dimension(),
            self.inner.topological_dimension(),
        )?;
        Ok(mf::slice(&self.inner.view(), &origin, &normal).into())
    }

    /// Slices the mesh with a line through `origin` with direction `direction`.
    ///
    /// A 3D mesh produces a 1D `SEG2` mesh embedded in 3D, and a 2D mesh produces a 1D
    /// `SEG2` mesh embedded in 2D. The direction does not need to be normalized. Quadratic cells
    /// are handled using their corner nodes only. The mesh must be full-dimensional in its space;
    /// a 2D surface embedded in 3D is rejected.
    #[pyo3(signature = (origin, direction))]
    fn slice_line(&self, origin: Vec<f64>, direction: Vec<f64>) -> PyResult<Self> {
        check_slice_args(
            self.inner.space_dimension(),
            &origin,
            &direction,
            "direction",
        )?;
        check_slice_mesh_dimension(
            self.inner.space_dimension(),
            self.inner.topological_dimension(),
        )?;
        Ok(mf::slice_line(&self.inner.view(), &origin, &direction).into())
    }

    #[pyo3(signature = (expr, dim=None))]
    fn select(
        slf: &Bound<'_, Self>,
        expr: &Bound<'_, PyAny>,
        dim: Option<usize>,
    ) -> PyResult<PySelectionResult> {
        let dim = dim.map(|d| d.try_into().expect("invalid dimension"));
        let sel = selector_to_selection(extract_selector(expr)?);
        Ok(PySelectionResult {
            mesh: slf.clone().unbind(),
            expr: sel,
            dim,
        })
    }

    #[pyo3(signature = (expr, dim=None))]
    fn eval<'py>(
        &self,
        py: Python<'py>,
        expr: PyField,
        dim: Option<usize>,
    ) -> BTreeMap<String, Bound<'py, np::PyArray<f64, nd::IxDyn>>> {
        let dim = dim.map(|d| d.try_into().expect("invalid dimension"));
        let f = self.inner.eval_field(dim, expr.into());
        f.0.into_iter()
            .map(|(et, v)| (etype_to_str(et), np::PyArray::from_owned_array(py, v)))
            .collect()
    }

    #[pyo3(signature = (name, expr, dim=None))]
    fn eval_update(&mut self, name: &str, expr: PyField, dim: Option<usize>) {
        let dim = dim.map(|d| d.try_into().expect("invalid dimension"));
        self.inner.eval_update_field(name, dim, expr.into());
    }

    #[pyo3(signature = (expr,))]
    fn eval_node<'py>(
        &self,
        py: Python<'py>,
        expr: PyField,
    ) -> Bound<'py, np::PyArray<f64, nd::IxDyn>> {
        let f = self.inner.eval_node_field(expr.into());
        np::PyArray::from_array(py, &f)
    }

    #[pyo3(signature = (name, expr))]
    fn eval_update_node(&mut self, name: &str, expr: PyField) -> bool {
        self.inner
            .eval_update_node_field(name, expr.into())
            .is_some()
    }

    fn split(&self) -> Self {
        let new_mesh = mf::split(&self.inner.view());
        new_mesh.into()
    }

    fn polyze(&self) -> Self {
        let new_mesh = mf::polyze(&self.inner.view());
        new_mesh.into()
    }

    fn unpolyze(&self) -> PyResult<Self> {
        let new_mesh =
            mf::unpolyze(&self.inner.view()).map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(new_mesh.into())
    }

    fn simplexize(&self) -> PyResult<Self> {
        let new_mesh = mf::simplexize::simplexize(&self.inner.view(), None);
        Ok(new_mesh.into())
    }

    fn reorient(&self) -> Self {
        // Use the owned trait path so that coords, families, fields and groups are carried
        // over by `Arc` sharing instead of being deep-copied through the view-based free
        // function (`&UMeshView` has no access to the shared storage, so it must copy).
        let new_mesh = Reorientable::reorient(&self.inner);
        new_mesh.into()
    }

    fn num_elements(&self) -> usize {
        self.inner.num_elements()
    }

    // ==================== Geometry transforms ====================

    /// Returns a translated copy of this mesh.
    fn translate(&self, v: Vec<f64>) -> PyResult<Self> {
        Transformable::translate(&self.inner, &v)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    /// Returns a non-uniformly scaled copy of this mesh.
    fn scale(&self, factors: Vec<f64>) -> PyResult<Self> {
        Transformable::scale(&self.inner, &factors)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    /// Returns a uniformly scaled copy of this mesh.
    fn scale_uniform(&self, factor: f64) -> PyResult<Self> {
        Transformable::scale_uniform(&self.inner, factor)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    /// Returns a copy of this mesh rotated by `angle` radians around an axis
    /// through the origin.
    fn rotate(&self, axis: Vec<f64>, angle: f64) -> PyResult<Self> {
        Transformable::rotate(&self.inner, &axis, angle)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    /// Returns a copy of this mesh rotated by `angle` radians around an axis
    /// through `center`.
    fn rotate_about(&self, center: Vec<f64>, axis: Vec<f64>, angle: f64) -> PyResult<Self> {
        Transformable::rotate_about(&self.inner, &center, &axis, angle)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    /// Returns a copy of this mesh mirrored through a plane through the origin
    /// with the given normal.
    fn mirror(&self, normal: Vec<f64>) -> PyResult<Self> {
        Transformable::mirror(&self.inner, &normal)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    /// Returns a copy of this mesh mirrored through a plane through `point` with
    /// the given normal.
    fn mirror_about(&self, point: Vec<f64>, normal: Vec<f64>) -> PyResult<Self> {
        Transformable::mirror_about(&self.inner, &point, &normal)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    /// Returns a copy of this mesh transformed by a `Transform` (or an explicit
    /// 4x4 homogeneous matrix).
    fn transform(&self, tr: &Bound<'_, pyo3::types::PyAny>) -> PyResult<Self> {
        let tr = crate::pytransform::extract_transform(tr)?;
        Transformable::transform(&self.inner, &tr)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    /// Returns a mesh made of `n` copies of this mesh, each transformed by the
    /// powers `step`, `step@step`, ... of `step`.
    fn duplicate(&self, step: &crate::pytransform::PyTransform, n: usize) -> PyResult<Self> {
        Transformable::duplicate(&self.inner, &step.inner, n)
            .map_err(pyo3::exceptions::PyValueError::new_err)
            .map(Into::into)
    }

    // ==================== Group Operations ====================

    /// Computes the boolean overlay of this mesh (as mesh1) with `mesh2`.
    ///
    /// The operation defaults to `OverlayOperation.IMPRINT` which refines the domain of
    /// `self` with the edges of `mesh2`. A closed cutter loop strictly inside a cell is
    /// ignored (a cell with a hole is not a valid element); edges must cross the cell
    /// boundary to produce a cut.
    ///
    /// Only `IMPRINT` supports quadratic meshes. `UNION`, `INTERSECTION`, `DIFFERENCE`
    /// and `SYMMETRIC_DIFFERENCE` raise `ValueError` when either mesh contains TRI6,
    /// TRI7, QUAD8, QUAD9 or QPOLY cells: their inside/outside classification assumes
    /// straight-edged cut pieces and would produce wrong areas on curved pieces.
    #[pyo3(signature = (mesh2, operation=None))]
    fn overlay(&self, mesh2: &PyUMesh, operation: Option<PyOverlayOperation>) -> PyResult<PyUMesh> {
        let operation: mf::OverlayOperation =
            operation.unwrap_or(PyOverlayOperation::Imprint).into();
        if operation != mf::OverlayOperation::Imprint
            && (has_quadratic_2d(self) || has_quadratic_2d(mesh2))
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "boolean overlay operations (UNION, INTERSECTION, DIFFERENCE, \
                 SYMMETRIC_DIFFERENCE) are not supported for quadratic meshes; only IMPRINT is",
            ));
        }
        let result = self.inner.overlay(mesh2.inner.clone(), operation);
        Ok(result.into())
    }

    /// Intersects this 2D mesh with a 1D mesh of `SEG2` or `PLINE` edges.
    ///
    /// The edges of `mesh2` refine the cells of `self`; the result keeps the same domain
    /// (the IMPRINT operation for meshes of different dimensions). `PLINE` cells are split
    /// into their consecutive `SEG2` edges. The 1D elements are assumed not to intersect
    /// one another. A closed polyline strictly inside a cell is ignored (the result would
    /// be a cell with a hole, which is not a valid element). Raises `ValueError` if
    /// `mesh2` contains other element types.
    fn intersect_1d(&self, mesh2: &PyUMesh) -> PyResult<PyUMesh> {
        if let Some(cell) = mesh2
            .inner
            .elements()
            .find(|e| !matches!(e.element_type(), ElementType::SEG2 | ElementType::PLINE))
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "intersect_1d expects a 1D mesh of SEG2 or PLINE elements, found {:?}",
                cell.element_type()
            )));
        }
        let result = self.inner.intersect_1d(mesh2.inner.clone());
        Ok(result.into())
    }

    /// Imprints this surface mesh with `mesh2` wherever the two coincide in 3D space.
    ///
    /// Both meshes must be 2D meshes embedded in 3D space (TRI3, QUAD4 or PGON faces). The
    /// two refined surfaces returned in the `SurfaceOverlay` result share the same
    /// coordinates array, so intersection nodes exist once and both sides become mutually
    /// conformal on the coincident areas. Coincident regions must be piecewise planar within
    /// `tol`; areas not covered by the other surface are copied verbatim. Raises
    /// `ValueError` when a coincident region is not planar or a surface is invalid.
    #[pyo3(signature = (mesh2, tol=1e-9))]
    fn overlay_surfaces(&self, mesh2: &PyUMesh, tol: f64) -> PyResult<PySurfaceOverlay> {
        let out = self
            .inner
            .overlay_surfaces(&mesh2.inner.view(), tol)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(out.into())
    }
}

fn check_slice_mesh_dimension(space_dim: usize, top_dim: Option<mf::Dimension>) -> PyResult<()> {
    let expected = if space_dim == 3 {
        mf::Dimension::D3
    } else {
        mf::Dimension::D2
    };
    if let Some(top) = top_dim
        && top != expected
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Slicing requires full-dimensional cells: got topological dimension {top:?} in a \
             {space_dim}D space. A 2D surface embedded in 3D cannot be sliced; project it to 2D \
             or extrude it first."
        )));
    }
    Ok(())
}

fn check_slice_args(
    space_dim: usize,
    origin: &[f64],
    vector: &[f64],
    vector_name: &str,
) -> PyResult<()> {
    if !(space_dim == 2 || space_dim == 3) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Slicing requires a 2D or 3D mesh, got a {space_dim}D mesh."
        )));
    }
    if origin.len() != space_dim || vector.len() != space_dim {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "origin and {vector_name} must have {space_dim} components."
        )));
    }
    if origin.iter().chain(vector).any(|x| !x.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "origin and {vector_name} must be finite."
        )));
    }
    let norm2 = vector.iter().map(|x| x * x).sum::<f64>();
    if !norm2.is_finite() || norm2 <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{vector_name} must be finite and non-zero."
        )));
    }
    Ok(())
}

pub fn into_view(mesh: &PyUMesh) -> mf::UMeshView<'_> {
    mesh.inner.view()
}

pub fn into_mut(mesh: &mut PyUMesh) -> &mut mf::UMesh {
    &mut mesh.inner
}

impl Display for PyUMesh {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self.inner)
    }
}

impl From<mf::UMesh> for PyUMesh {
    fn from(umesh: mf::UMesh) -> Self {
        PyUMesh { inner: umesh }
    }
}

impl From<PyUMesh> for mf::UMesh {
    fn from(pyumesh: PyUMesh) -> Self {
        pyumesh.inner
    }
}

impl<'a> From<&'a PyUMesh> for &'a mf::UMesh {
    fn from(pyumesh: &'a PyUMesh) -> Self {
        &pyumesh.inner
    }
}

/// Boolean-like operation to perform on two 2D meshes.
#[pyclass(eq, eq_int, from_py_object, name = "OverlayOperation")]
#[derive(Clone, PartialEq)]
pub enum PyOverlayOperation {
    /// Refine `mesh1` with the edges of `mesh2` while keeping `mesh1`'s domain.
    #[pyo3(name = "IMPRINT")]
    Imprint,
    /// Keep the domain covered by at least one of the two meshes.
    #[pyo3(name = "UNION")]
    Union,
    /// Keep the domain covered by both meshes.
    #[pyo3(name = "INTERSECTION")]
    Intersection,
    /// Keep the domain of `mesh1` not covered by `mesh2`.
    #[pyo3(name = "DIFFERENCE")]
    Difference,
    /// Keep the domain covered by exactly one of the two meshes.
    #[pyo3(name = "SYMMETRIC_DIFFERENCE")]
    SymmetricDifference,
}

impl From<PyOverlayOperation> for mf::OverlayOperation {
    fn from(op: PyOverlayOperation) -> Self {
        match op {
            PyOverlayOperation::Imprint => mf::OverlayOperation::Imprint,
            PyOverlayOperation::Union => mf::OverlayOperation::Union,
            PyOverlayOperation::Intersection => mf::OverlayOperation::Intersection,
            PyOverlayOperation::Difference => mf::OverlayOperation::Difference,
            PyOverlayOperation::SymmetricDifference => mf::OverlayOperation::SymmetricDifference,
        }
    }
}

/// Result of `UMesh.overlay_surfaces`.
///
/// `refined1` and `refined2` hold the imprinted faces of the first and second input
/// surface respectively; they share the same coordinates array. The parents maps relate
/// each input face `(type, index)` to the elements it produced in the refined mesh.
#[pyclass]
#[pyo3(name = "SurfaceOverlay")]
pub struct PySurfaceOverlay {
    inner: mf::SurfaceOverlay,
}

/// Parent map key/value type: element ids as `(type name, index)` pairs.
type PyParents = BTreeMap<(String, usize), Vec<(String, usize)>>;

fn parents_to_py<'a>(
    parents: impl IntoIterator<Item = (&'a mf::ElementId, &'a Vec<mf::ElementId>)>,
) -> PyParents {
    parents
        .into_iter()
        .map(|(face, pieces)| {
            let key = (etype_to_str(face.element_type()), face.index());
            let pieces = pieces
                .iter()
                .map(|id| (etype_to_str(id.element_type()), id.index()))
                .collect();
            (key, pieces)
        })
        .collect()
}

#[pymethods]
impl PySurfaceOverlay {
    /// Refined faces of the first input surface.
    #[getter]
    fn refined1(&self) -> PyUMesh {
        self.inner.refined1.clone().into()
    }

    /// Refined faces of the second input surface.
    #[getter]
    fn refined2(&self) -> PyUMesh {
        self.inner.refined2.clone().into()
    }

    /// Input face id -> produced elements, for the first surface.
    #[getter]
    fn parents1(&self) -> PyParents {
        parents_to_py(&self.inner.parents1)
    }

    /// Input face id -> produced elements, for the second surface.
    #[getter]
    fn parents2(&self) -> PyParents {
        parents_to_py(&self.inner.parents2)
    }
}

impl From<mf::SurfaceOverlay> for PySurfaceOverlay {
    fn from(inner: mf::SurfaceOverlay) -> Self {
        PySurfaceOverlay { inner }
    }
}

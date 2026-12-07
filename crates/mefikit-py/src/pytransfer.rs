use numpy as np;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::fmt::{Display, Formatter};
use std::path::Path;
use std::sync::Arc;

use mefikit::prelude as mf;
use mefikit::tools::Transfer;
use mefikit::tools::meshless::DistanceWeighting;

fn map_transfer_err(err: mf::MefikitIOError) -> PyErr {
    match err {
        mf::MefikitIOError::Io(err) => PyOSError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn save_transfer(
    op: &mf::TransferOperator,
    path: &str,
    compressed: bool,
    default_val: f64,
) -> PyResult<()> {
    let options = mf::transfer::TransferSaveOptions {
        compressed,
        default_value: Some(default_val),
    };
    op.save_with(Path::new(path), &options)
        .map_err(map_transfer_err)
}

use crate::element::etype_to_str;
use crate::pyfield::PyField;
use crate::pyumesh::{PyUMesh, into_mut, into_view};

fn field_nature(extensive: bool) -> mf::FieldNature {
    if extensive {
        mf::FieldNature::Extensive
    } else {
        mf::FieldNature::Intensive
    }
}

fn parse_support(s: Option<&str>, mesh: &mf::UMesh) -> PyResult<mf::Support> {
    let default = || mf::Support::Cell(mesh.topological_dimension().unwrap_or(mf::Dimension::D3));
    match s {
        None => Ok(default()),
        Some("nodes") => Ok(mf::Support::Node),
        Some(other) => {
            let dimension = other.parse::<u8>().map_err(|_| {
                PyValueError::new_err(format!(
                    "invalid support {other:?}: expected 'nodes' or a dimension 0..3"
                ))
            })?;
            let dimension = mf::Dimension::try_from(dimension).map_err(|_| {
                PyValueError::new_err(format!(
                    "invalid support dimension {dimension}: expected 0..3"
                ))
            })?;
            if let Some(topological) = mesh.topological_dimension()
                && dimension != topological
            {
                return Err(PyValueError::new_err(format!(
                    "cell support dimension {} does not match the mesh topological dimension {}",
                    u8::from(dimension),
                    u8::from(topological)
                )));
            }
            Ok(mf::Support::Cell(dimension))
        }
    }
}

/// Node ids of the node support, falling back to used nodes or, for a mesh
/// with no elements (a point cloud), every coordinate row.
fn node_support_ids(mesh: &mf::UMesh) -> Vec<usize> {
    mesh.node_block_ids()
        .map(|ids| ids.to_vec())
        .unwrap_or_else(|| {
            let used = mesh.used_nodes();
            if used.is_empty() {
                (0..mesh.coords().nrows()).collect()
            } else {
                used
            }
        })
}

/// Builds the temporary VERTEX mesh used to evaluate a node-field expression.
fn node_expression_mesh(mesh: &mf::UMesh, expr: &mf::fieldexpr::FieldExpr) -> PyResult<mf::UMesh> {
    let ids = node_support_ids(mesh);
    let n = ids.len();
    let coords = mesh.coords().select(ndarray::Axis(0), &ids).to_owned();

    let mut references = Vec::new();
    expr.field_references(&mut references);
    references.sort_unstable();
    references.dedup();

    let mut fields = std::collections::BTreeMap::new();
    for name in &references {
        let field = mesh.node_field(name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "source mesh has no node field named '{name}' for this expression"
            ))
        })?;
        fields.insert((*name).to_string(), field.values.to_owned().into_shared());
    }

    let mut vm = mf::UMesh::new(coords.into_shared());
    let conn = ndarray::Array2::from_shape_vec((n, 1), (0..n).collect()).unwrap();
    vm.add_regular_block(mf::ElementType::VERTEX, conn.into_shared(), Some(fields));
    Ok(vm)
}

/// Builds a transfer expression for `expr`, to be evaluated later on the target mesh.
fn transfer_expr<'py>(
    py: Python<'py>,
    src_mesh: &Py<PyUMesh>,
    op: &Arc<mf::TransferOperator>,
    def_val: f64,
    extensive: bool,
    expr: &Bound<'py, PyAny>,
) -> PyResult<PyField> {
    let pyf: PyField = expr.try_into()?;
    let guard = src_mesh.bind(py).borrow();
    let result = if op.src_support() == mf::Support::Node {
        let vm = node_expression_mesh(&guard.inner, &pyf.inner)?;
        Arc::clone(op).expr(&vm, pyf.inner, field_nature(extensive), def_val)
    } else {
        Arc::clone(op).expr(&guard.inner, pyf.inner, field_nature(extensive), def_val)
    };
    Ok(result.into())
}

/// Evaluates `expr` on the source mesh and transfers it onto the target cells eagerly.
fn transfer_eval<'py>(
    py: Python<'py>,
    src_mesh: &Py<PyUMesh>,
    op: &Arc<mf::TransferOperator>,
    def_val: f64,
    extensive: bool,
    expr: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let pyf: PyField = expr.try_into()?;
    let guard = src_mesh.bind(py).borrow();
    let field = if op.src_support() == mf::Support::Node {
        let vm = node_expression_mesh(&guard.inner, &pyf.inner)?;
        op.eval(&vm, pyf.inner, field_nature(extensive), def_val)
    } else {
        op.eval(&guard.inner, pyf.inner, field_nature(extensive), def_val)
    };
    let dict = PyDict::new(py);
    for (et, arr) in field.0.iter() {
        dict.set_item(etype_to_str(*et), np::PyArray::from_array(py, arr))?;
    }
    Ok(dict)
}

/// Applies a named source field to a target mesh, writing node fields when the
/// operator targets node support.
fn transfer_apply_update(
    src_mesh: &PyUMesh,
    field_name: &str,
    tgt_mesh: &mut PyUMesh,
    tgt_field_name: Option<&str>,
    op: &Arc<mf::TransferOperator>,
    def_val: f64,
    extensive: bool,
) -> PyResult<()> {
    let name = tgt_field_name.unwrap_or(field_name);
    let src_view = into_view(src_mesh);
    let nature = field_nature(extensive);
    let field = if op.src_support() == mf::Support::Node {
        let nf = src_view.node_field(field_name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "source mesh has no node field named {field_name:?}"
            ))
        })?;
        mf::FieldViewD::new(std::collections::BTreeMap::from([(
            mf::ElementType::VERTEX,
            nf.values,
        )]))
    } else {
        src_view.field(field_name, None).ok_or_else(|| {
            PyValueError::new_err(format!("source mesh has no field named {field_name:?}"))
        })?
    };

    if op.tgt_support() == mf::Support::Node {
        let n_support = tgt_mesh
            .inner
            .node_block_ids()
            .map_or_else(|| tgt_mesh.inner.used_nodes().len(), |ids| ids.len());
        if n_support != op.n_tgt() {
            return Err(PyValueError::new_err(format!(
                "the target node support has {n_support} nodes, but this transfer expects {}",
                op.n_tgt()
            )));
        }
    }
    op.apply_update(into_mut(tgt_mesh), name, &field, nature, def_val);
    Ok(())
}

// ---------------------------------------------------------------------------
// DistanceWeighting
// ---------------------------------------------------------------------------

#[pyclass(from_py_object)]
#[pyo3(name = "DistanceWeighting")]
#[derive(Clone)]
pub enum PyDistanceWeighting {
    Constant(),
    InverseDistance { exponent: f64 },
    CompactSupport { exponent: f64 },
    Gaussian(),
}

impl From<PyDistanceWeighting> for DistanceWeighting {
    fn from(weighting: PyDistanceWeighting) -> Self {
        match weighting {
            PyDistanceWeighting::Constant() => DistanceWeighting::Constant,
            PyDistanceWeighting::InverseDistance { exponent } => {
                DistanceWeighting::InverseDistance { exponent }
            }
            PyDistanceWeighting::CompactSupport { exponent } => {
                DistanceWeighting::CompactSupport { exponent }
            }
            PyDistanceWeighting::Gaussian() => DistanceWeighting::Gaussian,
        }
    }
}

// ---------------------------------------------------------------------------
// ConstantPiecewise
// ---------------------------------------------------------------------------

#[pyclass(str)]
#[pyo3(name = "ConstantPiecewise")]
pub struct PyConstantPiecewise {
    op: Arc<mf::TransferOperator>,
    src_mesh: Py<PyUMesh>,
    def_val: f64,
}

impl Display for PyConstantPiecewise {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self.op)
    }
}

#[pymethods]
impl PyConstantPiecewise {
    #[new]
    #[pyo3(signature = (src_mesh, tgt_mesh, def_val=0.0))]
    fn new(src_mesh: &Bound<'_, PyUMesh>, tgt_mesh: &Bound<'_, PyUMesh>, def_val: f64) -> Self {
        let transfer = mf::TransferOperator::new(
            &into_view(&src_mesh.borrow()),
            &into_view(&tgt_mesh.borrow()),
            mf::TransferMethod::ConstantPiecewise {
                point_location: mf::PointLocation::Centroid,
            },
        );
        PyConstantPiecewise {
            op: Arc::new(transfer),
            src_mesh: src_mesh.clone().unbind(),
            def_val,
        }
    }

    /// Saves the prepared operator to a SciPy-compatible ``.npz`` file.
    #[pyo3(signature = (path, compressed=true))]
    fn save(&self, path: &str, compressed: bool) -> PyResult<()> {
        save_transfer(&self.op, path, compressed, self.def_val)
    }

    #[pyo3(signature = (src_mesh, field_name, tgt_mesh, tgt_field_name=None, def_val=0.0, extensive=false))]
    fn apply_update(
        &self,
        src_mesh: &PyUMesh,
        field_name: &str,
        tgt_mesh: &mut PyUMesh,
        tgt_field_name: Option<&str>,
        def_val: f64,
        extensive: bool,
    ) -> PyResult<()> {
        transfer_apply_update(
            src_mesh,
            field_name,
            tgt_mesh,
            tgt_field_name,
            &self.op,
            def_val,
            extensive,
        )
    }

    #[pyo3(signature = (expr, extensive=false))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyAny>,
        extensive: bool,
    ) -> PyResult<PyField> {
        transfer_expr(py, &self.src_mesh, &self.op, self.def_val, extensive, expr)
    }

    #[pyo3(signature = (expr, extensive=false))]
    fn eval<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyAny>,
        extensive: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        transfer_eval(py, &self.src_mesh, &self.op, self.def_val, extensive, expr)
    }
}

// ---------------------------------------------------------------------------
// MovingLeastSquares
// ---------------------------------------------------------------------------

#[pyclass(str)]
#[pyo3(name = "MovingLeastSquares")]
pub struct PyMovingLeastSquares {
    op: Arc<mf::TransferOperator>,
    src_mesh: Py<PyUMesh>,
    def_val: f64,
}

impl Display for PyMovingLeastSquares {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self.op)
    }
}

#[pymethods]
impl PyMovingLeastSquares {
    #[new]
    #[pyo3(signature = (src_mesh, tgt_mesh, k=10, weighting=PyDistanceWeighting::Constant(), def_val=0.0, src_support=None, tgt_support=None))]
    fn new(
        src_mesh: &Bound<'_, PyUMesh>,
        tgt_mesh: &Bound<'_, PyUMesh>,
        k: usize,
        weighting: PyDistanceWeighting,
        def_val: f64,
        src_support: Option<&str>,
        tgt_support: Option<&str>,
    ) -> PyResult<Self> {
        let src_s = parse_support(src_support, &src_mesh.borrow().inner)?;
        let tgt_s = parse_support(tgt_support, &tgt_mesh.borrow().inner)?;
        let transfer = mf::TransferOperator::new_with_support(
            &into_view(&src_mesh.borrow()),
            &into_view(&tgt_mesh.borrow()),
            mf::TransferMethod::MovingLeastSquares {
                k,
                weighting: weighting.into(),
            },
            src_s,
            tgt_s,
        );
        Ok(PyMovingLeastSquares {
            op: Arc::new(transfer),
            src_mesh: src_mesh.clone().unbind(),
            def_val,
        })
    }

    /// Saves the prepared operator to a SciPy-compatible ``.npz`` file.
    #[pyo3(signature = (path, compressed=true))]
    fn save(&self, path: &str, compressed: bool) -> PyResult<()> {
        save_transfer(&self.op, path, compressed, self.def_val)
    }

    #[pyo3(signature = (src_mesh, field_name, tgt_mesh, tgt_field_name=None, def_val=0.0, extensive=false))]
    fn apply_update(
        &self,
        src_mesh: &PyUMesh,
        field_name: &str,
        tgt_mesh: &mut PyUMesh,
        tgt_field_name: Option<&str>,
        def_val: f64,
        extensive: bool,
    ) -> PyResult<()> {
        transfer_apply_update(
            src_mesh,
            field_name,
            tgt_mesh,
            tgt_field_name,
            &self.op,
            def_val,
            extensive,
        )
    }

    #[pyo3(signature = (expr, extensive=false))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyAny>,
        extensive: bool,
    ) -> PyResult<PyField> {
        transfer_expr(py, &self.src_mesh, &self.op, self.def_val, extensive, expr)
    }

    #[pyo3(signature = (expr, extensive=false))]
    fn eval<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyAny>,
        extensive: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        transfer_eval(py, &self.src_mesh, &self.op, self.def_val, extensive, expr)
    }
}

// ---------------------------------------------------------------------------
// ConservativeP0
// ---------------------------------------------------------------------------

/// Quadratic cells are rejected by ConservativeP0: its overlap is computed on straight
/// polygons built from the raw connectivity, where mid-side nodes would become spurious
/// vertices and produce silently wrong weights.
fn has_quadratic_cells(view: &mf::UMeshView<'_>) -> bool {
    use mefikit::mesh::ElementType;
    view.blocks().any(|(et, _)| {
        matches!(
            *et,
            ElementType::TRI6
                | ElementType::TRI7
                | ElementType::QUAD8
                | ElementType::QUAD9
                | ElementType::QPOLY
                | ElementType::TET10
                | ElementType::HEX21
                | ElementType::WEDGE15
        )
    })
}

/// Measure-weighted conservative transfer between source and target cells.
///
/// The source cells may have the same topological dimension as the target cells (2D→2D or
/// 3D→3D) or a higher one: 3D volume→2D surface/1D line/0D point, 2D surface→1D line/0D point,
/// 1D line→0D point. The weight of a source/target pair is the measure of their intersection in
/// the target dimension (area for a surface target, length for a line target, counting measure
/// for points). Cross-dimensional (downcast) transfers accept first-order cells only; quadratic
/// cells are best effort in mefikit and are rejected.
///
/// Intensive fields (default) are normalized by the target cell measure; extensive fields keep
/// the raw measure-weighted sum. Uncovered target cells keep `def_val`.
///
/// A point target is assigned to a single source cell; when it lies exactly on a conforming
/// interface the cell with the lowest global source index wins.
#[pyclass(str)]
#[pyo3(name = "ConservativeP0")]
pub struct PyConservativeP0 {
    op: Arc<mf::TransferOperator>,
    src_mesh: Py<PyUMesh>,
    def_val: f64,
}

impl Display for PyConservativeP0 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self.op)
    }
}

#[pymethods]
impl PyConservativeP0 {
    #[new]
    #[pyo3(signature = (src_mesh, tgt_mesh, def_val=0.0))]
    fn new(
        src_mesh: &Bound<'_, PyUMesh>,
        tgt_mesh: &Bound<'_, PyUMesh>,
        def_val: f64,
    ) -> PyResult<Self> {
        let src = src_mesh.borrow();
        let tgt = tgt_mesh.borrow();
        let src_view = src.inner.view();
        let tgt_view = tgt.inner.view();
        if has_quadratic_cells(&src_view) || has_quadratic_cells(&tgt_view) {
            return Err(PyValueError::new_err(
                "ConservativeP0 does not support quadratic cells (TRI6, TRI7, QUAD8, QUAD9, \
                 QPOLY, TET10, HEX21, WEDGE15)",
            ));
        }
        let transfer =
            mf::TransferOperator::new(&src_view, &tgt_view, mf::TransferMethod::ConservativeP0);
        Ok(PyConservativeP0 {
            op: Arc::new(transfer),
            src_mesh: src_mesh.clone().unbind(),
            def_val,
        })
    }

    /// Saves the prepared operator to a SciPy-compatible ``.npz`` file.
    #[pyo3(signature = (path, compressed=true))]
    fn save(&self, path: &str, compressed: bool) -> PyResult<()> {
        save_transfer(&self.op, path, compressed, self.def_val)
    }

    /// Transfers a field defined on the source cells to the target cells, weighted by the
    /// measure of their intersection in the target dimension (area for a 2D target, length for
    /// a 1D target, counting measure for point targets). By default the transferred values are
    /// intensive (integral over the target cell divided by its measure); set `extensive=True`
    /// to keep the raw summed values.
    #[pyo3(signature = (src_mesh, field_name, tgt_mesh, tgt_field_name=None, def_val=0.0, extensive=false))]
    fn apply_update(
        &self,
        src_mesh: &PyUMesh,
        field_name: &str,
        tgt_mesh: &mut PyUMesh,
        tgt_field_name: Option<&str>,
        def_val: f64,
        extensive: bool,
    ) -> PyResult<()> {
        transfer_apply_update(
            src_mesh,
            field_name,
            tgt_mesh,
            tgt_field_name,
            &self.op,
            def_val,
            extensive,
        )
    }

    #[pyo3(signature = (expr, extensive=false))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyAny>,
        extensive: bool,
    ) -> PyResult<PyField> {
        transfer_expr(py, &self.src_mesh, &self.op, self.def_val, extensive, expr)
    }

    #[pyo3(signature = (expr, extensive=false))]
    fn eval<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyAny>,
        extensive: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        transfer_eval(py, &self.src_mesh, &self.op, self.def_val, extensive, expr)
    }

    /// Applies the operator to a flat source array in flattened source-block order.
    ///
    /// Internal entry point used by :class:`DistributedConservativeP0`; prefer
    /// :meth:`eval` or :meth:`apply_update` for regular use.
    #[pyo3(name = "_apply_values", signature = (values, extensive=false, def_val=0.0))]
    fn apply_values<'py>(
        &self,
        py: Python<'py>,
        values: np::PyReadonlyArrayDyn<'_, f64>,
        extensive: bool,
        def_val: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let result = self
            .op
            .apply_flat(&values.as_array(), field_nature(extensive), def_val);
        let dict = PyDict::new(py);
        for (et, arr) in result {
            dict.set_item(etype_to_str(et), np::PyArray::from_array(py, &arr))?;
        }
        Ok(dict)
    }
}

// ---------------------------------------------------------------------------
// InverseDistance
// ---------------------------------------------------------------------------

#[pyclass(str)]
#[pyo3(name = "InverseDistance")]
pub struct PyInverseDistance {
    op: Arc<mf::TransferOperator>,
    src_mesh: Py<PyUMesh>,
    def_val: f64,
}

impl Display for PyInverseDistance {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self.op)
    }
}

#[pymethods]
impl PyInverseDistance {
    #[new]
    #[pyo3(signature = (src_mesh, tgt_mesh, k=4, exponent=2.0, def_val=0.0, src_support=None, tgt_support=None))]
    fn new(
        src_mesh: &Bound<'_, PyUMesh>,
        tgt_mesh: &Bound<'_, PyUMesh>,
        k: usize,
        exponent: f64,
        def_val: f64,
        src_support: Option<&str>,
        tgt_support: Option<&str>,
    ) -> PyResult<Self> {
        let src_s = parse_support(src_support, &src_mesh.borrow().inner)?;
        let tgt_s = parse_support(tgt_support, &tgt_mesh.borrow().inner)?;
        let transfer = mf::TransferOperator::new_with_support(
            &into_view(&src_mesh.borrow()),
            &into_view(&tgt_mesh.borrow()),
            mf::TransferMethod::InverseDistance { k, exponent },
            src_s,
            tgt_s,
        );
        Ok(PyInverseDistance {
            op: Arc::new(transfer),
            src_mesh: src_mesh.clone().unbind(),
            def_val,
        })
    }

    /// Saves the prepared operator to a SciPy-compatible ``.npz`` file.
    #[pyo3(signature = (path, compressed=true))]
    fn save(&self, path: &str, compressed: bool) -> PyResult<()> {
        save_transfer(&self.op, path, compressed, self.def_val)
    }

    #[pyo3(signature = (src_mesh, field_name, tgt_mesh, tgt_field_name=None, def_val=0.0, extensive=false))]
    fn apply_update(
        &self,
        src_mesh: &PyUMesh,
        field_name: &str,
        tgt_mesh: &mut PyUMesh,
        tgt_field_name: Option<&str>,
        def_val: f64,
        extensive: bool,
    ) -> PyResult<()> {
        transfer_apply_update(
            src_mesh,
            field_name,
            tgt_mesh,
            tgt_field_name,
            &self.op,
            def_val,
            extensive,
        )
    }

    #[pyo3(signature = (expr, extensive=false))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyAny>,
        extensive: bool,
    ) -> PyResult<PyField> {
        transfer_expr(py, &self.src_mesh, &self.op, self.def_val, extensive, expr)
    }

    #[pyo3(signature = (expr, extensive=false))]
    fn eval<'py>(
        &self,
        py: Python<'py>,
        expr: &Bound<'py, PyAny>,
        extensive: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        transfer_eval(py, &self.src_mesh, &self.op, self.def_val, extensive, expr)
    }
}

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

/// Loads an operator saved with ``op.save(path)``.
///
/// The source mesh is required to rebuild the Python wrapper and to validate the saved
/// element-block counts. The target mesh is optional; when given, its blocks are validated too.
/// The returned object is an instance of the operator class matching the saved method.
#[pyfunction]
#[pyo3(signature = (path, src_mesh, tgt_mesh=None))]
pub fn load<'py>(
    py: Python<'py>,
    path: &str,
    src_mesh: &Bound<'py, PyUMesh>,
    tgt_mesh: Option<&Bound<'py, PyUMesh>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (operator, default_value) =
        mf::TransferOperator::load(Path::new(path)).map_err(map_transfer_err)?;

    {
        let src_guard = src_mesh.borrow();
        let tgt_guard = tgt_mesh.map(|mesh| mesh.borrow());
        let src_view = into_view(&src_guard);
        let tgt_view = tgt_guard.as_ref().map(|guard| into_view(guard));
        operator
            .validate(&src_view, tgt_view.as_ref())
            .map_err(map_transfer_err)?;
    }

    let def_val = default_value.unwrap_or(0.0);
    let operator = Arc::new(operator);
    let py_src_mesh = src_mesh.clone().unbind();

    let object = match operator.method() {
        mf::TransferMethod::ConstantPiecewise { .. } => Py::new(
            py,
            PyConstantPiecewise {
                op: operator,
                src_mesh: py_src_mesh,
                def_val,
            },
        )?
        .into_bound(py)
        .into_any(),
        mf::TransferMethod::ConservativeP0 => Py::new(
            py,
            PyConservativeP0 {
                op: operator,
                src_mesh: py_src_mesh,
                def_val,
            },
        )?
        .into_bound(py)
        .into_any(),
        mf::TransferMethod::InverseDistance { .. } => Py::new(
            py,
            PyInverseDistance {
                op: operator,
                src_mesh: py_src_mesh,
                def_val,
            },
        )?
        .into_bound(py)
        .into_any(),
        mf::TransferMethod::MovingLeastSquares { .. } => Py::new(
            py,
            PyMovingLeastSquares {
                op: operator,
                src_mesh: py_src_mesh,
                def_val,
            },
        )?
        .into_bound(py)
        .into_any(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported saved transfer method: {other:?}"
            )));
        }
    };
    Ok(object)
}

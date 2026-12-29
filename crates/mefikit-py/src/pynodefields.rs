use numpy as np;
use numpy::ndarray as nd;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyDictMethods, PyIterator, PyList, PyTuple};

use crate::pyfield::PyField;
use crate::pyfields::{ReduceOp, reduce_blocks, reduce_to_py};
use crate::pyumesh::PyUMesh;
use mefikit::mesh::NodeFieldView;
use mefikit::prelude as mf;
use mefikit::tools::fieldexpr::MeshNodeEvalUpdatable;

/// Reference to a named node field.
///
/// The reference resolves the field on demand; use [`Self::numpy`] to obtain
/// the values in support order.
#[pyclass]
#[pyo3(name = "NodeFieldRef")]
pub struct PyNodeFieldRef {
    pub(crate) mesh: Py<PyUMesh>,
    pub(crate) name: String,
}

impl PyNodeFieldRef {
    fn with_field<R>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(NodeFieldView<'_>) -> PyResult<R>,
    ) -> PyResult<R> {
        let mesh = self.mesh.bind(py);
        let guard = mesh.borrow();
        let field = guard.inner.node_field(&self.name).ok_or_else(|| {
            PyKeyError::new_err(format!("no node field named '{}' available", self.name))
        })?;
        f(field)
    }
}

#[pymethods]
impl PyNodeFieldRef {
    #[getter]
    pub fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.with_field(py, |field| {
            let components: Vec<usize> = if field.values.ndim() <= 1 {
                vec![1]
            } else {
                field.values.shape()[1..].to_vec()
            };
            PyTuple::new(py, components)
        })
    }

    /// Node ids carrying the field values, in support order.
    #[getter]
    pub fn node_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, np::PyArray1<usize>>> {
        self.with_field(py, |field| Ok(np::PyArray1::from_array(py, &field.ids)))
    }

    pub fn dimension(&self) -> u8 {
        0
    }

    pub fn len(&self) -> PyResult<usize> {
        self.__len__()
    }

    pub fn __len__(&self) -> PyResult<usize> {
        Python::attach(|py| self.with_field(py, |field| Ok(field.ids.len())))
    }

    /// Returns the field values in node-support order.
    pub fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, np::PyArrayDyn<f64>>> {
        self.with_field(py, |field| {
            Ok(np::PyArrayDyn::from_owned_array(
                py,
                field.values.to_owned(),
            ))
        })
    }

    /// Scatters support-order values onto the full coordinate table.
    #[pyo3(signature = (n_nodes, default=f64::NAN))]
    pub fn to_full_coords_support<'py>(
        &self,
        py: Python<'py>,
        n_nodes: usize,
        default: f64,
    ) -> PyResult<Bound<'py, np::PyArrayDyn<f64>>> {
        self.with_field(py, |field| {
            let values = field
                .to_full_coords_support(n_nodes, default)
                .map_err(PyValueError::new_err)?;
            Ok(np::PyArrayDyn::from_owned_array(py, values))
        })
    }

    pub fn min(&self) -> PyResult<Py<PyAny>> {
        self.reduce_pub(ReduceOp::Min, 0)
    }

    pub fn max(&self) -> PyResult<Py<PyAny>> {
        self.reduce_pub(ReduceOp::Max, 0)
    }

    pub fn sum(&self) -> PyResult<Py<PyAny>> {
        self.reduce_pub(ReduceOp::Sum, 0)
    }

    pub fn mean(&self) -> PyResult<Py<PyAny>> {
        self.reduce_pub(ReduceOp::Mean, 0)
    }

    #[pyo3(signature = (ddof=0))]
    pub fn var(&self, ddof: usize) -> PyResult<Py<PyAny>> {
        self.reduce_pub(ReduceOp::Var, ddof)
    }

    #[pyo3(signature = (ddof=0))]
    pub fn std(&self, ddof: usize) -> PyResult<Py<PyAny>> {
        self.reduce_pub(ReduceOp::Std, ddof)
    }

    pub fn __repr__(&self) -> String {
        format!("NodeFieldRef({:?})", self.name)
    }
}

impl PyNodeFieldRef {
    fn reduce_pub(&self, op: ReduceOp, ddof: usize) -> PyResult<Py<PyAny>> {
        Python::attach(|py| {
            self.with_field(py, |field| {
                let reduced = reduce_blocks(&[field.values], op, ddof)?;
                Ok(reduce_to_py(py, reduced))
            })
        })
    }
}

#[pyclass]
#[pyo3(name = "NodeFieldsMapping")]
pub struct PyNodeFieldsMapping {
    pub(crate) mesh: Py<PyUMesh>,
}

impl PyNodeFieldsMapping {
    fn with_inner<R>(&self, f: impl FnOnce(&mf::UMesh) -> R) -> R {
        Python::attach(|py| f(&self.mesh.bind(py).borrow().inner))
    }

    fn make_ref(&self, py: Python<'_>, name: String) -> PyNodeFieldRef {
        PyNodeFieldRef {
            mesh: self.mesh.clone_ref(py),
            name,
        }
    }

    fn copy_field(&self, name: &str, source: &str) -> PyResult<()> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            let values = guard
                .inner
                .node_field(source)
                .map(|field| field.values.to_owned().into_shared())
                .ok_or_else(|| {
                    PyValueError::new_err(format!("no node field named '{source}' available"))
                })?;
            guard
                .inner
                .try_set_node_field(name, values)
                .map_err(PyValueError::new_err)
        })
    }

    fn set_scalar(&self, name: &str, value: f64) -> PyResult<()> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            let values = nd::Array1::from_elem(guard.inner.node_support_len(), value)
                .into_dyn()
                .into_shared();
            guard
                .inner
                .try_set_node_field(name, values)
                .map_err(PyValueError::new_err)
        })
    }
}

#[pymethods]
impl PyNodeFieldsMapping {
    /// Node field names, sorted.
    pub fn keys(&self) -> Vec<String> {
        self.with_inner(|m| m.node_field_names())
    }

    /// Node field references, in [`Self::keys`] order.
    pub fn values(&self, py: Python<'_>) -> Vec<PyNodeFieldRef> {
        self.keys()
            .into_iter()
            .map(|name| self.make_ref(py, name))
            .collect()
    }

    /// Node field references as `(name, ref)` pairs.
    pub fn items(&self, py: Python<'_>) -> Vec<(String, PyNodeFieldRef)> {
        self.keys()
            .into_iter()
            .map(|name| {
                let field = self.make_ref(py, name.clone());
                (name, field)
            })
            .collect()
    }

    /// A ``{name: array}`` dict of every node field.
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for name in self.keys() {
            let arr = Python::attach(|py| {
                let mesh = self.mesh.bind(py);
                let guard = mesh.borrow();
                guard
                    .inner
                    .node_field(&name)
                    .map(|field| field.values.to_owned())
            });
            if let Some(values) = arr {
                dict.set_item(name, np::PyArrayDyn::from_owned_array(py, values))?;
            }
        }
        Ok(dict)
    }

    pub fn __len__(&self) -> usize {
        self.keys().len()
    }

    /// Whether a node field called ``name`` exists.
    pub fn __contains__(&self, name: &str) -> bool {
        self.with_inner(|m| m.node_field_names().contains(&name.to_string()))
    }

    pub fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Bound<'_, PyIterator>> {
        let list = PyList::new(slf.py(), slf.keys())?;
        list.as_any().try_iter()
    }

    /// Returns a reference to node field ``name``.
    pub fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<PyNodeFieldRef> {
        let exists = self.__contains__(name);
        if !exists {
            return Err(PyKeyError::new_err(name.to_string()));
        }
        Ok(self.make_ref(py, name.to_string()))
    }

    /// Sets node field ``name`` from an array-like or a field expression.
    pub fn __setitem__(
        &self,
        py: Python<'_>,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if let Ok(field) = value.extract::<PyField>() {
            return Python::attach(|py| {
                let mesh = self.mesh.bind(py);
                let mut guard = mesh.borrow_mut();
                guard
                    .inner
                    .eval_update_node_field(name, field.into())
                    .map_err(PyValueError::new_err)?;
                Ok(())
            });
        }
        if let Ok(source) = value.extract::<PyRef<'_, PyNodeFieldRef>>() {
            if source.mesh.bind(py).as_ptr() == self.mesh.bind(py).as_ptr() {
                return self.copy_field(name, &source.name);
            }
            let source_mesh = source.mesh.bind(py);
            let source_guard = source_mesh.borrow();
            let target_mesh = self.mesh.bind(py);
            let mut target_guard = target_mesh.borrow_mut();
            return target_guard
                .inner
                .try_copy_node_field_from(name, &source_guard.inner, &source.name)
                .map_err(PyValueError::new_err);
        }
        if let Ok(source) = value.extract::<String>() {
            return self.copy_field(name, &source);
        }
        if let Ok(scalar) = value.extract::<f64>() {
            return self.set_scalar(name, scalar);
        }
        let array = if let Ok(readonly) = value.extract::<np::PyReadonlyArray<'_, f64, nd::IxDyn>>()
        {
            readonly.as_array().to_owned()
        } else {
            let numpy = py.import("numpy")?;
            let converted = numpy
                .getattr("asarray")?
                .call1((value, numpy.getattr("float64")?))?;
            converted
                .extract::<np::PyReadonlyArray<'_, f64, nd::IxDyn>>()
                .map_err(|_| PyTypeError::new_err("expected an array-like of floats"))?
                .as_array()
                .to_owned()
        };
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            guard
                .inner
                .try_set_node_field(name, array.into_shared())
                .map_err(PyValueError::new_err)
        })
    }

    /// Removes node field ``name``.
    pub fn __delitem__(&self, name: &str) -> PyResult<()> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            if guard.inner.remove_node_field(name).is_none() {
                return Err(PyKeyError::new_err(name.to_string()));
            }
            Ok(())
        })
    }

    /// Renames a node field in place.
    pub fn rename(&self, old_name: &str, new_name: &str) -> PyResult<()> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            guard
                .inner
                .try_rename_node_field(old_name, new_name)
                .map_err(PyValueError::new_err)
        })
    }
}

use numpy as np;
use numpy::ndarray as nd;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyDictMethods, PyIterator, PyList};

use crate::pyumesh::PyUMesh;
use mefikit::prelude as mf;

#[pyclass]
#[pyo3(name = "NodeFieldsMapping")]
pub struct PyNodeFieldsMapping {
    pub(crate) mesh: Py<PyUMesh>,
}

impl PyNodeFieldsMapping {
    fn with_inner<R>(&self, f: impl FnOnce(&mf::UMesh) -> R) -> R {
        Python::attach(|py| f(&self.mesh.bind(py).borrow().inner))
    }
}

#[pymethods]
impl PyNodeFieldsMapping {
    /// Node field names, sorted.
    pub fn keys(&self) -> Vec<String> {
        self.with_inner(|m| m.node_field_names())
    }

    /// Node field arrays, in [`Self::keys`] order.
    pub fn values<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, np::PyArrayDyn<f64>>>> {
        let names = self.keys();
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            let arr = Python::attach(|py| {
                let mesh = self.mesh.bind(py);
                let guard = mesh.borrow();
                guard.inner.node_field(&name).map(|nf| nf.values.to_owned())
            });
            if let Some(v) = arr {
                out.push(np::PyArrayDyn::from_owned_array(py, v));
            }
        }
        Ok(out)
    }

    /// A ``{name: array}`` dict of every node field.
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for name in self.keys() {
            let arr = Python::attach(|py| {
                let mesh = self.mesh.bind(py);
                let guard = mesh.borrow();
                guard.inner.node_field(&name).map(|nf| nf.values.to_owned())
            });
            if let Some(v) = arr {
                dict.set_item(name, np::PyArrayDyn::from_owned_array(py, v))?;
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

    /// Returns the values of node field ``name``.
    pub fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<Bound<'py, np::PyArrayDyn<f64>>> {
        let exists = self.__contains__(name);
        if !exists {
            return Err(PyKeyError::new_err(name.to_string()));
        }
        let arr = Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let guard = mesh.borrow();
            guard.inner.node_field(name).map(|nf| nf.values.to_owned())
        })
        .ok_or_else(|| PyKeyError::new_err(name.to_string()))?;
        Ok(np::PyArrayDyn::from_owned_array(py, arr))
    }

    /// Sets node field ``name`` from an array-like of used-node values.
    pub fn __setitem__(
        &self,
        py: Python<'_>,
        name: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let array = if let Ok(readonly) = value.extract::<np::PyReadonlyArray<'_, f64, nd::IxDyn>>()
        {
            readonly.as_array().to_owned()
        } else {
            let numpy = py.import("numpy")?;
            let converted = numpy.getattr("asarray")?.call1((value,))?;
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
                .set_node_field(name, array.into_shared())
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
            let inner = &mut guard.inner;
            if inner.node_field(old_name).is_none() {
                return Err(PyKeyError::new_err(old_name.to_string()));
            }
            if inner.node_field(new_name).is_some() {
                return Err(PyValueError::new_err(format!(
                    "node field '{new_name}' already exists"
                )));
            }
            if new_name.is_empty() {
                return Err(PyValueError::new_err("a node field name may not be empty."));
            }
            let values = inner.remove_node_field(old_name).unwrap();
            inner
                .set_node_field(new_name, values)
                .map_err(PyValueError::new_err)?;
            Ok(())
        })
    }
}

use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyIterator, PyList};

use mefikit::mesh::Dimension;
use mefikit::prelude as mf;
use mefikit::tools::fieldexpr::MeshEvaluable;
use mefikit::tools::timeseries::{
    Extrapolation, FieldKey, InitStepSpec, InterpolationMethod, StepLookupError,
    TimeSeriesPlacement, TimeStep, find_step_index, nearest_step, validate_time_change,
    validate_time_grid,
};

use super::pyfield::PyField;
use super::pyfields::{
    FieldValue, PyFieldRef, assign_field_at_time, extract_field_value, field_arc_from_broadcast,
    field_arc_from_per_block, validate_field_expr_time,
};
use super::pyumesh::PyUMesh;

#[pyclass]
#[pyo3(name = "TimeSeriesMapping")]
pub struct PyTimeSeriesMapping {
    pub(crate) mesh: Py<PyUMesh>,
}

impl PyTimeSeriesMapping {
    fn with_inner<R>(&self, f: impl FnOnce(&mf::UMesh) -> R) -> R {
        Python::attach(|py| f(&self.mesh.bind(py).borrow().inner))
    }

    fn sorted_bases(&self) -> Vec<String> {
        self.with_inner(|m| m.time_series_bases().into_iter().map(|(b, _)| b).collect())
    }

    fn make_series(&self, base: String) -> PyTimeSeries {
        Python::attach(|py| PyTimeSeries {
            mesh: self.mesh.clone_ref(py),
            base,
        })
    }
}

impl PyTimeSeries {
    fn place(
        &self,
        value: &Bound<'_, PyAny>,
        time: f64,
        placement: TimeSeriesPlacement,
        step: Option<u64>,
        dim: Option<usize>,
        substep: Option<u64>,
    ) -> PyResult<PyFieldRef> {
        let dim = dim
            .map(|d| Dimension::try_from(d).map_err(PyValueError::new_err))
            .transpose()?;
        let value = extract_field_value(value)?;
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            let inner = &mut guard.inner;
            let (dim, key) = inner
                .plan_time_series_step(&self.base, dim, time, placement, step, substep)
                .map_err(PyValueError::new_err)?;
            let name = key.name();
            assign_field_at_time(inner, &name, value, Some(dim), Some(time))?;
            Ok(self.make_ref(py, name))
        })
    }

    fn pop_at(&self, py: Python<'_>, index: i64) -> PyResult<Py<PyAny>> {
        let mesh = self.mesh.bind(py);
        let (dim, step) = {
            let guard = mesh.borrow();
            let (dim, steps) = guard
                .inner
                .resolve_time_series(&self.base, None)
                .ok_or_else(|| {
                    PyKeyError::new_err(format!("no time series named '{}'", self.base))
                })?;
            if steps.is_empty() {
                return Err(PyIndexError::new_err(format!(
                    "time series '{}' is empty",
                    self.base
                )));
            }
            let len = steps.len() as i64;
            let normalized = if index < 0 { len + index } else { index };
            if normalized < 0 || normalized >= len {
                return Err(PyIndexError::new_err("time series index out of range"));
            }
            (dim, steps[normalized as usize].clone())
        };
        let field_ref = self.make_ref(py, step.name.clone());
        let values = field_ref.values(py)?;
        let mut guard = mesh.borrow_mut();
        guard
            .inner
            .remove_field(&step.name, Some(dim))
            .ok_or_else(|| PyKeyError::new_err(step.name))?;
        Ok(values.into_any().unbind())
    }

    fn locate_step(&self, steps: &[TimeStep], step: u64, substep: Option<u64>) -> PyResult<usize> {
        find_step_index(steps, step, substep).map_err(|err| match err {
            StepLookupError::NotFound => PyKeyError::new_err(match substep {
                Some(sub) => format!(
                    "no step {step} with substep {sub} in time series '{}'",
                    self.base
                ),
                None => format!("no step {step} in time series '{}'", self.base),
            }),
            StepLookupError::Ambiguous => PyValueError::new_err(format!(
                "step {step} is ambiguous in time series '{}': specify substep",
                self.base
            )),
        })
    }
}

#[pymethods]
impl PyTimeSeriesMapping {
    pub fn keys(&self) -> Vec<String> {
        self.sorted_bases()
    }

    pub fn values(&self) -> Vec<PyTimeSeries> {
        self.sorted_bases()
            .into_iter()
            .map(|base| self.make_series(base))
            .collect()
    }

    pub fn items(&self) -> Vec<(String, PyTimeSeries)> {
        self.sorted_bases()
            .into_iter()
            .map(|base| {
                let series = self.make_series(base.clone());
                (base, series)
            })
            .collect()
    }

    pub fn __len__(&self) -> usize {
        self.sorted_bases().len()
    }

    pub fn __contains__(&self, base: &str) -> bool {
        self.with_inner(|m| m.resolve_time_series(base, None).is_some())
    }

    pub fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Bound<'_, PyIterator>> {
        let list = PyList::new(slf.py(), slf.keys())?;
        list.as_any().try_iter()
    }

    /// Returns a handle on the series, creating it on first use: it materializes
    /// once the first step is added.
    pub fn __getitem__(&self, base: &str) -> PyTimeSeries {
        self.make_series(base.to_owned())
    }

    pub fn __repr__(&self) -> String {
        format!("TimeSeriesMapping({:?})", self.sorted_bases())
    }
}

#[pyclass]
#[pyo3(name = "TimeSeries")]
pub struct PyTimeSeries {
    pub(crate) mesh: Py<PyUMesh>,
    pub(crate) base: String,
}

impl PyTimeSeries {
    fn steps_of(&self, inner: &mf::UMesh) -> Vec<TimeStep> {
        inner
            .resolve_time_series(&self.base, None)
            .map(|(_, steps)| steps)
            .unwrap_or_default()
    }

    fn make_ref(&self, py: Python<'_>, name: String) -> PyFieldRef {
        PyFieldRef {
            mesh: self.mesh.clone_ref(py),
            name,
        }
    }

    fn with_inner_steps<R>(&self, f: impl FnOnce(&[TimeStep]) -> R) -> R {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let steps = self.steps_of(inner);
            f(&steps)
        })
    }
}

#[pymethods]
impl PyTimeSeries {
    #[getter]
    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn dim(&self) -> PyResult<u8> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let dim = inner
                .resolve_time_series(&self.base, None)
                .map(|(dim, _)| dim)
                .ok_or_else(|| {
                    PyKeyError::new_err(format!("no time series named '{}'", self.base))
                })?;
            Ok(u8::from(dim))
        })
    }

    pub fn steps(&self) -> Vec<u64> {
        self.with_inner_steps(|steps| steps.iter().map(|s| s.step).collect())
    }

    pub fn times(&self) -> Vec<f64> {
        self.with_inner_steps(|steps| steps.iter().map(|s| s.time).collect())
    }

    pub fn substeps(&self) -> Vec<Option<u64>> {
        self.with_inner_steps(|steps| steps.iter().map(|s| s.substep).collect())
    }

    #[pyo3(signature = (step, substep=None))]
    pub fn at(&self, step: u64, substep: Option<u64>) -> PyResult<PyFieldRef> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let steps = self.steps_of(inner);
            let index = self.locate_step(&steps, step, substep)?;
            Ok(self.make_ref(py, steps[index].name.clone()))
        })
    }

    #[pyo3(signature = (step, substep=None))]
    pub fn index(&self, step: u64, substep: Option<u64>) -> PyResult<usize> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let steps = self.steps_of(inner);
            self.locate_step(&steps, step, substep)
        })
    }

    pub fn at_time(&self, time: f64) -> PyResult<PyFieldRef> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let steps = self.steps_of(inner);
            let ts = steps.iter().find(|s| s.time == time).ok_or_else(|| {
                PyKeyError::new_err(format!(
                    "no step of time series '{}' has time {time}",
                    self.base
                ))
            })?;
            Ok(self.make_ref(py, ts.name.clone()))
        })
    }

    pub fn nearest(&self, time: f64) -> PyResult<PyFieldRef> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let steps = self.steps_of(inner);
            let ts = nearest_step(&steps, time).map_err(|err| {
                if err == "time series has no steps" {
                    PyKeyError::new_err(format!("no step in time series '{}'", self.base))
                } else {
                    PyValueError::new_err(err)
                }
            })?;
            Ok(self.make_ref(py, ts.name.clone()))
        })
    }

    pub fn latest(&self) -> PyResult<PyFieldRef> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let steps = self.steps_of(inner);
            let ts = steps.last().ok_or_else(|| {
                PyKeyError::new_err(format!("no step in time series '{}'", self.base))
            })?;
            Ok(self.make_ref(py, ts.name.clone()))
        })
    }

    #[pyo3(signature = (value, time, dim=None, step=None, substep=None))]
    pub fn add(
        &self,
        value: &Bound<'_, PyAny>,
        time: f64,
        dim: Option<usize>,
        step: Option<u64>,
        substep: Option<u64>,
    ) -> PyResult<PyFieldRef> {
        self.place(value, time, TimeSeriesPlacement::Append, step, dim, substep)
    }

    #[pyo3(signature = (value, time, dim=None, step=None, substep=None))]
    pub fn append(
        &self,
        value: &Bound<'_, PyAny>,
        time: f64,
        dim: Option<usize>,
        step: Option<u64>,
        substep: Option<u64>,
    ) -> PyResult<PyFieldRef> {
        self.place(value, time, TimeSeriesPlacement::Append, step, dim, substep)
    }

    #[pyo3(signature = (value, time, dim=None, step=None, substep=None))]
    pub fn prepend(
        &self,
        value: &Bound<'_, PyAny>,
        time: f64,
        dim: Option<usize>,
        step: Option<u64>,
        substep: Option<u64>,
    ) -> PyResult<PyFieldRef> {
        self.place(
            value,
            time,
            TimeSeriesPlacement::Prepend,
            step,
            dim,
            substep,
        )
    }

    #[pyo3(signature = (time, value, step=None, dim=None, substep=None))]
    pub fn insert(
        &self,
        time: f64,
        value: &Bound<'_, PyAny>,
        step: Option<u64>,
        dim: Option<usize>,
        substep: Option<u64>,
    ) -> PyResult<PyFieldRef> {
        self.place(value, time, TimeSeriesPlacement::Insert, step, dim, substep)
    }

    #[pyo3(signature = (step, time, substep=None))]
    pub fn set_time(&self, step: u64, time: f64, substep: Option<u64>) -> PyResult<()> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            let inner = &mut guard.inner;
            let (dim, steps) = inner.resolve_time_series(&self.base, None).ok_or_else(|| {
                PyKeyError::new_err(format!("no time series named '{}'", self.base))
            })?;
            let index = self.locate_step(&steps, step, substep)?;
            validate_time_change(&steps, index, time).map_err(PyValueError::new_err)?;
            let old = &steps[index];
            let new_name = FieldKey::new(self.base.as_str(), step, time)
                .with_substep(old.substep)
                .name();
            if new_name != old.name {
                if inner.field(&new_name, Some(dim)).is_some() {
                    return Err(PyValueError::new_err(format!(
                        "a field named '{new_name}' already exists"
                    )));
                }
                let field = inner
                    .remove_field(&old.name, Some(dim))
                    .ok_or_else(|| PyKeyError::new_err(old.name.clone()))?;
                inner.update_field(&new_name, field);
            }
            Ok(())
        })
    }

    #[pyo3(signature = (step, substep=None))]
    pub fn remove(&self, step: u64, substep: Option<u64>) -> PyResult<()> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            let inner = &mut guard.inner;
            let (dim, steps) = inner.resolve_time_series(&self.base, None).ok_or_else(|| {
                PyKeyError::new_err(format!("no time series named '{}'", self.base))
            })?;
            let index = self.locate_step(&steps, step, substep)?;
            let name = steps[index].name.clone();
            inner
                .remove_field(&name, Some(dim))
                .ok_or_else(|| PyKeyError::new_err(name))?;
            Ok(())
        })
    }

    pub fn rename(mut slf: PyRefMut<'_, Self>, new_base: &str) -> PyResult<()> {
        if new_base.is_empty() {
            return Err(PyValueError::new_err(
                "time series base name must not be empty",
            ));
        }
        Python::attach(|py| {
            let mesh = slf.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            let inner = &mut guard.inner;
            let (dim, steps) = inner.resolve_time_series(&slf.base, None).ok_or_else(|| {
                PyKeyError::new_err(format!("no time series named '{}'", slf.base))
            })?;
            if inner.resolve_time_series(new_base, None).is_some() {
                return Err(PyValueError::new_err(format!(
                    "a time series named '{new_base}' already exists"
                )));
            }
            let targets: Vec<(String, String)> = steps
                .iter()
                .map(|s| {
                    (
                        s.name.clone(),
                        FieldKey::new(new_base, s.step, s.time)
                            .with_substep(s.substep)
                            .name(),
                    )
                })
                .collect();
            for (_, new_name) in &targets {
                if inner.field(new_name, Some(dim)).is_some() {
                    return Err(PyValueError::new_err(format!(
                        "a field named '{new_name}' already exists"
                    )));
                }
            }
            for (old_name, new_name) in targets {
                let field = inner
                    .remove_field(&old_name, Some(dim))
                    .ok_or_else(|| PyKeyError::new_err(old_name))?;
                inner.update_field(&new_name, field);
            }
            Ok(())
        })?;
        slf.base = new_base.to_owned();
        Ok(())
    }

    #[pyo3(signature = (name, start=None, end=None))]
    pub fn slice(
        &self,
        py: Python<'_>,
        name: &str,
        start: Option<f64>,
        end: Option<f64>,
    ) -> PyResult<PyTimeSeries> {
        {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            guard
                .inner
                .slice_time_series(&self.base, name, start, end)
                .map_err(PyValueError::new_err)?;
        }
        Ok(PyTimeSeries {
            mesh: self.mesh.clone_ref(py),
            base: name.to_owned(),
        })
    }

    #[pyo3(signature = (index=-1))]
    pub fn pop(&self, py: Python<'_>, index: i64) -> PyResult<Py<PyAny>> {
        self.pop_at(py, index)
    }

    pub fn pop_front(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.pop_at(py, 0)
    }

    pub fn pop_back(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.pop_at(py, -1)
    }

    #[pyo3(signature = (time, *, method="linear", extrapolate="error"))]
    pub fn interpolate(&self, time: f64, method: &str, extrapolate: &str) -> PyResult<PyField> {
        let method = InterpolationMethod::parse(method).map_err(PyValueError::new_err)?;
        let extrapolate = Extrapolation::parse(extrapolate).map_err(PyValueError::new_err)?;
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let expr = inner
                .time_series_interpolate_expr(&self.base, time, method, extrapolate)
                .map_err(PyValueError::new_err)?;
            Ok(PyField { inner: expr })
        })
    }

    #[pyo3(signature = (start=None, end=None))]
    pub fn integral(&self, start: Option<f64>, end: Option<f64>) -> PyResult<PyField> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let expr = inner
                .time_series_integral_expr(&self.base, start, end)
                .map_err(PyValueError::new_err)?;
            Ok(PyField { inner: expr })
        })
    }

    #[pyo3(signature = (start=None, end=None))]
    pub fn mean(&self, start: Option<f64>, end: Option<f64>) -> PyResult<PyField> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let expr = inner
                .time_series_mean_expr(&self.base, start, end)
                .map_err(PyValueError::new_err)?;
            Ok(PyField { inner: expr })
        })
    }

    #[pyo3(signature = (times, value, *, steps=None, start_step=0, dim=None))]
    pub fn init(
        &self,
        times: Vec<f64>,
        value: &Bound<'_, PyAny>,
        steps: Option<Vec<u64>>,
        start_step: u64,
        dim: Option<usize>,
    ) -> PyResult<()> {
        let dim = dim
            .map(|d| Dimension::try_from(d).map_err(PyValueError::new_err))
            .transpose()?;
        let value = extract_field_value(value)?;
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            let inner = &mut guard.inner;
            validate_time_grid(&times).map_err(PyValueError::new_err)?;
            let resolved_dim = inner
                .time_series_dim(&self.base, dim)
                .map_err(PyValueError::new_err)?;
            let values: Vec<mf::FieldArcD> = match value {
                FieldValue::Expr(expr) => {
                    validate_field_expr_time(inner, &expr, Some(resolved_dim))?;
                    let mut values = Vec::with_capacity(times.len());
                    for &time in &times {
                        values.push(
                            inner
                                .eval_field_at(Some(resolved_dim), (*expr).clone(), Some(time))
                                .map_err(PyValueError::new_err)?
                                .into_shared(),
                        );
                    }
                    values
                }
                FieldValue::Broadcast(arr) => {
                    let field = field_arc_from_broadcast(inner, &arr, Some(resolved_dim))?;
                    vec![field; times.len()]
                }
                FieldValue::PerBlock(map) => {
                    let field = field_arc_from_per_block(inner, map, Some(resolved_dim))?;
                    vec![field; times.len()]
                }
            };
            inner
                .replace_time_series(
                    &self.base,
                    Some(resolved_dim),
                    &times,
                    InitStepSpec {
                        steps: steps.as_deref(),
                        start_step,
                        substep: None,
                    },
                    values,
                )
                .map_err(PyValueError::new_err)?;
            Ok(())
        })
    }

    pub fn items(&self) -> Vec<(u64, f64, PyFieldRef)> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            self.steps_of(inner)
                .into_iter()
                .map(|s| (s.step, s.time, self.make_ref(py, s.name)))
                .collect()
        })
    }

    pub fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Bound<'_, PyIterator>> {
        let list = PyList::empty(slf.py());
        for (_, _, field) in slf.items() {
            list.append(field)?;
        }
        list.as_any().try_iter()
    }

    pub fn __len__(&self) -> usize {
        self.with_inner_steps(|steps| steps.len())
    }

    pub fn __contains__(&self, step: u64) -> bool {
        self.with_inner_steps(|steps| steps.iter().any(|s| s.step == step))
    }

    pub fn __getitem__(&self, index: i64) -> PyResult<PyFieldRef> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let steps = self.steps_of(inner);
            if steps.is_empty() {
                return Err(PyIndexError::new_err("time series index out of range"));
            }
            let len = steps.len() as i64;
            let normalized = if index < 0 { len + index } else { index };
            if normalized < 0 || normalized >= len {
                return Err(PyIndexError::new_err("time series index out of range"));
            }
            Ok(self.make_ref(py, steps[normalized as usize].name.clone()))
        })
    }

    pub fn __delitem__(&self, index: i64) -> PyResult<()> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let mut guard = mesh.borrow_mut();
            let inner = &mut guard.inner;
            let (dim, steps) = inner.resolve_time_series(&self.base, None).ok_or_else(|| {
                PyKeyError::new_err(format!("no time series named '{}'", self.base))
            })?;
            if steps.is_empty() {
                return Err(PyIndexError::new_err("time series index out of range"));
            }
            let len = steps.len() as i64;
            let normalized = if index < 0 { len + index } else { index };
            if normalized < 0 || normalized >= len {
                return Err(PyIndexError::new_err("time series index out of range"));
            }
            let name = steps[normalized as usize].name.clone();
            inner
                .remove_field(&name, Some(dim))
                .ok_or_else(|| PyKeyError::new_err(name))?;
            Ok(())
        })
    }

    pub fn __repr__(&self) -> PyResult<String> {
        Python::attach(|py| {
            let mesh = self.mesh.bind(py);
            let inner = &mesh.borrow().inner;
            let steps = self.steps_of(inner);
            if steps.is_empty() {
                return Ok(format!("TimeSeries('{}')", self.base));
            }
            let dim = inner
                .resolve_time_series(&self.base, None)
                .map(|(dim, _)| u8::from(dim))
                .unwrap_or(0);
            let pairs: Vec<String> = steps
                .iter()
                .map(|s| format!("{}:{}", s.step, s.time))
                .collect();
            Ok(format!(
                "TimeSeries('{}', dim={}) {{{}}}",
                self.base,
                dim,
                pairs.join(", ")
            ))
        })
    }
}

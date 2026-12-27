use std::collections::BTreeMap;

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyAny, PyBool, PyBytes, PyDict, PyEllipsis, PyIterator, PyList, PySlice, PySliceMethods,
    PyString, PyTuple,
};

use mefikit::io::{
    CgnsBcLocation, CgnsGroupTarget, CgnsReadOptions, CgnsWriteOptions, FieldInfo, FieldSupport,
    FileStructure, MeshFile, MeshInfo, MissingStepFill, ReadOptions, StepInfo, TimelinePolicy,
    VtkhdfGroupTarget, VtkhdfReadOptions, VtkhdfWriteOptions, WriteMode, WriteOptions, WriteReport,
    write_named_meshes_with_options,
};
use mefikit::mesh::UMesh;
use mefikit::prelude as mf;

use super::pyumesh::PyUMesh;

fn map_io_err(err: mf::MefikitIOError) -> PyErr {
    match err {
        mf::MefikitIOError::Io(err) => pyo3::exceptions::PyOSError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

// ── metadata classes ─────────────────────────────────────────────────────────

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "StepInfo")]
#[derive(Clone)]
pub struct PyStepInfo {
    #[pyo3(get)]
    pub index: usize,
    #[pyo3(get)]
    pub time: f64,
    #[pyo3(get)]
    pub substep: Option<u64>,
}

#[pymethods]
impl PyStepInfo {
    fn __repr__(&self) -> String {
        format!(
            "StepInfo(index={}, time={}, substep={:?})",
            self.index, self.time, self.substep
        )
    }
}

impl From<StepInfo> for PyStepInfo {
    fn from(info: StepInfo) -> Self {
        Self {
            index: info.index,
            time: info.time,
            substep: info.substep,
        }
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "MeshInfo")]
#[derive(Clone)]
pub struct PyMeshInfo {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub space_dimension: usize,
    #[pyo3(get)]
    pub num_nodes: usize,
    #[pyo3(get)]
    pub num_cells: usize,
    #[pyo3(get)]
    pub element_types: BTreeMap<String, usize>,
    #[pyo3(get)]
    pub unsupported_element_types: Vec<String>,
    #[pyo3(get)]
    pub groups: Vec<String>,
}

#[pymethods]
impl PyMeshInfo {
    fn __repr__(&self) -> String {
        format!(
            "MeshInfo(name={:?}, space_dimension={}, num_nodes={}, num_cells={}, \
             element_types={:?}, unsupported_element_types={:?}, groups={:?})",
            self.name,
            self.space_dimension,
            self.num_nodes,
            self.num_cells,
            self.element_types,
            self.unsupported_element_types,
            self.groups
        )
    }
}

impl From<MeshInfo> for PyMeshInfo {
    fn from(info: MeshInfo) -> Self {
        Self {
            name: info.name,
            space_dimension: info.space_dimension,
            num_nodes: info.num_nodes,
            num_cells: info.num_cells,
            element_types: info.element_types,
            unsupported_element_types: info.unsupported_element_types,
            groups: info.groups,
        }
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "FieldInfo")]
#[derive(Clone)]
pub struct PyFieldInfo {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub mesh_name: String,
    #[pyo3(get)]
    pub support: String,
    #[pyo3(get)]
    pub dimension: Option<usize>,
    #[pyo3(get)]
    pub components: usize,
    #[pyo3(get)]
    pub is_series: bool,
    #[pyo3(get)]
    pub steps: Vec<PyStepInfo>,
}

#[pymethods]
impl PyFieldInfo {
    fn __repr__(&self) -> String {
        format!(
            "FieldInfo(name={:?}, mesh_name={:?}, support={:?}, dimension={:?}, components={}, is_series={}, steps={})",
            self.name,
            self.mesh_name,
            self.support,
            self.dimension,
            self.components,
            self.is_series,
            self.steps.len()
        )
    }
}

impl From<FieldInfo> for PyFieldInfo {
    fn from(info: FieldInfo) -> Self {
        let (support, dimension) = match info.support {
            FieldSupport::Cells(dim) => ("cells".to_string(), Some(usize::from(u8::from(dim)))),
            FieldSupport::Nodes => ("nodes".to_string(), None),
        };
        Self {
            name: info.name,
            mesh_name: info.mesh_name,
            support,
            dimension,
            components: info.components,
            is_series: info.is_series,
            steps: info.steps.into_iter().map(PyStepInfo::from).collect(),
        }
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "FileStructure")]
#[derive(Clone)]
pub struct PyFileStructure {
    pub inner: FileStructure,
}

#[pymethods]
impl PyFileStructure {
    #[getter]
    fn meshes(&self) -> BTreeMap<String, PyMeshInfo> {
        self.inner
            .meshes
            .iter()
            .map(|(name, info)| (name.clone(), PyMeshInfo::from(info.clone())))
            .collect()
    }

    #[getter]
    fn fields(&self) -> BTreeMap<String, PyFieldInfo> {
        self.inner
            .fields
            .iter()
            .map(|(name, info)| (name.clone(), PyFieldInfo::from(info.clone())))
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.meshes.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "FileStructure(meshes={:?}, fields={:?})",
            self.inner.meshes.keys().collect::<Vec<_>>(),
            self.inner.fields.keys().collect::<Vec<_>>()
        )
    }
}

// ── options classes ──────────────────────────────────────────────────────────

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "TimelinePolicy")]
#[derive(Clone)]
pub struct PyTimelinePolicy {
    pub inner: TimelinePolicy,
}

#[pymethods]
impl PyTimelinePolicy {
    #[staticmethod]
    fn auto() -> Self {
        Self {
            inner: TimelinePolicy::AutoUnion,
        }
    }

    #[staticmethod]
    fn require_common() -> Self {
        Self {
            inner: TimelinePolicy::RequireCommon,
        }
    }

    #[staticmethod]
    fn from_field(name: &str) -> Self {
        Self {
            inner: TimelinePolicy::FromField(name.to_string()),
        }
    }

    #[staticmethod]
    fn explicit(points: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut out = Vec::new();
        for item in points.try_iter()? {
            let item = item?;
            let tuple = item.cast::<PyTuple>()?;
            if tuple.len() != 2 && tuple.len() != 3 {
                return Err(PyValueError::new_err(
                    "explicit timeline entries must be (step, time) or (step, time, substep)",
                ));
            }
            let step: u64 = tuple.get_item(0)?.extract()?;
            let time: f64 = tuple.get_item(1)?.extract()?;
            let substep: Option<u64> = if tuple.len() == 3 {
                tuple.get_item(2)?.extract()?
            } else {
                None
            };
            out.push(mefikit::io::TimePoint::new(step, time).with_substep(substep));
        }
        Ok(Self {
            inner: TimelinePolicy::Explicit(out),
        })
    }
}

fn parse_timeline(value: Option<&Bound<'_, PyAny>>) -> PyResult<TimelinePolicy> {
    let Some(value) = value else {
        return Ok(TimelinePolicy::AutoUnion);
    };
    if value.is_none() {
        return Ok(TimelinePolicy::AutoUnion);
    }
    if let Ok(policy) = value.extract::<PyRef<'_, PyTimelinePolicy>>() {
        return Ok(policy.inner.clone());
    }
    if let Ok(text) = value.extract::<String>() {
        return match text.to_ascii_lowercase().as_str() {
            "auto" | "union" => Ok(TimelinePolicy::AutoUnion),
            "common" | "require_common" => Ok(TimelinePolicy::RequireCommon),
            other => Err(PyValueError::new_err(format!(
                "unknown timeline policy {other:?}"
            ))),
        };
    }
    Err(PyTypeError::new_err(
        "timeline must be a TimelinePolicy, a string or None",
    ))
}

fn parse_missing_steps(value: Option<&Bound<'_, PyAny>>) -> PyResult<MissingStepFill> {
    let Some(value) = value else {
        return Ok(MissingStepFill::Auto);
    };
    if value.is_none() {
        return Ok(MissingStepFill::Auto);
    }
    if let Ok(s) = value.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(MissingStepFill::Auto),
            "nan" => Ok(MissingStepFill::NaN),
            "previous" | "hold" => Ok(MissingStepFill::Previous),
            "drop" | "drop_field" => Ok(MissingStepFill::DropField),
            other => Err(PyValueError::new_err(format!(
                "unknown missing-steps policy {other:?}"
            ))),
        };
    }
    if let Ok(v) = value.extract::<f64>() {
        return Ok(MissingStepFill::Constant(v));
    }
    Err(PyTypeError::new_err(
        "missing_steps must be a string, a float or None",
    ))
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "CgnsBoundaryCondition")]
#[derive(Clone)]
pub struct PyCgnsBoundaryCondition {
    #[pyo3(get)]
    pub bc_type: String,
    #[pyo3(get)]
    pub location: String,
    #[pyo3(get)]
    pub family: Option<String>,
}

#[pymethods]
impl PyCgnsBoundaryCondition {
    #[new]
    #[pyo3(signature = (bc_type, location="face", family=None))]
    fn new(bc_type: &str, location: &str, family: Option<String>) -> PyResult<Self> {
        let location = location.to_ascii_lowercase();
        if location != "face" && location != "vertex" {
            return Err(PyValueError::new_err(
                "BC location must be 'face' or 'vertex'",
            ));
        }
        Ok(Self {
            bc_type: bc_type.to_string(),
            location,
            family,
        })
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "CgnsSubRegion")]
#[derive(Clone)]
pub struct PyCgnsSubRegion;

#[pymethods]
impl PyCgnsSubRegion {
    #[new]
    fn new() -> Self {
        Self
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "CgnsFamily")]
#[derive(Clone)]
pub struct PyCgnsFamily {
    #[pyo3(get)]
    pub bc_type: Option<String>,
}

#[pymethods]
impl PyCgnsFamily {
    #[new]
    #[pyo3(signature = (bc_type=None))]
    fn new(bc_type: Option<String>) -> Self {
        Self { bc_type }
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "CgnsFieldTarget")]
#[derive(Clone)]
pub struct PyCgnsFieldTarget {
    #[pyo3(get)]
    pub name: Option<String>,
}

#[pymethods]
impl PyCgnsFieldTarget {
    #[new]
    #[pyo3(signature = (name=None))]
    fn new(name: Option<String>) -> Self {
        Self { name }
    }
}

fn parse_cgns_group_target(value: &Bound<'_, PyAny>) -> PyResult<CgnsGroupTarget> {
    if value.is_none() {
        return Ok(CgnsGroupTarget::Skip);
    }
    if let Ok(s) = value.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "skip" => Ok(CgnsGroupTarget::Skip),
            "subregion" | "sub_region" => Ok(CgnsGroupTarget::SubRegion),
            "family" => Ok(CgnsGroupTarget::Family { bc_type: None }),
            other => Err(PyValueError::new_err(format!(
                "unknown CGNS group target {other:?}"
            ))),
        };
    }
    if let Ok(obj) = value.extract::<PyRef<'_, PyCgnsBoundaryCondition>>() {
        let location = if obj.location == "vertex" {
            CgnsBcLocation::Vertex
        } else {
            CgnsBcLocation::FaceCenter
        };
        return Ok(CgnsGroupTarget::BoundaryCondition {
            bc_type: obj.bc_type.clone(),
            location,
            family: obj.family.clone(),
        });
    }
    if value.extract::<PyRef<'_, PyCgnsSubRegion>>().is_ok() {
        return Ok(CgnsGroupTarget::SubRegion);
    }
    if let Ok(obj) = value.extract::<PyRef<'_, PyCgnsFamily>>() {
        return Ok(CgnsGroupTarget::Family {
            bc_type: obj.bc_type.clone(),
        });
    }
    if let Ok(obj) = value.extract::<PyRef<'_, PyCgnsFieldTarget>>() {
        return Ok(CgnsGroupTarget::Field {
            name: obj.name.clone(),
        });
    }
    Err(PyTypeError::new_err(
        "unsupported CGNS group target; use 'skip', 'subregion', CgnsBoundaryCondition, \
         CgnsSubRegion, CgnsFamily or CgnsFieldTarget",
    ))
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "VtkhdfCellMask")]
#[derive(Clone)]
pub struct PyVtkhdfCellMask {
    #[pyo3(get)]
    pub name: Option<String>,
}

#[pymethods]
impl PyVtkhdfCellMask {
    #[new]
    #[pyo3(signature = (name=None))]
    fn new(name: Option<String>) -> Self {
        Self { name }
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "VtkhdfPointMask")]
#[derive(Clone)]
pub struct PyVtkhdfPointMask {
    #[pyo3(get)]
    pub name: Option<String>,
}

#[pymethods]
impl PyVtkhdfPointMask {
    #[new]
    #[pyo3(signature = (name=None))]
    fn new(name: Option<String>) -> Self {
        Self { name }
    }
}

fn parse_vtkhdf_group_target(value: &Bound<'_, PyAny>) -> PyResult<VtkhdfGroupTarget> {
    if value.is_none() {
        return Ok(VtkhdfGroupTarget::Skip);
    }
    if let Ok(s) = value.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "skip" => Ok(VtkhdfGroupTarget::Skip),
            "cell_mask" | "mask" => Ok(VtkhdfGroupTarget::CellMask { name: None }),
            "point_mask" => Ok(VtkhdfGroupTarget::PointMask { name: None }),
            other => Err(PyValueError::new_err(format!(
                "unknown VTKHDF group target {other:?}"
            ))),
        };
    }
    if let Ok(obj) = value.extract::<PyRef<'_, PyVtkhdfCellMask>>() {
        return Ok(VtkhdfGroupTarget::CellMask {
            name: obj.name.clone(),
        });
    }
    if let Ok(obj) = value.extract::<PyRef<'_, PyVtkhdfPointMask>>() {
        return Ok(VtkhdfGroupTarget::PointMask {
            name: obj.name.clone(),
        });
    }
    Err(PyTypeError::new_err(
        "unsupported VTKHDF group target; use 'skip', VtkhdfCellMask or VtkhdfPointMask",
    ))
}

fn parse_groups_map(
    groups: Option<&Bound<'_, PyAny>>,
    cgns: bool,
) -> PyResult<(
    BTreeMap<String, CgnsGroupTarget>,
    BTreeMap<String, VtkhdfGroupTarget>,
)> {
    let mut out_c = BTreeMap::new();
    let mut out_v = BTreeMap::new();
    let Some(groups) = groups else {
        return Ok((out_c, out_v));
    };
    if groups.is_none() {
        return Ok((out_c, out_v));
    }
    let dict = groups
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("groups must be a dict mapping names to targets"))?;
    for (k, v) in dict {
        let name: String = k.extract()?;
        if cgns {
            out_c.insert(name, parse_cgns_group_target(&v)?);
        } else {
            out_v.insert(name, parse_vtkhdf_group_target(&v)?);
        }
    }
    Ok((out_c, out_v))
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "CgnsReadOptions")]
#[derive(Clone)]
pub struct PyCgnsReadOptions {
    pub inner: CgnsReadOptions,
}

#[pymethods]
impl PyCgnsReadOptions {
    #[new]
    #[pyo3(signature = (bc_to_groups=false, subregions_to_groups=false, families_to_groups=false))]
    fn new(bc_to_groups: bool, subregions_to_groups: bool, families_to_groups: bool) -> Self {
        Self {
            inner: CgnsReadOptions {
                bc_to_groups,
                subregions_to_groups,
                families_to_groups,
            },
        }
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "CgnsWriteOptions")]
#[derive(Clone)]
pub struct PyCgnsWriteOptions {
    pub inner: CgnsWriteOptions,
}

#[pymethods]
impl PyCgnsWriteOptions {
    #[new]
    #[pyo3(signature = (
        groups=None,
        default_group=None,
        timeline=None,
        missing_steps=None,
        write_manifest=true
    ))]
    fn new(
        groups: Option<&Bound<'_, PyAny>>,
        default_group: Option<&Bound<'_, PyAny>>,
        timeline: Option<&Bound<'_, PyAny>>,
        missing_steps: Option<&Bound<'_, PyAny>>,
        write_manifest: bool,
    ) -> PyResult<Self> {
        let (groups, _) = parse_groups_map(groups, true)?;
        let default_group = match default_group {
            Some(v) => parse_cgns_group_target(v)?,
            None => CgnsGroupTarget::Skip,
        };
        Ok(Self {
            inner: CgnsWriteOptions {
                timeline: parse_timeline(timeline)?,
                missing_steps: parse_missing_steps(missing_steps)?,
                default_group,
                groups,
                write_manifest,
            },
        })
    }

    #[getter]
    fn write_manifest(&self) -> bool {
        self.inner.write_manifest
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "VtkhdfReadOptions")]
#[derive(Clone)]
pub struct PyVtkhdfReadOptions {
    pub inner: VtkhdfReadOptions,
}

#[pymethods]
impl PyVtkhdfReadOptions {
    #[new]
    #[pyo3(signature = (cell_mask_fields=None, cell_mask_prefix=None, point_mask_fields=None))]
    fn new(
        cell_mask_fields: Option<Vec<String>>,
        cell_mask_prefix: Option<String>,
        point_mask_fields: Option<Vec<String>>,
    ) -> Self {
        Self {
            inner: VtkhdfReadOptions {
                cell_mask_fields: cell_mask_fields.unwrap_or_default(),
                cell_mask_prefix,
                point_mask_fields: point_mask_fields.unwrap_or_default(),
            },
        }
    }
}

#[pyclass(frozen, module = "mefikit.mefipy", skip_from_py_object)]
#[pyo3(name = "VtkhdfWriteOptions")]
#[derive(Clone)]
pub struct PyVtkhdfWriteOptions {
    pub inner: VtkhdfWriteOptions,
}

#[pymethods]
impl PyVtkhdfWriteOptions {
    #[new]
    #[pyo3(signature = (
        groups=None,
        default_group=None,
        timeline=None,
        missing_steps=None,
        write_manifest=true
    ))]
    fn new(
        groups: Option<&Bound<'_, PyAny>>,
        default_group: Option<&Bound<'_, PyAny>>,
        timeline: Option<&Bound<'_, PyAny>>,
        missing_steps: Option<&Bound<'_, PyAny>>,
        write_manifest: bool,
    ) -> PyResult<Self> {
        let (_, groups) = parse_groups_map(groups, false)?;
        let default_group = match default_group {
            Some(v) => parse_vtkhdf_group_target(v)?,
            None => VtkhdfGroupTarget::Skip,
        };
        Ok(Self {
            inner: VtkhdfWriteOptions {
                timeline: parse_timeline(timeline)?,
                missing_steps: parse_missing_steps(missing_steps)?,
                default_group,
                groups,
                write_manifest,
            },
        })
    }

    #[getter]
    fn write_manifest(&self) -> bool {
        self.inner.write_manifest
    }
}

fn parse_read_options(options: Option<&Bound<'_, PyAny>>) -> PyResult<Option<ReadOptions>> {
    let Some(options) = options else {
        return Ok(None);
    };
    if options.is_none() {
        return Ok(None);
    }
    if let Ok(obj) = options.extract::<PyRef<'_, PyCgnsReadOptions>>() {
        return Ok(Some(ReadOptions::Cgns(obj.inner.clone())));
    }
    if let Ok(obj) = options.extract::<PyRef<'_, PyVtkhdfReadOptions>>() {
        return Ok(Some(ReadOptions::Vtkhdf(obj.inner.clone())));
    }
    Err(PyTypeError::new_err(
        "options must be None, CgnsReadOptions or VtkhdfReadOptions",
    ))
}

fn parse_write_options(options: Option<&Bound<'_, PyAny>>) -> PyResult<Option<WriteOptions>> {
    let Some(options) = options else {
        return Ok(None);
    };
    if options.is_none() {
        return Ok(None);
    }
    if let Ok(obj) = options.extract::<PyRef<'_, PyCgnsWriteOptions>>() {
        return Ok(Some(WriteOptions::Cgns(obj.inner.clone())));
    }
    if let Ok(obj) = options.extract::<PyRef<'_, PyVtkhdfWriteOptions>>() {
        return Ok(Some(WriteOptions::Vtkhdf(obj.inner.clone())));
    }
    Err(PyTypeError::new_err(
        "options must be None, CgnsWriteOptions or VtkhdfWriteOptions",
    ))
}

fn emit_warnings(py: Python<'_>, report: &WriteReport) -> PyResult<()> {
    if report.warnings.is_empty() {
        return Ok(());
    }
    let warnings = py.import("warnings")?;
    for msg in &report.warnings {
        warnings.call_method1("warn", (msg.as_str(),))?;
    }
    Ok(())
}

// ── MeshFile ─────────────────────────────────────────────────────────────────

#[pyclass(module = "mefikit.mefipy")]
#[pyo3(name = "MeshFile")]
pub struct PyMeshFile {
    pub meshes: BTreeMap<String, Py<PyUMesh>>,
}

impl PyMeshFile {
    fn from_inner(py: Python<'_>, inner: MeshFile) -> PyResult<Self> {
        let mut meshes = BTreeMap::new();
        for (name, mesh) in inner.meshes {
            meshes.insert(name, Py::new(py, PyUMesh::from(mesh))?);
        }
        Ok(Self { meshes })
    }

    fn get_mesh(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyUMesh>> {
        self.meshes
            .get(name)
            .map(|mesh| mesh.clone_ref(py))
            .ok_or_else(|| PyKeyError::new_err(name.to_string()))
    }
}

#[pymethods]
impl PyMeshFile {
    #[new]
    fn new() -> Self {
        Self {
            meshes: BTreeMap::new(),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (path, selection=None, options=None))]
    fn read(
        py: Python<'_>,
        path: &str,
        selection: Option<&Bound<'_, PyAny>>,
        options: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let read_opts = parse_read_options(options)?;
        let structure = match selection {
            Some(_) => Some(MeshFile::inspect(path, read_opts.as_ref()).map_err(map_io_err)?),
            None => None,
        };
        let parsed = match (selection, &structure) {
            (Some(value), Some(structure)) => parse_file_selection(value, structure)?,
            _ => None,
        };
        let inner =
            MeshFile::read(path, parsed.as_ref(), read_opts.as_ref()).map_err(map_io_err)?;
        Self::from_inner(py, inner)
    }

    #[staticmethod]
    #[pyo3(signature = (path, mesh, selection=None, options=None))]
    fn read_mesh(
        path: &str,
        mesh: &str,
        selection: Option<&Bound<'_, PyAny>>,
        options: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyUMesh> {
        let read_opts = parse_read_options(options)?;
        let structure = MeshFile::inspect(path, read_opts.as_ref()).map_err(map_io_err)?;
        if !structure.meshes.contains_key(mesh) {
            return Err(PyKeyError::new_err(format!(
                "file has no mesh named {mesh:?}"
            )));
        }
        let parsed = match selection {
            Some(value) => Some(parse_mesh_selection(value, mesh, &structure)?),
            None => None,
        };
        let mesh = MeshFile::read_mesh(path, mesh, parsed.as_ref(), read_opts.as_ref())
            .map_err(map_io_err)?;
        Ok(mesh.into())
    }

    #[staticmethod]
    #[pyo3(signature = (path, options=None))]
    fn inspect(path: &str, options: Option<&Bound<'_, PyAny>>) -> PyResult<PyFileStructure> {
        let read_opts = parse_read_options(options)?;
        let inner = MeshFile::inspect(path, read_opts.as_ref()).map_err(map_io_err)?;
        Ok(PyFileStructure { inner })
    }

    #[pyo3(signature = (path, mode="update", options=None))]
    fn write(
        &self,
        py: Python<'_>,
        path: &str,
        mode: &str,
        options: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let mode = parse_write_mode(mode)?;
        let write_opts = parse_write_options(options)?;
        let guards: Vec<_> = self
            .meshes
            .iter()
            .map(|(name, mesh)| (name.as_str(), mesh.bind(py).borrow()))
            .collect();
        let meshes: Vec<(&str, &UMesh)> = guards
            .iter()
            .map(|(name, mesh)| (*name, &mesh.inner))
            .collect();
        let report = write_named_meshes_with_options(path, mode, &meshes, write_opts.as_ref())
            .map_err(map_io_err)?;
        emit_warnings(py, &report)
    }

    pub fn keys(&self) -> Vec<String> {
        self.meshes.keys().cloned().collect()
    }

    pub fn values(&self) -> Vec<Py<PyUMesh>> {
        Python::attach(|py| {
            self.meshes
                .values()
                .map(|mesh| mesh.clone_ref(py))
                .collect()
        })
    }

    pub fn items(&self) -> Vec<(String, Py<PyUMesh>)> {
        Python::attach(|py| {
            self.meshes
                .iter()
                .map(|(name, mesh)| (name.clone(), mesh.clone_ref(py)))
                .collect()
        })
    }

    pub fn __len__(&self) -> usize {
        self.meshes.len()
    }

    pub fn __contains__(&self, name: &str) -> bool {
        self.meshes.contains_key(name)
    }

    pub fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Bound<'_, PyIterator>> {
        let list = PyList::new(slf.py(), slf.keys())?;
        list.as_any().try_iter()
    }

    pub fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyUMesh>> {
        self.get_mesh(py, name)
    }

    pub fn __setitem__(&mut self, name: &str, mesh: Py<PyUMesh>) {
        self.meshes.insert(name.to_string(), mesh);
    }

    pub fn __delitem__(&mut self, name: &str) -> PyResult<()> {
        if self.meshes.remove(name).is_none() {
            return Err(PyKeyError::new_err(name.to_string()));
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "MeshFile(meshes={:?})",
            self.meshes.keys().collect::<Vec<_>>()
        )
    }
}

fn parse_write_mode(mode: &str) -> PyResult<WriteMode> {
    match mode.to_ascii_lowercase().as_str() {
        "create" => Ok(WriteMode::Create),
        "overwrite" => Ok(WriteMode::Overwrite),
        "update" => Ok(WriteMode::Update),
        other => Err(PyValueError::new_err(format!(
            "unknown write mode {other:?}; expected 'create', 'overwrite' or 'update'"
        ))),
    }
}

fn parse_file_selection(
    selection: &Bound<'_, PyAny>,
    structure: &FileStructure,
) -> PyResult<Option<mefikit::io::FileSelection>> {
    if selection.is_none() || selection.is_instance_of::<PyEllipsis>() {
        return Ok(None);
    }
    let dict = selection
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("selection must be None or a dict mapping mesh names"))?;

    let mut meshes = BTreeMap::new();
    for (key, value) in dict {
        let mesh_name: String = key
            .extract()
            .map_err(|_| PyTypeError::new_err("mesh names in a selection must be strings"))?;
        if !structure.meshes.contains_key(&mesh_name) {
            return Err(PyKeyError::new_err(format!(
                "file has no mesh named {mesh_name:?}"
            )));
        }
        let mesh_selection = if value.is_none() || value.is_instance_of::<PyEllipsis>() {
            mf::MeshSelection::All
        } else if value.cast::<PyDict>().is_ok() {
            parse_field_selection(&value, &mesh_name, structure)?
        } else {
            return Err(PyTypeError::new_err(format!(
                "selection for mesh {mesh_name:?} must be None or a dict of fields"
            )));
        };
        meshes.insert(mesh_name, mesh_selection);
    }
    Ok(Some(mefikit::io::FileSelection { meshes }))
}

fn parse_mesh_selection(
    selection: &Bound<'_, PyAny>,
    mesh_name: &str,
    structure: &FileStructure,
) -> PyResult<mf::MeshSelection> {
    if selection.is_none() || selection.is_instance_of::<PyEllipsis>() {
        return Ok(mf::MeshSelection::All);
    }
    if !structure.meshes.contains_key(mesh_name) {
        return Err(PyKeyError::new_err(format!(
            "file has no mesh named {mesh_name:?}"
        )));
    }
    if selection.cast::<PyDict>().is_err() {
        return Err(PyTypeError::new_err(
            "mesh selection must be None or a dict mapping field names to steps",
        ));
    }
    parse_field_selection(selection, mesh_name, structure)
}

fn parse_field_selection(
    selection: &Bound<'_, PyAny>,
    mesh_name: &str,
    structure: &FileStructure,
) -> PyResult<mf::MeshSelection> {
    let dict = selection.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err("field selection must be a dict mapping field names to steps")
    })?;

    let mut fields = BTreeMap::new();
    for (key, value) in dict {
        let field_name: String = key
            .extract()
            .map_err(|_| PyTypeError::new_err("field names in a selection must be strings"))?;
        let info = structure.fields.get(&field_name).ok_or_else(|| {
            PyKeyError::new_err(format!("file has no field named {field_name:?}"))
        })?;
        if info.mesh_name != mesh_name {
            return Err(PyValueError::new_err(format!(
                "field {field_name:?} belongs to mesh {:?}, not {mesh_name:?}",
                info.mesh_name
            )));
        }
        if !info.is_series && value.cast::<PySlice>().is_ok() {
            return Err(PyValueError::new_err(format!(
                "field {field_name:?} is static and has no time steps"
            )));
        }
        fields.insert(field_name, parse_step_selection(&value, info.steps.len())?);
    }
    Ok(mf::MeshSelection::Fields(fields))
}

fn parse_step_selection(value: &Bound<'_, PyAny>, total: usize) -> PyResult<mf::StepSelection> {
    if value.is_none() || value.is_instance_of::<PyEllipsis>() {
        return Ok(mf::StepSelection::All);
    }
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "a step selection must be None, an integer, a slice or a sequence of integers",
        ));
    }
    if let Ok(index) = value.extract::<i64>() {
        return Ok(mf::StepSelection::Index(index));
    }
    if let Ok(slice) = value.cast::<PySlice>() {
        let indices = slice.indices(total as isize)?;
        let mut result = Vec::new();
        let mut index = indices.start;
        if indices.step > 0 {
            while index < indices.stop {
                result.push(index as i64);
                index += indices.step;
            }
        } else {
            while index > indices.stop {
                result.push(index as i64);
                index += indices.step;
            }
        }
        return Ok(mf::StepSelection::Indices(result));
    }
    if value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyBytes>()
        || value.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "a step selection must be None, an integer, a slice or a sequence of integers",
        ));
    }
    let mut indices = Vec::new();
    for item in value.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "a step selection must be None, an integer, a slice or a sequence of integers",
        )
    })? {
        let item = item?;
        if item.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err("step indices must be integers"));
        }
        indices.push(
            item.extract::<i64>()
                .map_err(|_| PyTypeError::new_err("step indices must be integers"))?,
        );
    }
    Ok(mf::StepSelection::Indices(indices))
}

//! Mesh-file and selection bindings.

use std::collections::BTreeMap;

use cxx::CxxVector;

use mefikit::io::{MissingStepFill, TimePoint};
use mefikit::prelude as mf;

use crate::error::boundary;
use crate::ffi::bridge::{
    CgnsBcLocation, CgnsGroupTargetKind, ElementTypeCount, FileFieldInfo, MeshInfo,
    MissingStepKind, OptionalDimension, StepInfo, SupportKind, VtkhdfGroupTargetKind, WriteMode,
};
use crate::ffi::{
    Error, FileSelection, FileStructure, MeshFile, MeshSelection, ReadOptions, UMesh, WriteOptions,
};

impl FileSelection {
    /// Selects every mesh, field and step.
    #[must_use]
    pub fn all() -> Box<Self> {
        Box::new(Self {
            all: true,
            selection: mf::FileSelection::default(),
        })
    }

    /// Selects nothing; geometry and fields must be added explicitly.
    #[must_use]
    pub fn none() -> Box<Self> {
        Box::new(Self {
            all: false,
            selection: mf::FileSelection::default(),
        })
    }

    /// Clears the selection.
    pub fn clear(&mut self) {
        self.all = false;
        self.selection.meshes.clear();
    }

    /// Selects every mesh, field and step.
    pub fn select_all(&mut self) {
        self.clear();
        self.all = true;
    }

    /// Selects a mesh with all its fields and steps.
    pub fn add_mesh_all(&mut self, mesh: &str) {
        self.all = false;
        self.selection
            .meshes
            .insert(mesh.to_owned(), mf::MeshSelection::All);
    }

    /// Selects a mesh geometry and groups, without any field.
    pub fn add_mesh_geometry(&mut self, mesh: &str) {
        self.all = false;
        self.selection
            .meshes
            .insert(mesh.to_owned(), mf::MeshSelection::Fields(BTreeMap::new()));
    }

    /// Selects one field of a mesh, with all its steps.
    pub fn add_field_all(&mut self, mesh: &str, field: &str) {
        self.fields_for(mesh)
            .insert(field.to_owned(), mf::StepSelection::All);
    }

    /// Selects one step of a field of a mesh.
    pub fn add_field_step(&mut self, mesh: &str, field: &str, index: i64) {
        self.fields_for(mesh)
            .insert(field.to_owned(), mf::StepSelection::Index(index));
    }

    /// Selects several steps of a field of a mesh.
    pub fn add_field_steps(&mut self, mesh: &str, field: &str, indices: &CxxVector<i64>) {
        self.fields_for(mesh).insert(
            field.to_owned(),
            mf::StepSelection::Indices(indices.as_slice().to_vec()),
        );
    }

    /// Core selection, or `None` when everything is selected.
    pub(crate) fn to_core(&self) -> Option<&mf::FileSelection> {
        (!self.all).then_some(&self.selection)
    }

    fn fields_for(&mut self, mesh: &str) -> &mut BTreeMap<String, mf::StepSelection> {
        self.all = false;
        let entry = self
            .selection
            .meshes
            .entry(mesh.to_owned())
            .or_insert_with(|| mf::MeshSelection::Fields(BTreeMap::new()));
        if matches!(entry, mf::MeshSelection::All) {
            *entry = mf::MeshSelection::Fields(BTreeMap::new());
        }
        match entry {
            mf::MeshSelection::Fields(fields) => fields,
            _ => unreachable!("the selection variant was just replaced with Fields"),
        }
    }
}

impl MeshSelection {
    /// Selects every field and step of the mesh.
    #[must_use]
    pub fn all() -> Box<Self> {
        Box::new(Self {
            all: true,
            selection: mf::MeshSelection::Fields(BTreeMap::new()),
        })
    }

    /// Selects only the mesh geometry and groups.
    #[must_use]
    pub fn none() -> Box<Self> {
        Box::new(Self {
            all: false,
            selection: mf::MeshSelection::Fields(BTreeMap::new()),
        })
    }

    /// Clears the selection, leaving geometry and groups only.
    pub fn clear(&mut self) {
        self.all = false;
        self.selection = mf::MeshSelection::Fields(BTreeMap::new());
    }

    /// Selects every field and step of the mesh.
    pub fn select_all(&mut self) {
        self.all = true;
        self.selection = mf::MeshSelection::Fields(BTreeMap::new());
    }

    /// Selects one field with all its steps.
    pub fn add_field_all(&mut self, field: &str) {
        self.fields_for()
            .insert(field.to_owned(), mf::StepSelection::All);
    }

    /// Selects one field step; negative indices count from the end.
    pub fn add_field_step(&mut self, field: &str, index: i64) {
        self.fields_for()
            .insert(field.to_owned(), mf::StepSelection::Index(index));
    }

    /// Selects several field steps; negative indices count from the end.
    pub fn add_field_steps(&mut self, field: &str, indices: &CxxVector<i64>) {
        self.fields_for().insert(
            field.to_owned(),
            mf::StepSelection::Indices(indices.as_slice().to_vec()),
        );
    }

    pub(crate) fn to_core(&self) -> Option<&mf::MeshSelection> {
        (!self.all).then_some(&self.selection)
    }

    fn fields_for(&mut self) -> &mut BTreeMap<String, mf::StepSelection> {
        self.all = false;
        let selection = &mut self.selection;
        if matches!(selection, mf::MeshSelection::All) {
            *selection = mf::MeshSelection::Fields(BTreeMap::new());
        }
        match selection {
            mf::MeshSelection::Fields(fields) => fields,
            _ => unreachable!("the selection variant was just replaced with Fields"),
        }
    }
}

impl ReadOptions {
    /// Creates CGNS read options.
    #[must_use]
    pub fn cgns_read(
        bc_to_groups: bool,
        subregions_to_groups: bool,
        families_to_groups: bool,
    ) -> Box<Self> {
        let mut inner = mf::CgnsReadOptions::default();
        inner.bc_to_groups = bc_to_groups;
        inner.subregions_to_groups = subregions_to_groups;
        inner.families_to_groups = families_to_groups;
        Box::new(Self {
            inner: mf::ReadOptions::Cgns(inner),
        })
    }

    /// Creates VTKHDF read options.
    #[must_use]
    pub fn vtkhdf_read() -> Box<Self> {
        Box::new(Self {
            inner: mf::ReadOptions::Vtkhdf(mf::VtkhdfReadOptions::default()),
        })
    }

    /// Adds one CellData mask field to convert for VTKHDF reads.
    pub fn add_cell_mask_field(&mut self, field: &str) -> Result<(), Error> {
        match &mut self.inner {
            mf::ReadOptions::Vtkhdf(options) => {
                options.cell_mask_fields.push(field.to_owned());
                Ok(())
            }
            _ => Err(Error::InvalidArgument(
                "cell mask fields require VTKHDF read options".to_string(),
            )),
        }
    }

    /// Sets the CellData mask prefix to convert for VTKHDF reads.
    pub fn set_cell_mask_prefix(&mut self, prefix: &str) -> Result<(), Error> {
        match &mut self.inner {
            mf::ReadOptions::Vtkhdf(options) => {
                options.cell_mask_prefix = (!prefix.is_empty()).then(|| prefix.to_owned());
                Ok(())
            }
            _ => Err(Error::InvalidArgument(
                "cell mask prefix requires VTKHDF read options".to_string(),
            )),
        }
    }
}

fn non_empty(value: &str) -> Option<String> {
    (!value.is_empty()).then(|| value.to_owned())
}

fn cgns_location(location: CgnsBcLocation) -> Result<mf::CgnsBcLocation, Error> {
    match location.repr {
        repr if repr == CgnsBcLocation::FaceCenter.repr => Ok(mf::CgnsBcLocation::FaceCenter),
        repr if repr == CgnsBcLocation::Vertex.repr => Ok(mf::CgnsBcLocation::Vertex),
        repr => Err(Error::InvalidArgument(format!(
            "unknown CgnsBcLocation discriminant {repr}"
        ))),
    }
}

fn cgns_target(
    kind: CgnsGroupTargetKind,
    bc_type: &str,
    location: CgnsBcLocation,
    family: &str,
    field_name: &str,
) -> Result<mf::CgnsGroupTarget, Error> {
    match kind.repr {
        repr if repr == CgnsGroupTargetKind::Skip.repr => Ok(mf::CgnsGroupTarget::Skip),
        repr if repr == CgnsGroupTargetKind::BoundaryCondition.repr => {
            Ok(mf::CgnsGroupTarget::BoundaryCondition {
                bc_type: bc_type.to_owned(),
                location: cgns_location(location)?,
                family: non_empty(family),
            })
        }
        repr if repr == CgnsGroupTargetKind::SubRegion.repr => Ok(mf::CgnsGroupTarget::SubRegion),
        repr if repr == CgnsGroupTargetKind::Field.repr => Ok(mf::CgnsGroupTarget::Field {
            name: non_empty(field_name),
        }),
        repr if repr == CgnsGroupTargetKind::Family.repr => Ok(mf::CgnsGroupTarget::Family {
            bc_type: non_empty(bc_type),
        }),
        repr => Err(Error::InvalidArgument(format!(
            "unknown CgnsGroupTargetKind discriminant {repr}"
        ))),
    }
}

fn vtkhdf_target(
    kind: VtkhdfGroupTargetKind,
    field_name: &str,
) -> Result<mf::VtkhdfGroupTarget, Error> {
    match kind.repr {
        repr if repr == VtkhdfGroupTargetKind::Skip.repr => Ok(mf::VtkhdfGroupTarget::Skip),
        repr if repr == VtkhdfGroupTargetKind::CellMask.repr => {
            Ok(mf::VtkhdfGroupTarget::CellMask {
                name: non_empty(field_name),
            })
        }
        repr => Err(Error::InvalidArgument(format!(
            "unknown VtkhdfGroupTargetKind discriminant {repr}"
        ))),
    }
}

impl WriteOptions {
    /// Creates CGNS write options.
    #[must_use]
    pub fn cgns_write(write_manifest: bool) -> Box<Self> {
        let mut inner = mf::CgnsWriteOptions::default();
        inner.write_manifest = write_manifest;
        Box::new(Self {
            inner: mf::WriteOptions::Cgns(inner),
        })
    }

    /// Creates VTKHDF write options.
    #[must_use]
    pub fn vtkhdf_write(write_manifest: bool) -> Box<Self> {
        let mut inner = mf::VtkhdfWriteOptions::default();
        inner.write_manifest = write_manifest;
        Box::new(Self {
            inner: mf::WriteOptions::Vtkhdf(inner),
        })
    }

    fn set_timeline_policy(&mut self, policy: mf::TimelinePolicy) -> Result<(), Error> {
        match &mut self.inner {
            mf::WriteOptions::Cgns(options) => options.timeline = policy,
            mf::WriteOptions::Vtkhdf(options) => options.timeline = policy,
            _ => {
                return Err(Error::InvalidArgument(
                    "timeline options require CGNS or VTKHDF write options".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Uses the automatic union timeline policy.
    pub fn set_timeline_auto(&mut self) -> Result<(), Error> {
        self.set_timeline_policy(mf::TimelinePolicy::AutoUnion)
    }

    /// Requires all time-series fields to share one step list.
    pub fn set_timeline_common(&mut self) -> Result<(), Error> {
        self.set_timeline_policy(mf::TimelinePolicy::RequireCommon)
    }

    /// Uses the steps of one field as the file timeline.
    pub fn set_timeline_from_field(&mut self, field: &str) -> Result<(), Error> {
        self.set_timeline_policy(mf::TimelinePolicy::FromField(field.to_owned()))
    }

    /// Uses an explicit timeline; substeps use `-1` for absent.
    pub fn set_timeline_explicit(
        &mut self,
        steps: &CxxVector<u64>,
        times: &CxxVector<f64>,
        substeps: &CxxVector<i64>,
    ) -> Result<(), Error> {
        let steps = steps.as_slice();
        let times = times.as_slice();
        let substeps = substeps.as_slice();
        if steps.len() != times.len() {
            return Err(Error::InvalidArgument(
                "explicit timeline steps and times must have the same length".to_string(),
            ));
        }
        if !substeps.is_empty() && substeps.len() != steps.len() {
            return Err(Error::InvalidArgument(
                "explicit timeline substeps must be empty or match the step count".to_string(),
            ));
        }
        let mut points = Vec::with_capacity(steps.len());
        for (index, (&step, &time)) in steps.iter().zip(times).enumerate() {
            let substep = if substeps.is_empty() {
                None
            } else {
                let raw = substeps[index];
                if raw < 0 {
                    None
                } else {
                    Some(u64::try_from(raw).map_err(|_| {
                        Error::InvalidArgument(format!("invalid explicit substep {raw}"))
                    })?)
                }
            };
            points.push(TimePoint::new(step, time).with_substep(substep));
        }
        self.set_timeline_policy(mf::TimelinePolicy::Explicit(points))
    }

    /// Sets the default CGNS group conversion.
    pub fn set_default_cgns_group(
        &mut self,
        kind: CgnsGroupTargetKind,
        bc_type: &str,
        location: CgnsBcLocation,
        family: &str,
        field_name: &str,
    ) -> Result<(), Error> {
        let target = cgns_target(kind, bc_type, location, family, field_name)?;
        match &mut self.inner {
            mf::WriteOptions::Cgns(options) => options.default_group = target,
            _ => {
                return Err(Error::InvalidArgument(
                    "CGNS group targets require CGNS write options".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Sets one named CGNS group conversion.
    pub fn set_cgns_group(
        &mut self,
        name: &str,
        kind: CgnsGroupTargetKind,
        bc_type: &str,
        location: CgnsBcLocation,
        family: &str,
        field_name: &str,
    ) -> Result<(), Error> {
        let target = cgns_target(kind, bc_type, location, family, field_name)?;
        match &mut self.inner {
            mf::WriteOptions::Cgns(options) => {
                options.groups.insert(name.to_owned(), target);
            }
            _ => {
                return Err(Error::InvalidArgument(
                    "CGNS group targets require CGNS write options".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Sets the default VTKHDF group conversion.
    pub fn set_default_vtkhdf_group(
        &mut self,
        kind: VtkhdfGroupTargetKind,
        field_name: &str,
    ) -> Result<(), Error> {
        let target = vtkhdf_target(kind, field_name)?;
        match &mut self.inner {
            mf::WriteOptions::Vtkhdf(options) => options.default_group = target,
            _ => {
                return Err(Error::InvalidArgument(
                    "VTKHDF group targets require VTKHDF write options".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Sets one named VTKHDF group conversion.
    pub fn set_vtkhdf_group(
        &mut self,
        name: &str,
        kind: VtkhdfGroupTargetKind,
        field_name: &str,
    ) -> Result<(), Error> {
        let target = vtkhdf_target(kind, field_name)?;
        match &mut self.inner {
            mf::WriteOptions::Vtkhdf(options) => {
                options.groups.insert(name.to_owned(), target);
            }
            _ => {
                return Err(Error::InvalidArgument(
                    "VTKHDF group targets require VTKHDF write options".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Sets the VTKHDF missing-step fill policy.
    pub fn set_missing_steps(&mut self, kind: MissingStepKind, value: f64) -> Result<(), Error> {
        let fill = match kind.repr {
            repr if repr == MissingStepKind::Auto.repr => MissingStepFill::Auto,
            repr if repr == MissingStepKind::Nan.repr => MissingStepFill::NaN,
            repr if repr == MissingStepKind::Previous.repr => MissingStepFill::Previous,
            repr if repr == MissingStepKind::Constant.repr => {
                if !value.is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "missing_steps constant {value} is not finite"
                    )));
                }
                MissingStepFill::Constant(value)
            }
            repr if repr == MissingStepKind::DropField.repr => MissingStepFill::DropField,
            repr => {
                return Err(Error::InvalidArgument(format!(
                    "unknown MissingStepKind discriminant {repr}"
                )));
            }
        };
        match &mut self.inner {
            mf::WriteOptions::Vtkhdf(options) => options.missing_steps = fill,
            _ => {
                return Err(Error::InvalidArgument(
                    "missing steps require VTKHDF write options".to_string(),
                ));
            }
        }
        Ok(())
    }
}

impl MeshFile {
    /// Reads every selected mesh from a mesh file.
    pub fn read(path: &str, selection: &FileSelection) -> Result<Box<Self>, Error> {
        Self::read_with_optional_options(path, selection, None)
    }

    /// Reads every selected mesh with format-specific options.
    pub fn read_with_options(
        path: &str,
        selection: &FileSelection,
        options: &ReadOptions,
    ) -> Result<Box<Self>, Error> {
        Self::read_with_optional_options(path, selection, Some(&options.inner))
    }

    fn read_with_optional_options(
        path: &str,
        selection: &FileSelection,
        options: Option<&mf::ReadOptions>,
    ) -> Result<Box<Self>, Error> {
        boundary(|| {
            let file = mf::MeshFile::read(path, selection.to_core(), options)?;
            let meshes = file
                .meshes
                .into_iter()
                .map(|(name, mesh)| (name, UMesh::from_core(mesh)))
                .collect();
            Ok(Box::new(Self { meshes }))
        })
    }

    /// Reads one named mesh with a per-mesh selection.
    pub fn read_mesh(
        path: &str,
        mesh_name: &str,
        selection: &MeshSelection,
    ) -> Result<Box<UMesh>, Error> {
        Self::read_mesh_with_optional_options(path, mesh_name, selection, None)
    }

    /// Reads one named mesh with format-specific options.
    pub fn read_mesh_with_options(
        path: &str,
        mesh_name: &str,
        selection: &MeshSelection,
        options: &ReadOptions,
    ) -> Result<Box<UMesh>, Error> {
        Self::read_mesh_with_optional_options(path, mesh_name, selection, Some(&options.inner))
    }

    fn read_mesh_with_optional_options(
        path: &str,
        mesh_name: &str,
        selection: &MeshSelection,
        options: Option<&mf::ReadOptions>,
    ) -> Result<Box<UMesh>, Error> {
        boundary(|| {
            let mesh = mf::MeshFile::read_mesh(path, mesh_name, selection.to_core(), options)?;
            Ok(Box::new(UMesh::from_core(mesh)))
        })
    }

    /// Writes one named mesh to a mesh file.
    pub fn write_mesh(
        path: &str,
        mesh_name: &str,
        mode: WriteMode,
        mesh: &UMesh,
    ) -> Result<(), Error> {
        boundary(|| {
            mefikit::io::write_named_meshes(path, mode.to_core()?, &[(mesh_name, &mesh.mesh)])?;
            Ok(())
        })
    }

    /// Writes one named mesh with format options, returning write warnings.
    pub fn write_mesh_with_options(
        path: &str,
        mesh_name: &str,
        mode: WriteMode,
        mesh: &UMesh,
        options: &WriteOptions,
    ) -> Result<Vec<String>, Error> {
        boundary(|| {
            let report = mefikit::io::write_named_meshes_with_options(
                path,
                mode.to_core()?,
                &[(mesh_name, &mesh.mesh)],
                Some(&options.inner),
            )?;
            Ok(report.warnings)
        })
    }

    /// Reads file metadata without loading mesh or field arrays.
    pub fn inspect(path: &str) -> Result<Box<FileStructure>, Error> {
        boundary(|| {
            let structure = mf::MeshFile::inspect(path, None)?;
            Ok(Box::new(FileStructure { structure }))
        })
    }

    /// Reads file metadata with format-specific options.
    pub fn inspect_with_options(
        path: &str,
        options: &ReadOptions,
    ) -> Result<Box<FileStructure>, Error> {
        boundary(|| {
            let structure = mf::MeshFile::inspect(path, Some(&options.inner))?;
            Ok(Box::new(FileStructure { structure }))
        })
    }

    /// Creates an empty container.
    #[must_use]
    pub fn empty() -> Box<Self> {
        Box::new(Self {
            meshes: BTreeMap::new(),
        })
    }

    /// Writes this container.
    pub fn write(&self, path: &str, mode: WriteMode) -> Result<(), Error> {
        boundary(|| {
            let meshes: Vec<(&str, &mf::UMesh)> = self
                .meshes
                .iter()
                .map(|(name, mesh)| (name.as_str(), &mesh.mesh))
                .collect();
            mefikit::io::write_named_meshes(path, mode.to_core()?, &meshes)?;
            Ok(())
        })
    }

    /// Writes this container with format options, returning write warnings.
    pub fn write_with_options(
        &self,
        path: &str,
        mode: WriteMode,
        options: &WriteOptions,
    ) -> Result<Vec<String>, Error> {
        boundary(|| {
            let meshes: Vec<(&str, &mf::UMesh)> = self
                .meshes
                .iter()
                .map(|(name, mesh)| (name.as_str(), &mesh.mesh))
                .collect();
            let report = mefikit::io::write_named_meshes_with_options(
                path,
                mode.to_core()?,
                &meshes,
                Some(&options.inner),
            )?;
            Ok(report.warnings)
        })
    }

    /// Mesh names, sorted.
    #[must_use]
    pub fn keys(&self) -> Vec<String> {
        self.meshes.keys().cloned().collect()
    }

    /// Number of meshes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.meshes.len()
    }

    /// Whether a mesh with this name is present.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.meshes.contains_key(name)
    }

    /// Whether the container has no mesh.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    /// Borrows a named mesh.
    ///
    /// # Safety
    ///
    /// The returned reference is valid while the container is alive and not
    /// mutated. cxx cannot express that lifetime in C++, so it is documented
    /// here instead.
    pub unsafe fn mesh<'a>(&'a self, name: &str) -> Result<&'a UMesh, Error> {
        self.meshes.get(name).ok_or_else(|| {
            Error::InvalidArgument(format!("file container has no mesh named {name:?}"))
        })
    }

    /// Mutably borrows a named mesh.
    ///
    /// # Safety
    ///
    /// The returned reference is valid while the container is alive and not
    /// mutated. cxx cannot express that lifetime in C++, so it is documented
    /// here instead.
    pub unsafe fn mesh_mut<'a>(&'a mut self, name: &str) -> Result<&'a mut UMesh, Error> {
        self.meshes.get_mut(name).ok_or_else(|| {
            Error::InvalidArgument(format!("file container has no mesh named {name:?}"))
        })
    }

    /// Inserts or replaces a mesh by cloning it.
    pub fn insert(&mut self, name: &str, mesh: &UMesh) {
        self.meshes
            .insert(name.to_owned(), UMesh::clone_from_ref(mesh));
    }

    /// Removes a named mesh.
    pub fn remove(&mut self, name: &str) -> Result<(), Error> {
        self.meshes.remove(name).map(|_| ()).ok_or_else(|| {
            Error::InvalidArgument(format!("file container has no mesh named {name:?}"))
        })
    }
}

impl FileStructure {
    /// Number of meshes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.structure.meshes.len()
    }

    /// Whether the file has no mesh.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.structure.meshes.is_empty()
    }

    /// Mesh names, sorted.
    #[must_use]
    pub fn mesh_names(&self) -> Vec<String> {
        self.structure.meshes.keys().cloned().collect()
    }

    /// Field names, sorted.
    #[must_use]
    pub fn field_names(&self) -> Vec<String> {
        self.structure.fields.keys().cloned().collect()
    }

    /// Metadata for every mesh, in name order.
    #[must_use]
    pub fn meshes(&self) -> Vec<MeshInfo> {
        self.structure
            .meshes
            .values()
            .cloned()
            .map(Into::into)
            .collect()
    }

    /// Metadata for every field, in name order.
    #[must_use]
    pub fn fields(&self) -> Vec<FileFieldInfo> {
        self.structure
            .fields
            .values()
            .cloned()
            .map(Into::into)
            .collect()
    }

    /// Metadata for one named mesh.
    pub fn mesh(&self, name: &str) -> Result<MeshInfo, Error> {
        self.structure
            .meshes
            .get(name)
            .cloned()
            .map(Into::into)
            .ok_or_else(|| Error::InvalidArgument(format!("mesh file has no mesh named {name:?}")))
    }

    /// Metadata for one named field.
    pub fn field(&self, name: &str) -> Result<FileFieldInfo, Error> {
        self.structure
            .fields
            .get(name)
            .cloned()
            .map(Into::into)
            .ok_or_else(|| Error::InvalidArgument(format!("mesh file has no field named {name:?}")))
    }
}

impl From<mf::MeshInfo> for MeshInfo {
    fn from(info: mf::MeshInfo) -> Self {
        Self {
            name: info.name,
            space_dimension: info.space_dimension,
            num_nodes: info.num_nodes,
            num_cells: info.num_cells,
            element_types: info
                .element_types
                .into_iter()
                .map(|(name, count)| ElementTypeCount { name, count })
                .collect(),
            unsupported_element_types: info.unsupported_element_types,
            groups: info.groups,
        }
    }
}

impl From<mf::StepInfo> for StepInfo {
    fn from(info: mf::StepInfo) -> Self {
        Self {
            index: info.index,
            time: info.time,
            substep: info.substep.unwrap_or(0),
            has_substep: info.substep.is_some(),
        }
    }
}

impl From<mf::FieldInfo> for FileFieldInfo {
    fn from(info: mf::FieldInfo) -> Self {
        let (support, dimension) = match info.support {
            mf::FieldSupport::Cells(dim) => {
                (SupportKind::Cell, OptionalDimension::from_core(Some(dim)))
            }
            mf::FieldSupport::Nodes => (SupportKind::Node, OptionalDimension::Unknown),
        };
        Self {
            name: info.name,
            mesh_name: info.mesh_name,
            support,
            dimension,
            components: info.components,
            is_series: info.is_series,
            steps: info.steps.into_iter().map(Into::into).collect(),
        }
    }
}

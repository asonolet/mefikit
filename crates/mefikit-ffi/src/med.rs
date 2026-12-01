//! MED file and selection bindings.

use std::collections::BTreeMap;

use cxx::CxxVector;

use mefikit::prelude as mf;

use crate::error::boundary;
use crate::ffi::bridge::{
    MedElementCount, MedFieldInfo, MedMeshInfo, MedStepInfo, MedWriteMode, OptionalDimension,
};
use crate::ffi::{Error, MedFile, MedFileStructure, MedSelection, MeshSelection, UMesh};

impl MedSelection {
    /// Selects every mesh, field and step.
    #[must_use]
    pub fn all() -> Box<Self> {
        Box::new(Self {
            all: true,
            selection: mf::MedSelection::default(),
        })
    }

    /// Selects nothing; geometry and fields must be added explicitly.
    #[must_use]
    pub fn none() -> Box<Self> {
        Box::new(Self {
            all: false,
            selection: mf::MedSelection::default(),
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
    pub(crate) fn to_core(&self) -> Option<&mf::MedSelection> {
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
            mf::MeshSelection::All => unreachable!("the All variant was just replaced"),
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
            mf::MeshSelection::All => unreachable!("the All variant was just replaced"),
        }
    }
}

impl MedFile {
    /// Reads every selected mesh from a MED file.
    pub fn read(path: &str, selection: &MedSelection) -> Result<Box<Self>, Error> {
        boundary(|| {
            let file = mf::MedFile::read(path, selection.to_core())?;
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
        boundary(|| {
            let mesh = mf::MedFile::read_mesh(path, mesh_name, selection.to_core())?;
            Ok(Box::new(UMesh::from_core(mesh)))
        })
    }

    /// Writes one named mesh to a MED file.
    pub fn write_mesh(
        path: &str,
        mesh_name: &str,
        mode: MedWriteMode,
        mesh: &UMesh,
    ) -> Result<(), Error> {
        boundary(|| {
            mefikit::io::write_named_meshes(path, mode.to_core()?, &[(mesh_name, &mesh.mesh)])?;
            Ok(())
        })
    }

    /// Reads MED metadata without loading mesh or field arrays.
    pub fn inspect(path: &str) -> Result<Box<MedFileStructure>, Error> {
        boundary(|| {
            let structure = mf::MedFile::inspect(path)?;
            Ok(Box::new(MedFileStructure { structure }))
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
    pub fn write(&self, path: &str, mode: MedWriteMode) -> Result<(), Error> {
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
            Error::InvalidArgument(format!("MED container has no mesh named {name:?}"))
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
            Error::InvalidArgument(format!("MED container has no mesh named {name:?}"))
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
            Error::InvalidArgument(format!("MED container has no mesh named {name:?}"))
        })
    }
}

impl MedFileStructure {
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
    pub fn meshes(&self) -> Vec<MedMeshInfo> {
        self.structure
            .meshes
            .values()
            .cloned()
            .map(Into::into)
            .collect()
    }

    /// Metadata for every field, in name order.
    #[must_use]
    pub fn fields(&self) -> Vec<MedFieldInfo> {
        self.structure
            .fields
            .values()
            .cloned()
            .map(Into::into)
            .collect()
    }

    /// Metadata for one named mesh.
    pub fn mesh(&self, name: &str) -> Result<MedMeshInfo, Error> {
        self.structure
            .meshes
            .get(name)
            .cloned()
            .map(Into::into)
            .ok_or_else(|| Error::InvalidArgument(format!("MED file has no mesh named {name:?}")))
    }

    /// Metadata for one named field.
    pub fn field(&self, name: &str) -> Result<MedFieldInfo, Error> {
        self.structure
            .fields
            .get(name)
            .cloned()
            .map(Into::into)
            .ok_or_else(|| Error::InvalidArgument(format!("MED file has no field named {name:?}")))
    }
}

impl From<mf::MedMeshInfo> for MedMeshInfo {
    fn from(info: mf::MedMeshInfo) -> Self {
        Self {
            name: info.name,
            space_dimension: info.space_dimension,
            num_nodes: info.num_nodes,
            num_cells: info.num_cells,
            element_types: info
                .element_types
                .into_iter()
                .map(|(name, count)| MedElementCount { name, count })
                .collect(),
            unsupported_element_types: info.unsupported_element_types,
            groups: info.groups,
        }
    }
}

impl From<mf::MedStepInfo> for MedStepInfo {
    fn from(info: mf::MedStepInfo) -> Self {
        Self {
            index: info.index,
            iteration: info.iteration,
            order: info.order,
            time: info.time,
        }
    }
}

impl From<mf::MedFieldInfo> for MedFieldInfo {
    fn from(info: mf::MedFieldInfo) -> Self {
        Self {
            name: info.name,
            mesh_name: info.mesh_name,
            dimension: OptionalDimension::from_core(info.dimension),
            components: info.components,
            steps: info.steps.into_iter().map(Into::into).collect(),
        }
    }
}

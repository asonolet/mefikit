//! Mesh I/O operations for reading and writing mesh files.
//!
//! Supports JSON, YAML, VTK/VTU, VTKHDF, CGNS (HDF5) and MED formats.

use crate::mesh::{UMesh, UMeshView};
use std::path::Path;

mod cell_index;
mod cgns_file;
mod cgns_io;
mod cgns_manifest;
mod container;
mod elements_mapping;
mod error;
mod hdf_utils;
mod hdfvtk_io;
mod manifest;
mod med_file;
mod med_io;
mod serde_io;
mod timeline;
mod vtk_io;
mod vtkhdf_file;
mod vtkhdf_manifest;

pub use cgns_io::{CgnsBcLocation, CgnsGroupTarget, CgnsReadOptions, CgnsWriteOptions};
pub use container::{
    FieldInfo, FieldSupport, FileSelection, FileStructure, MeshFile, MeshInfo, MeshSelection,
    ReadOptions, StepInfo, StepSelection, WriteMode, WriteOptions, WriteReport, resolve_steps,
    write_named_meshes, write_named_meshes_with_options,
};
pub use error::MefikitIOError;
pub use hdfvtk_io::{VtkhdfGroupTarget, VtkhdfReadOptions, VtkhdfWriteOptions};
pub use timeline::{MissingStepFill, TimePoint, TimelinePolicy};

/// Reads a mesh from the given file path.
///
/// Supported formats: JSON, YAML, VTK, VTU, VTKHDF, CGNS (HDF5), MED.
pub fn read(path: &Path) -> Result<UMesh, MefikitIOError> {
    let mesh = match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "json" => serde_io::read_json(path),
        "yaml" | "yml" => serde_io::read_yaml(path),
        "vtk" | "vtu" => vtk_io::read(path),
        "vtkhdf" => vtkhdf_file::read(path),
        "cgns" => cgns_file::read_file(path, None, None).and_then(|file| single_mesh(file, path)),
        "med" => med_file::read_file(path, None).and_then(|file| single_mesh(file, path)),
        _ => Err(MefikitIOError::UnsupportedFileExtension(format!(
            "{path:?}"
        ))),
    }?;
    mesh.validate_time_series_shapes()
        .map_err(MefikitIOError::MalformedFile)?;
    Ok(mesh)
}

fn single_mesh(file: MeshFile, path: &Path) -> Result<UMesh, MefikitIOError> {
    if file.meshes.len() == 1 {
        Ok(file.meshes.into_values().next().unwrap())
    } else {
        Err(MefikitIOError::MalformedFile(format!(
            "File {path:?} contains {} meshes; use MeshFile.read to load a named mesh",
            file.meshes.len()
        )))
    }
}

/// Rejects fields that are only defined on part of the blocks of their dimension.
pub(crate) fn validate_field_coverage(mesh: &UMeshView) -> Result<(), MefikitIOError> {
    let mut fields = std::collections::BTreeSet::new();
    for (element_type, block) in mesh.blocks() {
        for name in block.fields.keys() {
            fields.insert((name.clone(), element_type.dimension()));
        }
    }
    for (name, dim) in fields {
        if mesh.field(&name, Some(dim)).is_none() {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field {name:?} is not defined on every element block of dimension {dim:?}"
            )));
        }
    }
    Ok(())
}

/// Writes a mesh to the given file path.
///
/// Supported formats: JSON, YAML, VTK, VTU, VTKHDF, CGNS (HDF5), MED.
pub fn write(path: &Path, mesh: UMeshView) -> Result<(), MefikitIOError> {
    validate_field_coverage(&mesh)?;
    mesh.validate_time_series_shapes()
        .map_err(MefikitIOError::InvalidMesh)?;
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "json" => serde_io::write_json(path, mesh),
        "yaml" | "yml" => serde_io::write_yaml(path, mesh),
        "vtk" | "vtu" => vtk_io::write(path, mesh),
        "vtkhdf" => vtkhdf_file::write(path, mesh),
        "cgns" => cgns_file::write_file(
            path,
            WriteMode::Overwrite,
            &[("mesh", &mesh.to_shared())],
            None,
        )
        .map(|_| ()),
        "med" => med_io::write(path, &mesh),
        _ => Err(MefikitIOError::UnsupportedFileExtension(format!(
            "{path:?}"
        ))),
    }
}

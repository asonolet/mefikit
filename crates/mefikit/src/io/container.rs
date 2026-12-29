//! Format-neutral mesh-file container types and dispatch.
//!
//! MED, CGNS and VTKHDF share the same high-level container operations: named
//! meshes, field/step selection, metadata inspection, and partial updates. The
//! format-specific semantic conversions live in the format option types.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::cgns_file;
use super::cgns_io::{CgnsReadOptions, CgnsWriteOptions};
use super::error::MefikitIOError;
use super::hdfvtk_io::{VtkhdfReadOptions, VtkhdfWriteOptions};
use super::med_file;
use super::vtkhdf_file;
use crate::mesh::{Dimension, UMesh};

/// One time-step selection for a field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepSelection {
    /// Every step.
    All,
    /// One zero-based step index; negative indices count from the end.
    Index(i64),
    /// Several zero-based step indices; negative indices count from the end.
    Indices(Vec<i64>),
}

/// Selection for the fields of one mesh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeshSelection {
    /// Mesh, all its fields and all steps.
    All,
    /// Mesh and only the listed fields. An empty map loads no fields.
    Fields(BTreeMap<String, StepSelection>),
}

/// Selection for a whole mesh file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FileSelection {
    /// Mesh name → selection. An empty map loads no meshes.
    pub meshes: BTreeMap<String, MeshSelection>,
}

/// How to write a [`MeshFile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteMode {
    /// Create a new file; fail if it already exists.
    Create,
    /// Replace an existing file, or create it.
    Overwrite,
    /// Open an existing file and update only the entries present in memory.
    Update,
}

/// One time sample in a field's time series.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StepInfo {
    /// Zero-based index in the field's step order. CGNS and VTKHDF list
    /// samples chronologically; MED lists them in MED iteration/order order.
    pub index: usize,
    /// Physical time.
    pub time: f64,
    /// Optional MED substep/order label.
    pub substep: Option<u64>,
}

/// Where the values of a field live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FieldSupport {
    /// Element/cell-centered field at a topological dimension.
    Cells(Dimension),
    /// Node-centered field on the mesh node support.
    Nodes,
}

impl FieldSupport {
    /// Topological dimension for cell-supported fields.
    pub fn dimension(self) -> Option<Dimension> {
        match self {
            Self::Cells(dim) => Some(dim),
            Self::Nodes => None,
        }
    }
}

/// Metadata for one mesh in a file.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct MeshInfo {
    /// Mesh name.
    pub name: String,
    /// Coordinate space dimension.
    pub space_dimension: usize,
    /// Number of coordinate nodes.
    pub num_nodes: usize,
    /// Number of cells/elements.
    pub num_cells: usize,
    /// Number of elements per element type name.
    pub element_types: BTreeMap<String, usize>,
    /// Element type names present in the file but unsupported by mefikit.
    pub unsupported_element_types: Vec<String>,
    /// Element group names.
    pub groups: Vec<String>,
}

/// Metadata for one field in a file.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct FieldInfo {
    /// Field name (unique in the file).
    pub name: String,
    /// Owning mesh name.
    pub mesh_name: String,
    /// Cell or node support.
    pub support: FieldSupport,
    /// Number of components.
    pub components: usize,
    /// Whether the field is a time series.
    pub is_series: bool,
    /// Time samples, in the field's step order (chronological for CGNS/VTKHDF,
    /// MED iteration/order for MED). Empty for static fields.
    pub steps: Vec<StepInfo>,
}

/// Metadata-only view of a mesh file.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct FileStructure {
    /// Named meshes.
    pub meshes: BTreeMap<String, MeshInfo>,
    /// Named fields.
    pub fields: BTreeMap<String, FieldInfo>,
}

/// Warnings produced while writing a tolerant conversion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WriteReport {
    /// Non-fatal conversion fallbacks that were applied.
    pub warnings: Vec<String>,
}

/// Options for reading a mesh file.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum ReadOptions {
    /// Default handling for the detected format.
    #[default]
    Auto,
    /// MED file (no format-specific options yet).
    Med,
    /// CGNS file.
    Cgns(CgnsReadOptions),
    /// VTKHDF file.
    Vtkhdf(VtkhdfReadOptions),
}

/// Options for writing a mesh file.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum WriteOptions {
    /// Default handling for the detected format.
    #[default]
    Auto,
    /// MED file (no format-specific options yet).
    Med,
    /// CGNS file.
    Cgns(CgnsWriteOptions),
    /// VTKHDF file.
    Vtkhdf(VtkhdfWriteOptions),
}

/// A multi-mesh MED/CGNS/VTKHDF file in memory.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct MeshFile {
    /// Meshes by name. Fields belong to their owning `UMesh`.
    pub meshes: BTreeMap<String, UMesh>,
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
}

impl MeshFile {
    /// Reads a mesh file, optionally applying a partial selection.
    pub fn read(
        path: impl AsRef<Path>,
        selection: Option<&FileSelection>,
        options: Option<&ReadOptions>,
    ) -> Result<Self, MefikitIOError> {
        let path = path.as_ref();
        let ext = extension(path);
        let meshes = match (ext.as_str(), options) {
            ("med", None | Some(ReadOptions::Auto) | Some(ReadOptions::Med)) => {
                med_file::read_file(path, selection)?.meshes
            }
            ("cgns", None | Some(ReadOptions::Auto)) => {
                cgns_file::read_file(path, selection, None)?.meshes
            }
            ("cgns", Some(ReadOptions::Cgns(opts))) => {
                cgns_file::read_file(path, selection, Some(opts))?.meshes
            }
            ("vtkhdf", None | Some(ReadOptions::Auto)) => {
                vtkhdf_file::read_file(path, selection, None)?.meshes
            }
            ("vtkhdf", Some(ReadOptions::Vtkhdf(opts))) => {
                vtkhdf_file::read_file(path, selection, Some(opts))?.meshes
            }
            (_, Some(ReadOptions::Cgns(_))) => {
                return Err(MefikitIOError::InvalidMesh(
                    "CGNS read options used for a non-CGNS file".to_string(),
                ));
            }
            (_, Some(ReadOptions::Vtkhdf(_))) => {
                return Err(MefikitIOError::InvalidMesh(
                    "VTKHDF read options used for a non-VTKHDF file".to_string(),
                ));
            }
            _ => {
                return Err(MefikitIOError::UnsupportedFileExtension(format!(
                    "{path:?}"
                )));
            }
        };
        for (name, mesh) in &meshes {
            mesh.validate_time_series_shapes()
                .map_err(|err| MefikitIOError::MalformedFile(format!("mesh {name:?}: {err}")))?;
        }
        Ok(Self { meshes })
    }

    /// Reads one named mesh, optionally applying a partial field selection.
    pub fn read_mesh(
        path: impl AsRef<Path>,
        mesh_name: &str,
        selection: Option<&MeshSelection>,
        options: Option<&ReadOptions>,
    ) -> Result<UMesh, MefikitIOError> {
        let path = path.as_ref();
        let ext = extension(path);
        let mesh = match (ext.as_str(), options) {
            ("med", None | Some(ReadOptions::Auto) | Some(ReadOptions::Med)) => {
                med_file::read_mesh_file(path, mesh_name, selection)
            }
            ("cgns", None | Some(ReadOptions::Auto)) => {
                cgns_file::read_mesh_file(path, mesh_name, selection, None)
            }
            ("cgns", Some(ReadOptions::Cgns(opts))) => {
                cgns_file::read_mesh_file(path, mesh_name, selection, Some(opts))
            }
            ("vtkhdf", None | Some(ReadOptions::Auto)) => {
                vtkhdf_file::read_mesh_file(path, mesh_name, selection, None)
            }
            ("vtkhdf", Some(ReadOptions::Vtkhdf(opts))) => {
                vtkhdf_file::read_mesh_file(path, mesh_name, selection, Some(opts))
            }
            (_, Some(ReadOptions::Cgns(_))) => Err(MefikitIOError::InvalidMesh(
                "CGNS read options used for a non-CGNS file".to_string(),
            )),
            (_, Some(ReadOptions::Vtkhdf(_))) => Err(MefikitIOError::InvalidMesh(
                "VTKHDF read options used for a non-VTKHDF file".to_string(),
            )),
            _ => Err(MefikitIOError::UnsupportedFileExtension(format!(
                "{path:?}"
            ))),
        }?;
        mesh.validate_time_series_shapes()
            .map_err(MefikitIOError::MalformedFile)?;
        Ok(mesh)
    }

    /// Reads metadata only, without loading any mesh or field arrays.
    pub fn inspect(
        path: impl AsRef<Path>,
        options: Option<&ReadOptions>,
    ) -> Result<FileStructure, MefikitIOError> {
        let path = path.as_ref();
        let ext = extension(path);
        match (ext.as_str(), options) {
            ("med", None | Some(ReadOptions::Auto) | Some(ReadOptions::Med)) => {
                med_file::inspect_file(path)
            }
            ("cgns", None | Some(ReadOptions::Auto)) => cgns_file::inspect(path, None),
            ("cgns", Some(ReadOptions::Cgns(opts))) => cgns_file::inspect(path, Some(opts)),
            ("vtkhdf", None | Some(ReadOptions::Auto)) => vtkhdf_file::inspect(path, None),
            ("vtkhdf", Some(ReadOptions::Vtkhdf(opts))) => vtkhdf_file::inspect(path, Some(opts)),
            (_, Some(ReadOptions::Cgns(_))) => Err(MefikitIOError::InvalidMesh(
                "CGNS read options used for a non-CGNS file".to_string(),
            )),
            (_, Some(ReadOptions::Vtkhdf(_))) => Err(MefikitIOError::InvalidMesh(
                "VTKHDF read options used for a non-VTKHDF file".to_string(),
            )),
            _ => Err(MefikitIOError::UnsupportedFileExtension(format!(
                "{path:?}"
            ))),
        }
    }

    /// Writes this container to a mesh file.
    pub fn write(
        &self,
        path: impl AsRef<Path>,
        mode: WriteMode,
        options: Option<&WriteOptions>,
    ) -> Result<WriteReport, MefikitIOError> {
        let meshes: Vec<(&str, &UMesh)> = self
            .meshes
            .iter()
            .map(|(name, mesh)| (name.as_str(), mesh))
            .collect();
        write_named_meshes_with_options(path, mode, &meshes, options)
    }
}

/// Writes named meshes without taking ownership of them, using default options.
pub fn write_named_meshes(
    path: impl AsRef<Path>,
    mode: WriteMode,
    meshes: &[(&str, &UMesh)],
) -> Result<(), MefikitIOError> {
    write_named_meshes_with_options(path, mode, meshes, None).map(|_| ())
}

/// Writes named meshes without taking ownership, with format options.
pub fn write_named_meshes_with_options(
    path: impl AsRef<Path>,
    mode: WriteMode,
    meshes: &[(&str, &UMesh)],
    options: Option<&WriteOptions>,
) -> Result<WriteReport, MefikitIOError> {
    let path = path.as_ref();
    let ext = extension(path);
    for &(_, mesh) in meshes {
        super::validate_field_coverage(&mesh.view())?;
        mesh.validate_time_series_shapes()
            .map_err(MefikitIOError::InvalidMesh)?;
    }
    match (ext.as_str(), options) {
        ("med", None | Some(WriteOptions::Auto) | Some(WriteOptions::Med)) => {
            med_file::write_named_meshes(path, mode, meshes)?;
            Ok(WriteReport::default())
        }
        ("cgns", None | Some(WriteOptions::Auto)) => {
            cgns_file::write_file(path, mode, meshes, None)
        }
        ("cgns", Some(WriteOptions::Cgns(opts))) => {
            cgns_file::write_file(path, mode, meshes, Some(opts))
        }
        ("vtkhdf", None | Some(WriteOptions::Auto)) => {
            vtkhdf_file::write_file(path, mode, meshes, None)
        }
        ("vtkhdf", Some(WriteOptions::Vtkhdf(opts))) => {
            vtkhdf_file::write_file(path, mode, meshes, Some(opts))
        }
        (_, Some(WriteOptions::Cgns(_))) => Err(MefikitIOError::InvalidMesh(
            "CGNS write options used for a non-CGNS file".to_string(),
        )),
        (_, Some(WriteOptions::Vtkhdf(_))) => Err(MefikitIOError::InvalidMesh(
            "VTKHDF write options used for a non-VTKHDF file".to_string(),
        )),
        _ => Err(MefikitIOError::UnsupportedFileExtension(format!(
            "{path:?}"
        ))),
    }
}

/// Resolves a field's step selection into concrete zero-based indices.
pub fn resolve_steps(
    selection: &StepSelection,
    total: usize,
) -> Result<BTreeSet<usize>, MefikitIOError> {
    let mut result = BTreeSet::new();
    let mut push = |index: i64| -> Result<(), MefikitIOError> {
        let resolved = if index < 0 {
            total as i64 + index
        } else {
            index
        };
        if resolved < 0 || resolved as usize >= total {
            return Err(MefikitIOError::MalformedFile(format!(
                "step index {index} is out of range for {total} steps"
            )));
        }
        result.insert(resolved as usize);
        Ok(())
    };
    match selection {
        StepSelection::All => result.extend(0..total),
        StepSelection::Index(index) => push(*index)?,
        StepSelection::Indices(indices) => {
            for index in indices {
                push(*index)?;
            }
        }
    }
    Ok(result)
}

/// Resolved selection for one field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum FieldStepSelection {
    /// Static field: `true` loads it, `false` skips it.
    Static(bool),
    /// Time-series steps selected by index.
    Indices(BTreeSet<usize>),
}

/// Resolves a per-field selection consistently across formats.
pub(super) fn resolve_field_step_selection(
    field_name: &str,
    is_series: bool,
    total_steps: usize,
    selection: Option<&StepSelection>,
) -> Result<FieldStepSelection, MefikitIOError> {
    if !is_series {
        return match selection {
            None | Some(StepSelection::All) => Ok(FieldStepSelection::Static(true)),
            Some(StepSelection::Indices(indices)) if indices.is_empty() => {
                Ok(FieldStepSelection::Static(false))
            }
            Some(_) => Err(MefikitIOError::MalformedFile(format!(
                "field {field_name:?} is static and has no time steps"
            ))),
        };
    }
    match selection {
        None => Ok(FieldStepSelection::Indices((0..total_steps).collect())),
        Some(selection) => Ok(FieldStepSelection::Indices(resolve_steps(
            selection,
            total_steps,
        )?)),
    }
}

/// Names and supports of fields present on a mesh, used for file-global validation.
pub(super) fn mesh_field_names(mesh: &UMesh) -> BTreeSet<(String, FieldSupport)> {
    let mut names = BTreeSet::new();
    let base_name = |name: &String| {
        crate::tools::timeseries::FieldKey::parse(name).map_or_else(|| name.clone(), |key| key.base)
    };
    for (element_type, block) in mesh.blocks() {
        for name in block.fields.keys() {
            names.insert((
                base_name(name),
                FieldSupport::Cells(element_type.dimension()),
            ));
        }
    }
    if let Some(block) = mesh.node_block() {
        for name in block.fields.keys() {
            names.insert((base_name(name), FieldSupport::Nodes));
        }
    }
    names
}

/// Validates field-name ownership and support/component compatibility for an update.
pub(super) fn validate_field_names(meshes: &[(&str, &UMesh)]) -> Result<(), MefikitIOError> {
    let mut seen: BTreeMap<String, (String, FieldSupport)> = BTreeMap::new();
    for &(mesh_name, mesh) in meshes {
        for (field_name, support) in mesh_field_names(mesh) {
            if let Some((previous_mesh, previous_support)) =
                seen.insert(field_name.clone(), (mesh_name.to_string(), support))
            {
                if previous_mesh == mesh_name {
                    return Err(MefikitIOError::InvalidMesh(format!(
                        "field name {field_name:?} is used with incompatible dimensions/supports \
                         {previous_support:?} and {support:?} of mesh {mesh_name:?}; one support \
                         per field is supported"
                    )));
                }
                return Err(MefikitIOError::InvalidMesh(format!(
                    "field name {field_name:?} is used on both {previous_mesh:?} and {mesh_name:?}; \
                     field names are file-global"
                )));
            }
        }
    }
    Ok(())
}

/// Copies groups present on `existing` that are absent from `merged`.
pub(super) fn preserve_missing_groups(existing: &UMesh, merged: &mut UMesh) {
    let incoming_groups: BTreeSet<String> = merged.group_names().into_iter().collect();
    for group_name in existing.group_names() {
        if !incoming_groups.contains(&group_name) {
            let ids = existing.group_elements(&group_name);
            merged.add_to_group(&group_name, &ids);
        }
    }
}

/// Merges an incoming update mesh with unloaded fields, node fields and groups
/// from the existing mesh.
pub(super) fn merge_mesh_entries(existing: &UMesh, incoming: &UMesh) -> UMesh {
    let mut merged = incoming.clone();
    for (element_type, block) in existing.blocks() {
        if let Some(target) = merged.element_blocks.get_mut(element_type) {
            for (name, values) in &block.fields {
                if !target.fields.contains_key(name) {
                    target.fields.insert(name.clone(), values.clone());
                }
            }
        }
    }
    if let Some(block) = existing.node_block() {
        for name in block.fields.keys() {
            if merged.node_field(name).is_none()
                && let Some(view) = existing.node_field(name)
            {
                let _ = merged.set_node_field(name, view.values.to_owned().into_shared());
            }
        }
    }
    preserve_missing_groups(existing, &mut merged);
    merged
}

/// Rejects update-mode rewrites when the existing file contains element types
/// this reader skipped and the rewrite would silently drop.
pub(super) fn reject_unsupported_update_geometry(
    structure: &FileStructure,
    format: &str,
) -> Result<(), MefikitIOError> {
    for (mesh_name, info) in &structure.meshes {
        if !info.unsupported_element_types.is_empty() {
            return Err(MefikitIOError::InvalidMesh(format!(
                "cannot update mesh {mesh_name:?}: the existing {format} file contains unsupported \
                 element type(s) {:?}; update mode would delete them",
                info.unsupported_element_types
            )));
        }
    }
    Ok(())
}

/// Rejects update-mode replacement of an existing mesh whose geometry changed.
///
/// Update mode preserves fields, groups and node fields that are not present in
/// memory; those entries are indexed against the original geometry, so replacing
/// the geometry with a different topology or coordinate table would produce an
/// inconsistent file.
pub(super) fn validate_update_geometry(
    existing: &UMesh,
    incoming: &UMesh,
    mesh_name: &str,
) -> Result<(), MefikitIOError> {
    let same_coords = existing.coords().shape() == incoming.coords().shape()
        && existing
            .coords()
            .iter()
            .zip(incoming.coords().iter())
            .all(|(left, right)| left == right);
    let same_blocks = existing.element_types().count() == incoming.element_types().count()
        && existing.blocks().all(|(element_type, block)| {
            let Some(other) = incoming.block(*element_type) else {
                return false;
            };
            if block.len() != other.len() {
                return false;
            }
            match (
                existing.regular_connectivity(*element_type),
                incoming.regular_connectivity(*element_type),
            ) {
                (Ok(left), Ok(right)) => {
                    left.shape() == right.shape()
                        && left.iter().zip(right.iter()).all(|(a, b)| a == b)
                }
                (Err(_), Err(_)) => {
                    let (Ok((left_data, left_offsets)), Ok((right_data, right_offsets))) = (
                        existing.poly_connectivity(*element_type),
                        incoming.poly_connectivity(*element_type),
                    ) else {
                        return false;
                    };
                    left_data.len() == right_data.len()
                        && left_data.iter().zip(right_data.iter()).all(|(a, b)| a == b)
                        && left_offsets.len() == right_offsets.len()
                        && left_offsets
                            .iter()
                            .zip(right_offsets.iter())
                            .all(|(a, b)| a == b)
                }
                _ => false,
            }
        });
    if !same_coords || !same_blocks {
        return Err(MefikitIOError::InvalidMesh(format!(
            "cannot update mesh {mesh_name:?}: geometry differs from the existing mesh; update \
             mode only replaces fields and entries of unchanged geometry"
        )));
    }
    Ok(())
}

/// Writes named meshes through a temporary file and atomically replaces the target.
pub(super) fn write_atomic<F>(path: &Path, f: F) -> Result<(), MefikitIOError>
where
    F: FnOnce(&Path) -> Result<(), MefikitIOError>,
{
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("mesh"),
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp);
    match f(&tmp) {
        Ok(()) => {
            std::fs::rename(&tmp, path)?;
            Ok(())
        }
        Err(err) => {
            let _ = std::fs::remove_file(&tmp);
            Err(err)
        }
    }
}

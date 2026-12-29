//! High-level multi-mesh VTKHDF file container.
//!
//! The low-level VTKHDF/HDF5 layout lives in [`super::hdfvtk_io`]; this module
//! adds named meshes, field/step selection, metadata inspection, partial
//! updates and the manifest glue.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hdf5_metno::plist::group_create::LinkCreationOrder;
use hdf5_metno::{File, Group};

use super::container::{
    FieldInfo, FieldSupport, FileSelection, FileStructure, MeshFile, MeshInfo, MeshSelection,
    StepInfo, WriteMode, WriteReport, merge_mesh_entries, reject_unsupported_update_geometry,
    validate_field_names, validate_update_geometry, write_atomic,
};
use super::error::MefikitIOError;
use super::hdf_utils::read_group_attr;
use super::hdfvtk_io::{
    VtkhdfGroupTarget, VtkhdfReadOptions, VtkhdfWriteOptions, read_block_mesh, read_offsets,
    validate_dataset_name, validate_temporal_offsets, validated_timeline, write_block,
    write_str_attr, write_version,
};
use super::manifest::SupportRecord;
use super::timeline::{collect_field_specs, resolve_timeline};
use super::vtk_io::VTK_MAPPING;
use super::vtkhdf_manifest::{
    VtkhdfGroupRecord, VtkhdfManifest, VtkhdfMeshManifest, read_manifest, write_manifest,
};
use crate::mesh::{Dimension, UMesh, UMeshView};

fn options_from_manifest(manifest: &VtkhdfManifest) -> VtkhdfWriteOptions {
    let mut options = VtkhdfWriteOptions::default();
    for mesh in manifest.meshes.values() {
        for (group, record) in &mesh.groups {
            let VtkhdfGroupRecord::CellMask { field_name } = record;
            options.groups.insert(
                group.clone(),
                VtkhdfGroupTarget::CellMask {
                    name: Some(field_name.clone()),
                },
            );
        }
    }
    options
}

fn merge_update_options(
    manifest_options: VtkhdfWriteOptions,
    explicit: Option<&VtkhdfWriteOptions>,
) -> VtkhdfWriteOptions {
    match explicit {
        None => manifest_options,
        Some(explicit) => {
            let mut groups = manifest_options.groups;
            groups.extend(explicit.groups.clone());
            VtkhdfWriteOptions {
                timeline: explicit.timeline.clone(),
                missing_steps: explicit.missing_steps,
                default_group: explicit.default_group.clone(),
                groups,
                write_manifest: explicit.write_manifest,
            }
        }
    }
}

fn write_vtkhdf_fresh(
    path: &Path,
    meshes: &[(&str, &UMesh)],
    options: &VtkhdfWriteOptions,
) -> Result<WriteReport, MefikitIOError> {
    validate_field_names(meshes)?;
    let file = File::create(path)?;
    let vtk = file
        .create_group_builder()
        .with_gcpl(|gcpl| gcpl.link_creation_order(LinkCreationOrder::Indexed))
        .create("VTKHDF")?;
    let mut manifest = VtkhdfManifest::default();
    let mut report = WriteReport::default();

    if meshes.len() == 1 {
        let (mesh_name, mesh) = meshes[0];
        let mut mesh_manifest = VtkhdfMeshManifest::default();
        write_block(
            &vtk,
            &mesh.view(),
            options,
            None,
            &mut mesh_manifest,
            &mut report,
        )?;
        manifest.meshes.insert(mesh_name.to_string(), mesh_manifest);
    } else {
        let mut all_specs = Vec::new();
        for &(_, mesh) in meshes {
            all_specs.extend(collect_field_specs(&mesh.view())?);
        }
        let resolved = resolve_timeline(&all_specs, &options.timeline)?;
        report.warnings.extend(resolved.warnings.clone());
        let timeline = resolved.timeline;
        write_version(&vtk)?;
        write_str_attr(&vtk, "Type", "MultiBlockDataSet")?;
        for &(mesh_name, mesh) in meshes {
            validate_dataset_name(mesh_name)?;
            let block = vtk
                .create_group_builder()
                .with_gcpl(|gcpl| gcpl.link_creation_order(LinkCreationOrder::Indexed))
                .create(mesh_name)?;
            let mut mesh_manifest = VtkhdfMeshManifest::default();
            write_block(
                &block,
                &mesh.view(),
                options,
                Some(&timeline),
                &mut mesh_manifest,
                &mut report,
            )?;
            manifest.meshes.insert(mesh_name.to_string(), mesh_manifest);
        }
        let assembly = vtk
            .create_group_builder()
            .with_gcpl(|gcpl| gcpl.link_creation_order(LinkCreationOrder::Indexed))
            .create("Assembly")?;
        for &(mesh_name, _) in meshes {
            assembly.link_soft(&format!("/VTKHDF/{mesh_name}"), mesh_name)?;
        }
    }
    if options.write_manifest {
        write_manifest(&file, &manifest)?;
    }
    Ok(report)
}

fn validate_selection(
    structure: &FileStructure,
    selection: Option<&FileSelection>,
) -> Result<(), MefikitIOError> {
    let Some(sel) = selection else {
        return Ok(());
    };
    for (mesh_name, mesh_sel) in &sel.meshes {
        if !structure.meshes.contains_key(mesh_name) {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF file has no mesh named {mesh_name:?}"
            )));
        }
        if let MeshSelection::Fields(fields) = mesh_sel {
            for field_name in fields.keys() {
                let info = structure.fields.get(field_name).ok_or_else(|| {
                    MefikitIOError::MalformedFile(format!(
                        "VTKHDF file has no field named {field_name:?}"
                    ))
                })?;
                if info.mesh_name != *mesh_name {
                    return Err(MefikitIOError::MalformedFile(format!(
                        "field {field_name:?} belongs to mesh {:?}, not {mesh_name:?}",
                        info.mesh_name
                    )));
                }
            }
        }
    }
    Ok(())
}

fn read_file_internal(
    path: &Path,
    selection: Option<&FileSelection>,
    options: Option<&VtkhdfReadOptions>,
) -> Result<MeshFile, MefikitIOError> {
    let structure = inspect(path, options)?;
    validate_selection(&structure, selection)?;
    let file = File::open(path)?;
    let manifest = read_manifest(&file)?;
    let vtk = file
        .group("VTKHDF")
        .map_err(|_| MefikitIOError::MalformedFile("Not a VTKHDF file".to_string()))?;
    let root_type = read_group_attr(&vtk, "Type")?;
    let mut meshes = BTreeMap::new();

    let read_one = |block: &Group,
                    mesh_name: &str,
                    meshes: &mut BTreeMap<String, UMesh>|
     -> Result<(), MefikitIOError> {
        if let Some(sel) = selection
            && !sel.meshes.contains_key(mesh_name)
        {
            return Ok(());
        }
        let mesh_sel = selection.and_then(|s| s.meshes.get(mesh_name));
        let mesh_manifest = manifest.as_ref().and_then(|m| m.meshes.get(mesh_name));
        let mesh = read_block_mesh(block, mesh_sel, options, mesh_manifest)?;
        meshes.insert(mesh_name.to_string(), mesh);
        Ok(())
    };

    match root_type.as_str() {
        "UnstructuredGrid" => {
            let mesh_name = manifest
                .as_ref()
                .and_then(|m| {
                    if m.meshes.len() == 1 {
                        m.meshes.keys().next().cloned()
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "mesh".to_string());
            read_one(&vtk, &mesh_name, &mut meshes)?;
        }
        "PartitionedDataSetCollection" | "MultiBlockDataSet" => {
            for name in vtk.member_names()? {
                let Ok(block) = vtk.group(&name) else {
                    continue;
                };
                if block.attr("Type").is_err() {
                    continue;
                }
                if read_group_attr(&block, "Type")? == "UnstructuredGrid" {
                    read_one(&block, &name, &mut meshes)?;
                }
            }
        }
        _ => {
            return Err(MefikitIOError::MalformedFile(format!(
                "Cannot read {}: Group should be of attribute `UnstructuredGrid`, \
                 `PartitionedDataSetCollection` or `MultiBlockDataSet`",
                path.display()
            )));
        }
    }
    Ok(MeshFile { meshes })
}

/// Reads a whole VTKHDF file.
pub fn read_file(
    path: &Path,
    selection: Option<&FileSelection>,
    options: Option<&VtkhdfReadOptions>,
) -> Result<MeshFile, MefikitIOError> {
    read_file_internal(path, selection, options)
}

/// Reads one named mesh from a VTKHDF file.
pub fn read_mesh_file(
    path: &Path,
    mesh_name: &str,
    selection: Option<&MeshSelection>,
    options: Option<&VtkhdfReadOptions>,
) -> Result<UMesh, MefikitIOError> {
    let structure = inspect(path, options)?;
    if !structure.meshes.contains_key(mesh_name) {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF file has no mesh named {mesh_name:?}"
        )));
    }
    if let Some(MeshSelection::Fields(fields)) = selection {
        for name in fields.keys() {
            let info = structure.fields.get(name).ok_or_else(|| {
                MefikitIOError::MalformedFile(format!("VTKHDF file has no field named {name:?}"))
            })?;
            if info.mesh_name != mesh_name {
                return Err(MefikitIOError::MalformedFile(format!(
                    "field {name:?} belongs to mesh {:?}, not {mesh_name:?}",
                    info.mesh_name
                )));
            }
        }
    }
    let sel = FileSelection {
        meshes: BTreeMap::from([(
            mesh_name.to_string(),
            selection.cloned().unwrap_or(MeshSelection::All),
        )]),
    };
    let file = read_file(path, Some(&sel), options)?;
    file.meshes
        .into_iter()
        .next()
        .map(|(_, m)| m)
        .ok_or_else(|| MefikitIOError::MalformedFile(format!("no mesh named {mesh_name:?}")))
}

fn inspect_block(
    block: &Group,
    mesh_name: &str,
    options: Option<&VtkhdfReadOptions>,
    manifest: Option<&VtkhdfMeshManifest>,
    structure: &mut FileStructure,
) -> Result<(), MefikitIOError> {
    let points_shape = block.dataset("Points").ok().map(|dataset| dataset.shape());
    let num_nodes = points_shape
        .as_ref()
        .and_then(|shape| shape.first().copied())
        .unwrap_or(0);
    let points_columns = points_shape
        .as_ref()
        .and_then(|shape| shape.get(1).copied())
        .unwrap_or(3);
    let types: Vec<usize> = block
        .dataset("Types")
        .ok()
        .and_then(|d| d.as_reader().read_1d::<usize>().ok().map(|v| v.to_vec()))
        .unwrap_or_default();
    let n_cells = if types.is_empty() {
        block
            .dataset("NumberOfCells")
            .ok()
            .and_then(|d| d.as_reader().read_1d::<i64>().ok())
            .and_then(|v| v.first().copied())
            .unwrap_or(0)
            .max(0) as usize
    } else {
        types.len()
    };
    let mut element_types = BTreeMap::new();
    let mut unsupported = Vec::new();
    let mut dims = BTreeSet::new();
    for t in &types {
        match VTK_MAPPING.to_element(*t as u32) {
            Ok(et) => {
                *element_types.entry(et.name().to_string()).or_insert(0) += 1;
                dims.insert(et.dimension());
            }
            Err(_) => unsupported.push(format!("VTK_{t}")),
        }
    }
    unsupported.sort();
    unsupported.dedup();
    let cell_dim = if dims.len() == 1 {
        dims.iter().next().copied()
    } else {
        None
    };
    let space_dim = manifest
        .and_then(|m| m.space_dimension)
        .unwrap_or(points_columns);
    let mut manifest_cell_masks: BTreeSet<String> = BTreeSet::new();
    if let Some(m) = manifest {
        for record in m.groups.values() {
            let VtkhdfGroupRecord::CellMask { field_name } = record;
            manifest_cell_masks.insert(field_name.clone());
        }
    }
    let mut groups = manifest
        .map(|m| m.groups.keys().cloned().collect::<Vec<_>>())
        .unwrap_or_default();
    if let Some(opts) = options
        && let Ok(cd) = block.group("CellData")
    {
        for f in &opts.cell_mask_fields {
            if !manifest_cell_masks.contains(f) && cd.dataset(f).is_ok() {
                groups.push(f.strip_prefix("group_").unwrap_or(f).to_string());
            }
        }
        if let Some(prefix) = opts
            .cell_mask_prefix
            .as_deref()
            .filter(|prefix| !prefix.is_empty())
        {
            for name in cd.member_names()? {
                if name.starts_with(prefix)
                    && !manifest_cell_masks.contains(&name)
                    && cd.dataset(&name).is_ok()
                {
                    groups.push(name.strip_prefix("group_").unwrap_or(&name).to_string());
                }
            }
        }
    }
    groups.sort();
    groups.dedup();
    structure.meshes.insert(
        mesh_name.to_string(),
        MeshInfo {
            name: mesh_name.to_string(),
            space_dimension: space_dim,
            num_nodes,
            num_cells: n_cells,
            element_types,
            unsupported_element_types: unsupported,
            groups,
        },
    );

    let timeline = validated_timeline(block, manifest)?;

    let mut converted_cell_masks: BTreeSet<String> = manifest_cell_masks.clone();
    if let Some(opts) = options {
        for f in &opts.cell_mask_fields {
            if !manifest_cell_masks.contains(f) {
                converted_cell_masks.insert(f.clone());
            }
        }
        if let Some(prefix) = opts
            .cell_mask_prefix
            .as_deref()
            .filter(|prefix| !prefix.is_empty())
            && let Ok(cd) = block.group("CellData")
        {
            for name in cd.member_names()? {
                if name.starts_with(prefix) && !manifest_cell_masks.contains(&name) {
                    converted_cell_masks.insert(name);
                }
            }
        }
    }

    for (group_name, kind) in [("CellData", "cell"), ("PointData", "point")] {
        let Ok(data_group) = block.group(group_name) else {
            continue;
        };
        for name in data_group.member_names()? {
            if kind == "cell" && converted_cell_masks.contains(&name) {
                continue;
            }
            let Ok(ds) = data_group.dataset(&name) else {
                continue;
            };
            let shape = ds.shape();
            let components: usize = shape.iter().skip(1).product::<usize>().max(1);
            let offsets = read_offsets(
                block,
                if kind == "cell" {
                    "CellDataOffsets"
                } else {
                    "PointDataOffsets"
                },
                &name,
            )?;
            let offsets_kind = if kind == "cell" {
                "CellDataOffsets"
            } else {
                "PointDataOffsets"
            };
            if let Some(raw) = &offsets {
                let row_count = if kind == "cell" { n_cells } else { num_nodes };
                validate_temporal_offsets(
                    raw,
                    timeline.len(),
                    shape.first().copied().unwrap_or(0),
                    row_count,
                    &format!("{offsets_kind}/{name}"),
                )?;
            }
            let is_temporal = offsets.is_some();
            if let Some(record) = manifest.and_then(|m| m.fields.get(&name))
                && record.is_series != is_temporal
            {
                return Err(MefikitIOError::MalformedFile(format!(
                    "VTKHDF manifest and {offsets_kind}/{name} disagree on whether field {name:?} is temporal"
                )));
            }
            if is_temporal && timeline.is_empty() {
                return Err(MefikitIOError::MalformedFile(format!(
                    "VTKHDF {offsets_kind}/{name} exists but Steps/Values is empty"
                )));
            }
            let support = if kind == "point" {
                FieldSupport::Nodes
            } else {
                let dim = manifest
                    .and_then(|m| m.fields.get(&name))
                    .and_then(|r| match r.support {
                        SupportRecord::Cells { dimension } => {
                            Dimension::try_from(dimension as u8).ok()
                        }
                        SupportRecord::Nodes => None,
                    })
                    .or(cell_dim);
                let Some(dim) = dim else { continue };
                FieldSupport::Cells(dim)
            };
            let rec = manifest.and_then(|m| m.fields.get(&name));
            let is_series = rec.map(|r| r.is_series).unwrap_or(is_temporal);
            let steps: Vec<(f64, Option<u64>)> = if is_series {
                if let Some(rec) = rec {
                    let mut steps: Vec<(f64, Option<u64>, u64)> = rec
                        .steps
                        .iter()
                        .map(|s| (s.time, s.substep, s.step))
                        .collect();
                    steps.sort_by(|a, b| {
                        a.0.total_cmp(&b.0)
                            .then_with(|| a.2.cmp(&b.2))
                            .then_with(|| a.1.cmp(&b.1))
                    });
                    steps
                        .into_iter()
                        .map(|(time, substep, _)| (time, substep))
                        .collect()
                } else {
                    timeline.iter().map(|p| (p.time, p.substep)).collect()
                }
            } else {
                Vec::new()
            };
            let info = FieldInfo {
                name: name.clone(),
                mesh_name: mesh_name.to_string(),
                support,
                components,
                is_series,
                steps: steps
                    .into_iter()
                    .enumerate()
                    .map(|(i, (time, substep))| StepInfo {
                        index: i,
                        time,
                        substep,
                    })
                    .collect(),
            };
            structure.fields.insert(name, info);
        }
    }
    Ok(())
}

fn inspect_internal(
    path: &Path,
    options: Option<&VtkhdfReadOptions>,
) -> Result<FileStructure, MefikitIOError> {
    let file = File::open(path)?;
    let manifest = read_manifest(&file)?;
    let vtk = file
        .group("VTKHDF")
        .map_err(|_| MefikitIOError::MalformedFile("Not a VTKHDF file".to_string()))?;
    let root_type = read_group_attr(&vtk, "Type")?;
    let mut structure = FileStructure::default();
    match root_type.as_str() {
        "UnstructuredGrid" => {
            let mesh_name = manifest
                .as_ref()
                .and_then(|m| {
                    if m.meshes.len() == 1 {
                        m.meshes.keys().next().cloned()
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| "mesh".to_string());
            let mm = manifest.as_ref().and_then(|m| m.meshes.get(&mesh_name));
            inspect_block(&vtk, &mesh_name, options, mm, &mut structure)?;
        }
        "PartitionedDataSetCollection" | "MultiBlockDataSet" => {
            for name in vtk.member_names()? {
                let Ok(block) = vtk.group(&name) else {
                    continue;
                };
                if block.attr("Type").is_err() {
                    continue;
                }
                if read_group_attr(&block, "Type")? == "UnstructuredGrid" {
                    let mm = manifest.as_ref().and_then(|m| m.meshes.get(&name));
                    inspect_block(&block, &name, options, mm, &mut structure)?;
                }
            }
        }
        _ => {
            return Err(MefikitIOError::MalformedFile(format!(
                "Cannot read {}: Group should be of attribute `UnstructuredGrid`, \
                 `PartitionedDataSetCollection` or `MultiBlockDataSet`",
                path.display()
            )));
        }
    }
    Ok(structure)
}

/// Inspects a VTKHDF file without loading coordinates or field arrays.
pub fn inspect(
    path: &Path,
    options: Option<&VtkhdfReadOptions>,
) -> Result<FileStructure, MefikitIOError> {
    inspect_internal(path, options)
}

fn write_vtkhdf_fresh_atomic(
    path: &Path,
    meshes: &[(&str, &UMesh)],
    options: &VtkhdfWriteOptions,
) -> Result<WriteReport, MefikitIOError> {
    let mut report = WriteReport::default();
    write_atomic(path, |tmp| {
        report = write_vtkhdf_fresh(tmp, meshes, options)?;
        Ok(())
    })?;
    Ok(report)
}

fn write_vtkhdf_update(
    path: &Path,
    meshes: &[(&str, &UMesh)],
    options: Option<&VtkhdfWriteOptions>,
) -> Result<WriteReport, MefikitIOError> {
    if !path.exists() {
        let opts = options.cloned().unwrap_or_default();
        return write_vtkhdf_fresh_atomic(path, meshes, &opts);
    }
    let structure = inspect(path, None)?;
    reject_unsupported_update_geometry(&structure, "VTKHDF")?;
    let manifest = {
        let file = File::open(path)?;
        read_manifest(&file)?
    };
    let manifest_options = manifest
        .as_ref()
        .map(options_from_manifest)
        .unwrap_or_default();
    let opts = merge_update_options(manifest_options, options);
    let read_options = if manifest.is_none() {
        let mut read_options = VtkhdfReadOptions::default();
        for (group, target) in &opts.groups {
            if let VtkhdfGroupTarget::CellMask { name } = target {
                let default_name = format!("group_{group}");
                if !read_options.cell_mask_fields.contains(&default_name) {
                    read_options.cell_mask_fields.push(default_name);
                }
                if let Some(name) = name
                    && !read_options.cell_mask_fields.contains(name)
                {
                    read_options.cell_mask_fields.push(name.clone());
                }
            }
        }
        if matches!(
            &opts.default_group,
            VtkhdfGroupTarget::CellMask { name: None }
        ) {
            read_options.cell_mask_prefix = Some("group_".to_string());
        }
        Some(read_options)
    } else {
        None
    };
    let mut existing = read_file_internal(path, None, read_options.as_ref())?;
    if manifest.is_none() {
        for (group_name, target) in &opts.groups {
            if let VtkhdfGroupTarget::CellMask { name } = target {
                let field_name = name
                    .clone()
                    .unwrap_or_else(|| format!("group_{group_name}"));
                let converted_group = field_name
                    .strip_prefix("group_")
                    .unwrap_or(field_name.as_str());
                if converted_group != group_name.as_str() {
                    for mesh in existing.meshes.values_mut() {
                        if mesh.has_group(converted_group) && !mesh.has_group(group_name) {
                            let ids = mesh.group_elements(converted_group);
                            mesh.add_to_group(group_name, &ids);
                        }
                    }
                }
            }
        }
    }
    let mut merged = existing;
    for &(name, mesh) in meshes {
        if let Some(previous) = merged.meshes.get(name) {
            validate_update_geometry(previous, mesh, name)?;
            merged
                .meshes
                .insert(name.to_string(), merge_mesh_entries(previous, mesh));
        } else {
            merged.meshes.insert(name.to_string(), mesh.clone());
        }
    }
    let entries: Vec<(&str, &UMesh)> = merged.meshes.iter().map(|(n, m)| (n.as_str(), m)).collect();
    let mut report = WriteReport::default();
    write_atomic(path, |tmp| {
        let r = write_vtkhdf_fresh(tmp, &entries, &opts)?;
        report = r;
        Ok(())
    })?;
    Ok(report)
}

/// Writes named meshes to a VTKHDF file.
pub fn write_file(
    path: &Path,
    mode: WriteMode,
    meshes: &[(&str, &UMesh)],
    options: Option<&VtkhdfWriteOptions>,
) -> Result<WriteReport, MefikitIOError> {
    let default_opts = VtkhdfWriteOptions::default();
    let opts = options.unwrap_or(&default_opts);
    match mode {
        WriteMode::Create => {
            if path.exists() {
                return Err(MefikitIOError::Io(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("{path:?} already exists"),
                )));
            }
            write_vtkhdf_fresh_atomic(path, meshes, opts)
        }
        WriteMode::Overwrite => write_vtkhdf_fresh_atomic(path, meshes, opts),
        WriteMode::Update => write_vtkhdf_update(path, meshes, options),
    }
}

/// Single-mesh writer used by `io::write`.
pub fn write(path: &Path, mesh: UMeshView) -> Result<(), MefikitIOError> {
    let owned = mesh.to_shared();
    write_file(path, WriteMode::Overwrite, &[("mesh", &owned)], None).map(|_| ())
}

/// Single-mesh reader used by `UMesh::read` dispatcher.
pub fn read(path: &Path) -> Result<UMesh, MefikitIOError> {
    let structure = inspect(path, None)?;
    if structure.meshes.len() != 1 {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF file contains {} meshes; use MeshFile.read to load a named mesh",
            structure.meshes.len()
        )));
    }
    let name = structure.meshes.keys().next().unwrap().clone();
    read_mesh_file(path, &name, None, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::StepSelection;
    use crate::io::hdf_utils::hdf5_test_guard;
    use crate::mesh::{ElementIds, ElementType, FieldBase};
    use crate::mesh_examples as me;
    use ndarray::{ArrayD, IxDyn};

    #[test]
    fn roundtrip_standard_vtkhdf_node_field_and_timeline() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("case.vtkhdf");
        let mut mesh = me::make_imesh_2d(2);
        let mut blocks = BTreeMap::new();
        for (et, block) in mesh.blocks() {
            let n = block.len();
            blocks.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n]), (0..n).map(|i| i as f64 + 0.5).collect())
                    .unwrap()
                    .into_shared(),
            );
        }
        mesh.update_field("pressure", FieldBase(blocks));
        let used = mesh.used_nodes();
        let node_values = ArrayD::from_shape_vec(
            IxDyn(&[used.len()]),
            (0..used.len()).map(|i| i as f64 * 10.0).collect(),
        )
        .unwrap()
        .into_shared();
        mesh.set_node_field("temperature", node_values).unwrap();
        for (step, t, v) in [(0u64, 0.0, 1.0), (1, 0.5, 2.0)] {
            let name = crate::tools::timeseries::FieldKey::new("T", step, t).name();
            let mut blocks = BTreeMap::new();
            for (et, block) in mesh.blocks() {
                let n = block.len();
                blocks.insert(
                    *et,
                    ArrayD::from_shape_vec(IxDyn(&[n]), vec![v; n])
                        .unwrap()
                        .into_shared(),
                );
            }
            mesh.update_field(&name, FieldBase(blocks));
        }
        write_file(&path, WriteMode::Overwrite, &[("fluid", &mesh)], None).unwrap();
        let back = read_file(&path, None, None).unwrap();
        assert!(back.meshes.contains_key("fluid"));
        let fluid = &back.meshes["fluid"];
        assert!(fluid.field("pressure", None).is_some());
        assert!(fluid.node_field("temperature").is_some());
        assert_eq!(fluid.resolve_time_series("T", None).unwrap().1.len(), 2);
        let structure = inspect(&path, None).unwrap();
        assert_eq!(structure.meshes["fluid"].groups.len(), 0);
        assert!(structure.fields.contains_key("pressure"));
    }

    fn grouped_quad_mesh() -> UMesh {
        let mesh = me::make_mesh_2d_quad();
        let mut ids = ElementIds::new();
        ids.add_block(ElementType::QUAD4, vec![0]);
        let mut mesh = mesh;
        mesh.add_to_group("left", &ids);
        mesh
    }

    #[test]
    fn group_mask_conversion_manifest_inverse_and_third_party_options() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("groups.vtkhdf");
        let mesh = grouped_quad_mesh();
        let mut opts = VtkhdfWriteOptions::default();
        opts.groups.insert(
            "left".to_string(),
            VtkhdfGroupTarget::CellMask { name: None },
        );
        write_file(&path, WriteMode::Overwrite, &[("mesh", &mesh)], Some(&opts)).unwrap();
        let back = read_file(&path, None, None).unwrap();
        assert_eq!(back.meshes["mesh"].group_names(), vec!["left".to_string()]);
        assert_eq!(back.meshes["mesh"].group_elements("left").iter().count(), 1);
        assert!(back.meshes["mesh"].field("group_left", None).is_none());

        // No manifest: explicit read conversion required.
        let path2 = dir.path().join("third.vtkhdf");
        opts.write_manifest = false;
        write_file(
            &path2,
            WriteMode::Overwrite,
            &[("mesh", &mesh)],
            Some(&opts),
        )
        .unwrap();
        let plain = read_file(&path2, None, None).unwrap();
        assert!(plain.meshes["mesh"].group_names().is_empty());
        assert!(plain.meshes["mesh"].field("group_left", None).is_some());
        let read_opts = VtkhdfReadOptions {
            cell_mask_fields: vec!["group_left".to_string()],
            cell_mask_prefix: None,
        };
        let converted = read_file(&path2, None, Some(&read_opts)).unwrap();
        assert_eq!(
            converted.meshes["mesh"].group_names(),
            vec!["left".to_string()]
        );
    }

    #[test]
    fn selection_missing_steps_and_update() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sel.vtkhdf");
        let mut mesh = me::make_imesh_2d(2);
        let mut blocks = BTreeMap::new();
        for (et, block) in mesh.blocks() {
            let n = block.len();
            blocks.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n]), vec![1.0; n])
                    .unwrap()
                    .into_shared(),
            );
        }
        mesh.update_field("pressure", FieldBase(blocks));
        for (base, steps) in [("T", [(0u64, 0.0), (1, 1.0)]), ("U", [(0, 0.0), (1, 2.0)])] {
            for (step, time) in steps {
                let name = crate::tools::timeseries::FieldKey::new(base, step, time).name();
                let mut blocks = BTreeMap::new();
                for (et, block) in mesh.blocks() {
                    let n = block.len();
                    blocks.insert(
                        *et,
                        ArrayD::from_shape_vec(IxDyn(&[n]), vec![time; n])
                            .unwrap()
                            .into_shared(),
                    );
                }
                mesh.update_field(&name, FieldBase(blocks));
            }
        }
        let report = write_file(&path, WriteMode::Overwrite, &[("mesh", &mesh)], None).unwrap();
        assert!(!report.warnings.is_empty());
        let back = read_file(&path, None, None).unwrap();
        assert_eq!(
            back.meshes["mesh"]
                .resolve_time_series("T", None)
                .unwrap()
                .1
                .len(),
            2
        );
        assert_eq!(
            back.meshes["mesh"]
                .resolve_time_series("U", None)
                .unwrap()
                .1
                .len(),
            2
        );
        let sel = FileSelection {
            meshes: BTreeMap::from([(
                "mesh".to_string(),
                MeshSelection::Fields(BTreeMap::from([(
                    "T".to_string(),
                    StepSelection::Index(-1),
                )])),
            )]),
        };
        let partial = read_file(&path, Some(&sel), None).unwrap();
        let pm = &partial.meshes["mesh"];
        assert_eq!(pm.resolve_time_series("T", None).unwrap().1.len(), 1);
        assert!(pm.field("pressure", None).is_none());

        let mut updated = partial;
        let m = updated.meshes.get_mut("mesh").unwrap();
        let last = m.resolve_time_series("T", None).unwrap().1[0].name.clone();
        let mut blocks = BTreeMap::new();
        for (et, block) in m.blocks() {
            let n = block.len();
            blocks.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n]), vec![42.0; n])
                    .unwrap()
                    .into_shared(),
            );
        }
        m.update_field(&last, FieldBase(blocks));
        write_file(&path, WriteMode::Update, &[("mesh", m)], None).unwrap();
        let reread = read_file(&path, None, None).unwrap();
        assert!(reread.meshes["mesh"].field("pressure", None).is_some());
        assert_eq!(
            reread.meshes["mesh"]
                .resolve_time_series("T", None)
                .unwrap()
                .1
                .len(),
            2
        );
        assert_eq!(
            reread.meshes["mesh"]
                .resolve_time_series("U", None)
                .unwrap()
                .1
                .len(),
            2
        );
    }

    #[test]
    fn multi_mesh_composite_roundtrip() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.vtkhdf");
        let mut mesh2 = me::make_mesh_2d_quad();
        let mut blocks = BTreeMap::new();
        for (et, block) in mesh2.blocks() {
            let n = block.len();
            blocks.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n]), vec![5.0; n])
                    .unwrap()
                    .into_shared(),
            );
        }
        mesh2.update_field("density", FieldBase(blocks));
        let mesh1 = grouped_quad_mesh();
        write_file(
            &path,
            WriteMode::Overwrite,
            &[("fluid", &mesh1), ("solid", &mesh2)],
            None,
        )
        .unwrap();
        let structure = inspect(&path, None).unwrap();
        assert_eq!(structure.meshes.len(), 2);
        let back = read_file(&path, None, None).unwrap();
        assert_eq!(back.meshes.len(), 2);
        assert!(back.meshes["solid"].field("density", None).is_some());
        let file = File::open(&path).unwrap();
        let vtk = file.group("VTKHDF").unwrap();
        assert!(vtk.group("GroupData").is_err());
        assert!(file.group("Mefikit").is_ok());
    }
}

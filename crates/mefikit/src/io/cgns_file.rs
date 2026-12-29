//! High-level multi-mesh CGNS file container.
//!
//! The low-level CGNS/HDF5 layout lives in [`super::cgns_io`]; this module adds
//! named meshes, field/step selection, metadata inspection, partial updates and
//! the manifest glue.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hdf5_metno::File;
use ndarray::Array1;

use super::cgns_io::{
    CGNS_MAPPING, CgnsBaseDim, CgnsBcLocation, CgnsGroupTarget, CgnsReadOptions, CgnsWriteOptions,
    cgns_array_to_base_map, cgns_label, cgns_name, cgns_record_component_names,
    cgns_record_components, cgns_series_support, cgns_support_from_record, children_with_label,
    collect_cgns_field_steps, find_child_with_label, find_first_child_with_label,
    grid_location_dim, manifest_grouped_node_names, pgon_section_all_referenced,
    phed_face_reference_ids, read_c1_data, read_element_range, read_element_type, read_field_name,
    read_time_metadata, read_zone_mesh, validate_cgns_name, write_base, write_coords,
    write_elements, write_fields_and_time, write_groups, write_root_attrs, write_version,
    write_zone,
};
use super::cgns_manifest::{
    CgnsGroupRecord, CgnsManifest, CgnsMeshManifest, read_manifest_for_base,
    read_manifest_from_file, write_cgns_manifest,
};
use super::container::{
    FieldInfo, FieldSupport, FileSelection, FileStructure, MeshFile, MeshInfo, MeshSelection,
    StepInfo, WriteMode, WriteReport, merge_mesh_entries, reject_unsupported_update_geometry,
    validate_field_names, validate_update_geometry, write_atomic,
};
use super::error::MefikitIOError;
use super::hdf_utils::read_index_array;
use crate::mesh::{Dimension, ElementType, UMesh};

// ── manifest options conversion ──────────────────────────────────────────────

fn options_from_manifest(manifest: &CgnsManifest) -> CgnsWriteOptions {
    let mut options = CgnsWriteOptions::default();
    for mesh in manifest.meshes.values() {
        for (group, record) in &mesh.groups {
            let target = match record {
                CgnsGroupRecord::Boundary {
                    bc_type,
                    location,
                    family,
                    ..
                } => CgnsGroupTarget::BoundaryCondition {
                    bc_type: bc_type.clone(),
                    location: if location == "Vertex" {
                        CgnsBcLocation::Vertex
                    } else {
                        CgnsBcLocation::FaceCenter
                    },
                    family: family.clone(),
                },
                CgnsGroupRecord::SubRegion { field_name, .. } => {
                    if let Some(name) = field_name {
                        CgnsGroupTarget::Field {
                            name: Some(name.clone()),
                        }
                    } else {
                        CgnsGroupTarget::SubRegion
                    }
                }
                CgnsGroupRecord::Family { bc_type, .. } => CgnsGroupTarget::Family {
                    bc_type: bc_type.clone(),
                },
                _ => continue,
            };
            options.groups.insert(group.clone(), target);
        }
    }
    options
}

fn options_from_standard_file(path: &Path) -> Result<CgnsWriteOptions, MefikitIOError> {
    let file = File::open(path)?;
    let root = file.as_group()?;
    let mut options = CgnsWriteOptions::default();
    for base_name in root.member_names()? {
        let Ok(base) = root.group(&base_name) else {
            continue;
        };
        if !cgns_label(&base).is_ok_and(|label| label == "CGNSBase_t") {
            continue;
        }
        for family in children_with_label(&base, "Family_t")? {
            let name = cgns_name(&family)?;
            let bc_type = family
                .group("FamilyBC")
                .ok()
                .and_then(|group| read_c1_data(&group).ok());
            options
                .groups
                .insert(name, CgnsGroupTarget::Family { bc_type });
        }
        for zone_name in base.member_names()? {
            let Ok(zone) = base.group(&zone_name) else {
                continue;
            };
            if !cgns_label(&zone).is_ok_and(|label| label == "Zone_t") {
                continue;
            }
            if let Some(zone_bc) = find_child_with_label(&zone, "ZoneBC_t")? {
                for bc in children_with_label(&zone_bc, "BC_t")? {
                    let name = cgns_name(&bc)?;
                    let bc_type = read_c1_data(&bc).unwrap_or_default();
                    let location = match bc.group("GridLocation") {
                        Ok(group) => match read_c1_data(&group)?.as_str() {
                            "Vertex" => CgnsBcLocation::Vertex,
                            _ => CgnsBcLocation::FaceCenter,
                        },
                        Err(_) => CgnsBcLocation::Vertex,
                    };
                    let family = bc
                        .group("FamilyName")
                        .ok()
                        .and_then(|group| read_c1_data(&group).ok());
                    if let Some(family_name) = &family {
                        options
                            .groups
                            .entry(family_name.clone())
                            .or_insert(CgnsGroupTarget::Family { bc_type: None });
                    }
                    options.groups.insert(
                        name,
                        CgnsGroupTarget::BoundaryCondition {
                            bc_type,
                            location,
                            family,
                        },
                    );
                }
            }
            for subregion in children_with_label(&zone, "ZoneSubRegion_t")? {
                let name = cgns_name(&subregion)?;
                let family_name = subregion
                    .group("FamilyName")
                    .ok()
                    .and_then(|group| read_c1_data(&group).ok());
                let field_target = children_with_label(&subregion, "DataArray_t")?
                    .into_iter()
                    .find_map(|node| cgns_name(&node).ok())
                    .map(|field_name| CgnsGroupTarget::Field {
                        name: Some(field_name),
                    })
                    .unwrap_or(CgnsGroupTarget::SubRegion);
                options.groups.entry(name).or_insert(field_target);
                if let Some(family_name) = family_name {
                    options
                        .groups
                        .entry(family_name)
                        .or_insert(CgnsGroupTarget::Family { bc_type: None });
                }
            }
        }
    }
    Ok(options)
}

fn read_file_internal(
    path: &Path,
    selection: Option<&FileSelection>,
    options: Option<&CgnsReadOptions>,
) -> Result<(MeshFile, Option<CgnsManifest>), MefikitIOError> {
    let file = File::open(path)?;
    let global_manifest = read_manifest_from_file(&file)?;
    let root = file.as_group()?;
    let mut meshes = BTreeMap::new();

    for base_name in root.member_names()? {
        let Ok(base) = root.group(&base_name) else {
            continue;
        };
        if !cgns_label(&base).is_ok_and(|l| l == "CGNSBase_t") {
            continue;
        }
        let base_dim = CgnsBaseDim::try_from(&base)?;
        let manifest_for_base = read_manifest_for_base(&base, global_manifest.as_ref())?;
        let manifest_meshes = manifest_for_base.as_ref();

        for zone_name in base.member_names()? {
            let Ok(zone) = base.group(&zone_name) else {
                continue;
            };
            if !cgns_label(&zone).is_ok_and(|l| l == "Zone_t") {
                continue;
            }
            let zone_cgns_name = cgns_name(&zone).unwrap_or(zone_name.clone());
            let mesh_name = manifest_for_base
                .as_ref()
                .and_then(|_| manifest_meshes.map(|_| zone_cgns_name.clone()))
                .unwrap_or(zone_cgns_name.clone());
            if let Some(sel) = selection
                && !sel.meshes.contains_key(&mesh_name)
            {
                continue;
            }
            if meshes.contains_key(&mesh_name) {
                return Err(MefikitIOError::MalformedFile(format!(
                    "CGNS file contains multiple zones named {mesh_name:?}"
                )));
            }
            let mesh_sel = selection.and_then(|s| s.meshes.get(&mesh_name));
            let time_meta = read_time_metadata(&base, &zone)?;
            let mesh = read_zone_mesh(
                &zone,
                base_dim,
                mesh_sel,
                options,
                manifest_for_base.as_ref(),
                time_meta.as_ref(),
            )?;
            meshes.insert(mesh_name, mesh);
        }
    }
    if let Some(sel) = selection
        && let Some((missing, _)) = sel.meshes.iter().find(|(n, _)| !meshes.contains_key(*n))
    {
        return Err(MefikitIOError::MalformedFile(format!(
            "CGNS file has no mesh named {missing:?}"
        )));
    }
    Ok((MeshFile { meshes }, global_manifest))
}

/// Reads a whole CGNS file.
pub fn read_file(
    path: &Path,
    selection: Option<&FileSelection>,
    options: Option<&CgnsReadOptions>,
) -> Result<MeshFile, MefikitIOError> {
    read_file_internal(path, selection, options).map(|(file, _)| file)
}

/// Reads one named mesh.
pub fn read_mesh_file(
    path: &Path,
    mesh_name: &str,
    selection: Option<&MeshSelection>,
    options: Option<&CgnsReadOptions>,
) -> Result<UMesh, MefikitIOError> {
    let structure = inspect_internal(path, options)?;
    if !structure.meshes.contains_key(mesh_name) {
        return Err(MefikitIOError::MalformedFile(format!(
            "CGNS file has no mesh named {mesh_name:?}"
        )));
    }
    if let Some(MeshSelection::Fields(fields)) = selection {
        for name in fields.keys() {
            let info = structure.fields.get(name).ok_or_else(|| {
                MefikitIOError::MalformedFile(format!("CGNS file has no field named {name:?}"))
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
        .map(|(_, mesh)| mesh)
        .ok_or_else(|| MefikitIOError::MalformedFile(format!("no mesh named {mesh_name:?}")))
}

// ── inspect ──────────────────────────────────────────────────────────────────

fn inspect_internal(
    path: &Path,
    options: Option<&CgnsReadOptions>,
) -> Result<FileStructure, MefikitIOError> {
    let file = File::open(path)?;
    let global_manifest = read_manifest_from_file(&file)?;
    let root = file.as_group()?;
    let mut structure = FileStructure::default();

    for base_name in root.member_names()? {
        let Ok(base) = root.group(&base_name) else {
            continue;
        };
        if !cgns_label(&base).is_ok_and(|l| l == "CGNSBase_t") {
            continue;
        }
        let base_dim = CgnsBaseDim::try_from(&base)?;
        let manifest_for_base = read_manifest_for_base(&base, global_manifest.as_ref())?;
        let cell_dim =
            Dimension::try_from(base_dim.cell_dim as u8).map_err(MefikitIOError::Parse)?;

        for zone_name in base.member_names()? {
            let Ok(zone) = base.group(&zone_name) else {
                continue;
            };
            if !cgns_label(&zone).is_ok_and(|l| l == "Zone_t") {
                continue;
            }
            let mesh_name = cgns_name(&zone).unwrap_or(zone_name.clone());
            let gc = find_first_child_with_label(&zone, "GridCoordinates_t")?;
            let first_coord = gc.group("CoordinateX")?;
            let num_nodes = first_coord.dataset(" data")?.shape().iter().product();

            let mut element_types = BTreeMap::new();
            let mut unsupported = Vec::new();
            let mut element_sections: Vec<(usize, usize, Dimension)> = Vec::new();
            let mut num_cells = 0usize;
            let omit_synthetic_faces = manifest_for_base
                .as_ref()
                .is_some_and(|m| m.synthetic_polyhedron_faces);
            let detect_synthetic_faces = manifest_for_base.is_none();
            let phed_face_refs = if detect_synthetic_faces {
                phed_face_reference_ids(&zone)?
            } else {
                BTreeSet::new()
            };
            for section in children_with_label(&zone, "Elements_t")? {
                let code = read_element_type(&section)?;
                let mapped = CGNS_MAPPING.to_element(code as u32).ok();
                let range = read_element_range(&section)?;
                let synthetic_ngon = detect_synthetic_faces
                    && mapped == Some(ElementType::PGON)
                    && pgon_section_all_referenced(range, &phed_face_refs);
                if (omit_synthetic_faces || synthetic_ngon) && mapped == Some(ElementType::PGON) {
                    continue;
                }
                let count = (range[1] - range[0] + 1).max(0) as usize;
                num_cells += count;
                match mapped {
                    Some(et) => {
                        *element_types.entry(et.name().to_string()).or_insert(0) += count;
                        if range[0] > 0 && range[1] >= range[0] {
                            element_sections.push((
                                (range[0] - 1) as usize,
                                (range[1] - 1) as usize,
                                et.dimension(),
                            ));
                        }
                    }
                    None => unsupported.push(format!("CGNS_{code}")),
                }
            }

            let mut groups: Vec<String> = manifest_for_base
                .as_ref()
                .map(|m| m.groups.keys().cloned().collect())
                .unwrap_or_default();
            if let Some(opts) = options {
                let (manifest_boundary_nodes, manifest_subregion_nodes) = manifest_for_base
                    .as_ref()
                    .map(manifest_grouped_node_names)
                    .unwrap_or_default();
                if let Some(zone_bc) = find_child_with_label(&zone, "ZoneBC_t")? {
                    for bc in children_with_label(&zone_bc, "BC_t")? {
                        let Ok(n) = cgns_name(&bc) else {
                            continue;
                        };
                        if manifest_boundary_nodes.contains(&n) {
                            continue;
                        }
                        if opts.bc_to_groups {
                            groups.push(n);
                        }
                        if opts.families_to_groups
                            && let Some(family) = bc
                                .group("FamilyName")
                                .ok()
                                .and_then(|g| read_c1_data(&g).ok())
                        {
                            groups.push(family);
                        }
                    }
                }
                if opts.families_to_groups
                    && let Some(manifest) = manifest_for_base.as_ref()
                {
                    for record in manifest.groups.values() {
                        match record {
                            CgnsGroupRecord::Boundary {
                                family: Some(family),
                                ..
                            } => groups.push(family.clone()),
                            CgnsGroupRecord::Family { family_names, .. } => {
                                groups.extend(family_names.iter().cloned());
                            }
                            _ => {}
                        }
                    }
                }
                if opts.subregions_to_groups || opts.families_to_groups {
                    for sr in children_with_label(&zone, "ZoneSubRegion_t")? {
                        let Ok(n) = cgns_name(&sr) else {
                            continue;
                        };
                        if manifest_subregion_nodes.contains(&n) {
                            continue;
                        }
                        if opts.subregions_to_groups {
                            groups.push(n);
                        }
                        if opts.families_to_groups
                            && let Some(family) = sr
                                .group("FamilyName")
                                .ok()
                                .and_then(|g| read_c1_data(&g).ok())
                        {
                            groups.push(family);
                        }
                    }
                }
            }
            groups.sort();
            groups.dedup();
            if structure.meshes.contains_key(&mesh_name) {
                return Err(MefikitIOError::MalformedFile(format!(
                    "CGNS file contains multiple zones named {mesh_name:?}"
                )));
            }

            structure.meshes.insert(
                mesh_name.clone(),
                MeshInfo {
                    name: mesh_name.clone(),
                    space_dimension: base_dim.phys_dim,
                    num_nodes,
                    num_cells,
                    element_types,
                    unsupported_element_types: unsupported,
                    groups,
                },
            );

            let time_meta = read_time_metadata(&base, &zone)?;
            let field_meta =
                collect_cgns_field_steps(&zone, time_meta.as_ref(), manifest_for_base.as_ref())?;
            let array_to_base = cgns_array_to_base_map(manifest_for_base.as_ref());
            for solution in children_with_label(&zone, "FlowSolution_t")? {
                let sol_name = cgns_name(&solution)?;
                let location = match solution.group("GridLocation") {
                    Ok(g) => read_c1_data(&g).unwrap_or_else(|_| "Vertex".to_string()),
                    Err(_) => "Vertex".to_string(),
                };
                let point_list: Option<Vec<usize>> = match solution.group("PointList") {
                    Ok(g) => Some(
                        read_index_array(&g)?
                            .into_iter()
                            .filter(|&v| v >= 1)
                            .map(|v| (v - 1) as usize)
                            .collect(),
                    ),
                    Err(_) => None,
                };
                let tp_ref = time_meta
                    .as_ref()
                    .and_then(|tm| tm.by_name.get(&sol_name).cloned());

                let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
                for data_array in children_with_label(&solution, "DataArray_t")? {
                    let name = cgns_name(&data_array)?;
                    let shape = data_array.dataset(" data")?.shape().to_vec();
                    shapes.insert(name, shape);
                }
                let mut processed: BTreeSet<String> = BTreeSet::new();

                if let Some(m) = manifest_for_base.as_ref() {
                    for (base_name, rec) in &m.fields {
                        let component_names = cgns_record_component_names(base_name, rec);
                        if !component_names.iter().any(|name| shapes.contains_key(name)) {
                            continue;
                        }
                        for name in &component_names {
                            if shapes.contains_key(name) {
                                processed.insert(name.clone());
                            }
                        }
                        let support = cgns_support_from_record(rec.support)?;
                        let components = cgns_record_components(rec);
                        let field_name = read_field_name(
                            base_name,
                            tp_ref.as_ref(),
                            manifest_for_base.as_ref(),
                            cgns_series_support(support),
                            &field_meta,
                        );
                        let key = crate::tools::timeseries::FieldKey::parse(&field_name)
                            .map(|k| k.base)
                            .unwrap_or_else(|| field_name.clone());
                        let meta = field_meta.get(base_name);
                        let is_series = meta.is_some_and(|m| m.is_series);
                        let steps: Vec<StepInfo> = meta
                            .map(|m| {
                                m.steps
                                    .iter()
                                    .enumerate()
                                    .map(|(index, step)| StepInfo {
                                        index,
                                        time: step.time,
                                        substep: step.point.substep,
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        structure
                            .fields
                            .entry(key.clone())
                            .or_insert_with(|| FieldInfo {
                                name: key,
                                mesh_name: mesh_name.clone(),
                                support,
                                components,
                                is_series,
                                steps,
                            });
                    }
                }

                for (name, shape) in &shapes {
                    if processed.contains(name) || array_to_base.contains_key(name) {
                        continue;
                    }
                    let support = if location == "Vertex" {
                        FieldSupport::Nodes
                    } else if location == "CellCenter" {
                        if let Some(list) = point_list.as_deref() {
                            let mut dims = list.iter().filter_map(|global| {
                                element_sections.iter().find_map(|(start, end, dim)| {
                                    (*start <= *global && *global <= *end).then_some(*dim)
                                })
                            });
                            let Some(first) = dims.next() else {
                                continue;
                            };
                            if !dims.all(|dim| dim == first) {
                                continue;
                            }
                            FieldSupport::Cells(first)
                        } else {
                            FieldSupport::Cells(cell_dim)
                        }
                    } else if let Some(dim) = grid_location_dim(&location, cell_dim) {
                        FieldSupport::Cells(dim)
                    } else {
                        continue;
                    };
                    let components: usize = shape.iter().skip(1).product::<usize>().max(1);
                    let field_name = read_field_name(
                        name,
                        tp_ref.as_ref(),
                        manifest_for_base.as_ref(),
                        cgns_series_support(support),
                        &field_meta,
                    );
                    let key = crate::tools::timeseries::FieldKey::parse(&field_name)
                        .map(|k| k.base)
                        .unwrap_or_else(|| field_name.clone());
                    let meta = field_meta.get(name);
                    let is_series = meta.is_some_and(|m| m.is_series);
                    let steps: Vec<StepInfo> = meta
                        .map(|m| {
                            m.steps
                                .iter()
                                .enumerate()
                                .map(|(index, step)| StepInfo {
                                    index,
                                    time: step.time,
                                    substep: step.point.substep,
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    structure
                        .fields
                        .entry(key.clone())
                        .or_insert_with(|| FieldInfo {
                            name: key,
                            mesh_name: mesh_name.clone(),
                            support,
                            components,
                            is_series,
                            steps,
                        });
                }
            }
        }
    }
    Ok(structure)
}

/// Inspects a CGNS file without loading coordinates or field arrays.
pub fn inspect(
    path: &Path,
    options: Option<&CgnsReadOptions>,
) -> Result<FileStructure, MefikitIOError> {
    inspect_internal(path, options)
}

fn write_cgns_fresh(
    path: &Path,
    meshes: &[(&str, &UMesh)],
    options: &CgnsWriteOptions,
) -> Result<WriteReport, MefikitIOError> {
    validate_field_names(meshes)?;
    let file = File::create(path)?;
    write_root_attrs(&file)?;
    {
        let mut fmt = [0i8; 15];
        for (i, &b) in b"IEEE_LITTLE_32".iter().enumerate() {
            fmt[i] = b as i8;
        }
        file.new_dataset::<i8>()
            .shape([15])
            .create(" format")?
            .write(&Array1::from(fmt.to_vec()))?;
    }
    {
        let mut ver = [0i8; 33];
        for (i, &b) in b"HDF5 Version 1.10.6".iter().enumerate() {
            ver[i] = b as i8;
        }
        file.new_dataset::<i8>()
            .shape([33])
            .create(" hdf5version")?
            .write(&Array1::from(ver.to_vec()))?;
    }
    write_version(&file)?;

    let mut manifest = CgnsManifest::default();
    let mut report = WriteReport::default();
    for &(mesh_name, mesh) in meshes {
        let view = mesh.view();
        validate_cgns_name(mesh_name)?;
        let top_dim = view.topological_dimension().unwrap_or(Dimension::D3);
        let cell_dim = u8::from(top_dim) as i32;
        let phys_dim = view.space_dimension() as i32;
        if phys_dim == 0 || phys_dim > 3 || cell_dim > phys_dim {
            return Err(MefikitIOError::InvalidMesh(format!(
                "CGNS cannot store a {}D mesh in {}D coordinates",
                cell_dim, phys_dim
            )));
        }
        let base = write_base(&file, mesh_name, cell_dim, phys_dim)?;
        let n_cells = view.num_elements_of_dim(top_dim);
        let n_vertices = view.coords().nrows();
        let zone = write_zone(&base, mesh_name, n_vertices, n_cells)?;
        write_coords(&zone, &view)?;
        let synthetic_polyhedron_faces = write_elements(&zone, &view)?;
        let mut mesh_manifest = CgnsMeshManifest {
            synthetic_polyhedron_faces,
            ..Default::default()
        };
        write_fields_and_time(
            &base,
            &zone,
            &view,
            options,
            &mut mesh_manifest,
            &mut report,
        )?;
        write_groups(
            &base,
            &zone,
            &view,
            options,
            &mut mesh_manifest,
            &mut report,
        )?;
        manifest.meshes.insert(mesh_name.to_string(), mesh_manifest);
    }
    if options.write_manifest {
        let root = file.as_group()?;
        for name in root.member_names()? {
            if let Ok(base) = root.group(&name)
                && cgns_label(&base).is_ok_and(|l| l == "CGNSBase_t")
            {
                write_cgns_manifest(&base, &manifest)?;
            }
        }
    }
    Ok(report)
}

fn merge_update_options(
    manifest_options: CgnsWriteOptions,
    explicit: Option<&CgnsWriteOptions>,
) -> CgnsWriteOptions {
    match explicit {
        None => manifest_options,
        Some(explicit) => {
            let mut groups = manifest_options.groups;
            groups.extend(explicit.groups.clone());
            CgnsWriteOptions {
                timeline: explicit.timeline.clone(),
                default_group: explicit.default_group.clone(),
                groups,
                write_manifest: explicit.write_manifest,
            }
        }
    }
}

fn write_cgns_fresh_atomic(
    path: &Path,
    meshes: &[(&str, &UMesh)],
    options: &CgnsWriteOptions,
) -> Result<WriteReport, MefikitIOError> {
    let mut report = WriteReport::default();
    write_atomic(path, |tmp| {
        report = write_cgns_fresh(tmp, meshes, options)?;
        Ok(())
    })?;
    Ok(report)
}

fn write_cgns_update(
    path: &Path,
    meshes: &[(&str, &UMesh)],
    options: Option<&CgnsWriteOptions>,
) -> Result<WriteReport, MefikitIOError> {
    if !path.exists() {
        let opts = options.cloned().unwrap_or_default();
        return write_cgns_fresh_atomic(path, meshes, &opts);
    }
    let existing_structure = inspect_internal(path, None)?;
    reject_unsupported_update_geometry(&existing_structure, "CGNS")?;
    let manifest = {
        let file = File::open(path)?;
        read_manifest_from_file(&file)?
    };
    let (existing, default_options) = if manifest.is_some() {
        let (file, manifest) = read_file_internal(path, None, None)?;
        let options = manifest
            .as_ref()
            .map(options_from_manifest)
            .unwrap_or_default();
        (file, options)
    } else {
        let read_options = CgnsReadOptions {
            bc_to_groups: true,
            subregions_to_groups: true,
            families_to_groups: true,
        };
        let default_options = options_from_standard_file(path)?;
        let (file, _) = read_file_internal(path, None, Some(&read_options))?;
        (file, default_options)
    };
    let mut merged = existing;
    let opts = merge_update_options(default_options, options);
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
        let r = write_cgns_fresh(tmp, &entries, &opts)?;
        report = r;
        Ok(())
    })?;
    Ok(report)
}

/// Writes named meshes to a CGNS file.
pub fn write_file(
    path: &Path,
    mode: WriteMode,
    meshes: &[(&str, &UMesh)],
    options: Option<&CgnsWriteOptions>,
) -> Result<WriteReport, MefikitIOError> {
    let default_opts = CgnsWriteOptions::default();
    let opts = options.unwrap_or(&default_opts);
    match mode {
        WriteMode::Create => {
            if path.exists() {
                return Err(MefikitIOError::Io(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("{path:?} already exists"),
                )));
            }
            write_cgns_fresh_atomic(path, meshes, opts)
        }
        WriteMode::Overwrite => write_cgns_fresh_atomic(path, meshes, opts),
        WriteMode::Update => write_cgns_update(path, meshes, options),
    }
}

// Keep clippy quiet about test-only HDF guard import used by inline test below.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::StepSelection;
    use crate::io::hdf_utils::hdf5_test_guard;
    use crate::mesh::{ElementIds, FieldBase};
    use crate::mesh_examples as me;
    use ndarray::{ArrayD, IxDyn, arr2};

    #[test]
    fn roundtrip_cgns_node_field_and_time_series() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("case.cgns");
        let mut mesh = me::make_imesh_2d(2);
        let mut blocks = BTreeMap::new();
        for (et, block) in mesh.blocks() {
            let n = block.len();
            let values: Vec<f64> = (0..n).map(|i| i as f64 + 0.5).collect();
            blocks.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n]), values)
                    .unwrap()
                    .into_shared(),
            );
        }
        mesh.update_field("pressure", FieldBase(blocks));
        let used = mesh.used_nodes();
        let node_values = ndarray::ArrayD::from_shape_vec(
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
        assert!(structure.meshes.contains_key("fluid"));
        assert!(structure.fields.contains_key("pressure"));
    }

    fn grouped_mesh() -> UMesh {
        let coords = arr2(&[
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ])
        .into_shared();
        let mut mesh = UMesh::new(coords);
        mesh.add_regular_block(
            ElementType::QUAD4,
            arr2(&[[0usize, 1, 2, 3], [1, 4, 5, 2]]).into_shared(),
            None,
        );
        mesh.add_regular_block(
            ElementType::SEG2,
            arr2(&[[0usize, 1], [1, 4]]).into_shared(),
            None,
        );
        let mut wall = ElementIds::new();
        wall.add_block(ElementType::SEG2, vec![0]);
        mesh.add_to_group("wall", &wall);
        let mut hot = ElementIds::new();
        hot.add_block(ElementType::QUAD4, vec![1]);
        mesh.add_to_group("hot", &hot);
        mesh
    }

    #[test]
    fn group_conversions_and_manifest_inverse() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("groups.cgns");
        let mesh = grouped_mesh();
        let mut opts = CgnsWriteOptions::default();
        opts.groups.insert(
            "wall".to_string(),
            CgnsGroupTarget::BoundaryCondition {
                bc_type: "BCWall".to_string(),
                location: CgnsBcLocation::FaceCenter,
                family: None,
            },
        );
        opts.groups
            .insert("hot".to_string(), CgnsGroupTarget::SubRegion);
        write_file(&path, WriteMode::Overwrite, &[("mesh", &mesh)], Some(&opts)).unwrap();

        let back = read_file(&path, None, None).unwrap();
        let got = &back.meshes["mesh"];
        assert_eq!(got.group_names(), mesh.group_names());
        for name in mesh.group_names() {
            assert_eq!(
                got.group_elements(&name).iter().count(),
                mesh.group_elements(&name).iter().count(),
                "group {name}"
            );
        }
        // Standard nodes are present.
        let file = File::open(&path).unwrap();
        let root = file.as_group().unwrap();
        let base = root.group("mesh").unwrap();
        let zone = base.group("mesh").unwrap();
        assert!(zone.group("ZoneBC").is_ok());
        assert!(
            !children_with_label(&zone, "ZoneSubRegion_t")
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn third_party_conversions_require_explicit_read_options() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("third.cgns");
        let mesh = grouped_mesh();
        let mut opts = CgnsWriteOptions {
            write_manifest: false,
            ..Default::default()
        };
        opts.groups.insert(
            "wall".to_string(),
            CgnsGroupTarget::BoundaryCondition {
                bc_type: "BCWall".to_string(),
                location: CgnsBcLocation::FaceCenter,
                family: None,
            },
        );
        opts.groups
            .insert("hot".to_string(), CgnsGroupTarget::SubRegion);
        write_file(&path, WriteMode::Overwrite, &[("mesh", &mesh)], Some(&opts)).unwrap();
        let plain = read_file(&path, None, None).unwrap();
        assert_eq!(plain.meshes["mesh"].group_names(), Vec::<String>::new());
        let read_opts = CgnsReadOptions {
            bc_to_groups: true,
            subregions_to_groups: true,
            families_to_groups: false,
        };
        let converted = read_file(&path, None, Some(&read_opts)).unwrap();
        assert_eq!(
            converted.meshes["mesh"]
                .group_elements("wall")
                .iter()
                .count(),
            1
        );
        assert_eq!(
            converted.meshes["mesh"]
                .group_elements("hot")
                .iter()
                .count(),
            1
        );
    }

    #[test]
    fn selection_update_and_timeline_fallback() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sel.cgns");
        let mut mesh = me::make_imesh_2d(2);
        let mut pressure = BTreeMap::new();
        let mut other = BTreeMap::new();
        for (et, block) in mesh.blocks() {
            let n = block.len();
            pressure.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n]), vec![1.0; n])
                    .unwrap()
                    .into_shared(),
            );
            other.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n]), vec![7.0; n])
                    .unwrap()
                    .into_shared(),
            );
        }
        mesh.update_field("pressure", FieldBase(pressure));
        mesh.update_field("other", FieldBase(other));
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
        // CgnsManifest restores exact per-field steps/times.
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

        // Partial selection: only last step of T, no other field.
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
        assert!(pm.field("other", None).is_none());

        // Update only the selected field and preserve unloaded fields and steps.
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
        let rm = &reread.meshes["mesh"];
        assert!(rm.field("pressure", None).is_some());
        assert_eq!(rm.resolve_time_series("T", None).unwrap().1.len(), 2);
        assert_eq!(rm.resolve_time_series("U", None).unwrap().1.len(), 2);
    }

    #[test]
    fn vector_fields_and_multi_mesh_roundtrip() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.cgns");
        let mut mesh = me::make_imesh_2d(2);
        let mut blocks = BTreeMap::new();
        for (et, block) in mesh.blocks() {
            let n = block.len();
            let vals: Vec<f64> = (0..n * 3).map(|i| i as f64).collect();
            blocks.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n, 3]), vals)
                    .unwrap()
                    .into_shared(),
            );
        }
        mesh.update_field("velocity", FieldBase(blocks));
        let mut mesh2 = me::make_mesh_2d_quad();
        let mut b2 = BTreeMap::new();
        for (et, block) in mesh2.blocks() {
            let n = block.len();
            b2.insert(
                *et,
                ArrayD::from_shape_vec(IxDyn(&[n]), vec![5.0; n])
                    .unwrap()
                    .into_shared(),
            );
        }
        mesh2.update_field("density", FieldBase(b2));
        let meshes = [("fluid", &mesh), ("solid", &mesh2)];
        write_file(&path, WriteMode::Overwrite, &meshes, None).unwrap();
        let structure = inspect(&path, None).unwrap();
        assert_eq!(structure.meshes.len(), 2);
        assert_eq!(structure.fields["velocity"].components, 3);
        let back = read_file(&path, None, None).unwrap();
        assert!(back.meshes["fluid"].field("velocity", None).is_some());
        assert!(back.meshes["solid"].field("density", None).is_some());
    }
}

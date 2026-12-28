//! High-level multi-mesh MED file container.
//!
//! The low-level HDF5 layout lives in [`super::med_io`]; this module adds named
//! meshes, per-mesh fields, time steps, metadata inspection and partial access.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hdf5_metno::{File, Group};

use super::container::{
    FieldInfo, FieldStepSelection, FieldSupport, FileSelection, FileStructure, MeshFile, MeshInfo,
    MeshSelection, StepInfo, WriteMode, mesh_field_names, resolve_field_step_selection,
    validate_field_names, validate_update_geometry, write_atomic,
};
use super::error::MefikitIOError;
use super::hdf_utils::read_group_attr;
use super::med_io;
use crate::mesh::{Dimension, UMesh};

/// Reads a MED file, optionally applying a partial selection.
pub fn read_file(
    path: impl AsRef<Path>,
    selection: Option<&FileSelection>,
) -> Result<MeshFile, MefikitIOError> {
    let file = File::open(path)?;
    let structure = inspect_file_handle(&file)?;
    let mut meshes = BTreeMap::new();

    let names: Vec<String> = match selection {
        None => structure.meshes.keys().cloned().collect(),
        Some(selection) => selection.meshes.keys().cloned().collect(),
    };

    for mesh_name in names {
        let mesh_selection = selection
            .and_then(|selection| selection.meshes.get(&mesh_name))
            .cloned();
        let mesh = read_mesh_from_file(&file, &structure, &mesh_name, mesh_selection.as_ref())?;
        meshes.insert(mesh_name, mesh);
    }

    Ok(MeshFile { meshes })
}

/// Reads one named mesh from a MED file.
pub fn read_mesh_file(
    path: impl AsRef<Path>,
    mesh_name: &str,
    selection: Option<&MeshSelection>,
) -> Result<UMesh, MefikitIOError> {
    let file = File::open(path)?;
    let structure = inspect_file_handle(&file)?;
    read_mesh_from_file(&file, &structure, mesh_name, selection)
}

/// Reads MED metadata only.
pub fn inspect_file(path: impl AsRef<Path>) -> Result<FileStructure, MefikitIOError> {
    let file = File::open(path)?;
    inspect_file_handle(&file)
}

/// Writes named meshes without taking ownership of them.
pub fn write_named_meshes(
    path: impl AsRef<Path>,
    mode: WriteMode,
    meshes: &[(&str, &UMesh)],
) -> Result<(), MefikitIOError> {
    validate_field_names(meshes)?;
    for &(mesh_name, mesh) in meshes {
        med_io::validate_med_names(mesh_name, &mesh.view())?;
        super::validate_field_coverage(&mesh.view())?;
    }
    let path = path.as_ref();
    match mode {
        WriteMode::Create => {
            if path.exists() {
                return Err(MefikitIOError::Io(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("{path:?} already exists"),
                )));
            }
            write_med_fresh(path, meshes)
        }
        WriteMode::Overwrite => write_med_fresh(path, meshes),
        WriteMode::Update => {
            if !path.exists() {
                return write_med_fresh(path, meshes);
            }
            write_atomic(path, |tmp| {
                std::fs::copy(path, tmp)?;
                let file = File::open_rw(tmp)?;
                if file.group("INFOS_GENERALES").is_err() {
                    med_io::write_general_info(&file)?;
                }
                if file.group("ENS_MAA").is_ok() {
                    let structure = inspect_file_handle(&file)?;
                    validate_update_field_names(meshes, &structure)?;
                    let mut merged_meshes = Vec::with_capacity(meshes.len());
                    for &(mesh_name, mesh) in meshes {
                        if let Some(info) = structure.meshes.get(mesh_name) {
                            if !info.unsupported_element_types.is_empty() {
                                return Err(MefikitIOError::InvalidMesh(format!(
                                    "cannot update mesh {mesh_name:?}: the existing file contains \
                                     unsupported element type(s) {:?}; update mode would delete them",
                                    info.unsupported_element_types
                                )));
                            }
                            let existing = med_io::read_mesh_base(&file, mesh_name)?;
                            validate_update_geometry(&existing, mesh, mesh_name)?;
                            let mut merged = mesh.clone();
                            let incoming_groups: BTreeSet<String> =
                                merged.group_names().into_iter().collect();
                            for group_name in existing.group_names() {
                                if !incoming_groups.contains(&group_name) {
                                    merged.add_to_group(
                                        &group_name,
                                        &existing.group_elements(&group_name),
                                    );
                                }
                            }
                            merged_meshes.push((mesh_name.to_string(), merged));
                        } else {
                            merged_meshes.push((mesh_name.to_string(), mesh.clone()));
                        }
                    }
                    let merged_refs: Vec<(&str, &UMesh)> = merged_meshes
                        .iter()
                        .map(|(name, mesh)| (name.as_str(), mesh))
                        .collect();
                    return write_meshes(&file, &merged_refs);
                }
                write_meshes(&file, meshes)
            })
        }
    }
}

fn write_med_fresh(path: &Path, meshes: &[(&str, &UMesh)]) -> Result<(), MefikitIOError> {
    write_atomic(path, |tmp| {
        let file = File::create(tmp)?;
        med_io::write_general_info(&file)?;
        write_meshes(&file, meshes)
    })
}

fn read_mesh_from_file(
    file: &File,
    structure: &FileStructure,
    mesh_name: &str,
    selection: Option<&MeshSelection>,
) -> Result<UMesh, MefikitIOError> {
    if !structure.meshes.contains_key(mesh_name) {
        return Err(MefikitIOError::MalformedFile(format!(
            "MED file has no mesh named {mesh_name:?}"
        )));
    }

    let field_steps = match selection {
        None | Some(MeshSelection::All) => None,
        Some(MeshSelection::Fields(fields)) => {
            let mut steps: BTreeMap<String, FieldStepSelection> = BTreeMap::new();
            for (field_name, step_selection) in fields {
                let info = structure.fields.get(field_name).ok_or_else(|| {
                    MefikitIOError::MalformedFile(format!(
                        "MED file has no field named {field_name:?}"
                    ))
                })?;
                if info.mesh_name != mesh_name {
                    return Err(MefikitIOError::MalformedFile(format!(
                        "field {field_name:?} belongs to mesh {:?}, not {mesh_name:?}",
                        info.mesh_name
                    )));
                }
                steps.insert(
                    field_name.clone(),
                    resolve_field_step_selection(
                        field_name,
                        info.is_series,
                        info.steps.len(),
                        Some(step_selection),
                    )?,
                );
            }
            Some(steps)
        }
    };

    let mut mesh = med_io::read_mesh_base(file, mesh_name)?;
    med_io::read_fields_named(file, mesh_name, &mut mesh, field_steps.as_ref())?;
    Ok(mesh)
}

/// Writes every mesh and its fields into an open file.
fn write_meshes(file: &File, meshes: &[(&str, &UMesh)]) -> Result<(), MefikitIOError> {
    for &(mesh_name, mesh) in meshes {
        // Replace only this mesh's geometry and families; other meshes are untouched.
        if let Ok(ensemble) = file.group("ENS_MAA") {
            let _ = ensemble.unlink(mesh_name);
        }
        if let Ok(fas) = file.group("FAS") {
            let _ = fas.unlink(mesh_name);
        }
        med_io::write_mesh_named(file, mesh_name, &mesh.view())?;
        med_io::write_fields_named(file, mesh_name, &mesh.view())?;
    }
    Ok(())
}

/// Rejects field names already owned by another mesh in the target file.
fn validate_update_field_names(
    meshes: &[(&str, &UMesh)],
    structure: &FileStructure,
) -> Result<(), MefikitIOError> {
    for &(mesh_name, mesh) in meshes {
        for (field_name, support) in mesh_field_names(mesh) {
            let Some(info) = structure.fields.get(&field_name) else {
                continue;
            };
            if info.mesh_name != mesh_name {
                return Err(MefikitIOError::InvalidMesh(format!(
                    "field name {field_name:?} belongs to mesh {:?} in the target file and \
                     cannot be written on mesh {mesh_name:?}; MED field names are file-global",
                    info.mesh_name
                )));
            }
            if info.support != support {
                let file_kind = match info.support {
                    FieldSupport::Nodes => "node field",
                    FieldSupport::Cells(_) => "cell field",
                };
                let mesh_kind = match support {
                    FieldSupport::Nodes => "node field",
                    FieldSupport::Cells(_) => "cell field",
                };
                return Err(MefikitIOError::InvalidMesh(format!(
                    "field name {field_name:?} is a {file_kind} in the target file (support \
                     {:?}) but a {mesh_kind} on mesh {mesh_name:?} (support {support:?})",
                    info.support
                )));
            }
        }
    }
    Ok(())
}

fn inspect_file_handle(file: &File) -> Result<FileStructure, MefikitIOError> {
    let ensemble = file.group("ENS_MAA")?;
    let fas_root = file.group("FAS").ok();
    let mut structure = FileStructure::default();

    for mesh_name in ensemble.member_names()? {
        let med_mesh = ensemble.group(&mesh_name)?;
        let space_dimension = med_io::read_space_dimension(&med_mesh, &mesh_name)?;
        let data_level = mesh_data_level(&med_mesh)?;
        let num_nodes = match data_level.group("NOE").and_then(|noe| noe.dataset("COO")) {
            Ok(ds) => ds.shape().iter().product::<usize>() / space_dimension.max(1),
            Err(_) => 0,
        };

        let mut element_types = BTreeMap::new();
        let mut unsupported_element_types = Vec::new();
        let mut num_cells = 0usize;
        if let Ok(mai) = data_level.group("MAI") {
            for type_name in mai.member_names()? {
                let count = element_count(&mai, &type_name)?;
                num_cells += count;
                if let Some(et) = med_io::med_name_to_element_type(&type_name) {
                    element_types.insert(et.name().to_string(), count);
                } else {
                    unsupported_element_types.push(type_name);
                }
            }
        }

        let mut groups = BTreeSet::new();
        if let Some(root) = &fas_root {
            // `UMesh` only carries element groups; node families are not loaded.
            let (_node_fams, elem_fams) = med_io::read_fas(root, &mesh_name)?;
            for names in elem_fams.values() {
                groups.extend(names.iter().cloned());
            }
        }

        structure.meshes.insert(
            mesh_name.clone(),
            MeshInfo {
                name: mesh_name.clone(),
                space_dimension,
                num_nodes,
                num_cells,
                element_types,
                unsupported_element_types,
                groups: groups.into_iter().collect(),
            },
        );
    }

    let Ok(cha) = file.group("CHA") else {
        return Ok(structure);
    };
    for field_name in cha.member_names().unwrap_or_default() {
        let field_grp = cha.group(&field_name)?;
        let mesh_name = read_group_attr(&field_grp, "MAI")
            .unwrap_or_default()
            .trim()
            .to_string();
        let components = med_io::read_optional_attr::<i64>(&field_grp, "NCO").unwrap_or(1) as usize;

        let mut steps = Vec::new();
        for (file_index, step_name) in field_grp
            .member_names()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            let Ok(step_grp) = field_grp.group(&step_name) else {
                continue;
            };
            let iteration = med_io::read_optional_attr::<i64>(&step_grp, "NDT").unwrap_or(-1);
            let order = med_io::read_optional_attr::<i64>(&step_grp, "NOR").unwrap_or(-1);
            let time = med_io::read_optional_attr::<f64>(&step_grp, "PDT").unwrap_or(0.0);
            steps.push((iteration, order, file_index, time));
        }
        steps.sort_by_key(|(iteration, order, file_index, _)| (*iteration, *order, *file_index));
        let labels: Vec<(i64, i64)> = steps
            .iter()
            .map(|(iteration, order, _, _)| (*iteration, *order))
            .collect();
        let is_series = med_io::med_field_is_series(&labels);
        let steps: Vec<StepInfo> = if is_series {
            steps
                .into_iter()
                .enumerate()
                .map(|(index, (_iteration, order, _file_index, time))| StepInfo {
                    index,
                    time,
                    substep: u64::try_from(order).ok(),
                })
                .collect()
        } else {
            Vec::new()
        };

        let support = if med_io::field_has_node_support(&field_grp) {
            FieldSupport::Nodes
        } else if let Some(dim) = field_dimension(&field_grp) {
            FieldSupport::Cells(dim)
        } else {
            continue;
        };
        structure.fields.insert(
            field_name.clone(),
            FieldInfo {
                name: field_name,
                mesh_name,
                support,
                components,
                is_series,
                steps,
            },
        );
    }

    Ok(structure)
}

fn mesh_data_level(med_mesh: &Group) -> Result<Group, MefikitIOError> {
    if med_mesh.group("NOE").is_ok() {
        return Ok(med_mesh.clone());
    }
    let steps = med_mesh.member_names()?;
    let Some(step) = steps.first() else {
        return Err(MefikitIOError::MalformedFile(
            "No time-step groups found in mesh".into(),
        ));
    };
    Ok(med_mesh.group(step)?)
}

fn element_count(mai: &Group, type_name: &str) -> Result<usize, MefikitIOError> {
    let group = mai.group(type_name)?;
    if let Ok(ifn) = group.dataset("IFN") {
        return Ok(ifn.shape().iter().product::<usize>().saturating_sub(1));
    }
    if let Ok(inn) = group.dataset("INN") {
        return Ok(inn.shape().iter().product::<usize>().saturating_sub(1));
    }
    let nod = group.dataset("NOD")?;
    let n_nodes = nod.shape().iter().product::<usize>();
    match med_type_num_nodes(type_name) {
        Some(nodes_per_cell) if nodes_per_cell > 0 => Ok(n_nodes / nodes_per_cell),
        _ => Ok(n_nodes),
    }
}

/// Node count for MED element type names, including types mefikit cannot read.
fn med_type_num_nodes(name: &str) -> Option<usize> {
    med_io::med_name_to_element_type(name)
        .and_then(|element_type| element_type.num_nodes())
        .or(match name {
            "PY5" => Some(5),
            "P13" => Some(13),
            "H20" => Some(20),
            "H27" => Some(27),
            _ => None,
        })
}

fn field_dimension(field_grp: &Group) -> Option<Dimension> {
    for step_name in field_grp.member_names().ok()? {
        let Ok(step_grp) = field_grp.group(&step_name) else {
            continue;
        };
        for member in step_grp.member_names().ok()? {
            if let Some(med_type) = member.strip_prefix("MAI.")
                && let Some(et) = med_io::med_name_to_element_type(med_type)
            {
                return Some(et.dimension());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::StepSelection;
    use crate::io::hdf_utils::hdf5_test_guard;
    use crate::mesh::{ElementIds, ElementType, FieldArcD};
    use crate::mesh_examples as me;
    use crate::tools::timeseries::FieldKey;
    use ndarray as nd;

    fn set_field(mesh: &mut UMesh, element_type: ElementType, name: &str, data: nd::ArrayD<f64>) {
        let field = FieldArcD::new(BTreeMap::from([(element_type, data.into_shared())]));
        mesh.update_field(name, field);
    }

    fn make_3d_mesh() -> UMesh {
        let mut mesh = me::make_imesh_3d(1);
        set_field(
            &mut mesh,
            ElementType::HEX8,
            "pressure",
            nd::arr1(&[3.0]).into_dyn(),
        );
        set_field(
            &mut mesh,
            ElementType::HEX8,
            "velocity",
            nd::arr2(&[[1.0, 2.0]]).into_dyn(),
        );
        for (step, time, value) in [(0u64, 0.0, 1.0), (1, 0.5, 2.0)] {
            let name = FieldKey::new("T", step, time).name();
            set_field(
                &mut mesh,
                ElementType::HEX8,
                &name,
                nd::arr1(&[value]).into_dyn(),
            );
        }
        let mut wall = ElementIds::new();
        wall.add_block(ElementType::HEX8, vec![0]);
        mesh.add_to_group("wall", &wall);
        mesh
    }

    fn make_2d_mesh() -> UMesh {
        let mut mesh = me::make_mesh_2d_quad();
        set_field(
            &mut mesh,
            ElementType::QUAD4,
            "density",
            nd::arr1(&[5.0]).into_dyn(),
        );
        let mut boundary = ElementIds::new();
        boundary.add_block(ElementType::QUAD4, vec![0]);
        mesh.add_to_group("boundary", &boundary);
        mesh
    }

    fn make_container() -> MeshFile {
        MeshFile {
            meshes: BTreeMap::from([
                ("fluid".to_string(), make_3d_mesh()),
                ("solid".to_string(), make_2d_mesh()),
            ]),
        }
    }

    fn write_temp(container: &MeshFile) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("container.med");
        container.write(&path, WriteMode::Overwrite, None).unwrap();
        (dir, path)
    }

    #[test]
    fn inspect_reports_meshes_fields_and_steps() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);

        let structure = MeshFile::inspect(&path, None).unwrap();

        let fluid = &structure.meshes["fluid"];
        assert_eq!(fluid.space_dimension, 3);
        assert_eq!(fluid.num_nodes, 8);
        assert_eq!(fluid.num_cells, 1);
        assert_eq!(
            fluid.element_types,
            BTreeMap::from([("HEX8".to_string(), 1)])
        );
        assert!(fluid.unsupported_element_types.is_empty());
        assert_eq!(fluid.groups, vec!["wall".to_string()]);

        let solid = &structure.meshes["solid"];
        assert_eq!(solid.space_dimension, 2);
        assert_eq!(solid.num_nodes, 4);
        assert_eq!(solid.groups, vec!["boundary".to_string()]);

        let temperature = &structure.fields["T"];
        assert_eq!(temperature.mesh_name, "fluid");
        assert_eq!(temperature.support, FieldSupport::Cells(Dimension::D3));
        assert_eq!(temperature.components, 1);
        assert!(temperature.is_series);
        assert_eq!(temperature.steps.len(), 2);
        assert_eq!(temperature.steps[0].index, 0);
        assert_eq!(temperature.steps[0].time, 0.0);
        assert_eq!(temperature.steps[1].index, 1);
        assert_eq!(temperature.steps[1].time, 0.5);

        let velocity = &structure.fields["velocity"];
        assert_eq!(velocity.components, 2);
        assert!(!velocity.is_series);
        assert!(velocity.steps.is_empty());

        let density = &structure.fields["density"];
        assert_eq!(density.mesh_name, "solid");
        assert_eq!(density.support, FieldSupport::Cells(Dimension::D2));
    }

    #[test]
    fn dda_fields_are_ignored() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);

        {
            let file = File::open_rw(&path).unwrap();
            let dda = file.create_group("DDA").unwrap();
            let cha = file.group("CHA").unwrap();
            let pressure = cha.group("pressure").unwrap();
            pressure.copy_to(&dda, "pressure").unwrap();
            pressure.copy_to(&dda, "ghost").unwrap();
        }

        let structure = MeshFile::inspect(&path, None).unwrap();
        assert!(structure.fields.contains_key("pressure"));
        assert!(!structure.fields.contains_key("ghost"));

        let mut loaded = MeshFile::read(&path, None, None).unwrap();
        assert!(
            loaded.meshes["fluid"]
                .field("pressure", Some(Dimension::D3))
                .is_some()
        );
        assert!(
            loaded.meshes["fluid"]
                .field("ghost", Some(Dimension::D3))
                .is_none()
        );

        set_field(
            loaded.meshes.get_mut("fluid").unwrap(),
            ElementType::HEX8,
            "pressure",
            nd::arr1(&[9.0]).into_dyn(),
        );
        loaded.write(&path, WriteMode::Update, None).unwrap();

        let reread = MeshFile::read(&path, None, None).unwrap();
        assert_eq!(
            reread.meshes["fluid"]
                .field("pressure", Some(Dimension::D3))
                .unwrap()
                .0[&ElementType::HEX8],
            nd::arr1(&[9.0]).into_dyn()
        );
        assert!(
            reread.meshes["fluid"]
                .field("ghost", Some(Dimension::D3))
                .is_none()
        );

        let file = File::open(&path).unwrap();
        assert!(file.group("DDA").is_ok());
    }

    #[test]
    fn read_all_meshes_and_fields() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);

        let loaded = MeshFile::read(&path, None, None).unwrap();
        assert_eq!(loaded.meshes.keys().collect::<Vec<_>>(), ["fluid", "solid"]);

        let fluid = &loaded.meshes["fluid"];
        assert_eq!(fluid.num_elements(), 1);
        assert!(fluid.has_group("wall"));
        let pressure = fluid.field("pressure", Some(Dimension::D3)).unwrap();
        assert_eq!(pressure.0[&ElementType::HEX8], nd::arr1(&[3.0]).into_dyn());
        let velocity = fluid.field("velocity", Some(Dimension::D3)).unwrap();
        assert_eq!(
            velocity.0[&ElementType::HEX8],
            nd::arr2(&[[1.0, 2.0]]).into_dyn()
        );

        let (_, steps) = fluid.resolve_time_series("T", Some(Dimension::D3)).unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].time, 0.0);
        assert_eq!(steps[1].time, 0.5);
    }

    #[test]
    fn read_selection_selects_meshes_fields_and_steps() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);

        let selection = FileSelection {
            meshes: BTreeMap::from([(
                "fluid".to_string(),
                MeshSelection::Fields(BTreeMap::from([
                    ("T".to_string(), StepSelection::Index(-1)),
                    ("pressure".to_string(), StepSelection::All),
                ])),
            )]),
        };
        let loaded = MeshFile::read(&path, Some(&selection), None).unwrap();
        assert_eq!(loaded.meshes.keys().collect::<Vec<_>>(), ["fluid"]);
        let fluid = &loaded.meshes["fluid"];
        assert!(fluid.field("pressure", Some(Dimension::D3)).is_some());
        assert!(fluid.field("velocity", Some(Dimension::D3)).is_none());
        let (_, steps) = fluid.resolve_time_series("T", Some(Dimension::D3)).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].time, 0.5);

        let selection = FileSelection {
            meshes: BTreeMap::from([("fluid".to_string(), MeshSelection::Fields(BTreeMap::new()))]),
        };
        let loaded = MeshFile::read(&path, Some(&selection), None).unwrap();
        let fluid = &loaded.meshes["fluid"];
        assert_eq!(fluid.num_elements(), 1);
        assert!(fluid.has_group("wall"));
        assert_eq!(fluid.fields().count(), 0);

        let selection = FileSelection {
            meshes: BTreeMap::from([(
                "fluid".to_string(),
                MeshSelection::Fields(BTreeMap::from([(
                    "T".to_string(),
                    StepSelection::Indices(vec![-2, -1]),
                )])),
            )]),
        };
        let loaded = MeshFile::read(&path, Some(&selection), None).unwrap();
        let (_, steps) = loaded.meshes["fluid"]
            .resolve_time_series("T", Some(Dimension::D3))
            .unwrap();
        assert_eq!(steps.len(), 2);

        let loaded = MeshFile::read(&path, Some(&FileSelection::default()), None).unwrap();
        assert!(loaded.meshes.is_empty());
    }

    #[test]
    fn read_rejects_invalid_selections() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);

        let unknown_mesh = FileSelection {
            meshes: BTreeMap::from([("nope".to_string(), MeshSelection::All)]),
        };
        assert!(MeshFile::read(&path, Some(&unknown_mesh), None).is_err());

        let unknown_field = FileSelection {
            meshes: BTreeMap::from([(
                "fluid".to_string(),
                MeshSelection::Fields(BTreeMap::from([(
                    "density".to_string(),
                    StepSelection::All,
                )])),
            )]),
        };
        assert!(MeshFile::read(&path, Some(&unknown_field), None).is_err());

        let wrong_mesh = FileSelection {
            meshes: BTreeMap::from([(
                "solid".to_string(),
                MeshSelection::Fields(BTreeMap::from([(
                    "density".to_string(),
                    StepSelection::Index(1),
                )])),
            )]),
        };
        assert!(MeshFile::read(&path, Some(&wrong_mesh), None).is_err());
    }

    #[test]
    fn read_mesh_loads_one_mesh() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);

        let fluid = MeshFile::read_mesh(&path, "fluid", None, None).unwrap();
        assert_eq!(fluid.num_elements(), 1);
        assert!(fluid.field("pressure", Some(Dimension::D3)).is_some());

        let solid_only = MeshFile::read_mesh(
            &path,
            "solid",
            Some(&MeshSelection::Fields(BTreeMap::new())),
            None,
        )
        .unwrap();
        assert_eq!(solid_only.num_elements(), 1);
        assert_eq!(solid_only.fields().count(), 0);
        assert!(solid_only.has_group("boundary"));
    }

    #[test]
    fn update_writes_only_loaded_entries() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);

        let selection = FileSelection {
            meshes: BTreeMap::from([(
                "solid".to_string(),
                MeshSelection::Fields(BTreeMap::from([(
                    "density".to_string(),
                    StepSelection::All,
                )])),
            )]),
        };
        let mut loaded = MeshFile::read(&path, Some(&selection), None).unwrap();
        let solid = loaded.meshes.get_mut("solid").unwrap();
        set_field(
            solid,
            ElementType::QUAD4,
            "density",
            nd::arr1(&[9.0]).into_dyn(),
        );
        loaded.write(&path, WriteMode::Update, None).unwrap();

        let reread = MeshFile::read(&path, None, None).unwrap();
        let density = reread.meshes["solid"]
            .field("density", Some(Dimension::D2))
            .unwrap();
        assert_eq!(density.0[&ElementType::QUAD4], nd::arr1(&[9.0]).into_dyn());
        let fluid = &reread.meshes["fluid"];
        assert!(fluid.field("pressure", Some(Dimension::D3)).is_some());
        let (_, steps) = fluid.resolve_time_series("T", Some(Dimension::D3)).unwrap();
        assert_eq!(steps.len(), 2);
    }

    #[test]
    fn update_rejects_node_field_over_vertex_cell_field() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clash.med");

        let mut vertex_mesh =
            UMesh::new(nd::arr2(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]).into_shared());
        vertex_mesh.add_regular_block(ElementType::VERTEX, nd::arr2(&[[0], [1]]).to_shared(), None);
        set_field(
            &mut vertex_mesh,
            ElementType::VERTEX,
            "p",
            nd::arr1(&[1.0, 2.0]).into_dyn(),
        );
        MeshFile {
            meshes: BTreeMap::from([("mesh".to_string(), vertex_mesh)]),
        }
        .write(&path, WriteMode::Overwrite, None)
        .unwrap();

        let mut node_mesh = me::make_mesh_2d_quad();
        node_mesh
            .set_node_field(
                "p",
                nd::arr1(&[1.0, 2.0, 3.0, 4.0]).into_dyn().into_shared(),
            )
            .unwrap();
        let container = MeshFile {
            meshes: BTreeMap::from([("mesh".to_string(), node_mesh)]),
        };
        let err = container.write(&path, WriteMode::Update, None).unwrap_err();
        assert!(
            err.to_string().contains("cell field in the target file"),
            "{err}"
        );
    }

    #[test]
    fn update_creates_missing_file() {
        let _guard = hdf5_test_guard();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new.med");
        let container = make_container();
        container.write(&path, WriteMode::Update, None).unwrap();

        let reread = MeshFile::read(&path, None, None).unwrap();
        assert_eq!(reread.meshes.len(), 2);
    }

    #[test]
    fn create_refuses_existing_file() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);
        assert!(container.write(&path, WriteMode::Create, None).is_err());
    }

    #[test]
    fn duplicate_field_names_are_rejected() {
        let _guard = hdf5_test_guard();
        let mut container = make_container();
        let solid = container.meshes.get_mut("solid").unwrap();
        set_field(
            solid,
            ElementType::QUAD4,
            "pressure",
            nd::arr1(&[7.0]).into_dyn(),
        );
        let dir = tempfile::tempdir().unwrap();
        let err = container
            .write(dir.path().join("dup.med"), WriteMode::Overwrite, None)
            .unwrap_err();
        assert!(err.to_string().contains("file-global"), "{err}");
    }

    #[test]
    fn duplicate_field_name_across_dimensions_is_rejected() {
        let _guard = hdf5_test_guard();
        let mut mesh = me::make_mesh_2d_quad();
        mesh.add_regular_block(ElementType::SEG2, nd::arr2(&[[0, 1]]).to_shared(), None);
        set_field(
            &mut mesh,
            ElementType::QUAD4,
            "p",
            nd::arr1(&[1.0]).into_dyn(),
        );
        set_field(
            &mut mesh,
            ElementType::SEG2,
            "p",
            nd::arr1(&[1.0, 2.0]).into_dyn(),
        );
        let container = MeshFile {
            meshes: BTreeMap::from([("mixed".to_string(), mesh)]),
        };
        let dir = tempfile::tempdir().unwrap();
        let err = container
            .write(dir.path().join("dup_dim.med"), WriteMode::Overwrite, None)
            .unwrap_err();
        assert!(err.to_string().contains("dimensions"), "{err}");
    }

    #[test]
    fn inspect_and_read_report_unsupported_element_types() {
        let _guard = hdf5_test_guard();
        let container = make_container();
        let (_dir, path) = write_temp(&container);

        {
            let file = File::open_rw(&path).unwrap();
            let med_mesh = file.group("ENS_MAA").unwrap().group("fluid").unwrap();
            let step_name = med_mesh.member_names().unwrap()[0].clone();
            let mai = med_mesh.group(&step_name).unwrap().group("MAI").unwrap();
            let pyramid = mai.create_group("PY5").unwrap();
            let nod: nd::Array1<i64> = nd::arr1(&[1, 2, 3, 4, 5]);
            let dataset = pyramid
                .new_dataset_builder()
                .with_data(&nod)
                .create("NOD")
                .unwrap();
            super::super::med_io::write_scalar_attr(&pyramid, "CGT", 1i64).unwrap();
            super::super::med_io::write_scalar_attr(&dataset, "CGT", 1i64).unwrap();
            super::super::med_io::write_scalar_attr(&dataset, "NBR", 1i64).unwrap();
        }

        let structure = MeshFile::inspect(&path, None).unwrap();
        let fluid = &structure.meshes["fluid"];
        assert_eq!(fluid.unsupported_element_types, vec!["PY5".to_string()]);
        assert_eq!(fluid.num_cells, 2);

        let loaded = MeshFile::read(&path, None, None).unwrap();
        assert_eq!(loaded.meshes["fluid"].num_elements(), 1);
    }
}

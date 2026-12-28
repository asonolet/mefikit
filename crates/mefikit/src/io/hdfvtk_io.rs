//! Standard VTKHDF reader and writer.
//!
//! `/VTKHDF` contains standard VTKHDF datasets only. Write-time mefikit
//! conversions are stored in an optional top-level `/Mefikit` manifest group,
//! which the VTKHDF specification explicitly allows outside `/VTKHDF`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hdf5_metno::plist::group_create::LinkCreationOrder;
use hdf5_metno::types::FixedAscii;
use hdf5_metno::{File, Group};
use ndarray::{Array1, Array2, ArrayD, Axis, IxDyn, Slice, arr1, s};

use super::cell_index::{
    BlockLayout, element_ids_from_type_local_rows, field_from_type_local_rows,
};
use super::container::{
    FieldInfo, FieldStepSelection, FieldSupport, FileSelection, FileStructure, MeshFile, MeshInfo,
    MeshSelection, StepInfo, StepSelection, WriteMode, WriteReport, resolve_field_step_selection,
    validate_field_names, validate_update_geometry, write_atomic,
};
use super::error::MefikitIOError;
use super::hdf_utils::read_group_attr;
use super::manifest::{
    FieldRecord, GroupRecord, MANIFEST_DATASET, Manifest, MeshManifest, StepRecord, SupportRecord,
    parse_optional_manifest,
};
use super::timeline::{
    FieldSpec, MissingStepFill, SeriesSupport, TimePoint, TimelinePolicy, TimelineResolution,
    collect_field_specs, has_step, resolve_timeline,
};
use super::vtk_io::VTK_MAPPING;
use crate::mesh::{Dimension, ElementIds, ElementLike, ElementType, UMesh, UMeshView};

const VTKHDF_MANIFEST_GROUP: &str = "Mefikit";

// ── options ──────────────────────────────────────────────────────────────────

/// Explicit conversion of one mefikit group to a standard VTKHDF array.
#[derive(Clone, Debug)]
pub enum VtkhdfGroupTarget {
    /// Skip the group.
    Skip,
    /// Write a 0/1 `CellData` mask array.
    CellMask {
        /// Standard dataset name (defaults to `group_<group>`).
        name: Option<String>,
    },
}

/// Options for reading VTKHDF files.
#[derive(Clone, Debug, Default)]
pub struct VtkhdfReadOptions {
    /// Convert these `CellData` mask arrays into element groups.
    pub cell_mask_fields: Vec<String>,
    /// Convert `CellData` mask arrays starting with this prefix into groups.
    pub cell_mask_prefix: Option<String>,
}

/// Options for writing VTKHDF files.
#[derive(Clone, Debug)]
pub struct VtkhdfWriteOptions {
    /// Timeline resolution policy.
    pub timeline: TimelinePolicy,
    /// Missing-step fill policy (VTKHDF writes a fill block).
    pub missing_steps: MissingStepFill,
    /// Default group conversion.
    pub default_group: VtkhdfGroupTarget,
    /// Per-group conversion overrides.
    pub groups: BTreeMap<String, VtkhdfGroupTarget>,
    /// Write the top-level `/Mefikit` manifest group.
    pub write_manifest: bool,
}

impl Default for VtkhdfWriteOptions {
    fn default() -> Self {
        Self {
            timeline: TimelinePolicy::AutoUnion,
            missing_steps: MissingStepFill::Auto,
            default_group: VtkhdfGroupTarget::Skip,
            groups: BTreeMap::new(),
            write_manifest: true,
        }
    }
}

impl VtkhdfWriteOptions {
    fn target_for(&self, name: &str) -> &VtkhdfGroupTarget {
        self.groups.get(name).unwrap_or(&self.default_group)
    }
}

fn validate_dataset_name(name: &str) -> Result<(), MefikitIOError> {
    if name.is_empty() || name.contains('/') || name == "." || name == ".." {
        return Err(MefikitIOError::Encode(format!(
            "field/group name {name:?} is not a valid VTKHDF dataset name (must be non-empty, must not be '.'/'..', and must not contain '/')"
        )));
    }
    Ok(())
}

fn write_str_attr(group: &Group, name: &str, value: &str) -> Result<(), MefikitIOError> {
    let ascii =
        FixedAscii::<32>::from_ascii(value).map_err(|e| MefikitIOError::Encode(e.to_string()))?;
    group
        .new_attr::<FixedAscii<32>>()
        .shape(())
        .create(name)?
        .write_scalar(&ascii)?;
    Ok(())
}

fn write_version(group: &Group) -> Result<(), MefikitIOError> {
    group
        .new_attr::<i64>()
        .shape([2])
        .create("Version")?
        .write(&arr1(&[2i64, 5]))?;
    Ok(())
}

// ── manifest ─────────────────────────────────────────────────────────────────

fn write_manifest(file: &File, manifest: &Manifest) -> Result<(), MefikitIOError> {
    let text = manifest.to_json()?;
    let group = file.create_group(VTKHDF_MANIFEST_GROUP)?;
    let bytes: Vec<u8> = text.bytes().collect();
    group
        .new_dataset::<u8>()
        .shape([bytes.len()])
        .create(MANIFEST_DATASET)?
        .write(&Array1::from(bytes))?;
    Ok(())
}

fn read_manifest(file: &File) -> Result<Option<Manifest>, MefikitIOError> {
    let Ok(group) = file.group(VTKHDF_MANIFEST_GROUP) else {
        return Ok(None);
    };
    let Ok(ds) = group.dataset(MANIFEST_DATASET) else {
        return Ok(None);
    };
    let bytes: Vec<u8> = ds.as_reader().read_1d::<u8>()?.to_vec();
    let text = String::from_utf8(bytes)
        .map_err(|e| MefikitIOError::MalformedFile(format!("manifest is not UTF-8: {e}")))?;
    parse_optional_manifest(Some(text))
}

fn options_from_manifest(manifest: &Manifest) -> VtkhdfWriteOptions {
    let mut options = VtkhdfWriteOptions::default();
    for mesh in manifest.meshes.values() {
        for (group, record) in &mesh.groups {
            if let GroupRecord::VtkhdfCellMask { field_name } = record {
                options.groups.insert(
                    group.clone(),
                    VtkhdfGroupTarget::CellMask {
                        name: Some(field_name.clone()),
                    },
                );
            }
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

// ── write ────────────────────────────────────────────────────────────────────

fn scatter_cell_field(
    mesh: &UMeshView,
    name: &str,
    dim: Dimension,
    layout: &BlockLayout,
    total_cells: usize,
) -> Option<ArrayD<f64>> {
    let field = mesh.field(name, Some(dim))?;
    let first = field.0.values().next()?;
    if first.ndim() == 0 {
        return None;
    }
    let trailing: Vec<usize> = first.shape()[1..].to_vec();
    let mut shape = vec![total_cells];
    shape.extend_from_slice(&trailing);
    let mut out = ArrayD::from_elem(IxDyn(&shape), f64::NAN);
    for (element_type, block) in mesh.blocks() {
        if element_type.dimension() != dim {
            continue;
        }
        let array = field.0.get(element_type)?;
        for local in 0..block.len() {
            let global = layout.type_local_to_global(*element_type, local)?;
            out.index_axis_mut(Axis(0), global)
                .assign(&array.index_axis(Axis(0), local));
        }
    }
    Some(out)
}

fn scatter_node_field(mesh: &UMeshView, name: &str) -> Option<ArrayD<f64>> {
    let view = mesh.node_field(name)?;
    if view.values.ndim() == 0 || view.values.shape()[0] != view.ids.len() {
        return None;
    }
    view.to_full_coords_support(mesh.coords().nrows(), f64::NAN)
        .ok()
}

fn flatten_field_trailing(data: ArrayD<f64>) -> Result<ArrayD<f64>, MefikitIOError> {
    if data.ndim() <= 2 {
        return Ok(data);
    }
    let rows = data.shape()[0];
    let components: usize = data.shape()[1..].iter().product();
    let standard = data.as_standard_layout().to_owned();
    Ok(standard
        .into_shape_with_order(IxDyn(&[rows, components]))?
        .into_dyn())
}

fn restore_field_trailing(
    data: ArrayD<f64>,
    trailing: &[usize],
) -> Result<ArrayD<f64>, MefikitIOError> {
    if trailing.is_empty() || data.ndim() == 0 {
        return Ok(data);
    }
    let rows = data.shape()[0];
    let mut shape = vec![rows];
    shape.extend_from_slice(trailing);
    if shape.iter().product::<usize>() != data.len() {
        return Ok(data);
    }
    let standard = data.as_standard_layout().to_owned();
    Ok(standard.into_shape_with_order(IxDyn(&shape))?.into_dyn())
}

fn write_steps_group(
    block: &Group,
    timeline: &[TimePoint],
    offsets_by_kind: &BTreeMap<(&'static str, String), Vec<i64>>,
    has_polyhedron: bool,
) -> Result<(), MefikitIOError> {
    if timeline.is_empty() {
        return Ok(());
    }
    let steps = block.create_group("Steps")?;
    steps
        .new_attr::<i64>()
        .shape(())
        .create("NSteps")?
        .write_scalar(&(timeline.len() as i64))?;
    let times: Vec<f64> = timeline.iter().map(|p| p.time).collect();
    steps
        .new_dataset::<f64>()
        .shape([times.len()])
        .create("Values")?
        .write(&Array1::from(times))?;
    steps
        .new_dataset::<i64>()
        .shape([timeline.len()])
        .create("PartOffsets")?
        .write(&Array1::from(vec![0i64; timeline.len()]))?;
    steps
        .new_dataset::<i64>()
        .shape([timeline.len()])
        .create("NumberOfParts")?
        .write(&Array1::from(vec![1i64; timeline.len()]))?;
    steps
        .new_dataset::<i64>()
        .shape([timeline.len()])
        .create("PointOffsets")?
        .write(&Array1::from(vec![0i64; timeline.len()]))?;
    let zero_rows = vec![vec![0i64]; timeline.len()];
    let flat: Vec<i64> = zero_rows.iter().flatten().copied().collect();
    steps
        .new_dataset::<i64>()
        .shape([timeline.len(), 1])
        .create("CellOffsets")?
        .write(&Array2::from_shape_vec((timeline.len(), 1), flat.clone())?)?;
    steps
        .new_dataset::<i64>()
        .shape([timeline.len(), 1])
        .create("ConnectivityIdOffsets")?
        .write(&Array2::from_shape_vec((timeline.len(), 1), flat)?)?;
    if has_polyhedron {
        for name in [
            "FaceConnectivityOffsets",
            "FaceOffsetsOffsets",
            "PolyhedronToFaceIdOffsets",
        ] {
            steps
                .new_dataset::<i64>()
                .shape([timeline.len()])
                .create(name)?
                .write(&Array1::from(vec![0i64; timeline.len()]))?;
        }
    }
    let cell_offsets = steps.create_group("CellDataOffsets")?;
    let point_offsets = steps.create_group("PointDataOffsets")?;
    for ((kind, name), offsets) in offsets_by_kind {
        let parent = if *kind == "CellData" {
            &cell_offsets
        } else {
            &point_offsets
        };
        parent
            .new_dataset::<i64>()
            .shape([offsets.len()])
            .create(name.as_str())?
            .write(&Array1::from(offsets.clone()))?;
    }
    Ok(())
}

fn write_block(
    block: &Group,
    mesh: &UMeshView,
    options: &VtkhdfWriteOptions,
    timeline_override: Option<&[TimePoint]>,
    manifest: &mut MeshManifest,
    report: &mut WriteReport,
) -> Result<(), MefikitIOError> {
    let layout = BlockLayout::new(mesh);
    let specs = collect_field_specs(mesh)?;
    let resolved = match timeline_override {
        Some(timeline) => TimelineResolution {
            timeline: timeline.to_vec(),
            warnings: Vec::new(),
        },
        None => {
            let resolved = resolve_timeline(&specs, &options.timeline)?;
            report.warnings.extend(resolved.warnings.clone());
            resolved
        }
    };
    manifest.timeline = resolved.timeline.clone();
    manifest.space_dimension = Some(mesh.space_dimension());
    let src = mesh.coords();
    let n_points = src.nrows();
    let dim = src.ncols().min(3);
    let mut coords: Array2<f64> = Array2::zeros((n_points, 3));
    coords
        .slice_mut(s![.., ..dim])
        .assign(&src.slice(s![.., ..dim]));

    let mut types: Vec<u8> = Vec::new();
    let mut offsets: Vec<i64> = vec![0];
    let mut connectivity: Vec<i64> = Vec::new();
    let mut face_connectivity: Vec<i64> = Vec::new();
    let mut face_offsets: Vec<i64> = vec![0];
    let mut polyhedron_to_faces: Vec<i64> = Vec::new();
    let mut polyhedron_offsets: Vec<i64> = vec![0];
    let mut has_polyhedron = false;
    let mut cells: Vec<(ElementType, usize)> = Vec::new();
    let mut element_types = BTreeMap::new();
    for (et, block_ref) in mesh.blocks() {
        *element_types.entry(*et).or_insert(0) += block_ref.len();
        for el in block_ref.iter(mesh.coords()) {
            let conn = el.connectivity();
            let code = VTK_MAPPING.to_code(el.element_type()).ok_or_else(|| {
                MefikitIOError::Encode(format!(
                    "Unsupported ElementType for VTKHDF: {:?}",
                    el.element_type()
                ))
            })?;
            types.push(code as u8);
            if el.element_type() == ElementType::PHED {
                has_polyhedron = true;
                let mut vertices: Vec<usize> = conn
                    .iter()
                    .copied()
                    .filter(|&node| node != usize::MAX)
                    .collect();
                vertices.sort_unstable();
                vertices.dedup();
                connectivity.extend(vertices.iter().map(|&node| node as i64));
                offsets.push(connectivity.len() as i64);
                for face in conn.split(|&node| node == usize::MAX) {
                    if face.is_empty() {
                        continue;
                    }
                    let face_id = (face_offsets.len() - 1) as i64;
                    face_connectivity.extend(face.iter().map(|&node| node as i64));
                    face_offsets.push(face_connectivity.len() as i64);
                    polyhedron_to_faces.push(face_id);
                }
                polyhedron_offsets.push(polyhedron_to_faces.len() as i64);
            } else {
                connectivity.extend(conn.iter().map(|&node| node as i64));
                offsets.push(connectivity.len() as i64);
                polyhedron_offsets.push(polyhedron_to_faces.len() as i64);
            }
            cells.push((el.element_type(), el.index()));
        }
    }
    let n_cells = types.len();

    block
        .new_attr::<FixedAscii<16>>()
        .shape(())
        .create("Type")?
        .write_scalar(
            &FixedAscii::<16>::from_ascii("UnstructuredGrid")
                .map_err(|e| MefikitIOError::Encode(e.to_string()))?,
        )?;
    write_version(block)?;

    // A temporal VTKHDF block needs one count entry per time step/partition,
    // even when the geometry is static and its offsets repeat.
    let count_len = resolved.timeline.len().max(1);
    let repeated_counts = |value: i64| Array1::from(vec![value; count_len]);
    for (name, value) in [
        ("NumberOfPoints", n_points as i64),
        ("NumberOfCells", n_cells as i64),
        ("NumberOfConnectivityIds", connectivity.len() as i64),
    ] {
        let values = repeated_counts(value);
        block
            .new_dataset::<i64>()
            .shape([count_len])
            .create(name)?
            .write(&values)?;
    }
    block
        .new_dataset::<f64>()
        .shape(coords.shape())
        .create("Points")?
        .write(&coords)?;
    block
        .new_dataset::<u8>()
        .shape([types.len()])
        .create("Types")?
        .write(&Array1::from(types))?;
    block
        .new_dataset::<i64>()
        .shape([offsets.len()])
        .create("Offsets")?
        .write(&Array1::from(offsets))?;
    block
        .new_dataset::<i64>()
        .shape([connectivity.len()])
        .create("Connectivity")?
        .write(&Array1::from(connectivity))?;
    if has_polyhedron {
        for (name, value) in [
            ("NumberOfFaces", face_offsets.len() as i64 - 1),
            (
                "NumberOfPolyhedronToFaceIds",
                polyhedron_to_faces.len() as i64,
            ),
            (
                "NumberOfFaceConnectivityIds",
                face_connectivity.len() as i64,
            ),
        ] {
            let values = repeated_counts(value);
            block
                .new_dataset::<i64>()
                .shape([count_len])
                .create(name)?
                .write(&values)?;
        }
        block
            .new_dataset::<i64>()
            .shape([face_connectivity.len()])
            .create("FaceConnectivity")?
            .write(&Array1::from(face_connectivity))?;
        block
            .new_dataset::<i64>()
            .shape([face_offsets.len()])
            .create("FaceOffsets")?
            .write(&Array1::from(face_offsets))?;
        block
            .new_dataset::<i64>()
            .shape([polyhedron_to_faces.len()])
            .create("PolyhedronToFaces")?
            .write(&Array1::from(polyhedron_to_faces))?;
        block
            .new_dataset::<i64>()
            .shape([polyhedron_offsets.len()])
            .create("PolyhedronOffsets")?
            .write(&Array1::from(polyhedron_offsets))?;
    }

    let cell_data = block.create_group("CellData")?;
    let point_data = block.create_group("PointData")?;
    let mut offsets_by_kind: BTreeMap<(&'static str, String), Vec<i64>> = BTreeMap::new();

    for spec in &specs {
        let kind: &'static str;
        let n_rows: usize;
        let static_values: Option<ArrayD<f64>>;
        match spec.support {
            SeriesSupport::Cells(dim) => {
                kind = "CellData";
                n_rows = n_cells;
                if !spec.is_series {
                    static_values = scatter_cell_field(mesh, &spec.name, dim, &layout, n_cells);
                } else {
                    static_values = None;
                }
            }
            SeriesSupport::Node => {
                kind = "PointData";
                n_rows = n_points;
                static_values = if !spec.is_series {
                    scatter_node_field(mesh, &spec.name)
                } else {
                    None
                };
            }
        }

        let parent = if kind == "CellData" {
            &cell_data
        } else {
            &point_data
        };
        if !spec.is_series {
            let Some(values) = static_values else {
                report.warnings.push(format!(
                    "VTKHDF cannot represent field {:?}; skipped",
                    spec.name
                ));
                continue;
            };
            validate_dataset_name(&spec.name)?;
            let trailing_shape = values.shape()[1..].to_vec();
            let values = flatten_field_trailing(values)?;
            let dataset = parent
                .new_dataset::<f64>()
                .shape(values.shape())
                .create(spec.name.as_str())?;
            dataset.write(&values)?;
            manifest.fields.insert(
                spec.name.clone(),
                FieldRecord {
                    support: support_record(spec.support),
                    is_series: false,
                    steps: Vec::new(),
                    component_names: Vec::new(),
                    trailing_shape,
                },
            );
            continue;
        }

        if resolved.timeline.is_empty() {
            continue;
        }
        // Compute per-step blocks.
        let first_present = resolved.timeline.iter().find(|p| has_step(spec, p));
        let Some(first_point) = first_present else {
            continue;
        };
        let name_at = |point: &TimePoint| super::timeline::field_name(spec, point);
        let Some(first_block) = values_for_point(mesh, spec, first_point, &layout, n_cells) else {
            report.warnings.push(format!(
                "VTKHDF cannot represent field {:?}; skipped",
                spec.name
            ));
            continue;
        };
        // Detect whether any timeline step is missing.
        let has_missing = resolved.timeline.iter().any(|p| !has_step(spec, p));
        if has_missing && options.missing_steps == MissingStepFill::DropField {
            report.warnings.push(format!(
                "VTKHF field {:?} has missing timeline steps and was dropped",
                spec.name
            ));
            continue;
        }
        if has_missing {
            report.warnings.push(format!(
                "VTKHDF field {:?} has missing timeline steps; filling them with {}",
                spec.name,
                match options.missing_steps {
                    MissingStepFill::Auto | MissingStepFill::NaN => "NaN",
                    MissingStepFill::Previous => "the previous value",
                    MissingStepFill::Constant(v) => {
                        let _ = v;
                        "a constant"
                    }
                    MissingStepFill::DropField => unreachable!(),
                }
            ));
        }
        let n_components: usize = first_block.shape()[1..].iter().product();
        let recorded_trailing_shape = first_block.shape()[1..].to_vec();
        let mut trailing_shape = first_block.shape()[1..].to_vec();
        if trailing_shape.is_empty() {
            trailing_shape.push(1);
        }
        let trailing_len = n_components.max(1);
        let mut all = ArrayD::from_elem(
            IxDyn(&{
                let mut shape = vec![resolved.timeline.len() * n_rows];
                if first_block.ndim() > 1 {
                    shape.extend_from_slice(&first_block.shape()[1..]);
                }
                shape
            }),
            f64::NAN,
        );
        let mut offsets = Vec::with_capacity(resolved.timeline.len());
        let mut prev_block: Option<ArrayD<f64>> = None;
        for (step_idx, point) in resolved.timeline.iter().enumerate() {
            offsets.push((step_idx * n_rows) as i64);
            let block_values = if has_step(spec, point) {
                values_for_point(mesh, spec, point, &layout, n_cells)
            } else {
                match options.missing_steps {
                    MissingStepFill::Previous => prev_block.clone(),
                    MissingStepFill::Constant(v) if v.is_finite() || v.is_nan() => {
                        Some(ArrayD::from_elem(first_block.raw_dim(), v))
                    }
                    MissingStepFill::Constant(v) => {
                        return Err(MefikitIOError::InvalidMesh(format!(
                            "missing_steps constant {v} is not finite"
                        )));
                    }
                    _ => Some(ArrayD::from_elem(first_block.raw_dim(), f64::NAN)),
                }
            };
            let Some(values) = block_values else { continue };
            if values.shape() != first_block.shape() {
                return Err(MefikitIOError::InvalidMesh(format!(
                    "VTKHDF field {:?} changes its trailing shape between steps: expected {:?},                      got {:?}",
                    spec.name,
                    first_block.shape(),
                    values.shape()
                )));
            }
            let mut dest = all.slice_axis_mut(
                Axis(0),
                Slice::from(step_idx * n_rows..(step_idx + 1) * n_rows),
            );
            dest.assign(&values);
            prev_block = Some(values);
        }
        let _ = (trailing_len, trailing_shape, n_components);
        validate_dataset_name(&spec.name)?;
        all = flatten_field_trailing(all)?;
        let flat_shape = all.shape().to_vec();
        let writes_shape = if flat_shape.len() == 2 && flat_shape[1] == 1 {
            // Store pure scalars as 1-D like static scalars.
            all = all.index_axis(Axis(1), 0).to_owned();
            all.shape().to_vec()
        } else {
            flat_shape
        };
        let _ = writes_shape;
        let dataset = parent
            .new_dataset::<f64>()
            .shape(all.shape())
            .create(spec.name.as_str())?;
        dataset.write(&all)?;
        offsets_by_kind.insert((kind, spec.name.clone()), offsets);
        manifest.fields.insert(
            spec.name.clone(),
            FieldRecord {
                support: support_record(spec.support),
                is_series: true,
                steps: spec
                    .steps
                    .iter()
                    .filter_map(|p| {
                        resolved.index_of(p).map(|idx| StepRecord {
                            step: p.step,
                            time: p.time,
                            substep: p.substep,
                            timeline_index: idx,
                        })
                    })
                    .collect(),
                component_names: Vec::new(),
                trailing_shape: recorded_trailing_shape,
            },
        );
        let _ = name_at;
    }

    write_steps_group(block, &resolved.timeline, &offsets_by_kind, has_polyhedron)?;

    // Group conversions.
    let mut group_names = mesh.group_names();
    group_names.sort();
    for group_name in group_names {
        match options.target_for(&group_name) {
            VtkhdfGroupTarget::Skip => report.warnings.push(format!(
                "VTKHDF group {group_name:?} skipped (no conversion requested)"
            )),
            VtkhdfGroupTarget::CellMask { name } => {
                let field_name = name
                    .clone()
                    .unwrap_or_else(|| format!("group_{group_name}"));
                validate_dataset_name(&field_name)?;
                if cell_data.dataset(&field_name).is_ok() || point_data.dataset(&field_name).is_ok()
                {
                    return Err(MefikitIOError::InvalidMesh(format!(
                        "group mask name {field_name:?} collides with a field name"
                    )));
                }
                let ids = layout.group_global_ids(mesh, &group_name);
                let mut values = vec![0.0_f64; n_cells];
                for id in ids {
                    if (id as usize) < n_cells {
                        values[id as usize] = 1.0;
                    }
                }
                cell_data
                    .new_dataset::<f64>()
                    .shape([values.len()])
                    .create(field_name.as_str())?
                    .write(&Array1::from(values))?;
                manifest
                    .groups
                    .insert(group_name, GroupRecord::VtkhdfCellMask { field_name });
            }
        }
    }
    let _ = element_types;
    Ok(())
}

fn support_record(support: SeriesSupport) -> SupportRecord {
    match support {
        SeriesSupport::Cells(dim) => SupportRecord::Cells {
            dimension: usize::from(u8::from(dim)),
        },
        SeriesSupport::Node => SupportRecord::Nodes,
    }
}

fn values_for_point(
    mesh: &UMeshView,
    spec: &FieldSpec,
    point: &TimePoint,
    layout: &BlockLayout,
    n_cells: usize,
) -> Option<ArrayD<f64>> {
    match spec.support {
        SeriesSupport::Cells(dim) => {
            let name = super::timeline::field_name(spec, point);
            scatter_cell_field(mesh, &name, dim, layout, n_cells)
        }
        SeriesSupport::Node => {
            let name = super::timeline::field_name(spec, point);
            scatter_node_field(mesh, &name)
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
    let mut manifest = Manifest::default();
    let mut report = WriteReport::default();

    if meshes.len() == 1 {
        let (mesh_name, mesh) = meshes[0];
        let mut mesh_manifest = MeshManifest::default();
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
            let mut mesh_manifest = MeshManifest::default();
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

// ── read ─────────────────────────────────────────────────────────────────────

fn validate_vtkhdf_offsets(
    offsets: &[i64],
    n_cells: usize,
    connectivity_len: usize,
    label: &str,
) -> Result<Vec<usize>, MefikitIOError> {
    if offsets.len() < n_cells + 1 {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF {label} has {} entries for {n_cells} cells, expected at least {}",
            offsets.len(),
            n_cells + 1
        )));
    }
    let mut parsed = Vec::with_capacity(n_cells + 1);
    let mut previous = 0usize;
    for (index, &raw) in offsets.iter().take(n_cells + 1).enumerate() {
        let offset = usize::try_from(raw).map_err(|_| {
            MefikitIOError::MalformedFile(format!("VTKHDF {label}[{index}] = {raw} is negative"))
        })?;
        if offset < previous || offset > connectivity_len {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF {label}[{index}] = {raw} is out of bounds or decreasing"
            )));
        }
        previous = offset;
        parsed.push(offset);
    }
    Ok(parsed)
}

fn validate_vtkhdf_face_offsets(
    face_offsets: &[i64],
    face_connectivity_len: usize,
) -> Result<usize, MefikitIOError> {
    if face_offsets.is_empty() {
        return Err(MefikitIOError::MalformedFile(
            "VTKHDF FaceOffsets is empty".to_string(),
        ));
    }
    let mut previous = 0usize;
    for (index, &raw) in face_offsets.iter().enumerate() {
        let offset = usize::try_from(raw).map_err(|_| {
            MefikitIOError::MalformedFile(format!(
                "VTKHDF FaceOffsets[{index}] = {raw} is negative"
            ))
        })?;
        if offset < previous || offset > face_connectivity_len {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF FaceOffsets[{index}] = {raw} is out of bounds or decreasing"
            )));
        }
        previous = offset;
    }
    Ok(face_offsets.len() - 1)
}

fn read_block_mesh(
    block: &Group,
    mesh_name: &str,
    selection: Option<&MeshSelection>,
    options: Option<&VtkhdfReadOptions>,
    manifest: Option<&MeshManifest>,
    manifest_mesh_name: &str,
) -> Result<UMesh, MefikitIOError> {
    let _timeline = validated_timeline(block, manifest)?;
    let points: Array2<f64> = block.dataset("Points")?.read()?;
    let raw_offsets: Vec<i64> = block
        .dataset("Offsets")?
        .as_reader()
        .read_1d::<i64>()?
        .to_vec();
    let conn: Array1<i64> = block.dataset("Connectivity")?.read()?;
    let types: Array1<usize> = block.dataset("Types")?.read()?;
    let face_connectivity: Option<Vec<i64>> = block
        .dataset("FaceConnectivity")
        .ok()
        .and_then(|ds| ds.as_reader().read_1d::<i64>().ok().map(|a| a.to_vec()));
    let face_offsets: Option<Vec<i64>> = block
        .dataset("FaceOffsets")
        .ok()
        .and_then(|ds| ds.as_reader().read_1d::<i64>().ok().map(|a| a.to_vec()));
    let polyhedron_to_faces: Option<Vec<i64>> = block
        .dataset("PolyhedronToFaces")
        .ok()
        .and_then(|ds| ds.as_reader().read_1d::<i64>().ok().map(|a| a.to_vec()));
    let polyhedron_offsets: Option<Vec<i64>> = block
        .dataset("PolyhedronOffsets")
        .ok()
        .and_then(|ds| ds.as_reader().read_1d::<i64>().ok().map(|a| a.to_vec()));

    let space_dim = manifest
        .and_then(|m| m.space_dimension)
        .unwrap_or(points.ncols());
    let coords = if space_dim < points.ncols() {
        points.slice(s![.., ..space_dim]).to_owned()
    } else {
        points.clone()
    };

    let mut mesh = UMesh::new(coords.into_shared());
    let mut cells: Vec<Option<(ElementType, usize)>> = Vec::with_capacity(types.len());
    let mut dims = BTreeSet::new();
    let mut unsupported_seen = BTreeSet::new();
    let has_polyhedron = face_connectivity.is_some()
        && face_offsets.is_some()
        && polyhedron_to_faces.is_some()
        && polyhedron_offsets.is_some();
    let offsets = validate_vtkhdf_offsets(&raw_offsets, types.len(), conn.len(), "Offsets")?;
    let face_count = if has_polyhedron {
        let face_offsets = face_offsets.as_ref().unwrap();
        let face_connectivity = face_connectivity.as_ref().unwrap();
        validate_vtkhdf_face_offsets(face_offsets, face_connectivity.len())?
    } else {
        0
    };
    for i in 0..types.len() {
        let code = types[i];
        let Ok(el_type) = VTK_MAPPING.to_element(code as u32) else {
            if unsupported_seen.insert(code) {
                eprintln!("warning: skipping unsupported VTKHDF element code {code}");
            }
            cells.push(None);
            continue;
        };
        dims.insert(el_type.dimension());
        let local = mesh.block(el_type).map_or(0, |b| b.len());
        let cell_conn: Vec<usize> = if el_type == ElementType::PHED && has_polyhedron {
            let face_connectivity = face_connectivity.as_ref().unwrap();
            let face_offsets = face_offsets.as_ref().unwrap();
            let polyhedron_to_faces = polyhedron_to_faces.as_ref().unwrap();
            let polyhedron_offsets = polyhedron_offsets.as_ref().unwrap();
            let raw_start = *polyhedron_offsets.get(i).ok_or_else(|| {
                MefikitIOError::MalformedFile(format!(
                    "VTKHDF PolyhedronOffsets is missing entry {i}"
                ))
            })?;
            let raw_end = *polyhedron_offsets.get(i + 1).ok_or_else(|| {
                MefikitIOError::MalformedFile(format!(
                    "VTKHDF PolyhedronOffsets is missing entry {}",
                    i + 1
                ))
            })?;
            let start = usize::try_from(raw_start).map_err(|_| {
                MefikitIOError::MalformedFile(format!(
                    "VTKHDF PolyhedronOffsets[{i}] = {raw_start} is negative"
                ))
            })?;
            let end = usize::try_from(raw_end).map_err(|_| {
                MefikitIOError::MalformedFile(format!(
                    "VTKHDF PolyhedronOffsets[{}] = {raw_end} is negative",
                    i + 1
                ))
            })?;
            let cell_faces = polyhedron_to_faces.get(start..end).ok_or_else(|| {
                MefikitIOError::MalformedFile(format!(
                    "VTKHDF PolyhedronOffsets [{start}, {end}) is out of bounds"
                ))
            })?;
            let mut nodes = Vec::new();
            for (face_pos, &face_ref) in cell_faces.iter().enumerate() {
                let reversed = face_ref < 0;
                let face_id = if reversed {
                    let abs = usize::try_from(face_ref.unsigned_abs()).map_err(|_| {
                        MefikitIOError::MalformedFile(format!(
                            "VTKHDF polyhedron face reference {face_ref} is invalid"
                        ))
                    })?;
                    abs.checked_sub(1).ok_or_else(|| {
                        MefikitIOError::MalformedFile(format!(
                            "VTKHDF polyhedron face reference {face_ref} is invalid"
                        ))
                    })?
                } else {
                    usize::try_from(face_ref).map_err(|_| {
                        MefikitIOError::MalformedFile(format!(
                            "VTKHDF polyhedron face reference {face_ref} is invalid"
                        ))
                    })?
                };
                if face_id >= face_count {
                    return Err(MefikitIOError::MalformedFile(format!(
                        "VTKHDF polyhedron references missing face {face_id}"
                    )));
                }
                let fs = usize::try_from(face_offsets[face_id]).map_err(|_| {
                    MefikitIOError::MalformedFile(format!(
                        "VTKHDF FaceOffsets[{face_id}] is negative"
                    ))
                })?;
                let fe = usize::try_from(face_offsets[face_id + 1]).map_err(|_| {
                    MefikitIOError::MalformedFile(format!(
                        "VTKHDF FaceOffsets[{}] is negative",
                        face_id + 1
                    ))
                })?;
                let mut face: Vec<usize> = face_connectivity
                    .get(fs..fe)
                    .ok_or_else(|| {
                        MefikitIOError::MalformedFile(format!(
                            "VTKHDF face {face_id} connectivity slice [{fs}, {fe}) is out of bounds"
                        ))
                    })?
                    .iter()
                    .map(|&node| usize::try_from(node))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| {
                        MefikitIOError::MalformedFile(
                            "VTKHDF FaceConnectivity contains a negative node id".to_string(),
                        )
                    })?;
                for &node in &face {
                    if node >= points.nrows() {
                        return Err(MefikitIOError::MalformedFile(format!(
                            "VTKHDF face connectivity node {node} is out of bounds for {} points",
                            points.nrows()
                        )));
                    }
                }
                if reversed {
                    face.reverse();
                }
                nodes.extend(face);
                if face_pos + 1 < cell_faces.len() {
                    nodes.push(usize::MAX);
                }
            }
            nodes
        } else {
            if el_type == ElementType::PHED {
                return Err(MefikitIOError::MalformedFile(
                    "VTKHDF polyhedron cell requires FaceConnectivity/FaceOffsets/\
                     PolyhedronToFaces/PolyhedronOffsets datasets"
                        .to_string(),
                ));
            }
            let start = offsets[i];
            let end = offsets[i + 1];
            let conn_slice = conn.as_slice().ok_or_else(|| {
                MefikitIOError::MalformedFile(
                    "VTKHDF Connectivity is not in contiguous memory order".to_string(),
                )
            })?;
            let slice = conn_slice.get(start..end).ok_or_else(|| {
                MefikitIOError::MalformedFile(format!(
                    "VTKHDF Offsets [{start}, {end}) for cell {i} is out of bounds"
                ))
            })?;
            slice
                .iter()
                .map(|&x| {
                    let node = usize::try_from(x).map_err(|_| {
                        MefikitIOError::MalformedFile(
                            "VTKHDF Connectivity contains a negative node id".to_string(),
                        )
                    })?;
                    if node >= points.nrows() {
                        return Err(MefikitIOError::MalformedFile(format!(
                            "VTKHDF connectivity node {node} is out of bounds for {} points",
                            points.nrows()
                        )));
                    }
                    Ok(node)
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        if let Some(expected) = el_type.num_nodes()
            && cell_conn.len() != expected
        {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF {:?} cell {i} has {} nodes, expected {expected}",
                el_type,
                cell_conn.len()
            )));
        }
        mesh.add_element(el_type, &cell_conn, None);
        cells.push(Some((el_type, local)));
    }
    let cell_dim = if dims.len() == 1 {
        dims.iter().next().copied()
    } else {
        None
    };

    // Determine manifest-owned CellData masks and explicit read conversions.
    let mut manifest_cell_masks: BTreeSet<String> = BTreeSet::new();
    let mut converted_cell_masks: BTreeSet<String> = BTreeSet::new();
    if let Some(m) = manifest {
        for record in m.groups.values() {
            if let GroupRecord::VtkhdfCellMask { field_name } = record {
                manifest_cell_masks.insert(field_name.clone());
                converted_cell_masks.insert(field_name.clone());
            }
        }
    }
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

    let field_selection: Option<&BTreeMap<String, StepSelection>> = match selection {
        Some(MeshSelection::Fields(fields)) => Some(fields),
        _ => None,
    };

    // Read CellData fields.
    if let Ok(cell_data) = block.group("CellData") {
        for name in cell_data.member_names()? {
            if converted_cell_masks.contains(&name) {
                continue;
            }
            if let Some(sel) = field_selection
                && !sel.contains_key(&name)
            {
                continue;
            }
            let Ok(dataset) = cell_data.dataset(&name) else {
                continue;
            };
            let Ok(data): Result<ArrayD<f64>, _> = dataset.read() else {
                continue;
            };
            read_cell_field(
                CellFieldReadContext {
                    name: &name,
                    data: &data,
                    block,
                    cells: &cells,
                    n_cells: types.len(),
                    cell_dim,
                    manifest: manifest.and_then(|m| m.fields.get(&name)),
                    selection: field_selection.and_then(|f| f.get(&name)),
                },
                &mut mesh,
            )?;
        }
    }

    // Read PointData fields.
    if let Ok(point_data) = block.group("PointData") {
        for name in point_data.member_names()? {
            if let Some(sel) = field_selection
                && !sel.contains_key(&name)
            {
                continue;
            }
            let Ok(dataset) = point_data.dataset(&name) else {
                continue;
            };
            let Ok(data): Result<ArrayD<f64>, _> = dataset.read() else {
                continue;
            };
            read_point_field(
                PointFieldReadContext {
                    name: &name,
                    data: &data,
                    block,
                    n_points: points.nrows(),
                    manifest: manifest.and_then(|m| m.fields.get(&name)),
                    selection: field_selection.and_then(|f| f.get(&name)),
                },
                &mut mesh,
            )?;
        }
    }

    // Groups from manifest or explicit read conversions.
    let mut groups: BTreeMap<String, ElementIds> = BTreeMap::new();
    if let Some(m) = manifest {
        for (group_name, record) in &m.groups {
            if let GroupRecord::VtkhdfCellMask { field_name } = record
                && let Ok(ds) = block.group("CellData").and_then(|g| g.dataset(field_name))
                && let Ok(values) = ds.as_reader().read_1d::<f64>()
            {
                let rows: Vec<(ElementType, usize)> = values
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0.0)
                    .filter_map(|(i, _)| cells.get(i).copied().flatten())
                    .collect();
                let ids = element_ids_from_type_local_rows(rows);
                if !ids.is_empty() {
                    groups.insert(group_name.clone(), ids);
                }
            }
        }
    }
    if let Some(opts) = options
        && let Ok(cd) = block.group("CellData")
    {
        for name in cd.member_names()? {
            if manifest_cell_masks.contains(&name) {
                continue;
            }
            let selected = opts.cell_mask_fields.contains(&name)
                || opts
                    .cell_mask_prefix
                    .as_deref()
                    .filter(|p| !p.is_empty())
                    .is_some_and(|p| name.starts_with(p));
            if !selected {
                continue;
            }
            if let Ok(ds) = cd.dataset(&name)
                && let Ok(values) = ds.as_reader().read_1d::<f64>()
            {
                let rows: Vec<(ElementType, usize)> = values
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0.0)
                    .filter_map(|(i, _)| cells.get(i).copied().flatten())
                    .collect();
                let ids = element_ids_from_type_local_rows(rows);
                if !ids.is_empty() {
                    let group_name = name
                        .strip_prefix("group_")
                        .unwrap_or(name.as_str())
                        .to_string();
                    groups.insert(group_name, ids);
                }
            }
        }
    }
    let _ = mesh_name;
    let _ = manifest_mesh_name;
    if !groups.is_empty() {
        mesh.set_groups(groups);
    }
    Ok(mesh)
}

fn data_slice_rows(data: &ArrayD<f64>, start: usize, len: usize) -> ArrayD<f64> {
    let end = start
        .saturating_add(len)
        .min(data.shape().first().copied().unwrap_or(0));
    if start >= end {
        return ArrayD::from_elem(IxDyn(&[0]), f64::NAN);
    }
    data.slice_axis(Axis(0), Slice::from(start..end)).to_owned()
}

fn validate_temporal_offsets(
    offsets: &[i64],
    timeline_len: usize,
    data_rows: usize,
    row_count: usize,
    label: &str,
) -> Result<Vec<usize>, MefikitIOError> {
    if offsets.len() < timeline_len {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF {label} has {} offset entries for {timeline_len} timeline steps",
            offsets.len()
        )));
    }
    let mut parsed = Vec::with_capacity(offsets.len());
    let mut previous = 0usize;
    for (index, &raw) in offsets.iter().enumerate() {
        let offset = usize::try_from(raw).map_err(|_| {
            MefikitIOError::MalformedFile(format!("VTKHDF {label}[{index}] = {raw} is negative"))
        })?;
        if offset < previous {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF {label}[{index}] = {raw} is decreasing"
            )));
        }
        let end = offset.checked_add(row_count).ok_or_else(|| {
            MefikitIOError::MalformedFile(format!(
                "VTKHDF {label}[{index}] = {raw} plus {row_count} rows overflows"
            ))
        })?;
        if end > data_rows {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF {label}[{index}] = {raw} with {row_count} rows exceeds dataset with {data_rows} rows"
            )));
        }
        previous = offset;
        parsed.push(offset);
    }
    Ok(parsed)
}

fn read_offsets(
    block: &Group,
    group_name: &str,
    field_name: &str,
) -> Result<Option<Vec<i64>>, MefikitIOError> {
    let Ok(steps) = block.group("Steps") else {
        return Ok(None);
    };
    let Ok(offsets_group) = steps.group(group_name) else {
        return Ok(None);
    };
    let Ok(ds) = offsets_group.dataset(field_name) else {
        return Ok(None);
    };
    Ok(Some(ds.as_reader().read_1d::<i64>()?.to_vec()))
}

fn read_timeline(block: &Group) -> Result<Vec<TimePoint>, MefikitIOError> {
    let Ok(steps) = block.group("Steps") else {
        return Ok(Vec::new());
    };
    let dataset = steps.dataset("Values").map_err(|_| {
        MefikitIOError::MalformedFile("VTKHDF Steps/Values dataset is missing".to_string())
    })?;
    let values = dataset
        .as_reader()
        .read_1d::<f64>()
        .map_err(|err| {
            MefikitIOError::MalformedFile(format!("VTKHDF Steps/Values is unreadable: {err}"))
        })?
        .to_vec();
    if let Some((index, time)) = values.iter().enumerate().find(|(_, t)| !t.is_finite()) {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF Steps/Values[{index}] = {time} is not finite"
        )));
    }
    Ok(values
        .into_iter()
        .enumerate()
        .map(|(i, t)| TimePoint::new(i as u64, t))
        .collect())
}

fn validated_timeline(
    block: &Group,
    manifest: Option<&MeshManifest>,
) -> Result<Vec<TimePoint>, MefikitIOError> {
    let file_timeline = read_timeline(block)?;
    let Some(manifest) = manifest else {
        return Ok(file_timeline);
    };
    if manifest.timeline.len() != file_timeline.len() {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF manifest timeline has {} step(s) but Steps/Values has {}",
            manifest.timeline.len(),
            file_timeline.len()
        )));
    }
    for (index, (manifest_point, file_point)) in manifest
        .timeline
        .iter()
        .zip(file_timeline.iter())
        .enumerate()
    {
        if manifest_point.time != file_point.time {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF manifest timeline[{index}] time {} disagrees with Steps/Values time {}",
                manifest_point.time, file_point.time
            )));
        }
    }
    for (field_name, record) in &manifest.fields {
        for step in &record.steps {
            let Some(point) = manifest.timeline.get(step.timeline_index) else {
                return Err(MefikitIOError::MalformedFile(format!(
                    "VTKHDF manifest field {field_name:?} step {} references missing timeline index {}",
                    step.step, step.timeline_index
                )));
            };
            if point.step != step.step || point.time != step.time || point.substep != step.substep {
                return Err(MefikitIOError::MalformedFile(format!(
                    "VTKHDF manifest field {field_name:?} step {} disagrees with timeline index {}",
                    step.step, step.timeline_index
                )));
            }
        }
    }
    Ok(manifest.timeline.clone())
}

fn field_steps_for_dataset(
    manifest: Option<&FieldRecord>,
    timeline: &[TimePoint],
    is_temporal: bool,
) -> Vec<(usize, TimePoint)> {
    if !is_temporal {
        return vec![(0, TimePoint::new(0, 0.0))];
    }
    if let Some(rec) = manifest
        && rec.is_series
    {
        let mut steps: Vec<(usize, TimePoint)> = rec
            .steps
            .iter()
            .map(|s| {
                (
                    s.timeline_index,
                    TimePoint::new(s.step, s.time).with_substep(s.substep),
                )
            })
            .filter(|(idx, _)| *idx < timeline.len())
            .collect();
        steps.sort_by(|a, b| {
            a.1.time
                .total_cmp(&b.1.time)
                .then_with(|| a.1.step.cmp(&b.1.step))
                .then_with(|| a.1.substep.cmp(&b.1.substep))
        });
        return steps;
    }
    timeline
        .iter()
        .enumerate()
        .map(|(i, p)| (i, TimePoint::new(i as u64, p.time)))
        .collect()
}

fn field_base_and_series_name(base: &str, is_series: bool, point: &TimePoint) -> String {
    if is_series {
        crate::tools::timeseries::FieldKey::new(base, point.step, point.time)
            .with_substep(point.substep)
            .name()
    } else {
        base.to_string()
    }
}

struct CellFieldReadContext<'a> {
    name: &'a str,
    data: &'a ArrayD<f64>,
    block: &'a Group,
    cells: &'a [Option<(ElementType, usize)>],
    n_cells: usize,
    cell_dim: Option<Dimension>,
    manifest: Option<&'a FieldRecord>,
    selection: Option<&'a StepSelection>,
}

fn read_cell_field(ctx: CellFieldReadContext<'_>, mesh: &mut UMesh) -> Result<(), MefikitIOError> {
    let CellFieldReadContext {
        name,
        data,
        block,
        cells,
        n_cells,
        cell_dim,
        manifest,
        selection,
    } = ctx;
    let offsets = read_offsets(block, "CellDataOffsets", name)?;
    let is_temporal = offsets.is_some();
    let timeline = read_timeline(block)?;
    if let Some(rec) = manifest
        && rec.is_series != is_temporal
    {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF manifest and CellDataOffsets disagree on whether field {name:?} is temporal"
        )));
    }
    if is_temporal && timeline.is_empty() {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF CellDataOffsets/{name} exists but Steps/Values is empty"
        )));
    }
    let offsets = match &offsets {
        Some(raw) => Some(validate_temporal_offsets(
            raw,
            timeline.len(),
            data.shape().first().copied().unwrap_or(0),
            n_cells,
            &format!("CellDataOffsets/{name}"),
        )?),
        None => None,
    };
    let steps = field_steps_for_dataset(manifest, &timeline, is_temporal);
    let is_series = manifest.map(|r| r.is_series).unwrap_or(is_temporal);
    let selected = match resolve_field_step_selection(name, is_series, steps.len(), selection)? {
        FieldStepSelection::Static(false) => return Ok(()),
        FieldStepSelection::Static(true) => BTreeSet::from([0]),
        FieldStepSelection::Indices(set) => set,
    };
    if selected.is_empty() {
        return Ok(());
    }
    let target_dim = manifest
        .and_then(|r| match r.support {
            SupportRecord::Cells { dimension } => Dimension::try_from(dimension as u8).ok(),
            SupportRecord::Nodes => None,
        })
        .or(cell_dim);
    let Some(dim) = target_dim else {
        // Mixed-dimension third-party file without dimension metadata: skip.
        return Ok(());
    };
    let global_rows_for_dim: Vec<(usize, ElementType, usize)> = cells
        .iter()
        .enumerate()
        .filter_map(|(global, cell)| {
            let (et, local) = (*cell)?;
            (et.dimension() == dim).then_some((global, et, local))
        })
        .collect();

    let Some(first_row) = global_rows_for_dim.first() else {
        return Ok(());
    };
    for sel_idx in selected {
        let (pi, point) = steps.get(sel_idx).ok_or_else(|| {
            MefikitIOError::MalformedFile(format!(
                "VTKHDF CellData field {name:?} has no step metadata for index {sel_idx}"
            ))
        })?;
        let full_block = if let Some(offs) = &offsets {
            let off = *offs.get(*pi).ok_or_else(|| {
                MefikitIOError::MalformedFile(format!(
                    "VTKHDF CellDataOffsets/{name} is missing offset {pi}"
                ))
            })?;
            data_slice_rows(data, off, n_cells)
        } else {
            data.clone()
        };
        let n_rows = full_block.shape().first().copied().unwrap_or(0);
        if n_rows != n_cells {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF CellData/{name} has {n_rows} rows, expected {n_cells}"
            )));
        }
        // Build a field array restricted to cells of `dim`.
        let first = full_block.index_axis(Axis(0), first_row.0);
        let trailing: Vec<usize> = first.shape().to_vec();
        let mut shape = vec![global_rows_for_dim.len()];
        shape.extend_from_slice(&trailing);
        let mut values = ArrayD::<f64>::zeros(IxDyn(&shape));
        for (row_idx, (global, _, _)) in global_rows_for_dim.iter().enumerate() {
            values
                .index_axis_mut(Axis(0), row_idx)
                .assign(&full_block.index_axis(Axis(0), *global));
        }
        let rows: Vec<(ElementType, usize)> = global_rows_for_dim
            .iter()
            .map(|&(_, et, local)| (et, local))
            .collect();
        let values = if let Some(rec) = manifest {
            restore_field_trailing(values, &rec.trailing_shape)?
        } else {
            values
        };
        if let Ok(field) = field_from_type_local_rows(mesh, dim, &values.view(), &rows) {
            let field_name = field_base_and_series_name(name, is_series, point);
            mesh.update_field(&field_name, field);
        }
    }
    Ok(())
}

struct PointFieldReadContext<'a> {
    name: &'a str,
    data: &'a ArrayD<f64>,
    block: &'a Group,
    n_points: usize,
    manifest: Option<&'a FieldRecord>,
    selection: Option<&'a StepSelection>,
}

fn read_point_field(
    ctx: PointFieldReadContext<'_>,
    mesh: &mut UMesh,
) -> Result<(), MefikitIOError> {
    let PointFieldReadContext {
        name,
        data,
        block,
        n_points,
        manifest,
        selection,
    } = ctx;
    let offsets = read_offsets(block, "PointDataOffsets", name)?;
    let is_temporal = offsets.is_some();
    let timeline = read_timeline(block)?;
    if let Some(rec) = manifest
        && rec.is_series != is_temporal
    {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF manifest and PointDataOffsets disagree on whether field {name:?} is temporal"
        )));
    }
    if is_temporal && timeline.is_empty() {
        return Err(MefikitIOError::MalformedFile(format!(
            "VTKHDF PointDataOffsets/{name} exists but Steps/Values is empty"
        )));
    }
    let offsets = match &offsets {
        Some(raw) => Some(validate_temporal_offsets(
            raw,
            timeline.len(),
            data.shape().first().copied().unwrap_or(0),
            n_points,
            &format!("PointDataOffsets/{name}"),
        )?),
        None => None,
    };
    let steps = field_steps_for_dataset(manifest, &timeline, is_temporal);
    let is_series = manifest.map(|r| r.is_series).unwrap_or(is_temporal);
    let selected = match resolve_field_step_selection(name, is_series, steps.len(), selection)? {
        FieldStepSelection::Static(false) => return Ok(()),
        FieldStepSelection::Static(true) => BTreeSet::from([0]),
        FieldStepSelection::Indices(set) => set,
    };
    if selected.is_empty() {
        return Ok(());
    }
    for sel_idx in selected {
        let (pi, point) = steps.get(sel_idx).ok_or_else(|| {
            MefikitIOError::MalformedFile(format!(
                "VTKHDF PointData field {name:?} has no step metadata for index {sel_idx}"
            ))
        })?;
        let view = if let Some(offs) = &offsets {
            let off = *offs.get(*pi).ok_or_else(|| {
                MefikitIOError::MalformedFile(format!(
                    "VTKHDF PointDataOffsets/{name} is missing offset {pi}"
                ))
            })?;
            data_slice_rows(data, off, n_points)
        } else {
            data.clone()
        };
        let n_rows = view.shape().first().copied().unwrap_or(0);
        if n_rows != n_points {
            return Err(MefikitIOError::MalformedFile(format!(
                "VTKHDF PointData/{name} has {n_rows} rows, expected {n_points}"
            )));
        }
        let view = if let Some(rec) = manifest {
            restore_field_trailing(view, &rec.trailing_shape)?
        } else {
            view
        };
        let field_name = field_base_and_series_name(name, is_series, point);
        mesh.set_node_field_from_coords(&field_name, view.view())
            .map_err(MefikitIOError::InvalidMesh)?;
    }
    Ok(())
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
        let mesh = read_block_mesh(
            block,
            mesh_name,
            mesh_sel,
            options,
            mesh_manifest,
            mesh_name,
        )?;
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

// ── inspect ──────────────────────────────────────────────────────────────────

fn inspect_block(
    block: &Group,
    mesh_name: &str,
    options: Option<&VtkhdfReadOptions>,
    manifest: Option<&MeshManifest>,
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
            if let GroupRecord::VtkhdfCellMask { field_name } = record {
                manifest_cell_masks.insert(field_name.clone());
            }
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

// ── update and entry points ──────────────────────────────────────────────────

fn merge_mesh_fields(existing: &UMesh, incoming: &UMesh) -> UMesh {
    let mut merged = incoming.clone();
    for (et, block) in existing.blocks() {
        if let Some(target) = merged.element_blocks.get_mut(et) {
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
    let incoming_groups: BTreeSet<String> = merged.group_names().into_iter().collect();
    for group_name in existing.group_names() {
        if !incoming_groups.contains(&group_name) {
            let ids = existing.group_elements(&group_name);
            merged.add_to_group(&group_name, &ids);
        }
    }
    merged
}

fn write_vtkhdf_update(
    path: &Path,
    meshes: &[(&str, &UMesh)],
    options: Option<&VtkhdfWriteOptions>,
) -> Result<WriteReport, MefikitIOError> {
    if !path.exists() {
        let opts = options.cloned().unwrap_or_default();
        return write_vtkhdf_fresh(path, meshes, &opts);
    }
    let structure = inspect(path, None)?;
    for (mesh_name, info) in &structure.meshes {
        if !info.unsupported_element_types.is_empty() {
            return Err(MefikitIOError::InvalidMesh(format!(
                "cannot update mesh {mesh_name:?}: the existing VTKHDF file contains unsupported \
                 element type(s) {:?}; update mode would delete them",
                info.unsupported_element_types
            )));
        }
    }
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
                .insert(name.to_string(), merge_mesh_fields(previous, mesh));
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
            write_vtkhdf_fresh(path, meshes, opts)
        }
        WriteMode::Overwrite => write_vtkhdf_fresh(path, meshes, opts),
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
    use crate::io::hdf_utils::hdf5_test_guard;
    use crate::mesh::FieldBase;
    use crate::mesh_examples as me;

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

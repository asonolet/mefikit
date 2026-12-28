//! Standard CGNS/HDF5 reader and writer.
//!
//! The writer emits standard CGNS/SIDS nodes only. Mefikit-specific write-time
//! conversions are described by a small manifest stored in a standard
//! `Descriptor_t` node so reads can invert them automatically.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hdf5_metno::types::FixedAscii;
use hdf5_metno::{File, Group};
use ndarray::{Array1, Array2, ArrayD, IxDyn, arr1, arr2};
use serde::{Deserialize, Serialize};

use super::cell_index::{
    BlockLayout, element_ids_from_type_local_rows, field_from_type_local_rows,
    flatten_field_for_dim, global_ids_of_dim,
};
use super::container::{
    FieldInfo, FieldStepSelection, FieldSupport, FileSelection, FileStructure, MeshFile, MeshInfo,
    MeshSelection, StepInfo, WriteMode, WriteReport, resolve_field_step_selection,
    validate_field_names, validate_update_geometry, write_atomic,
};
use super::error::MefikitIOError;
use super::hdf_utils::{read_group_attr, read_index_array, read_string_data};
use super::manifest::{
    FieldRecord, GroupRecord, Manifest, MeshManifest, StepRecord, SubRegionRecord, SupportRecord,
    parse_optional_manifest,
};
use super::timeline::{
    FieldSpec, SeriesSupport, TimePoint, TimelinePolicy, collect_field_specs, has_step,
    resolve_timeline,
};
use crate::mesh::{Dimension, ElementIds, ElementLike, ElementType, UMesh, UMeshView};

// ── options ──────────────────────────────────────────────────────────────────

/// Standard CGNS grid location used for a group conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CgnsBcLocation {
    /// Face/edge element numbering (e.g. `FaceCenter`).
    FaceCenter,
    /// Grid vertex numbering (`Vertex`).
    Vertex,
}

/// Explicit conversion of one mefikit group to a standard CGNS construct.
#[derive(Clone, Debug)]
pub enum CgnsGroupTarget {
    /// Skip the group.
    Skip,
    /// Standard `ZoneBC_t/BC_t` conversion.
    BoundaryCondition {
        /// Standard `BCType` string (`BCWall`, `BCInflow`, ...).
        bc_type: String,
        /// Face-based or vertex-based patch definition.
        location: CgnsBcLocation,
        /// Optional standard family name.
        family: Option<String>,
    },
    /// Standard `ZoneSubRegion_t` conversion.
    SubRegion,
    /// Standard `ZoneSubRegion_t` with an additional membership DataArray.
    Field { name: Option<String> },
    /// Standard `Family_t` conversion (also writes a family subregion for membership).
    Family { bc_type: Option<String> },
}

/// Options for reading standard or third-party CGNS files.
#[derive(Clone, Debug, Default)]
pub struct CgnsReadOptions {
    /// Convert `ZoneBC_t/BC_t` patches to element groups.
    pub bc_to_groups: bool,
    /// Convert `ZoneSubRegion_t` regions to element groups.
    pub subregions_to_groups: bool,
    /// Convert family-associated `BC_t`/`ZoneSubRegion_t` nodes to element
    /// groups named after their `FamilyName`.
    pub families_to_groups: bool,
}

/// Options for writing CGNS files.
#[derive(Clone, Debug)]
pub struct CgnsWriteOptions {
    /// Timeline resolution policy.
    pub timeline: TimelinePolicy,
    /// Default group conversion.
    pub default_group: CgnsGroupTarget,
    /// Per-group conversion overrides.
    pub groups: BTreeMap<String, CgnsGroupTarget>,
    /// Write the mefikit manifest descriptor.
    pub write_manifest: bool,
}

impl Default for CgnsWriteOptions {
    fn default() -> Self {
        Self {
            timeline: TimelinePolicy::AutoUnion,
            default_group: CgnsGroupTarget::Skip,
            groups: BTreeMap::new(),
            write_manifest: true,
        }
    }
}

impl CgnsWriteOptions {
    fn target_for(&self, name: &str) -> &CgnsGroupTarget {
        self.groups.get(name).unwrap_or(&self.default_group)
    }
}

// ── CGNS dimensions and element map ──────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CgnsBaseDim {
    cell_dim: usize,
    phys_dim: usize,
}

impl TryFrom<&Group> for CgnsBaseDim {
    type Error = MefikitIOError;

    fn try_from(base: &Group) -> Result<Self, Self::Error> {
        let data: Vec<i32> = base
            .dataset(" data")?
            .as_reader()
            .read_dyn::<i32>()?
            .into_raw_vec_and_offset()
            .0;
        if data.len() < 2 {
            return Err(MefikitIOError::MalformedFile(
                "CGNSBase_t data must have at least 2 elements".to_string(),
            ));
        }
        let dim = Self {
            cell_dim: data[0] as usize,
            phys_dim: data[1] as usize,
        };
        if dim.phys_dim == 0 || dim.phys_dim > 3 || dim.cell_dim > dim.phys_dim {
            return Err(MefikitIOError::Parse(format!(
                "Unsupported CGNS dimension combo {:?}",
                (dim.cell_dim, dim.phys_dim)
            )));
        }
        Ok(dim)
    }
}

const CGNS_MAPPING: super::elements_mapping::ElementsMapping =
    super::elements_mapping::ElementsMapping::new(
        "CGNS",
        &[
            (2, ElementType::VERTEX),
            (3, ElementType::SEG2),
            (5, ElementType::TRI3),
            (7, ElementType::QUAD4),
            (10, ElementType::TET4),
            (17, ElementType::HEX8),
            (22, ElementType::PGON),
            (23, ElementType::PHED),
        ],
    );

fn cgns_label(group: &Group) -> Result<String, MefikitIOError> {
    let attr = group.attr(" label").or_else(|_| group.attr("label"))?;
    let label: String = attr
        .as_reader()
        .read_scalar::<FixedAscii<64>>()?
        .to_string();
    Ok(label.trim().trim_matches('\0').to_string())
}

fn cgns_name(group: &Group) -> Result<String, MefikitIOError> {
    read_group_attr(group, "name")
}

fn find_child_with_label(group: &Group, label: &str) -> Result<Option<Group>, MefikitIOError> {
    for name in group.member_names()? {
        let Ok(child) = group.group(&name) else {
            continue;
        };
        if cgns_label(&child).is_ok_and(|lbl| lbl == label) {
            return Ok(Some(child));
        }
    }
    Ok(None)
}

fn find_first_child_with_label(group: &Group, label: &str) -> Result<Group, MefikitIOError> {
    find_child_with_label(group, label)?.ok_or_else(|| {
        MefikitIOError::Parse(format!(
            "no child with label '{label}' in '{}'",
            group.name()
        ))
    })
}

fn children_with_label(group: &Group, label: &str) -> Result<Vec<Group>, MefikitIOError> {
    let mut out = Vec::new();
    for name in group.member_names()? {
        let Ok(child) = group.group(&name) else {
            continue;
        };
        if cgns_label(&child).is_ok_and(|lbl| lbl == label) {
            out.push(child);
        }
    }
    Ok(out)
}

fn read_coordinates(zone: &Group, phys_dim: usize) -> Result<Array2<f64>, MefikitIOError> {
    let gc = find_first_child_with_label(zone, "GridCoordinates_t")?;
    let names = ["CoordinateX", "CoordinateY", "CoordinateZ"];
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(phys_dim);
    for name in names.iter().take(phys_dim) {
        let coord_group = gc.group(name)?;
        let ds = coord_group.dataset(" data")?;
        let type_attr = coord_group
            .attr("type")
            .and_then(|a| a.as_reader().read_scalar::<FixedAscii<8>>())
            .map(|s| s.to_string())
            .unwrap_or_else(|_| "R8".to_string());
        let values: Vec<f64> = if type_attr.trim_matches('\0').starts_with("R4") {
            ds.as_reader()
                .read_1d::<f32>()?
                .iter()
                .map(|&v| v as f64)
                .collect()
        } else {
            ds.as_reader().read_1d::<f64>()?.to_vec()
        };
        columns.push(values);
    }
    let n = columns.first().map_or(0, Vec::len);
    if let Some((column, values)) = columns.iter().enumerate().find(|(_, v)| v.len() != n) {
        return Err(MefikitIOError::MalformedFile(format!(
            "CGNS coordinate array {column} has {} values but expected {n}",
            values.len()
        )));
    }
    let mut coords = Array2::<f64>::zeros((n, phys_dim));
    for (col, values) in columns.iter().enumerate() {
        for (row, &v) in values.iter().enumerate() {
            coords[[row, col]] = v;
        }
    }
    Ok(coords)
}

fn read_element_type(element: &Group) -> Result<i32, MefikitIOError> {
    let data: Vec<i32> = element
        .dataset(" data")?
        .as_reader()
        .read_dyn::<i32>()?
        .into_raw_vec_and_offset()
        .0;
    data.first().copied().ok_or_else(|| {
        MefikitIOError::MalformedFile(format!("Elements_t '{}' has empty data", element.name()))
    })
}

fn read_element_range(element: &Group) -> Result<[i64; 2], MefikitIOError> {
    let range_group = element.group("ElementRange")?;
    let values = read_index_array(&range_group)?;
    if values.len() < 2 {
        return Err(MefikitIOError::MalformedFile(
            "CGNS ElementRange must contain two values".to_string(),
        ));
    }
    if values[0] < 1 || values[1] < values[0] {
        return Err(MefikitIOError::MalformedFile(format!(
            "CGNS ElementRange [{}, {}] is invalid",
            values[0], values[1]
        )));
    }
    Ok([values[0], values[1]])
}

fn element_count_from_range(range: [i64; 2]) -> Result<usize, MefikitIOError> {
    let span = range[1]
        .checked_sub(range[0])
        .and_then(|difference| difference.checked_add(1));
    let Some(span) = span else {
        return Err(MefikitIOError::MalformedFile(format!(
            "CGNS ElementRange [{}, {}] has an invalid size",
            range[0], range[1]
        )));
    };
    usize::try_from(span).map_err(|_| {
        MefikitIOError::MalformedFile(format!(
            "CGNS ElementRange [{}, {}] has an invalid size",
            range[0], range[1]
        ))
    })
}

fn cgns_node_id(value: i64, n_nodes: usize) -> Result<usize, MefikitIOError> {
    let node = value
        .checked_sub(1)
        .and_then(|zero_based| usize::try_from(zero_based).ok())
        .ok_or_else(|| MefikitIOError::MalformedFile(format!("CGNS node id {value} is invalid")))?;
    if node >= n_nodes {
        return Err(MefikitIOError::MalformedFile(format!(
            "CGNS node id {value} is out of bounds for {n_nodes} vertices"
        )));
    }
    Ok(node)
}

fn validate_section_offsets(
    offsets: &[i64],
    n_cells: usize,
    connectivity_len: usize,
    kind: &str,
) -> Result<(), MefikitIOError> {
    if offsets.len() < n_cells + 1 {
        return Err(MefikitIOError::MalformedFile(format!(
            "CGNS {kind} ElementStartOffset has {} entries for {n_cells} elements",
            offsets.len()
        )));
    }
    let mut previous = 0usize;
    for (i, &raw) in offsets.iter().take(n_cells + 1).enumerate() {
        let offset = usize::try_from(raw).map_err(|_| {
            MefikitIOError::MalformedFile(format!(
                "CGNS {kind} ElementStartOffset[{i}] = {raw} is negative"
            ))
        })?;
        if offset < previous || offset > connectivity_len {
            return Err(MefikitIOError::MalformedFile(format!(
                "CGNS {kind} ElementStartOffset[{i}] = {raw} is out of bounds or decreasing"
            )));
        }
        previous = offset;
    }
    Ok(())
}

fn read_element_connectivity(element: &Group) -> Result<Vec<i64>, MefikitIOError> {
    read_index_array(&element.group("ElementConnectivity")?)
}

fn read_element_offsets(element: &Group) -> Result<Option<Vec<i64>>, MefikitIOError> {
    let Ok(group) = element.group("ElementStartOffset") else {
        return Ok(None);
    };
    Ok(Some(read_index_array(&group)?))
}

#[derive(Default)]
struct ElementMap {
    by_global: BTreeMap<usize, (ElementType, usize)>,
}

impl ElementMap {
    fn insert_1based(&mut self, global_1based: i64, element_type: ElementType, local: usize) {
        if global_1based > 0 {
            self.by_global
                .insert((global_1based - 1) as usize, (element_type, local));
        }
    }

    fn rows(&self, globals: impl IntoIterator<Item = usize>) -> Option<Vec<(ElementType, usize)>> {
        globals
            .into_iter()
            .map(|global| self.by_global.get(&global).copied())
            .collect()
    }

    fn rows_of_dim(&self, dim: Dimension) -> Vec<(ElementType, usize)> {
        self.by_global
            .values()
            .filter(|(et, _)| et.dimension() == dim)
            .copied()
            .collect()
    }
}

fn add_element_with_id(
    mesh: &mut UMesh,
    elements: &mut ElementMap,
    element_type: ElementType,
    connectivity: &[usize],
    global_1based: i64,
) {
    let local = mesh.block(element_type).map_or(0, |b| b.len());
    mesh.add_element(element_type, connectivity, None);
    elements.insert_1based(global_1based, element_type, local);
}

fn is_synthetic_ngon_section(section: &Group) -> bool {
    let path = section.name();
    let leaf = path.rsplit('/').next().unwrap_or(path.as_str());
    leaf.starts_with("NGON_Faces")
}

fn read_elements(
    mesh: &mut UMesh,
    zone: &Group,
    omit_polyhedron_faces: bool,
    detect_synthetic_faces: bool,
) -> Result<ElementMap, MefikitIOError> {
    let el_group = children_with_label(zone, "Elements_t")?;
    let n_nodes = mesh.coords().nrows();
    let mut elements = ElementMap::default();

    struct OffsetSection {
        range: [i64; 2],
        offsets: Vec<i64>,
        conn: Vec<i64>,
    }
    let mut pgon_sections: Vec<OffsetSection> = Vec::new();
    let mut phed_sections: Vec<OffsetSection> = Vec::new();

    for element in &el_group {
        let code = read_element_type(element)?;
        let range = read_element_range(element)?;
        let mapped = CGNS_MAPPING.to_element(code as u32).ok();
        let Some(element_type) = mapped else {
            continue;
        };
        let n_cells = element_count_from_range(range)?;
        match element_type {
            ElementType::PGON => {
                let conn = read_element_connectivity(element)?;
                let offsets = read_element_offsets(element)?.ok_or_else(|| {
                    MefikitIOError::MalformedFile("PGON missing ElementStartOffset".to_string())
                })?;
                validate_section_offsets(&offsets, n_cells, conn.len(), "PGON")?;
                let is_synthetic_ngon =
                    detect_synthetic_faces && is_synthetic_ngon_section(element);
                if !omit_polyhedron_faces && !is_synthetic_ngon {
                    for i in 0..n_cells {
                        let start = offsets[i] as usize;
                        let end = offsets[i + 1] as usize;
                        let nodes: Vec<usize> = conn[start..end]
                            .iter()
                            .map(|&v| cgns_node_id(v, n_nodes))
                            .collect::<Result<_, _>>()?;
                        add_element_with_id(
                            mesh,
                            &mut elements,
                            ElementType::PGON,
                            &nodes,
                            range[0] + i as i64,
                        );
                    }
                }
                pgon_sections.push(OffsetSection {
                    range,
                    offsets,
                    conn,
                });
            }
            ElementType::PHED => {
                let conn = read_element_connectivity(element)?;
                let offsets = read_element_offsets(element)?.ok_or_else(|| {
                    MefikitIOError::MalformedFile("PHED missing ElementStartOffset".to_string())
                })?;
                validate_section_offsets(&offsets, n_cells, conn.len(), "PHED")?;
                phed_sections.push(OffsetSection {
                    range,
                    offsets,
                    conn,
                });
            }
            other => {
                let conn = read_element_connectivity(element)?;
                let nodes_per_cell = other.num_nodes().ok_or_else(|| {
                    MefikitIOError::MalformedFile(format!(
                        "CGNS element type {other:?} has no fixed node count"
                    ))
                })?;
                let expected = n_cells.checked_mul(nodes_per_cell).ok_or_else(|| {
                    MefikitIOError::MalformedFile(format!(
                        "CGNS element section {other:?} size overflow"
                    ))
                })?;
                if conn.len() < expected {
                    return Err(MefikitIOError::MalformedFile(format!(
                        "CGNS element section {other:?} has {} connectivity entries but {n_cells}                          elements require {expected}",
                        conn.len()
                    )));
                }
                for i in 0..n_cells {
                    let start = i * nodes_per_cell;
                    let end = start + nodes_per_cell;
                    let cell: Vec<usize> = conn[start..end]
                        .iter()
                        .map(|&v| cgns_node_id(v, n_nodes))
                        .collect::<Result<_, _>>()?;
                    add_element_with_id(mesh, &mut elements, other, &cell, range[0] + i as i64);
                }
            }
        }
    }

    let mut face_lookup: BTreeMap<i64, (usize, usize)> = BTreeMap::new();
    for (section_index, section) in pgon_sections.iter().enumerate() {
        let n_faces = element_count_from_range(section.range)?;
        for face_index in 0..n_faces {
            face_lookup.insert(
                section.range[0] + face_index as i64,
                (section_index, face_index),
            );
        }
    }

    for section in &phed_sections {
        let n_cells = element_count_from_range(section.range)?;
        for i in 0..n_cells {
            let start = section.offsets[i] as usize;
            let end = section.offsets[i + 1] as usize;
            let mut cell_nodes: Vec<usize> = Vec::new();
            let cell_faces = &section.conn[start..end];
            for (face_pos, &face_ref) in cell_faces.iter().enumerate() {
                let reversed = face_ref < 0;
                let face_global = face_ref.checked_abs().ok_or_else(|| {
                    MefikitIOError::MalformedFile(format!(
                        "PHED face reference {face_ref} is invalid"
                    ))
                })?;
                let &(face_section_index, face_index) =
                    face_lookup.get(&face_global).ok_or_else(|| {
                        MefikitIOError::MalformedFile(format!(
                            "PHED face reference {face_ref} does not match any PGON element"
                        ))
                    })?;
                let face_section = &pgon_sections[face_section_index];
                let node_start = face_section.offsets[face_index] as usize;
                let node_end = face_section.offsets[face_index + 1] as usize;
                let face: Vec<usize> = face_section.conn[node_start..node_end]
                    .iter()
                    .map(|&node_id| cgns_node_id(node_id, n_nodes))
                    .collect::<Result<_, _>>()?;
                if reversed {
                    cell_nodes.extend(face.iter().rev());
                } else {
                    cell_nodes.extend(face.iter());
                }
                if face_pos + 1 < cell_faces.len() {
                    cell_nodes.push(usize::MAX);
                }
            }
            add_element_with_id(
                mesh,
                &mut elements,
                ElementType::PHED,
                &cell_nodes,
                section.range[0] + i as i64,
            );
        }
    }
    Ok(elements)
}

fn cgns_grid_location(dim: Dimension, cell_dim: Dimension) -> Option<&'static str> {
    if dim == cell_dim {
        Some("CellCenter")
    } else if dim == Dimension::D2 && cell_dim == Dimension::D3 {
        Some("FaceCenter")
    } else if dim == Dimension::D1 && matches!(cell_dim, Dimension::D2 | Dimension::D3) {
        Some("EdgeCenter")
    } else {
        None
    }
}

fn grid_location_dim(location: &str, cell_dim: Dimension) -> Option<Dimension> {
    match location {
        "CellCenter" => Some(cell_dim),
        "EdgeCenter" => Some(Dimension::D1),
        "FaceCenter" | "IFaceCenter" | "JFaceCenter" | "KFaceCenter" => Some(Dimension::D2),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CgnsSolutionLocation {
    Vertex,
    Cells(Dimension),
}

impl CgnsSolutionLocation {
    fn grid_location(self) -> &'static str {
        match self {
            Self::Vertex => "Vertex",
            Self::Cells(_) => "CellCenter",
        }
    }

    fn suffix(self, cell_dim: Dimension) -> String {
        match self {
            Self::Vertex => "V".to_string(),
            Self::Cells(dim) if dim == cell_dim => "C".to_string(),
            Self::Cells(dim) => format!("C{}", u8::from(dim)),
        }
    }

    fn priority(self) -> u8 {
        match self {
            Self::Cells(Dimension::D3) => 0,
            Self::Cells(Dimension::D2) => 1,
            Self::Cells(Dimension::D1) => 2,
            Self::Cells(Dimension::D0) => 3,
            Self::Vertex => 4,
        }
    }
}

fn cgns_solution_location(spec: &FieldSpec) -> Option<CgnsSolutionLocation> {
    match spec.support {
        SeriesSupport::Node => Some(CgnsSolutionLocation::Vertex),
        SeriesSupport::Cells(Dimension::D0) => None,
        SeriesSupport::Cells(dim) => Some(CgnsSolutionLocation::Cells(dim)),
    }
}

// ── CGNS write helpers ───────────────────────────────────────────────────────

fn write_str_attr<const N: usize>(
    group: &Group,
    name: &str,
    value: &str,
) -> Result<(), MefikitIOError> {
    let ascii = FixedAscii::<N>::from_ascii(value)
        .map_err(|e| MefikitIOError::Encode(format!("invalid attribute '{name}': {e}")))?;
    group
        .new_attr::<FixedAscii<N>>()
        .shape(())
        .create(name)?
        .write_scalar(&ascii)?;
    Ok(())
}

fn write_node_attrs(
    group: &Group,
    name: &str,
    label: &str,
    type_str: &str,
    flags: i32,
) -> Result<(), MefikitIOError> {
    write_str_attr::<33>(group, "label", label)?;
    write_str_attr::<33>(group, "name", name)?;
    write_str_attr::<3>(group, "type", type_str)?;
    group
        .new_attr::<i32>()
        .shape([1])
        .create("flags")?
        .write(&arr1(&[flags]))?;
    Ok(())
}

fn write_root_attrs(file: &File) -> Result<(), MefikitIOError> {
    let root = file.as_group()?;
    write_str_attr::<33>(&root, "label", "Root Node of HDF5 File")?;
    write_str_attr::<33>(&root, "name", "HDF5 MotherNode")?;
    write_str_attr::<3>(&root, "type", "MT")?;
    Ok(())
}

fn write_c1_data(group: &Group, value: &str) -> Result<(), MefikitIOError> {
    let bytes: Vec<i8> = value.bytes().map(|b| b as i8).collect();
    group
        .new_dataset::<i8>()
        .shape([bytes.len()])
        .create(" data")?
        .write(&Array1::from(bytes))?;
    Ok(())
}

fn read_c1_data(group: &Group) -> Result<String, MefikitIOError> {
    let data = group.dataset(" data")?;
    let bytes: Vec<i8> = data.as_reader().read_1d::<i8>()?.to_vec();
    Ok(bytes
        .into_iter()
        .take_while(|&b| b != 0)
        .map(|b| b as u8 as char)
        .collect::<String>()
        .trim()
        .to_string())
}

fn validate_cgns_name(name: &str) -> Result<(), MefikitIOError> {
    if name.is_empty()
        || !name.is_ascii()
        || name.len() > 32
        || name.contains('/')
        || name.starts_with('.')
    {
        return Err(MefikitIOError::Encode(format!(
            "name {name:?} is not a valid CGNS node name (ASCII, at most 32 bytes, no '/', not starting with '.')"
        )));
    }
    Ok(())
}

fn write_named_group(
    parent: &Group,
    name: &str,
    label: &str,
    type_str: &str,
) -> Result<Group, MefikitIOError> {
    validate_cgns_name(name)?;
    let group = parent.create_group(name)?;
    write_node_attrs(&group, name, label, type_str, 1)?;
    Ok(group)
}

fn write_point_list(parent: &Group, globals_0based: &[usize]) -> Result<(), MefikitIOError> {
    let node = parent.create_group("PointList")?;
    write_node_attrs(&node, "PointList", "IndexArray_t", "I8", 1)?;
    let values: Vec<i64> = globals_0based.iter().map(|&g| g as i64 + 1).collect();
    let data = Array2::from_shape_vec((values.len(), 1), values)?;
    node.new_dataset::<i64>()
        .shape(data.shape())
        .create(" data")?
        .write(&data)?;
    Ok(())
}

fn write_grid_location(parent: &Group, location: &str) -> Result<(), MefikitIOError> {
    let grid_location = parent.create_group("GridLocation")?;
    write_node_attrs(&grid_location, "GridLocation", "GridLocation_t", "C1", 1)?;
    write_c1_data(&grid_location, location)?;
    Ok(())
}

fn write_data_array(parent: &Group, name: &str, flat: &ArrayD<f64>) -> Result<(), MefikitIOError> {
    validate_cgns_name(name)?;
    let data_array = parent.create_group(name)?;
    write_node_attrs(&data_array, name, "DataArray_t", "R8", 1)?;
    data_array
        .new_dataset::<f64>()
        .shape(flat.shape())
        .create(" data")?
        .write(flat)?;
    Ok(())
}

fn write_version(file: &File) -> Result<(), MefikitIOError> {
    let node = file.create_group("CGNSLibraryVersion")?;
    write_node_attrs(&node, "CGNSLibraryVersion", "CGNSLibraryVersion_t", "R4", 0)?;
    node.new_dataset::<f32>()
        .shape([1])
        .create(" data")?
        .write(&arr1(&[4.0_f32]))?;
    Ok(())
}

fn write_base(file: &File, name: &str, cell_d: i32, phys_d: i32) -> Result<Group, MefikitIOError> {
    validate_cgns_name(name)?;
    let base = file.create_group(name)?;
    write_node_attrs(&base, name, "CGNSBase_t", "I4", 1)?;
    base.new_dataset::<i32>()
        .shape([2])
        .create(" data")?
        .write(&arr1(&[cell_d, phys_d]))?;
    Ok(base)
}

fn write_zone(
    base: &Group,
    name: &str,
    n_vertices: usize,
    n_cells: usize,
) -> Result<Group, MefikitIOError> {
    validate_cgns_name(name)?;
    let zone = base.create_group(name)?;
    write_node_attrs(&zone, name, "Zone_t", "I8", 1)?;
    zone.new_dataset::<i64>()
        .shape([3, 1])
        .create(" data")?
        .write(&arr2(&[[n_vertices as i64], [n_cells as i64], [0_i64]]))?;
    let zt = zone.create_group("ZoneType")?;
    write_node_attrs(&zt, "ZoneType", "ZoneType_t", "C1", 1)?;
    write_c1_data(&zt, "Unstructured")?;
    Ok(zone)
}

fn write_coords(zone: &Group, mesh: &UMeshView) -> Result<(), MefikitIOError> {
    let gc = zone.create_group("GridCoordinates")?;
    write_node_attrs(&gc, "GridCoordinates", "GridCoordinates_t", "MT", 1)?;
    let coords = mesh.coords();
    let n = coords.nrows();
    let names = ["CoordinateX", "CoordinateY", "CoordinateZ"];
    for col in 0..mesh.space_dimension() {
        let data: Vec<f64> = (0..n).map(|i| coords[[i, col]]).collect();
        let coord_node = gc.create_group(names[col])?;
        write_node_attrs(&coord_node, names[col], "DataArray_t", "R8", 0)?;
        coord_node
            .new_dataset::<f64>()
            .shape([n])
            .create(" data")?
            .write(&Array1::from(data))?;
    }
    Ok(())
}

fn write_conn_and_offset(
    section: &Group,
    conn: &[i64],
    offsets: &[i64],
) -> Result<(), MefikitIOError> {
    let conn_node = section.create_group("ElementConnectivity")?;
    write_node_attrs(&conn_node, "ElementConnectivity", "DataArray_t", "I8", 1)?;
    conn_node
        .new_dataset::<i64>()
        .shape([conn.len()])
        .create(" data")?
        .write(&Array1::from(conn.to_vec()))?;
    let off_node = section.create_group("ElementStartOffset")?;
    write_node_attrs(&off_node, "ElementStartOffset", "DataArray_t", "I8", 1)?;
    off_node
        .new_dataset::<i64>()
        .shape([offsets.len()])
        .create(" data")?
        .write(&Array1::from(offsets.to_vec()))?;
    Ok(())
}

fn face_orientation(canon: &[usize], face: &[usize]) -> i64 {
    let n = canon.len();
    if n < 3 {
        return 1;
    }
    let Some(pos) = face.iter().position(|&x| x == canon[0]) else {
        return 1;
    };
    if face[(pos + 1) % n] == canon[1] {
        1
    } else {
        -1
    }
}

fn write_elements(zone: &Group, mesh: &UMeshView) -> Result<bool, MefikitIOError> {
    let mut ranges: Vec<(ElementType, i64, i64)> = Vec::new();
    let mut start = 1_i64;
    for (et, block) in mesh.blocks() {
        let n = block.len() as i64;
        ranges.push((*et, start, start + n - 1));
        start += n;
    }
    let mut face_map: BTreeMap<Vec<usize>, (i64, Vec<usize>)> = BTreeMap::new();
    let mut synthetic_faces: Vec<Vec<usize>> = Vec::new();
    if let Some(&(_, pgon_start, _)) = ranges.iter().find(|(et, _, _)| *et == ElementType::PGON) {
        let block = mesh.block(ElementType::PGON).unwrap();
        for (i, el) in block.iter(mesh.coords()).enumerate() {
            let conn = el.connectivity().to_vec();
            let mut key = conn.clone();
            key.sort_unstable();
            face_map.insert(key, (pgon_start + i as i64, conn));
        }
    } else if let Some(phed) = mesh.block(ElementType::PHED) {
        // CGNS requires NFACE_n cells to reference face elements in an NGON_n
        // section. When the mesh has no explicit PGON block, materialize the
        // unique PHED faces as an NGON_n section and record it in the manifest
        // so reading does not expose those helper elements as mesh cells.
        let mut face_ids: BTreeMap<Vec<usize>, (i64, Vec<usize>)> = BTreeMap::new();
        for el in phed.iter(mesh.coords()) {
            for face in el.connectivity().split(|&x| x == usize::MAX) {
                if face.is_empty() {
                    continue;
                }
                let mut key = face.to_vec();
                key.sort_unstable();
                if let std::collections::btree_map::Entry::Vacant(slot) = face_ids.entry(key) {
                    let index = synthetic_faces.len() as i64;
                    slot.insert((start + index, face.to_vec()));
                    synthetic_faces.push(face.to_vec());
                }
            }
        }
        face_map = face_ids;
    }
    for (et, r_start, r_end) in ranges {
        let block = mesh.block(et).unwrap();
        let cgns_code = CGNS_MAPPING.to_code(et).ok_or_else(|| {
            MefikitIOError::InvalidMesh(format!("unsupported ElementType for CGNS export: {et:?}"))
        })? as i32;
        let section_name = format!("{et:?}");
        let section = zone.create_group(&section_name)?;
        write_node_attrs(&section, &section_name, "Elements_t", "I4", 1)?;
        section
            .new_dataset::<i32>()
            .shape([2])
            .create(" data")?
            .write(&arr1(&[cgns_code, 0_i32]))?;
        let er = section.create_group("ElementRange")?;
        write_node_attrs(&er, "ElementRange", "IndexRange_t", "I8", 1)?;
        er.new_dataset::<i64>()
            .shape([2])
            .create(" data")?
            .write(&arr1(&[r_start, r_end]))?;
        match et {
            ElementType::PGON => {
                let mut conn: Vec<i64> = Vec::new();
                let mut offsets: Vec<i64> = vec![0];
                for el in block.iter(mesh.coords()) {
                    for &node in el.connectivity() {
                        conn.push(node as i64 + 1);
                    }
                    offsets.push(conn.len() as i64);
                }
                write_conn_and_offset(&section, &conn, &offsets)?;
            }
            ElementType::PHED => {
                let mut conn: Vec<i64> = Vec::new();
                let mut offsets: Vec<i64> = vec![0];
                for el in block.iter(mesh.coords()) {
                    for face in el.connectivity().split(|&x| x == usize::MAX) {
                        if face.is_empty() {
                            continue;
                        }
                        let mut key = face.to_vec();
                        key.sort_unstable();
                        let (idx, canon) = face_map.get(&key).ok_or_else(|| {
                            MefikitIOError::InvalidMesh(
                                "PHED face is not present in the PGON block".to_string(),
                            )
                        })?;
                        conn.push(face_orientation(canon, face) * idx);
                    }
                    offsets.push(conn.len() as i64);
                }
                write_conn_and_offset(&section, &conn, &offsets)?;
            }
            _ => {
                let mut conn: Vec<i64> = Vec::new();
                for el in block.iter(mesh.coords()) {
                    for &node in el.connectivity() {
                        conn.push(node as i64 + 1);
                    }
                }
                let conn_node = section.create_group("ElementConnectivity")?;
                write_node_attrs(&conn_node, "ElementConnectivity", "DataArray_t", "I8", 1)?;
                conn_node
                    .new_dataset::<i64>()
                    .shape([conn.len()])
                    .create(" data")?
                    .write(&Array1::from(conn))?;
            }
        }
    }
    if !synthetic_faces.is_empty() {
        let section = zone.create_group("NGON_Faces")?;
        write_node_attrs(&section, "NGON_Faces", "Elements_t", "I4", 1)?;
        section
            .new_dataset::<i32>()
            .shape([2])
            .create(" data")?
            .write(&arr1(&[22_i32, 0_i32]))?;
        let er = section.create_group("ElementRange")?;
        write_node_attrs(&er, "ElementRange", "IndexRange_t", "I8", 1)?;
        er.new_dataset::<i64>()
            .shape([2])
            .create(" data")?
            .write(&arr1(&[start, start + synthetic_faces.len() as i64 - 1]))?;
        let mut conn: Vec<i64> = Vec::new();
        let mut offsets: Vec<i64> = vec![0];
        for face in &synthetic_faces {
            for &node in face {
                conn.push(node as i64 + 1);
            }
            offsets.push(conn.len() as i64);
        }
        write_conn_and_offset(&section, &conn, &offsets)?;
    }
    Ok(!synthetic_faces.is_empty())
}

fn write_char_pointer_array(
    parent: &Group,
    name: &str,
    rows: &[String],
) -> Result<(), MefikitIOError> {
    validate_cgns_name(name)?;
    let node = parent.create_group(name)?;
    write_node_attrs(&node, name, "DataArray_t", "C1", 1)?;
    let mut data = Vec::with_capacity(rows.len() * 32);
    for row in rows {
        let bytes = row.as_bytes();
        for i in 0..32 {
            data.push(if i < bytes.len() {
                bytes[i] as i8
            } else {
                b' ' as i8
            });
        }
    }
    node.new_dataset::<i8>()
        .shape([rows.len(), 32])
        .create(" data")?
        .write(&Array2::from_shape_vec((rows.len(), 32), data)?)?;
    Ok(())
}

fn read_char_pointer_array(group: &Group) -> Result<Vec<String>, MefikitIOError> {
    let ds = group.dataset(" data")?;
    let shape = ds.shape();
    let data: Vec<i8> = ds.as_reader().read_dyn::<i8>()?.into_raw_vec_and_offset().0;
    let (nrows, row_len) = if shape.len() == 2 {
        (shape[0], shape[1])
    } else if shape.len() == 1 {
        if shape[0] % 32 == 0 {
            (shape[0] / 32, 32)
        } else {
            (1, shape[0])
        }
    } else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(nrows);
    for r in 0..nrows {
        let row = &data[r * row_len..(r + 1) * row_len];
        let s: String = row
            .iter()
            .take_while(|&&b| b != 0)
            .map(|&b| b as u8 as char)
            .collect();
        out.push(s.trim().to_string());
    }
    Ok(out)
}

fn read_data_array_f64(node: &Group) -> Result<ArrayD<f64>, MefikitIOError> {
    let ds = node.dataset(" data")?;
    let shape = ds.shape();
    let type_attr = node
        .attr("type")
        .and_then(|a| a.as_reader().read_scalar::<FixedAscii<8>>())
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "R8".to_string());
    let type_name = type_attr.trim().trim_matches('\0');
    let data: Vec<f64> = if type_name.starts_with("R4") {
        ds.as_reader()
            .read_dyn::<f32>()?
            .into_raw_vec_and_offset()
            .0
            .into_iter()
            .map(f64::from)
            .collect()
    } else if type_name.starts_with("I4") {
        ds.as_reader()
            .read_dyn::<i32>()?
            .into_raw_vec_and_offset()
            .0
            .into_iter()
            .map(f64::from)
            .collect()
    } else if type_name.starts_with("I8") {
        ds.as_reader()
            .read_dyn::<i64>()?
            .into_raw_vec_and_offset()
            .0
            .into_iter()
            .map(|v| v as f64)
            .collect()
    } else {
        ds.as_reader()
            .read_dyn::<f64>()?
            .into_raw_vec_and_offset()
            .0
    };
    ArrayD::from_shape_vec(IxDyn(&shape), data)
        .map_err(|e| MefikitIOError::MalformedFile(format!("invalid data array shape: {e}")))
}

fn write_descriptor(parent: &Group, name: &str, text: &str) -> Result<(), MefikitIOError> {
    validate_cgns_name(name)?;
    let node = parent.create_group(name)?;
    write_node_attrs(&node, name, "Descriptor_t", "C1", 0)?;
    write_c1_data(&node, text)?;
    Ok(())
}

fn read_descriptor(parent: &Group, name: &str) -> Result<Option<String>, MefikitIOError> {
    let Ok(node) = parent.group(name) else {
        return Ok(None);
    };
    if cgns_label(&node).is_ok_and(|l| l == "Descriptor_t") {
        Ok(Some(read_c1_data(&node)?))
    } else {
        Ok(None)
    }
}

// ── manifest options conversion ──────────────────────────────────────────────

fn options_from_manifest(manifest: &Manifest) -> CgnsWriteOptions {
    let mut options = CgnsWriteOptions::default();
    for mesh in manifest.meshes.values() {
        for (group, record) in &mesh.groups {
            let target = match record {
                GroupRecord::CgnsBoundary {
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
                GroupRecord::CgnsSubRegion { field_name, .. } => {
                    if let Some(name) = field_name {
                        CgnsGroupTarget::Field {
                            name: Some(name.clone()),
                        }
                    } else {
                        CgnsGroupTarget::SubRegion
                    }
                }
                GroupRecord::CgnsFamily { bc_type, .. } => CgnsGroupTarget::Family {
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

// ── CGNS reader ──────────────────────────────────────────────────────────────

fn read_manifest_from_file(file: &File) -> Result<Option<Manifest>, MefikitIOError> {
    let root = file.as_group()?;
    for name in root.member_names()? {
        let Ok(child) = root.group(&name) else {
            continue;
        };
        if !cgns_label(&child).is_ok_and(|l| l == "CGNSBase_t") {
            continue;
        }
        if let Some(text) = read_descriptor(&child, "MefikitManifest")? {
            return parse_optional_manifest(Some(text));
        }
    }
    Ok(None)
}

fn read_manifest_for_base(
    base: &Group,
    global: Option<&Manifest>,
) -> Result<Option<MeshManifest>, MefikitIOError> {
    if let Some(text) = read_descriptor(base, "MefikitManifest")? {
        let manifest = Manifest::from_json(&text)?;
        let base_name = cgns_name(base)?;
        return Ok(manifest.meshes.get(&base_name).cloned());
    }
    let Some(manifest) = global else {
        return Ok(None);
    };
    let base_name = cgns_name(base)?;
    Ok(manifest.meshes.get(&base_name).cloned())
}

#[derive(Clone, Debug)]
struct SolutionTime {
    /// Map from solution node name to (step index, TimePoint).
    by_name: BTreeMap<String, (usize, TimePoint)>,
}

fn read_time_metadata(base: &Group, zone: &Group) -> Result<Option<SolutionTime>, MefikitIOError> {
    let Ok(bid) = children_with_label(base, "BaseIterativeData_t").map(|v| v.into_iter().next())
    else {
        return Ok(None);
    };
    let Some(bid) = bid else {
        return Ok(None);
    };
    let n_steps = bid
        .dataset(" data")?
        .as_reader()
        .read_1d::<i32>()?
        .first()
        .copied()
        .unwrap_or(0)
        .max(0) as usize;
    if n_steps == 0 {
        return Ok(None);
    }
    let times = if let Ok(tv) = bid.group("TimeValues") {
        read_data_array_f64(&tv)?
            .iter()
            .copied()
            .collect::<Vec<f64>>()
    } else {
        (0..n_steps).map(|i| i as f64).collect()
    };
    let steps: Vec<i64> = if let Ok(iv) = bid.group("IterationValues") {
        let data: Vec<i32> = iv
            .dataset(" data")?
            .as_reader()
            .read_dyn::<i32>()?
            .into_raw_vec_and_offset()
            .0;
        data.into_iter().map(i64::from).collect()
    } else {
        (0..n_steps as i64).collect()
    };
    let timeline: Vec<TimePoint> = (0..n_steps)
        .map(|i| {
            let step = steps.get(i).copied().unwrap_or(i as i64).max(0) as u64;
            let time = times.get(i).copied().unwrap_or(i as f64);
            TimePoint::new(step, time)
        })
        .collect();

    let mut by_name = BTreeMap::new();
    if let Some(zid) = find_child_with_label(zone, "ZoneIterativeData_t")? {
        if let Ok(ptrs) = zid.group("FlowSolutionPointers") {
            let names = read_char_pointer_array(&ptrs)?;
            for (i, name) in names.into_iter().enumerate() {
                if name.is_empty() || name == "Null" || i >= timeline.len() {
                    continue;
                }
                by_name.insert(name, (i, timeline[i].clone()));
            }
        }
        for name in zid.member_names()? {
            if !name.starts_with("FlowSolutionPointers_") {
                continue;
            }
            let Ok(ptrs) = zid.group(&name) else { continue };
            let names = read_char_pointer_array(&ptrs)?;
            for (i, sol_name) in names.into_iter().enumerate() {
                if sol_name.is_empty() || sol_name == "Null" || i >= timeline.len() {
                    continue;
                }
                by_name.insert(sol_name, (i, timeline[i].clone()));
            }
        }
    }
    let _ = steps;
    Ok(Some(SolutionTime { by_name }))
}

#[derive(Clone, Debug)]
struct CgnsFieldStep {
    timeline_index: Option<usize>,
    time: f64,
    point: TimePoint,
}

#[derive(Clone, Debug)]
struct CgnsFieldSteps {
    is_series: bool,
    steps: Vec<CgnsFieldStep>,
}

fn cgns_array_to_base_map(manifest: Option<&MeshManifest>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(m) = manifest {
        for (base, rec) in &m.fields {
            if rec.component_names.is_empty() {
                map.insert(base.clone(), base.clone());
            } else {
                for name in &rec.component_names {
                    map.insert(name.clone(), base.clone());
                }
            }
        }
    }
    map
}

fn cgns_record_component_names(base: &str, rec: &FieldRecord) -> Vec<String> {
    if rec.component_names.is_empty() {
        vec![base.to_string()]
    } else {
        rec.component_names.clone()
    }
}

fn cgns_support_from_record(support: SupportRecord) -> Result<FieldSupport, MefikitIOError> {
    match support {
        SupportRecord::Nodes => Ok(FieldSupport::Nodes),
        SupportRecord::Cells { dimension } => {
            let dim = Dimension::try_from(dimension as u8).map_err(MefikitIOError::Parse)?;
            Ok(FieldSupport::Cells(dim))
        }
    }
}

fn cgns_series_support(support: FieldSupport) -> SeriesSupport {
    match support {
        FieldSupport::Nodes => SeriesSupport::Node,
        FieldSupport::Cells(dim) => SeriesSupport::Cells(dim),
    }
}

fn cgns_record_components(rec: &FieldRecord) -> usize {
    if rec.trailing_shape.is_empty() {
        rec.component_names.len().max(1)
    } else {
        rec.trailing_shape.iter().product::<usize>().max(1)
    }
}

fn combine_cgns_components(comps: &[ArrayD<f64>], trailing_shape: &[usize]) -> Option<ArrayD<f64>> {
    let first = comps.first()?;
    let n_rows = *first.shape().first()?;
    if comps
        .iter()
        .any(|c| c.ndim() != 1 || c.shape()[0] != n_rows)
    {
        return None;
    }
    let n_comp = comps.len();
    if n_comp == 1 && trailing_shape.is_empty() {
        return Some(comps[0].clone());
    }
    let trailing: Vec<usize> = if trailing_shape.is_empty() {
        vec![n_comp]
    } else {
        trailing_shape.to_vec()
    };
    if trailing.iter().product::<usize>() != n_comp {
        return None;
    }
    let mut shape = vec![n_rows];
    shape.extend_from_slice(&trailing);
    let values: Vec<f64> = if n_comp == 1 {
        comps[0].iter().copied().collect()
    } else {
        let mut values = Vec::with_capacity(n_rows * n_comp);
        for row in 0..n_rows {
            for comp in comps {
                values.push(comp[[row]]);
            }
        }
        values
    };
    ArrayD::from_shape_vec(IxDyn(&shape), values).ok()
}

/// Builds the canonical per-field step list used by both inspect and partial reads.
fn collect_cgns_field_steps(
    zone: &Group,
    time_meta: Option<&SolutionTime>,
    manifest: Option<&MeshManifest>,
) -> Result<BTreeMap<String, CgnsFieldSteps>, MefikitIOError> {
    let array_to_base = cgns_array_to_base_map(manifest);
    let mut occurrences: BTreeMap<String, Vec<Option<(usize, TimePoint)>>> = BTreeMap::new();
    for solution in children_with_label(zone, "FlowSolution_t")? {
        let sol_name = cgns_name(&solution)?;
        let tp = time_meta.and_then(|tm| tm.by_name.get(&sol_name).cloned());
        for data_array in children_with_label(&solution, "DataArray_t")? {
            let array_name = cgns_name(&data_array)?;
            let name = array_to_base
                .get(&array_name)
                .cloned()
                .unwrap_or(array_name);
            occurrences.entry(name).or_default().push(tp.clone());
        }
    }

    let mut result = BTreeMap::new();
    for (name, occurrences) in occurrences {
        let (is_series, steps) = if let Some(rec) = manifest.and_then(|m| m.fields.get(&name)) {
            let mut steps: Vec<CgnsFieldStep> = if rec.is_series {
                rec.steps
                    .iter()
                    .map(|s| CgnsFieldStep {
                        timeline_index: Some(s.timeline_index),
                        time: s.time,
                        point: TimePoint::new(s.step, s.time).with_substep(s.substep),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            steps.sort_by(|a, b| {
                a.time
                    .total_cmp(&b.time)
                    .then_with(|| a.point.step.cmp(&b.point.step))
                    .then_with(|| a.point.substep.cmp(&b.point.substep))
            });
            (rec.is_series, steps)
        } else {
            let mut temporal: Vec<(usize, TimePoint)> = Vec::new();
            for (index, point) in occurrences.into_iter().flatten() {
                if !temporal.iter().any(|(i, p)| *i == index && p.same(&point)) {
                    temporal.push((index, point));
                }
            }
            if temporal.is_empty() {
                (false, Vec::new())
            } else {
                temporal.sort_by(|a, b| a.1.time.total_cmp(&b.1.time).then_with(|| a.0.cmp(&b.0)));
                let steps = temporal
                    .into_iter()
                    .enumerate()
                    .map(|(index, (timeline_index, point))| CgnsFieldStep {
                        timeline_index: Some(timeline_index),
                        time: point.time,
                        point: TimePoint::new(index as u64, point.time),
                    })
                    .collect();
                (true, steps)
            }
        };
        result.insert(name, CgnsFieldSteps { is_series, steps });
    }
    Ok(result)
}

fn cgns_field_step_index(
    field_steps: &CgnsFieldSteps,
    time_point: Option<&(usize, TimePoint)>,
) -> Option<usize> {
    let (timeline_index, point) = time_point?;
    field_steps.steps.iter().position(|step| {
        step.timeline_index == Some(*timeline_index)
            && ((step.point.time == 0.0 && point.time == 0.0) || step.point.time == point.time)
    })
}

fn cgns_record_selected(
    selection: Option<&BTreeMap<String, FieldStepSelection>>,
    field_steps: &BTreeMap<String, CgnsFieldSteps>,
    field_name: &str,
    time_point: Option<&(usize, TimePoint)>,
) -> bool {
    let Some(fields) = selection else {
        return true;
    };
    let Some(choice) = fields.get(field_name) else {
        return false;
    };
    match choice {
        FieldStepSelection::Static(false) => false,
        FieldStepSelection::Static(true) => true,
        FieldStepSelection::Indices(chosen) => {
            let step_idx = field_steps
                .get(field_name)
                .and_then(|meta| cgns_field_step_index(meta, time_point))
                .unwrap_or(0);
            chosen.contains(&step_idx)
        }
    }
}

fn cgns_field_support_for_solution(
    location: &str,
    point_list: Option<&[usize]>,
    elements: &ElementMap,
    cell_dim: Dimension,
) -> Option<FieldSupport> {
    if location == "Vertex" {
        return Some(FieldSupport::Nodes);
    }
    let by_location = match location {
        "FaceCenter" | "IFaceCenter" | "JFaceCenter" | "KFaceCenter" => Some(Dimension::D2),
        "EdgeCenter" => Some(Dimension::D1),
        "CellCenter" => None,
        _ => return None,
    };
    if let Some(dim) = by_location {
        return Some(FieldSupport::Cells(dim));
    }
    if let Some(list) = point_list {
        let rows = elements.rows(list.iter().copied())?;
        let mut dims = rows.iter().map(|(et, _)| et.dimension());
        let first = dims.next()?;
        if dims.all(|dim| dim == first) {
            Some(FieldSupport::Cells(first))
        } else {
            None
        }
    } else {
        Some(FieldSupport::Cells(cell_dim))
    }
}

struct SolutionGeometry<'a> {
    elements: &'a ElementMap,
    node_ids: &'a [usize],
    cell_dim: Dimension,
}

fn attach_cgns_field(
    mesh: &mut UMesh,
    geometry: &SolutionGeometry<'_>,
    location: &str,
    point_list: Option<&[usize]>,
    support: FieldSupport,
    field_name: &str,
    data: &ArrayD<f64>,
) -> Result<(), MefikitIOError> {
    let SolutionGeometry {
        elements,
        node_ids,
        cell_dim,
    } = *geometry;
    if data.ndim() == 0 {
        return Ok(());
    }
    match support {
        FieldSupport::Nodes => {
            let n_nodes = geometry_n_nodes(mesh);
            let trailing: Vec<usize> = data.shape()[1..].to_vec();
            let mut shape = vec![n_nodes];
            shape.extend_from_slice(&trailing);
            let mut full = ArrayD::from_elem(IxDyn(&shape), f64::NAN);
            let rows: Vec<usize> = point_list.map_or_else(|| node_ids.to_vec(), |l| l.to_vec());
            if data.shape()[0] != rows.len() {
                return Ok(());
            }
            for (row, &node) in rows.iter().enumerate() {
                if node < n_nodes {
                    full.index_axis_mut(ndarray::Axis(0), node)
                        .assign(&data.index_axis(ndarray::Axis(0), row));
                }
            }
            mesh.set_node_field_from_coords(field_name, full.view())
                .map_err(MefikitIOError::InvalidMesh)?;
        }
        FieldSupport::Cells(dim) => {
            let rows: Vec<(ElementType, usize)> = match point_list {
                Some(list) => {
                    let Some(rows) = elements.rows(list.iter().copied()) else {
                        return Ok(());
                    };
                    rows
                }
                None if location == "CellCenter" && dim == cell_dim => elements.rows_of_dim(dim),
                None => elements.rows_of_dim(dim),
            };
            if rows.is_empty() {
                return Ok(());
            }
            if let Ok(field) = field_from_type_local_rows(mesh, dim, &data.view(), &rows) {
                mesh.update_field(field_name, field);
            }
        }
    }
    Ok(())
}

struct SolutionReadContext<'a> {
    elements: &'a ElementMap,
    node_ids: &'a [usize],
    cell_dim: Dimension,
    selection: Option<&'a BTreeMap<String, FieldStepSelection>>,
    time_meta: Option<&'a SolutionTime>,
    manifest: Option<&'a MeshManifest>,
    field_steps: &'a BTreeMap<String, CgnsFieldSteps>,
}

fn read_solution_fields(
    zone: &Group,
    mesh: &mut UMesh,
    ctx: &SolutionReadContext<'_>,
) -> Result<(), MefikitIOError> {
    let SolutionReadContext {
        elements,
        node_ids,
        cell_dim,
        selection,
        time_meta,
        manifest,
        field_steps,
    } = *ctx;
    let array_to_base = cgns_array_to_base_map(manifest);
    let geometry = SolutionGeometry {
        elements,
        node_ids,
        cell_dim,
    };

    for solution in children_with_label(zone, "FlowSolution_t")? {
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
        let time_point = time_meta.and_then(|tm| tm.by_name.get(&sol_name));

        let mut arrays: BTreeMap<String, ArrayD<f64>> = BTreeMap::new();
        for data_array in children_with_label(&solution, "DataArray_t")? {
            let name = cgns_name(&data_array)?;
            let data = read_data_array_f64(&data_array)?;
            if data.ndim() > 0 {
                arrays.insert(name, data);
            }
        }
        if arrays.is_empty() {
            continue;
        }

        let mut processed: BTreeSet<String> = BTreeSet::new();
        if let Some(m) = manifest {
            for (base, rec) in &m.fields {
                let component_names = cgns_record_component_names(base, rec);
                if !component_names.iter().any(|name| arrays.contains_key(name)) {
                    continue;
                }
                let mut components = Vec::with_capacity(component_names.len());
                let mut complete = true;
                for component_name in &component_names {
                    if let Some(data) = arrays.get(component_name) {
                        processed.insert(component_name.clone());
                        components.push(data.clone());
                    } else {
                        complete = false;
                        break;
                    }
                }
                if !complete {
                    continue;
                }
                let Some(data) = combine_cgns_components(&components, &rec.trailing_shape) else {
                    continue;
                };
                if !cgns_record_selected(selection, field_steps, base, time_point) {
                    continue;
                }
                let support = cgns_support_from_record(rec.support)?;
                let field_name = read_field_name(
                    base,
                    time_point,
                    manifest,
                    cgns_series_support(support),
                    field_steps,
                );
                attach_cgns_field(
                    mesh,
                    &geometry,
                    &location,
                    point_list.as_deref(),
                    support,
                    &field_name,
                    &data,
                )?;
            }
        }

        for (name, data) in &arrays {
            if processed.contains(name) || array_to_base.contains_key(name) {
                continue;
            }
            if !cgns_record_selected(selection, field_steps, name, time_point) {
                continue;
            }
            let Some(support) = cgns_field_support_for_solution(
                &location,
                point_list.as_deref(),
                elements,
                cell_dim,
            ) else {
                continue;
            };
            let field_name = read_field_name(
                name,
                time_point,
                manifest,
                cgns_series_support(support),
                field_steps,
            );
            attach_cgns_field(
                mesh,
                &geometry,
                &location,
                point_list.as_deref(),
                support,
                &field_name,
                data,
            )?;
        }
    }
    Ok(())
}

fn geometry_n_nodes(mesh: &UMesh) -> usize {
    mesh.coords().nrows()
}

fn read_field_name(
    base_name: &str,
    time_point: Option<&(usize, TimePoint)>,
    manifest: Option<&MeshManifest>,
    support: SeriesSupport,
    field_steps: &BTreeMap<String, CgnsFieldSteps>,
) -> String {
    if let Some(m) = manifest
        && let Some(rec) = m.fields.get(base_name)
    {
        let support_ok = match (rec.support, support) {
            (SupportRecord::Nodes, SeriesSupport::Node) => true,
            (SupportRecord::Cells { dimension }, SeriesSupport::Cells(d)) => {
                dimension == usize::from(u8::from(d))
            }
            _ => false,
        };
        if support_ok && rec.is_series {
            if let Some(tp) = time_point
                && let Some(step) = rec.steps.iter().find(|s| s.timeline_index == tp.0)
            {
                return crate::tools::timeseries::FieldKey::new(base_name, step.step, step.time)
                    .with_substep(step.substep)
                    .name();
            }
        } else if support_ok && !rec.is_series {
            return base_name.to_string();
        }
    }
    if let Some(meta) = field_steps.get(base_name) {
        if !meta.is_series {
            return base_name.to_string();
        }
        if let Some(tp) = time_point
            && let Some(step) = meta
                .steps
                .iter()
                .find(|step| step.timeline_index == Some(tp.0))
        {
            return crate::tools::timeseries::FieldKey::new(
                base_name,
                step.point.step,
                step.point.time,
            )
            .with_substep(step.point.substep)
            .name();
        }
    }
    if let Some((_, tp)) = time_point {
        return crate::tools::timeseries::FieldKey::new(base_name, tp.step, tp.time)
            .with_substep(tp.substep)
            .name();
    }
    base_name.to_string()
}

fn manifest_group_elements(ids: &ElementIds) -> BTreeMap<ElementType, Vec<usize>> {
    ids.iter_blocks()
        .map(|(et, indices)| (*et, indices.to_vec()))
        .collect()
}

fn merge_group_ids(groups: &mut BTreeMap<String, ElementIds>, name: String, ids: ElementIds) {
    if ids.is_empty() {
        return;
    }
    match groups.entry(name) {
        std::collections::btree_map::Entry::Vacant(slot) => {
            slot.insert(ids);
        }
        std::collections::btree_map::Entry::Occupied(mut slot) => {
            for (element_type, indices) in ids.iter_blocks() {
                slot.get_mut().add_block(*element_type, indices.clone());
            }
        }
    }
}

/// Standard CGNS node names whose membership is already restored from the
/// manifest, split into BC nodes and zone subregion nodes.
fn manifest_grouped_node_names(manifest: &MeshManifest) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut boundary_nodes = BTreeSet::new();
    let mut subregion_nodes = BTreeSet::new();
    for record in manifest.groups.values() {
        match record {
            GroupRecord::CgnsBoundary { node_names, .. } => {
                boundary_nodes.extend(node_names.iter().cloned());
            }
            GroupRecord::CgnsSubRegion { nodes, .. } | GroupRecord::CgnsFamily { nodes, .. } => {
                subregion_nodes.extend(nodes.iter().map(|node| node.node_name.clone()));
            }
            _ => {}
        }
    }
    (boundary_nodes, subregion_nodes)
}

fn rows_from_manifest_elements(
    elements: &BTreeMap<ElementType, Vec<usize>>,
) -> Vec<(ElementType, usize)> {
    elements
        .iter()
        .flat_map(|(et, indices)| indices.iter().map(move |&local| (*et, local)))
        .collect()
}

fn read_groups_standard(
    zone: &Group,
    elements: &ElementMap,
    mesh: &mut UMesh,
    options: Option<&CgnsReadOptions>,
    manifest: Option<&MeshManifest>,
) -> Result<BTreeMap<String, ElementIds>, MefikitIOError> {
    let mut groups: BTreeMap<String, ElementIds> = BTreeMap::new();
    let convert_bc = options.is_some_and(|o| o.bc_to_groups);
    let convert_sub = options.is_some_and(|o| o.subregions_to_groups);
    let convert_fam = options.is_some_and(|o| o.families_to_groups);
    if !convert_bc && !convert_sub && !convert_fam {
        return Ok(groups);
    }
    let (manifest_boundary_nodes, manifest_subregion_nodes) = manifest
        .map(manifest_grouped_node_names)
        .unwrap_or_default();

    let mut add_rows = |name: String, rows: Vec<(ElementType, usize)>| {
        let ids = element_ids_from_type_local_rows(rows);
        if ids.is_empty() {
            return;
        }
        match groups.entry(name) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(ids);
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                for (et, indices) in ids.iter_blocks() {
                    slot.get_mut().add_block(*et, indices.clone());
                }
            }
        }
    };

    let add_standard_node =
        |name: &str,
         family_name: Option<&str>,
         convert_self: bool,
         node: &Group,
         add_rows: &mut dyn FnMut(String, Vec<(ElementType, usize)>)| {
            let mut targets = Vec::new();
            if convert_self {
                targets.push(name.to_string());
            }
            if convert_fam
                && let Some(family) = family_name
                && !targets.iter().any(|target| target == family)
            {
                targets.push(family.to_string());
            }
            if targets.is_empty() {
                return Ok(());
            }
            let location = match node.group("GridLocation") {
                Ok(g) => read_c1_data(&g).unwrap_or_else(|_| "Vertex".to_string()),
                Err(_) => "Vertex".to_string(),
            };
            let Ok(pl) = node.group("PointList") else {
                return Ok(());
            };
            let values: Vec<usize> = read_index_array(&pl)?
                .into_iter()
                .filter(|&v| v >= 1)
                .map(|v| (v - 1) as usize)
                .collect();
            let rows = if location == "Vertex" {
                let mut rows = Vec::new();
                rows_from_vertex_set(
                    mesh,
                    elements,
                    &values,
                    &mut |_, r| rows.extend(r),
                    String::new(),
                );
                rows
            } else {
                elements.rows(values).unwrap_or_default()
            };
            for target in targets {
                add_rows(target, rows.clone());
            }
            Ok::<(), MefikitIOError>(())
        };

    if let Some(zone_bc) = find_child_with_label(zone, "ZoneBC_t")? {
        for bc in children_with_label(&zone_bc, "BC_t")? {
            let name = cgns_name(&bc)?;
            if manifest_boundary_nodes.contains(&name) {
                continue;
            }
            let family_name = bc
                .group("FamilyName")
                .ok()
                .and_then(|g| read_c1_data(&g).ok());
            add_standard_node(
                &name,
                family_name.as_deref(),
                convert_bc,
                &bc,
                &mut add_rows,
            )?;
        }
    }

    for subregion in children_with_label(zone, "ZoneSubRegion_t")? {
        let name = cgns_name(&subregion)?;
        if manifest_subregion_nodes.contains(&name) {
            continue;
        }
        let family_name = subregion
            .group("FamilyName")
            .ok()
            .and_then(|g| read_c1_data(&g).ok());
        add_standard_node(
            &name,
            family_name.as_deref(),
            convert_sub,
            &subregion,
            &mut add_rows,
        )?;
    }

    // A Family_t node without BC/subregion membership carries no elements.
    Ok(groups)
}

fn rows_from_vertex_set(
    mesh: &UMesh,
    _elements: &ElementMap,
    vertices: &[usize],
    add_rows: &mut impl FnMut(String, Vec<(ElementType, usize)>),
    name: String,
) {
    let set: BTreeSet<usize> = vertices.iter().copied().collect();
    let mut by_dim: BTreeMap<Dimension, Vec<(ElementType, usize)>> = BTreeMap::new();
    for (et, block) in mesh.blocks() {
        for i in 0..block.len() {
            let conn = mesh.block(*et).unwrap().element_connectivity(i);
            if conn.iter().all(|&n| n == usize::MAX || set.contains(&n)) {
                by_dim.entry(et.dimension()).or_default().push((*et, i));
            }
        }
    }
    let rows = by_dim.into_values().next_back().unwrap_or_default();
    add_rows(name, rows);
}

fn read_groups_from_manifest(
    zone: &Group,
    elements: &ElementMap,
    mesh: &mut UMesh,
    manifest: &MeshManifest,
    options: Option<&CgnsReadOptions>,
) -> Result<BTreeMap<String, ElementIds>, MefikitIOError> {
    let convert_fam = options.is_some_and(|options| options.families_to_groups);
    let mut groups: BTreeMap<String, ElementIds> = BTreeMap::new();
    for (group_name, record) in &manifest.groups {
        let mut rows: Vec<(ElementType, usize)> = Vec::new();
        match record {
            GroupRecord::CgnsBoundary {
                location,
                node_names,
                elements: membership,
                ..
            } => {
                if !membership.is_empty() {
                    rows.extend(rows_from_manifest_elements(membership));
                } else {
                    let zone_bc = find_child_with_label(zone, "ZoneBC_t")?;
                    for node_name in node_names {
                        let node = match &zone_bc {
                            Some(zb) => zb.group(node_name),
                            None => zone.group(node_name),
                        };
                        let Ok(node) = node else { continue };
                        let Ok(pl) = node.group("PointList") else {
                            continue;
                        };
                        let values: Vec<usize> = read_index_array(&pl)?
                            .into_iter()
                            .filter(|&v| v >= 1)
                            .map(|v| (v - 1) as usize)
                            .collect();
                        if location == "Vertex" {
                            let mut add = |_n: String, r: Vec<(ElementType, usize)>| {
                                rows.extend(r);
                            };
                            rows_from_vertex_set(mesh, elements, &values, &mut add, String::new());
                        } else if let Some(mut r) = elements.rows(values) {
                            rows.append(&mut r);
                        }
                    }
                }
            }
            GroupRecord::CgnsSubRegion { nodes, .. } => {
                for node_rec in nodes {
                    let Ok(node) = zone.group(&node_rec.node_name) else {
                        continue;
                    };
                    let location = node
                        .group("GridLocation")
                        .ok()
                        .and_then(|g| read_c1_data(&g).ok())
                        .unwrap_or_else(|| "Vertex".to_string());
                    let Ok(pl) = node.group("PointList") else {
                        continue;
                    };
                    let values: Vec<usize> = read_index_array(&pl)?
                        .into_iter()
                        .filter(|&v| v >= 1)
                        .map(|v| (v - 1) as usize)
                        .collect();
                    if location == "Vertex" {
                        let mut add = |_n: String, r: Vec<(ElementType, usize)>| {
                            rows.extend(r);
                        };
                        rows_from_vertex_set(mesh, elements, &values, &mut add, String::new());
                    } else if let Some(mut r) = elements.rows(values) {
                        rows.append(&mut r);
                    }
                }
            }
            GroupRecord::CgnsFamily { nodes, .. } => {
                for node_rec in nodes {
                    let Ok(node) = zone.group(&node_rec.node_name) else {
                        continue;
                    };
                    let location = node
                        .group("GridLocation")
                        .ok()
                        .and_then(|g| read_c1_data(&g).ok())
                        .unwrap_or_else(|| "Vertex".to_string());
                    if let Ok(pl) = node.group("PointList") {
                        let values: Vec<usize> = read_index_array(&pl)?
                            .into_iter()
                            .filter(|&v| v >= 1)
                            .map(|v| (v - 1) as usize)
                            .collect();
                        if location == "Vertex" {
                            let mut add = |_n: String, r: Vec<(ElementType, usize)>| {
                                rows.extend(r);
                            };
                            rows_from_vertex_set(mesh, elements, &values, &mut add, String::new());
                        } else if let Some(mut r) = elements.rows(values) {
                            rows.append(&mut r);
                        }
                    }
                }
            }
            _ => {}
        }
        let ids = element_ids_from_type_local_rows(rows);
        if ids.is_empty() {
            continue;
        }
        merge_group_ids(&mut groups, group_name.clone(), ids.clone());
        if convert_fam {
            match record {
                GroupRecord::CgnsBoundary {
                    family: Some(family),
                    ..
                } => {
                    if family != group_name {
                        merge_group_ids(&mut groups, family.clone(), ids.clone());
                    }
                }
                GroupRecord::CgnsFamily { family_names, .. } => {
                    for family in family_names {
                        if family != group_name {
                            merge_group_ids(&mut groups, family.clone(), ids.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Ok(groups)
}

fn read_zone_mesh(
    zone: &Group,
    base_dim: CgnsBaseDim,
    selection: Option<&MeshSelection>,
    options: Option<&CgnsReadOptions>,
    manifest: Option<&MeshManifest>,
    time_meta: Option<&SolutionTime>,
) -> Result<UMesh, MefikitIOError> {
    let z_type = read_string_data(&find_first_child_with_label(zone, "ZoneType_t")?)?;
    if z_type != "Unstructured" {
        return Err(MefikitIOError::Parse(format!(
            "unsupported zone type: {z_type}"
        )));
    }
    let coords = read_coordinates(zone, base_dim.phys_dim)?;
    let mut mesh = UMesh::new(coords.into_shared());
    let omit_polyhedron_faces = manifest.is_some_and(|m| m.synthetic_polyhedron_faces);
    let elements = read_elements(&mut mesh, zone, omit_polyhedron_faces, manifest.is_none())?;
    let cell_dim = Dimension::try_from(base_dim.cell_dim as u8).map_err(MefikitIOError::Parse)?;

    let field_meta = collect_cgns_field_steps(zone, time_meta, manifest)?;
    let field_selection: Option<BTreeMap<String, FieldStepSelection>> = match selection {
        Some(MeshSelection::Fields(fields)) => {
            let mut map = BTreeMap::new();
            for (name, step_sel) in fields {
                let Some(meta) = field_meta.get(name) else {
                    return Err(MefikitIOError::MalformedFile(format!(
                        "CGNS file has no field named {name:?}"
                    )));
                };
                map.insert(
                    name.clone(),
                    resolve_field_step_selection(
                        name,
                        meta.is_series,
                        meta.steps.len(),
                        Some(step_sel),
                    )?,
                );
            }
            Some(map)
        }
        _ => None,
    };

    let node_ids: Vec<usize> = (0..mesh.coords().nrows()).collect();
    let read_ctx = SolutionReadContext {
        elements: &elements,
        node_ids: &node_ids,
        cell_dim,
        selection: field_selection.as_ref(),
        time_meta,
        manifest,
        field_steps: &field_meta,
    };
    read_solution_fields(zone, &mut mesh, &read_ctx)?;

    let mut groups = if let Some(m) = manifest {
        read_groups_from_manifest(zone, &elements, &mut mesh, m, options)?
    } else {
        BTreeMap::new()
    };
    let standard_groups = read_groups_standard(zone, &elements, &mut mesh, options, manifest)?;
    for (name, ids) in standard_groups {
        merge_group_ids(&mut groups, name, ids);
    }
    mesh.set_groups(groups);
    Ok(mesh)
}

fn read_file_internal(
    path: &Path,
    selection: Option<&FileSelection>,
    options: Option<&CgnsReadOptions>,
) -> Result<(MeshFile, Option<Manifest>), MefikitIOError> {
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
            for section in children_with_label(&zone, "Elements_t")? {
                let code = read_element_type(&section)?;
                let mapped = CGNS_MAPPING.to_element(code as u32).ok();
                let synthetic_ngon = detect_synthetic_faces
                    && mapped == Some(ElementType::PGON)
                    && is_synthetic_ngon_section(&section);
                if (omit_synthetic_faces || synthetic_ngon) && mapped == Some(ElementType::PGON) {
                    continue;
                }
                let range = read_element_range(&section)?;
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
                            GroupRecord::CgnsBoundary {
                                family: Some(family),
                                ..
                            } => groups.push(family.clone()),
                            GroupRecord::CgnsFamily { family_names, .. } => {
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

// ── CGNS writer ──────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
struct CgnsFieldLayout {
    component_names: Vec<String>,
    trailing_shape: Vec<usize>,
}

fn write_field_data(
    mesh: &UMeshView,
    spec: &FieldSpec,
    point: Option<&TimePoint>,
) -> Option<ArrayD<f64>> {
    match spec.support {
        SeriesSupport::Cells(dim) => {
            let name = match point {
                Some(tp) => super::timeline::field_name(spec, tp),
                None => spec.name.clone(),
            };
            flatten_field_for_dim(mesh, &name, dim)
        }
        SeriesSupport::Node => {
            let name = match point {
                Some(tp) => super::timeline::field_name(spec, tp),
                None => spec.name.clone(),
            };
            let view = mesh.node_field(&name)?;
            if view.values.ndim() == 0 || view.values.shape()[0] != view.ids.len() {
                return None;
            }
            Some(view.values.to_owned())
        }
    }
}

fn field_spec_trailing_shape(mesh: &UMeshView, spec: &FieldSpec) -> Option<Vec<usize>> {
    let names: Vec<String> = if spec.is_series {
        spec.steps
            .iter()
            .map(|point| super::timeline::field_name(spec, point))
            .collect()
    } else {
        vec![spec.name.clone()]
    };
    match spec.support {
        SeriesSupport::Cells(dim) => names.into_iter().find_map(|name| {
            let field = mesh.field(&name, Some(dim))?;
            let array = field.0.values().next()?;
            (array.ndim() > 0).then(|| array.shape()[1..].to_vec())
        }),
        SeriesSupport::Node => names.into_iter().find_map(|name| {
            let view = mesh.node_field(&name)?;
            (view.values.ndim() > 0).then(|| view.values.shape()[1..].to_vec())
        }),
    }
}

fn unique_cgns_component_name(
    base: &str,
    component: usize,
    used: &mut BTreeSet<String>,
) -> Result<String, MefikitIOError> {
    if base.is_empty() || !base.is_ascii() || base.contains('/') || base.starts_with('.') {
        return Err(MefikitIOError::Encode(format!(
            "name {base:?} is not a valid CGNS node name stem"
        )));
    }
    for extra in 0.. {
        let suffix = if extra == 0 {
            format!("_{component}")
        } else {
            format!("_{component}_{extra}")
        };
        let max_stem = 32usize.saturating_sub(suffix.len());
        if max_stem == 0 {
            return Err(MefikitIOError::Encode(format!(
                "cannot derive a CGNS component name for {base:?} at component {component}"
            )));
        }
        let stem = &base[..base.len().min(max_stem)];
        let candidate = format!("{stem}{suffix}");
        validate_cgns_name(&candidate)?;
        if used.insert(candidate.clone()) {
            return Ok(candidate);
        }
    }
    unreachable!()
}

fn build_cgns_field_layouts(
    mesh: &UMeshView,
    specs: &[FieldSpec],
) -> Result<BTreeMap<String, CgnsFieldLayout>, MefikitIOError> {
    let mut used: BTreeSet<String> = specs.iter().map(|spec| spec.name.clone()).collect();
    used.extend(["GridLocation".to_string(), "PointList".to_string()]);
    let mut layouts = BTreeMap::new();
    for spec in specs {
        if cgns_solution_location(spec).is_none() {
            continue;
        }
        let Some(trailing_shape) = field_spec_trailing_shape(mesh, spec) else {
            continue;
        };
        let n_components = trailing_shape.iter().product::<usize>().max(1);
        let reserved =
            matches!(spec.name.as_str(), "GridLocation" | "PointList") || spec.name.len() > 32;
        let component_names = if n_components <= 1 && !reserved {
            validate_cgns_name(&spec.name)?;
            vec![spec.name.clone()]
        } else if n_components <= 1 {
            vec![unique_cgns_component_name(&spec.name, 0, &mut used)?]
        } else {
            let mut names = Vec::with_capacity(n_components);
            for component in 0..n_components {
                names.push(unique_cgns_component_name(
                    &spec.name, component, &mut used,
                )?);
            }
            names
        };
        layouts.insert(
            spec.name.clone(),
            CgnsFieldLayout {
                component_names,
                trailing_shape,
            },
        );
    }
    Ok(layouts)
}

fn split_cgns_components(
    field_name: &str,
    flat: &ArrayD<f64>,
    layout: &CgnsFieldLayout,
) -> Result<Vec<(String, ArrayD<f64>)>, MefikitIOError> {
    if flat.ndim() == 0 {
        return Err(MefikitIOError::InvalidMesh(format!(
            "field {field_name:?} has no element axis"
        )));
    }
    if flat.shape()[1..] != layout.trailing_shape[..] {
        return Err(MefikitIOError::InvalidMesh(format!(
            "field {field_name:?} changes its trailing shape between steps"
        )));
    }
    let n_rows = flat.shape()[0];
    let n_components = layout.component_names.len();
    let trailing_product = layout.trailing_shape.iter().product::<usize>().max(1);
    if n_components != trailing_product {
        return Err(MefikitIOError::InvalidMesh(format!(
            "field {field_name:?} has inconsistent component metadata"
        )));
    }
    let standard = flat.as_standard_layout();
    let mut out = Vec::with_capacity(n_components);
    if n_components == 1 {
        let values: Vec<f64> = standard.iter().copied().collect();
        let data = ArrayD::from_shape_vec(IxDyn(&[n_rows]), values)?;
        out.push((layout.component_names[0].clone(), data));
    } else {
        let rows = standard
            .view()
            .into_shape_with_order((n_rows, n_components))?;
        for component in 0..n_components {
            let values: Vec<f64> = (0..n_rows).map(|row| rows[[row, component]]).collect();
            let data = ArrayD::from_shape_vec(IxDyn(&[n_rows]), values)?;
            out.push((layout.component_names[component].clone(), data));
        }
    }
    Ok(out)
}

fn write_fields_and_time(
    base: &Group,
    zone: &Group,
    mesh: &UMeshView,
    options: &CgnsWriteOptions,
    manifest: &mut MeshManifest,
    report: &mut WriteReport,
) -> Result<bool, MefikitIOError> {
    let cell_dim = mesh.topological_dimension().unwrap_or(Dimension::D3);
    let layout = BlockLayout::new(mesh);
    let specs = collect_field_specs(mesh)?;
    let resolved = resolve_timeline(&specs, &options.timeline)?;
    report.warnings.extend(resolved.warnings.clone());
    manifest.timeline = resolved.timeline.clone();
    let layouts = build_cgns_field_layouts(mesh, &specs)?;

    let mut static_by_location: BTreeMap<CgnsSolutionLocation, Vec<&FieldSpec>> = BTreeMap::new();
    let mut series_by_location: BTreeMap<CgnsSolutionLocation, Vec<&FieldSpec>> = BTreeMap::new();
    for spec in &specs {
        let Some(location) = cgns_solution_location(spec) else {
            report.warnings.push(format!(
                "CGNS cannot represent field {:?} on dimension {:?}; skipped",
                spec.name, spec.support
            ));
            continue;
        };
        if !layouts.contains_key(&spec.name) {
            continue;
        }
        if spec.is_series {
            series_by_location.entry(location).or_default().push(spec);
        } else {
            static_by_location.entry(location).or_default().push(spec);
        }
    }

    let mut write_solution = |sol_name: &str,
                              location: CgnsSolutionLocation,
                              specs: &[&FieldSpec],
                              point: Option<&TimePoint>|
     -> Result<(), MefikitIOError> {
        let solution = write_named_group(zone, sol_name, "FlowSolution_t", "MT")?;
        write_grid_location(&solution, location.grid_location())?;
        match location {
            CgnsSolutionLocation::Vertex => {
                let ids: Vec<usize> = mesh.node_support_ids();
                write_point_list(&solution, &ids)?;
            }
            CgnsSolutionLocation::Cells(dim) => {
                write_point_list(&solution, &global_ids_of_dim(&layout, dim))?;
            }
        }
        for spec in specs {
            if let Some(tp) = point
                && !has_step(spec, tp)
            {
                continue;
            }
            let Some(field_layout) = layouts.get(&spec.name) else {
                continue;
            };
            let Some(flat) = write_field_data(mesh, spec, point) else {
                continue;
            };
            for (name, data) in split_cgns_components(&spec.name, &flat, field_layout)? {
                write_data_array(&solution, &name, &data)?;
            }
            let support_record = match spec.support {
                SeriesSupport::Cells(dim) => SupportRecord::Cells {
                    dimension: usize::from(u8::from(dim)),
                },
                SeriesSupport::Node => SupportRecord::Nodes,
            };
            let steps = if spec.is_series {
                spec.steps
                    .iter()
                    .filter_map(|p| {
                        resolved.index_of(p).map(|idx| StepRecord {
                            step: p.step,
                            time: p.time,
                            substep: p.substep,
                            timeline_index: idx,
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };
            manifest.fields.insert(
                spec.name.clone(),
                FieldRecord {
                    support: support_record,
                    is_series: spec.is_series,
                    steps,
                    component_names: field_layout.component_names.clone(),
                    trailing_shape: field_layout.trailing_shape.clone(),
                },
            );
        }
        Ok(())
    };

    for (location, specs) in &static_by_location {
        let sol_name = format!("Solution_Static_{}", location.suffix(cell_dim));
        write_solution(&sol_name, *location, specs, None)?;
    }

    if !resolved.timeline.is_empty() {
        let mut primary_rows: Vec<String> = Vec::with_capacity(resolved.timeline.len());
        let mut location_order: Vec<CgnsSolutionLocation> =
            series_by_location.keys().copied().collect();
        location_order.sort_by_key(|location| location.priority());
        let mut location_rows: BTreeMap<String, Vec<String>> = location_order
            .iter()
            .map(|location| {
                (
                    location.suffix(cell_dim),
                    Vec::with_capacity(resolved.timeline.len()),
                )
            })
            .collect();

        for (step_idx, point) in resolved.timeline.iter().enumerate() {
            let mut step_names: Vec<(CgnsSolutionLocation, String)> = Vec::new();
            for location in &location_order {
                let suffix = location.suffix(cell_dim);
                let specs = series_by_location
                    .get(location)
                    .cloned()
                    .unwrap_or_default();
                let present: Vec<&FieldSpec> = specs
                    .iter()
                    .copied()
                    .filter(|spec| has_step(spec, point))
                    .collect();
                if present.is_empty() {
                    location_rows
                        .get_mut(&suffix)
                        .expect("location_rows was initialized")
                        .push("Null".to_string());
                    continue;
                }
                let sol_name = format!("Solution_{step_idx}_{suffix}");
                write_solution(&sol_name, *location, &present, Some(point))?;
                location_rows
                    .get_mut(&suffix)
                    .expect("location_rows was initialized")
                    .push(sol_name.clone());
                step_names.push((*location, sol_name));
            }
            let primary = step_names
                .iter()
                .min_by_key(|(location, _)| location.priority())
                .map(|(_, name)| name.clone())
                .unwrap_or_else(|| "Null".to_string());
            primary_rows.push(primary);
        }

        let n_steps = resolved.timeline.len();
        let n_steps_i32 = i32::try_from(n_steps).map_err(|_| {
            MefikitIOError::Encode("CGNS timeline exceeds the I4 step-count range".to_string())
        })?;
        let bid = base.create_group("BaseIterativeData")?;
        write_node_attrs(&bid, "BaseIterativeData", "BaseIterativeData_t", "I4", 1)?;
        bid.new_dataset::<i32>()
            .shape([1])
            .create(" data")?
            .write(&arr1(&[n_steps_i32]))?;
        let time_values = bid.create_group("TimeValues")?;
        write_node_attrs(&time_values, "TimeValues", "DataArray_t", "R8", 1)?;
        let times: Vec<f64> = resolved.timeline.iter().map(|p| p.time).collect();
        time_values
            .new_dataset::<f64>()
            .shape([times.len()])
            .create(" data")?
            .write(&Array1::from(times))?;
        let iteration_values = bid.create_group("IterationValues")?;
        write_node_attrs(&iteration_values, "IterationValues", "DataArray_t", "I4", 1)?;
        let iterations: Vec<i32> = (0..n_steps_i32).collect();
        iteration_values
            .new_dataset::<i32>()
            .shape([iterations.len()])
            .create(" data")?
            .write(&Array1::from(iterations))?;
        let simulation_type = base.create_group("SimulationType")?;
        write_node_attrs(
            &simulation_type,
            "SimulationType",
            "SimulationType_t",
            "C1",
            1,
        )?;
        write_c1_data(&simulation_type, "TimeAccurate")?;

        let zid = write_named_group(zone, "ZoneIterativeData", "ZoneIterativeData_t", "MT")?;
        write_char_pointer_array(&zid, "FlowSolutionPointers", &primary_rows)?;
        for (suffix, rows) in location_rows {
            let name = format!("FlowSolutionPointers_{suffix}");
            write_char_pointer_array(&zid, &name, &rows)?;
        }
    }
    Ok(!resolved.timeline.is_empty())
}

fn write_groups(
    base: &Group,
    zone: &Group,
    mesh: &UMeshView,
    options: &CgnsWriteOptions,
    manifest: &mut MeshManifest,
    report: &mut WriteReport,
) -> Result<(), MefikitIOError> {
    let mut group_names = mesh.group_names();
    group_names.sort();
    let layout = BlockLayout::new(mesh);
    let cell_dim = mesh.topological_dimension().unwrap_or(Dimension::D3);
    let mut zone_names: BTreeSet<String> = zone.member_names()?.into_iter().collect();
    let mut base_names: BTreeSet<String> = base.member_names()?.into_iter().collect();
    base_names.insert("MefikitManifest".to_string());
    let mut zone_bc: Option<(Group, BTreeSet<String>)> = None;

    for name in group_names {
        let target = options.target_for(&name);
        match target {
            CgnsGroupTarget::Skip => {
                report.warnings.push(format!(
                    "CGNS group {name:?} skipped (no conversion requested)"
                ));
            }
            CgnsGroupTarget::BoundaryCondition {
                bc_type,
                location,
                family,
            } => {
                if zone_bc.is_none() {
                    let node_name = allocate_cgns_node_name("ZoneBC", &mut zone_names)?;
                    let facade = write_named_group(zone, &node_name, "ZoneBC_t", "MT")?;
                    zone_bc = Some((facade, BTreeSet::new()));
                }
                let (facade, facade_names) = zone_bc.as_mut().expect("initialized above");
                let ids = mesh.group_elements(&name);
                let mut by_dim: BTreeMap<Dimension, ElementIds> = BTreeMap::new();
                for (et, indices) in ids.iter_blocks() {
                    if !indices.is_empty() {
                        by_dim
                            .entry(et.dimension())
                            .or_default()
                            .add_block(*et, indices.clone());
                    }
                }
                let mut node_names = Vec::new();
                match location {
                    CgnsBcLocation::Vertex => {
                        let mut nodes: BTreeSet<usize> = BTreeSet::new();
                        for ids in by_dim.values() {
                            for (et, indices) in ids.iter_blocks() {
                                for &idx in indices {
                                    let block = mesh.block(*et).unwrap();
                                    for &n in block.element_connectivity(idx) {
                                        if n != usize::MAX {
                                            nodes.insert(n);
                                        }
                                    }
                                }
                            }
                        }
                        let bc_name = allocate_cgns_node_name(&name, facade_names)?;
                        let bc = write_named_group(facade, &bc_name, "BC_t", "C1")?;
                        write_c1_data(&bc, bc_type)?;
                        write_grid_location(&bc, "Vertex")?;
                        write_point_list(&bc, &nodes.into_iter().collect::<Vec<_>>())?;
                        if let Some(f) = family {
                            write_family_name(&bc, f)?;
                        }
                        node_names.push(bc_name);
                    }
                    CgnsBcLocation::FaceCenter => {
                        let split = by_dim.len() > 1;
                        for (dim, ids) in by_dim {
                            let Some(loc) = cgns_grid_location(dim, cell_dim) else {
                                continue;
                            };
                            let globals = group_global_ids(&layout, &ids);
                            let desired = if split {
                                format!("{}_D{}", name, u8::from(dim))
                            } else {
                                name.clone()
                            };
                            let bc_name = allocate_cgns_node_name(&desired, facade_names)?;
                            let bc = write_named_group(facade, &bc_name, "BC_t", "C1")?;
                            write_c1_data(&bc, bc_type)?;
                            write_grid_location(&bc, loc)?;
                            write_point_list(&bc, &globals)?;
                            if let Some(f) = family {
                                write_family_name(&bc, f)?;
                            }
                            node_names.push(bc_name);
                        }
                    }
                }
                if !node_names.is_empty() {
                    manifest.groups.insert(
                        name.clone(),
                        GroupRecord::CgnsBoundary {
                            bc_type: bc_type.clone(),
                            location: format!("{location:?}"),
                            node_names,
                            family: family.clone(),
                            elements: manifest_group_elements(&mesh.group_elements(&name)),
                        },
                    );
                }
            }
            CgnsGroupTarget::SubRegion | CgnsGroupTarget::Field { .. } => {
                let ids = mesh.group_elements(&name);
                let mut by_dim: BTreeMap<Dimension, ElementIds> = BTreeMap::new();
                for (et, indices) in ids.iter_blocks() {
                    if !indices.is_empty() {
                        by_dim
                            .entry(et.dimension())
                            .or_default()
                            .add_block(*et, indices.clone());
                    }
                }
                let split = by_dim.len() > 1;
                let mut records = Vec::new();
                let mut stored_field_name = None;
                for (dim, ids) in by_dim {
                    let Some(loc) = cgns_grid_location(dim, cell_dim) else {
                        report.warnings.push(format!(
                            "CGNS cannot represent group {name:?} at dimension {dim:?}; skipped"
                        ));
                        continue;
                    };
                    let desired = if split {
                        format!("{}_D{}", name, u8::from(dim))
                    } else {
                        name.clone()
                    };
                    let node_name = allocate_cgns_node_name(&desired, &mut zone_names)?;
                    let sub = zone.create_group(&node_name)?;
                    write_node_attrs(&sub, &node_name, "ZoneSubRegion_t", "I4", 1)?;
                    sub.new_dataset::<i32>()
                        .shape([1])
                        .create(" data")?
                        .write(&arr1(&[i32::from(u8::from(dim))]))?;
                    write_grid_location(&sub, loc)?;
                    write_point_list(&sub, &group_global_ids(&layout, &ids))?;
                    if let CgnsGroupTarget::Field { name: field_name } = target {
                        let desired = field_name
                            .clone()
                            .unwrap_or_else(|| format!("group_{name}"));
                        let mut child_names: BTreeSet<String> =
                            [" data", "GridLocation", "PointList"]
                                .into_iter()
                                .map(String::from)
                                .collect();
                        let fname = allocate_cgns_node_name(&desired, &mut child_names)?;
                        let n_values = ids.iter().count();
                        let flat = ArrayD::from_elem(IxDyn(&[n_values]), 1.0_f64);
                        write_data_array(&sub, &fname, &flat)?;
                        stored_field_name = Some(fname);
                    }
                    records.push(SubRegionRecord {
                        node_name,
                        dimension: Some(usize::from(u8::from(dim))),
                    });
                }
                if !records.is_empty() {
                    manifest.groups.insert(
                        name.clone(),
                        GroupRecord::CgnsSubRegion {
                            nodes: records,
                            field_name: stored_field_name,
                        },
                    );
                }
            }
            CgnsGroupTarget::Family { bc_type } => {
                let family_node_name = allocate_cgns_node_name(&name, &mut base_names)?;
                let fam = base.create_group(&family_node_name)?;
                write_node_attrs(&fam, &family_node_name, "Family_t", "MT", 1)?;
                if let Some(bc_type) = bc_type {
                    let fbc = fam.create_group("FamilyBC")?;
                    write_node_attrs(&fbc, "FamilyBC", "FamilyBC_t", "C1", 1)?;
                    write_c1_data(&fbc, bc_type)?;
                }
                let ids = mesh.group_elements(&name);
                let mut by_dim: BTreeMap<Dimension, ElementIds> = BTreeMap::new();
                for (et, indices) in ids.iter_blocks() {
                    if !indices.is_empty() {
                        by_dim
                            .entry(et.dimension())
                            .or_default()
                            .add_block(*et, indices.clone());
                    }
                }
                let mut records = Vec::new();
                for (i, (dim, ids)) in by_dim.into_iter().enumerate() {
                    let Some(loc) = cgns_grid_location(dim, cell_dim) else {
                        continue;
                    };
                    let desired = format!("FamilyRegion_{}_{}", name, i);
                    let node_name = allocate_cgns_node_name(&desired, &mut zone_names)?;
                    let sub = zone.create_group(&node_name)?;
                    write_node_attrs(&sub, &node_name, "ZoneSubRegion_t", "I4", 1)?;
                    sub.new_dataset::<i32>()
                        .shape([1])
                        .create(" data")?
                        .write(&arr1(&[i32::from(u8::from(dim))]))?;
                    write_grid_location(&sub, loc)?;
                    write_point_list(&sub, &group_global_ids(&layout, &ids))?;
                    write_family_name(&sub, &family_node_name)?;
                    records.push(SubRegionRecord {
                        node_name,
                        dimension: Some(usize::from(u8::from(dim))),
                    });
                }
                manifest.groups.insert(
                    name.clone(),
                    GroupRecord::CgnsFamily {
                        family_names: vec![family_node_name],
                        bc_type: bc_type.clone(),
                        nodes: records,
                    },
                );
            }
        }
    }
    let _ = report;
    Ok(())
}

fn allocate_cgns_node_name(
    base: &str,
    existing: &mut BTreeSet<String>,
) -> Result<String, MefikitIOError> {
    if base.is_empty() || !base.is_ascii() || base.contains('/') || base.starts_with('.') {
        return Err(MefikitIOError::Encode(format!(
            "name {base:?} is not a valid CGNS node name stem"
        )));
    }
    let trimmed = &base[..base.len().min(32)];
    if !existing.contains(trimmed) {
        existing.insert(trimmed.to_string());
        return Ok(trimmed.to_string());
    }
    for i in 1.. {
        let suffix = format!("_{i}");
        let max_stem = 32usize.saturating_sub(suffix.len());
        let stem = &base[..base.len().min(max_stem)];
        let candidate = format!("{stem}{suffix}");
        if !existing.contains(&candidate) {
            existing.insert(candidate.clone());
            return Ok(candidate);
        }
    }
    unreachable!()
}

fn group_global_ids(layout: &BlockLayout, ids: &ElementIds) -> Vec<usize> {
    let mut globals = Vec::new();
    for (et, indices) in ids.iter_blocks() {
        for &local in indices {
            if let Some(global) = layout.type_local_to_global(*et, local) {
                globals.push(global);
            }
        }
    }
    globals.sort_unstable();
    globals.dedup();
    globals
}

fn write_family_name(parent: &Group, name: &str) -> Result<(), MefikitIOError> {
    let node = parent.create_group("FamilyName")?;
    write_node_attrs(&node, "FamilyName", "FamilyName_t", "C1", 1)?;
    write_c1_data(&node, name)?;
    Ok(())
}

fn write_cgns_manifest(base: &Group, manifest: &Manifest) -> Result<(), MefikitIOError> {
    let text = manifest.to_json()?;
    write_descriptor(base, "MefikitManifest", &text)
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

    let mut manifest = Manifest::default();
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
        let mut mesh_manifest = MeshManifest {
            space_dimension: Some(view.space_dimension()),
            synthetic_polyhedron_faces,
            ..Default::default()
        };
        let _has_time = write_fields_and_time(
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

fn merge_mesh(existing: &UMesh, incoming: &UMesh) -> UMesh {
    let mut merged = incoming.clone();
    // Preserve unloaded cell fields from existing mesh.
    for (existing_et, existing_block) in existing.blocks() {
        let Some(target) = merged.element_blocks.get_mut(existing_et) else {
            continue;
        };
        for (name, values) in &existing_block.fields {
            if !target.fields.contains_key(name) {
                target.fields.insert(name.clone(), values.clone());
            }
        }
    }
    // Preserve unloaded node fields.
    if let Some(existing_block) = existing.node_block() {
        for (name, values) in &existing_block.fields {
            if merged.node_field(name).is_none() {
                let ids = existing.node_block_ids().unwrap().to_vec();
                let _ = merged.set_node_field(name, values.clone());
                let _ = ids;
            }
        }
    }
    // Preserve groups not explicitly present on the incoming mesh.
    let incoming_groups: BTreeSet<String> = merged.group_names().into_iter().collect();
    for group_name in existing.group_names() {
        if !incoming_groups.contains(&group_name) {
            let ids = existing.group_elements(&group_name);
            merged.add_to_group(&group_name, &ids);
        }
    }
    merged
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

fn write_cgns_update(
    path: &Path,
    meshes: &[(&str, &UMesh)],
    options: Option<&CgnsWriteOptions>,
) -> Result<WriteReport, MefikitIOError> {
    if !path.exists() {
        let opts = options.cloned().unwrap_or_default();
        return write_cgns_fresh(path, meshes, &opts);
    }
    let existing_structure = inspect_internal(path, None)?;
    for (mesh_name, info) in &existing_structure.meshes {
        if !info.unsupported_element_types.is_empty() {
            return Err(MefikitIOError::InvalidMesh(format!(
                "cannot update mesh {mesh_name:?}: the existing CGNS file contains unsupported \
                 element type(s) {:?}; update mode would delete them",
                info.unsupported_element_types
            )));
        }
    }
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
                .insert(name.to_string(), merge_mesh(previous, mesh));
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
            write_cgns_fresh(path, meshes, opts)
        }
        WriteMode::Overwrite => write_cgns_fresh(path, meshes, opts),
        WriteMode::Update => write_cgns_update(path, meshes, options),
    }
}

// Keep clippy quiet about test-only HDF guard import used by inline test below.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::StepSelection;
    use crate::io::hdf_utils::hdf5_test_guard;
    use crate::mesh::FieldBase;
    use crate::mesh_examples as me;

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
        // Manifest restores exact per-field steps/times.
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

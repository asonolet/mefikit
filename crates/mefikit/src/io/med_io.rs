//! HDF5 layout of a MED mesh file.
//!
//! A MED file is an ordinary HDF5 file: groups, datasets and attributes only.
//! No custom HDF5 types are required beyond standard *fixed-size* compound /
//! array types. This page describes the layout that mefikit both writes and
//! reads (verified against `medcoupling`), so you can implement your own
//! reader/writer with plain HDF5 bindings.
//!
//! ## Top-level layout
//!
//! ```text
//! <file>
//! ├── INFOS_GENERALES/          group  — MED library version
//! │     attrs: MAJ=3, MIN=0, REL=8
//! ├── ENS_MAA/                  group  — "ensembles" (all meshes)
//! │   └── <mesh_name>/          group  — one subgroup per mesh
//! │         attrs: DIM, ESP, REP, UNT, UNI, SRT, NOM, DES, TYP
//! │         └── -<step>-<step>/ group  — time step (LT*8 = 40 chars)
//! │               attrs: CGT=1, NDT=-1, NOR=-1, PDT=-1.0
//! │               ├── CHA/     group  — mesh-level state (currently empty)
//! │               ├── NOE/     group  — nodes
//! │               └── MAI/     group  — element blocks
//! ├── FAS/                        group  — families / groups
//! │   └── <mesh_name>/
//! │       └── ELEME/
//! │           ├── FAMILLE_ZERO/  group (attr NUM=0)
//! │           └── FAM_<n>_/      group (attr NUM=<n>)
//! │                 ├── GRO/     group (attr NBR=<count>)
//! │                 │   └── NOM  dataset — array of 80×int8 slots
//! └── CHA/                        group  — all fields (may be absent)
//! ```
//!
//! ## Coordinate system / mesh group attributes
//!
//! On the mesh group (`ENS_MAA/<mesh_name>`):
//!
//! | name | type | meaning |
//! |------|------|---------|
//! | `DIM` | 1×int64 | spatial dimension (the number of coordinates) |
//! | `ESP` | 1×int64 | same value as `DIM` |
//! | `REP` | 1×int64 | coordinate reference (0 = cartesian/full) |
//! | `UNT` | fixed bytes | units of coordinates (blank = none) |
//! | `UNI` | fixed bytes | user-defined coordinate names (blank = none) |
//! | `SRT` | 1×int64 | sorting flag (1) |
//! | `NOM` | fixed bytes | coordinate names, one 16-char slot each, space
//! |       |            | padded (`"X" "Y" "Z"` for a 3-D mesh) |
//! | `DES` | fixed bytes | free-form description |
//! | `TYP` | 1×int64 | mesh type (0 = unstructured) |
//!
//! `NOM` is written as a single fixed-ASCII byte string of `16 * DIM` bytes
//! (one 16-char slot per coordinate).
//!
//! ## Nodes (`NOE`)
//!
//! ```text
//! NOE/
//!   attrs: CGT=1, CGS=1, PFL="MED_NO_PROFILE_INTERNAL"
//!   COO/       dataset   f64, shape [n_coords×n_nodes]; SoA unless ILC=0
//!              attrs: CGT=1, NBR=n_nodes
//! ```
//!
//! `COO` is stored **column-major**: consecutive values are the 1st
//! coordinate of every node, then the 2nd coordinate of every node, etc.
//! This is the opposite of mefikit's in-memory row-major `[node, coord]`
//! array, so the write path transposes it.
//!
//! ## Element blocks (`MAI`)
//!
//! ```text
//! MAI/
//!   attrs: CGT=1
//!   └── <MED_type>/            one subgroup per element type
//!         attrs: CGT=1, CGS=1, GEO=<geo-code>, PFL="MED_NO_PROFILE_INTERNAL"
//!         NOD/   dataset   i64, shape [n_nodes_per_elem × n_cells]; SoA unless ILC=0
//!                attrs: CGT=1, NBR=n_cells
//!         FAM/   dataset   int64, shape [n_cells]  (only if any family id ≠ 0)
//!                attrs: CGT=1, NBR=n_cells
//! ```
//!
//! * `GEO` is the MED geometry code (see [`ElementType::med_geo_code`]). For
//!   a regular (whole) element-block, connectivity lives in `NOD`.
//! * Node indices inside `NOD` are **1-based** and are written in Fortran
//!   order (`n` blocks of `n_nodes` values). mefikit's connectivity is
//!   already laid out in the MED node order; on read, MED fields are 0-based
//!   by subtracting one. `TET4`/`TET10` are permuted between VTK and MED
//!   ordering (see [`ElementType::med_permutation`]).
//! * `FAM` holds the family id of every cell. Family id 0 (the implicit
//!   "no group" family) is **not** written: the whole `FAM` dataset is
//!   omitted when all cells belong to family 0.
//!
//! ### Regular blocks
//!
//! A *regular* block writes a `NOD` dataset shaped `[n_nodes_per_elem ×
//! n_cells]` where each column is one cell whose nodes are stored in MED
//! order : the dataset has `n_cells` rows.
//!
//! ### Polygonal blocks (`PGON`, `POE` for polyhedra)
//!
//! ```text
//! PGON/            (or POE for polyhedra)
//!   attrs: CGT=1, CGS=1, GEO=400 (PGON) / 500 (POE), PFL="..."
//!   NOD/   dataset   u64 — flat, 1-based node id per face-corner
//!          attrs: CGT=1, NBR=<len>
//!   INN/   dataset   u64 — 1-based cumulative end offset per face (size n_faces+1)
//!          attrs: CGT=1, NBR=<len>
//!   IFN/   dataset   u64 — 1-based cumulative end offset per poly (size n_poly+1)
//!          attrs: CGT=1, NBR=<len>        (polyhedra only)
//!   FAM/   dataset   int64 — per-poly family id (as above)
//! ```
//!
//! Polygons use `INN` to say where each face's corners end; polyhedra add
//! `IFN` to say where each polyhedron's faces end. `NOD` lists every face
//! corner in order (1-based).
//!
//! ## Groups / families (`FAS`)
//!
//! ```text
//! FAS/
//! └── <mesh_name>/
//!     └── ELEME/
//!         ├── FAMILLE_ZERO/      attr NUM=0 (always present)
//!         └── FAM_<n>_/          attr NUM=<n>
//!                 └── GRO/
//!                     NBR/       attr: count of groups in this family
//!                     NOM/       dataset : array of fixed-size names
//! ```
//!
//! * Family numbers form a single namespace shared by every element block.
//!   Element-family numbers are **negative** (`-1, -2, …`), following the MED
//!   format convention (node-family numbers would be positive).
//! * Family id 0 is represented by the mandatory `FAMILLE_ZERO` group; it
//!   groups the cells that belong to no named group.
//! * Each named family `n < 0` gets a `FAM_<n>_` group whose `NUM` attribute
//!   is its numeric family id. Cells from different element blocks share a
//!   family when they belong to the same set of named groups.
//! * The actual group *names* are stored under `GRO/`:
//!   * `NBR` : an integer attribute giving the number of group names.
//!   * `NOM` : a **dataset** whose element type is an HDF5 array of 80
//!     `int8`-valued elements (`H5T_ARRAY`, i.e. `(80,)` int8). Each element
//!     is one group name, left-aligned and padded with spaces to exactly 80
//!     bytes. It must be written as a *fixed-array* of 80 signed bytes — a
//!     plain 1-D byte-string or variable-length string is **not** accepted by
//!     the reference MED readers.
//!
//! ## Fields (`CHA`)
//!
//! All field data lives in `CHA`, which may be absent. Each field is a
//! subgroup named after the field. Cell fields (including fields on `VERTEX`
//! blocks, written as `MAI.PO1`) use an `MAI.<MED_type>` step subgroup; node
//! fields use a `NOE` step subgroup.
//!
//! ```text
//! CHA/<field_name>/
//!   attrs: TYP=6 (MED_FLOAT64), NCO=<n_components>, MAI="mesh",
//!          UNI="", UNT="", NOM=<16-char × n_components fixed bytes>
//!   └── 0000000000000000000100000000000000000000/     group — iteration, time
//!         attrs: NDT=1, NOR=0, PDT=0.0, RDT=-1, ROR=-1
//!         └── MAI.<MED_type>/                        group — per element type
//!               attrs: GAU="", PFL="MED_NO_PROFILE_INTERNAL"
//!               └── MED_NO_PROFILE_INTERNAL/
//!                     attrs: NBR=<n_cells>, NGA=1, GAU=""
//!                     CO /  dataset  f64, shape [n_cells × n_components],
//!                           SoA unless ILC=0
//!                           attrs: CGT=1
//! ```
//!
//! * `NDT`/`NOR` are the MED iteration and sub-iteration indices, `PDT` the
//!   computation time, `RDT`/`ROR` the reference time. mefikit writes `NDT` as
//!   the field step label and `NOR` as the optional substep (`-1` when absent
//!   for a time-series step). A plain/static field uses the conventional
//!   `(NDT=1, NOR=0, PDT=0)` step. External static MED files also use `(0, 0)`
//!   and `(1, 1)` steps; a single-step series with one of those ambiguous
//!   labels is marked with an extra `MEFIKIT_SERIES` attribute on the field
//!   group so it round-trips as a time series.
//! * `NOM` stores one 16-char name per field component: the field name for a
//!   scalar field, or `V1`, `V2`, … for multi-component fields. It is a
//!   fixed-ascii attribute of exactly `16 * NCO` bytes.
//! * The `CO` dataset stores `n_cells × n_components` in **Fortran order**
//!   (component-major: all cells of component 1, then all cells of component
//!   2, …). mefikit transposes its row-major in-memory layout on write.
//!
//! ## File version
//!
//! mefikit declares MED **3.0.8**, the last release of the 3.0 format. The
//! mesh, field and group layouts above are the 3.0 layouts, so files remain
//! readable by MED 4.1.1 through 6.0.x, as well as by 3.x libraries.
//!
//! MED 4.1+ requires two extra field attributes (`LEN` and `LGC`) to expose a
//! field's support through the modern `MEDfieldnEntityType` /
//! `MEDfieldGeometryType` APIs. Both are HDF5 **bitfield** attributes, which
//! the safe `hdf5-metno` API cannot write. Declaring a 4.1+ version without
//! them is worse than declaring 3.0.8: some 4.1+ readers (MEDCoupling 4.2,
//! for example) trust the declared version, call the modern API, and fail or
//! crash when the attributes are absent. With a 3.0.8 version they use the
//! legacy field API, which reads mefikit's fields correctly.
//!
//! ## Interlace modes
//!
//! MED 5.1+ stores the on-disk interlace mode of each dataset in its `ILC`
//! attribute: `0` is `MED_FULL_INTERLACE` (entity-major / AoS, for example
//! `x0,y0,z0,x1,y1,z1,…`) and `1` is `MED_NO_INTERLACE` (component-major /
//! SoA). Files without `ILC` use the legacy MED 3.0 SoA layout. mefikit reads
//! all three forms for coordinates, regular connectivity and `CO` fields, and
//! writes explicit `ILC=1` datasets.
//!
//! ## Byte-format conventions
//!
//! * All names in the file are fixed-width ASCII, padded with spaces, never
//!   NUL-terminated strings: group names are 80 bytes; coordinate names are
//!   16 bytes; field component names are 16 bytes.
//! * MED uses 1-based indexing on disk for `NOD`/`INN`/`IFN`; mefikit stores
//!   0-based indices in memory.
//! * `<step>` groups and dataset names that look like numbers are just group /
//!   dataset names — they carry no numeric meaning to HDF5 itself.

use super::container::FieldStepSelection;
use super::error::MefikitIOError;
use super::hdf_utils::read_group_attr;
use crate::mesh::ConnectivityView;
use crate::mesh::Dimension;
use crate::mesh::ElementBlock;
use crate::mesh::ElementBlockView;
use crate::mesh::ElementType;
use crate::mesh::IntoElementBlockEntry;
use crate::mesh::Regularity;
use crate::mesh::UMesh;
use crate::mesh::UMeshView;
use crate::tools::timeseries::{FieldKey, TimeStep};

use hdf5_metno::types::FixedAscii;
use hdf5_metno::types::TypeDescriptor;
use hdf5_metno::types::VarLenAscii;
use hdf5_metno::{Dataset, File, Group};
use ndarray as nd;
use ndarray::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(test)]
use std::path::Path;

/// Default MED profile name, used both as the `PFL` attribute value and as the
/// profile subgroup name.
const MED_NO_PROFILE: &str = "MED_NO_PROFILE_INTERNAL";

impl ElementType {
    pub fn med_name(self) -> &'static str {
        self.med_name_opt()
            .unwrap_or_else(|| panic!("MED does not support element type {self:?}"))
    }

    fn med_name_opt(self) -> Option<&'static str> {
        Some(match self {
            ElementType::VERTEX => "PO1",
            ElementType::SEG2 => "SE2",
            ElementType::SEG3 => "SE3",

            ElementType::TRI3 => "TR3",
            ElementType::TRI6 => "TR6",
            ElementType::TRI7 => "TR7",

            ElementType::QUAD4 => "QU4",
            ElementType::QUAD8 => "QU8",
            ElementType::QUAD9 => "QU9",

            ElementType::TET4 => "TE4",
            ElementType::TET10 => "T10",

            ElementType::HEX8 => "HE8",
            // MED names for HEX20/HEX27 are H20/H27 but mefikit has no
            // matching element type yet.
            ElementType::WEDGE6 => "PE6",
            ElementType::WEDGE15 => "P15",
            ElementType::PGON => "POG",
            ElementType::PHED => "POE",
            _ => return None,
        })
    }
}

pub fn write(path: impl AsRef<std::path::Path>, mesh: &UMeshView) -> Result<(), MefikitIOError> {
    mesh.validate_time_series_shapes()
        .map_err(MefikitIOError::InvalidMesh)?;
    validate_med_names("mesh", mesh)?;
    let path = path.as_ref();
    super::container::write_atomic(path, |tmp| {
        let file = hdf5_metno::File::create(tmp)?;
        write_general_info(&file)?;
        write_mesh(&file, mesh)?;
        write_fields_named(&file, "mesh", mesh)?;
        Ok(())
    })
}

pub(super) fn write_general_info(file: &File) -> hdf5_metno::Result<()> {
    let info = file.create_group("INFOS_GENERALES")?;

    // 3.0.8 keeps every reader in the legacy field API. A 4.1+ declaration
    // would require the bitfield `LEN`/`LGC` field attributes, which safe
    // `hdf5-metno` cannot write; see the module documentation.
    write_scalar_attr(&info, "MAJ", 3i64)?;
    write_scalar_attr(&info, "MIN", 0i64)?;
    write_scalar_attr(&info, "REL", 8i64)?;

    Ok(())
}

pub(super) fn write_scalar_attr<T: hdf5_metno::H5Type>(
    obj: &hdf5_metno::Location,
    name: &str,
    value: T,
) -> hdf5_metno::Result<()> {
    obj.new_attr::<T>().create(name)?.write_scalar(&value)
}

fn group_or_create(parent: &Group, name: &str) -> hdf5_metno::Result<Group> {
    parent.group(name).or_else(|_| parent.create_group(name))
}

/// Writes a flat dataset with MED's standard `CGT`, `NBR` and `ILC` attributes.
///
/// `n_entities` is MED's `NBR` value: the number of cells, points or offsets,
/// which is not necessarily the number of stored scalar values.
fn write_flat_dataset<T: hdf5_metno::H5Type>(
    parent: &Group,
    name: &str,
    data: &[T],
    n_entities: usize,
) -> hdf5_metno::Result<()> {
    let dataset = parent.new_dataset_builder().with_data(data).create(name)?;
    write_scalar_attr(&dataset, "CGT", 1i64)?;
    write_scalar_attr(&dataset, "NBR", n_entities as i64)?;
    write_scalar_attr(&dataset, "ILC", 1i64)?;
    Ok(())
}

fn write_mesh(file: &File, mesh: &UMeshView) -> Result<(), MefikitIOError> {
    write_mesh_named(file, "mesh", mesh)
}

pub(super) fn write_mesh_named(
    file: &File,
    mesh_name: &str,
    mesh: &UMeshView,
) -> Result<(), MefikitIOError> {
    let ensemble = group_or_create(file, "ENS_MAA")?;
    let med_mesh = ensemble.create_group(mesh_name)?;

    let dim = mesh.coords().shape()[1];

    write_scalar_attr(&med_mesh, "DIM", dim as i64)?;
    write_scalar_attr(&med_mesh, "ESP", dim as i64)?;
    write_scalar_attr(&med_mesh, "REP", 0i64)?;

    // Empty for now, as in the Python reference when no units are supplied.
    write_fixed_bytes_attr::<1>(&med_mesh, "UNT", b"")?;
    write_fixed_bytes_attr::<1>(&med_mesh, "UNI", b"")?;

    write_scalar_attr(&med_mesh, "SRT", 1i64)?;

    // "X", "Y", "Z", each occupying 16 characters.
    let names = ["X", "Y", "Z"];
    let mut nom = Vec::with_capacity(dim * 16);

    for name in names.iter().take(dim) {
        let bytes = name.as_bytes();
        nom.extend_from_slice(bytes);
        nom.resize(nom.len() + 16 - bytes.len(), b' ');
    }

    write_fixed_bytes_attr::<48>(&med_mesh, "NOM", &nom)?;

    write_fixed_bytes_attr::<25>(&med_mesh, "DES", b"Mesh created with mefikit")?;

    write_scalar_attr(&med_mesh, "TYP", 0i64)?;

    let timestep = med_mesh.create_group("-0000000000000000001-0000000000000000001")?;

    write_scalar_attr(&timestep, "CGT", 1i64)?;
    write_scalar_attr(&timestep, "NDT", -1i64)?;
    write_scalar_attr(&timestep, "NOR", -1i64)?;
    write_scalar_attr(&timestep, "PDT", -1.0f64)?;

    // Explicitly create CHA, even though it is empty for now.

    write_nodes(&timestep, &mesh.coords())?;

    let mai = timestep.create_group("MAI")?;
    write_scalar_attr(&mai, "CGT", 1i64)?;

    let (family_numbers, num_to_names) = build_family_plan(mesh)?;

    for (et, block) in mesh.blocks() {
        write_block(&mai, et, &block.view(), &family_numbers[et])?;
    }

    write_families_named(file, mesh_name, &num_to_names)?;

    Ok(())
}

/// Build the global MED family numbering for `mesh`.
///
/// MED uses a single family-number namespace shared by every element block, so
/// two blocks that locally number their families independently must be merged
/// into one namespace before writing. Element-family numbers are negative,
/// counting down from `-1`.
///
/// A family is identified by its *signature*: the sorted set of group names a
/// cell belongs to. Cells from any block that share a signature share a family.
///
/// Returns the per-block family numbers (`0` for cells in no named group) and
/// the global `family number -> group names` map.
type FamilyPlan = (
    BTreeMap<ElementType, Array1<i64>>,
    BTreeMap<i64, Vec<String>>,
);

fn build_family_plan(mesh: &UMeshView) -> Result<FamilyPlan, MefikitIOError> {
    let mut signature_to_num: BTreeMap<Vec<String>, i64> = BTreeMap::new();
    let mut num_to_names: BTreeMap<i64, Vec<String>> = BTreeMap::new();
    let mut per_block: BTreeMap<ElementType, Array1<i64>> = BTreeMap::new();
    let mut next_num: i64 = -1;

    for (&et, block) in mesh.blocks() {
        // Invert the group map: local family id -> sorted group names.
        let mut fid_names: BTreeMap<usize, Vec<String>> = BTreeMap::new();

        for (group_name, family_ids) in block.groups() {
            for &fid in family_ids {
                if fid == 0 {
                    continue;
                }
                fid_names.entry(fid).or_default().push(group_name.clone());
            }
        }

        for names in fid_names.values_mut() {
            names.sort();
        }

        let local_to_global: BTreeMap<usize, i64> = fid_names
            .iter()
            .map(|(&fid, names)| {
                let num = *signature_to_num.entry(names.clone()).or_insert_with(|| {
                    let num = next_num;
                    next_num -= 1;
                    num_to_names.insert(num, names.clone());
                    num
                });
                (fid, num)
            })
            .collect();

        let mut fam_numbers = Array1::<i64>::zeros(block.len());
        for (index, &fid) in block.families().iter().enumerate() {
            if fid == 0 {
                continue;
            }
            let Some(&num) = local_to_global.get(&fid) else {
                return Err(MefikitIOError::InvalidMesh(format!(
                    "element block {et:?} references family id {fid} with no matching FAS \
                     family definition; cannot write MED groups"
                )));
            };
            if let Some(slot) = fam_numbers.get_mut(index) {
                *slot = num;
            }
        }
        if block.families().len() != block.len() {
            return Err(MefikitIOError::InvalidMesh(format!(
                "element block {et:?} has {} family ids for {} elements",
                block.families().len(),
                block.len()
            )));
        }
        per_block.insert(et, fam_numbers);
    }

    Ok((per_block, num_to_names))
}

fn write_nodes(timestep: &Group, coords: &ArrayView2<f64>) -> hdf5_metno::Result<()> {
    let noe = timestep.create_group("NOE")?;

    write_scalar_attr(&noe, "CGT", 1i64)?;
    write_scalar_attr(&noe, "CGS", 1i64)?;

    write_fixed_bytes_attr::<23>(&noe, "PFL", MED_NO_PROFILE.as_bytes())?;

    let coo_data: Vec<f64> = {
        let (n, dim) = coords.dim();
        let mut out = Vec::with_capacity(n * dim);

        for d in 0..dim {
            for n in 0..n {
                out.push(coords[[n, d]]);
            }
        }

        out
    };

    write_flat_dataset(&noe, "COO", &coo_data, coords.nrows())?;

    Ok(())
}

impl ElementType {
    fn med_permutation(self) -> Option<&'static [usize]> {
        match self {
            // VTK→MED: swap nodes 2↔3 (self-inverse, used on both read and write paths).
            ElementType::TET4 => Some(&[0, 1, 3, 2]),
            ElementType::TET10 => Some(&[0, 1, 3, 2, 4, 8, 7, 6, 5, 9]),
            // VTK→MED: MED node 0 is top-left-front, VTK node 0 is bottom-left-front.
            // Maps VTK bottom(0,1,2,3) → MED bottom(4,5,6,7), VTK top(4,5,6,7) → MED top(0,1,2,3).
            // Self-inverse.
            ElementType::WEDGE6 => Some(&[3, 4, 5, 0, 1, 2]),
            ElementType::WEDGE15 => Some(&[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 12, 13, 14]),
            ElementType::HEX8 => Some(&[4, 5, 6, 7, 0, 1, 2, 3]),
            _ => None,
        }
    }
}

fn reorder_connectivity(conn: &ArrayView2<usize>, permutation: Option<&[usize]>) -> Array2<usize> {
    let Some(p) = permutation else {
        return conn.to_owned();
    };

    let mut out = Array2::<usize>::zeros((conn.nrows(), p.len()));

    for (new_j, &old_j) in p.iter().enumerate() {
        out.column_mut(new_j).assign(&conn.column(old_j));
    }

    out
}

fn write_fam_dataset(
    parent: &Group,
    families: ndarray::ArrayView1<'_, i64>,
) -> hdf5_metno::Result<()> {
    if families.iter().all(|&f| f == 0) {
        return Ok(());
    }
    let fam_data: Vec<i64> = families.to_vec();
    write_flat_dataset(parent, "FAM", &fam_data, fam_data.len())?;
    Ok(())
}

impl ElementType {
    /// Numeric MED geometry-type code written as the "GEO" attribute on every
    /// cell group. Some MED tools reject a cell group without it. Codes follow
    /// MED's convention: dim*100 + n_nodes (point = 1); polygons/polyhedra use
    /// 400/500. Same values as the reference meshio `med_geo_code` map.
    fn med_geo_code(self) -> Option<i64> {
        Some(match self {
            ElementType::VERTEX => 1,
            ElementType::SEG2 => 102,
            ElementType::SEG3 => 103,
            ElementType::TRI3 => 203,
            ElementType::TRI6 => 206,
            ElementType::TRI7 => 207,
            ElementType::QUAD4 => 204,
            ElementType::QUAD8 => 208,
            ElementType::QUAD9 => 209,
            ElementType::TET4 => 304,
            ElementType::TET10 => 310,
            ElementType::WEDGE6 => 306,
            ElementType::WEDGE15 => 315,
            ElementType::HEX8 => 308,
            ElementType::PGON => 400,
            ElementType::PHED => 500,
            _ => return None,
        })
    }
}

fn write_block_group(mai: &Group, med_type: &str, geo_code: i64) -> hdf5_metno::Result<Group> {
    let group = mai.create_group(med_type)?;
    write_scalar_attr(&group, "CGT", 1i64)?;
    write_scalar_attr(&group, "CGS", 1i64)?;
    write_scalar_attr(&group, "GEO", geo_code)?;
    write_fixed_bytes_attr::<23>(&group, "PFL", MED_NO_PROFILE.as_bytes())?;
    Ok(group)
}

fn write_regular(
    mai: &Group,
    element_type: ElementType,
    regular: &ElementBlockView,
    fam_numbers: &Array1<i64>,
) -> Result<(), MefikitIOError> {
    let conn = match &regular.connectivity {
        ConnectivityView::Regular(pc) => pc,
        _ => panic!("A Regular block must contain a regular connectivity."),
    };
    let med_type = element_type.med_name_opt().ok_or_else(|| {
        MefikitIOError::InvalidMesh(format!(
            "MED does not support element type {:?}",
            element_type
        ))
    })?;
    let geo_code = element_type.med_geo_code().ok_or_else(|| {
        MefikitIOError::InvalidMesh(format!(
            "MED does not support element type {:?}",
            element_type
        ))
    })?;

    let group = write_block_group(mai, med_type, geo_code)?;
    let med_conn = reorder_connectivity(conn, element_type.med_permutation());

    let mut flat: Vec<i64> = Vec::with_capacity(med_conn.len());

    // MED expects column-major ordering and signed 64-bit indices.
    for j in 0..med_conn.ncols() {
        for i in 0..med_conn.nrows() {
            flat.push((med_conn[[i, j]] + 1) as i64);
        }
    }

    write_flat_dataset(&group, "NOD", &flat, med_conn.nrows())?;

    write_fam_dataset(&group, fam_numbers.view())?;

    Ok(())
}

fn write_families_named(
    file: &File,
    mesh_name: &str,
    num_to_names: &BTreeMap<i64, Vec<String>>,
) -> hdf5_metno::Result<()> {
    let fas = group_or_create(file, "FAS")?;
    let families = fas.create_group(mesh_name)?;

    let family_zero = families.create_group("FAMILLE_ZERO")?;
    write_scalar_attr(&family_zero, "NUM", 0i64)?;

    if num_to_names.is_empty() {
        return Ok(());
    }

    let elem = families.create_group("ELEME")?;

    for (&num, names) in num_to_names {
        let gname = format!("FAM_{num}_");
        let fam_group = elem.create_group(&gname)?;
        write_scalar_attr(&fam_group, "NUM", num)?;

        if names.is_empty() {
            continue;
        }

        let gro = fam_group.create_group("GRO")?;
        write_scalar_attr(&gro, "NBR", names.len() as i64)?;

        // NOM: the MED library stores each group name as a fixed-size array of
        // (MED_GROUPE_NAME_SIZE) signed bytes, space-padded — i.e. an H5T_ARRAY
        // of 80 int8 per element. Neither plain int8 arrays nor HDF5 strings are
        // accepted by the MED reader for this dataset, so we must reproduce the
        // exact layout.
        let slots: Vec<[i8; MED_GROUPE_NAME_SIZE]> =
            names.iter().map(|n| encode_group_name(n)).collect();
        let nom = gro.new_dataset_builder().with_data(&slots).create("NOM")?;
        write_scalar_attr(&nom, "ILC", 1i64)?;
    }

    Ok(())
}

/// Encode a group name into its on-disk `GRO/NOM` slot: 80 signed bytes, name
/// left-aligned and space-padded (MED convention).
fn encode_group_name(name: &str) -> [i8; MED_GROUPE_NAME_SIZE] {
    let mut slot = [b' ' as i8; MED_GROUPE_NAME_SIZE];
    let bytes = name.as_bytes();
    let len = bytes.len().min(MED_GROUPE_NAME_SIZE);
    for (dst, &src) in slot.iter_mut().zip(bytes[..len].iter()) {
        *dst = src as i8;
    }
    slot
}

// ---------------------------------------------------------------------------
// Field I/O
// ---------------------------------------------------------------------------

/// MED fixed width for component names (16 chars each).
const MED_NOM_LEN: usize = 16;

/// MED fixed width for a group (family) name in the GRO/NOM dataset.
const MED_GROUPE_NAME_SIZE: usize = 80;

/// MED fixed width for the mesh name stored in field `MAI` attributes.
const MED_MESH_NAME_SIZE: usize = 64;

/// Marker used only when a one-step MED time series uses an NDT/NOR pair
/// conventionally interpreted as a static field. External MED static fixtures
/// use (0, 0), (1, 0), and (1, 1), so a single-step series with those labels is
/// otherwise indistinguishable from a static field.
const MED_SERIES_MARKER: &str = "MEFIKIT_SERIES";

/// Upper bound on `16 * n_components` for the in-memory `FixedAscii` buffer.
/// MED caps the number of field components at `MED_NUM_CDT = 32`.
const MED_NOM_MAX: usize = MED_NOM_LEN * 32;

fn med_step_key(step: u64, nor: i64) -> String {
    format!("{step:020}{nor:020}")
}

/// MED order used for an explicit substep or for an absent substep of a series.
fn med_series_nor(substep: Option<u64>) -> i64 {
    match substep {
        Some(substep) => substep as i64,
        None => -1,
    }
}

/// One owned field step used by the multi-mesh writer.
struct FieldWriteStep {
    step: u64,
    time: f64,
    substep: Option<u64>,
    nor: i64,
    types: BTreeMap<ElementType, nd::ArrayD<f64>>,
    trailing_shape: Vec<usize>,
    n_components: usize,
}

struct FieldWriteGroup {
    name: String,
    series: bool,
    steps: Vec<FieldWriteStep>,
}

struct NodeFieldWriteStep {
    step: u64,
    time: f64,
    substep: Option<u64>,
    nor: i64,
    values: nd::ArrayD<f64>,
    trailing_shape: Vec<usize>,
    n_components: usize,
}

struct NodeFieldWriteGroup {
    name: String,
    series: bool,
    steps: Vec<NodeFieldWriteStep>,
}

/// Write all fields of one mesh, grouping time-series steps under one MED field.
pub(super) fn write_fields_named(
    file: &File,
    mesh_name: &str,
    mesh: &UMeshView,
) -> Result<(), MefikitIOError> {
    let mut series_names: BTreeSet<(String, Dimension)> = BTreeSet::new();
    let mut plain_names: BTreeSet<(String, Dimension)> = BTreeSet::new();

    for (et, block) in mesh.blocks() {
        for name in block.fields.keys() {
            match FieldKey::parse(name) {
                Some(key) => {
                    series_names.insert((key.base, et.dimension()));
                }
                None => {
                    plain_names.insert((name.clone(), et.dimension()));
                }
            }
        }
    }

    let mut groups: BTreeMap<(String, Dimension), FieldWriteGroup> = BTreeMap::new();

    for (name, dim) in plain_names {
        let Some(field) = mesh.field(&name, Some(dim)) else {
            continue;
        };
        // Plain fields keep the conventional NDT=1 MED step identifier and NOR=0.
        let Some(step) = make_field_step(1, 0.0, None, &field) else {
            continue;
        };
        groups.insert(
            (name.clone(), dim),
            FieldWriteGroup {
                name,
                series: false,
                steps: vec![step],
            },
        );
    }

    for (base, dim) in series_names {
        if groups.contains_key(&(base.clone(), dim)) {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field name {base:?} is both a static field and a time series on mesh \
                 {mesh_name:?} at dimension {dim:?}; MED stores one field per name"
            )));
        }
        let Some((_, steps)) = mesh.resolve_time_series(&base, Some(dim)) else {
            continue;
        };
        let mut write_steps = Vec::with_capacity(steps.len());
        for step in steps {
            let Some(field) = mesh.field(&step.name, Some(dim)) else {
                continue;
            };
            if let Some(mut write_step) =
                make_field_step(step.step, step.time, step.substep, &field)
            {
                write_step.nor = med_series_nor(step.substep);
                write_steps.push(write_step);
            }
        }
        if !write_steps.is_empty() {
            groups.insert(
                (base.clone(), dim),
                FieldWriteGroup {
                    name: base,
                    series: true,
                    steps: write_steps,
                },
            );
        }
    }

    let node_groups = collect_node_fields(mesh, mesh_name)?;

    if groups.is_empty() && node_groups.is_empty() {
        return Ok(());
    }

    for group in groups.values() {
        prepare_med_steps(&group.name, &group.steps)?;
    }
    for group in node_groups.values() {
        prepare_med_node_steps(&group.name, &group.steps)?;
    }

    let cha = group_or_create(file, "CHA")?;

    for ((_base, _dim), group) in groups {
        validate_field_components(&group)?;
        write_field_group(&cha, mesh_name, &group)?;
    }
    for group in node_groups.values() {
        write_node_field_group(&cha, mesh_name, mesh, group)?;
    }

    Ok(())
}

fn prepare_med_steps(field_name: &str, steps: &[FieldWriteStep]) -> Result<(), MefikitIOError> {
    let mut seen = BTreeSet::new();
    for step in steps {
        validate_med_label("step", step.step)?;
        if let Some(substep) = step.substep {
            validate_med_label("substep", substep)?;
        }
        if !seen.insert((step.step, step.nor)) {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field {field_name:?} has multiple steps with the same MED iteration/order \
                 label ({}, {}); MED cannot represent both",
                step.step, step.nor
            )));
        }
    }
    Ok(())
}

fn prepare_med_node_steps(
    field_name: &str,
    steps: &[NodeFieldWriteStep],
) -> Result<(), MefikitIOError> {
    let mut seen = BTreeSet::new();
    for step in steps {
        validate_med_label("step", step.step)?;
        if let Some(substep) = step.substep {
            validate_med_label("substep", substep)?;
        }
        if !seen.insert((step.step, step.nor)) {
            return Err(MefikitIOError::InvalidMesh(format!(
                "node field {field_name:?} has multiple steps with the same MED iteration/order \
                 label ({}, {}); MED cannot represent both",
                step.step, step.nor
            )));
        }
    }
    Ok(())
}

fn validate_med_label(kind: &str, value: u64) -> Result<(), MefikitIOError> {
    i64::try_from(value).map(|_| ()).map_err(|_| {
        MefikitIOError::Encode(format!(
            "MED {kind} label {value} exceeds the signed 64-bit NDT/NOR range"
        ))
    })
}

pub(super) fn validate_med_name(kind: &str, name: &str) -> Result<(), MefikitIOError> {
    if name.is_empty() || name.contains('/') || name.contains('\0') || name == "." || name == ".." {
        return Err(MefikitIOError::Encode(format!(
            "MED {kind} name {name:?} is not a valid HDF5 group name"
        )));
    }
    if !name.is_ascii() {
        return Err(MefikitIOError::Encode(format!(
            "MED {kind} name {name:?} must contain only ASCII characters; MED fixed-width names are ASCII"
        )));
    }
    let max_len = match kind {
        "mesh" => Some(MED_MESH_NAME_SIZE),
        "group" => Some(MED_GROUPE_NAME_SIZE),
        _ => None,
    };
    if let Some(max_len) = max_len
        && name.len() > max_len
    {
        return Err(MefikitIOError::Encode(format!(
            "MED {kind} name {name:?} is {} bytes long; MED fixed-width names are at most {max_len} bytes",
            name.len()
        )));
    }
    Ok(())
}

pub(super) fn validate_med_names(mesh_name: &str, mesh: &UMeshView) -> Result<(), MefikitIOError> {
    validate_med_name("mesh", mesh_name)?;
    for group_name in mesh.group_names() {
        validate_med_name("group", &group_name)?;
    }
    for (_, block) in mesh.blocks() {
        for name in block.fields.keys() {
            let base = FieldKey::parse(name).map_or_else(|| name.clone(), |key| key.base);
            validate_med_name("field", &base)?;
        }
    }
    if let Some(block) = mesh.node_block() {
        for name in block.fields.keys() {
            let base = FieldKey::parse(name).map_or_else(|| name.clone(), |key| key.base);
            validate_med_name("field", &base)?;
        }
    }
    Ok(())
}

/// Collects the node fields of the sidecar support, enforcing the MED
/// `ON_NODES` coverage rule and the file-level field namespace.
fn collect_node_fields(
    mesh: &UMeshView,
    mesh_name: &str,
) -> Result<BTreeMap<String, NodeFieldWriteGroup>, MefikitIOError> {
    let Some(block) = mesh.node_block() else {
        return Ok(BTreeMap::new());
    };
    if block.fields.is_empty() {
        return Ok(BTreeMap::new());
    }

    let n_nodes = mesh.coords().nrows();
    let ids = mesh.node_block_ids().ok_or_else(|| {
        MefikitIOError::InvalidMesh(
            "the node support is not a regular one-node-per-cell connectivity".to_string(),
        )
    })?;
    if let Some(&id) = ids.iter().find(|&&id| id >= n_nodes) {
        return Err(MefikitIOError::InvalidMesh(format!(
            "node field support on mesh {mesh_name:?} references node {id}, but the mesh has \
             {n_nodes} coordinates"
        )));
    }

    let mut plain_names = BTreeSet::new();
    let mut series_bases = BTreeSet::new();
    for name in block.fields.keys() {
        match FieldKey::parse(name) {
            Some(key) => {
                series_bases.insert(key.base);
            }
            None => {
                plain_names.insert(name.clone());
            }
        }
    }

    let mut groups = BTreeMap::new();
    for name in plain_names {
        let Some(view) = mesh.node_field(&name) else {
            continue;
        };
        let Some(step) = make_node_field_step(1, 0.0, None, n_nodes, &view) else {
            continue;
        };
        groups.insert(
            name.clone(),
            NodeFieldWriteGroup {
                name,
                series: false,
                steps: vec![step],
            },
        );
    }

    for base in series_bases {
        if groups.contains_key(&base) {
            return Err(MefikitIOError::InvalidMesh(format!(
                "node field name {base:?} is both a static field and a time series on mesh \
                 {mesh_name:?}; MED stores one field per name"
            )));
        }
        let mut steps: Vec<TimeStep> = block
            .fields
            .keys()
            .filter_map(|name| FieldKey::parse(name).map(|key| (name, key)))
            .filter(|(_, key)| key.base == base)
            .map(|(name, key)| TimeStep {
                step: key.step,
                time: key.time,
                substep: key.substep,
                name: name.clone(),
            })
            .collect();
        steps.sort_by(|a, b| {
            a.step
                .cmp(&b.step)
                .then_with(|| a.substep.cmp(&b.substep))
                .then_with(|| a.time.total_cmp(&b.time))
        });
        let mut write_steps = Vec::with_capacity(steps.len());
        for step in steps {
            let Some(view) = mesh.node_field(&step.name) else {
                continue;
            };
            if let Some(mut write_step) =
                make_node_field_step(step.step, step.time, step.substep, n_nodes, &view)
            {
                write_step.nor = med_series_nor(step.substep);
                write_steps.push(write_step);
            }
        }
        if !write_steps.is_empty() {
            groups.insert(
                base.clone(),
                NodeFieldWriteGroup {
                    name: base,
                    series: true,
                    steps: write_steps,
                },
            );
        }
    }

    // Node and cell fields share the file-global MED field namespace.
    for name in groups.keys() {
        let clash = mesh.blocks().any(|(_, block)| {
            block.fields.keys().any(|cell_name| {
                FieldKey::parse(cell_name).map_or(cell_name == name, |key| key.base == *name)
            })
        });
        if clash {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field name {name:?} is used both on cells and on nodes of mesh {mesh_name:?}; \
                 MED stores one field per name"
            )));
        }
    }

    Ok(groups)
}

fn make_node_field_step(
    step: u64,
    time: f64,
    substep: Option<u64>,
    n_nodes: usize,
    field: &crate::mesh::NodeFieldView<'_>,
) -> Option<NodeFieldWriteStep> {
    if field.values.ndim() == 0 || field.values.shape()[0] != field.ids.len() {
        return None;
    }
    let trailing_shape = field.values.shape()[1..].to_vec();
    let n_components = trailing_shape.iter().product();
    let values = field.to_full_coords_support(n_nodes, f64::NAN).ok()?;
    Some(NodeFieldWriteStep {
        step,
        time,
        substep,
        nor: 0,
        values,
        trailing_shape,
        n_components,
    })
}

fn write_node_field_group(
    cha: &Group,
    mesh_name: &str,
    mesh: &UMeshView,
    group: &NodeFieldWriteGroup,
) -> Result<(), MefikitIOError> {
    let field_grp = match cha.group(&group.name) {
        Ok(existing) => existing,
        Err(_) => cha.create_group(&group.name)?,
    };

    if let Ok(existing_mesh) = read_group_attr(&field_grp, "MAI") {
        let existing_mesh = existing_mesh.trim();
        if !existing_mesh.is_empty() && existing_mesh != mesh_name {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field {:?} belongs to mesh {existing_mesh:?} in the target file and cannot \
                 be written on mesh {mesh_name:?}; MED field names are file-global",
                group.name
            )));
        }
    }
    let has_cell_steps = field_grp
        .member_names()
        .unwrap_or_default()
        .into_iter()
        .any(|step_name| {
            field_grp.group(&step_name).ok().is_some_and(|step| {
                step.member_names()
                    .unwrap_or_default()
                    .iter()
                    .any(|member| member.starts_with("MAI."))
            })
        });
    if has_cell_steps {
        return Err(MefikitIOError::InvalidMesh(format!(
            "field {:?} is a cell field in the target file and cannot be updated as a node \
             field",
            group.name
        )));
    }

    let n_components = group.steps[0].n_components;
    if group
        .steps
        .iter()
        .any(|step| step.n_components != n_components)
    {
        return Err(MefikitIOError::InvalidMesh(format!(
            "node field {:?} changes its component count between steps",
            group.name
        )));
    }
    let expected_shape = &group.steps[0].trailing_shape;
    if let Some(step) = group
        .steps
        .iter()
        .find(|step| &step.trailing_shape != expected_shape)
    {
        return Err(MefikitIOError::InvalidMesh(format!(
            "node field {:?} changes its trailing shape between steps: expected {expected_shape:?}, \
             got {:?} at step {}",
            group.name, step.trailing_shape, step.step
        )));
    }

    if let Ok(attr) = field_grp.attr("NCO") {
        let existing = attr.read_scalar::<i64>().unwrap_or(0) as usize;
        if existing != n_components {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field {:?} has {} components in the file but {n_components} in memory",
                group.name, existing
            )));
        }
    } else {
        write_scalar_attr(&field_grp, "TYP", 6i64)?;
        write_scalar_attr(&field_grp, "NCO", n_components as i64)?;
        write_field_nom_attr(&field_grp, "MAI", mesh_name.as_bytes(), mesh_name.len())?;
        write_fixed_bytes_attr::<8>(&field_grp, "UNI", b"")?;
        write_fixed_bytes_attr::<8>(&field_grp, "UNT", b"")?;
        let nom_bytes = build_field_nom(&group.name, n_components);
        let nom_len = nom_bytes.len();
        write_field_nom_attr(&field_grp, "NOM", &nom_bytes, nom_len)?;
    }

    let existing_series = existing_field_is_series(&field_grp);
    let marker = group.series
        && group.steps.len() == 1
        && med_group_needs_series_marker(true, group.steps[0].step, group.steps[0].nor);
    set_med_series_marker(&field_grp, marker)?;

    let incoming_keys: BTreeSet<String> = group
        .steps
        .iter()
        .map(|step| med_step_key(step.step, step.nor))
        .collect();
    prune_existing_steps(&field_grp, group.series, existing_series, &incoming_keys);

    let n_nodes = mesh.coords().nrows();
    for step in &group.steps {
        let step_key = med_step_key(step.step, step.nor);
        let step_grp = field_grp.create_group(&step_key)?;
        write_scalar_attr(&step_grp, "NDT", step.step as i64)?;
        write_scalar_attr(&step_grp, "NOR", step.nor)?;
        write_scalar_attr(&step_grp, "PDT", step.time)?;
        write_scalar_attr(&step_grp, "RDT", -1i64)?;
        write_scalar_attr(&step_grp, "ROR", -1i64)?;

        let noe_grp = step_grp.create_group("NOE")?;
        write_fixed_bytes_attr::<1>(&noe_grp, "GAU", b"")?;
        write_fixed_bytes_attr::<23>(&noe_grp, "PFL", MED_NO_PROFILE.as_bytes())?;

        let prof_grp = noe_grp.create_group(MED_NO_PROFILE)?;
        write_scalar_attr(&prof_grp, "NBR", n_nodes as i64)?;
        write_scalar_attr(&prof_grp, "NGA", 1i64)?;
        write_fixed_bytes_attr::<1>(&prof_grp, "GAU", b"")?;

        let co_data: Vec<f64> = if n_components == 1 {
            step.values.iter().copied().collect()
        } else {
            let arr = nd::Array2::from_shape_vec(
                (n_nodes, n_components),
                step.values.iter().copied().collect(),
            )?;
            arr.reversed_axes().iter().copied().collect()
        };
        write_flat_dataset(&prof_grp, "CO", &co_data, n_nodes)?;
    }

    Ok(())
}

fn make_field_step(
    step: u64,
    time: f64,
    substep: Option<u64>,
    field: &crate::mesh::FieldView<'_, nd::IxDyn>,
) -> Option<FieldWriteStep> {
    let mut types = BTreeMap::new();
    let mut trailing_shape: Option<Vec<usize>> = None;
    let mut n_components = None;
    for (&et, arr) in &field.0 {
        if arr.ndim() == 0 {
            return None;
        }
        let n_cells = arr.shape()[0];
        if n_cells == 0 {
            continue;
        }
        let shape = arr.shape()[1..].to_vec();
        let components: usize = shape.iter().product();
        match &trailing_shape {
            Some(expected) if expected != &shape => return None,
            None => trailing_shape = Some(shape),
            _ => {}
        }
        match n_components {
            Some(expected) if expected != components => return None,
            None => n_components = Some(components),
            _ => {}
        }
        let arr = arr.to_owned().into_dyn();
        types.insert(et, arr);
    }
    Some(FieldWriteStep {
        step,
        time,
        substep,
        nor: 0,
        types,
        trailing_shape: trailing_shape.unwrap_or_default(),
        n_components: n_components.unwrap_or(1),
    })
}

fn validate_field_components(group: &FieldWriteGroup) -> Result<(), MefikitIOError> {
    let expected_components = group.steps[0].n_components;
    if let Some(step) = group
        .steps
        .iter()
        .find(|step| step.n_components != expected_components)
    {
        return Err(MefikitIOError::InvalidMesh(format!(
            "field {:?} has {expected_components} components in its first step but {} in step {}; \
             MED requires one component count per field",
            group.name, step.n_components, step.step
        )));
    }
    let expected_shape = &group.steps[0].trailing_shape;
    if let Some(step) = group
        .steps
        .iter()
        .find(|step| &step.trailing_shape != expected_shape)
    {
        return Err(MefikitIOError::InvalidMesh(format!(
            "field {:?} changes its trailing shape between steps: expected {expected_shape:?}, \
             got {:?} at step {}",
            group.name, step.trailing_shape, step.step
        )));
    }
    Ok(())
}

fn write_field_group(
    cha: &Group,
    mesh_name: &str,
    group: &FieldWriteGroup,
) -> Result<(), MefikitIOError> {
    let field_grp = match cha.group(&group.name) {
        Ok(existing) => existing,
        Err(_) => cha.create_group(&group.name)?,
    };

    if let Ok(existing_mesh) = read_group_attr(&field_grp, "MAI") {
        let existing_mesh = existing_mesh.trim();
        if !existing_mesh.is_empty() && existing_mesh != mesh_name {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field {:?} belongs to mesh {existing_mesh:?} in the target file and cannot \
                 be written on mesh {mesh_name:?}; MED field names are file-global",
                group.name
            )));
        }
    }
    if field_has_node_support(&field_grp) {
        return Err(MefikitIOError::InvalidMesh(format!(
            "field {:?} is a node field in the target file and cannot be updated as a cell \
             field",
            group.name
        )));
    }

    if let Ok(attr) = field_grp.attr("NCO") {
        let existing = attr.read_scalar::<i64>().unwrap_or(0) as usize;
        if existing != group.steps[0].n_components {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field {:?} has {} components in the file but {} in memory",
                group.name, existing, group.steps[0].n_components
            )));
        }
    } else {
        write_scalar_attr(&field_grp, "TYP", 6i64)?;
        write_scalar_attr(&field_grp, "NCO", group.steps[0].n_components as i64)?;
        write_field_nom_attr(&field_grp, "MAI", mesh_name.as_bytes(), mesh_name.len())?;
        write_fixed_bytes_attr::<8>(&field_grp, "UNI", b"")?;
        write_fixed_bytes_attr::<8>(&field_grp, "UNT", b"")?;
        let nom_bytes = build_field_nom(&group.name, group.steps[0].n_components);
        let nom_len = nom_bytes.len();
        write_field_nom_attr(&field_grp, "NOM", &nom_bytes, nom_len)?;
    }

    let existing_series = existing_field_is_series(&field_grp);
    let marker = group.series
        && group.steps.len() == 1
        && med_group_needs_series_marker(true, group.steps[0].step, group.steps[0].nor);
    set_med_series_marker(&field_grp, marker)?;

    let incoming_keys: BTreeSet<String> = group
        .steps
        .iter()
        .map(|step| med_step_key(step.step, step.nor))
        .collect();
    prune_existing_steps(&field_grp, group.series, existing_series, &incoming_keys);

    for step in &group.steps {
        // MED encodes a step as iteration and order, each padded to 20 digits,
        // concatenated without a separator.
        let step_key = med_step_key(step.step, step.nor);
        let step_grp = field_grp.create_group(&step_key)?;
        write_scalar_attr(&step_grp, "NDT", step.step as i64)?;
        write_scalar_attr(&step_grp, "NOR", step.nor)?;
        write_scalar_attr(&step_grp, "PDT", step.time)?;
        write_scalar_attr(&step_grp, "RDT", -1i64)?;
        write_scalar_attr(&step_grp, "ROR", -1i64)?;

        for (&et, data) in &step.types {
            let n_cells = data.shape()[0];
            let med_type = et.med_name_opt().ok_or_else(|| {
                MefikitIOError::InvalidMesh(format!(
                    "MED does not support fields on element type {et:?}"
                ))
            })?;
            let mai_type_name = format!("MAI.{med_type}");
            let mai_type_grp = step_grp.create_group(&mai_type_name)?;
            write_fixed_bytes_attr::<1>(&mai_type_grp, "GAU", b"")?;
            write_fixed_bytes_attr::<23>(&mai_type_grp, "PFL", MED_NO_PROFILE.as_bytes())?;

            let prof_grp = mai_type_grp.create_group(MED_NO_PROFILE)?;
            write_scalar_attr(&prof_grp, "NBR", n_cells as i64)?;
            write_scalar_attr(&prof_grp, "NGA", 1i64)?;
            write_fixed_bytes_attr::<1>(&prof_grp, "GAU", b"")?;

            let co_data: Vec<f64> = if step.n_components == 1 {
                data.iter().copied().collect()
            } else {
                let arr = nd::Array2::from_shape_vec(
                    (n_cells, step.n_components),
                    data.iter().copied().collect(),
                )?;
                arr.reversed_axes().iter().copied().collect()
            };
            write_flat_dataset(&prof_grp, "CO", &co_data, n_cells)?;
        }
    }

    Ok(())
}

/// Build NOM bytes for a field. For scalar (n_comp=1) the name is field_name
/// padded to 16 chars. For multi-component, each component gets V1, V2, ... padded.
fn build_field_nom(field_name: &str, n_components: usize) -> Vec<u8> {
    if n_components == 1 {
        let mut buf = vec![b' '; MED_NOM_LEN];
        let name_bytes = field_name.as_bytes();
        let len = name_bytes.len().min(MED_NOM_LEN);
        buf[..len].copy_from_slice(&name_bytes[..len]);
        buf
    } else {
        let mut buf = Vec::with_capacity(n_components * MED_NOM_LEN);
        for c in 1..=n_components {
            let label = format!("V{c}");
            let label_bytes = label.as_bytes();
            let mut slot = vec![b' '; MED_NOM_LEN];
            let len = label_bytes.len().min(MED_NOM_LEN);
            slot[..len].copy_from_slice(&label_bytes[..len]);
            buf.extend_from_slice(&slot);
        }
        buf
    }
}

/// Write the field component-name attribute. The MED spec stores it on the
/// field group as a *fixed-length* ASCII string attribute of exactly
/// `16 * n_components` bytes (one 16-char slot per component), not as a
/// dataset. hdf5-metno has no safe way to write a fixed string of a *runtime*
/// length with `with_data`, so we create the attribute with the runtime
/// type descriptor and write a `FixedAscii<MED_NOM_MAX>` memory value; HDF5
/// converts it down to the declared size.
fn write_field_nom_attr(
    grp: &Group,
    name: &str,
    nom_bytes: &[u8],
    total_len: usize,
) -> Result<(), MefikitIOError> {
    let attr = grp
        .new_attr_builder()
        .empty_as(TypeDescriptor::FixedAscii(total_len))
        .create(name)?;

    let value = FixedAscii::<MED_NOM_MAX>::from_ascii(nom_bytes)
        .map_err(|e| hdf5_metno::Error::Internal(e.to_string()))?;

    attr.write_scalar(&value)?;

    Ok(())
}

#[allow(unused)]
fn write_bytes_attr(group: &Group, name: &str, value: &[u8]) -> hdf5_metno::Result<()> {
    let value =
        VarLenAscii::from_ascii(value).map_err(|e| hdf5_metno::Error::Internal(e.to_string()))?;

    group
        .new_attr::<VarLenAscii>()
        .create(name)?
        .write_scalar(&value)?;

    Ok(())
}

fn write_fixed_bytes_attr<const N: usize>(
    group: &Group,
    name: &str,
    value: &[u8],
) -> hdf5_metno::Result<()> {
    let value = FixedAscii::<N>::from_ascii(value)
        .map_err(|e| hdf5_metno::Error::Internal(e.to_string()))?;

    group
        .new_attr::<FixedAscii<N>>()
        .create(name)?
        .write_scalar(&value)
}

fn write_polygon(
    mai: &Group,
    poly: &ElementBlockView,
    fam_numbers: &Array1<i64>,
) -> Result<(), MefikitIOError> {
    let poly_conn = match &poly.connectivity {
        ConnectivityView::Poly(pc) => pc,
        _ => panic!("A PGON block must contain a poly connectivity."),
    };
    let group = write_block_group(mai, "POG", 400)?;

    // MED NOD is 1-based and uses signed 64-bit indices.
    let nod: Vec<i64> = poly_conn.data.iter().map(|&x| x as i64 + 1).collect();
    write_flat_dataset(&group, "NOD", &nod, nod.len())?;

    // Mefikit:
    //
    // offset = [3, 7, 10]
    //
    // MED:
    //
    // INN = [1, 4, 8, 11]
    //
    let mut inn: Vec<i64> = Vec::with_capacity(poly_conn.offsets.len() + 1);

    inn.push(1);

    for &end in poly_conn.offsets.iter() {
        inn.push(end as i64 + 1);
    }

    write_flat_dataset(&group, "INN", &inn, inn.len())?;

    write_fam_dataset(&group, fam_numbers.view())?;

    Ok(())
}

fn write_polyhedron(
    mai: &Group,
    block: &ElementBlockView,
    fam_numbers: &Array1<i64>,
) -> Result<(), MefikitIOError> {
    let poly_conn = match &block.connectivity {
        ConnectivityView::Poly(pc) => pc,
        _ => panic!("A PHED block must contain a poly connectivity."),
    };
    let group = write_block_group(mai, "POE", 500)?;

    // Mefikit data layout (per element):
    //   [face0_n0, face0_n1, ..., usize::MAX, face1_n0, ..., usize::MAX, ...]
    //
    // MED POE layout:
    //   NOD = [face0_n0, face0_n1, ..., face1_n0, ...]  (1-based, flat)
    //   INN = [1, end_of_face0+1, end_of_face1+1, ...]  (1-based cumulative-end, n_faces+1)
    //   IFN = [1, end_of_face0_of_poly0+1, ...]         (1-based cumulative-end, n_poly+1)

    let mut nod: Vec<i64> = Vec::new();
    let mut inn: Vec<i64> = vec![1]; // leading sentinel
    let mut ifn: Vec<i64> = vec![1]; // leading sentinel

    // let n_poly = poly_conn.offsets.len();

    for elem_conn in poly_conn {
        // Split element connectivity by usize::MAX to get faces.
        let mut face_count = 0;
        for run in elem_conn.split(|&v| v == usize::MAX) {
            if run.is_empty() {
                continue;
            }
            // Convert 0-based node IDs to 1-based for MED.
            nod.extend(run.iter().map(|&n| (n + 1) as i64));
            // INN tracks cumulative end position in NOD (1-based).
            inn.push(nod.len() as i64 + 1);
            face_count += 1;
        }
        // IFN tracks cumulative end position in faces (1-based).
        ifn.push(ifn.last().unwrap() + face_count as i64);
    }

    write_flat_dataset(&group, "NOD", &nod, nod.len())?;
    write_flat_dataset(&group, "INN", &inn, inn.len())?;
    write_flat_dataset(&group, "IFN", &ifn, ifn.len())?;

    write_fam_dataset(&group, fam_numbers.view())?;

    Ok(())
}

fn write_block(
    mai: &Group,
    et: &ElementType,
    block: &ElementBlockView,
    fam_numbers: &Array1<i64>,
) -> Result<(), MefikitIOError> {
    match et.regularity() {
        Regularity::Regular => {
            write_regular(mai, *et, block, fam_numbers)?;
        }

        Regularity::Poly => match et {
            ElementType::PGON => {
                write_polygon(mai, block, fam_numbers)?;
            }

            ElementType::PHED => {
                write_polyhedron(mai, block, fam_numbers)?;
            }

            _ => {
                return Err(MefikitIOError::InvalidMesh(format!(
                    "MED does not support element type {et:?}"
                )));
            }
        },
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

pub(super) fn med_name_to_element_type(name: &str) -> Option<ElementType> {
    match name {
        "PO1" => Some(ElementType::VERTEX),
        "SE2" => Some(ElementType::SEG2),
        "SE3" => Some(ElementType::SEG3),
        "TR3" => Some(ElementType::TRI3),
        "TR6" => Some(ElementType::TRI6),
        "TR7" => Some(ElementType::TRI7),
        "QU4" => Some(ElementType::QUAD4),
        "QU8" => Some(ElementType::QUAD8),
        "QU9" => Some(ElementType::QUAD9),
        "TE4" => Some(ElementType::TET4),
        "T10" => Some(ElementType::TET10),
        "PE6" => Some(ElementType::WEDGE6),
        "P15" => Some(ElementType::WEDGE15),
        "HE8" => Some(ElementType::HEX8),
        "POG" | "POG2" => Some(ElementType::PGON),
        "POE" => Some(ElementType::PHED),
        _ => None,
    }
}

pub(super) fn read_scalar_attr_i64(
    loc: &hdf5_metno::Location,
    name: &str,
) -> Result<i64, MefikitIOError> {
    let val = loc.attr(name)?.read_scalar::<i64>()?;
    Ok(val)
}

/// Reads and validates a MED mesh spatial dimension (`ESP`).
pub(super) fn read_space_dimension(
    med_mesh: &Group,
    mesh_name: &str,
) -> Result<usize, MefikitIOError> {
    let raw = read_scalar_attr_i64(med_mesh, "ESP")?;
    if !(1..=3).contains(&raw) {
        return Err(MefikitIOError::MalformedFile(format!(
            "MED mesh {mesh_name:?} has invalid ESP={raw}; expected a spatial dimension between 1 and 3"
        )));
    }
    Ok(raw as usize)
}

pub(super) fn read_optional_attr<T: hdf5_metno::H5Type>(
    loc: &hdf5_metno::Location,
    name: &str,
) -> Option<T> {
    loc.attr(name).ok()?.read_scalar::<T>().ok()
}

pub(super) type Fas = (BTreeMap<i64, Vec<String>>, BTreeMap<i64, Vec<String>>);

/// Parse FAS/<mesh_name>/NOEUD and FAS/<mesh_name>/ELEME into
/// { family_id → [group_name, ...] }.
pub(super) fn read_fas(fas_root: &Group, mesh_name: &str) -> Result<Fas, MefikitIOError> {
    let mesh_fas = match fas_root.group(mesh_name) {
        Ok(g) => g,
        Err(_) => return Ok((BTreeMap::new(), BTreeMap::new())),
    };

    let node_fams = read_fas_subgroup(&mesh_fas, "NOEUD");
    let elem_fams = read_fas_subgroup(&mesh_fas, "ELEME");

    Ok((node_fams, elem_fams))
}

pub(super) fn read_fas_subgroup(parent: &Group, name: &str) -> BTreeMap<i64, Vec<String>> {
    let sub = match parent.group(name) {
        Ok(g) => g,
        Err(_) => return BTreeMap::new(),
    };

    let mut result = BTreeMap::new();

    for entry_name in sub.member_names().unwrap_or_default() {
        let fam_group = match sub.group(&entry_name) {
            Ok(g) => g,
            Err(_) => continue,
        };

        let Some(num) = read_optional_attr::<i64>(&fam_group, "NUM") else {
            continue;
        };

        let mut names = Vec::new();

        if let Ok(gro) = fam_group.group("GRO")
            && let Ok(nom_ds) = gro.dataset("NOM")
        {
            names = read_group_names(&nom_ds);
        }

        result.insert(num, names);
    }

    result
}

/// Decode one `GRO/NOM` slot (name, space/NUL-padded to `MED_GROUPE_NAME_SIZE`
/// signed bytes) back into the group name.
fn decode_group_name(slot: &[i8; MED_GROUPE_NAME_SIZE]) -> String {
    slot.iter()
        .map(|&b| b as u8)
        .take_while(|&b| b != 0 && b != b' ')
        .map(char::from)
        .collect()
}

/// Read the group names of a `GRO/NOM` dataset.
///
/// MED stores NOM as a 1-D dataset whose elements are fixed arrays of
/// `MED_GROUPE_NAME_SIZE` signed bytes per group name (H5T_ARRAY).
fn read_group_names(ds: &hdf5_metno::Dataset) -> Vec<String> {
    ds.read::<[i8; MED_GROUPE_NAME_SIZE], Ix1>()
        .map(|raw| {
            raw.into_iter()
                .map(|slot| decode_group_name(&slot))
                .filter(|name| !name.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// On-disk array interlace mode used by MED 5.1 and later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiskInterlace {
    /// `MED_FULL_INTERLACE`: values grouped per entity (AoS).
    Full,
    /// `MED_NO_INTERLACE`: values grouped per component (SoA).
    No,
}

/// Reads the optional `ILC` dataset attribute.
///
/// MED 3.0/4.x files have no `ILC` attribute and always use the
/// non-interlaced (component-major) disk layout. MED 5.1+ writes `ILC=0`
/// for full interlace and `ILC=1` for no interlace.
fn disk_interlace(dataset: &Dataset) -> DiskInterlace {
    let Ok(attr) = dataset.attr("ILC") else {
        return DiskInterlace::No;
    };
    let value = attr
        .read_scalar::<i64>()
        .or_else(|_| attr.read_scalar::<i32>().map(i64::from));
    match value {
        Ok(0) => DiskInterlace::Full,
        _ => DiskInterlace::No,
    }
}

/// Reshapes a flat on-disk array into `rows × cols` logical order.
fn disk_matrix<T: Clone>(
    flat: Vec<T>,
    rows: usize,
    cols: usize,
    interlace: DiskInterlace,
) -> Result<Array2<T>, ndarray::ShapeError> {
    match interlace {
        DiskInterlace::Full => Array2::from_shape_vec((rows, cols), flat),
        DiskInterlace::No => {
            let raw = Array2::from_shape_vec((cols, rows), flat)?;
            Ok(raw.reversed_axes().as_standard_layout().to_owned())
        }
    }
}

fn read_nodal_data(timestep: &Group, dim: usize) -> Result<(usize, Array2<f64>), MefikitIOError> {
    let noe = timestep.group("NOE")?;
    let coo_dataset = noe.dataset("COO")?;
    let interlace = disk_interlace(&coo_dataset);
    let coo: Array1<f64> = coo_dataset.read()?;
    if !coo.len().is_multiple_of(dim) {
        return Err(MefikitIOError::MalformedFile(format!(
            "MED NOE/COO has {} values, which is not divisible by spatial dimension {dim}",
            coo.len()
        )));
    }
    let n_points = coo.len() / dim;
    let coords = disk_matrix(coo.to_vec(), n_points, dim, interlace)?;
    Ok((n_points, coords))
}

fn med_node_id(value: i64, n_points: usize, context: &str) -> Result<usize, MefikitIOError> {
    let node = value
        .checked_sub(1)
        .and_then(|zero_based| usize::try_from(zero_based).ok())
        .ok_or_else(|| {
            MefikitIOError::MalformedFile(format!("MED {context} node id {value} is invalid"))
        })?;
    if node >= n_points {
        return Err(MefikitIOError::MalformedFile(format!(
            "MED {context} node id {value} is out of bounds for {n_points} nodes"
        )));
    }
    Ok(node)
}

fn med_offset(value: i64, context: &str) -> Result<usize, MefikitIOError> {
    value
        .checked_sub(1)
        .and_then(|zero_based| usize::try_from(zero_based).ok())
        .ok_or_else(|| {
            MefikitIOError::MalformedFile(format!("MED {context} offset {value} is invalid"))
        })
}

fn validate_non_decreasing_offsets(
    offsets: &[usize],
    upper_bound: usize,
    context: &str,
) -> Result<(), MefikitIOError> {
    let mut previous = 0usize;
    for (index, &offset) in offsets.iter().enumerate() {
        if offset < previous || offset > upper_bound {
            return Err(MefikitIOError::MalformedFile(format!(
                "MED {context} offset[{index}] = {offset} is out of bounds or decreasing"
            )));
        }
        previous = offset;
    }
    Ok(())
}

type RegBlock = (Array2<usize>, Option<Array1<i64>>);

fn read_regular_block(
    mai: &Group,
    med_type_name: &str,
    et: ElementType,
    n_points: usize,
) -> Result<RegBlock, MefikitIOError> {
    let grp = mai.group(med_type_name)?;
    let nod_dataset = grp.dataset("NOD")?;
    let interlace = disk_interlace(&nod_dataset);
    let nod: Array1<i64> = nod_dataset.read()?;
    let n_nodes = et.num_nodes().ok_or_else(|| {
        MefikitIOError::MalformedFile("element type has variable node count".into())
    })?;
    if !nod.len().is_multiple_of(n_nodes) {
        return Err(MefikitIOError::MalformedFile(format!(
            "MED {med_type_name} NOD has {} values, not divisible by {n_nodes} nodes per cell",
            nod.len()
        )));
    }
    let n_cells = nod.len() / n_nodes;

    let flat: Vec<usize> = nod
        .iter()
        .map(|&x| med_node_id(x, n_points, med_type_name))
        .collect::<Result<_, _>>()?;
    let conn = disk_matrix(flat, n_cells, n_nodes, interlace)?;
    // The VTK→MED permutation is self-inverse.
    let conn = reorder_connectivity(&conn.view(), et.med_permutation());

    let fam = read_fam_array(&grp)?;

    Ok((conn, fam))
}

fn read_fam_array(grp: &Group) -> Result<Option<Array1<i64>>, MefikitIOError> {
    Ok(grp.dataset("FAM").ok().and_then(|ds| ds.read().ok()))
}

type PolyBlock = (Array1<usize>, Array1<usize>, Option<Array1<i64>>);

fn read_polygon_block(
    mai: &Group,
    med_type_name: &str,
    n_points: usize,
) -> Result<PolyBlock, MefikitIOError> {
    let grp = mai.group(med_type_name)?;
    let nod: Array1<i64> = grp.dataset("NOD")?.read()?;
    let inn: Array1<i64> = grp.dataset("INN")?.read()?;
    if inn.is_empty() || inn[0] != 1 {
        return Err(MefikitIOError::MalformedFile(format!(
            "MED {med_type_name} INN must start at the 1-based sentinel 1"
        )));
    }

    let data: Vec<usize> = nod
        .iter()
        .map(|&x| med_node_id(x, n_points, med_type_name))
        .collect::<Result<_, _>>()?;
    // MED INN has n+1 entries for n polygons: [1, end1+1, ..., endN+1].
    // Subtract 1 then drop leading 0 to get mefikit's n-entry cumulative-end offsets.
    let offsets: Vec<usize> = inn
        .iter()
        .skip(1)
        .map(|&x| med_offset(x, med_type_name))
        .collect::<Result<_, _>>()?;
    validate_non_decreasing_offsets(&offsets, data.len(), med_type_name)?;

    let fam = read_fam_array(&grp)?;

    Ok((Array1::from_vec(data), Array1::from_vec(offsets), fam))
}

fn read_polyhedron_block(mai: &Group, n_points: usize) -> Result<PolyBlock, MefikitIOError> {
    let grp = mai.group("POE")?;
    let nod: Array1<i64> = grp.dataset("NOD")?.read()?;
    let inn: Array1<i64> = grp.dataset("INN")?.read()?;
    let ifn: Array1<i64> = grp.dataset("IFN")?.read()?;
    if inn.is_empty() || inn[0] != 1 || ifn.is_empty() || ifn[0] != 1 {
        return Err(MefikitIOError::MalformedFile(
            "MED POE INN and IFN must start at the 1-based sentinel 1".to_string(),
        ));
    }

    let nod: Vec<usize> = nod
        .iter()
        .map(|&x| med_node_id(x, n_points, "POE"))
        .collect::<Result<_, _>>()?;
    // MED INN has n_faces+1 entries (leading 1-based sentinel). Convert to 0-based cumulative.
    let inn: Vec<usize> = inn
        .iter()
        .map(|&x| med_offset(x, "POE INN"))
        .collect::<Result<_, _>>()?;
    // MED IFN has n_poly+1 entries (leading 1-based sentinel). Convert to 0-based cumulative.
    let ifn: Vec<usize> = ifn
        .iter()
        .map(|&x| med_offset(x, "POE IFN"))
        .collect::<Result<_, _>>()?;
    validate_non_decreasing_offsets(&inn, nod.len(), "POE INN")?;
    validate_non_decreasing_offsets(&ifn, inn.len().saturating_sub(1), "POE IFN")?;

    let n_poly = ifn.len() - 1;

    // Flatten each polyhedron's faces into a single contiguous slice,
    // inserting usize::MAX sentinels between faces (mefikit convention).
    let mut data = Vec::new();
    let mut offsets = Vec::with_capacity(n_poly);

    for p in 0..n_poly {
        let face_start = ifn[p];
        let face_end = ifn[p + 1];
        for f_idx in face_start..face_end {
            let node_start = inn[f_idx];
            let node_end = inn[f_idx + 1];
            data.extend_from_slice(&nod[node_start..node_end]);
            data.push(usize::MAX);
        }
        offsets.push(data.len());
    }

    let fam = read_fam_array(&grp)?;

    Ok((Array1::from_vec(data), Array1::from_vec(offsets), fam))
}

/// Build group_name → element_index map from FAS family data and per-element FAM array.
fn build_groups_from_fas(
    fam_id_to_names: &BTreeMap<i64, Vec<String>>,
    fam_array: &Array1<i64>,
) -> BTreeMap<String, Vec<usize>> {
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (elem_idx, &fam_id) in fam_array.iter().enumerate() {
        if fam_id == 0 {
            continue;
        }
        if let Some(names) = fam_id_to_names.get(&fam_id) {
            for name in names {
                groups.entry(name.clone()).or_default().push(elem_idx);
            }
        }
    }

    groups
}

/// Assign families/groups to a block and insert it into the mesh.
fn insert_block(
    mesh: &mut UMesh,
    mut block: ElementBlock,
    fam: &Option<Array1<i64>>,
    elem_fam_map: &BTreeMap<i64, Vec<String>>,
) {
    if let Some(fam_arr) = fam {
        let groups = build_groups_from_fas(elem_fam_map, fam_arr);
        block.set_families(fam_arr.mapv(|x| x as usize).into_shared());
        if !groups.is_empty() {
            block.set_groups_internal(groups);
        }
    }
    let (key, wrapped) = block.into_entry();
    mesh.element_blocks.entry(key).or_insert(wrapped);
}

/// Read a MED file into a `UMesh`.
#[cfg(test)]
pub fn read(path: impl AsRef<Path>) -> Result<UMesh, MefikitIOError> {
    let file = File::open(path)?;

    // Navigate to mesh ensemble.
    let ensemble = file.group("ENS_MAA")?;
    let mesh_names = ensemble.member_names()?;
    if mesh_names.is_empty() {
        return Err(MefikitIOError::MalformedFile(
            "No meshes found in MED file".into(),
        ));
    }
    if mesh_names.len() > 1 {
        return Err(MefikitIOError::MalformedFile(format!(
            "MED file contains {} meshes; use MeshFile.read to load a named mesh",
            mesh_names.len()
        )));
    }
    read_mesh_named(&file, &mesh_names[0])
}

/// Read one named mesh and its fields from an already-open MED file.
#[cfg(test)]
pub(super) fn read_mesh_named(file: &File, mesh_name: &str) -> Result<UMesh, MefikitIOError> {
    let mut mesh = read_mesh_base(file, mesh_name)?;
    read_fields_named(file, mesh_name, &mut mesh, None)?;
    Ok(mesh)
}

/// Read only the topology, coordinates and groups of one named mesh.
pub(super) fn read_mesh_base(file: &File, mesh_name: &str) -> Result<UMesh, MefikitIOError> {
    let ensemble = file.group("ENS_MAA")?;
    let med_mesh = ensemble.group(mesh_name)?;

    // Spatial dimension.
    let dim = read_space_dimension(&med_mesh, mesh_name)?;

    // Navigate to time-step level. If NOE is not directly under med_mesh,
    // descend into the sole time-step sub-group.
    let data_level = if med_mesh.group("NOE").is_ok() {
        med_mesh.clone()
    } else {
        let steps = med_mesh.member_names()?;
        if steps.is_empty() {
            return Err(MefikitIOError::MalformedFile(
                "No time-step groups found in mesh".into(),
            ));
        }
        if steps.len() > 1 {
            return Err(MefikitIOError::MalformedFile(
                "Multiple time-step groups found; only single step is supported".into(),
            ));
        }
        med_mesh.group(&steps[0])?
    };

    // Read coordinates.
    let (n_points, coords) = read_nodal_data(&data_level, dim)?;

    let mut mesh = UMesh::new(coords.into_shared());

    // Parse FAS for family/group information.
    let fas_root = file.group("FAS").ok();
    let (_node_fam_map, elem_fam_map) = match &fas_root {
        Some(root) => read_fas(root, mesh_name)?,
        None => (BTreeMap::new(), BTreeMap::new()),
    };

    // Node families (stored in point_data convention; we skip for now since
    // mefikit doesn't have a direct per-node family slot on UMesh itself).

    // Read element blocks.
    let mai = data_level.group("MAI")?;

    for med_type_name in mai.member_names()? {
        let et = match med_name_to_element_type(&med_type_name) {
            Some(et) => et,
            None => {
                eprintln!(
                    "warning: skipping unsupported MED element type {med_type_name:?} in mesh {mesh_name:?}"
                );
                continue;
            }
        };

        let (block, fam) = match et {
            ElementType::PGON => {
                let (data, offsets, fam) = read_polygon_block(&mai, &med_type_name, n_points)?;
                let block = ElementBlock::new_poly(
                    et,
                    data.into_shared(),
                    offsets.into_shared(),
                    None,
                    None,
                );
                (block, fam)
            }
            ElementType::PHED => {
                let (data, offsets, fam) = read_polyhedron_block(&mai, n_points)?;
                let block = ElementBlock::new_poly(
                    et,
                    data.into_shared(),
                    offsets.into_shared(),
                    None,
                    None,
                );
                (block, fam)
            }
            _ => {
                let (conn, fam) = read_regular_block(&mai, &med_type_name, et, n_points)?;
                let block = ElementBlock::new_regular(et, conn.into_shared(), None, None);
                (block, fam)
            }
        };
        insert_block(&mut mesh, block, &fam, &elem_fam_map);
    }

    Ok(mesh)
}

struct FieldStepSupport {
    types: BTreeSet<ElementType>,
    has_non_cell: bool,
}

/// Returns the cell supports that can be represented by `UMesh`.
///
/// Profiles, unsupported element types, and partial per-dimension supports
/// cannot be mapped safely: inserting them would leave a field defined on only
/// some blocks, which breaks the `UMesh` field invariants.
fn field_step_support(step_grp: &Group, mesh: &UMesh) -> Result<FieldStepSupport, String> {
    let mut types = BTreeSet::new();
    let mut has_non_cell = false;

    for member in step_grp.member_names().unwrap_or_default() {
        let Some(med_type) = member.strip_prefix("MAI.") else {
            has_non_cell = true;
            continue;
        };
        let et = med_name_to_element_type(med_type)
            .ok_or_else(|| format!("unsupported MED element type {med_type:?}"))?;
        let mai_grp = step_grp
            .group(&member)
            .map_err(|_| format!("missing support group {member:?}"))?;
        if mai_grp.group(MED_NO_PROFILE).is_err() {
            return Err(format!("support {member:?} uses a profile"));
        }
        if !mesh.element_blocks.contains_key(&et) {
            return Err(format!("support {member:?} has no matching mesh block"));
        }
        types.insert(et);
    }

    if types.is_empty() {
        return Err("no cell support".to_string());
    }

    let dimensions: BTreeSet<Dimension> = types.iter().map(|et| et.dimension()).collect();
    for dimension in dimensions {
        for et in mesh
            .element_types()
            .filter(|et| et.dimension() == dimension)
        {
            if !types.contains(et) {
                return Err(format!("partial support at dimension {dimension:?}"));
            }
        }
    }

    Ok(FieldStepSupport {
        types,
        has_non_cell,
    })
}

/// One computation step found in a MED field group.
struct FieldStep {
    file_index: usize,
    step: u64,
    time: f64,
    substep: Option<u64>,
    group: Group,
}

fn med_substep(order: i64) -> Option<u64> {
    u64::try_from(order).ok()
}

fn med_is_static_single_step_label(iteration: i64, order: i64) -> bool {
    matches!((iteration, order), (0, 0) | (1, 0) | (1, 1))
}

pub(super) fn med_field_is_series(step_labels: &[(i64, i64)]) -> bool {
    match step_labels {
        [] => false,
        // Static fields written by mefikit or external MED tools conventionally
        // use iteration/order labels (0, 0), (1, 0), or (1, 1). A single-step
        // series using one of those labels carries an explicit marker attribute.
        [(iteration, order)] => !med_is_static_single_step_label(*iteration, *order),
        _ => true,
    }
}

pub(super) fn med_field_is_series_in_group(field_grp: &Group, step_labels: &[(i64, i64)]) -> bool {
    read_optional_attr::<i64>(field_grp, MED_SERIES_MARKER).is_some_and(|marker| marker != 0)
        || med_field_is_series(step_labels)
}

fn existing_field_is_series(field_grp: &Group) -> bool {
    let mut labels = Vec::new();
    for child in field_grp.member_names().unwrap_or_default() {
        let Ok(step_grp) = field_grp.group(&child) else {
            continue;
        };
        let iteration = read_optional_attr::<i64>(&step_grp, "NDT").unwrap_or(-1);
        let order = read_optional_attr::<i64>(&step_grp, "NOR").unwrap_or(-1);
        labels.push((iteration, order));
    }
    med_field_is_series_in_group(field_grp, &labels)
}

fn prune_existing_steps(
    field_grp: &Group,
    incoming_series: bool,
    existing_series: bool,
    incoming_keys: &BTreeSet<String>,
) {
    for child in field_grp.member_names().unwrap_or_default() {
        if field_grp.group(&child).is_ok()
            && (!incoming_series || !existing_series || incoming_keys.contains(&child))
        {
            let _ = field_grp.unlink(&child);
        }
    }
}

fn set_med_series_marker(field_grp: &Group, present: bool) -> Result<(), MefikitIOError> {
    if present {
        match field_grp.attr(MED_SERIES_MARKER) {
            Ok(attr) => attr.write_scalar(&1i64)?,
            Err(_) => write_scalar_attr(field_grp, MED_SERIES_MARKER, 1i64)?,
        }
    } else if field_grp.attr(MED_SERIES_MARKER).is_ok() {
        field_grp.delete_attr(MED_SERIES_MARKER)?;
    }
    Ok(())
}

fn med_group_needs_series_marker(series: bool, step: u64, nor: i64) -> bool {
    series
        && i64::try_from(step)
            .map(|iteration| !med_field_is_series(&[(iteration, nor)]))
            .unwrap_or(false)
}

fn med_step_number(iteration: i64, file_index: usize) -> u64 {
    if iteration >= 0 {
        iteration as u64
    } else {
        file_index as u64
    }
}

/// Reads one `CO` support, or `None` when it is missing or malformed.
fn read_field_values(prof: &Group, n_components: usize) -> Option<nd::ArrayD<f64>> {
    let n_cells = read_optional_attr::<i64>(prof, "NBR").unwrap_or(0) as usize;
    let co_dataset = prof.dataset("CO").ok()?;
    let interlace = disk_interlace(&co_dataset);
    let co: Array1<f64> = co_dataset.read().ok()?;

    Some(if n_components == 1 {
        co.into_dyn()
    } else {
        disk_matrix(co.to_vec(), n_cells, n_components, interlace)
            .ok()?
            .into_dyn()
    })
}

/// Read element-centered fields from the CHA group into a named mesh.
///
/// `field_steps` is an optional per-field selection in the file's step order.
/// `None` reads every step.
/// Whether a MED field group stores its values on nodes.
pub(super) fn field_has_node_support(field_grp: &Group) -> bool {
    field_grp
        .member_names()
        .unwrap_or_default()
        .into_iter()
        .any(|step_name| {
            field_grp
                .group(&step_name)
                .ok()
                .and_then(|step| step.group("NOE").ok())
                .is_some()
        })
}

/// Reads a node-supported MED field into the mesh's sidecar node support.
fn read_node_field(
    field_grp: &Group,
    field_name: &str,
    mesh_name: &str,
    mesh: &mut UMesh,
    n_co: usize,
    field_steps: Option<&BTreeMap<String, FieldStepSelection>>,
) -> Result<(), MefikitIOError> {
    let mut steps: Vec<(usize, i64, i64, f64, Group)> = Vec::new();
    for (index, step_name) in field_grp
        .member_names()
        .unwrap_or_default()
        .into_iter()
        .enumerate()
    {
        let Ok(step_grp) = field_grp.group(&step_name) else {
            continue;
        };
        let iteration = read_optional_attr::<i64>(&step_grp, "NDT").unwrap_or(-1);
        let order = read_optional_attr::<i64>(&step_grp, "NOR").unwrap_or(-1);
        let time = read_optional_attr::<f64>(&step_grp, "PDT").unwrap_or(0.0);
        steps.push((index, iteration, order, time, step_grp));
    }
    steps.sort_by_key(|(index, iteration, order, _, _)| (*iteration, *order, *index));
    let labels: Vec<(i64, i64)> = steps
        .iter()
        .map(|(_, iteration, order, _, _)| (*iteration, *order))
        .collect();
    let is_series = med_field_is_series_in_group(field_grp, &labels);
    let total_steps = steps.len();
    let steps: Vec<(usize, u64, f64, Option<u64>, Group)> = steps
        .into_iter()
        .enumerate()
        .map(|(file_index, (_, iteration, order, time, group))| {
            (
                file_index,
                med_step_number(iteration, file_index),
                time,
                med_substep(order),
                group,
            )
        })
        .collect();
    if total_steps == 0 {
        return Ok(());
    }
    let chosen: BTreeSet<usize> = match field_steps.and_then(|fields| fields.get(field_name)) {
        Some(FieldStepSelection::Static(load)) => {
            if *load {
                (0..total_steps).collect()
            } else {
                return Ok(());
            }
        }
        Some(FieldStepSelection::Indices(set)) => set
            .iter()
            .copied()
            .filter(|index| *index < total_steps)
            .collect(),
        None => (0..total_steps).collect(),
    };
    if chosen.is_empty() {
        return Ok(());
    }

    let n_nodes = mesh.coords().nrows();
    let used = mesh.used_nodes();
    for (file_index, step, time, substep, step_grp) in steps {
        if !chosen.contains(&file_index) {
            continue;
        }
        let Ok(noe_grp) = step_grp.group("NOE") else {
            continue;
        };
        let Ok(prof) = noe_grp.group(MED_NO_PROFILE) else {
            eprintln!(
                "warning: skipping node field {field_name:?} on mesh {mesh_name:?}: profiles \
                 and partial node supports are not supported"
            );
            continue;
        };
        let Some(values) = read_field_values(&prof, n_co) else {
            continue;
        };
        if values.ndim() == 0 || values.shape()[0] != n_nodes {
            eprintln!(
                "warning: skipping node field {field_name:?} on mesh {mesh_name:?}: it has {} \
                 values for {n_nodes} nodes",
                values.shape().first().copied().unwrap_or(0)
            );
            continue;
        }

        // Node fields live on used nodes only; subset MED's full-node array.
        let values = if values.ndim() == 1 {
            let mut v = nd::Array1::zeros(used.len());
            for (i, &node) in used.iter().enumerate() {
                if node < values.shape()[0] {
                    v[i] = values[[node]];
                }
            }
            v.into_dyn()
        } else {
            let mut shape = vec![used.len()];
            shape.extend_from_slice(&values.shape()[1..]);
            let mut v = nd::ArrayD::zeros(nd::IxDyn(&shape));
            for (i, &node) in used.iter().enumerate() {
                if node < values.shape()[0] {
                    v.index_axis_mut(nd::Axis(0), i)
                        .assign(&values.index_axis(nd::Axis(0), node));
                }
            }
            v
        };

        let field_key = if is_series {
            FieldKey::new(field_name, step, time)
                .with_substep(substep)
                .name()
        } else {
            field_name.to_owned()
        };
        mesh.set_node_field(&field_key, values.into_shared())
            .map_err(MefikitIOError::InvalidMesh)?;
    }
    Ok(())
}

pub(super) fn read_fields_named(
    file: &File,
    mesh_name: &str,
    mesh: &mut UMesh,
    field_steps: Option<&BTreeMap<String, FieldStepSelection>>,
) -> Result<(), MefikitIOError> {
    let cha = match file.group("CHA") {
        Ok(group) => group,
        Err(_) => return Ok(()),
    };

    for field_name in cha.member_names().unwrap_or_default() {
        if let Some(fields) = field_steps
            && !fields.contains_key(&field_name)
        {
            continue;
        }
        let field_grp = match cha.group(&field_name) {
            Ok(g) => g,
            Err(_) => continue,
        };

        let field_mesh = read_group_attr(&field_grp, "MAI").unwrap_or_default();
        let field_mesh = field_mesh.trim();
        if !field_mesh.is_empty() && field_mesh != mesh_name {
            continue;
        }

        let n_co = read_optional_attr::<i64>(&field_grp, "NCO").unwrap_or(1) as usize;

        let mut node_steps = 0usize;
        let mut cell_steps = 0usize;
        for step_name in field_grp.member_names().unwrap_or_default() {
            if let Ok(step_grp) = field_grp.group(&step_name) {
                if step_grp.group("NOE").is_ok() {
                    node_steps += 1;
                } else {
                    cell_steps += 1;
                }
            }
        }
        if node_steps > 0 && cell_steps > 0 {
            return Err(MefikitIOError::InvalidMesh(format!(
                "field {field_name:?} on mesh {mesh_name:?} mixes node and cell steps, \
                     which is not supported"
            )));
        }

        if node_steps > 0 {
            read_node_field(&field_grp, &field_name, mesh_name, mesh, n_co, field_steps)?;
            continue;
        }

        let mut steps: Vec<(usize, i64, i64, f64, Group)> = Vec::new();
        for (index, step_name) in field_grp
            .member_names()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            let Ok(step_grp) = field_grp.group(&step_name) else {
                continue;
            };
            let iteration = read_optional_attr::<i64>(&step_grp, "NDT").unwrap_or(-1);
            let order = read_optional_attr::<i64>(&step_grp, "NOR").unwrap_or(-1);
            let time = read_optional_attr::<f64>(&step_grp, "PDT").unwrap_or(0.0);
            steps.push((index, iteration, order, time, step_grp));
        }
        steps.sort_by_key(|(index, iteration, order, _, _)| (*iteration, *order, *index));
        let labels: Vec<(i64, i64)> = steps
            .iter()
            .map(|(_, iteration, order, _, _)| (*iteration, *order))
            .collect();
        let is_series = med_field_is_series_in_group(&field_grp, &labels);
        let total_steps = steps.len();
        let steps: Vec<FieldStep> = steps
            .into_iter()
            .enumerate()
            .map(
                |(file_index, (_, iteration, order, time, group))| FieldStep {
                    file_index,
                    step: med_step_number(iteration, file_index),
                    time,
                    substep: med_substep(order),
                    group,
                },
            )
            .collect();
        if total_steps == 0 {
            continue;
        }
        let chosen: BTreeSet<usize> = match field_steps.and_then(|fields| fields.get(&field_name)) {
            Some(FieldStepSelection::Static(load)) => {
                if *load {
                    (0..total_steps).collect()
                } else {
                    continue;
                }
            }
            Some(FieldStepSelection::Indices(set)) => set
                .iter()
                .copied()
                .filter(|index| *index < total_steps)
                .collect(),
            None => (0..total_steps).collect(),
        };
        if chosen.is_empty() {
            continue;
        }
        let steps: Vec<FieldStep> = steps
            .into_iter()
            .filter(|step| chosen.contains(&step.file_index))
            .collect();

        let mut expected_types: Option<BTreeSet<ElementType>> = None;
        let mut has_non_cell = false;
        let mut skip_reason = None;
        for step in &steps {
            match field_step_support(&step.group, mesh) {
                Ok(support) => {
                    if let Some(expected) = &expected_types {
                        if expected != &support.types {
                            skip_reason =
                                Some("cell support changes between selected steps".to_string());
                            break;
                        }
                    } else {
                        expected_types = Some(support.types);
                    }
                    has_non_cell |= support.has_non_cell;
                }
                Err(reason) => {
                    skip_reason = Some(reason);
                    break;
                }
            }
        }
        if let Some(reason) = skip_reason {
            eprintln!("warning: skipping field {field_name:?} on mesh {mesh_name:?}: {reason}");
            continue;
        }
        if has_non_cell {
            eprintln!(
                "warning: loading only cell values of MED field {field_name:?} on mesh \
                     {mesh_name:?}; non-cell supports are not supported"
            );
        }

        for step in steps {
            let field_key = if is_series {
                FieldKey::new(field_name.clone(), step.step, step.time)
                    .with_substep(step.substep)
                    .name()
            } else {
                field_name.clone()
            };

            for member in step.group.member_names().unwrap_or_default() {
                let Some(med_type) = member.strip_prefix("MAI.") else {
                    continue;
                };
                let Some(et) = med_name_to_element_type(med_type) else {
                    eprintln!(
                        "warning: skipping field {field_name:?} on unsupported MED element type {med_type:?}"
                    );
                    continue;
                };
                let Ok(mai_grp) = step.group.group(&member) else {
                    continue;
                };
                let Ok(prof) = mai_grp.group(MED_NO_PROFILE) else {
                    continue;
                };
                let Some(arr) = read_field_values(&prof, n_co) else {
                    continue;
                };
                if let Some(block) = mesh.element_blocks.get_mut(&et) {
                    block.fields.insert(field_key.clone(), arr.into_shared());
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::ElementIds;
    use crate::mesh::ElementLike;
    use crate::mesh_examples as me;
    use hdf5_metno::types::IntSize;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    fn assert_mesh_eq(a: &UMesh, b: &UMesh) {
        assert_eq!(a.coords(), b.coords());
        let elems1: Vec<_> = a
            .elements()
            .map(|e| (e.element_type(), e.connectivity.to_vec()))
            .collect();
        let elems2: Vec<_> = b
            .elements()
            .map(|e| (e.element_type(), e.connectivity.to_vec()))
            .collect();
        assert_eq!(elems1.len(), elems2.len());
        for ((et1, c1), (et2, c2)) in elems1.iter().zip(elems2.iter()) {
            assert_eq!(et1, et2);
            assert_eq!(c1, c2);
        }

        // Compare family ID multisets per element type. The family ordering may
        // differ when blocks merge (e.g. polygon3+polygon5 → single PGON on
        // write), but the multiset of family IDs per type must match.
        let fams_a = collect_families_by_type(a);
        let fams_b = collect_families_by_type(b);
        let mut types_a: Vec<_> = fams_a.keys().collect();
        let mut types_b: Vec<_> = fams_b.keys().collect();
        types_a.sort();
        types_b.sort();
        assert_eq!(types_a, types_b, "element types differ between meshes");
        for (et, fa) in &fams_a {
            let fb = fams_b.get(et).expect("missing block type in b");
            let mut sa = fa.clone();
            let mut sb = fb.clone();
            sa.sort();
            sb.sort();
            assert_eq!(sa, sb, "family ID multisets differ for {et:?}");
        }

        // Compare groups per element type (group→family-id-sets).
        let groups_a = collect_groups_by_type(a);
        let groups_b = collect_groups_by_type(b);
        let mut gtypes_a: Vec<_> = groups_a.keys().collect();
        let mut gtypes_b: Vec<_> = groups_b.keys().collect();
        gtypes_a.sort();
        gtypes_b.sort();
        assert_eq!(gtypes_a, gtypes_b, "element types with groups differ");
        for (et, ga) in &groups_a {
            let gb = groups_b.get(et).expect("missing block type in b");
            assert_eq!(ga, gb, "groups differ for {et:?}");
        }
    }

    /// Collect families per element type (concatenated across blocks of the same type).
    fn collect_families_by_type(mesh: &UMesh) -> BTreeMap<ElementType, Vec<usize>> {
        let mut result: BTreeMap<ElementType, Vec<usize>> = BTreeMap::new();
        for (et, block) in mesh.blocks() {
            result
                .entry(*et)
                .or_default()
                .extend(block.families().iter());
        }
        result
    }

    /// Collect groups per element type (merged across blocks of the same type).
    fn collect_groups_by_type(
        mesh: &UMesh,
    ) -> BTreeMap<ElementType, BTreeMap<String, BTreeSet<usize>>> {
        let mut result: BTreeMap<ElementType, BTreeMap<String, BTreeSet<usize>>> = BTreeMap::new();
        for (et, block) in mesh.blocks() {
            let entry = result.entry(*et).or_default();
            for (name, fids) in block.groups() {
                entry.entry(name.clone()).or_default().extend(fids);
            }
        }
        result
    }

    #[test]
    fn test_roundtrip_med_2d() {
        let path = PathBuf::from("test_roundtrip_med_2d.med");
        let mesh = me::make_mesh_2d_multi();
        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_med_3d() {
        let path = PathBuf::from("test_roundtrip_med_3d.med");
        let mesh = me::make_imesh_3d(2);
        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_med_phed() {
        let path = PathBuf::from("test_roundtrip_med_phed.med");

        let coords = Array2::from_shape_vec(
            (8, 3),
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
                0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
            ],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());

        let conn: Vec<usize> = vec![
            0,
            1,
            2,
            3,
            usize::MAX,
            4,
            7,
            6,
            5,
            usize::MAX,
            0,
            4,
            5,
            1,
            usize::MAX,
            2,
            6,
            7,
            3,
            usize::MAX,
            0,
            3,
            7,
            4,
            usize::MAX,
            1,
            5,
            6,
            2,
            usize::MAX,
        ];
        mesh.add_element(ElementType::PHED, &conn, None);

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_med_groups() {
        let path = PathBuf::from("test_roundtrip_med_groups.med");
        let mesh = me::make_imesh_3d(2);
        let mut mesh = mesh;

        let mut wall_ids = ElementIds::new();
        wall_ids.add_block(ElementType::HEX8, vec![0, 1]);
        mesh.add_to_group("wall", &wall_ids);

        let mut inlet_ids = ElementIds::new();
        inlet_ids.add_block(ElementType::HEX8, vec![2]);
        mesh.add_to_group("inlet", &inlet_ids);

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_med_groups_overlapping() {
        let path = PathBuf::from("test_roundtrip_med_groups_overlapping.med");
        let mesh = me::make_imesh_3d(2);
        let mut mesh = mesh;

        let mut ids1 = ElementIds::new();
        ids1.add_block(ElementType::HEX8, vec![0, 1, 2]);
        mesh.add_to_group("region_a", &ids1);

        let mut ids2 = ElementIds::new();
        ids2.add_block(ElementType::HEX8, vec![2, 3, 4]);
        mesh.add_to_group("region_b", &ids2);

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_med_group_covers_whole_block() {
        // A group that covers every element of a block must survive a roundtrip:
        // it used to be silently dropped because the added cells never left the
        // reserved family 0, which the writer skips.
        let path = PathBuf::from("test_roundtrip_med_whole_block_group.med");
        let mesh = me::make_imesh_3d(2);
        let mut mesh = mesh;

        let n_hex = mesh.block(ElementType::HEX8).unwrap().len();
        let mut all_ids = ElementIds::new();
        all_ids.add_block(ElementType::HEX8, (0..n_hex).collect());
        mesh.add_to_group("everything", &all_ids);

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_med_groups_multi_block() {
        // Families form a single MED namespace shared by every element block.
        // Two differently-named groups in different blocks must not collide,
        // even though each is the first family of its own block.
        let path = PathBuf::from("test_roundtrip_med_groups_multi_block.med");
        let mesh = me::make_mesh_2d_multi_simple();
        let mut mesh = mesh;

        let mut seg_ids = ElementIds::new();
        seg_ids.add_block(ElementType::SEG2, vec![0]);
        mesh.add_to_group("seg_group", &seg_ids);

        let mut quad_ids = ElementIds::new();
        quad_ids.add_block(ElementType::QUAD4, vec![0]);
        mesh.add_to_group("quad_group", &quad_ids);

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_med_file_declares_3_0_8() {
        // A 4.1+ declaration makes readers call the modern field API, which
        // needs bitfield LEN/LGC attributes that safe hdf5-metno cannot write.
        // Stay on the latest 3.0 release so readers use the legacy field API.
        let path = PathBuf::from("test_med_file_declares_3_0_8.med");
        let mesh = me::make_mesh_2d_quad();
        write(&path, &mesh.view()).unwrap();

        let file = File::open(&path).unwrap();
        let info = file.group("INFOS_GENERALES").unwrap();
        let version = |name| info.attr(name).unwrap().read_scalar::<i64>().unwrap();
        assert_eq!(
            (version("MAJ"), version("MIN"), version("REL")),
            (3, 0, 8),
            "writer must declare MED 3.0.8 until 4.1 support metadata can be written"
        );

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn test_med_dataset_entity_counts() {
        // NBR is the entity count, not the number of stored values: COO has
        // dim values per point and NOD/CO have one value per cell per node or
        // component.
        let path = PathBuf::from("test_med_dataset_entity_counts.med");
        let mut mesh = me::make_mesh_2d_quad();
        let n_cells = mesh.block(ElementType::QUAD4).unwrap().len();
        let n_points = mesh.coords().nrows();
        let values = Array1::from_elem(n_cells, 1.0).into_dyn().into_shared();
        mesh.update_field(
            "p",
            crate::mesh::FieldArcD::new(BTreeMap::from([(ElementType::QUAD4, values)])),
        );

        write(&path, &mesh.view()).unwrap();
        let file = File::open(&path).unwrap();
        let med_mesh = file.group("ENS_MAA").unwrap().group("mesh").unwrap();
        let step_name = med_mesh.member_names().unwrap()[0].clone();
        let step = med_mesh.group(&step_name).unwrap();

        let nbr = |ds: &Dataset| ds.attr("NBR").unwrap().read_scalar::<i64>().unwrap();
        let noe = step.group("NOE").unwrap();
        assert_eq!(nbr(&noe.dataset("COO").unwrap()), n_points as i64);

        let mai = step.group("MAI").unwrap();
        assert_eq!(
            nbr(&mai.group("QU4").unwrap().dataset("NOD").unwrap()),
            n_cells as i64
        );

        let field_grp = file.group("CHA").unwrap().group("p").unwrap();
        let field_step_name = field_grp.member_names().unwrap()[0].clone();
        let co = field_grp
            .group(&field_step_name)
            .unwrap()
            .group("MAI.QU4")
            .unwrap()
            .group(MED_NO_PROFILE)
            .unwrap()
            .dataset("CO")
            .unwrap();
        assert_eq!(nbr(&co), n_cells as i64);

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn test_med_groups_nom_fixed_string() {
        // The FAM GRO/NOM dataset must be stored exactly as the MED library
        // stores it: an H5T_ARRAY of MED_GROUPE_NAME_SIZE (80) signed bytes per
        // group name. The MED reader (medcoupling) rejects plain int8 arrays and
        // HDF5 strings alike for this dataset.
        let path = PathBuf::from("test_med_groups_nom_fixed_string.med");
        let mesh = me::make_imesh_3d(2);
        let mut mesh = mesh;

        let mut wall_ids = ElementIds::new();
        wall_ids.add_block(ElementType::HEX8, vec![0, 1, 2, 3]);
        mesh.add_to_group("wall", &wall_ids);

        write(&path, &mesh.view()).unwrap();

        let file = File::open(&path).unwrap();
        let fas = file.group("FAS").unwrap();
        let families = fas.group("mesh").unwrap();
        let eleme = families.group("ELEME").unwrap();
        let fam1 = eleme.group("FAM_-1_").unwrap();
        let gro = fam1.group("GRO").unwrap();
        let nom_ds = gro.dataset("NOM").unwrap();
        let nom_dt = nom_ds.dtype().unwrap().to_descriptor().unwrap();
        assert_eq!(
            nom_dt,
            TypeDescriptor::FixedArray(
                Box::new(TypeDescriptor::Integer(IntSize::U1)),
                MED_GROUPE_NAME_SIZE
            ),
            "GRO/NOM must be an array of {}x int8 per name",
            MED_GROUPE_NAME_SIZE
        );

        let names = read_group_names(&nom_ds);
        assert_eq!(names, vec!["wall".to_string()]);

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn test_roundtrip_field_scalar() {
        let path = PathBuf::from("test_roundtrip_field_scalar.med");
        let mut mesh = me::make_imesh_3d(2);
        let n_hex = mesh.block(ElementType::HEX8).unwrap().len();

        let vals: Vec<f64> = (0..n_hex).map(|i| i as f64 * 1.5).collect();
        let arr = Array1::from_vec(vals).into_dyn().into_shared();
        let field_map: BTreeMap<_, _> = BTreeMap::from([(ElementType::HEX8, arr)]);
        mesh.update_field("temperature", crate::mesh::FieldArcD::new(field_map));

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let f1 = mesh.field("temperature", None).unwrap();
        let f2 = mesh2.field("temperature", None).unwrap();
        assert_eq!(
            f1.0.keys().collect::<Vec<_>>(),
            f2.0.keys().collect::<Vec<_>>()
        );
        for (et, v1) in &f1.0 {
            let v2 = f2.0.get(et).unwrap();
            assert_eq!(v1, v2, "field values differ for {et:?}");
        }
    }

    #[test]
    fn test_roundtrip_field_vector() {
        let path = PathBuf::from("test_roundtrip_field_vector.med");
        let mut mesh = me::make_imesh_3d(2);
        let n_hex = mesh.block(ElementType::HEX8).unwrap().len();

        let mut data = Array2::zeros((n_hex, 3));
        for i in 0..n_hex {
            data[[i, 0]] = i as f64;
            data[[i, 1]] = i as f64 * 2.0;
            data[[i, 2]] = i as f64 * 3.0;
        }
        let arr = data.into_dyn().into_shared();
        let field_map: BTreeMap<_, _> = BTreeMap::from([(ElementType::HEX8, arr)]);
        mesh.update_field("velocity", crate::mesh::FieldArcD::new(field_map));

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let f1 = mesh.field("velocity", None).unwrap();
        let f2 = mesh2.field("velocity", None).unwrap();
        assert_eq!(
            f1.0.keys().collect::<Vec<_>>(),
            f2.0.keys().collect::<Vec<_>>()
        );
        for (et, v1) in &f1.0 {
            let v2 = f2.0.get(et).unwrap();
            assert_eq!(v1, v2, "field values differ for {et:?}");
        }
    }

    #[test]
    fn test_roundtrip_field_multi_component() {
        let path = PathBuf::from("test_roundtrip_field_multi.med");
        let mut mesh = me::make_imesh_3d(2);
        let n_hex = mesh.block(ElementType::HEX8).unwrap().len();

        mesh.update_field(
            "temperature",
            crate::mesh::FieldArcD::new(BTreeMap::from([(
                ElementType::HEX8,
                Array1::from_vec((0..n_hex).map(|i| i as f64 * 0.1).collect())
                    .into_dyn()
                    .into_shared(),
            )])),
        );

        let mut vel = Array2::zeros((n_hex, 3));
        for i in 0..n_hex {
            vel[[i, 0]] = i as f64;
            vel[[i, 1]] = i as f64 * 2.0;
            vel[[i, 2]] = i as f64 * 3.0;
        }
        mesh.update_field(
            "velocity",
            crate::mesh::FieldArcD::new(BTreeMap::from([(
                ElementType::HEX8,
                vel.into_dyn().into_shared(),
            )])),
        );

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        // Verify scalar
        let f1 = mesh.field("temperature", None).unwrap();
        let f2 = mesh2.field("temperature", None).unwrap();
        for (et, v1) in &f1.0 {
            let v2 = f2.0.get(et).unwrap();
            assert_eq!(v1, v2, "temperature differs for {et:?}");
        }

        // Verify vector
        let f1 = mesh.field("velocity", None).unwrap();
        let f2 = mesh2.field("velocity", None).unwrap();
        for (et, v1) in &f1.0 {
            let v2 = f2.0.get(et).unwrap();
            assert_eq!(v1, v2, "velocity differs for {et:?}");
        }
    }

    #[test]
    fn test_roundtrip_node_field() {
        let path = PathBuf::from("test_roundtrip_node_field.med");
        let mut mesh = me::make_mesh_2d_quad();
        let n_nodes = mesh.coords().nrows();
        mesh.set_node_field(
            "temperature",
            Array1::from_vec((0..n_nodes).map(|i| i as f64 + 0.5).collect())
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        let mut velocity = Array2::zeros((n_nodes, 2));
        for i in 0..n_nodes {
            velocity[[i, 0]] = i as f64;
            velocity[[i, 1]] = i as f64 * 2.0;
        }
        mesh.set_node_field("velocity", velocity.into_dyn().into_shared())
            .unwrap();

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(
            mesh2.node_block_ids().unwrap().to_vec(),
            (0..n_nodes).collect::<Vec<_>>()
        );
        // Node fields must not be written as a PO1 cell block.
        assert!(mesh2.block(ElementType::VERTEX).is_none());
        assert_eq!(
            mesh2.node_field("temperature").unwrap().values,
            Array1::from_vec((0..n_nodes).map(|i| i as f64 + 0.5).collect())
                .into_dyn()
                .view()
        );
        assert_eq!(
            mesh2.node_field("velocity").unwrap().values,
            mesh.node_field("velocity").unwrap().values
        );
        mesh2.validate_structure().unwrap();
    }

    #[test]
    fn test_node_field_step_selection_uses_sorted_order() {
        let path = PathBuf::from("test_node_field_step_selection.med");
        let mut mesh = me::make_mesh_2d_quad();
        let n_nodes = mesh.coords().nrows();
        mesh.set_node_field(
            "T_step_1_time_0",
            Array1::from_elem(n_nodes, 1.0).into_dyn().into_shared(),
        )
        .unwrap();
        mesh.set_node_field(
            "T_step_2_time_1",
            Array1::from_elem(n_nodes, 2.0).into_dyn().into_shared(),
        )
        .unwrap();
        write(&path, &mesh.view()).unwrap();

        // Swap the logical step order without changing the HDF5 member order.
        // Both steps share one iteration and differ only by sub-iteration (NOR):
        // `(10, 1)` sorts before `(10, 2)`. The sparse MED iteration becomes the
        // mefikit step label and the varying NOR values become substeps.
        {
            let file = hdf5_metno::File::open_rw(&path).unwrap();
            let field = file.group("CHA").unwrap().group("T").unwrap();
            let names = field.member_names().unwrap();
            let first = field.group(&names[0]).unwrap();
            first.attr("NDT").unwrap().write_scalar(&10i64).unwrap();
            first.attr("NOR").unwrap().write_scalar(&2i64).unwrap();
            let second = field.group(&names[1]).unwrap();
            second.attr("NDT").unwrap().write_scalar(&10i64).unwrap();
            second.attr("NOR").unwrap().write_scalar(&1i64).unwrap();
        }

        let file = hdf5_metno::File::open(&path).unwrap();
        let field = file.group("CHA").unwrap().group("T").unwrap();
        let mut selected = BTreeMap::new();
        selected.insert(
            "T".to_string(),
            FieldStepSelection::Indices(BTreeSet::from([0])),
        );
        let mut mesh0 = me::make_mesh_2d_quad();
        read_node_field(&field, "T", "mesh", &mut mesh0, 1, Some(&selected)).unwrap();
        let values0 = mesh0.node_field("T_step_10_time_1_substep_1").unwrap();
        assert_eq!(
            values0.values,
            Array1::from_elem(n_nodes, 2.0).into_dyn().view()
        );

        let mut selected = BTreeMap::new();
        selected.insert(
            "T".to_string(),
            FieldStepSelection::Indices(BTreeSet::from([1])),
        );
        let mut mesh1 = me::make_mesh_2d_quad();
        read_node_field(&field, "T", "mesh", &mut mesh1, 1, Some(&selected)).unwrap();
        let values1 = mesh1.node_field("T_step_10_time_0_substep_2").unwrap();
        assert_eq!(
            values1.values,
            Array1::from_elem(n_nodes, 1.0).into_dyn().view()
        );

        drop(file);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn test_sparse_med_iterations_and_substep_roundtrip() {
        let path = PathBuf::from("test_sparse_substep.med");
        let mut mesh = me::make_mesh_2d_quad();
        let n = mesh.block(ElementType::QUAD4).unwrap().len();
        let field_map = |value: f64| {
            crate::mesh::FieldArcD::new(BTreeMap::from([(
                ElementType::QUAD4,
                Array1::from_elem(n, value).into_dyn().into_shared(),
            )]))
        };
        mesh.update_field("T_step_10_time_1_substep_1", field_map(1.0));
        mesh.update_field("T_step_10_time_0_substep_2", field_map(2.0));
        mesh.update_field("U_step_7_time_0", field_map(3.0));
        mesh.update_field("U_step_9_time_0.5", field_map(4.0));
        write(&path, &mesh.view()).unwrap();

        let read_back = read(&path).unwrap();
        assert_eq!(
            read_back
                .field("T_step_10_time_1_substep_1", None)
                .unwrap()
                .0[&ElementType::QUAD4][[0]],
            1.0
        );
        assert_eq!(
            read_back
                .field("T_step_10_time_0_substep_2", None)
                .unwrap()
                .0[&ElementType::QUAD4][[0]],
            2.0
        );
        assert_eq!(
            read_back.field("U_step_7_time_0", None).unwrap().0[&ElementType::QUAD4][[0]],
            3.0
        );
        assert_eq!(
            read_back.field("U_step_9_time_0.5", None).unwrap().0[&ElementType::QUAD4][[0]],
            4.0
        );

        // An explicit non-negative MED order becomes the substep, even when uniform.
        {
            let file = File::open_rw(&path).unwrap();
            let u = file.group("CHA").unwrap().group("U").unwrap();
            for name in u.member_names().unwrap() {
                let step = u.group(&name).unwrap();
                step.attr("NOR").unwrap().write_scalar(&3i64).unwrap();
            }
        }
        let uniform = read(&path).unwrap();
        assert!(uniform.field("U_step_7_time_0_substep_3", None).is_some());
        assert!(uniform.field("U_step_9_time_0.5_substep_3", None).is_some());
        let (_, u_steps) = uniform.resolve_time_series("U", None).unwrap();
        assert_eq!(
            u_steps
                .iter()
                .map(|s| (s.step, s.substep))
                .collect::<Vec<_>>(),
            vec![(7, Some(3)), (9, Some(3))]
        );

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn test_roundtrip_node_field_with_unused_coords() {
        let path = PathBuf::from("test_roundtrip_node_field_unused_coords.med");
        let coords = nd::arr2(&[
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [10.0, 10.0],
            [20.0, 20.0],
        ]);
        let mut mesh = UMesh::new(coords.into_shared());
        mesh.add_regular_block(
            ElementType::TRI3,
            nd::arr2(&[[0, 1, 2]]).into_shared(),
            None,
        );
        mesh.set_node_field(
            "temperature",
            Array1::from_vec(vec![1.5, 2.5, 3.5])
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        assert_eq!(mesh.node_block_ids().unwrap().to_vec(), vec![0, 1, 2]);

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        // Unused coordinates are serialised (with a NaN fill) rather than
        // silently compacted away.
        assert_eq!(mesh2.coords().nrows(), 5);
        assert_eq!(mesh2.node_block_ids().unwrap().to_vec(), vec![0, 1, 2]);
        assert_eq!(
            mesh2.node_field("temperature").unwrap().values,
            Array1::from_vec(vec![1.5, 2.5, 3.5]).into_dyn().view()
        );
        mesh2.validate_structure().unwrap();
    }

    #[test]
    fn test_med_export_structure() {
        // Structural check that the written MED file is consumable by external
        // tools: every mesh cell group must carry a numeric GEO attribute, and
        // every CHA field must expose NOM as an *attribute* (not a dataset).
        // tools: every mesh cell group must carry a numeric GEO attribute, and
        // every CHA field must expose NOM as an *attribute* (not a dataset).
        let path = PathBuf::from("test_med_export_structure.med");
        let mut mesh = me::make_mesh_2d_multi(); // SEG2 + QUAD4 + PGON
        let n_quad = mesh.block(ElementType::QUAD4).unwrap().len();
        let n_pgon = mesh.block(ElementType::PGON).unwrap().len();
        // update_field requires the field on every element type of the field's
        // dimension (here D2: QUAD4 + PGON).
        mesh.update_field(
            "pressure",
            crate::mesh::FieldArcD::new(BTreeMap::from([
                (
                    ElementType::QUAD4,
                    Array1::from_vec((0..n_quad).map(|i| i as f64 * 2.0).collect())
                        .into_dyn()
                        .into_shared(),
                ),
                (
                    ElementType::PGON,
                    Array1::from_vec((0..n_pgon).map(|i| i as f64 * 2.0).collect())
                        .into_dyn()
                        .into_shared(),
                ),
            ])),
        );

        write(&path, &mesh.view()).unwrap();

        let file = File::open(&path).unwrap();
        let ensemble = file.group("ENS_MAA").unwrap();
        let med_mesh = ensemble
            .group(&ensemble.member_names().unwrap()[0])
            .unwrap();
        let mai = med_mesh
            .group("-0000000000000000001-0000000000000000001")
            .unwrap()
            .group("MAI")
            .unwrap();

        // Every cell group must carry a numeric MED geometry-type code (GEO).
        let mut types: Vec<String> = mai
            .member_names()
            .unwrap()
            .into_iter()
            .filter(|n| mai.group(n).is_ok())
            .collect();
        types.sort();
        assert_eq!(types, vec!["POG", "QU4", "SE2"]);
        for med_type in ["SE2", "QU4", "POG"] {
            let grp = mai.group(med_type).unwrap();
            let geo: i64 = grp.attr("GEO").unwrap().read_scalar().unwrap();
            assert!(geo > 0, "GEO missing/invalid for {med_type}");
        }

        // The CHA field must have NOM as an attribute, not a dataset.
        let cha = file.group("CHA").unwrap();
        let field = cha.group("pressure").unwrap();
        assert!(field.attr("NOM").is_ok(), "field NOM must be an attribute");
        assert!(
            field.dataset("NOM").is_err(),
            "field NOM must not be a dataset"
        );

        // The NOM attribute must be a *fixed-length* ASCII string of exactly
        // MED_NOM_LEN bytes per component (MED standard), not variable-length.
        let nom_dt = field
            .attr("NOM")
            .unwrap()
            .dtype()
            .unwrap()
            .to_descriptor()
            .unwrap();
        assert_eq!(
            nom_dt,
            TypeDescriptor::FixedAscii(MED_NOM_LEN),
            "scalar field NOM must be a fixed-length {} char string",
            MED_NOM_LEN
        );
        let nom: FixedAscii<16> = field.attr("NOM").unwrap().read_scalar().unwrap();
        assert_eq!(nom.as_bytes(), b"pressure        ");

        // Round-trip sanity, then cleanup.
        let mesh2 = read(&path).unwrap();
        let f2 = mesh2.field("pressure", None).unwrap();
        let mut keys: Vec<_> = f2.0.keys().cloned().collect();
        keys.sort_by_key(|k| format!("{k:?}"));
        assert_eq!(
            keys,
            vec![ElementType::PGON, ElementType::QUAD4],
            "field must round-trip on both D2 blocks"
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// Build a cube mesh [0,1]^3 (8 corner nodes) with a HEX8 block plus,
    /// sharing those nodes, TET4 / QUAD4 / TRI3 / SEG2 / VERTEX blocks.
    fn make_mixed_3d_mesh() -> UMesh {
        let coords = Array2::from_shape_vec(
            (8, 3),
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
                0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            ],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());
        mesh.add_regular_block(
            ElementType::HEX8,
            arr2(&[[0, 1, 3, 2, 4, 5, 7, 6]]).to_shared(),
            None,
        );
        mesh.add_regular_block(ElementType::TET4, arr2(&[[0, 1, 2, 4]]).to_shared(), None);
        mesh.add_regular_block(ElementType::QUAD4, arr2(&[[0, 1, 5, 4]]).to_shared(), None);
        mesh.add_regular_block(ElementType::TRI3, arr2(&[[0, 1, 5]]).to_shared(), None);
        mesh.add_regular_block(ElementType::SEG2, arr2(&[[0, 1]]).to_shared(), None);
        mesh.add_regular_block(ElementType::VERTEX, arr2(&[[7]]).to_shared(), None);
        mesh
    }

    fn make_mixed_2d_mesh() -> UMesh {
        // Unit square + one hanging vertex, meshed with QUAD4 + TRI3 + SEG2 + VERTEX.
        let coords = Array2::from_shape_vec(
            (5, 2),
            vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());
        mesh.add_regular_block(ElementType::QUAD4, arr2(&[[0, 1, 2, 3]]).to_shared(), None);
        mesh.add_regular_block(ElementType::TRI3, arr2(&[[0, 1, 4]]).to_shared(), None);
        mesh.add_regular_block(ElementType::SEG2, arr2(&[[0, 1]]).to_shared(), None);
        mesh.add_regular_block(ElementType::VERTEX, arr2(&[[4]]).to_shared(), None);
        mesh
    }

    #[test]
    fn test_roundtrip_mixed_3d() {
        let path = PathBuf::from("test_roundtrip_mixed_3d.med");
        let mesh = make_mixed_3d_mesh();
        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_mixed_2d() {
        let path = PathBuf::from("test_roundtrip_mixed_2d.med");
        let mesh = make_mixed_2d_mesh();
        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_pgon_2d_mixed() {
        let path = PathBuf::from("test_roundtrip_pgon_2d_mixed.med");
        // PGON (pentagon) + TRI3 + SEG2 + VERTEX in a 2D space.
        let coords = Array2::from_shape_vec(
            (6, 2),
            vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5, 0.5, 1.5],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());
        mesh.add_regular_block(ElementType::TRI3, arr2(&[[0, 1, 4]]).to_shared(), None);
        mesh.add_regular_block(ElementType::SEG2, arr2(&[[0, 1]]).to_shared(), None);
        mesh.add_regular_block(ElementType::VERTEX, arr2(&[[5]]).to_shared(), None);
        mesh.add_poly_block(
            ElementType::PGON,
            arr1(&[0, 1, 2, 3, 4]).to_shared(),
            arr1(&[5]).to_shared(),
            None,
        );

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_seg2_1d() {
        let path = PathBuf::from("test_roundtrip_seg2_1d.med");
        let mesh = me::make_mesh_3d_seg2();
        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_vertex_only() {
        let path = PathBuf::from("test_roundtrip_vertex_only.med");
        let coords = Array2::from_shape_vec(
            (4, 3),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());
        mesh.add_regular_block(
            ElementType::VERTEX,
            arr2(&[[0], [1], [2], [3]]).to_shared(),
            None,
        );
        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_fields_all_types() {
        // A scalar field covering every regular block type (each dimension) and
        // a vector field on D2 must round-trip.
        let path = PathBuf::from("test_roundtrip_fields_all_types.med");
        let mut mesh = make_mixed_3d_mesh();

        let mut scalar_map = BTreeMap::new();
        for et in [ElementType::HEX8, ElementType::TET4] {
            let n = mesh.block(et).unwrap().len();
            scalar_map.insert(
                et,
                Array1::from_vec((0..n).map(|i| i as f64 + 0.5).collect())
                    .into_dyn()
                    .into_shared(),
            );
        }
        mesh.update_field("pressure", crate::mesh::FieldArcD::new(scalar_map));

        let mut vec_map = BTreeMap::new();
        for et in [ElementType::QUAD4, ElementType::TRI3] {
            let n = mesh.block(et).unwrap().len();
            let mut data = Array2::zeros((n, 2));
            for i in 0..n {
                data[[i, 0]] = i as f64;
                data[[i, 1]] = i as f64 * 2.0;
            }
            vec_map.insert(et, data.into_dyn().into_shared());
        }
        mesh.update_field("velocity", crate::mesh::FieldArcD::new(vec_map));

        // D1 field on SEG2 and D0 field on VERTEX (PO1) blocks.
        let n_seg = mesh.block(ElementType::SEG2).unwrap().len();
        mesh.update_field(
            "seg_stress",
            crate::mesh::FieldArcD::new(BTreeMap::from([(
                ElementType::SEG2,
                Array1::from_vec((0..n_seg).map(|i| i as f64 + 7.0).collect())
                    .into_dyn()
                    .into_shared(),
            )])),
        );
        let n_vert = mesh.block(ElementType::VERTEX).unwrap().len();
        mesh.update_field(
            "vertex_temp",
            crate::mesh::FieldArcD::new(BTreeMap::from([(
                ElementType::VERTEX,
                Array1::from_vec((0..n_vert).map(|i| i as f64 + 1.0).collect())
                    .into_dyn()
                    .into_shared(),
            )])),
        );

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        for (name, dim) in [
            ("pressure", 3usize),
            ("velocity", 2),
            ("seg_stress", 1),
            ("vertex_temp", 0),
        ] {
            let f1 = mesh.field(name, Some(mf_dim(dim))).unwrap();
            let f2 = mesh2.field(name, Some(mf_dim(dim))).unwrap();
            assert_eq!(
                f1.0.keys().collect::<Vec<_>>(),
                f2.0.keys().collect::<Vec<_>>(),
                "field {name}"
            );
            for (et, v1) in &f1.0 {
                let v2 = f2.0.get(et).unwrap();
                assert_eq!(v1, v2, "field {name} differs for {et:?}");
            }
        }
    }

    #[test]
    fn test_roundtrip_field_on_vertex_block() {
        // A vector field carried by a VERTEX (PO1) element block must round-trip:
        // written as MAI.PO1 and read back onto the VERTEX block, preserving the
        // (n, n_components) column-major ordering.
        let path = PathBuf::from("test_roundtrip_field_vertex.med");
        let coords = Array2::from_shape_vec(
            (4, 3),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());
        mesh.add_regular_block(
            ElementType::VERTEX,
            arr2(&[[0], [1], [2], [3]]).to_shared(),
            None,
        );

        let n = mesh.block(ElementType::VERTEX).unwrap().len();
        let mut data = Array2::zeros((n, 2));
        for i in 0..n {
            data[[i, 0]] = i as f64 * 3.0;
            data[[i, 1]] = i as f64 * 5.0;
        }
        mesh.update_field(
            "my_vertex_field",
            crate::mesh::FieldArcD::new(BTreeMap::from([(
                ElementType::VERTEX,
                data.into_dyn().into_shared(),
            )])),
        );

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let v1 = mesh
            .block(ElementType::VERTEX)
            .unwrap()
            .fields
            .get("my_vertex_field")
            .unwrap();
        let v2 = mesh2
            .block(ElementType::VERTEX)
            .unwrap()
            .fields
            .get("my_vertex_field")
            .unwrap();
        assert_eq!(v1, v2, "vertex-block field round-trip");
    }

    fn mf_dim(d: usize) -> crate::mesh::Dimension {
        match d {
            0 => crate::mesh::Dimension::D0,
            1 => crate::mesh::Dimension::D1,
            2 => crate::mesh::Dimension::D2,
            _ => crate::mesh::Dimension::D3,
        }
    }

    #[test]
    fn test_roundtrip_field_on_phed_block() {
        let path = PathBuf::from("test_roundtrip_field_phed.med");
        let coords = Array2::from_shape_vec(
            (8, 3),
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
                0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
            ],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());
        let conn: Vec<usize> = vec![
            0,
            1,
            2,
            3,
            usize::MAX,
            4,
            7,
            6,
            5,
            usize::MAX,
            0,
            4,
            5,
            1,
            usize::MAX,
            2,
            6,
            7,
            3,
            usize::MAX,
            0,
            3,
            7,
            4,
            usize::MAX,
            1,
            5,
            6,
            2,
            usize::MAX,
        ];
        mesh.add_element(ElementType::PHED, &conn, None);
        mesh.update_field(
            "pressure",
            crate::mesh::FieldArcD::new(BTreeMap::from([(
                ElementType::PHED,
                Array1::from_vec(vec![1.5]).into_dyn().into_shared(),
            )])),
        );

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let v1 = mesh
            .block(ElementType::PHED)
            .unwrap()
            .fields
            .get("pressure")
            .unwrap();
        let v2 = mesh2
            .block(ElementType::PHED)
            .unwrap()
            .fields
            .get("pressure")
            .unwrap();
        assert_eq!(v1, v2, "PHED-block field round-trip");
    }

    #[test]
    fn test_roundtrip_pgon_in_3d_space() {
        // A 2D polygon used as the top-level element of a mesh embedded in a 3D
        // space (all coordinates live in the z=0 plane).
        let path = PathBuf::from("test_roundtrip_pgon_3d.med");
        let coords = Array2::from_shape_vec(
            (5, 3),
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.5, 0.0,
            ],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());
        mesh.add_poly_block(
            ElementType::PGON,
            arr1(&[0, 1, 2, 3, 4]).to_shared(),
            arr1(&[5]).to_shared(),
            None,
        );

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_roundtrip_pgon_and_phed() {
        // A volume of PHED with a 2D PGON surface in the same 3D space.
        let path = PathBuf::from("test_roundtrip_pgon_phed.med");
        let coords = Array2::from_shape_vec(
            (8, 3),
            vec![
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
                0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
            ],
        )
        .unwrap();
        let mut mesh = UMesh::new(coords.into());

        // Hexahedron as a polyhedron block.
        let phed_conn: Vec<usize> = vec![
            0,
            1,
            2,
            3,
            usize::MAX,
            4,
            7,
            6,
            5,
            usize::MAX,
            0,
            4,
            5,
            1,
            usize::MAX,
            2,
            6,
            7,
            3,
            usize::MAX,
            0,
            3,
            7,
            4,
            usize::MAX,
            1,
            5,
            6,
            2,
            usize::MAX,
        ];
        mesh.add_element(ElementType::PHED, &phed_conn, None);

        // Bottom face as a polygon.
        mesh.add_element(ElementType::PGON, &[0, 1, 2, 3], None);

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }

    #[test]
    fn test_med_single_step_field_classification() {
        assert!(!med_field_is_series(&[]));
        assert!(!med_field_is_series(&[(0, 0)]));
        assert!(med_field_is_series(&[(0, 1)]));
        assert!(!med_field_is_series(&[(1, 0)]));
        assert!(!med_field_is_series(&[(1, 1)]));
        assert!(med_field_is_series(&[(0, 2)]));
        assert!(med_field_is_series(&[(1, 2)]));
        assert!(med_field_is_series(&[(0, -1)]));
        assert!(med_field_is_series(&[(2, 0)]));
        assert!(med_field_is_series(&[(0, 0), (1, 1)]));
    }

    #[test]
    fn test_roundtrip_real_phed_data() {
        // Round-trip through the real (Salome/medcoupling) polyhedron file:
        // read the external file, write it back with mefikit, read again. The
        // two mefikit reads must be identical.
        let src = PathBuf::from("../../tests/data/mesh_27.med");
        if !src.exists() {
            return;
        }
        let path = PathBuf::from("test_roundtrip_real_phed_data.med");
        let mesh = read(&src).unwrap();
        let ph = mesh
            .block(ElementType::PHED)
            .expect("mesh_27 must contain a PHED block");
        assert!(ph.len() > 0);

        write(&path, &mesh.view()).unwrap();
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_mesh_eq(&mesh, &mesh2);
    }
}

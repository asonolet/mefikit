//! The cxx bridge: the complete C++ API surface.
//!
//! The bridge declares meshes (`UMesh`), transfer operators, and mesh-file
//! containers/selections. Method bodies live in `crate::mesh`, `crate::med`
//! and `crate::transfer`. This layer is a thin adapter; domain validation,
//! invariants, fallback rules, and algorithms belong in the `mefikit` crate.

use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};

use ndarray as nd;

use mefikit::prelude as mf;

pub use crate::mesh::{nodes_per_element, set_field};
pub use crate::transfer::transfer_field;

/// An error crossing the C++ boundary as a `rust::Error`.
#[derive(Debug)]
pub enum Error {
    /// A mefikit I/O failure.
    Io(mf::MefikitIOError),
    /// Invalid input or a precondition of the requested operation.
    InvalidArgument(String),
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::InvalidArgument(message) => f.write_str(message),
        }
    }
}

impl From<mf::MefikitIOError> for Error {
    fn from(error: mf::MefikitIOError) -> Self {
        Self::Io(error)
    }
}

impl std::error::Error for Error {}

impl From<nd::ShapeError> for Error {
    fn from(error: nd::ShapeError) -> Self {
        Self::InvalidArgument(error.to_string())
    }
}

/// An owned mefikit mesh, opaque to C++.
pub struct UMesh {
    pub(crate) mesh: mf::UMesh,
}

/// A transfer operator prepared once and applied many times.
pub struct TransferOperator {
    pub(crate) operator: mf::TransferOperator,
    pub(crate) src_dim: mf::Dimension,
    pub(crate) n_src: usize,
    pub(crate) src_shape: MeshShape,
    pub(crate) tgt_shape: MeshShape,
}

/// A whole-file selection builder, opaque to C++.
pub struct FileSelection {
    /// `true` means "load everything", which core represents as `None`.
    pub(crate) all: bool,
    pub(crate) selection: mf::FileSelection,
}

/// A per-mesh selection builder, opaque to C++.
pub struct MeshSelection {
    /// `true` means "load every field", which core represents as `None`.
    pub(crate) all: bool,
    pub(crate) selection: mf::MeshSelection,
}

/// A multi-mesh file container, opaque to C++.
pub struct MeshFile {
    pub(crate) meshes: BTreeMap<String, UMesh>,
}

/// Format-specific read options, opaque to C++.
pub struct ReadOptions {
    pub(crate) inner: mf::ReadOptions,
}

/// Format-specific write options, opaque to C++.
pub struct WriteOptions {
    pub(crate) inner: mf::WriteOptions,
}

/// Metadata-only view of a mesh file, opaque to C++.
pub struct FileStructure {
    pub(crate) structure: mf::FileStructure,
}

/// Node and block counts used to reject a mesh that changed after preparation.
pub(crate) struct MeshShape {
    n_nodes: usize,
    blocks: Vec<(mf::ElementType, usize)>,
}

impl MeshShape {
    pub(crate) fn of(mesh: &UMesh) -> Self {
        Self {
            n_nodes: mesh.mesh.coords().nrows(),
            blocks: mesh
                .mesh
                .element_types()
                .map(|element_type| {
                    let n = mesh
                        .mesh
                        .block(*element_type)
                        .map_or(0, |block| block.len());
                    (*element_type, n)
                })
                .collect(),
        }
    }

    pub(crate) fn matches(&self, mesh: &UMesh) -> bool {
        self.n_nodes == mesh.mesh.coords().nrows()
            && self
                .blocks
                .iter()
                .copied()
                .eq(mesh.mesh.element_types().map(|element_type| {
                    (
                        *element_type,
                        mesh.mesh
                            .block(*element_type)
                            .map_or(0, |block| block.len()),
                    )
                }))
    }
}

#[cxx::bridge(namespace = "mefikit")]
pub mod bridge {
    /// Element kinds understood by mefikit.
    enum ElementType {
        VERTEX,
        SEG2,
        SEG3,
        SEG4,
        PLINE,
        TRI3,
        TRI6,
        TRI7,
        QUAD4,
        QUAD8,
        QUAD9,
        PGON,
        QPOLY,
        TET4,
        TET10,
        HEX8,
        HEX21,
        WEDGE6,
        WEDGE15,
        PHED,
    }

    /// Topological dimension of an element or field.
    enum Dimension {
        D0,
        D1,
        D2,
        D3,
    }

    /// A field dimension, which may be unknown for unsupported supports.
    enum OptionalDimension {
        Unknown,
        D0,
        D1,
        D2,
        D3,
    }

    /// How a mesh file is opened for writing.
    enum WriteMode {
        Create,
        Overwrite,
        Update,
    }

    /// CGNS grid location used for a boundary condition conversion.
    enum CgnsBcLocation {
        FaceCenter,
        Vertex,
    }

    /// Kind of a CGNS group conversion.
    enum CgnsGroupTargetKind {
        Skip,
        BoundaryCondition,
        SubRegion,
        Field,
        Family,
    }

    /// Kind of a VTKHDF group conversion.
    enum VtkhdfGroupTargetKind {
        Skip,
        CellMask,
    }

    /// Policy for missing steps in a VTKHDF time series.
    enum MissingStepKind {
        Auto,
        Nan,
        Previous,
        Constant,
        DropField,
    }

    /// How a field behaves under the transfer.
    enum FieldNature {
        Intensive,
        Extensive,
    }

    /// Weighting kernel used by the moving least-squares transfer.
    ///
    /// `exponent` is only used by `InverseDistance` and `CompactSupport`.
    enum DistanceWeighting {
        Constant,
        InverseDistance,
        CompactSupport,
        Gaussian,
    }

    /// Where the piecewise-constant method samples a target cell.
    ///
    /// Only `Centroid` is implemented by the current mefikit core.
    enum PointLocation {
        Centroid,
        Barycenter,
        StrictInterior,
    }

    /// Discriminant of [`TransferMethod`].
    enum TransferMethodKind {
        ConstantPiecewise,
        ConservativeP0,
        InverseDistance,
        MovingLeastSquares,
    }

    /// Whether a transfer side is supported by cells or by nodes.
    #[derive(Debug)]
    enum SupportKind {
        Cell,
        Node,
    }

    /// One side's support for a transfer.
    #[derive(Clone, Copy, Debug)]
    struct Support {
        kind: SupportKind,
        dimension: Dimension,
    }

    /// Description of a transfer method.
    ///
    /// Prefer the factories in `<mefikit/mefikit.hpp>` so the fields a variant
    /// does not use stay zeroed.
    #[derive(Clone, Copy, Debug)]
    struct TransferMethod {
        kind: TransferMethodKind,
        point_location: PointLocation,
        k: usize,
        exponent: f64,
        weighting: DistanceWeighting,
    }

    /// Shape of one element-type block of a field.
    #[derive(Clone, Copy, Debug)]
    struct FieldInfo {
        n_elements: usize,
        n_components: usize,
    }

    /// One source element block, in the order used by the transfer matrix.
    #[derive(Clone, Copy, Debug)]
    struct SourceBlockInfo {
        element_type: ElementType,
        offset: usize,
        count: usize,
    }

    /// One target element block of a transfer matrix.
    #[derive(Clone, Copy, Debug)]
    struct TargetBlockInfo {
        element_type: ElementType,
        count: usize,
    }

    /// One step of a time-series field.
    #[derive(Clone, Debug)]
    struct TimeStepInfo {
        step: u64,
        time: f64,
        substep: u64,
        has_substep: bool,
        name: String,
    }

    /// A time-series base name and the dimension it resolves to.
    #[derive(Clone, Debug)]
    struct TimeSeriesInfo {
        base: String,
        dimension: Dimension,
    }

    /// Cell count for one canonical mefikit element type name.
    #[derive(Clone, Debug)]
    struct ElementTypeCount {
        name: String,
        count: usize,
    }

    /// Metadata for one mesh in a mesh file.
    #[derive(Clone, Debug)]
    struct MeshInfo {
        name: String,
        space_dimension: usize,
        num_nodes: usize,
        num_cells: usize,
        element_types: Vec<ElementTypeCount>,
        unsupported_element_types: Vec<String>,
        groups: Vec<String>,
    }

    /// One time sample in a field's time series.
    #[derive(Clone, Debug)]
    struct StepInfo {
        index: usize,
        time: f64,
        substep: u64,
        has_substep: bool,
    }

    /// Metadata for one field in a mesh file.
    #[derive(Clone, Debug)]
    struct FileFieldInfo {
        name: String,
        mesh_name: String,
        support: SupportKind,
        dimension: OptionalDimension,
        components: usize,
        is_series: bool,
        steps: Vec<StepInfo>,
    }

    extern "Rust" {
        /// An unstructured mesh. Construct it with `from_coords`, then add
        /// regular or poly element blocks.
        type UMesh;

        /// A prepared transfer operator. Build it with `prepare`, then apply it
        /// to any number of source fields.
        type TransferOperator;

        /// A builder for partial whole-file reads.
        type FileSelection;

        /// A builder for partial single-mesh reads.
        type MeshSelection;

        /// A multi-mesh file container.
        type MeshFile;

        /// Format-specific read options.
        type ReadOptions;

        /// Format-specific write options.
        type WriteOptions;

        /// Metadata-only view of a mesh file.
        type FileStructure;

        /// Number of nodes per element for a regular element type; 0 for poly
        /// types such as `PGON`, `QPOLY`, `PLINE` and `PHED`.
        fn nodes_per_element(element_type: ElementType) -> usize;

        /// Selects every mesh, field and step.
        #[Self = "FileSelection"]
        fn all() -> Box<FileSelection>;

        /// Selects nothing; meshes and fields must be added explicitly.
        #[Self = "FileSelection"]
        fn none() -> Box<FileSelection>;

        /// Clears the selection.
        fn clear(self: &mut FileSelection);

        /// Selects every mesh, field and step.
        fn select_all(self: &mut FileSelection);

        /// Selects a mesh with all its fields and steps.
        fn add_mesh_all(self: &mut FileSelection, mesh: &str);

        /// Selects mesh geometry and groups without fields.
        fn add_mesh_geometry(self: &mut FileSelection, mesh: &str);

        /// Selects one field with all its steps.
        fn add_field_all(self: &mut FileSelection, mesh: &str, field: &str);

        /// Selects one field step; negative indices count from the end.
        fn add_field_step(self: &mut FileSelection, mesh: &str, field: &str, index: i64);

        /// Selects several field steps; negative indices count from the end.
        fn add_field_steps(
            self: &mut FileSelection,
            mesh: &str,
            field: &str,
            indices: &CxxVector<i64>,
        );

        /// Selects every field and step of one mesh.
        #[Self = "MeshSelection"]
        fn all() -> Box<MeshSelection>;

        /// Selects only mesh geometry and groups.
        #[Self = "MeshSelection"]
        fn none() -> Box<MeshSelection>;

        /// Clears the per-mesh selection.
        fn clear(self: &mut MeshSelection);

        /// Selects every field and step of the mesh.
        fn select_all(self: &mut MeshSelection);

        /// Selects one field with all its steps.
        fn add_field_all(self: &mut MeshSelection, field: &str);

        /// Selects one field step; negative indices count from the end.
        fn add_field_step(self: &mut MeshSelection, field: &str, index: i64);

        /// Selects several field steps; negative indices count from the end.
        fn add_field_steps(self: &mut MeshSelection, field: &str, indices: &CxxVector<i64>);

        /// Reads every selected mesh from a mesh file.
        #[Self = "MeshFile"]
        fn read(path: &str, selection: &FileSelection) -> Result<Box<MeshFile>>;

        /// Reads every selected mesh with format-specific options.
        #[Self = "MeshFile"]
        fn read_with_options(
            path: &str,
            selection: &FileSelection,
            options: &ReadOptions,
        ) -> Result<Box<MeshFile>>;

        /// Creates CGNS read options.
        #[Self = "ReadOptions"]
        fn cgns_read(
            bc_to_groups: bool,
            subregions_to_groups: bool,
            families_to_groups: bool,
        ) -> Box<ReadOptions>;

        /// Creates VTKHDF read options.
        #[Self = "ReadOptions"]
        fn vtkhdf_read() -> Box<ReadOptions>;

        /// Adds one CellData mask field to convert for VTKHDF reads.
        fn add_cell_mask_field(self: &mut ReadOptions, field: &str) -> Result<()>;

        /// Sets the CellData mask prefix to convert for VTKHDF reads.
        fn set_cell_mask_prefix(self: &mut ReadOptions, prefix: &str) -> Result<()>;

        /// Creates CGNS write options.
        #[Self = "WriteOptions"]
        fn cgns_write(write_manifest: bool) -> Box<WriteOptions>;

        /// Creates VTKHDF write options.
        #[Self = "WriteOptions"]
        fn vtkhdf_write(write_manifest: bool) -> Box<WriteOptions>;

        /// Uses the automatic union timeline policy.
        fn set_timeline_auto(self: &mut WriteOptions) -> Result<()>;

        /// Requires all time-series fields to share one step list.
        fn set_timeline_common(self: &mut WriteOptions) -> Result<()>;

        /// Uses the steps of one field as the file timeline.
        fn set_timeline_from_field(self: &mut WriteOptions, field: &str) -> Result<()>;

        /// Uses an explicit timeline; substeps use `-1` for absent.
        fn set_timeline_explicit(
            self: &mut WriteOptions,
            steps: &CxxVector<u64>,
            times: &CxxVector<f64>,
            substeps: &CxxVector<i64>,
        ) -> Result<()>;

        /// Sets the default CGNS group conversion.
        fn set_default_cgns_group(
            self: &mut WriteOptions,
            kind: CgnsGroupTargetKind,
            bc_type: &str,
            location: CgnsBcLocation,
            family: &str,
            field_name: &str,
        ) -> Result<()>;

        /// Sets one named CGNS group conversion.
        fn set_cgns_group(
            self: &mut WriteOptions,
            name: &str,
            kind: CgnsGroupTargetKind,
            bc_type: &str,
            location: CgnsBcLocation,
            family: &str,
            field_name: &str,
        ) -> Result<()>;

        /// Sets the default VTKHDF group conversion.
        fn set_default_vtkhdf_group(
            self: &mut WriteOptions,
            kind: VtkhdfGroupTargetKind,
            field_name: &str,
        ) -> Result<()>;

        /// Sets one named VTKHDF group conversion.
        fn set_vtkhdf_group(
            self: &mut WriteOptions,
            name: &str,
            kind: VtkhdfGroupTargetKind,
            field_name: &str,
        ) -> Result<()>;

        /// Sets the VTKHDF missing-step fill policy.
        fn set_missing_steps(
            self: &mut WriteOptions,
            kind: MissingStepKind,
            value: f64,
        ) -> Result<()>;

        /// Creates an empty file container.
        #[Self = "MeshFile"]
        fn empty() -> Box<MeshFile>;

        /// Writes this container.
        fn write(self: &MeshFile, path: &str, mode: WriteMode) -> Result<()>;

        /// Writes this container with format options, returning write warnings.
        fn write_with_options(
            self: &MeshFile,
            path: &str,
            mode: WriteMode,
            options: &WriteOptions,
        ) -> Result<Vec<String>>;

        /// Mesh names, sorted.
        fn keys(self: &MeshFile) -> Vec<String>;

        /// Number of meshes.
        fn len(self: &MeshFile) -> usize;

        /// Whether a mesh with this name is present.
        fn contains(self: &MeshFile, name: &str) -> bool;

        /// Whether the container is empty.
        fn is_empty(self: &MeshFile) -> bool;

        /// Borrows a named mesh. The returned reference is invalidated by any
        /// mutation of the container.
        unsafe fn mesh<'a>(self: &'a MeshFile, name: &str) -> Result<&'a UMesh>;

        /// Mutably borrows a named mesh. The returned reference is invalidated
        /// by any other mutation of the container.
        unsafe fn mesh_mut<'a>(self: &'a mut MeshFile, name: &str) -> Result<&'a mut UMesh>;

        /// Inserts or replaces a mesh by cloning it.
        fn insert(self: &mut MeshFile, name: &str, mesh: &UMesh);

        /// Removes a named mesh.
        fn remove(self: &mut MeshFile, name: &str) -> Result<()>;

        /// Number of meshes.
        fn len(self: &FileStructure) -> usize;

        /// Whether the file has no mesh.
        fn is_empty(self: &FileStructure) -> bool;

        /// Mesh names, sorted.
        fn mesh_names(self: &FileStructure) -> Vec<String>;

        /// Field names, sorted.
        fn field_names(self: &FileStructure) -> Vec<String>;

        /// Metadata for every mesh, in name order.
        fn meshes(self: &FileStructure) -> Vec<MeshInfo>;

        /// Metadata for every field, in name order.
        fn fields(self: &FileStructure) -> Vec<FileFieldInfo>;

        /// Metadata for one named mesh.
        fn mesh(self: &FileStructure, name: &str) -> Result<MeshInfo>;

        /// Metadata for one named field.
        fn field(self: &FileStructure, name: &str) -> Result<FileFieldInfo>;

        /// Reads one named mesh with a per-mesh selection.
        #[Self = "MeshFile"]
        fn read_mesh(path: &str, mesh_name: &str, selection: &MeshSelection) -> Result<Box<UMesh>>;

        /// Reads one named mesh with format-specific options.
        #[Self = "MeshFile"]
        fn read_mesh_with_options(
            path: &str,
            mesh_name: &str,
            selection: &MeshSelection,
            options: &ReadOptions,
        ) -> Result<Box<UMesh>>;

        /// Writes one named mesh to a mesh file.
        #[Self = "MeshFile"]
        fn write_mesh(path: &str, mesh_name: &str, mode: WriteMode, mesh: &UMesh) -> Result<()>;

        /// Writes one named mesh with format options, returning write warnings.
        #[Self = "MeshFile"]
        fn write_mesh_with_options(
            path: &str,
            mesh_name: &str,
            mode: WriteMode,
            mesh: &UMesh,
            options: &WriteOptions,
        ) -> Result<Vec<String>>;

        /// Reads file metadata without loading mesh or field arrays.
        #[Self = "MeshFile"]
        fn inspect(path: &str) -> Result<Box<FileStructure>>;

        /// Reads file metadata with format-specific options.
        #[Self = "MeshFile"]
        fn inspect_with_options(path: &str, options: &ReadOptions) -> Result<Box<FileStructure>>;

        /// Creates an empty mesh from a row-major `(n_nodes, space_dim)` array.
        #[Self = "UMesh"]
        fn from_coords(
            coords: &CxxVector<f64>,
            n_nodes: usize,
            space_dim: usize,
        ) -> Result<Box<UMesh>>;

        /// Adds a fixed-node-count element block. `conn` is row-major
        /// `(n_elements, num_nodes(element_type))`.
        fn add_regular_block(
            self: &mut UMesh,
            element_type: ElementType,
            conn: &CxxVector<usize>,
            n_elements: usize,
        ) -> Result<()>;

        /// Adds a variable-node-count (`PGON`, `PHED`, `PLINE`) block.
        ///
        /// `conn` is the flat node list and `offsets` holds one cumulative end
        /// index per element, so `offsets.size()` is the element count.
        fn add_poly_block(
            self: &mut UMesh,
            element_type: ElementType,
            conn: &CxxVector<usize>,
            offsets: &CxxVector<usize>,
        ) -> Result<()>;

        /// Sets field `name` over every element type of one dimension.
        ///
        /// `element_types` holds one element type per block, as cxx's raw
        /// discriminants, and `values` holds the blocks back to back in that
        /// order. C++ callers should use the `mefikit::set_field` wrapper in the
        /// umbrella header.
        fn set_field(
            mesh: &mut UMesh,
            name: &str,
            element_types: &CxxVector<u8>,
            n_components: usize,
            values: &CxxVector<f64>,
        ) -> Result<()>;

        /// Sets a field on a mesh with a single block at its dimension.
        fn set_field_uniform(
            self: &mut UMesh,
            name: &str,
            element_type: ElementType,
            n_components: usize,
            values: &CxxVector<f64>,
        ) -> Result<()>;

        /// Checks the mesh is internally consistent.
        fn validate_structure(self: &UMesh) -> Result<()>;

        /// Reads a mesh; the format follows the file extension.
        #[Self = "UMesh"]
        fn read(path: &str) -> Result<Box<UMesh>>;

        /// Writes the mesh; the format follows the file extension.
        fn write(self: &UMesh, path: &str) -> Result<()>;

        /// Returns a new mesh with every element wound to the canonical convention.
        ///
        /// The source mesh is unchanged. Element blocks, fields, groups and node fields are
        /// preserved; only the connectivity arrays are rebuilt.
        fn reorient(self: &UMesh) -> Box<UMesh>;

        /// Zero-copy view of field `name` on one element type, row-major
        /// `(num_elements_of_type(element_type), n_components)`.
        ///
        /// The slice is invalidated by any mutable operation on the mesh.
        unsafe fn field_values<'a>(
            self: &'a UMesh,
            name: &str,
            element_type: ElementType,
        ) -> Result<&'a [f64]>;

        /// Node ids referenced by the mesh elements, sorted ascending.
        fn used_nodes(self: &UMesh) -> Vec<usize>;

        /// Node ids of the current node support, or an empty vector when none exists.
        fn node_block_ids(self: &UMesh) -> Vec<usize>;

        /// Names of the node fields, sorted.
        fn node_field_names(self: &UMesh) -> Vec<String>;

        /// Shape of node field `name`, where `n_elements` is the support size.
        fn node_field_info(self: &UMesh, name: &str) -> Result<FieldInfo>;

        /// Sets a node field from `n_support * n_components` row-major values.
        fn set_node_field(
            self: &mut UMesh,
            name: &str,
            n_components: usize,
            values: &CxxVector<f64>,
        ) -> Result<()>;

        /// Copies the row-major values of node field `name`.
        fn node_field_values(self: &UMesh, name: &str) -> Result<Vec<f64>>;

        /// Removes node field `name`, returning its row-major values.
        fn remove_node_field(self: &mut UMesh, name: &str) -> Result<Vec<f64>>;

        /// Returns the row-major values of node field `name` at one node.
        fn node_field_at(self: &UMesh, name: &str, node: usize) -> Result<Vec<f64>>;

        /// Number of nodes in the mesh.
        fn num_nodes(self: &UMesh) -> usize;

        /// Coordinate dimension (1, 2 or 3).
        fn space_dimension(self: &UMesh) -> usize;

        /// Element types present, in ascending order.
        fn element_types(self: &UMesh) -> Vec<ElementType>;

        /// Number of cells carried by one element type, or 0 if the block is absent.
        fn num_elements_of_type(self: &UMesh, element_type: ElementType) -> usize;

        /// Total number of cells over all element types.
        fn num_elements(self: &UMesh) -> usize;

        /// Whether the mesh has no element block.
        fn is_empty(self: &UMesh) -> bool;

        /// Highest topological dimension, or `D0` for an empty mesh.
        fn topological_dimension(self: &UMesh) -> Dimension;

        /// Zero-copy view of the row-major `(n_nodes, space_dim)` coordinates.
        ///
        /// The slice points into the mesh and is invalidated by any mutable
        /// operation on it. cxx generates this as a `const` method and cannot
        /// enforce that, so honouring it is the caller's responsibility.
        unsafe fn coords(self: &UMesh) -> &[f64];

        /// Zero-copy view of a regular block, row-major
        /// `(n_elements, num_nodes(element_type))`.
        unsafe fn regular_connectivity(self: &UMesh, element_type: ElementType)
        -> Result<&[usize]>;

        /// Zero-copy view of the flat node list of a poly block.
        unsafe fn poly_connectivity_data(
            self: &UMesh,
            element_type: ElementType,
        ) -> Result<&[usize]>;

        /// Zero-copy view of the cumulative end offsets of a poly block.
        unsafe fn poly_connectivity_offsets(
            self: &UMesh,
            element_type: ElementType,
        ) -> Result<&[usize]>;

        /// All group names in the mesh, sorted.
        fn group_names(self: &UMesh) -> Vec<String>;

        /// Local element indices of `name` on `element_type`; empty if absent.
        fn group_ids(self: &UMesh, name: &str, element_type: ElementType) -> Vec<usize>;

        /// Adds elements to a group, creating it if needed.
        fn add_group(
            self: &mut UMesh,
            name: &str,
            element_type: ElementType,
            ids: &CxxVector<usize>,
        ) -> Result<()>;

        /// Removes elements from a group.
        fn remove_group(
            self: &mut UMesh,
            name: &str,
            element_type: ElementType,
            ids: &CxxVector<usize>,
        ) -> Result<()>;

        /// Deletes a group entirely.
        fn delete_group(self: &mut UMesh, name: &str);

        /// Groups of one element.
        fn element_groups(
            self: &UMesh,
            element_type: ElementType,
            index: usize,
        ) -> Result<Vec<String>>;

        /// Names of every field carried by the mesh.
        fn field_names(self: &UMesh) -> Vec<String>;

        /// Shape of field `name` on `element_type`.
        fn field_info(self: &UMesh, name: &str, element_type: ElementType) -> Result<FieldInfo>;

        /// Time-series base names and the dimension each resolves to.
        fn time_series_bases(self: &UMesh) -> Vec<TimeSeriesInfo>;

        /// Steps of a time series, sorted by step number; empty if absent.
        fn time_steps(self: &UMesh, base: &str) -> Vec<TimeStepInfo>;

        /// Next free step number of a time series on one dimension.
        fn next_step(self: &UMesh, base: &str, dimension: Dimension) -> Result<u64>;

        /// Prepares the transfer described by `method`.
        #[Self = "TransferOperator"]
        fn prepare(
            src: &UMesh,
            tgt: &UMesh,
            method: &TransferMethod,
        ) -> Result<Box<TransferOperator>>;

        /// Precomputes a transfer with explicit source/target support.
        #[Self = "TransferOperator"]
        fn prepare_with_support(
            src: &UMesh,
            tgt: &UMesh,
            method: &TransferMethod,
            src_support: Support,
            tgt_support: Support,
        ) -> Result<Box<TransferOperator>>;

        /// Prepares and applies a transfer in one call.
        fn transfer_field(
            src: &UMesh,
            field_name: &str,
            tgt: &mut UMesh,
            tgt_field_name: &str,
            method: &TransferMethod,
            default_value: f64,
            nature: FieldNature,
        ) -> Result<()>;

        /// Transfers `field_name` from `src` onto `tgt` under `tgt_field_name`.
        ///
        /// Target cells not covered by the source keep `default_value`.
        ///
        /// This is the raw bridge entry point: it must only be called with two
        /// distinct meshes. C++ callers should use `mefikit::apply_update` from
        /// the umbrella header, which enforces that precondition.
        fn apply_update_unchecked(
            self: &TransferOperator,
            src: &UMesh,
            field_name: &str,
            tgt: &mut UMesh,
            tgt_field_name: &str,
            default_value: f64,
            nature: FieldNature,
        ) -> Result<()>;

        /// Source blocks in the flat order used by the matrix.
        fn source_blocks(self: &TransferOperator) -> Vec<SourceBlockInfo>;

        /// Target blocks in matrix order.
        fn target_blocks(self: &TransferOperator) -> Vec<TargetBlockInfo>;

        /// Topological dimension of the source cells.
        fn source_dimension(self: &TransferOperator) -> Dimension;

        /// Topological dimension of the target cells.
        fn target_dimension(self: &TransferOperator) -> Dimension;

        /// Target measure for each cell of one target element type.
        unsafe fn target_measure(
            self: &TransferOperator,
            element_type: ElementType,
        ) -> Result<&[f64]>;

        /// CSR row offsets for one target element type.
        unsafe fn row_offsets(
            self: &TransferOperator,
            element_type: ElementType,
        ) -> Result<&[usize]>;

        /// Flat source indices for one target element type.
        unsafe fn source_indices(
            self: &TransferOperator,
            element_type: ElementType,
        ) -> Result<&[usize]>;

        /// Raw matrix weights for one target element type.
        unsafe fn weights(self: &TransferOperator, element_type: ElementType) -> Result<&[f64]>;

        /// Raw weights divided by each row's target measure.
        fn normalized_weights(
            self: &TransferOperator,
            element_type: ElementType,
        ) -> Result<Vec<f64>>;
    }
}

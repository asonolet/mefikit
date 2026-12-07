//! Core mesh data structures for unstructured mesh manipulation.
//!
//! This module provides the fundamental types for representing unstructured meshes,
//! including connectivity, element blocks, fields, and the main `UMesh` type.
//!
//! The mesh core must not depend on `crate::tools`: field-expression evaluation,
//! transfers, measurements, selection, and other algorithms belong in the tools
//! layer as extension traits or free functions over the mesh types.

mod connectivity;
mod dimension;
mod element;
mod element_block;
mod element_ids;
mod element_ids_set;
mod fields;
mod indirect_index;
mod umesh;

pub use connectivity::{Connectivity, ConnectivityView};
pub use dimension::Dimension;
pub use element::{Element, ElementId, ElementLike, ElementMut, ElementType, Regularity};
pub use element_block::{ArcGroups, ElementBlock, ElementBlockView, IntoElementBlockEntry};
pub use element_ids::ElementIds;
pub use element_ids_set::ElementIdsSet;
pub use fields::{
    FieldArc, FieldArcD, FieldBase, FieldCow, FieldCowD, FieldOwned, FieldOwnedD, FieldView,
    FieldViewD, NodeFieldView,
};
pub use indirect_index::{
    IndirectIndexIntoIter, IndirectIndexIter, IndirectIndexIterMut, IndirectIndexOwned,
    IndirectIndexShared, IndirectIndexView,
};
pub use umesh::{UMesh, UMeshBase, UMeshView};

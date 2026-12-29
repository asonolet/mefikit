use super::dimension::Dimension;
use super::element::{Element, ElementId, ElementMut, ElementType, Regularity};
use super::element_ids::ElementIds;
use super::indirect_index::IndirectIndexOwned;
use crate::mesh::{ElementLike, FieldBase, FieldView, NodeFieldView};

use derive_where::derive_where;
use ndarray::{self as nd};
#[cfg(feature = "rayon")]
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::connectivity::{Connectivity, ConnectivityBase};
use super::element_block::{
    ArcGroups, ElementBlock, ElementBlockBase, ElementBlockView, IntoElementBlockEntry,
};

/// An unstrustured mesh.
///
/// The most general mesh format in mefikit. Can describe any kind on mesh, with multiple elements
/// kinds and fields associated.
#[derive_where(Debug, Serialize, PartialEq)]
#[derive_where(Clone; N: nd::RawDataClone, C: nd::RawDataClone, F: nd::RawDataClone, G: nd::RawDataClone)]
#[derive_where(Deserialize; N: nd::DataOwned, C: nd::DataOwned, F: nd::DataOwned, G: nd::DataOwned)]
pub struct UMeshBase<N, C, F, G>
where
    N: nd::Data<Elem = f64>,   // Nodes (Coords) data
    C: nd::Data<Elem = usize>, // Connectivity data
    F: nd::Data<Elem = f64>,   // Fields data
    G: nd::Data<Elem = usize>, // Groups data
{
    pub(crate) coords: nd::ArrayBase<N, nd::Ix2>,
    pub(crate) element_blocks: BTreeMap<ElementType, ElementBlockBase<C, F, G>>,
    /// Optional node support carrying `ON_NODES` fields.
    ///
    /// This is a `VERTEX` block with one cell per field node. It is deliberately
    /// kept outside `element_blocks`, so it is not a geometric element and does
    /// not affect element iteration, topological dimension or MED cell output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) node_block: Option<ElementBlockBase<C, F, G>>,
}

/// An owned unstructured mesh with reference-counted data.
pub type UMesh = UMeshBase<
    nd::OwnedArcRepr<f64>,
    nd::OwnedArcRepr<usize>,
    nd::OwnedArcRepr<f64>,
    nd::OwnedArcRepr<usize>,
>;

/// A view into an unstructured mesh with borrowed data.
pub type UMeshView<'a> = UMeshBase<
    nd::ViewRepr<&'a f64>,
    nd::ViewRepr<&'a usize>,
    nd::ViewRepr<&'a f64>,
    nd::ViewRepr<&'a usize>,
>;

/// Deep-copies a borrowed block into an owned one, keeping metadata.
pub(crate) fn clone_block(block: &ElementBlockView<'_>) -> ElementBlock {
    let connectivity = match &block.connectivity {
        super::connectivity::ConnectivityView::Regular(regular) => {
            Connectivity::Regular(regular.to_shared())
        }
        super::connectivity::ConnectivityView::Poly(poly) => {
            Connectivity::new_poly(poly.data.to_shared(), poly.offsets.to_shared())
        }
    };
    let fields = block
        .fields
        .iter()
        .map(|(name, field)| (name.clone(), field.to_owned().into_shared()))
        .collect();
    ElementBlock::new_with_metadata(
        block.cell_type,
        connectivity,
        block.families().to_owned().into_shared(),
        fields,
        block.arc_groups().clone(),
    )
}

impl<N, C, F, G> UMeshBase<N, C, F, G>
where
    N: nd::Data<Elem = f64>,
    C: nd::Data<Elem = usize>,
    F: nd::Data<Elem = f64>,
    G: nd::Data<Elem = usize>,
{
    /// Returns a view of this mesh.
    pub fn view(
        &self,
    ) -> UMeshBase<
        nd::ViewRepr<&'_ f64>,
        nd::ViewRepr<&'_ usize>,
        nd::ViewRepr<&'_ f64>,
        nd::ViewRepr<&'_ usize>,
    > {
        let mut view = UMeshView::new(self.coords.view());
        for (&et, block) in self.element_blocks.iter() {
            view.element_blocks.insert(et, block.view());
        }
        view.node_block = self.node_block.as_ref().map(ElementBlockBase::view);
        view
    }

    /// Returns a view of the coordinates array.
    pub fn coords(&self) -> nd::ArrayView2<'_, f64> {
        self.coords.view()
    }

    /// Number of coordinate nodes (rows of the coordinate table).
    pub fn num_nodes(&self) -> usize {
        self.coords.nrows()
    }

    /// Low-level method to get view on the underlying connectivity array.
    ///
    /// Please consider using the elements() iterator which give the connectivity element by
    /// element with zero costs.
    pub fn regular_connectivity(
        &self,
        et: ElementType,
    ) -> Result<nd::ArrayView2<'_, usize>, String> {
        match &self
            .element_blocks
            .get(&et)
            .ok_or_else(|| "Element is not in the mesh.".to_owned())?
            .connectivity
        {
            ConnectivityBase::Regular(tab) => Ok(tab.view()),
            _ => Err(
                "This element type has poly connectivity, please use poly_connectivity(et) method."
                    .to_owned(),
            ),
        }
    }

    /// Low-level method to get view on the underlying connectivity arrays.
    ///
    /// Please consider using the elements() iterator which give the connectivity element by
    /// element with zero costs.
    pub fn poly_connectivity(
        &self,
        et: ElementType,
    ) -> Result<(nd::ArrayView1<'_, usize>, nd::ArrayView1<'_, usize>), String> {
        match &self
            .element_blocks
            .get(&et)
            .ok_or_else(|| "Element is not in the mesh.".to_owned())?
            .connectivity
        {
            ConnectivityBase::Poly (conn) => Ok((conn.data.view(), conn.offsets.view())),
            _ => Err(
                "This element type has regular connectivity, please use regular_connectivity(et) method."
                    .to_owned(),
            ),
        }
    }

    /// Returns the space dimension (coordinate dimension) of the mesh.
    pub fn space_dimension(&self) -> usize {
        self.coords.shape()[1]
    }

    /// Returns the highest topological dimension of elements in the mesh.
    pub fn topological_dimension(&self) -> Option<Dimension> {
        let max_et = self.element_blocks.keys().max()?;
        Some(max_et.dimension())
    }

    /// Returns an iterator over all elements in the mesh.
    pub fn elements(&self) -> impl Iterator<Item = Element<'_>> {
        self.element_blocks
            .values()
            .flat_map(|block| block.iter(self.coords.view()))
    }

    /// Returns an iterator over all elements in the mesh.
    pub fn elements_of_type(&self, et: ElementType) -> impl Iterator<Item = Element<'_>> {
        self.element_blocks
            .iter()
            .filter_map(move |(e, b)| if *e == et { Some(b) } else { None })
            .flat_map(|block| block.iter(self.coords.view()))
    }

    /// Parallel iterator over all elements (serial fallback without `rayon`).
    #[cfg(feature = "rayon")]
    pub fn par_elements(&self) -> impl ParallelIterator<Item = Element<'_>>
    where
        N: Sync,
        C: Sync,
        F: Sync,
        G: Sync,
    {
        self.element_blocks
            .par_iter()
            .flat_map(|(_, block)| block.par_iter(self.coords.view()))
    }

    /// Parallel iterator over all elements (requires `rayon` feature).
    #[cfg(not(feature = "rayon"))]
    pub fn par_elements(&self) -> impl Iterator<Item = Element<'_>> {
        self.elements()
    }

    /// Returns the total number of elements in the mesh.
    pub fn num_elements(&self) -> usize {
        self.element_blocks.values().map(|block| block.len()).sum()
    }

    /// Returns the number of elements of a specific topological dimension.
    pub fn num_elements_of_dim(&self, dim: Dimension) -> usize {
        self.element_blocks
            .iter()
            .filter(|(k, _)| k.dimension() == dim)
            .map(|(_, block)| block.len())
            .sum()
    }

    /// Returns the element with the given ID.
    pub fn element(&self, id: ElementId) -> Element<'_> {
        let eb = self.element_blocks.get(&id.element_type()).unwrap();
        eb.get(id.index(), self.coords.view())
    }

    /// Returns an iterator over elements of a specific topological dimension.
    pub fn elements_of_dim(&self, dim: Dimension) -> impl Iterator<Item = Element<'_>> {
        self.element_blocks
            .iter()
            .filter(move |(k, _)| k.dimension() == dim)
            .flat_map(|(_, block)| block.iter(self.coords.view()))
    }

    /// Parallel iterator over elements of a specific dimension (requires `rayon`).
    #[cfg(feature = "rayon")]
    pub fn par_elements_of_dim(&self, dim: Dimension) -> impl ParallelIterator<Item = Element<'_>>
    where
        N: Sync,
        C: Sync,
        F: Sync,
        G: Sync,
    {
        self.element_blocks
            .par_iter()
            .filter(move |(k, _)| k.dimension() == dim)
            .flat_map(|(_, block)| block.par_iter(self.coords.view()))
    }

    /// Parallel iterator over elements of a specific dimension (serial fallback).
    #[cfg(not(feature = "rayon"))]
    pub fn par_elements_of_dim(&self, dim: Dimension) -> impl Iterator<Item = Element<'_>> {
        self.elements_of_dim(dim)
    }

    /// Returns an iterator over all element types present in the mesh.
    pub fn element_types(&self) -> impl Iterator<Item = &ElementType> {
        self.element_blocks.keys()
    }

    /// Returns an iterator over all element blocks.
    pub fn blocks(&self) -> impl Iterator<Item = (&ElementType, &ElementBlockBase<C, F, G>)> {
        self.element_blocks.iter()
    }

    /// Parallel iterator over all element blocks (requires `rayon`).
    #[cfg(feature = "rayon")]
    pub fn par_blocks(
        &self,
    ) -> impl ParallelIterator<Item = (&ElementType, &ElementBlockBase<C, F, G>)>
    where
        N: Sync,
        C: Sync,
        F: Sync,
        G: Sync,
    {
        self.element_blocks.par_iter()
    }

    /// Parallel iterator over all element blocks (serial fallback).
    #[cfg(not(feature = "rayon"))]
    pub fn par_blocks(&self) -> impl Iterator<Item = (&ElementType, &ElementBlockBase<C, F, G>)> {
        self.blocks()
    }

    /// Returns the element block for the given element type, if present.
    pub fn block(&self, element_type: ElementType) -> Option<&ElementBlockBase<C, F, G>> {
        self.element_blocks.get(&element_type)
    }

    /// Returns a sorted list of node indices that are referenced by elements.
    pub fn used_nodes(&self) -> Vec<usize> {
        let mut used_nodes = FxHashSet::default();
        for element in self.elements() {
            for &node in element.connectivity.iter() {
                if !used_nodes.contains(&node) {
                    used_nodes.insert(node);
                }
            }
        }
        used_nodes.remove(&usize::MAX);
        let mut used_nodes: Vec<usize> = used_nodes.into_iter().collect();
        used_nodes.sort_unstable();
        used_nodes
    }

    // ==================== Node support ====================

    /// Returns the optional node-support block.
    ///
    /// The block is a `VERTEX` block with one cell per field node. It is not a
    /// geometric element and does not appear in [`Self::blocks`]. When present,
    /// its ids are strictly increasing and equal to [`Self::used_nodes`].
    pub(crate) fn node_block(&self) -> Option<&ElementBlockBase<C, F, G>> {
        self.node_block.as_ref()
    }

    /// Returns the node ids of the node-support block, in support order.
    ///
    /// The returned view is contiguous: the support is a regular block with one
    /// node per cell, and its ids are sorted ascending.
    pub fn node_block_ids(&self) -> Option<nd::ArrayView1<'_, usize>> {
        let block = self.node_block.as_ref()?;
        match &block.connectivity {
            ConnectivityBase::Regular(connectivity) if connectivity.ncols() == 1 => {
                Some(connectivity.column(0))
            }
            _ => None,
        }
    }

    /// Node ids used by node-field evaluation and transfers.
    ///
    /// When a node support exists its ids are returned. Otherwise the used nodes are returned,
    /// falling back to every coordinate row for an element-free point cloud.
    pub fn node_support_ids(&self) -> Vec<usize> {
        self.node_block_ids()
            .map(|ids| ids.to_vec())
            .unwrap_or_else(|| {
                let used = self.used_nodes();
                if used.is_empty() {
                    (0..self.coords().nrows()).collect()
                } else {
                    used
                }
            })
    }

    /// Number of rows in the node-field storage support.
    ///
    /// Unlike [`Self::node_support_ids`], this does not fall back to all coordinates for an
    /// element-free point cloud: storing node fields requires actual element support.
    pub fn node_support_len(&self) -> usize {
        self.node_block_ids()
            .map_or_else(|| self.used_nodes().len(), |ids| ids.len())
    }

    /// Returns the names of the fields carried by the node-support block.
    pub fn node_field_names(&self) -> Vec<String> {
        self.node_block
            .as_ref()
            .map(|block| block.fields.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns a node field together with its support ids.
    ///
    /// `values[i]` corresponds to `ids[i]`, not to `coords[i]`.
    pub fn node_field<'a>(&'a self, name: &str) -> Option<NodeFieldView<'a>> {
        let block = self.node_block.as_ref()?;
        let values = block.fields.get(name)?.view();
        let ids = self.node_block_ids()?;
        Some(NodeFieldView { ids, values })
    }

    /// Iterates over the node fields as `(name, view)` pairs.
    pub fn node_fields<'a>(&'a self) -> impl Iterator<Item = (String, NodeFieldView<'a>)> {
        let names = self.node_field_names();
        names
            .into_iter()
            .filter_map(move |name| self.node_field(&name).map(|view| (name, view)))
    }

    /// Returns a new mesh with only the coordinates referenced by elements.
    ///
    /// Connectivity is renumbered onto the compact coordinate indices. Fields, groups and
    /// families are carried over unchanged.
    pub fn remove_unused_coords(&self) -> UMesh {
        let used_nodes = self.used_nodes();
        // Node fields are per-coordinate; do not extend the used set with the
        // support (which would defeat compaction). Instead, subset node fields
        // to the used nodes below.
        let coords = self
            .coords
            .select(nd::Axis(0), used_nodes.as_slice())
            .into_shared();
        let mut renumber = vec![0usize; self.coords.nrows()];
        for (new_index, &old_index) in used_nodes.iter().enumerate() {
            renumber[old_index] = new_index;
        }
        let remap = |node: usize| {
            if node < renumber.len() {
                renumber[node]
            } else {
                node
            }
        };

        let mut result = UMesh::new(coords);
        for (&et, block) in &self.element_blocks {
            let connectivity = match &block.connectivity {
                ConnectivityBase::Regular(conn) => {
                    Connectivity::new_regular(conn.mapv(remap).into_shared())
                }
                ConnectivityBase::Poly(conn) => Connectivity::new_poly(
                    conn.data.mapv(remap).into_shared(),
                    conn.offsets.to_shared(),
                ),
            };
            let fields = block
                .fields
                .iter()
                .map(|(name, field)| (name.clone(), field.to_owned().into_shared()))
                .collect();
            result.insert_block(ElementBlock::new_with_metadata(
                et,
                connectivity,
                block.families().to_owned().into_shared(),
                fields,
                block.arc_groups().clone(),
            ));
        }
        if let Some(block) = &self.node_block
            && let ConnectivityBase::Regular(connectivity) = &block.connectivity
        {
            // Determine which support rows survive compaction.
            let mut kept_rows: Vec<usize> = Vec::new();
            let mut new_ids: Vec<usize> = Vec::new();
            for (row, &node) in connectivity.column(0).iter().enumerate() {
                if let Ok(pos) = used_nodes.binary_search(&node) {
                    kept_rows.push(row);
                    new_ids.push(pos);
                }
            }
            if new_ids.len() != used_nodes.len() || new_ids.is_empty() {
                result.node_block = None;
                return result;
            }
            let fields = block
                .fields
                .iter()
                .map(|(name, field)| {
                    (
                        name.clone(),
                        field
                            .select(nd::Axis(0), kept_rows.as_slice())
                            .to_owned()
                            .into_shared(),
                    )
                })
                .collect();
            let families = block
                .families()
                .select(nd::Axis(0), kept_rows.as_slice())
                .to_owned()
                .into_shared();
            let surviving: BTreeSet<usize> = families.iter().copied().collect();
            let mut groups: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
            for (name, family_ids) in block.groups() {
                let kept: BTreeSet<usize> = family_ids
                    .iter()
                    .copied()
                    .filter(|family| surviving.contains(family))
                    .collect();
                groups.insert(name.clone(), kept);
            }
            result.node_block = Some(ElementBlock::new_with_metadata(
                ElementType::VERTEX,
                Connectivity::new_regular(
                    nd::Array2::from_shape_vec((new_ids.len(), 1), new_ids)
                        .unwrap()
                        .into_shared(),
                ),
                families,
                fields,
                ArcGroups(Arc::new(groups)),
            ));
        }
        result
    }

    /// Get a view of a field if it exists in mesh.
    /// By default (dim=None), the field is searched at the higher topological dimension of the
    /// mesh. That means that if you query a field on a lower dimension you must give it
    /// explicitly.
    pub fn field<'a>(
        &'a self,
        name: &str,
        dim: Option<Dimension>,
    ) -> Option<FieldView<'a, nd::IxDyn>> {
        let dim = match dim {
            Some(d) => d,
            None => self.topological_dimension().unwrap(),
        };
        let field_ok = self
            .element_types()
            .filter(|et| et.dimension() == dim)
            .all(|et| self.element_blocks[et].fields.contains_key(name));
        if !field_ok {
            return None;
        }
        let field_map: BTreeMap<_, _> = self
            .element_types()
            .filter(|et| et.dimension() == dim)
            .map(|et| (*et, self.element_blocks[et].fields[name].view()))
            .collect();
        Some(FieldBase::new(field_map))
    }

    /// Get a view of a field if it exists in mesh.
    /// By default (dim=None), the field is searched at the higher topological dimension of the
    /// mesh. That means that if you query a field on a lower dimension you must give it
    /// explicitly.
    pub fn fields<'a>(&'a self) -> impl Iterator<Item = (String, FieldView<'a, nd::IxDyn>)> {
        let field_names: FxHashSet<(String, Dimension)> = self
            .blocks()
            .flat_map(|(et, b)| {
                b.fields
                    .keys()
                    .cloned()
                    .zip(std::iter::repeat(et.dimension()))
            })
            .collect();
        field_names.into_iter().map(|(f, dim)| {
            let field = self.field(&f, Some(dim)).unwrap();
            (f, field)
        })
    }

    /// Removes a field from the mesh at the given dimension.
    ///
    /// Returns the removed field if it existed, or `None` if the field was not found.
    pub fn remove_field(
        &mut self,
        name: &str,
        dim: Option<Dimension>,
    ) -> Option<FieldBase<F, nd::IxDyn>> {
        let dim = match dim {
            Some(d) => d,
            None => self.topological_dimension().unwrap(),
        };
        let etypes: Vec<_> = self
            .element_types()
            .filter(|et| et.dimension() == dim)
            .cloned()
            .collect();
        let field_ok = etypes
            .iter()
            .all(|et| self.element_blocks[et].fields.contains_key(name));
        if !field_ok {
            return None;
        }
        let field_map: BTreeMap<_, _> = etypes
            .into_iter()
            .map(|et| {
                (
                    et,
                    self.element_blocks
                        .get_mut(&et)
                        .unwrap()
                        .fields
                        .remove(name)
                        .unwrap(),
                )
            })
            .collect();
        Some(FieldBase::new(field_map))
    }

    /// Replaces an existing field with new data.
    ///
    /// Returns the old field if it existed, or `None` if the field was not found
    /// (in which case the new field is inserted).
    pub fn update_field(
        &mut self,
        name: &str,
        mut field: FieldBase<F, nd::IxDyn>,
    ) -> Option<FieldBase<F, nd::IxDyn>> {
        let dim = field.dimension()?;
        let etypes: Vec<_> = self
            .element_types()
            .filter(|et| et.dimension() == dim)
            .cloned()
            .collect();
        let field_replaced = etypes
            .iter()
            .all(|et| self.element_blocks[et].fields.contains_key(name));
        if !field_replaced {
            for et in etypes {
                self.element_blocks
                    .get_mut(&et)
                    .unwrap()
                    .fields
                    .insert(name.to_owned(), field.0.remove(&et).unwrap());
            }
            return None;
        }
        let old_field_map: BTreeMap<_, _> = etypes
            .into_iter()
            .map(|et| {
                (
                    et,
                    self.element_blocks
                        .get_mut(&et)
                        .unwrap()
                        .fields
                        .insert(name.to_owned(), field.0.remove(&et).unwrap())
                        .unwrap(),
                )
            })
            .collect();
        Some(FieldBase::new(old_field_map))
    }

    // ==================== Group Query Operations ====================

    /// Check if an element belongs to a group (works for both UMesh and UMeshView).
    pub fn in_group(&self, element_id: ElementId, group: &str) -> bool {
        self.element_blocks
            .get(&element_id.element_type())
            .map(|block| block.in_group_local(element_id.index(), group))
            .unwrap_or(false)
    }

    /// Get all groups an element belongs to (works for both UMesh and UMeshView).
    pub fn element_groups(&self, element_id: ElementId) -> Vec<String> {
        self.element_blocks
            .get(&element_id.element_type())
            .map(|block| block.element_groups_local(element_id.index()))
            .unwrap_or_default()
    }

    /// Get all elements belonging to a group (works for both UMesh and UMeshView).
    pub fn group_elements(&self, group: &str) -> ElementIds {
        let mut result = ElementIds::new();
        for (et, block) in &self.element_blocks {
            let local_indices = block.group_elements_local(group);
            if !local_indices.is_empty() {
                result.add_block(*et, local_indices);
            }
        }
        result
    }

    /// List all group names across all blocks, sorted.
    pub fn group_names(&self) -> Vec<String> {
        let mut names = std::collections::BTreeSet::new();
        for block in self.element_blocks.values() {
            for name in block.groups().keys() {
                names.insert(name.clone());
            }
        }
        names.into_iter().collect()
    }

    /// Check if a group exists (works for both UMesh and UMeshView).
    pub fn has_group(&self, group: &str) -> bool {
        self.element_blocks
            .values()
            .any(|block| block.groups().contains_key(group))
    }
}

impl<'a> UMeshView<'a> {
    /// Creates a new empty mesh view with the given coordinates.
    pub fn new(coords: nd::ArrayView2<'a, f64>) -> Self {
        Self {
            coords,
            element_blocks: BTreeMap::new(),
            node_block: None,
        }
    }

    /// Returns an owned copy of the node-support block, if present.
    pub(crate) fn clone_node_block(&self) -> Option<ElementBlock> {
        self.node_block.as_ref().map(clone_block)
    }

    /// Converts this view into an owned mesh.
    pub fn to_shared(&self) -> UMesh {
        self.to_owned_with_coords(self.coords.to_shared())
    }

    /// Returns an owned mesh with the same element blocks (copied into owned arrays) but using
    /// the given coordinates.
    ///
    /// The connectivity, fields, families and groups are copied over unchanged, which is
    /// exactly what coordinates-only operations (transforms) need on borrowed data.
    pub(crate) fn to_owned_with_coords(&self, coords: nd::ArcArray2<f64>) -> UMesh {
        self.to_owned_with_coords_and_types(coords, None)
    }

    pub(crate) fn to_owned_with_coords_and_types(
        &self,
        coords: nd::ArcArray2<f64>,
        selected: Option<&BTreeSet<ElementType>>,
    ) -> UMesh {
        let mut umesh = UMesh::new(coords);
        for (&et, eb) in &self.element_blocks {
            if selected.is_some_and(|selected| !selected.contains(&et)) {
                continue;
            }
            let fields: BTreeMap<String, nd::ArcArray<f64, nd::IxDyn>> = eb
                .fields
                .iter()
                .map(|(n, f)| (n.clone(), f.to_owned().into_shared()))
                .collect();
            let conn = match &eb.connectivity {
                ConnectivityBase::Regular(r) => Connectivity::Regular(r.to_shared()),
                ConnectivityBase::Poly(conn) => {
                    Connectivity::new_poly(conn.data.to_shared(), conn.offsets.to_shared())
                }
            };
            umesh.insert_block(ElementBlock::new_with_metadata(
                et,
                conn,
                eb.families().to_owned().into_shared(),
                fields,
                eb.arc_groups().clone(),
            ));
        }
        if let Some(node_block) = self.node_block.as_ref() {
            umesh.node_block = Some(clone_block(node_block));
            if selected.is_some() {
                umesh.retain_node_support();
            }
        }
        umesh
    }

    /// Adds a regular element block to this view using caller-owned family data.
    pub fn add_regular_block(
        &mut self,
        et: ElementType,
        connectivity: nd::ArrayView2<'a, usize>,
        families: nd::ArrayView1<'a, usize>,
    ) {
        let block = ElementBlockView::new_regular(et, connectivity, families);
        let (key, wrapped) = block.into_entry();
        self.element_blocks.insert(key, wrapped);
    }

    /// Adds a poly element block to this view using caller-owned family data.
    pub fn add_poly_block(
        &mut self,
        et: ElementType,
        conn: nd::ArrayView1<'a, usize>,
        offsets: nd::ArrayView1<'a, usize>,
        families: nd::ArrayView1<'a, usize>,
    ) {
        let block = ElementBlockView::new_poly(et, conn, offsets, families);
        let (key, wrapped) = block.into_entry();
        self.element_blocks.insert(key, wrapped);
    }
}

impl UMesh {
    /// Creates a new empty mesh with the given coordinates.
    pub fn new(coords: nd::ArcArray2<f64>) -> Self {
        Self {
            coords,
            element_blocks: BTreeMap::new(),
            node_block: None,
        }
    }

    /// Removes the node-support block and every node field it carries.
    pub(crate) fn remove_node_block(&mut self) {
        self.node_block = None;
    }

    /// Replaces the node-support block.
    ///
    /// Callers must provide a sorted, unique support covering the mesh's used
    /// nodes; internal tools only derive such blocks, and
    /// [`Self::validate_structure`] checks the invariant.
    pub(crate) fn set_node_block(&mut self, block: ElementBlock) {
        debug_assert!(
            match &block.connectivity {
                Connectivity::Regular(connectivity) => {
                    connectivity.ncols() == 1 && {
                        let ids: Vec<usize> = connectivity.column(0).to_vec();
                        ids.windows(2).all(|window| window[0] < window[1])
                    }
                }
                Connectivity::Poly(_) => false,
            },
            "node support ids must be strictly increasing"
        );
        self.node_block = Some(block);
    }

    /// Sets a node field on the mesh.
    ///
    /// Node fields live on the used nodes (the nodes referenced by elements),
    /// sorted by node id. The node support is created implicitly from
    /// [`Self::used_nodes`] when needed, so `values`' first axis must equal the
    /// number of used nodes.
    pub fn set_node_field(&mut self, name: &str, values: nd::ArcArrayD<f64>) -> Result<(), String> {
        if name.is_empty() {
            return Err("a node field name may not be empty.".to_string());
        }
        let values = values.into_dyn();
        let new_ids = if self.node_block.is_none() {
            Some(self.used_nodes())
        } else {
            None
        };
        let n_support = match &self.node_block {
            Some(block) => block.len(),
            None => new_ids.as_ref().expect("new node support ids").len(),
        };
        if values.ndim() == 0 || values.shape()[0] != n_support {
            return Err(format!(
                "Node field '{name}' has shape {:?} but the node support has {n_support} nodes.",
                values.shape(),
            ));
        }
        if self.node_block.is_none() {
            let ids = new_ids.expect("new node support ids");
            let n = ids.len();
            let connectivity =
                nd::Array2::from_shape_vec((n, 1), ids).map_err(|e| e.to_string())?;
            let block = ElementBlock::new_regular(
                ElementType::VERTEX,
                connectivity.into_shared(),
                None,
                None,
            );
            self.node_block = Some(block);
        }
        self.node_block
            .as_mut()
            .expect("node support was just created")
            .fields
            .insert(name.to_string(), values);
        Ok(())
    }

    /// Removes a node field, returning it when it existed.
    ///
    /// The support block is dropped once its last field is removed, so
    /// [`Self::node_block_ids`] and the node-field map stay consistent.
    pub fn remove_node_field(&mut self, name: &str) -> Option<nd::ArcArrayD<f64>> {
        let block = self.node_block.as_mut()?;
        let removed = block.fields.remove(name);
        if block.fields.is_empty() {
            self.node_block = None;
        }
        removed
    }

    /// Sets a node field from values indexed by the full coordinate table.
    ///
    /// The values are restricted to the mesh's used nodes before being stored.
    pub fn set_node_field_from_coords(
        &mut self,
        name: &str,
        values: nd::ArrayViewD<'_, f64>,
    ) -> Result<(), String> {
        if values.ndim() == 0 || values.shape()[0] != self.coords().nrows() {
            return Err(format!(
                "Node field '{name}' has shape {:?} but the mesh has {} coordinates.",
                values.shape(),
                self.coords().nrows()
            ));
        }
        let used = self.used_nodes();
        let values = values
            .select(nd::Axis(0), used.as_slice())
            .to_owned()
            .into_dyn()
            .into_shared();
        self.set_node_field(name, values)
    }

    /// Renames a node field in place.
    pub fn rename_node_field(&mut self, old_name: &str, new_name: &str) -> Result<(), String> {
        if new_name.is_empty() {
            return Err("a node field name may not be empty.".to_string());
        }
        if old_name == new_name {
            return Err(format!("node field '{new_name}' already exists"));
        }
        let block = self
            .node_block
            .as_mut()
            .ok_or_else(|| format!("no node field named '{old_name}' available"))?;
        if !block.fields.contains_key(old_name) {
            return Err(format!("no node field named '{old_name}' available"));
        }
        if block.fields.contains_key(new_name) {
            return Err(format!("node field '{new_name}' already exists"));
        }
        let values = block.fields.remove(old_name).expect("field checked above");
        block.fields.insert(new_name.to_string(), values);
        Ok(())
    }

    /// Copies node field `source_name` from another mesh when the support ids match.
    pub fn copy_node_field_from(
        &mut self,
        name: &str,
        source: &UMesh,
        source_name: &str,
    ) -> Result<(), String> {
        let values = source
            .node_field(source_name)
            .map(|field| field.values.to_owned().into_shared())
            .ok_or_else(|| format!("no node field named '{source_name}' available"))?;
        let source_ids = source
            .node_block_ids()
            .map(|ids| ids.to_vec())
            .unwrap_or_default();
        let target_ids = self
            .node_block_ids()
            .map(|ids| ids.to_vec())
            .unwrap_or_else(|| self.used_nodes());
        if source_ids != target_ids {
            return Err(
                "cannot copy a node field from another mesh with a different node support"
                    .to_string(),
            );
        }
        self.set_node_field(name, values)
    }

    /// Returns whether every node in `nodes` is present in the node support.
    ///
    /// The support is sorted, so this is a binary search per node. When there
    /// is no support, the check is vacuously true.
    fn node_support_contains_all(&self, nodes: impl IntoIterator<Item = usize>) -> bool {
        let Some(ids) = self.node_block_ids() else {
            return self.node_block.is_none();
        };
        let ids = ids
            .as_slice()
            .expect("node support ids are contiguous by construction");
        nodes
            .into_iter()
            .filter(|&node| node != usize::MAX)
            .all(|node| ids.binary_search(&node).is_ok())
    }

    /// Keeps the node support when it still covers every used node, and drops
    /// it otherwise.
    ///
    /// Used after a mutation that can remove or add used nodes. When the
    /// support still covers the mesh, stale rows are trimmed; when a used node
    /// is missing, there is no value for it and the support is dropped.
    fn repair_node_support(&mut self) {
        if self.node_block.is_none() {
            return;
        }
        let Some(ids) = self.node_block_ids() else {
            self.node_block = None;
            return;
        };
        let ids = ids
            .as_slice()
            .expect("node support ids are contiguous by construction");
        let used = self.used_nodes();
        if used.iter().all(|node| ids.binary_search(node).is_ok()) {
            self.retain_node_support_with(&used);
        } else {
            self.node_block = None;
        }
    }

    /// Restricts the node-support block to the mesh's current used nodes.
    ///
    /// Used after a topology change that keeps the coordinate table but may
    /// stop referencing some nodes. Rows keep their node ids (coordinates are
    /// unchanged) and their relative order; groups drop family ids that do not
    /// survive.
    pub(crate) fn retain_node_support(&mut self) {
        let used_nodes = self.used_nodes();
        self.retain_node_support_with(&used_nodes);
    }

    fn retain_node_support_with(&mut self, used_nodes: &[usize]) {
        let Some(block) = self.node_block.take() else {
            return;
        };
        let Connectivity::Regular(connectivity) = &block.connectivity else {
            self.node_block = Some(block);
            return;
        };
        let mut kept_rows: Vec<usize> = Vec::new();
        let mut kept_ids: Vec<usize> = Vec::new();
        for (row, &node) in connectivity.column(0).iter().enumerate() {
            if used_nodes.binary_search(&node).is_ok() {
                kept_rows.push(row);
                kept_ids.push(node);
            }
        }
        if kept_ids.len() != used_nodes.len() {
            // The support no longer covers every used node, so there is no value for the
            // missing nodes.
            self.node_block = None;
            return;
        }
        if kept_rows.len() == connectivity.nrows() {
            self.node_block = Some(block);
            return;
        }
        if kept_ids.is_empty() {
            self.node_block = None;
            return;
        }
        let fields = block
            .fields
            .iter()
            .map(|(name, field)| {
                (
                    name.clone(),
                    field
                        .select(nd::Axis(0), kept_rows.as_slice())
                        .to_owned()
                        .into_shared(),
                )
            })
            .collect();
        let families = block
            .families()
            .select(nd::Axis(0), kept_rows.as_slice())
            .to_owned()
            .into_shared();
        let surviving: BTreeSet<usize> = families.iter().copied().collect();
        let mut groups: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
        for (name, family_ids) in block.groups() {
            let kept: BTreeSet<usize> = family_ids
                .iter()
                .copied()
                .filter(|family| surviving.contains(family))
                .collect();
            groups.insert(name.clone(), kept);
        }
        let connectivity = nd::Array2::from_shape_vec((kept_ids.len(), 1), kept_ids)
            .expect("one node id per support entry");
        self.node_block = Some(ElementBlock::new_with_metadata(
            ElementType::VERTEX,
            Connectivity::new_regular(connectivity.into_shared()),
            families,
            fields,
            ArcGroups(Arc::new(groups)),
        ));
    }

    /// Returns the value of node field `name` at a single node, using the sorted
    /// support for O(log n) lookup. Returns `None` when the mesh has no support,
    /// the field is absent, or the node is not in the support.
    pub fn node_field_at<'a>(&'a self, name: &str, node: usize) -> Option<nd::ArrayViewD<'a, f64>> {
        let block = self.node_block.as_ref()?;
        let ids = self.node_block_ids()?;
        let ids = ids
            .as_slice()
            .expect("node support ids are contiguous by construction");
        let idx = ids.binary_search(&node).ok()?;
        let field = block.fields.get(name)?;
        Some(field.index_axis(nd::Axis(0), idx))
    }

    pub fn validate_structure(&self) -> Result<(), String> {
        let space_dim = self.coords.ncols();
        if !(1..=3).contains(&space_dim) {
            return Err(format!("Unsupported space dimension {space_dim}."));
        }
        if let Some((index, _)) = self
            .coords
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(format!("Coordinate at flat index {index} is not finite."));
        }

        let mut blocks_per_dim = BTreeMap::<Dimension, usize>::new();
        let mut field_schemas = BTreeMap::<(String, Dimension), (Vec<usize>, usize)>::new();

        for (&et, block) in &self.element_blocks {
            let n_elements = block.len();
            *blocks_per_dim.entry(et.dimension()).or_default() += 1;

            match (&et.regularity(), &block.connectivity) {
                (Regularity::Regular, ConnectivityBase::Regular(connectivity)) => {
                    if let Some(expected) = et.num_nodes()
                        && connectivity.ncols() != expected
                    {
                        return Err(format!(
                            "Element type {et:?} expects {expected} nodes per element, got {}.",
                            connectivity.ncols()
                        ));
                    }
                    if let Some(((row, column), &node)) = connectivity
                        .indexed_iter()
                        .find(|entry| *entry.1 >= self.coords.nrows())
                    {
                        return Err(format!(
                            "Connectivity for element type {et:?} references node {node} at \
                             ({row}, {column}), but the mesh has {} nodes.",
                            self.coords.nrows()
                        ));
                    }
                }
                (Regularity::Poly, ConnectivityBase::Poly(connectivity)) => {
                    let mut previous = 0;
                    for (index, &offset) in connectivity.offsets.iter().enumerate() {
                        if offset < previous {
                            return Err(format!(
                                "Poly connectivity offsets for element type {et:?} are not \
                                 monotonic at index {index}."
                            ));
                        }
                        if offset == previous {
                            return Err(format!(
                                "Poly connectivity for element type {et:?} has an empty element \
                                 at index {index}."
                            ));
                        }
                        if offset > connectivity.data.len() {
                            return Err(format!(
                                "Poly connectivity offset {offset} for element type {et:?} exceeds \
                                 data length {}.",
                                connectivity.data.len()
                            ));
                        }
                        if et == ElementType::QPOLY {
                            let len = offset - previous;
                            if len < 4 || !len.is_multiple_of(2) {
                                return Err(format!(
                                    "QPOLY element at index {index} has {len} nodes; expected an \
                                     even number of at least 4 (n vertices + n mid-side nodes)."
                                ));
                            }
                        }
                        previous = offset;
                    }
                    if previous != connectivity.data.len() {
                        return Err(format!(
                            "Poly connectivity for element type {et:?} has {} unreferenced node \
                             indices.",
                            connectivity.data.len() - previous
                        ));
                    }
                    if let Some((index, &node)) =
                        connectivity.data.iter().enumerate().find(|entry| {
                            // PHED uses `usize::MAX` to separate its face rings.
                            let is_face_separator =
                                et == ElementType::PHED && *entry.1 == usize::MAX;
                            *entry.1 >= self.coords.nrows() && !is_face_separator
                        })
                    {
                        return Err(format!(
                            "Poly connectivity for element type {et:?} references node {node} at \
                             flat index {index}, but the mesh has {} nodes.",
                            self.coords.nrows()
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "Element type {et:?} connectivity representation does not match its \
                         regularity."
                    ));
                }
            }

            if block.families().len() != n_elements {
                return Err(format!(
                    "Element type {et:?} has {} elements but {} family entries.",
                    n_elements,
                    block.families().len()
                ));
            }
            let family_ids: BTreeSet<usize> = block.families().iter().copied().collect();
            for (name, indices) in block.groups() {
                if let Some(&index) = indices.iter().find(|&&index| !family_ids.contains(&index)) {
                    return Err(format!(
                        "Group '{name}' for element type {et:?} references family {index}, but \
                         that family is not present in the block."
                    ));
                }
            }
            for (name, field) in &block.fields {
                if field.ndim() == 0 {
                    return Err(format!(
                        "Field '{name}' for element type {et:?} must have an element axis."
                    ));
                }
                if field.shape()[0] != n_elements {
                    return Err(format!(
                        "Field '{name}' for element type {et:?} has {} values for {n_elements} \
                         elements.",
                        field.shape()[0]
                    ));
                }
                let trailing = field.shape()[1..].to_vec();
                let entry = field_schemas
                    .entry((name.clone(), et.dimension()))
                    .or_insert_with(|| (trailing.clone(), 0));
                if entry.0 != trailing {
                    return Err(format!(
                        "Field '{name}' has incompatible trailing shapes across element types of \
                         dimension {}.",
                        u8::from(et.dimension())
                    ));
                }
                entry.1 += 1;
            }
        }

        if let Some(block) = &self.node_block {
            if block.cell_type != ElementType::VERTEX {
                return Err(format!(
                    "Node support must use the VERTEX element type, got {:?}.",
                    block.cell_type
                ));
            }
            let ConnectivityBase::Regular(connectivity) = &block.connectivity else {
                return Err("Node support connectivity must be regular.".to_string());
            };
            if connectivity.ncols() != 1 {
                return Err(format!(
                    "Node support must have one node per cell, got {} columns.",
                    connectivity.ncols()
                ));
            }
            let ids: Vec<usize> = connectivity.column(0).to_vec();
            if let Some(pair) = ids.windows(2).find(|window| window[0] >= window[1]) {
                return Err(format!(
                    "Node support ids must be strictly increasing, got {} then {}.",
                    pair[0], pair[1]
                ));
            }
            let used = self.used_nodes();
            let n_support = ids.len();
            if ids != used {
                return Err(format!(
                    "Node support has {n_support} nodes but the mesh uses {} nodes.",
                    used.len()
                ));
            }
            if block.families().len() != n_support {
                return Err(format!(
                    "Node support has {n_support} nodes but {} family entries.",
                    block.families().len()
                ));
            }
            let family_ids: BTreeSet<usize> = block.families().iter().copied().collect();
            for (name, indices) in block.groups() {
                if let Some(&index) = indices.iter().find(|&&index| !family_ids.contains(&index)) {
                    return Err(format!(
                        "Group '{name}' on the node support references family {index}, but \
                         that family is not present in the support."
                    ));
                }
            }
            for (name, field) in &block.fields {
                if field.ndim() == 0 {
                    return Err(format!("Node field '{name}' must have a node axis."));
                }
                if field.shape()[0] != n_support {
                    return Err(format!(
                        "Node field '{name}' has {} values for {n_support} support nodes.",
                        field.shape()[0]
                    ));
                }
            }
        }

        for ((name, dim), (_, carriers)) in field_schemas {
            let blocks = blocks_per_dim.get(&dim).copied().unwrap_or(0);
            if carriers != blocks {
                return Err(format!(
                    "Field '{name}' is present on {carriers} of {blocks} element blocks of \
                     dimension {}.",
                    u8::from(dim)
                ));
            }
        }
        Ok(())
    }

    /// Returns a view of the coordinates array.
    pub fn coords_mut(&mut self) -> nd::ArrayViewMut2<'_, f64> {
        self.coords.view_mut()
    }

    /// Returns an owned mesh sharing this mesh's element blocks (`Arc`-cheap) but using the
    /// given coordinates.
    ///
    /// The connectivity, fields, families and groups are carried over unchanged, which is
    /// exactly what coordinates-only operations (transforms) need.
    pub(crate) fn with_coords(&self, coords: nd::ArcArray2<f64>) -> UMesh {
        UMesh {
            coords,
            element_blocks: self.element_blocks.clone(),
            node_block: self.node_block.clone(),
        }
    }

    /// Add a full regular block to the mesh (inplace)
    ///
    /// If the et given already has a block, this block is replaced with the new one.
    /// This method has a low level API to manage a mesh content blockwise.
    ///
    /// When a node support exists, it is kept if every node of the new block is
    /// already supported (or, for a replacement, if the support still covers
    /// every used node); otherwise it is dropped because the new nodes have no
    /// field values.
    pub fn add_regular_block(
        &mut self,
        et: ElementType,
        connectivity: nd::ArcArray2<usize>,
        fields: Option<BTreeMap<String, nd::ArcArray<f64, nd::IxDyn>>>,
    ) {
        let replacing = self.element_blocks.contains_key(&et);
        let unsupported_nodes = !replacing
            && self.node_block.is_some()
            && !self.node_support_contains_all(connectivity.iter().copied());
        // TODO: optionnaly add families and fields
        let block = ElementBlock::new_regular(et, connectivity, None, fields);
        let (key, wrapped) = block.into_entry();
        self.element_blocks.insert(key, wrapped);
        if self.node_block.is_some() {
            if replacing {
                self.repair_node_support();
            } else if unsupported_nodes {
                self.node_block = None;
            }
        }
    }

    /// Adds a poly (variable-size) element block to the mesh.
    ///
    /// If the element type already has a block, it is replaced.
    ///
    /// Node-support handling is the same as [`Self::add_regular_block`].
    pub fn add_poly_block(
        &mut self,
        et: ElementType,
        conn: nd::ArcArray1<usize>,
        offsets: nd::ArcArray1<usize>,
        fields: Option<BTreeMap<String, nd::ArcArray<f64, nd::IxDyn>>>,
    ) {
        let replacing = self.element_blocks.contains_key(&et);
        let unsupported_nodes = !replacing
            && self.node_block.is_some()
            && !self.node_support_contains_all(conn.iter().copied());
        let block = ElementBlock::new_poly(et, conn, offsets, None, fields);
        let (key, wrapped) = block.into_entry();
        self.element_blocks.insert(key, wrapped);
        if self.node_block.is_some() {
            if replacing {
                self.repair_node_support();
            } else if unsupported_nodes {
                self.node_block = None;
            }
        }
    }

    /// Inserts a fully-built element block into the mesh (crate-internal).
    ///
    /// Unlike [`Self::add_regular_block`] and [`Self::add_poly_block`], this keeps the block's
    /// families, fields and groups intact, which is required by out-of-place tools that
    /// preserve the element order (e.g. `reorient`).
    pub(crate) fn insert_block(&mut self, block: ElementBlock) {
        let (key, wrapped) = block.into_entry();
        self.element_blocks.entry(key).or_insert(wrapped);
    }

    /// Returns this mesh as an owned mesh (identity operation for `UMesh`).
    pub fn into_owned(self) -> UMesh {
        self
    }

    /// Adds a single element to the mesh, creating a block if needed.
    ///
    /// Returns the ID of the newly added element.
    ///
    /// If a node support exists, it is kept when every node of the new element
    /// is already supported; otherwise it is dropped because the new node has
    /// no field value.
    pub fn add_element(
        &mut self,
        element_type: ElementType,
        connectivity: &[usize],
        family: Option<usize>,
    ) -> ElementId {
        match element_type.regularity() {
            Regularity::Regular => {
                if connectivity.len() != element_type.num_nodes().unwrap() {
                    panic!(
                        "Connectivity length does not match the number of nodes for element type {element_type:?}"
                    );
                }
                self.element_blocks.entry(element_type).or_insert_with(|| {
                    ElementBlock::new_regular(
                        element_type,
                        nd::ArcArray2::zeros((0, element_type.num_nodes().unwrap())),
                        None,
                        None,
                    )
                });
            }
            Regularity::Poly => {
                self.element_blocks.entry(element_type).or_insert_with(|| {
                    ElementBlock::new_poly(
                        element_type,
                        nd::arr1(&[]).into_shared(),
                        nd::arr1(&[]).into_shared(),
                        None,
                        None,
                    )
                });
            }
        }
        let new_element_id = self.element_blocks.get(&element_type).unwrap().len();
        self.element_blocks
            .get_mut(&element_type)
            .unwrap()
            .add_element(nd::ArrayView1::from(connectivity), family);
        if self.node_block.is_some()
            && !self.node_support_contains_all(connectivity.iter().copied())
        {
            self.node_block = None;
        }
        ElementId::new(element_type, new_element_id)
    }

    /// Removes elements with the given IDs from the mesh.
    ///
    /// # Note
    /// This method is not yet implemented.
    pub fn remove_elements(&mut self, _ids: &ElementIds) {
        todo!()
    }

    /// This is the most efficient way because it does not copy coordinates if no reallocation is
    /// needed if coordinates are not shared. When coordinates are shared it is copied either way.
    pub fn append_coord(
        &mut self,
        added_coord: nd::ArrayView1<'_, f64>,
    ) -> Result<(), nd::ShapeError> {
        let mut coords = std::mem::take(&mut self.coords).into_owned();
        coords.push(nd::Axis(0), added_coord)?;
        self.coords = coords.into_shared();
        Ok(())
    }

    /// This is the most efficient way because it does not copy coordinates if no reallocation is
    /// needed if coordinates are not shared. When coordinates are shared it is copied either way.
    pub fn append_coords(
        &mut self,
        added_coords: nd::ArrayView2<'_, f64>,
    ) -> Result<(), nd::ShapeError> {
        let mut coords = std::mem::take(&mut self.coords).into_owned();
        coords.append(nd::Axis(0), added_coords)?;
        self.coords = coords.into_shared();
        Ok(())
    }

    /// Extracts a sub-mesh from the current mesh based on the provided element IDs.
    ///
    /// This method creates a new `UMesh`, owning its data (with copy) containing only the elements
    /// specified by the IDs.
    /// This method is low level and error prone in the case where `ElementsIds` are not directly
    /// issued from a Selector. Please use Selector API if possible.
    pub fn extract(&self, ids: &ElementIds, with_fields: bool) -> UMesh {
        self.extract_impl(ids, with_fields)
    }

    /// Parallel implementation of [`UMesh::extract`]. Indices are gathered in parallel, in
    /// ordered fashion (each index contributes its rows in order), so the generated blocks keep
    /// the same shape and ordering as the serial path.
    #[cfg(feature = "rayon")]
    fn extract_impl(&self, ids: &ElementIds, with_fields: bool) -> UMesh {
        let mut extracted = UMesh::new(self.coords.clone());
        for (t, block) in ids.iter_blocks() {
            if !self.element_blocks.contains_key(t) {
                continue;
            }
            let fields = &self.element_blocks[t].fields;

            let fields = match with_fields {
                true => Some(
                    fields
                        .iter()
                        .map(|(n, f)| {
                            let mut fshape: Vec<usize> = f.shape().to_vec();
                            fshape[0] = block.len();
                            let frows: nd::ArrayD<f64> = nd::Array::from_shape_vec(
                                nd::IxDyn(&fshape),
                                block
                                    .par_iter()
                                    .flat_map_iter(|i| {
                                        f.index_axis(nd::Axis(0), *i)
                                            .iter()
                                            .cloned()
                                            .collect::<Vec<f64>>()
                                    })
                                    .collect::<Vec<f64>>(),
                            )
                            .unwrap();
                            (n.clone(), frows.into_shared())
                        })
                        .collect(),
                ),
                false => None,
            };
            match &self.element_blocks[t] {
                ElementBlockBase {
                    connectivity: ConnectivityBase::Regular(arr),
                    ..
                } => {
                    let shape = (block.len(), arr.ncols());
                    let conn: nd::Array2<usize> = nd::Array::from_shape_vec(
                        shape,
                        block
                            .par_iter()
                            .flat_map_iter(|i| arr.row(*i).iter().cloned().collect::<Vec<usize>>())
                            .collect::<Vec<usize>>(),
                    )
                    .unwrap();
                    extracted.add_regular_block(*t, conn.into_shared(), fields);
                }
                ElementBlockBase {
                    connectivity: ConnectivityBase::Poly(conn),
                    ..
                } => {
                    let mut new_conn = IndirectIndexOwned::default();
                    for i in block {
                        new_conn.push(&conn[*i]);
                    }
                    extracted.add_poly_block(
                        *t,
                        new_conn.data.into_shared(),
                        new_conn.offsets.into_shared(),
                        fields,
                    );
                }
            };
        }
        if with_fields && let Some(node_block) = &self.node_block {
            extracted.node_block = Some(node_block.clone());
            extracted.retain_node_support();
        }
        extracted
    }

    /// Serial implementation of [`UMesh::extract`].
    #[cfg(not(feature = "rayon"))]
    fn extract_impl(&self, ids: &ElementIds, with_fields: bool) -> UMesh {
        let mut extracted = UMesh::new(self.coords.clone());

        for (t, block) in ids.iter_blocks() {
            if !self.element_blocks.contains_key(t) {
                continue;
            }
            let fields = &self.element_blocks[t].fields;
            let fields = match with_fields {
                true => Some(
                    fields
                        .iter()
                        .map(|(n, f)| {
                            (
                                n.clone(),
                                f.select(nd::Axis(0), block.as_slice()).into_shared(),
                            )
                        })
                        .collect(),
                ),
                false => None,
            };
            match &self.element_blocks[t] {
                ElementBlockBase {
                    connectivity: ConnectivityBase::Regular(arr),
                    ..
                } => extracted.add_regular_block(
                    *t,
                    arr.select(nd::Axis(0), block.as_slice()).into_shared(),
                    fields,
                ),
                ElementBlockBase {
                    connectivity: ConnectivityBase::Poly(conn),
                    ..
                } => {
                    let mut new_conn = IndirectIndexOwned::default();
                    for i in block {
                        new_conn.push(&conn[*i]);
                    }
                    extracted.add_poly_block(
                        *t,
                        new_conn.data.into_shared(),
                        new_conn.offsets.into_shared(),
                        fields,
                    )
                }
            };
        }
        if with_fields && let Some(node_block) = &self.node_block {
            extracted.node_block = Some(node_block.clone());
            extracted.retain_node_support();
        }
        extracted
    }

    /// This method is used to replace elements in the current mesh with another mesh, producing a
    /// new mesh. The number of elements in ElementIds must be the number of elements in the
    /// replace_mesh. With this method new nodes cannot be added into poly elements (all elements
    /// must keep the same number of nodes).
    ///
    /// If you want to change the number of elements or the number of nodes in a mesh, please use
    /// delete and add.
    ///
    /// Please mind what you are doing, this method wont check for mesh consistency.
    ///
    /// If a node support exists, it is trimmed to the nodes that remain in use
    /// (or dropped when the replacement introduces unsupported nodes).
    pub fn replace(mut self, ids: &ElementIds, replace_mesh: UMeshView) -> UMesh {
        for new_elem in replace_mesh.elements() {
            let old_eid = ElementId::new(
                new_elem.element_type(),
                ids.get(&new_elem.element_type()).unwrap()[new_elem.index()],
            );
            let element = self.element_mut(old_eid);
            element.connectivity.copy_from_slice(new_elem.connectivity);
            // Note: family is not directly copyable since it's an implementation detail.
            // The replace operation preserves the original family assignment.
        }
        self.repair_node_support();
        self
    }

    /// Returns a mutable view of the element with the given ID.
    pub fn element_mut(&mut self, id: ElementId) -> ElementMut<'_> {
        self.element_blocks
            .get_mut(&id.element_type())
            .unwrap()
            .get_mut(id.index(), self.coords.view())
    }

    /// Merges another mesh into this one, replacing blocks of the same dimensions.
    ///
    /// Returns the old blocks that were replaced, or `None` if no blocks were replaced.
    ///
    /// A node support from `other` is adopted when it covers the merged mesh;
    /// otherwise the support is dropped.
    pub fn update(&mut self, mut other: Self) -> Option<Self> {
        let target_dims = other
            .element_types()
            .map(|et| et.dimension())
            .collect::<FxHashSet<_>>();
        let old_types: Vec<_> = self
            .element_types()
            .filter(|e| target_dims.contains(&e.dimension()))
            .cloned()
            .collect();
        let new_elems: Vec<_> = other.element_types().cloned().collect();
        let old_mesh = if old_types.is_empty() {
            None
        } else {
            let mut old_mesh = Self::new(self.coords.clone());
            for et in old_types {
                let block = self.element_blocks.remove(&et).unwrap();
                old_mesh.element_blocks.insert(et, block);
            }
            Some(old_mesh)
        };
        for et in new_elems {
            let block = other.element_blocks.remove(&et).unwrap();
            self.element_blocks.insert(et, block);
        }
        if other.node_block.is_some() {
            self.node_block = other.node_block.take();
        }
        self.repair_node_support();
        old_mesh
    }

    // ==================== Group Operations ====================

    /// Add elements to a group. Automatically refines families.
    pub fn add_to_group(&mut self, group: &str, element_ids: &ElementIds) {
        for (et, indices) in element_ids.iter_blocks() {
            if let Some(block) = self.element_blocks.get_mut(et) {
                block.add_to_group_internal(group, indices);
            }
        }
    }

    /// Remove elements from a group. Automatically refines families.
    pub fn remove_from_group(&mut self, group: &str, element_ids: &ElementIds) {
        for (et, indices) in element_ids.iter_blocks() {
            if let Some(block) = self.element_blocks.get_mut(et) {
                block.remove_from_group_internal(group, indices);
            }
        }
    }

    /// Set multiple groups at once. Replaces all group definitions with the
    /// provided map. Runs in linear time in the number of elements and group
    /// memberships.
    pub fn set_groups(&mut self, groups: BTreeMap<String, ElementIds>) {
        // Convert ElementIds to per-block Vec<usize> maps.
        let mut per_block_groups: BTreeMap<ElementType, BTreeMap<String, Vec<usize>>> =
            BTreeMap::new();

        for (group_name, element_ids) in groups {
            for (et, indices) in element_ids.iter_blocks() {
                per_block_groups
                    .entry(*et)
                    .or_default()
                    .entry(group_name.clone())
                    .or_default()
                    .extend(indices.iter().cloned());
            }
        }

        // Apply to every block; blocks absent from the map are cleared.
        for (et, block) in self.element_blocks.iter_mut() {
            block.set_groups_internal(per_block_groups.remove(et).unwrap_or_default());
        }
    }

    /// Delete a group entirely.
    pub fn delete_group(&mut self, group: &str) {
        for block in self.element_blocks.values_mut() {
            block.delete_group_internal(group);
        }
    }

    /// Rename a group. If `new_name` already exists, its membership is replaced
    /// by the renamed group's membership.
    pub fn rename_group(&mut self, old_name: &str, new_name: &str) {
        for block in self.element_blocks.values_mut() {
            block.rename_group_internal(old_name, new_name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{ArcGroups, ElementType};
    use crate::mesh_examples as me;

    #[test]
    fn test_umesh_creation() {
        let mesh = me::make_mesh_3d_seg2();
        assert_eq!(mesh.coords.shape(), &[3, 1]);
        assert_eq!(mesh.element_blocks.len(), 1);
        assert!(mesh.element_blocks.contains_key(&ElementType::SEG2));
    }

    /// `add_regular_block` / `add_poly_block` document a replacement of an existing
    /// block of the same element type.
    #[test]
    fn test_add_block_replaces_existing_block() {
        use ndarray as nd;

        let mut mesh =
            UMesh::new(nd::arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]).into_shared());
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).to_shared(),
            None,
        );
        assert_eq!(mesh.num_elements_of_dim(Dimension::D2), 1);
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3], [1, 2, 3, 0]]).to_shared(),
            None,
        );
        assert_eq!(mesh.num_elements_of_dim(Dimension::D2), 2);

        let mut poly = UMesh::new(mesh.coords().to_shared());
        poly.add_poly_block(
            ElementType::PGON,
            nd::arr1(&[0, 1, 2, 3]).to_shared(),
            nd::arr1(&[4]).to_shared(),
            None,
        );
        poly.add_poly_block(
            ElementType::PGON,
            nd::arr1(&[0, 1, 2, 3, 0]).to_shared(),
            nd::arr1(&[5]).to_shared(),
            None,
        );
        assert_eq!(poly.num_elements_of_dim(Dimension::D2), 1);
    }
    #[test]
    fn test_umesh_element_iteration() {
        let mesh = me::make_mesh_2d_multi();

        let elements: Vec<Element> = mesh.elements().collect();
        assert_eq!(elements.len(), 4);
        assert_eq!(elements[0].element_type, ElementType::SEG2);
        assert_eq!(elements[0].connectivity, &[0, 1]);
        assert_eq!(elements[1].element_type, ElementType::SEG2);
        assert_eq!(elements[1].connectivity, &[1, 3]);
        assert_eq!(elements[2].element_type, ElementType::QUAD4);
        assert_eq!(elements[2].connectivity, &[0, 1, 3, 2]);
        assert_eq!(elements[3].element_type, ElementType::PGON);
        assert_eq!(elements[3].connectivity, &[0, 1, 4, 3, 2]);
    }
    // #[test]
    // fn test_umesh_element_block_addition() {
    //     let mut mesh = make_test_2d_mesh();
    //     assert_eq!(mesh.element_blocks().len(), 1);
    //     assert!(mesh.element_blocks().contains_key(&ElementType::QUAD4));

    //     mesh.add_element(
    //         ElementType::TRI3,
    //         &[0, 1, 2],
    //         Some(0),
    //         Some(BTreeMap::new()),
    //     );
    //     assert_eq!(mesh.element_blocks().len(), 2);
    //     assert!(mesh.element_blocks().contains_key(&ElementType::TRI3));
    // }
    #[test]
    fn test_umesh_element_retrieval() {
        let mesh = me::make_mesh_2d_multi();
        let element = mesh.element(ElementId::new(ElementType::QUAD4, 0));
        assert_eq!(element.element_type, ElementType::QUAD4);
        assert_eq!(element.connectivity, &[0, 1, 3, 2]);
    }
    // #[test]
    // fn test_umesh_extract_mesh() {
    //     let mesh = make_test_2d_mesh();
    //     let ids = vec![ElementId::new(ElementType::QUAD4, 0)];
    //     let sub_mesh = mesh.extract(&ids);
    //     assert_eq!(sub_mesh.element_blocks().len(), 1);
    //     assert!(sub_mesh.element_blocks().contains_key(&ElementType::QUAD4));
    //     assert_eq!(sub_mesh.coords().shape(), &[4, 2]);
    // }

    #[test]
    fn test_remove_unused_coords() {
        use std::sync::Arc;

        let coords = nd::Array2::from_shape_vec(
            (5, 2),
            vec![
                10.0, 10.0, // unused
                0.0, 0.0, // -> 0
                20.0, 20.0, // unused
                1.0, 0.0, // -> 1
                0.0, 1.0, // -> 2
            ],
        )
        .unwrap();
        let connectivity =
            Connectivity::new_regular(nd::arr2(&[[1, 3, 4], [3, 4, 1]]).into_shared());
        let fields = BTreeMap::from([(
            "tag".to_string(),
            nd::array![[1.0, 2.0], [3.0, 4.0]].into_dyn().into_shared(),
        )]);
        let families = nd::array![7usize, 8].into_shared();
        let groups = ArcGroups(Arc::new(BTreeMap::from([(
            "left".to_string(),
            BTreeSet::from([0usize]),
        )])));
        let mut mesh = UMesh::new(coords.into_shared());
        mesh.insert_block(ElementBlock::new_with_metadata(
            ElementType::TRI3,
            connectivity,
            families,
            fields,
            groups,
        ));

        let compacted = mesh.remove_unused_coords();

        assert_eq!(
            compacted.coords(),
            nd::arr2(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        );
        let element = compacted.element(ElementId::new(ElementType::TRI3, 0));
        assert_eq!(element.connectivity, &[0, 1, 2]);
        let block = compacted.block(ElementType::TRI3).unwrap();
        assert_eq!(block.families(), nd::array![7, 8].view());
        assert_eq!(
            block.fields["tag"],
            nd::array![[1.0, 2.0], [3.0, 4.0]].into_dyn()
        );
        assert!(block.groups()["left"].contains(&0));
    }

    #[test]
    fn test_remove_unused_coords_poly() {
        let coords = nd::arr2(&[
            [10.0, 10.0],
            [0.0, 0.0],
            [20.0, 20.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ]);
        let mut mesh = UMesh::new(coords.into_shared());
        mesh.add_poly_block(
            ElementType::PGON,
            nd::arr1(&[1, 3, 4, 5]).into_shared(),
            nd::arr1(&[4]).into_shared(),
            None,
        );

        let compacted = mesh.remove_unused_coords();

        let element = compacted.element(ElementId::new(ElementType::PGON, 0));
        assert_eq!(element.connectivity, &[0, 1, 2, 3]);
        assert_eq!(
            compacted.coords(),
            nd::arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        );
    }

    #[test]
    fn test_umesh_view() {
        let mesh = me::make_imesh_3d(40);
        mesh.view();
    }

    #[test]
    fn test_node_fields_basic() {
        use ndarray as nd;

        let mut mesh = me::make_mesh_2d_quad();
        assert!(mesh.node_fields().next().is_none());

        // A rejected first write must not leave an empty support behind.
        assert!(
            mesh.set_node_field(
                "bad",
                nd::Array2::<f64>::zeros((3, 1)).into_dyn().into_shared(),
            )
            .is_err()
        );
        assert!(mesh.node_block_ids().is_none());

        mesh.set_node_field(
            "T",
            nd::array![[1.0], [2.0], [3.0], [4.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        let field = mesh.node_field("T").unwrap();
        assert_eq!(
            field.values,
            nd::array![[1.0], [2.0], [3.0], [4.0]].into_dyn().view()
        );

        // Auto-created support covers all nodes.
        assert_eq!(mesh.num_nodes(), 4);

        // Generic geometric fields are unaffected.
        assert!(!mesh.fields().any(|(name, _)| name == "T"));
        mesh.validate_structure().unwrap();

        assert!(mesh.remove_node_field("T").is_some());
        assert!(mesh.node_field("T").is_none());
    }

    #[test]
    fn test_node_fields_remove_unused_coords() {
        use ndarray as nd;

        let coords = nd::arr2(&[
            [10.0, 10.0],
            [0.0, 0.0],
            [20.0, 20.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ]);
        let mut mesh = UMesh::new(coords.into_shared());
        mesh.add_regular_block(
            ElementType::TRI3,
            nd::arr2(&[[1, 3, 4]]).into_shared(),
            None,
        );
        mesh.set_node_field(
            "T",
            nd::array![[2.0], [4.0], [5.0]].into_dyn().into_shared(),
        )
        .unwrap();

        let compacted = mesh.remove_unused_coords();
        assert_eq!(compacted.coords().nrows(), 3);
        assert_eq!(
            compacted.node_field("T").unwrap().values,
            nd::array![[2.0], [4.0], [5.0]].into_dyn().view()
        );
        compacted.validate_structure().unwrap();
    }

    #[test]
    fn test_node_support_is_used_nodes_and_drops_with_last_field() {
        use ndarray as nd;

        let coords = nd::arr2(&[
            [10.0, 10.0],
            [0.0, 0.0],
            [20.0, 20.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ]);
        let mut mesh = UMesh::new(coords.into_shared());
        mesh.add_regular_block(
            ElementType::TRI3,
            nd::arr2(&[[1, 3, 4]]).into_shared(),
            None,
        );
        mesh.set_node_field(
            "T",
            nd::array![[2.0], [4.0], [5.0]].into_dyn().into_shared(),
        )
        .unwrap();

        assert_eq!(mesh.node_block_ids().unwrap().to_vec(), vec![1, 3, 4]);
        assert_eq!(mesh.used_nodes(), vec![1, 3, 4]);
        mesh.validate_structure().unwrap();

        // The support is purely derived from the fields: removing the last one
        // drops it instead of leaving an empty block behind.
        assert!(mesh.remove_node_field("T").is_some());
        assert!(mesh.node_block_ids().is_none());
    }

    #[test]
    fn test_extract_retains_filtered_node_support() {
        use ndarray as nd;

        let coords = nd::arr2(&[
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [2.0, 1.0],
        ]);
        let mut mesh = UMesh::new(coords.into_shared());
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3], [1, 4, 5, 2]]).into_shared(),
            None,
        );
        mesh.set_node_field(
            "T",
            nd::array![[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();

        let mut ids = crate::mesh::ElementIds::new();
        ids.add(ElementType::QUAD4, 1);
        let extracted = mesh.extract(&ids, true);

        assert_eq!(
            extracted.node_block_ids().unwrap().to_vec(),
            vec![1, 2, 4, 5]
        );
        assert_eq!(
            extracted.node_field("T").unwrap().values,
            nd::array![[1.0], [2.0], [4.0], [5.0]].into_dyn().view()
        );
        extracted.validate_structure().unwrap();

        let bare = mesh.extract(&ids, false);
        assert!(bare.node_block_ids().is_none());
    }

    #[test]
    fn test_lower_dim_block_keeps_node_support() {
        use ndarray as nd;

        let mut mesh =
            UMesh::new(nd::arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]).into_shared());
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).into_shared(),
            None,
        );
        mesh.set_node_field("T", nd::array![1.0, 2.0, 3.0, 4.0].into_dyn().into_shared())
            .unwrap();

        // A lower-dimensional block that only reuses supported nodes must not
        // drop the node fields.
        mesh.add_regular_block(
            ElementType::SEG2,
            nd::arr2(&[[0, 1], [1, 2]]).into_shared(),
            None,
        );

        assert_eq!(mesh.node_block_ids().unwrap().to_vec(), vec![0, 1, 2, 3]);
        assert_eq!(
            mesh.node_field("T").unwrap().values,
            nd::array![1.0, 2.0, 3.0, 4.0].into_dyn().view()
        );
        mesh.validate_structure().unwrap();
    }

    #[test]
    fn test_topology_mutations_drop_unsupported_node_support() {
        use ndarray as nd;

        let coords = nd::arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 2.0]]);
        let mut mesh = UMesh::new(coords.clone().into_shared());
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).into_shared(),
            None,
        );
        mesh.set_node_field("T", nd::array![1.0, 2.0, 3.0, 4.0].into_dyn().into_shared())
            .unwrap();

        // A new top-dimensional block using an unsupported node has no value
        // for that node: the whole support is dropped.
        mesh.add_regular_block(
            ElementType::TRI3,
            nd::arr2(&[[0, 1, 4]]).into_shared(),
            None,
        );
        assert!(mesh.node_block_ids().is_none());
        mesh.validate_structure().unwrap();

        let mut mesh = UMesh::new(coords.clone().into_shared());
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).into_shared(),
            None,
        );
        mesh.set_node_field("T", nd::array![1.0, 2.0, 3.0, 4.0].into_dyn().into_shared())
            .unwrap();

        // Same rule for a lower-dimensional block that introduces a node.
        mesh.add_regular_block(ElementType::SEG2, nd::arr2(&[[0, 4]]).into_shared(), None);
        assert!(mesh.node_block_ids().is_none());
        mesh.validate_structure().unwrap();
    }

    #[test]
    fn test_add_element_checks_node_support() {
        use ndarray as nd;

        let coords = nd::arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 2.0]]);
        let mut mesh = UMesh::new(coords.into_shared());
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).into_shared(),
            None,
        );
        mesh.set_node_field("T", nd::array![1.0, 2.0, 3.0, 4.0].into_dyn().into_shared())
            .unwrap();

        mesh.add_element(ElementType::SEG2, &[0, 1], None);
        assert_eq!(mesh.node_block_ids().unwrap().to_vec(), vec![0, 1, 2, 3]);

        mesh.add_element(ElementType::SEG2, &[0, 4], None);
        assert!(mesh.node_block_ids().is_none());
        mesh.validate_structure().unwrap();
    }

    #[test]
    fn test_replacing_block_filters_node_support() {
        use ndarray as nd;

        let coords = nd::arr2(&[
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [3.0, 1.0],
            [2.0, 1.0],
        ]);
        let mut mesh = UMesh::new(coords.into_shared());
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3], [4, 5, 6, 7]]).into_shared(),
            None,
        );
        mesh.set_node_field(
            "T",
            nd::array![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();

        // Replacing the block with a subset of the nodes trims the support and
        // keeps the values of the surviving nodes.
        mesh.add_regular_block(
            ElementType::QUAD4,
            nd::arr2(&[[0, 1, 2, 3]]).into_shared(),
            None,
        );
        assert_eq!(mesh.node_block_ids().unwrap().to_vec(), vec![0, 1, 2, 3]);
        assert_eq!(
            mesh.node_field("T").unwrap().values,
            nd::array![0.0, 1.0, 2.0, 3.0].into_dyn().view()
        );
        mesh.validate_structure().unwrap();
    }

    #[test]
    fn test_node_fields_view_propagation() {
        use ndarray as nd;

        let mut mesh = me::make_mesh_2d_quad();
        mesh.set_node_field(
            "T",
            nd::array![[1.0], [2.0], [3.0], [4.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        let view = mesh.view();
        assert_eq!(
            view.node_field("T").unwrap().values,
            nd::array![[1.0], [2.0], [3.0], [4.0]].into_dyn().view()
        );
        let owned = view.to_shared();
        assert!(owned.node_field("T").is_some());
    }

    #[test]
    fn test_node_field_at() {
        use ndarray as nd;

        let mut mesh = me::make_mesh_2d_quad();
        mesh.set_node_field(
            "T",
            nd::array![[1.0], [2.0], [3.0], [4.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        assert_eq!(mesh.node_field_at("T", 2).unwrap()[[0]], 3.0);
        assert!(mesh.node_field_at("T", 99).is_none());
        assert!(mesh.node_field_at("missing", 0).is_none());
    }

    #[test]
    fn test_node_fields_serde_round_trip() {
        use ndarray as nd;

        let mut mesh = me::make_mesh_2d_quad();
        mesh.set_node_field(
            "T",
            nd::array![[1.0], [2.0], [3.0], [4.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        let json = serde_json::to_string(&mesh).unwrap();
        let restored: UMesh = serde_json::from_str(&json).unwrap();
        assert!(restored.node_field("T").is_some());
    }
}

#[cfg(feature = "rayon")]
#[cfg(test)]
mod par_tests {
    use super::*;
    use crate::mesh::ElementIds;
    use crate::mesh_examples as me;
    use crate::tools::Measurable;
    use crate::tools::MeshSelect;
    use crate::tools::selector::selection::circle;

    #[test]
    fn test_extract_parallel_matches_serial_selection() {
        // The parallel extract leg (gather rows + reconstruct blocks in order) must produce the
        // exact same connectivity and field blocks as the serial `arr.select(Axis(0), ...)` path.
        let mut mesh = me::make_imesh_2d(6);
        mesh.measure_update("M", None);
        let eids: ElementIds = mesh.select_ids(circle([0.5, 0.5], 0.3), None).unwrap();
        let extracted = mesh.extract(&eids, true);

        for (et, indices) in &eids.0 {
            let src = &mesh.element_blocks[et];
            let ElementBlockBase {
                connectivity: ConnectivityBase::Regular(arr),
                fields,
                ..
            } = src
            else {
                unreachable!()
            };
            let expected_conn = arr.select(nd::Axis(0), indices.as_slice());
            let ElementBlockBase {
                connectivity: ConnectivityBase::Regular(out_conn),
                fields: out_fields,
                ..
            } = &extracted.element_blocks[et]
            else {
                unreachable!()
            };
            assert_eq!(out_conn, &expected_conn);
            for (name, f) in fields {
                let expected_field = f.select(nd::Axis(0), indices.as_slice());
                assert_eq!(out_fields.get(name).unwrap(), &expected_field.to_owned());
            }
        }
        // The extracted mesh keeps all coordinates (extract never removes coordinates).
        assert_eq!(extracted.coords.shape(), mesh.coords.shape());
    }
}

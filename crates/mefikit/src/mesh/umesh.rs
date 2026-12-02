use crate::mesh::{ElementLike, FieldBase, FieldView, NodeFieldView};
use crate::tools::fieldexpr::{Evaluable, FieldExpr};

use super::dimension::Dimension;
use super::element::{Element, ElementId, ElementMut, ElementType, Regularity};
use super::element_ids::ElementIds;
use super::indirect_index::IndirectIndexOwned;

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
    pub(crate) field_nodes: Option<ElementBlockBase<C, F, G>>,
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
        view.field_nodes = self.field_nodes.as_ref().map(ElementBlockBase::view);
        view
    }

    /// Returns a view of the coordinates array.
    pub fn coords(&self) -> nd::ArrayView2<'_, f64> {
        self.coords.view()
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
    /// geometric element and does not appear in [`Self::blocks`].
    pub fn field_nodes(&self) -> Option<&ElementBlockBase<C, F, G>> {
        self.field_nodes.as_ref()
    }

    /// Returns a mutable reference to the node-support block, when present.
    ///
    /// Mutating the block directly bypasses the support and field-shape checks;
    /// call [`Self::validate_field_nodes`] afterwards.
    pub fn field_nodes_mut(&mut self) -> Option<&mut ElementBlockBase<C, F, G>> {
        self.field_nodes.as_mut()
    }

    /// Returns the node ids of the node-support block, in support order.
    pub fn field_node_ids(&self) -> Option<nd::ArrayView1<'_, usize>> {
        let block = self.field_nodes.as_ref()?;
        match &block.connectivity {
            ConnectivityBase::Regular(connectivity) if connectivity.ncols() == 1 => {
                Some(connectivity.column(0))
            }
            _ => None,
        }
    }

    /// Returns the names of the fields carried by the node-support block.
    pub fn node_field_names(&self) -> Vec<String> {
        self.field_nodes
            .as_ref()
            .map(|block| block.fields.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns a node field together with its support ids.
    ///
    /// `values[i]` corresponds to `ids[i]`, not to `coords[i]`.
    pub fn node_field<'a>(&'a self, name: &str) -> Option<NodeFieldView<'a>> {
        let block = self.field_nodes.as_ref()?;
        let values = block.fields.get(name)?.view();
        let ids = self.field_node_ids()?;
        Some(NodeFieldView { ids, values })
    }

    /// Iterates over the node fields as `(name, view)` pairs.
    pub fn node_fields<'a>(&'a self) -> impl Iterator<Item = (String, NodeFieldView<'a>)> {
        let names = self.node_field_names();
        names
            .into_iter()
            .filter_map(move |name| self.node_field(&name).map(|view| (name, view)))
    }

    /// Checks the node-support block against its invariants and the mesh geometry.
    ///
    /// The support must be a regular `VERTEX` connectivity with one unique,
    /// ascending node id per cell. Every node of the highest-dimensional
    /// geometric elements must belong to the support. Fields must have one value
    /// row per support node.
    pub(crate) fn validate_field_nodes(&self) -> Result<(), String> {
        let Some(block) = self.field_nodes.as_ref() else {
            return Ok(());
        };
        if block.cell_type != ElementType::VERTEX {
            return Err(format!(
                "the node-support block must be VERTEX, got {:?}.",
                block.cell_type
            ));
        }
        let ConnectivityBase::Regular(connectivity) = &block.connectivity else {
            return Err("the node-support connectivity must be regular.".to_string());
        };
        if connectivity.ncols() != 1 {
            return Err(format!(
                "the node-support connectivity must have one node per cell, got {}.",
                connectivity.ncols()
            ));
        }
        if block.families().len() != block.len() {
            return Err(format!(
                "the node-support block has {} cells but {} family entries.",
                block.len(),
                block.families().len()
            ));
        }
        let mut previous = None;
        for (index, &node) in connectivity.column(0).iter().enumerate() {
            if node >= self.coords.nrows() {
                return Err(format!(
                    "Node support entry {index} references node {node}, but the mesh has {} \
                     nodes.",
                    self.coords.nrows()
                ));
            }
            match previous {
                Some(previous) if node <= previous => {
                    return Err(format!(
                        "Node support ids must be unique and sorted ascending; entry {index} is \
                         {node} after {previous}."
                    ));
                }
                _ => previous = Some(node),
            }
        }
        for (name, field) in &block.fields {
            if field.ndim() == 0 || field.shape()[0] != block.len() {
                return Err(format!(
                    "Node field '{name}' has shape {:?} for {} support nodes.",
                    field.shape(),
                    block.len()
                ));
            }
        }

        if let Some((dimension, nodes)) = self.top_dimension_nodes() {
            let support: BTreeSet<usize> = connectivity.column(0).iter().copied().collect();
            if let Some(&node) = nodes.iter().find(|node| !support.contains(node)) {
                return Err(format!(
                    "Node support does not cover node {node} of the highest-dimensional \
                     ({dimension:?}) geometric elements."
                ));
            }
        }
        Ok(())
    }

    /// Returns the set of nodes referenced by the highest-dimensional geometric
    /// blocks, or `None` when the mesh has no geometric block.
    fn top_dimension_nodes(&self) -> Option<(Dimension, BTreeSet<usize>)> {
        let dimension = self
            .element_blocks
            .keys()
            .map(ElementType::dimension)
            .max()?;
        let mut nodes = BTreeSet::new();
        for block in self
            .element_blocks
            .values()
            .filter(|block| block.cell_type.dimension() == dimension)
        {
            for cell in block.connectivity.iter() {
                nodes.extend(cell.iter().copied().filter(|&node| node != usize::MAX));
            }
        }
        Some((dimension, nodes))
    }

    /// Returns a new mesh with only the coordinates referenced by elements.
    ///
    /// Connectivity is renumbered onto the compact coordinate indices. Fields, groups and
    /// families are carried over unchanged.
    pub fn remove_unused_coords(&self) -> UMesh {
        let mut used_nodes = self.used_nodes();
        if let Some(ids) = self.field_node_ids() {
            used_nodes.extend(ids.iter().copied());
            used_nodes.sort_unstable();
            used_nodes.dedup();
        }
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
        if let Some(block) = &self.field_nodes {
            let ConnectivityBase::Regular(connectivity) = &block.connectivity else {
                unreachable!("field_nodes connectivity is validated before compaction");
            };
            let fields = block
                .fields
                .iter()
                .map(|(name, field)| (name.clone(), field.to_owned().into_shared()))
                .collect();
            result.field_nodes = Some(ElementBlock::new_with_metadata(
                ElementType::VERTEX,
                Connectivity::new_regular(connectivity.mapv(remap).into_shared()),
                block.families().to_owned().into_shared(),
                fields,
                block.arc_groups().clone(),
            ));
        }
        result.sort_field_nodes();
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
            field_nodes: None,
        }
    }

    /// Returns an owned copy of the node-support block, if present.
    pub(crate) fn clone_field_nodes(&self) -> Option<ElementBlock> {
        self.field_nodes.as_ref().map(clone_block)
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
        if let Some(field_nodes) = self.field_nodes.as_ref()
            && selected.is_none()
        {
            umesh.field_nodes = Some(clone_block(field_nodes));
            umesh.sort_field_nodes();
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
            field_nodes: None,
        }
    }

    /// Creates or replaces the node-support block from explicit node ids.
    ///
    /// Ids must be unique, sorted ascending and reference an existing
    /// coordinate row. Replacing the block clears all existing node fields;
    /// node fields are therefore never silently reinterpreted on a new support.
    /// Call [`Self::validate_field_nodes`] or [`Self::validate_structure`] to
    /// check the coverage rule.
    pub fn set_field_nodes(&mut self, mut ids: Vec<usize>) -> Result<(), String> {
        ids.sort_unstable();
        if ids.windows(2).any(|w| w[0] == w[1]) {
            return Err("Node support ids must be unique.".to_string());
        }
        if let Some(&node) = ids.iter().find(|&&node| node >= self.coords.nrows()) {
            return Err(format!(
                "Node support references node {node}, but the mesh has {} nodes.",
                self.coords.nrows()
            ));
        }
        let n = ids.len();
        let connectivity =
            nd::Array2::from_shape_vec((n, 1), ids).map_err(|error| error.to_string())?;
        let block =
            ElementBlock::new_regular(ElementType::VERTEX, connectivity.into_shared(), None, None);
        let old = self.field_nodes.take();
        self.field_nodes = Some(block);
        if let Err(error) = self.validate_field_nodes() {
            self.field_nodes = old;
            return Err(error);
        }
        Ok(())
    }

    /// Removes the node-support block and every node field it carries.
    pub fn remove_field_nodes(&mut self) {
        self.field_nodes = None;
    }

    /// Replaces the node-support block without validating it.
    ///
    /// Used by topology-preserving tools that already maintain the support
    /// invariants.
    pub(crate) fn set_field_nodes_block(&mut self, block: ElementBlock) {
        self.field_nodes = Some(block);
        self.sort_field_nodes();
    }

    /// Sets a node field on the existing node support.
    ///
    /// Returns an error when the mesh has no node support or when the first
    /// axis of `values` does not match the support size. The support is never
    /// created implicitly: its coverage must be chosen explicitly with
    /// [`Self::set_field_nodes`].
    pub fn set_node_field(&mut self, name: &str, values: nd::ArcArrayD<f64>) -> Result<(), String> {
        if name.is_empty() {
            return Err("a node field name may not be empty.".to_string());
        }
        let values = values.into_dyn();
        let block = self.field_nodes.as_mut().ok_or_else(|| {
            "the mesh has no node support; call set_field_nodes first.".to_string()
        })?;
        if values.ndim() == 0 || values.shape()[0] != block.len() {
            return Err(format!(
                "Node field '{name}' has shape {:?} but the node support has {} nodes.",
                values.shape(),
                block.len()
            ));
        }
        let previous = block.fields.insert(name.to_string(), values);
        let _ = block;
        if let Err(error) = self.validate_field_nodes() {
            let block = self.field_nodes.as_mut().unwrap();
            if let Some(previous) = previous {
                block.fields.insert(name.to_string(), previous);
            } else {
                block.fields.remove(name);
            }
            return Err(error);
        }
        Ok(())
    }

    /// Removes a node field, returning it when it existed.
    pub fn remove_node_field(&mut self, name: &str) -> Option<nd::ArcArrayD<f64>> {
        self.field_nodes.as_mut()?.fields.remove(name)
    }

    /// Evaluates and stores a node field, returning the previous value if any.
    pub fn update_node_field(
        &mut self,
        name: &str,
        values: nd::ArcArrayD<f64>,
    ) -> Option<nd::ArcArrayD<f64>> {
        let previous = self.remove_node_field(name);
        if self.set_node_field(name, values).is_err() {
            if let Some(prev) = previous.clone() {
                let _ = self.set_node_field(name, prev);
            }
            return None;
        }
        previous
    }

    /// Sorts the node-support block by node id (ascending).
    ///
    /// Permutation is applied to the connectivity, families, fields and groups,
    /// so the support invariants are preserved. Use this after manually editing
    /// the block through [`Self::field_nodes_mut`].
    pub(crate) fn sort_field_nodes(&mut self) {
        let Some(block) = self.field_nodes.take() else {
            return;
        };
        let Connectivity::Regular(conn) = &block.connectivity else {
            self.field_nodes = Some(block);
            return;
        };
        if conn.ncols() != 1 {
            self.field_nodes = Some(block);
            return;
        }
        let ids: Vec<usize> = conn.column(0).to_vec();
        let n = ids.len();
        if n == 0 || ids.windows(2).all(|w| w[0] < w[1]) {
            self.field_nodes = Some(block);
            return;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| ids[i]);

        let new_ids: Vec<usize> = order.iter().map(|&i| ids[i]).collect();
        let new_conn =
            nd::Array2::from_shape_vec((n, 1), new_ids).expect("one node id per support entry");

        let old_fams = block.families().to_vec();
        let new_fams: Vec<usize> = order.iter().map(|&i| old_fams[i]).collect();

        let mut new_fields: BTreeMap<String, nd::ArcArray<f64, nd::IxDyn>> = BTreeMap::new();
        for (name, field) in &block.fields {
            let mut new_shape = field.shape().to_vec();
            new_shape[0] = n;
            let mut new = nd::ArrayD::zeros(nd::IxDyn(&new_shape));
            for (new_i, &old_i) in order.iter().enumerate() {
                new.index_axis_mut(nd::Axis(0), new_i)
                    .assign(&field.index_axis(nd::Axis(0), old_i));
            }
            new_fields.insert(name.clone(), new.into_shared());
        }

        let old_groups = block.groups().clone();
        let mut pos_of_old = vec![0usize; n];
        for (new_i, &old_i) in order.iter().enumerate() {
            pos_of_old[old_i] = new_i;
        }
        let mut new_groups: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
        for (name, gset) in &old_groups {
            let mut newset = BTreeSet::new();
            for &g in gset {
                if g < n {
                    newset.insert(pos_of_old[g]);
                }
            }
            new_groups.insert(name.clone(), newset);
        }

        let new_block = ElementBlock::new_with_metadata(
            block.cell_type,
            Connectivity::new_regular(new_conn.into_shared()),
            nd::Array1::from_vec(new_fams).into_shared(),
            new_fields,
            ArcGroups(Arc::new(new_groups)),
        );
        self.field_nodes = Some(new_block);
    }

    /// Returns the value of node field `name` at a single node, using the sorted
    /// support for O(log n) lookup. Returns `None` when the mesh has no support,
    /// the field is absent, or the node is not in the support.
    pub fn node_field_at<'a>(&'a self, name: &str, node: usize) -> Option<nd::ArrayViewD<'a, f64>> {
        let block = self.field_nodes.as_ref()?;
        let ids = self.field_node_ids()?;
        let idx = ids.as_slice().unwrap().binary_search(&node).ok()?;
        let field = block.fields.get(name)?;
        Some(field.index_axis(nd::Axis(0), idx))
    }

    /// Evaluates a field expression on the node support and returns the result.
    pub fn eval_node_field(&self, expr: FieldExpr) -> nd::ArcArrayD<f64> {
        let ids = self.field_node_ids().expect("mesh has no node support");
        let n = ids.len();
        let coords = self.coords().select(nd::Axis(0), ids.as_slice().unwrap());
        let mut temp = UMesh::new(coords.to_owned().into_shared());
        let conn = nd::Array2::from_shape_vec((n, 1), (0..n).collect()).expect("conn");
        let mut fields_map: BTreeMap<String, nd::ArcArray<f64, nd::IxDyn>> = BTreeMap::new();
        if let Some(block) = self.field_nodes.as_ref() {
            for (name, f) in &block.fields {
                fields_map.insert(name.clone(), f.to_owned().into_shared());
            }
        }
        temp.add_regular_block(ElementType::VERTEX, conn.into_shared(), Some(fields_map));
        let cell_expr = to_cell_expr(expr);
        let view = temp.view();
        let result = cell_expr.evaluate(&view, Some(Dimension::D0));
        let arr = result.0.get(&ElementType::VERTEX).expect("node result");
        arr.to_owned().into_shared()
    }

    /// Evaluates and stores a node field, returning the previous value if any.
    pub fn eval_update_node_field(
        &mut self,
        name: &str,
        expr: FieldExpr,
    ) -> Option<nd::ArcArrayD<f64>> {
        let values = self.eval_node_field(expr);
        let previous = self.remove_node_field(name);
        if self.set_node_field(name, values).is_err() {
            if let Some(prev) = previous.clone() {
                let _ = self.set_node_field(name, prev);
            }
            return None;
        }
        previous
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
        self.validate_field_nodes()?;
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
            field_nodes: self.field_nodes.clone(),
        }
    }

    /// Add a full regular block to the mesh (inplace)
    ///
    /// If the et given already has a block, this block is replaced with the new one.
    /// This method has a low level API to manage a mesh content blockwise.
    pub fn add_regular_block(
        &mut self,
        et: ElementType,
        connectivity: nd::ArcArray2<usize>,
        fields: Option<BTreeMap<String, nd::ArcArray<f64, nd::IxDyn>>>,
    ) {
        // TODO: optionnaly add families and fields
        let block = ElementBlock::new_regular(et, connectivity, None, fields);
        let (key, wrapped) = block.into_entry();
        self.element_blocks.insert(key, wrapped);
    }

    /// Adds a poly (variable-size) element block to the mesh.
    ///
    /// If the element type already has a block, it is replaced.
    pub fn add_poly_block(
        &mut self,
        et: ElementType,
        conn: nd::ArcArray1<usize>,
        offsets: nd::ArcArray1<usize>,
        fields: Option<BTreeMap<String, nd::ArcArray<f64, nd::IxDyn>>>,
    ) {
        let block = ElementBlock::new_poly(et, conn, offsets, None, fields);
        let (key, wrapped) = block.into_entry();
        self.element_blocks.insert(key, wrapped);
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
        if let Some(field_nodes) = &self.field_nodes {
            let mut field_nodes = field_nodes.clone();
            if !with_fields {
                field_nodes.fields.clear();
            }
            extracted.field_nodes = Some(field_nodes);
            extracted.sort_field_nodes();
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
        if let Some(field_nodes) = &self.field_nodes {
            let mut field_nodes = field_nodes.clone();
            if !with_fields {
                field_nodes.fields.clear();
            }
            extracted.field_nodes = Some(field_nodes);
            extracted.sort_field_nodes();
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
        if other.field_nodes.is_some() {
            self.field_nodes = other.field_nodes.take();
        }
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

/// Rewrites `NodeField` references into ordinary `Field` references for
/// evaluation on a temporary vertex mesh.
fn to_cell_expr(expr: FieldExpr) -> FieldExpr {
    match expr {
        FieldExpr::NodeField(name) => FieldExpr::Field(name),
        FieldExpr::BinaryExpr {
            operator,
            left,
            right,
        } => FieldExpr::BinaryExpr {
            operator,
            left: std::sync::Arc::new(to_cell_expr((*left).clone())),
            right: std::sync::Arc::new(to_cell_expr((*right).clone())),
        },
        FieldExpr::UnaryExpr { operator, expr } => FieldExpr::UnaryExpr {
            operator,
            expr: std::sync::Arc::new(to_cell_expr((*expr).clone())),
        },
        FieldExpr::Index(expr, idx) => {
            FieldExpr::Index(std::sync::Arc::new(to_cell_expr((*expr).clone())), idx)
        }
        other => other,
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
    fn test_field_nodes_support_and_fields() {
        use ndarray as nd;

        let mut mesh = me::make_mesh_2d_quad();
        assert!(mesh.field_nodes().is_none());

        mesh.set_field_nodes(vec![0, 1, 2, 3]).unwrap();
        assert_eq!(mesh.field_node_ids().unwrap().to_vec(), vec![0, 1, 2, 3]);
        assert_eq!(
            mesh.field_nodes().unwrap().element_type(),
            ElementType::VERTEX
        );
        // The sidecar is not a geometric block.
        assert!(!mesh.element_types().any(|et| *et == ElementType::VERTEX));
        assert_eq!(mesh.num_elements(), 1);

        mesh.set_node_field(
            "T",
            nd::array![[1.0], [2.0], [3.0], [4.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        let field = mesh.node_field("T").unwrap();
        assert_eq!(field.ids.to_vec(), vec![0, 1, 2, 3]);
        assert_eq!(
            field.values,
            nd::array![[1.0], [2.0], [3.0], [4.0]].into_dyn().view()
        );
        assert_eq!(
            field.to_coordinate_order(4).unwrap(),
            nd::array![[1.0], [2.0], [3.0], [4.0]].into_dyn()
        );

        // Generic geometric fields are unaffected by the node field.
        assert!(!mesh.fields().any(|(name, _)| name == "T"));
        mesh.validate_structure().unwrap();

        assert!(mesh.remove_node_field("T").is_some());
        assert!(mesh.node_field("T").is_none());
        mesh.remove_field_nodes();
        assert!(mesh.field_nodes().is_none());
    }

    #[test]
    fn test_field_nodes_rejects_invalid_support() {
        let mut mesh = me::make_mesh_2d_quad();
        assert!(mesh.set_field_nodes(vec![1, 0]).is_err());
        assert!(mesh.set_field_nodes(vec![0, 0]).is_err());
        assert!(mesh.set_field_nodes(vec![0, 1, 99]).is_err());
        // Missing a top-dimensional node.
        assert!(mesh.set_field_nodes(vec![0, 1, 2]).is_err());
        // Extra support nodes are allowed.
        mesh.set_field_nodes(vec![0, 1, 2, 3]).unwrap();
    }

    #[test]
    fn test_field_nodes_validate_detects_missing_coverage() {
        let mut mesh = me::make_mesh_2d_quad();
        mesh.set_field_nodes(vec![0, 1, 2, 3]).unwrap();
        // Break the coverage invariant behind the API's back to exercise validation.
        mesh.field_nodes.as_mut().unwrap().connectivity =
            Connectivity::new_regular(nd::arr2(&[[0], [1], [2]]).into_shared());
        assert!(mesh.validate_field_nodes().is_err());
    }

    #[test]
    fn test_field_nodes_serde_round_trip() {
        use ndarray as nd;

        let mut mesh = me::make_mesh_2d_quad();
        mesh.set_field_nodes(vec![0, 1, 2, 3]).unwrap();
        mesh.set_node_field(
            "T",
            nd::array![[1.0], [2.0], [3.0], [4.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        let json = serde_json::to_string(&mesh).unwrap();
        let restored: UMesh = serde_json::from_str(&json).unwrap();
        assert_eq!(
            restored.field_node_ids().unwrap().to_vec(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            restored.node_field("T").unwrap().values,
            nd::array![[1.0], [2.0], [3.0], [4.0]].into_dyn().view()
        );

        // Old files without the optional key remain readable.
        let legacy = serde_json::to_string(&me::make_mesh_2d_quad()).unwrap();
        let restored: UMesh = serde_json::from_str(&legacy).unwrap();
        assert!(restored.field_nodes().is_none());
    }

    #[test]
    fn test_field_nodes_view_propagation() {
        use ndarray as nd;

        let mut mesh = me::make_mesh_2d_quad();
        mesh.set_field_nodes(vec![0, 1, 2, 3]).unwrap();
        mesh.set_node_field(
            "T",
            nd::array![[1.0], [2.0], [3.0], [4.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();
        let view = mesh.view();
        assert_eq!(view.field_node_ids().unwrap().to_vec(), vec![0, 1, 2, 3]);
        assert_eq!(
            view.node_field("T").unwrap().values,
            nd::array![[1.0], [2.0], [3.0], [4.0]].into_dyn().view()
        );
        let owned = view.to_shared();
        assert_eq!(owned.field_node_ids().unwrap().to_vec(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_field_nodes_remove_unused_coords() {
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
        mesh.set_field_nodes(vec![1, 3, 4, 5]).unwrap();
        mesh.set_node_field(
            "T",
            nd::array![[1.0], [2.0], [3.0], [4.0]]
                .into_dyn()
                .into_shared(),
        )
        .unwrap();

        let compacted = mesh.remove_unused_coords();
        assert_eq!(compacted.coords().nrows(), 4);
        assert_eq!(
            compacted.field_node_ids().unwrap().to_vec(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            compacted.node_field("T").unwrap().values,
            nd::array![[1.0], [2.0], [3.0], [4.0]].into_dyn().view()
        );
        compacted.validate_structure().unwrap();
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
        let eids: ElementIds = mesh.select_ids(circle([0.5, 0.5], 0.3), None);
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

//! `UMesh` construction and field access for C++.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use cxx::CxxVector;
use ndarray as nd;

use mefikit::mesh::ElementType as CoreElementType;
use mefikit::prelude as mf;

use crate::error::boundary;
use crate::ffi::bridge::{Dimension, ElementType, FieldInfo, TimeSeriesInfo, TimeStepInfo};
use crate::ffi::{Error, UMesh};

/// Number of nodes per element for a regular element type; 0 for poly types.
#[must_use]
pub fn nodes_per_element(element_type: ElementType) -> usize {
    element_type
        .to_core()
        .ok()
        .and_then(|element_type| element_type.num_nodes())
        .unwrap_or(0)
}

/// One element type's share of a field inside a flat value array.
#[derive(Copy, Clone)]
struct Block {
    element_type: ElementType,
    offset: usize,
    len: usize,
}

/// Splits a field array into `(n_elements, n_components)`.
pub(crate) struct FieldComponents;

impl FieldComponents {
    pub(crate) fn of<A, D>(array: &nd::ArrayBase<A, D>) -> (usize, usize)
    where
        A: nd::Data,
        D: nd::Dimension,
    {
        if array.ndim() == 0 {
            (1, 1)
        } else {
            (array.shape()[0], array.shape()[1..].iter().product())
        }
    }
}

/// Sets `name` over every element type of one dimension.
///
/// `element_types` holds one raw `ElementType` discriminant per block, and
/// `values` holds those blocks back to back in the same order. C++ callers
/// should use the `mefikit::set_field` wrapper in the umbrella header.
pub fn set_field(
    mesh: &mut UMesh,
    name: &str,
    element_types: &CxxVector<u8>,
    n_components: usize,
    values: &CxxVector<f64>,
) -> Result<(), Error> {
    let values = values.as_slice();
    let mut blocks = Vec::with_capacity(element_types.len());
    let mut expected = 0;
    for &code in element_types.as_slice() {
        let element_type = ElementType::from_code(code)?;
        let n_elements = mesh.num_elements_of_type(element_type);
        let len = n_elements.checked_mul(n_components).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "field '{name}' on {element_type:?} has {n_elements} elements x \
                 {n_components} components, which overflows"
            ))
        })?;
        blocks.push(Block {
            element_type,
            offset: expected,
            len,
        });
        expected = expected.checked_add(len).ok_or_else(|| {
            Error::InvalidArgument(format!("field '{name}' block range overflows"))
        })?;
    }
    if expected != values.len() {
        return Err(Error::InvalidArgument(format!(
            "field '{name}' was given {} values but its {} blocks hold {expected}",
            values.len(),
            blocks.len()
        )));
    }
    mesh.set_field_blocks(name, &blocks, n_components, values)
}

impl UMesh {
    /// Wraps an owned core mesh.
    pub(crate) fn from_core(mesh: mf::UMesh) -> Self {
        Self { mesh }
    }

    /// Clones a mesh wrapper.
    pub(crate) fn clone_from_ref(other: &Self) -> Self {
        Self {
            mesh: other.mesh.clone(),
        }
    }

    /// Creates an empty mesh from row-major `(n_nodes, space_dim)` coordinates.
    pub fn from_coords(
        coords: &CxxVector<f64>,
        n_nodes: usize,
        space_dim: usize,
    ) -> Result<Box<Self>, Error> {
        if !(1..=3).contains(&space_dim) {
            return Err(Error::InvalidArgument(format!(
                "space_dim must be 1, 2 or 3, got {space_dim}"
            )));
        }
        let expected = n_nodes
            .checked_mul(space_dim)
            .ok_or_else(|| Error::InvalidArgument("coordinate count overflows usize".to_owned()))?;
        if coords.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "coordinates hold {} values but n_nodes * space_dim = {expected}",
                coords.len()
            )));
        }
        let array = nd::Array2::from_shape_vec((n_nodes, space_dim), coords.as_slice().to_vec())?;
        Ok(Box::new(Self {
            mesh: mf::UMesh::new(array.into_shared()),
        }))
    }

    /// Adds a fixed-node-count element block.
    pub fn add_regular_block(
        &mut self,
        element_type: ElementType,
        conn: &CxxVector<usize>,
        n_elements: usize,
    ) -> Result<(), Error> {
        let element_type = element_type.to_core()?;
        let n_nodes = element_type.num_nodes().ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{element_type:?} has a variable node count; use add_poly_block"
            ))
        })?;
        self.reject_duplicate_block(element_type)?;
        let expected = n_elements.checked_mul(n_nodes).ok_or_else(|| {
            Error::InvalidArgument("connectivity size overflows usize".to_owned())
        })?;
        if conn.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "{element_type:?} connectivity holds {} indices but {n_elements} elements x \
                 {n_nodes} nodes = {expected}",
                conn.len()
            )));
        }
        let conn = nd::Array2::from_shape_vec((n_elements, n_nodes), conn.as_slice().to_vec())?;
        self.mesh
            .add_regular_block(element_type, conn.into_shared(), None);
        Ok(())
    }

    /// Adds a variable-node-count element block.
    pub fn add_poly_block(
        &mut self,
        element_type: ElementType,
        conn: &CxxVector<usize>,
        offsets: &CxxVector<usize>,
    ) -> Result<(), Error> {
        let element_type = element_type.to_core()?;
        if element_type.regularity() != mf::Regularity::Poly {
            return Err(Error::InvalidArgument(format!(
                "{element_type:?} has a fixed node count; use add_regular_block"
            )));
        }
        self.reject_duplicate_block(element_type)?;
        if offsets.is_empty() {
            return Err(Error::InvalidArgument(
                "a poly block needs at least one offset".to_owned(),
            ));
        }
        let offsets = offsets.as_slice();
        if offsets[offsets.len() - 1] != conn.len() {
            return Err(Error::InvalidArgument(format!(
                "the last poly offset is {} but the connectivity holds {} indices",
                offsets[offsets.len() - 1],
                conn.len()
            )));
        }
        let conn = nd::Array1::from_vec(conn.as_slice().to_vec()).into_shared();
        let offsets = nd::Array1::from_vec(offsets.to_vec()).into_shared();
        self.mesh.add_poly_block(element_type, conn, offsets, None);
        Ok(())
    }

    /// Checks the mesh is internally consistent.
    pub fn validate_structure(&self) -> Result<(), Error> {
        self.mesh
            .validate_structure()
            .map_err(Error::InvalidArgument)
    }

    /// Reads a mesh; the format follows the file extension.
    pub fn read(path: &str) -> Result<Box<Self>, Error> {
        boundary(|| {
            let mesh = mf::read(Path::new(path))?;
            Ok(Box::new(Self::from_core(mesh)))
        })
    }

    /// Writes the mesh; the format follows the file extension.
    pub fn write(&self, path: &str) -> Result<(), Error> {
        boundary(|| {
            mf::write(Path::new(path), self.mesh.view())?;
            Ok(())
        })
    }

    /// Returns a new mesh with every element wound to the canonical convention.
    ///
    /// The source mesh is unchanged. Element blocks, fields, groups and node fields are
    /// preserved; only the connectivity arrays are rebuilt.
    #[must_use]
    pub fn reorient(&self) -> Box<Self> {
        Box::new(Self::from_core(mf::Reorientable::reorient(&self.mesh)))
    }

    /// Sets a field on a mesh with a single block at its dimension.
    pub fn set_field_uniform(
        &mut self,
        name: &str,
        element_type: ElementType,
        n_components: usize,
        values: &CxxVector<f64>,
    ) -> Result<(), Error> {
        let core_type = element_type.to_core()?;
        if self.mesh.block(core_type).is_none() {
            return Err(Error::InvalidArgument(format!(
                "mesh has no {element_type:?} block"
            )));
        }
        let dimension = core_type.dimension();
        let blocks_at_dim = self
            .mesh
            .element_types()
            .filter(|candidate| candidate.dimension() == dimension)
            .count();
        if blocks_at_dim != 1 {
            return Err(Error::InvalidArgument(format!(
                "set_field_uniform needs a single block at dimension {} but the mesh has \
                 {blocks_at_dim}; use set_field instead",
                u8::from(dimension)
            )));
        }

        let values = values.as_slice();
        let block = Block {
            element_type,
            offset: 0,
            len: values.len(),
        };
        self.set_field_blocks(name, std::slice::from_ref(&block), n_components, values)
    }

    fn set_field_blocks(
        &mut self,
        name: &str,
        blocks: &[Block],
        n_components: usize,
        values: &[f64],
    ) -> Result<(), Error> {
        if name.is_empty() {
            return Err(Error::InvalidArgument(
                "a field name may not be empty".to_owned(),
            ));
        }
        if n_components == 0 {
            return Err(Error::InvalidArgument(format!(
                "field '{name}' declares 0 components"
            )));
        }
        let first = blocks.first().ok_or_else(|| {
            Error::InvalidArgument("set_field needs at least one field block".to_owned())
        })?;
        let dimension = first.element_type.to_core()?.dimension();

        let mut seen = BTreeSet::new();
        for block in blocks {
            let element_type = block.element_type.to_core()?;
            if element_type.dimension() != dimension {
                return Err(Error::InvalidArgument(format!(
                    "field '{name}' mixes dimensions: {element_type:?} is D{} but the first \
                     block is D{}",
                    u8::from(element_type.dimension()),
                    u8::from(dimension)
                )));
            }
            if !seen.insert(element_type) {
                return Err(Error::InvalidArgument(format!(
                    "field '{name}' lists {element_type:?} more than once"
                )));
            }
        }

        let present: BTreeSet<CoreElementType> = self
            .mesh
            .element_types()
            .filter(|element_type| element_type.dimension() == dimension)
            .copied()
            .collect();
        let provided: BTreeSet<CoreElementType> = blocks
            .iter()
            .map(|block| block.element_type.to_core())
            .collect::<Result<_, _>>()?;
        if present != provided {
            return Err(Error::InvalidArgument(format!(
                "field '{name}' covers {provided:?} but the mesh has {present:?} at dimension {}",
                u8::from(dimension)
            )));
        }

        let mut map: BTreeMap<CoreElementType, nd::ArcArray<f64, nd::IxDyn>> = BTreeMap::new();
        for block in blocks {
            let element_type = block.element_type.to_core()?;
            let n_elements = self.num_elements_of_type(block.element_type);
            let expected = n_elements.checked_mul(n_components).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "field '{name}' on {element_type:?} has {n_elements} elements x \
                     {n_components} components, which overflows"
                ))
            })?;
            if block.len != expected {
                return Err(Error::InvalidArgument(format!(
                    "field '{name}' on {element_type:?} holds {} values but {n_elements} \
                     elements x {n_components} components were expected",
                    block.len
                )));
            }
            let end = block.offset.checked_add(block.len).ok_or_else(|| {
                Error::InvalidArgument(format!("field '{name}' block range overflows"))
            })?;
            let data = values.get(block.offset..end).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "field '{name}' block reads values[{}..{end}] but only {} were given",
                    block.offset,
                    values.len()
                ))
            })?;

            let shape = if n_components == 1 {
                nd::IxDyn(&[n_elements])
            } else {
                nd::IxDyn(&[n_elements, n_components])
            };
            map.insert(
                element_type,
                nd::Array::from_shape_vec(shape, data.to_vec())?.into_shared(),
            );
        }

        self.mesh
            .try_update_field(name, mf::FieldArcD::new(map))
            .map_err(Error::InvalidArgument)?;
        Ok(())
    }

    /// Zero-copy view of field `name` on one element type, row-major
    /// `(n_elements, n_components)`.
    pub fn field_values(&self, name: &str, element_type: ElementType) -> Result<&[f64], Error> {
        let element_type = element_type.to_core()?;
        let block = self
            .mesh
            .block(element_type)
            .ok_or_else(|| Error::InvalidArgument(format!("mesh has no {element_type:?} block")))?;
        let array = block.fields.get(name).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "mesh has no field named '{name}' on {element_type:?}"
            ))
        })?;
        array
            .as_slice()
            .ok_or_else(|| Error::InvalidArgument(format!("field '{name}' is not contiguous")))
    }

    /// Node ids referenced by the mesh elements, sorted ascending.
    #[must_use]
    pub fn used_nodes(&self) -> Vec<usize> {
        self.mesh.used_nodes()
    }

    /// Node ids of the current node support, or an empty vector when none exists.
    #[must_use]
    pub fn node_block_ids(&self) -> Vec<usize> {
        self.mesh
            .node_block_ids()
            .map_or_else(Vec::new, |ids| ids.to_vec())
    }

    /// Names of the fields carried by the node support, sorted.
    #[must_use]
    pub fn node_field_names(&self) -> Vec<String> {
        self.mesh.node_field_names()
    }

    /// Shape of node field `name`, where `n_elements` is the support size.
    pub fn node_field_info(&self, name: &str) -> Result<FieldInfo, Error> {
        let field = self.mesh.node_field(name).ok_or_else(|| {
            Error::InvalidArgument(format!("mesh has no node field named '{name}'"))
        })?;
        let (n_elements, n_components) = FieldComponents::of(&field.values);
        Ok(FieldInfo {
            n_elements,
            n_components,
        })
    }

    /// Sets a node field from `n_support * n_components` row-major values.
    pub fn set_node_field(
        &mut self,
        name: &str,
        n_components: usize,
        values: &CxxVector<f64>,
    ) -> Result<(), Error> {
        if name.is_empty() {
            return Err(Error::InvalidArgument(
                "a node field name may not be empty".to_owned(),
            ));
        }
        if n_components == 0 {
            return Err(Error::InvalidArgument(format!(
                "node field '{name}' declares 0 components"
            )));
        }
        let n_support = self.mesh.used_nodes().len();
        let expected = n_support
            .checked_mul(n_components)
            .ok_or_else(|| Error::InvalidArgument("node field size overflows usize".to_owned()))?;
        if values.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "node field '{name}' was given {} values but {n_support} support nodes x \
                 {n_components} components = {expected}",
                values.len()
            )));
        }
        let array =
            nd::Array2::from_shape_vec((n_support, n_components), values.as_slice().to_vec())?;
        self.mesh
            .try_set_node_field(name, array.into_dyn().into_shared())
            .map_err(Error::InvalidArgument)
    }

    /// Copies the row-major values of node field `name`.
    pub fn node_field_values(&self, name: &str) -> Result<Vec<f64>, Error> {
        let field = self.mesh.node_field(name).ok_or_else(|| {
            Error::InvalidArgument(format!("mesh has no node field named '{name}'"))
        })?;
        let values = field.values.as_slice().ok_or_else(|| {
            Error::InvalidArgument(format!("node field '{name}' is not contiguous"))
        })?;
        Ok(values.to_vec())
    }

    /// Removes node field `name`, returning its row-major values.
    pub fn remove_node_field(&mut self, name: &str) -> Result<Vec<f64>, Error> {
        self.mesh
            .remove_node_field(name)
            .map(|values| values.iter().copied().collect())
            .ok_or_else(|| Error::InvalidArgument(format!("mesh has no node field named '{name}'")))
    }

    /// Returns the row-major values of node field `name` at one node.
    pub fn node_field_at(&self, name: &str, node: usize) -> Result<Vec<f64>, Error> {
        self.mesh
            .node_field_at(name, node)
            .map(|value| value.iter().copied().collect())
            .ok_or_else(|| Error::InvalidArgument(format!("no value for node {node}")))
    }

    /// Number of nodes in the mesh.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.mesh.coords().nrows()
    }

    /// Coordinate dimension (1, 2 or 3).
    #[must_use]
    pub fn space_dimension(&self) -> usize {
        self.mesh.space_dimension()
    }

    /// Element types present, in ascending order.
    #[must_use]
    pub fn element_types(&self) -> Vec<ElementType> {
        self.mesh
            .element_types()
            .map(|element_type| ElementType::from_core(*element_type))
            .collect()
    }

    /// Number of cells carried by one element type, or 0 if the block is absent.
    #[must_use]
    pub fn num_elements_of_type(&self, element_type: ElementType) -> usize {
        element_type
            .to_core()
            .ok()
            .and_then(|element_type| self.mesh.block(element_type))
            .map_or(0, |block| block.len())
    }

    /// Zero-copy view of the row-major coordinates.
    #[must_use]
    pub fn coords(&self) -> &[f64] {
        let coords = self.mesh.coords();
        assert!(
            coords.is_standard_layout(),
            "UMesh coordinates are not contiguous"
        );
        // SAFETY: the view points into the mesh-owned coordinate array, which
        // outlives `&self`.
        unsafe { std::slice::from_raw_parts(coords.as_ptr(), coords.len()) }
    }

    /// Zero-copy view of a regular block's connectivity.
    pub fn regular_connectivity(&self, element_type: ElementType) -> Result<&[usize], Error> {
        let element_type = element_type.to_core()?;
        let connectivity = self
            .mesh
            .regular_connectivity(element_type)
            .map_err(Error::InvalidArgument)?;
        if !connectivity.is_standard_layout() {
            return Err(Error::InvalidArgument(format!(
                "connectivity for {element_type:?} is not contiguous"
            )));
        }
        // SAFETY: the view points into the mesh-owned connectivity array, which
        // outlives `&self`.
        Ok(unsafe { std::slice::from_raw_parts(connectivity.as_ptr(), connectivity.len()) })
    }

    /// Zero-copy view of a poly block's flat node list.
    pub fn poly_connectivity_data(&self, element_type: ElementType) -> Result<&[usize], Error> {
        let element_type = element_type.to_core()?;
        let (data, _) = self
            .mesh
            .poly_connectivity(element_type)
            .map_err(Error::InvalidArgument)?;
        if !data.is_standard_layout() {
            return Err(Error::InvalidArgument(format!(
                "poly connectivity for {element_type:?} is not contiguous"
            )));
        }
        // SAFETY: the view points into the mesh-owned connectivity array, which
        // outlives `&self`.
        Ok(unsafe { std::slice::from_raw_parts(data.as_ptr(), data.len()) })
    }

    /// Zero-copy view of a poly block's cumulative end offsets.
    pub fn poly_connectivity_offsets(&self, element_type: ElementType) -> Result<&[usize], Error> {
        let element_type = element_type.to_core()?;
        let (_, offsets) = self
            .mesh
            .poly_connectivity(element_type)
            .map_err(Error::InvalidArgument)?;
        if !offsets.is_standard_layout() {
            return Err(Error::InvalidArgument(format!(
                "poly connectivity offsets for {element_type:?} are not contiguous"
            )));
        }
        // SAFETY: the view points into the mesh-owned offsets array, which
        // outlives `&self`.
        Ok(unsafe { std::slice::from_raw_parts(offsets.as_ptr(), offsets.len()) })
    }

    /// All group names in the mesh, sorted.
    #[must_use]
    pub fn group_names(&self) -> Vec<String> {
        self.mesh.group_names()
    }

    /// Local element indices of `name` on one element type.
    #[must_use]
    pub fn group_ids(&self, name: &str, element_type: ElementType) -> Vec<usize> {
        let Ok(element_type) = element_type.to_core() else {
            return Vec::new();
        };
        self.mesh
            .group_elements(name)
            .get(&element_type)
            .cloned()
            .unwrap_or_default()
    }

    /// Adds elements to a group, creating it if needed.
    pub fn add_group(
        &mut self,
        name: &str,
        element_type: ElementType,
        ids: &CxxVector<usize>,
    ) -> Result<(), Error> {
        if name.is_empty() {
            return Err(Error::InvalidArgument(
                "a group name may not be empty".to_owned(),
            ));
        }
        let element_type = element_type.to_core()?;
        if self.mesh.block(element_type).is_none() {
            return Err(Error::InvalidArgument(format!(
                "mesh has no {element_type:?} block"
            )));
        }
        let mut element_ids = mf::ElementIds::new();
        element_ids.add_block(element_type, ids.as_slice().to_vec());
        self.mesh.add_to_group(name, &element_ids);
        Ok(())
    }

    /// Names of every field carried by the mesh.
    #[must_use]
    pub fn field_names(&self) -> Vec<String> {
        let names: BTreeSet<String> = self
            .mesh
            .element_types()
            .flat_map(|element_type| {
                self.mesh
                    .block(*element_type)
                    .into_iter()
                    .flat_map(|block| block.fields.keys().cloned())
            })
            .collect();
        names.into_iter().collect()
    }

    /// Shape of field `name` on one element type.
    pub fn field_info(&self, name: &str, element_type: ElementType) -> Result<FieldInfo, Error> {
        let element_type = element_type.to_core()?;
        let block = self
            .mesh
            .block(element_type)
            .ok_or_else(|| Error::InvalidArgument(format!("mesh has no {element_type:?} block")))?;
        let array = block.fields.get(name).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "mesh has no field named '{name}' on {element_type:?}"
            ))
        })?;
        let (n_elements, n_components) = FieldComponents::of(array);
        Ok(FieldInfo {
            n_elements,
            n_components,
        })
    }

    /// Total number of cells over all element types.
    #[must_use]
    pub fn num_elements(&self) -> usize {
        self.mesh.num_elements()
    }

    /// Whether the mesh has no element block.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mesh.topological_dimension().is_none()
    }

    /// Highest topological dimension, or `D0` for an empty mesh.
    #[must_use]
    pub fn topological_dimension(&self) -> Dimension {
        self.mesh
            .topological_dimension()
            .map_or(Dimension::D0, Into::into)
    }

    /// Groups of one element.
    pub fn element_groups(
        &self,
        element_type: ElementType,
        index: usize,
    ) -> Result<Vec<String>, Error> {
        let element_type = element_type.to_core()?;
        let block = self
            .mesh
            .block(element_type)
            .ok_or_else(|| Error::InvalidArgument(format!("mesh has no {element_type:?} block")))?;
        if index >= block.len() {
            return Err(Error::InvalidArgument(format!(
                "{element_type:?} element index {index} is out of range for {} elements",
                block.len()
            )));
        }
        Ok(self
            .mesh
            .element_groups(mf::ElementId::new(element_type, index)))
    }

    /// Removes elements from a group.
    pub fn remove_group(
        &mut self,
        name: &str,
        element_type: ElementType,
        ids: &CxxVector<usize>,
    ) -> Result<(), Error> {
        let element_type = element_type.to_core()?;
        if self.mesh.block(element_type).is_none() {
            return Err(Error::InvalidArgument(format!(
                "mesh has no {element_type:?} block"
            )));
        }
        let mut element_ids = mf::ElementIds::new();
        element_ids.add_block(element_type, ids.as_slice().to_vec());
        self.mesh.remove_from_group(name, &element_ids);
        Ok(())
    }

    /// Deletes a group entirely.
    pub fn delete_group(&mut self, name: &str) {
        self.mesh.delete_group(name);
    }

    /// Time-series base names and their dimensions.
    #[must_use]
    pub fn time_series_bases(&self) -> Vec<TimeSeriesInfo> {
        self.mesh
            .time_series_bases()
            .into_iter()
            .map(|(base, dimension)| TimeSeriesInfo {
                base,
                dimension: dimension.into(),
            })
            .collect()
    }

    /// Steps of a time series, sorted by step number; empty if absent.
    #[must_use]
    pub fn time_steps(&self, base: &str) -> Vec<TimeStepInfo> {
        self.mesh
            .resolve_time_series(base, None)
            .map(|(_, steps)| {
                steps
                    .into_iter()
                    .map(|step| TimeStepInfo {
                        step: step.step,
                        time: step.time,
                        substep: step.substep.unwrap_or(0),
                        has_substep: step.substep.is_some(),
                        name: step.name,
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Next free step number of a time series on one dimension.
    pub fn next_step(&self, base: &str, dimension: Dimension) -> Result<u64, Error> {
        Ok(self.mesh.next_step(base, Some(dimension.to_core()?)))
    }

    fn reject_duplicate_block(&self, element_type: CoreElementType) -> Result<(), Error> {
        if self.mesh.block(element_type).is_some() {
            return Err(Error::InvalidArgument(format!(
                "the mesh already has a {element_type:?} block"
            )));
        }
        Ok(())
    }
}

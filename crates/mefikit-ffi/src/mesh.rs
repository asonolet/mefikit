//! `UMesh` construction and field access for C++.

use std::collections::{BTreeMap, BTreeSet};

use cxx::CxxVector;
use ndarray as nd;

use mefikit::mesh::ElementType as CoreElementType;
use mefikit::prelude as mf;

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

/// Trailing field shape, with scalar trailing singleton axes normalized away.
fn component_shape(shape: &[usize]) -> Vec<usize> {
    let mut trailing = shape.get(1..).unwrap_or(&[]).to_vec();
    while trailing.last() == Some(&1) {
        trailing.pop();
    }
    trailing
}

impl UMesh {
    /// Wraps an owned core mesh.
    pub(crate) fn from_core(mesh: mf::UMesh) -> Self {
        Self {
            mesh,
            pending_fields: BTreeMap::new(),
        }
    }

    /// Clones a mesh wrapper, including any staged field blocks.
    pub(crate) fn clone_from_ref(other: &Self) -> Self {
        Self {
            mesh: other.mesh.clone(),
            pending_fields: other.pending_fields.clone(),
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
            pending_fields: BTreeMap::new(),
        }))
    }

    /// Slice variant of [`Self::from_coords`], avoiding a `std::vector`
    /// intermediate on the C++ side.
    pub fn from_coords_slice(
        coords: &[f64],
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
        let array = nd::Array2::from_shape_vec((n_nodes, space_dim), coords.to_vec())?;
        Ok(Box::new(Self {
            mesh: mf::UMesh::new(array.into_shared()),
            pending_fields: BTreeMap::new(),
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

    /// Sets field `name` on one element type, keeping the other blocks of that
    /// field at the same topological dimension.
    pub fn set_field(
        &mut self,
        name: &str,
        element_type: ElementType,
        n_components: usize,
        values: &CxxVector<f64>,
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
        let element_type = element_type.to_core()?;
        let n_elements = self
            .mesh
            .block(element_type)
            .ok_or_else(|| Error::InvalidArgument(format!("mesh has no {element_type:?} block")))?
            .len();
        let expected = n_elements.checked_mul(n_components).ok_or_else(|| {
            Error::InvalidArgument(format!("field '{name}' size overflows usize"))
        })?;
        if values.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "field '{name}' on {element_type:?} holds {} values but {n_elements} elements x \
                 {n_components} components = {expected}",
                values.len()
            )));
        }

        // Scalar fields use a one-dimensional element axis, matching the shape
        // produced by the MED reader. Tensor fields keep their explicit trailing
        // axes.
        let shape = if n_components == 1 {
            nd::IxDyn(&[n_elements])
        } else {
            nd::IxDyn(&[n_elements, n_components])
        };
        let array = nd::Array::from_shape_vec(shape, values.as_slice().to_vec())?.into_shared();
        let dimension = element_type.dimension();
        let trailing_shape = component_shape(array.shape());

        let mut blocks: BTreeMap<CoreElementType, nd::ArcArray<f64, nd::IxDyn>> = BTreeMap::new();
        if let Some(existing) = self.mesh.field(name, Some(dimension)) {
            for (other_type, other_array) in existing.0 {
                if component_shape(other_array.shape()) != trailing_shape {
                    return Err(Error::InvalidArgument(format!(
                        "field '{name}' has {} components on {other_type:?} but \
                         {n_components} on {element_type:?}",
                        other_array.shape()[1..].iter().product::<usize>()
                    )));
                }
                blocks.insert(other_type, other_array.to_owned().into_shared());
            }
        }
        if let Some(pending) = self.pending_fields.get(name) {
            for (other_type, other_array) in pending {
                if other_type.dimension() != dimension {
                    continue;
                }
                if component_shape(other_array.shape()) != trailing_shape {
                    return Err(Error::InvalidArgument(format!(
                        "field '{name}' has {} components on {other_type:?} but \
                         {n_components} on {element_type:?}",
                        other_array.shape()[1..].iter().product::<usize>()
                    )));
                }
                blocks.insert(*other_type, other_array.clone());
            }
        }
        blocks.insert(element_type, array);

        let expected: BTreeSet<CoreElementType> = self
            .mesh
            .element_types()
            .filter(|other| other.dimension() == dimension)
            .copied()
            .collect();
        let provided: BTreeSet<CoreElementType> = blocks.keys().copied().collect();
        if provided == expected {
            self.mesh.update_field(name, mf::FieldArcD::new(blocks));
            self.pending_fields.remove(name);
        } else {
            self.pending_fields.insert(name.to_owned(), blocks);
        }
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

    /// Number of cells carried by one element type.
    #[must_use]
    pub fn num_elements(&self, element_type: ElementType) -> usize {
        element_type
            .to_core()
            .ok()
            .and_then(|element_type| self.mesh.block(element_type))
            .map_or(0, |block| block.len())
    }

    /// Number of nodes in the mesh.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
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
    pub fn n_elements_of(&self, element_type: ElementType) -> usize {
        self.num_elements(element_type)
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
        let n_components = if array.ndim() <= 1 {
            1
        } else {
            array.shape()[1..].iter().product()
        };
        Ok(FieldInfo {
            n_elements: block.len(),
            n_components,
        })
    }

    /// Total number of cells over all element types.
    #[must_use]
    pub fn n_elements(&self) -> usize {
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

use super::elements_mapping::ElementsMapping;
use super::error::MefikitIOError;
use crate::mesh::ElementLike;
use crate::mesh::ElementType;
use crate::mesh::{UMesh, UMeshView};

use ndarray::prelude::*;
use num_traits::FromPrimitive;
use std::path::Path;
use vtkio::model::*;

// Keyed by the integer code rather than `CellType` so that VTKHDF and CGNS,
// which read raw integers straight out of the file, can share this table.
pub const VTK_MAPPING: ElementsMapping = ElementsMapping::new(
    "VTK",
    &[
        (CellType::Vertex as u32, ElementType::VERTEX),
        (CellType::Line as u32, ElementType::SEG2),
        (CellType::Triangle as u32, ElementType::TRI3),
        (CellType::Polygon as u32, ElementType::PGON),
        (CellType::Quad as u32, ElementType::QUAD4),
        (CellType::Tetra as u32, ElementType::TET4),
        (CellType::Hexahedron as u32, ElementType::HEX8),
        (CellType::Polyhedron as u32, ElementType::PHED),
    ],
);

fn to_vtk_cell(et: ElementType) -> Result<CellType, MefikitIOError> {
    let code = VTK_MAPPING.to_code(et).ok_or_else(|| {
        MefikitIOError::Encode(format!("Unsupported element type for VTK: {et:?}"))
    })?;
    CellType::from_u32(code).ok_or_else(|| {
        MefikitIOError::Encode(format!("VTK cell code {code} is not a valid CellType"))
    })
}

/// Reads a VTK point-data array as `f64`, accepting the common `float32` layout too.
fn point_data_as_f64(da: &DataArray) -> Option<Vec<f64>> {
    if let Some(values) = da.data.clone().into_vec::<f64>() {
        return Some(values);
    }
    da.data
        .clone()
        .into_vec::<f32>()
        .map(|values| values.into_iter().map(f64::from).collect())
}

pub fn write(path: &Path, mesh: UMeshView) -> Result<(), MefikitIOError> {
    let coords: Vec<f64> = match mesh.coords().shape()[1] {
        1 => mesh
            .coords()
            .outer_iter()
            .flat_map(|x1| {
                let mut x3 = [0.0; 3];
                x3[0] = x1[0];
                x3
            })
            .collect(),
        2 => mesh
            .coords()
            .outer_iter()
            .flat_map(|x2| {
                let mut x3 = [0.0; 3];
                x3[0] = x2[0];
                x3[1] = x2[1];
                x3
            })
            .collect(),
        // Grr this is also copy
        3 => mesh
            .coords()
            .as_slice()
            .expect("Layout should be contiguous")
            .into(),
        _ => panic!("Only 3D meshes are supported for VTK export"),
    };
    let connectivity: Vec<u64> = mesh
        .elements()
        .flat_map(|x| x.connectivity().to_vec())
        .map(|x| x as u64)
        .collect();

    let offsets: Vec<u64> = mesh
        .elements()
        .scan(0, |state, elem| {
            let count = elem.connectivity().len() as u64;
            *state += count;
            Some(*state)
        })
        .collect();

    let types: Vec<CellType> = mesh
        .elements()
        .map(|x| to_vtk_cell(x.element_type()))
        .collect::<Result<Vec<CellType>, MefikitIOError>>()?;

    // Point data for node fields: scatter from support (used nodes) to coord order.
    let mut point_attrs: Vec<Attribute> = Vec::new();
    if let Some(ids) = mesh.node_block_ids() {
        let n_nodes = mesh.coords().nrows();
        for name in mesh.node_field_names() {
            if let Some(field) = mesh.node_field(&name) {
                let values = field.values;
                let n_comp = values.shape()[1..].iter().product::<usize>().max(1);
                let mut flat = vec![f64::NAN; n_nodes * n_comp];
                for (i, &node) in ids.iter().enumerate() {
                    if node < n_nodes {
                        for (c, &value) in values.index_axis(Axis(0), i).iter().enumerate() {
                            flat[node * n_comp + c] = value;
                        }
                    }
                }
                let buf = IOBuffer::new(flat);
                let da = DataArray {
                    name: name.clone(),
                    elem: vtkio::model::ElementType::Generic(n_comp as u32),
                    data: buf,
                };
                point_attrs.push(Attribute::DataArray(da));
            }
        }
    }
    let attributes = Attributes {
        point: point_attrs,
        cell: Vec::new(),
    };

    let vtk = Vtk {
        version: Version::XML { major: 1, minor: 0 },
        byte_order: ByteOrder::BigEndian,
        title: String::from("Test VTK File"),
        file_path: Some(path.into()),
        data: DataSet::inline(UnstructuredGridPiece {
            points: coords.into(),
            cells: Cells {
                cell_verts: VertexNumbers::XML {
                    connectivity,
                    offsets,
                },
                types,
            },
            data: attributes,
        }),
    };
    vtk.export(path)
        .map_err(|e| MefikitIOError::Encode(e.to_string()))?;
    Ok(())
}

fn to_element_type(cell_type: CellType) -> Result<ElementType, MefikitIOError> {
    Ok(VTK_MAPPING.to_element(cell_type as u8 as u32)?)
}

fn extract_connectivity(connectivity: &[u64], offsets: &[u64], i: usize) -> Vec<usize> {
    let lower_bound = if i > 0 { offsets[i - 1] as usize } else { 0 };
    let higher_bound = offsets[i] as usize;
    let mut cell_connectivity = Vec::with_capacity(higher_bound - lower_bound);
    (lower_bound..higher_bound).for_each(|k| {
        cell_connectivity.push(connectivity[k] as usize);
    });
    cell_connectivity
}

pub fn read(path: &Path) -> Result<UMesh, MefikitIOError> {
    let vtk = Vtk::import(path).map_err(|e| MefikitIOError::Parse(e.to_string()))?;
    let pieces = if let DataSet::UnstructuredGrid { pieces, .. } = vtk.data {
        pieces
    } else {
        panic!("Wrong vtk data type");
    };

    // If piece is already inline, this just returns a piece data clone.
    let piece = pieces[0]
        .load_piece_data(None)
        .expect("Failed to load piece data");

    let points: Vec<f64> = piece
        .points
        .into_vec()
        .ok_or_else(|| MefikitIOError::Parse("Expected f64 point coordinates".to_string()))?;
    let mut mesh = UMesh::new(Array2::from_shape_vec((points.len() / 3, 3), points)?.into());
    let (connectivity, offsets) = piece.cells.cell_verts.into_xml();
    let cell_type = piece.cells.types;

    // TODO: for efficiency I could preallocate the connectivities vectors
    for (i, _) in cell_type.iter().enumerate() {
        let cell_connectivity =
            extract_connectivity(connectivity.as_slice(), offsets.as_slice(), i);
        mesh.add_element(
            to_element_type(cell_type[i])?,
            cell_connectivity.as_slice(),
            None,
        );
    }

    // Point data → node fields (only when support covers every node).
    let n_nodes = mesh.coords().nrows();
    for attr in &piece.data.point {
        if let Attribute::DataArray(da) = attr
            && let Some(flat) = point_data_as_f64(da)
        {
            let n_comp = da.elem.num_comp() as usize;
            if n_comp == 0 || flat.len() != n_nodes * n_comp {
                continue;
            }
            let used = mesh.used_nodes();
            let arr = if n_comp == 1 {
                let selected: Vec<f64> = used.iter().map(|&i| flat[i]).collect();
                ndarray::Array1::from_vec(selected).into_dyn().into_shared()
            } else {
                let mut selected = Vec::with_capacity(used.len() * n_comp);
                for &i in &used {
                    for c in 0..n_comp {
                        selected.push(flat[i * n_comp + c]);
                    }
                }
                Array2::from_shape_vec((used.len(), n_comp), selected)
                    .map_err(|e| MefikitIOError::Parse(e.to_string()))?
                    .into_dyn()
                    .into_shared()
            };
            let _ = mesh.set_node_field(&da.name, arr);
        }
    }

    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_examples as me;
    use std::path::PathBuf;

    #[test]
    fn test_write_vtk() {
        let path = PathBuf::from("test.vtk");
        let mesh = me::make_mesh_2d_multi();
        assert!(write(&path, mesh.view()).is_ok());
        std::fs::remove_file(path).unwrap(); // Clean up the test file
    }

    #[test]
    fn test_read_vtk() {
        let path = PathBuf::from("test2.vtk");
        let mesh = me::make_mesh_2d_multi();
        assert!(write(&path, mesh.view()).is_ok());
        let mesh2 = read(&path).unwrap();
        std::fs::remove_file(path).unwrap(); // Clean up the test file
        // This is not equal because of the coords dimension issue
        // assert_eq!(mesh.coords, mesh2.coords);
        for (e1, e2) in mesh.elements().zip(mesh2.elements()) {
            assert_eq!(e1.connectivity, e2.connectivity);
        }
    }

    #[test]
    fn test_node_field_roundtrip_flattens_trailing_shape() {
        use ndarray as nd;

        let path = PathBuf::from("test_node_fields.vtk");
        let mut mesh = me::make_mesh_2d_quad();
        mesh.set_node_field(
            "tensor",
            nd::array![
                [[1.0, 2.0], [3.0, 4.0]],
                [[5.0, 6.0], [7.0, 8.0]],
                [[9.0, 10.0], [11.0, 12.0]],
                [[13.0, 14.0], [15.0, 16.0]]
            ]
            .into_dyn()
            .into_shared(),
        )
        .unwrap();
        assert!(write(&path, mesh.view()).is_ok());

        let loaded = read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(
            loaded.node_field("tensor").unwrap().values,
            nd::array![
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 12.0],
                [13.0, 14.0, 15.0, 16.0]
            ]
            .into_dyn()
            .view()
        );
    }
}

# Input / Output

*Figures use PyVista; verbose plotting boilerplate is omitted.*


```python
import numpy as np

import mefikit as mf
```


```python
volumes = mf.build_cmesh(
    range(2), np.linspace(0.0, 1.0, 5), np.logspace(0.0, 1.0, 5) / 10.0
)
```

## Memory exports

A `UMesh` can be handed to other libraries without ever touching the disk:



```python
print(volumes.to_mc())
```

    Unstructured mesh with name : "mf_UMesh"
    Description of mesh : ""
    Time attached to the mesh [unit] : 0 []
    Iteration : -1 Order : -1
    Mesh dimension : 3
    Space dimension : 3
    Info attached on space dimension : "" "" ""
    Number of nodes : 50
    Number of cells : 16
    Cell types present : NORM_HEXA8




```python
print(volumes.to_pyvista())
```

    UnstructuredGrid (0x7fa6a04adc00)
      N Cells:    16
      N Points:   50
      X Bounds:   0.000e+00, 1.000e+00
      Y Bounds:   0.000e+00, 1.000e+00
      Z Bounds:   1.000e-01, 1.000e+00
      N Arrays:   0



```python
volumes.to_pyvista().plot(show_edges=True)
```



![png](input_output_files/input_output_7_0.png)




```python
print(volumes.to_meshio())
```

    <meshio mesh object>
      Number of points: 50
      Number of cells:
        hexahedron: 16



```python
print(volumes.to_json())
```

    {"coords":{"v":1,"dim":[50,3],"data":[0.0,0.0,0.1,1.0,0.0,0.1,0.0,0.25,0.1,1.0,0.25,0.1,0.0,0.5,0.1,1.0,0.5,0.1,0.0,0.75,0.1,1.0,0.75,0.1,0.0,1.0,0.1,1.0,1.0,0.1,0.0,0.0,0.17782794100389226,1.0,0.0,0.17782794100389226,0.0,0.25,0.17782794100389226,1.0,0.25,0.17782794100389226,0.0,0.5,0.17782794100389226,1.0,0.5,0.17782794100389226,0.0,0.75,0.17782794100389226,1.0,0.75,0.17782794100389226,0.0,1.0,0.17782794100389226,1.0,1.0,0.17782794100389226,0.0,0.0,0.31622776601683794,1.0,0.0,0.31622776601683794,0.0,0.25,0.31622776601683794,1.0,0.25,0.31622776601683794,0.0,0.5,0.31622776601683794,1.0,0.5,0.31622776601683794,0.0,0.75,0.31622776601683794,1.0,0.75,0.31622776601683794,0.0,1.0,0.31622776601683794,1.0,1.0,0.31622776601683794,0.0,0.0,0.5623413251903491,1.0,0.0,0.5623413251903491,0.0,0.25,0.5623413251903491,1.0,0.25,0.5623413251903491,0.0,0.5,0.5623413251903491,1.0,0.5,0.5623413251903491,0.0,0.75,0.5623413251903491,1.0,0.75,0.5623413251903491,0.0,1.0,0.5623413251903491,1.0,1.0,0.5623413251903491,0.0,0.0,1.0,1.0,0.0,1.0,0.0,0.25,1.0,1.0,0.25,1.0,0.0,0.5,1.0,1.0,0.5,1.0,0.0,0.75,1.0,1.0,0.75,1.0,0.0,1.0,1.0,1.0,1.0,1.0]},"element_blocks":{"HEX8":{"cell_type":"HEX8","connectivity":{"Regular":{"v":1,"dim":[16,8],"data":[0,1,3,2,10,11,13,12,2,3,5,4,12,13,15,14,4,5,7,6,14,15,17,16,6,7,9,8,16,17,19,18,10,11,13,12,20,21,23,22,12,13,15,14,22,23,25,24,14,15,17,16,24,25,27,26,16,17,19,18,26,27,29,28,20,21,23,22,30,31,33,32,22,23,25,24,32,33,35,34,24,25,27,26,34,35,37,36,26,27,29,28,36,37,39,38,30,31,33,32,40,41,43,42,32,33,35,34,42,43,45,44,34,35,37,36,44,45,47,46,36,37,39,38,46,47,49,48]}},"fields":{},"families":{"v":1,"dim":[16],"data":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},"groups":{}}}}


## File read/write

`read`/`write` select the format from the file extension:

- json
- yaml / yml
- vtk / vtu (legacy binary VTK 2.0)
- vtkhdf (HDF5-based VTK)
- cgns (HDF5-based CGNS)
- med (medfile)

The legacy vtk reader/writer only handles the old binary VTK 2.0 format; the HDF5-based `.vtkhdf` and `.cgns` formats are the recommended options for modern, HPC-friendly storage.

## Fields and groups

Cell-centered fields, node fields and element groups are stored alongside the
geometry in JSON, YAML, MED, VTKHDF and CGNS. Coordinates are written once, and
each field/group refers to cells through the same global cell ordering, so
nothing is duplicated per element block.

CGNS and VTKHDF use standard layouts only:

- **CGNS**: node fields are `FlowSolution_t` with `GridLocation = Vertex`;
  cell/face/edge fields use standard `FlowSolution_t` locations and
  `PointList`; time steps use `BaseIterativeData_t`/`ZoneIterativeData_t`;
  groups are converted explicitly to `ZoneBC_t`, `ZoneSubRegion_t`, families or
  domains through `CgnsWriteOptions`.
- **VTKHDF**: node/cell fields are standard `PointData`/`CellData`; temporal
  data uses the standard `Steps` group and offset tables; composite meshes use
  standard `MultiBlockDataSet` with `Assembly`. Groups are explicitly converted
  to standard `CellData` 0/1 masks through `VtkhdfWriteOptions`; no custom
  group datasets are written and `PointData` is reserved for node fields.

Mefikit writes a manifest recording these conversions when `write_manifest` is
enabled (default). Reading a mefikit-written file restores groups, names and
timeline conversions automatically. Third-party files are read as standard
geometry/fields/steps; converting their BCs, subregions or mask arrays requires
explicit `CgnsReadOptions` / `VtkhdfReadOptions`.


```python
import pathlib

pathlib.Path("data").mkdir(exist_ok=True)
for ext in ("vtk", "yaml", "json", "vtkhdf", "cgns", "med"):
    volumes.write(f"data/volumes.{ext}")
    volumes_from_disk = mf.UMesh.read(f"data/volumes.{ext}")
    assert volumes_from_disk
    assert (
        volumes != volumes_from_disk
    )  # this is a new instance, with a different memory adress
```

### Multi-mesh files

A `.med`, `.cgns` or `.vtkhdf` file can hold several named meshes with their
own fields and time steps. Use `mf.MeshFile` for those files; `UMesh.read`/`write`
only handle single-mesh files.




```python
volumes.fields["pressure"] = np.linspace(0.0, 1.0, volumes.num_elements())
volumes.time_series["T"].add(np.linspace(1.0, 2.0, volumes.num_elements()), time=0.0)
volumes.time_series["T"].add(np.linspace(2.0, 3.0, volumes.num_elements()), time=1.0)
surface = volumes.boundaries()

container = mf.MeshFile()
container["fluid"] = volumes
container["solid"] = surface
container.write("data/case.med")

structure = mf.MeshFile.inspect("data/case.med")
print(structure.meshes["fluid"].num_cells)
print([(step.index, step.time) for step in structure.fields["T"].steps])

# Load only one step of T, and no field of the solid mesh.
partial = mf.MeshFile.read("data/case.med", {"fluid": {"T": -1}, "solid": {}})
partial.write("data/case.med", mode="update")  # other entries stay untouched

one_mesh = mf.MeshFile.read_mesh("data/case.med", "fluid", {"T": 0})
```

    16
    [(0, 0.0), (1, 1.0)]

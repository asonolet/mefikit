from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import cast

import numpy as np
import numpy.typing as npt

type_order = [
    "VERTEX",
    "SEG2",
    "SEG3",
    "PLINE",
    "TRI3",
    "TRI6",
    "QUAD4",
    "QUAD8",
    "PGON",
    "QPOLY",
    "TET4",
    "TET10",
    "WEDGE6",
    "WEDGE15",
    "HEX8",
    "HEX20",
]

meshio_to_mefikit_type = {
    "vertex": "VERTEX",
    "line": "SEG2",
    "line3": "SEG3",
    "triangle": "TRI3",
    "triangle6": "TRI6",
    "quad": "QUAD4",
    "quad8": "QUAD8",
    "polygon": "PGON",
    "tetra": "TET4",
    "tetra10": "TET10",
    "wedge": "WEDGE6",
    "wedge15": "WEDGE15",
    "hexahedron": "HEX8",
    "hexahedron20": "HEX20",
}
mefikit_to_meshio_type = {v: k for k, v in meshio_to_mefikit_type.items()}


mf_types_dim = {
    "VERTEX": 0,
    "SEG2": 1,
    "SEG3": 1,
    "PLINE": 1,
    "TRI3": 2,
    "TRI6": 2,
    "QUAD4": 2,
    "QUAD8": 2,
    "PGON": 2,
    "QPOLY": 2,
    "TET4": 3,
    "TET10": 3,
    "WEDGE6": 3,
    "WEDGE15": 3,
    "HEX8": 3,
    "HEX20": 3,
    "PHED": 3,
}


mf_types_num_node = {
    "VERTEX": 1,
    "SEG2": 2,
    "SEG3": 3,
    "SEG4": 4,
    "TRI3": 3,
    "TRI6": 6,
    "TRI7": 7,
    "QUAD4": 4,
    "QUAD8": 8,
    "QUAD9": 9,
    "TET4": 4,
    "TET10": 10,
    "WEDGE6": 6,
    "WEDGE15": 15,
    "HEX8": 8,
    "HEX20": 20,
}


def install_conversions():
    import medcoupling as mc
    import meshio
    import pyvista as pv

    from mefikit import UMesh

    def _poly_cells(
        conn: npt.NDArray[np.uintp], offsets: npt.NDArray[np.uintp]
    ) -> list[npt.NDArray[np.uintp]]:
        """Split flat poly connectivity into the per-cell arrays expected by meshio."""
        conn_u = np.asarray(conn, dtype=np.uintp)
        offsets_i = np.asarray(offsets, dtype=np.intp)
        if offsets_i.size == 0:
            return []
        starts = np.concatenate(([0], offsets_i[:-1]))
        return [
            np.ascontiguousarray(conn_u[start:end], dtype=np.uintp)
            for start, end in zip(starts, offsets_i, strict=True)
        ]

    def to_meshio(self: UMesh) -> meshio.Mesh:
        blocks: dict = self.blocks()

        cells: dict[str, object] = {}
        polygon_cells: list[npt.NDArray[np.uintp]] = []
        for et, block in blocks.items():
            if et == "QPOLY":
                raise ValueError(
                    "meshio has no quadratic polygon cell type; "
                    "QPOLY cannot be converted without losing its mid-side nodes"
                )
            elif et == "PGON":
                polygon_cells.extend(_poly_cells(*block))
            elif et in mefikit_to_meshio_type:
                cells[mefikit_to_meshio_type[et]] = block
            else:
                raise ValueError(f"to_meshio does not support element type {et}")
        if polygon_cells:
            cells["polygon"] = polygon_cells

        point_data = {}
        ids_arr = self.node_block_ids()
        if ids_arr is not None:
            n_nodes = self.coords().shape[0]
            ids = np.asarray(ids_arr)
            for name in self.node_fields:
                values = np.asarray(self.node_fields[name].numpy(), dtype=float)
                values = values.reshape(values.shape[0], -1)
                if ids.size and (ids.min() < 0 or ids.max() >= n_nodes):
                    raise ValueError(
                        f"Node field '{name}' references a node outside the mesh"
                    )
                arr = np.full((n_nodes, values.shape[1]), np.nan, dtype=float)
                arr[ids] = values
                if values.shape[1] == 1:
                    arr = arr.reshape(n_nodes)
                point_data[name] = arr

        return meshio.Mesh(
            self.coords(),
            cells,
            point_data=point_data,
        )

    def to_mc(self: UMesh, lev=None) -> mc.MEDCouplingUMesh:
        """Return a MEDCoupling mesh.

        Geometry only: MEDCoupling attaches fields to separate
        ``MEDCouplingFieldDouble`` objects rather than to the mesh, so node
        fields are not exported here. Use :meth:`to_meshio`, :meth:`to_pyvista`
        or :meth:`UMesh.write` to carry them.
        """
        mf_types_mc_id = {
            "VERTEX": 0,
            "SEG2": 1,
            "SEG3": 2,
            "TRI3": 3,
            "TRI6": 6,
            "QUAD4": 4,
            "QUAD8": 8,
            "TET4": 14,
            "TET10": 20,
            "WEDGE6": 16,
            "WEDGE15": 25,
            "HEX8": 18,
            "HEX20": 30,
        }

        # Node permutations to convert VTK ordering to MED ordering.
        _mf_permutations = {
            "TET4": [0, 1, 3, 2],
            "TET10": [0, 1, 3, 2, 4, 8, 7, 6, 5, 9],
            "WEDGE6": [3, 4, 5, 0, 1, 2],
            "WEDGE15": [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 12, 13, 14],
            "HEX8": [4, 5, 6, 7, 0, 1, 2, 3],
        }

        def _mf_reg_to_mc_connectivity(et: str, conn: npt.NDArray[np.uintp]):
            num_nodes = conn.shape[1]
            n_elem = conn.shape[0]

            if et in _mf_permutations:
                conn = conn[:, _mf_permutations[et]]

            new_connectivity = np.insert(
                conn.flatten(), np.arange(n_elem) * num_nodes, mf_types_mc_id[et]
            )
            # MEDCoupling nodal-connectivity index has one entry per cell plus a
            # trailing end offset, i.e. n_elem + 1 elements. Omitting the last
            # entry silently drops the final cell.
            offsets = np.arange(n_elem + 1, dtype=int) * (num_nodes + 1)
            return new_connectivity, offsets

        def _mf_poly_to_mc_connectivity(
            conn: npt.NDArray[np.uintp],
            offsets: npt.NDArray[np.uintp],
            code: int,
        ):
            conn_i = np.asarray(conn, dtype=np.intp).reshape(-1)
            offsets_i = np.asarray(offsets, dtype=np.intp).reshape(-1)
            if offsets_i.size == 0:
                return np.empty(0, dtype=int), np.array([0], dtype=int)
            starts = np.concatenate(([0], offsets_i[:-1]))
            counts = offsets_i - starts
            # MEDCoupling polygonal cells are [code, node ids...] without an explicit
            # node count; the connectivity index carries the cell extent.
            values = np.insert(conn_i, starts + np.arange(counts.size), code)
            return values, np.concatenate(([0], np.cumsum(counts + 1)))

        blocks = self.blocks()
        coords = self.coords()

        mc_conn = np.array([], dtype=int)
        mc_offset = np.array([], dtype=int)

        if lev is None:
            lev = max(mf_types_dim[et] for et in blocks)

        for et in type_order:
            if et not in blocks or mf_types_dim[et] != lev:
                continue

            if et in ("QPOLY", "PGON"):
                conn, offsets = blocks[et]
                code = int(mc.NORM_QPOLYG if et == "QPOLY" else mc.NORM_POLYGON)
                conn, offset = _mf_poly_to_mc_connectivity(conn, offsets, code)
            else:
                conn, offset = _mf_reg_to_mc_connectivity(
                    et, cast(npt.NDArray[np.uintp], blocks[et])
                )
            mc_conn = np.hstack((mc_conn, conn), dtype=int)
            # offsets the offset
            if len(mc_offset) > 0:
                offset += mc_offset[-1]
                offset = offset[1:]
            mc_offset = np.r_[mc_offset, offset]
        et = next(iter(blocks.keys()))
        res = mc.MEDCouplingUMesh("mf_UMesh", mf_types_dim[et])
        res.setCoords(mc.DataArrayDouble(coords))
        res.setConnectivity(mc.DataArrayInt(mc_conn), mc.DataArrayInt(mc_offset))
        return res

    def to_pyvista(
        self: UMesh,
        dim: str | int | None = None,
        with_fields: Sequence[str] | bool = True,
    ) -> pv.UnstructuredGrid:
        blocks = self.blocks()
        coords = self.coords()
        if not with_fields:
            fields = {}
        else:
            fields = {n: ref.values() for n, ref in self.fields.items()}
            if not isinstance(with_fields, bool):
                fields = {n: f for n, f in fields.items() if n in with_fields}

        mf_types_to_pv = {
            "VERTEX": pv.CellType.VERTEX,
            "SEG2": pv.CellType.LINE,
            "SEG3": pv.CellType.QUADRATIC_EDGE,
            "PLINE": pv.CellType.POLY_LINE,
            "TRI3": pv.CellType.TRIANGLE,
            "TRI6": pv.CellType.QUADRATIC_TRIANGLE,
            "QUAD4": pv.CellType.QUAD,
            "QUAD8": pv.CellType.QUADRATIC_QUAD,
            "PGON": pv.CellType.POLYGON,
            "QPOLY": pv.CellType.QUADRATIC_POLYGON,
            "TET4": pv.CellType.TETRA,
            "TET10": pv.CellType.QUADRATIC_TETRA,
            "WEDGE6": pv.CellType.WEDGE,
            "WEDGE15": pv.CellType.QUADRATIC_WEDGE,
            "HEX8": pv.CellType.HEXAHEDRON,
            "HEX20": pv.CellType.QUADRATIC_HEXAHEDRON,
            "PHED": pv.CellType.POLYHEDRON,
        }

        if dim is None:
            dim = max(mf_types_dim[et] for et in blocks)

        def _mf_reg_to_pv_connectivity(et: str, conn: np.ndarray):
            num_nodes = conn.shape[1]
            n_elem = conn.shape[0]

            new_connectivity = np.insert(
                conn.flatten(), np.arange(n_elem) * num_nodes, num_nodes
            )
            elems_type = np.full(n_elem, mf_types_to_pv[et], dtype=np.intp)
            return new_connectivity, elems_type

        def _mf_poly_to_pv_connectivity(et: str, conn: np.ndarray, offsets: np.ndarray):
            n_elem = offsets.shape[0]
            if n_elem == 0:
                return np.array([], dtype=int), np.array([], dtype=int)
            offsets = offsets.astype(np.intp)
            starts = np.concatenate(([0], offsets[:-1]))
            num_nodes = offsets - starts
            new_connectivity = np.insert(
                conn.reshape(-1).astype(np.intp), starts, num_nodes
            )
            elems_type = np.full(n_elem, mf_types_to_pv[et], dtype=np.intp)
            return new_connectivity, elems_type

        def _mf_phed_to_pv_connectivity(
            conn: np.ndarray, offsets: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            # Polyhedral connectivity is a flat node id array split into cells
            # by `offsets` (cumulative ends, no leading zero). Within each cell
            # the faces are separated by the `usize::MAX` sentinel. Each cell is
            # emitted as [n_entries, n_faces, nv_0, ids..., nv_1, ids..., ...]
            # which is the pyvista/VTK polyhedron layout.
            n_cells = offsets.shape[0]
            if n_cells == 0:
                return np.array([], dtype=int), np.array([], dtype=int)

            data = np.asarray(conn, dtype=np.uintp)
            offsets = offsets.astype(np.intp)
            max_id = np.iinfo(np.uintp).max
            sent = data == max_id
            node_rank = np.cumsum(~sent, dtype=np.intp) - 1
            nodes = data[~sent].astype(np.int64)

            # `offsets` are cumulative cell ends, so `cell_starts` slice each
            # cell inside `data`. A face starts right after a sentinel or at a
            # cell start (cells may carry a trailing sentinel).
            n_nodes_per_cell = np.diff(np.r_[-1, node_rank[offsets - 1]])
            cell_starts = np.concatenate(([0], offsets[:-1]))

            is_face_start = np.zeros(sent.size, dtype=bool)
            is_face_start[1:] = sent[:-1]
            is_face_start[cell_starts] = True
            face_pos = np.flatnonzero(is_face_start)
            n_faces_per_cell = np.bincount(
                np.searchsorted(offsets, face_pos, side="right"), minlength=n_cells
            )
            cell_spec_len = 1 + n_faces_per_cell + n_nodes_per_cell

            # Face node counts are the distances between consecutive face starts
            # in the (ordered) node stream.
            face_start_node = node_rank[face_pos]
            face_n_nodes = np.diff(np.r_[face_start_node, nodes.size])

            cell_first_node = node_rank[cell_starts]

            # Three token kinds land at node positions: the cell entry length and
            # face count at each cell start, then each face's node count at the
            # face start. Tokens sharing a position keep plan order
            # (entry length < face count < face node count).
            insert_pos = np.concatenate(
                [cell_first_node, cell_first_node, face_start_node]
            )
            insert_val = np.concatenate([cell_spec_len, n_faces_per_cell, face_n_nodes])
            insert_prio = np.concatenate(
                [
                    np.zeros_like(cell_first_node),
                    np.ones_like(cell_first_node),
                    np.full_like(face_start_node, 2),
                ]
            )

            order = np.lexsort((insert_prio, insert_pos))
            insert_pos = insert_pos[order]
            insert_val = insert_val[order]

            n_insert = insert_pos.size
            insert_count = np.bincount(insert_pos, minlength=nodes.size)
            insert_cum = np.cumsum(insert_count)
            cells = np.empty(nodes.size + n_insert, dtype=np.intp)
            cells[np.arange(nodes.size) + insert_cum] = nodes
            insert_base = insert_pos + insert_cum[insert_pos] - insert_count[insert_pos]
            group_first = np.concatenate([[0], np.flatnonzero(np.diff(insert_pos)) + 1])
            in_group = np.arange(n_insert) - np.repeat(
                group_first, np.diff(np.r_[group_first, n_insert])
            )
            cells[insert_base + in_group] = insert_val

            elems_type = np.full(n_cells, mf_types_to_pv["PHED"], dtype=np.intp)
            return cells, elems_type

        conns = []
        et_typess = []
        fields_dict: dict[str, list[npt.NDArray[np.float64]]] = {f: [] for f in fields}
        for et in [*type_order, "PHED"]:
            if et not in blocks or (dim != "all" and mf_types_dim[et] != dim):
                continue

            if et == "PHED":
                conn, offsets = blocks[et]
                conn, et_types = _mf_phed_to_pv_connectivity(conn, offsets)
            elif et in ("QPOLY", "PGON"):
                conn, offsets = blocks[et]
                conn, et_types = _mf_poly_to_pv_connectivity(et, conn, offsets)
            else:
                conn, et_types = _mf_reg_to_pv_connectivity(
                    et, cast(np.ndarray, blocks[et])
                )
            conns.append(conn)
            et_typess.append(et_types)
            for f, v in fields.items():
                fields_dict[f].append(v[et])

        pv_conn = conns[0] if len(conns) == 1 else np.hstack(conns, dtype=int)
        pv_et_types = (
            et_typess[0] if len(et_typess) == 1 else np.hstack(et_typess, dtype=int)
        )

        pv_fields_dict = {f: np.hstack(fields_dict[f], dtype=float) for f in fields}

        if coords.shape[1] == 1:
            pv_coords = np.hstack((coords, np.zeros((coords.shape[0], 2))))
        elif coords.shape[1] == 2:
            pv_coords = np.hstack((coords, np.zeros((coords.shape[0], 1))))
        else:
            pv_coords = coords

        res = pv.UnstructuredGrid(pv_conn, pv_et_types, pv_coords)
        for field_name, field_values in pv_fields_dict.items():
            res.cell_data[field_name] = field_values

        # Node fields are point data: scatter from support (used nodes) to coord order.
        if with_fields:
            if isinstance(with_fields, bool):
                node_field_names = list(self.node_fields.keys())
            else:
                node_field_names = [n for n in self.node_fields if n in with_fields]
            ids_arr = self.node_block_ids()
            if ids_arr is not None and node_field_names:
                n_nodes = coords.shape[0]
                ids = np.asarray(ids_arr)
                for name in node_field_names:
                    values = np.asarray(self.node_fields[name].numpy(), dtype=float)
                    values = values.reshape(values.shape[0], -1)
                    if ids.size and (ids.min() < 0 or ids.max() >= n_nodes):
                        raise ValueError(
                            f"Node field '{name}' references a node outside the mesh"
                        )
                    point_values = np.full(
                        (n_nodes, values.shape[1]), np.nan, dtype=float
                    )
                    point_values[ids] = values
                    if values.shape[1] == 1:
                        point_values = point_values.reshape(n_nodes)
                    res.point_data[name] = point_values
        return res

    UMesh.to_meshio = to_meshio
    UMesh.to_mc = to_mc
    UMesh.to_pyvista = to_pyvista

    def from_mc(cls, mesh, fields=None):
        if not isinstance(mesh, (mc.MEDFileUMesh, mc.MEDCouplingUMesh)):
            raise TypeError(
                "Expected a MEDCouplingUMesh or MEDFileUMesh, got "
                f"{type(mesh).__name__}"
            )

        if isinstance(fields, mc.MEDCouplingFieldDouble):
            fields = (fields,)

        _mf_permutations = {
            "TET4": (0, 1, 3, 2),
            "TET10": (0, 1, 3, 2, 4, 8, 7, 6, 5, 9),
            "WEDGE6": (3, 4, 5, 0, 1, 2),
            "WEDGE15": (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 12, 13, 14),
            "HEX8": (4, 5, 6, 7, 0, 1, 2, 3),
        }

        _mc_codes = {
            0: "VERTEX",
            1: "SEG2",
            2: "SEG3",
            10: "SEG4",
            3: "TRI3",
            6: "TRI6",
            7: "TRI7",
            4: "QUAD4",
            8: "QUAD8",
            9: "QUAD9",
            14: "TET4",
            20: "TET10",
            16: "WEDGE6",
            25: "WEDGE15",
            18: "HEX8",
            5: "PGON",
            31: "PHED",
        }
        known_codes = np.array(sorted(_mc_codes), dtype=np.int64)
        known_types = [_mc_codes[int(c)] for c in known_codes]
        poly_types = {"PGON", "PHED"}

        def _type_labels(codes):
            idx = np.searchsorted(known_codes, codes)
            np.clip(idx, 0, len(known_codes) - 1, out=idx)
            hit = known_codes[idx] == codes
            labels = np.full(len(codes), -1, dtype=np.intp)
            labels[hit] = idx[hit]
            return labels

        def _extract_level(umesh):
            conn = umesh.getNodalConnectivity().toNumPyArray()
            conn_i = umesh.getNodalConnectivityIndex().toNumPyArray()
            n = umesh.getNumberOfCells()
            codes = conn[conn_i[:n]]
            labels = _type_labels(codes)
            unknown = codes[labels < 0]
            if len(unknown):
                codes_list = ", ".join(f"{c}" for c in np.unique(unknown))
                warnings.warn(
                    f"{len(unknown)} cells of unsupported MEDCoupling cell type "
                    f"(code(s) {codes_list}) skipped"
                )
            starts = conn_i[:n] + 1
            ends = conn_i[1 : n + 1]
            global_ids = {}
            for t, et in enumerate(known_types):
                sel = labels == t
                if np.any(sel):
                    global_ids[et] = np.nonzero(sel)[0]
            return conn, starts, ends, labels, global_ids

        def _gather(conn, starts, counts):
            n = len(counts)
            offsets = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets[1:])
            within = np.arange(offsets[-1]) - np.repeat(offsets[:-1], counts)
            entries = conn[np.repeat(starts, counts) + within]
            return offsets, within, entries

        def _build_blocks(res, conn, starts, ends, labels):
            for t, et in enumerate(known_types):
                sel = labels == t
                n_cells = np.count_nonzero(sel)
                if n_cells == 0:
                    continue
                counts = ends[sel] - starts[sel]
                if et in poly_types:
                    offsets, within, entries = _gather(conn, starts[sel], counts)
                    if et == "PGON":
                        data = entries
                        poly_offsets = offsets[1:]
                    else:
                        base = offsets[:-1] + np.arange(n_cells)
                        out = np.full(offsets[-1] + n_cells, -1, dtype=np.int64)
                        out[base.repeat(counts) + within] = entries
                        data = out
                        poly_offsets = offsets[1:] + np.arange(1, n_cells + 1)
                    res.add_poly_block(
                        et,
                        np.ascontiguousarray(data, dtype=np.uintp),
                        np.ascontiguousarray(poly_offsets, dtype=np.uintp),
                    )
                else:
                    nn = mf_types_num_node[et]
                    block = conn[starts[sel][:, None] + np.arange(nn)]
                    if et in _mf_permutations:
                        block = block[:, _mf_permutations[et]]
                    res.add_regular_block(
                        et, np.ascontiguousarray(block, dtype=np.uintp)
                    )

        if isinstance(mesh, mc.MEDFileUMesh):
            levels = [lev for lev in mesh.getNonEmptyLevelsExt() if lev != 1]
            level_meshes = [mesh.getMeshAtLevel(lev, False) for lev in levels]
        else:
            levels = [0]
            level_meshes = [mesh]

        ref_lev = 0 if 0 in levels else levels[0]
        coords = level_meshes[levels.index(ref_lev)].getCoords().toNumPyArray()
        space_dim = mesh.getSpaceDimension()

        level_data = [None] * len(levels)
        level_ids = [None] * len(levels)
        for j, (lev, umesh) in enumerate(zip(levels, level_meshes)):
            level_data[j] = _extract_level(umesh)
            level_ids[j] = level_data[j][4]

        res = cls(coords.reshape(-1, space_dim))

        for lev, (conn, starts, ends, labels, _) in zip(levels, level_data):
            _build_blocks(res, conn, starts, ends, labels)

        if isinstance(mesh, mc.MEDFileUMesh):
            handled = set()
            groups_by_name = {}
            for lev, ids in zip(levels, level_ids):
                for grp in mesh.getGroupsOnSpecifiedLev(lev):
                    handled.add(grp)
                    grp_ids = mesh.getGroupArr(lev, grp, False).toNumPyArray()
                    per_et = {}
                    for et, gids in ids.items():
                        local = np.nonzero(np.isin(gids, grp_ids))[0]
                        if len(local):
                            per_et[et] = local.astype(np.uintp)
                    if per_et:
                        groups_by_name.setdefault(grp, {}).update(per_et)
            for grp, per_et in groups_by_name.items():
                res.groups[grp] = per_et
            for grp in mesh.getGroupsOnSpecifiedLev(1):
                if grp not in handled:
                    warnings.warn(
                        f"Node group '{grp}' has no element at a cell level; "
                        "skipping it"
                    )

        if fields:
            for field in fields:
                ftype = field.getTypeOfField()
                fmesh = field.getMesh()
                lev = None
                for j, umesh in enumerate(level_meshes):
                    if fmesh is umesh or (
                        hasattr(fmesh, "isEqual") and fmesh.isEqual(umesh, 1e-12)
                    ):
                        lev = j
                        break
                if lev is None:
                    raise ValueError(
                        f"Field '{field.getName()}' is not attached to an "
                        "imported mesh level"
                    )

                if ftype == mc.ON_CELLS:
                    values = field.getArray().toNumPyArray()
                    n_cells = field.getNumberOfTuples()
                    n_comp = field.getNumberOfComponents()
                    values = values.reshape(n_cells, n_comp)
                    per_et = {}
                    for et, gids in level_ids[lev].items():
                        per_et[et] = values[gids]
                    res.set_field(field.getName(), per_et)
                elif ftype == mc.ON_NODES:
                    values = field.getArray().toNumPyArray()
                    n_nodes = field.getNumberOfTuples()
                    n_comp = field.getNumberOfComponents()
                    values = values.reshape(n_nodes, n_comp)
                    # mefikit node fields live on used nodes, while MED arrays
                    # cover every coordinate row.
                    used = np.asarray(res.used_nodes(), dtype=np.intp)
                    if used.size and int(used[-1]) >= n_nodes:
                        raise ValueError(
                            f"Node field '{field.getName()}' has {n_nodes} values "
                            f"but the mesh references node {int(used[-1])}"
                        )
                    if n_nodes != used.size:
                        if n_nodes != res.num_nodes():
                            raise ValueError(
                                f"Node field '{field.getName()}' has {n_nodes} "
                                f"values for {res.num_nodes()} mesh nodes"
                            )
                        values = values[used]
                    res.node_fields[field.getName()] = (
                        values if n_comp > 1 else values.reshape(-1)
                    )
                else:
                    raise ValueError(
                        "Only ON_CELLS or ON_NODES fields are supported "
                        f"(field '{field.getName()}' is {ftype})"
                    )

        return res

    UMesh.from_mc = classmethod(from_mc)

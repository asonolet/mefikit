"""Helpers to transfer node fields through the existing meshless transfers.

Node fields live on the node support, which is exposed as a point-cloud mesh
(VERTEX cells) so that the standard transfer operators can be reused.
"""

from __future__ import annotations

import numpy as np

import mefikit as mf


def node_support_mesh(mesh):
    """Build a VERTEX mesh whose cells are the node-support nodes.

    Node fields become cell fields on this mesh, in support order.
    Returns (mesh, ids).
    """
    ids = mesh.field_node_ids()
    if ids is None:
        raise ValueError("mesh has no node support")
    ids = np.asarray(ids)
    coords = np.ascontiguousarray(mesh.coords()[ids], dtype=float)
    vm = mf.UMesh(coords)
    conn = np.arange(len(ids), dtype=np.uintp).reshape(-1, 1)
    vm.add_regular_block("VERTEX", conn)
    for name in mesh.node_field_names():
        pair = mesh.node_field(name)
        if pair is None:
            continue
        _ids, values = pair
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        vm.set_field(name, {"VERTEX": values})
    return vm, ids


def transfer_node_to_node(src, tgt, transfer_cls, name, **kwargs):
    """Transfer a node field from src to tgt (both must have node support)."""
    src_vm, _ = node_support_mesh(src)
    tgt_vm, _ = node_support_mesh(tgt)
    tr = transfer_cls(src_vm, tgt_vm, **kwargs)
    tgt_vm.fields[name] = tr(mf.Field(name))
    vals = np.asarray(tgt_vm.fields[name].numpy(), dtype=float)
    tgt.set_node_field(name, vals)
    return tgt


def transfer_node_to_cell(src, tgt, transfer_cls, src_name, tgt_name=None, **kwargs):
    """Transfer a node field from src's nodes to tgt's cells."""
    src_vm, _ = node_support_mesh(src)
    tgt_name = tgt_name or src_name
    tr = transfer_cls(src_vm, tgt, **kwargs)
    tgt.fields[tgt_name] = tr(mf.Field(src_name))
    return tgt


def transfer_cell_to_node(src, tgt, transfer_cls, src_name, tgt_name=None, **kwargs):
    """Transfer a cell field from src to tgt's nodes."""
    tgt_vm, _ = node_support_mesh(tgt)
    tgt_name = tgt_name or src_name
    tr = transfer_cls(src, tgt_vm, **kwargs)
    tgt_vm.fields[src_name] = tr(mf.Field(src_name))
    vals = np.asarray(tgt_vm.fields[src_name].numpy(), dtype=float)
    tgt.set_node_field(tgt_name, vals)
    return tgt

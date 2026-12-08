#!/usr/bin/env python
"""Benchmark mefikit against medcoupling on equivalent mesh operations.

Run with:  uv run python tests/bench_vs_medcoupling.py

Covered operations
------------------
* remap-2d    : P0 conservative transfer on QUAD4 meshes (build/prepare + transfer)
* remap-2d-threads: same on large QUAD4 grids, for several Rayon thread counts
* remap-3d    : same on HEX8 meshes
* remap-3d-poly: same with the target converted to polyhedra (polyze / convertAllToPoly)
* merge-nodes : collapse coincident nodes on a duplicated-interface structured stack
* descend     : build the (dim-1) descending mesh (faces) of a hexa grid
* overlay     : 2D overlay/imprint of a fine grid with an embedded coarse grid
* stitch      : conform 2 stacked HEX8 layers sharing one matching interface
* conformize  : imprint a one-against-many interface (one big cell over an n x n layer)

Each step is timed with the median of ``N_ITER`` runs; medcoupling meshes are built
from the very same mefikit meshes via ``UMesh.to_mc()`` so both sides operate on the
identical geometry. A lightweight correctness cross-check is printed at the end.

medcoupling nature enum used for the remapping:
    IntensiveConservation = 37, ExtensiveConservation = 35
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time

import medcoupling as mc
import numpy as np

import mefikit as mf

N_ITER = 10

MC_INTENSIVE = 37
MC_EXTENSIVE = 35

# --- workloads -------------------------------------------------------------
N2D = 96  # 96x96 = 9216 QUAD4 cells
N2D_THREAD_SIZES = (256, 512, 1024)  # 65k to 1M QUAD4 cells (thread scaling)
THREAD_COUNTS = (1, 2, 4, 8)
THREAD_ITERS = 3
THREAD_APPLY_ITERS = 20
N3D = 16  # 16^3  = 4096 HEX8 cells
N3D_TO_2D = 16  # 16^3 source HEX8 cells -> 16^2 target QUAD4 surface cells
NPOLY = 16  # poly remap target, 16^3 source
MERGE_N = 24  # 2 stacked 24x24 HEX8 layers with a duplicated interface
DESCEND_N = 24  # 24^3 hexa grid -> faces
OVERLAY_N = 32  # 32x32 grid overlayed by an embedded 8x8 block
STITCH_N = 24  # 24x24x1 HEX8 layers, stacked
STITCH_NZ = 2  # number of stacked layers -> one shared interface
STITCH_TOL = 1e-9
CONFORMIZE_N = 24  # n x n layer under one big cell -> n*n + 1 cells

RTOL = 1e-9
ATOL = 1e-9


def median_time(fn, n=N_ITER) -> float:
    """Median wall time of ``fn`` over ``n`` runs, in milliseconds."""
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e3)


def mc_mesh(mesh: mf.UMesh, dim: int) -> mc.MEDCouplingUMesh:
    """The medcoupling twin of a mefikit mesh (to_mc, mesh dimension set)."""
    m = mesh.to_mc()
    m.setMeshDimension(dim)
    return m


def mc_field(mmesh: mc.MEDCouplingUMesh, vals: np.ndarray, nature: int, name="T"):
    f = mc.MEDCouplingFieldDouble(mc.ON_CELLS, mc.ONE_TIME)
    a = mc.DataArrayDouble(np.ascontiguousarray(vals.ravel()))
    a.setName(name)
    f.setArray(a)
    f.setMesh(mmesh)
    f.setNature(nature)
    return f


def used_nodes(mesh: mf.UMesh) -> int:
    ids = np.concatenate([np.asarray(b) for b in mesh.blocks().values()])
    return int(np.unique(ids).size)


def used_nodes_any(mesh: mf.UMesh) -> int:
    """`used_nodes` for meshes that may hold `PHED` blocks.

    A `PHED` block is a (connectivity, offsets) pair: only the connectivity holds node ids, and
    it separates faces with `usize::MAX`, which is not a node.
    """
    flat = [
        np.asarray(block[0] if isinstance(block, tuple) else block).ravel()
        for block in mesh.blocks().values()
    ]
    ids = np.concatenate(flat)
    return int(np.unique(ids[ids != np.iinfo(np.uint64).max]).size)


def area_2d(mesh: mf.UMesh) -> float:
    """Total 2D area from mefikit's own per-cell measures."""
    return float(sum(np.asarray(v).sum() for v in mesh.measure().values()))


def field_2d(n: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xc, yc = (i + 0.5) / n, (j + 0.5) / n
    return (1.0 + 0.5 * np.sin(2 * np.pi * xc) * np.cos(np.pi * yc)).reshape(-1, 1)


def field_3d(n: int) -> np.ndarray:
    i, j, k = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    xc, yc, zc = (i + 0.5) / n, (j + 0.5) / n, (k + 0.5) / n
    return (
        1.0 + 0.5 * np.sin(2 * np.pi * xc) * np.cos(np.pi * yc) * np.cos(np.pi * zc)
    ).reshape(-1, 1)


def dump_merged_mesh(n: int) -> mf.UMesh:
    """Two stacked HEX8 layers; the shared interface is duplicated (2 node sets)."""
    gx = np.linspace(0.0, 1.0, n + 1)
    px, py = np.meshgrid(gx, gx, indexing="ij")
    z0 = np.c_[px.ravel(), py.ravel(), np.zeros((n + 1) ** 2)]
    z1 = np.c_[px.ravel(), py.ravel(), np.ones((n + 1) ** 2)]
    coords = np.ascontiguousarray(np.vstack([z0, z1, z1, z0 + 2.0]), np.float64)

    nid = lambda i, j, l: l * (n + 1) ** 2 + i * (n + 1) + j
    conn = []
    for i in range(n):
        for j in range(n):
            conn.append(
                [
                    nid(i, j, 0),
                    nid(i + 1, j, 0),
                    nid(i + 1, j + 1, 0),
                    nid(i, j + 1, 0),
                    nid(i, j, 1),
                    nid(i + 1, j, 1),
                    nid(i + 1, j + 1, 1),
                    nid(i, j + 1, 1),
                ]
            )
    for i in range(n):
        for j in range(n):
            conn.append(
                [
                    nid(i, j, 2),
                    nid(i + 1, j, 2),
                    nid(i + 1, j + 1, 2),
                    nid(i, j + 1, 2),
                    nid(i, j, 3),
                    nid(i + 1, j, 3),
                    nid(i + 1, j + 1, 3),
                    nid(i, j + 1, 3),
                ]
            )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("HEX8", np.ascontiguousarray(np.array(conn), np.uintp))
    return mesh


def hex_slabs(n: int, nz: int):
    """`nz` stacked n x n x 1 HEX8 slabs whose interfaces are duplicated (no shared nodes).

    Returns the list of separate slabs, which is what ``mefikit.stitch`` consumes, and a single
    HEX8 mesh holding the very same cells, which is what MEDCoupling consumes.
    """
    g = np.linspace(0.0, 1.0, n + 1)
    px, py = np.meshgrid(g, g, indexing="ij")
    xy = np.c_[px.ravel(), py.ravel()]
    s = n + 1
    face = lambda i, j, l: [
        l * s * s + i * s + j,
        l * s * s + (i + 1) * s + j,
        l * s * s + (i + 1) * s + j + 1,
        l * s * s + i * s + j + 1,
    ]
    hexa = [[*face(i, j, 0), *face(i, j, 1)] for i in range(n) for j in range(n)]

    slabs = []
    for k in range(nz):
        coords = np.ascontiguousarray(
            np.vstack(
                [
                    np.c_[xy, np.full(xy.shape[0], k / nz)],
                    np.c_[xy, np.full(xy.shape[0], (k + 1) / nz)],
                ]
            ),
            np.float64,
        )
        mesh = mf.UMesh(coords)
        mesh.add_regular_block("HEX8", np.ascontiguousarray(np.array(hexa), np.uintp))
        slabs.append(mesh)

    # Same cells, one mesh: layer `k` occupies the node planes `2k` (z = k / nz) and `2k + 1`
    # (z = (k + 1) / nz), so consecutive planes hold two distinct node sets at the same
    # coordinates: the duplicated interface that MEDCoupling has to merge.
    coords = np.ascontiguousarray(
        np.vstack(
            [
                np.c_[xy, np.full(xy.shape[0], ((k + 1) // 2) / nz)]
                for k in range(2 * nz)
            ]
        ),
        np.float64,
    )
    conn = np.ascontiguousarray(
        np.vstack([np.array(hexa) + 2 * k * s * s for k in range(nz)]), np.uintp
    )
    whole = mf.UMesh(coords)
    whole.add_regular_block("HEX8", conn)
    return slabs, whole


def plane_surface_3d(xs, ys, z: float) -> mf.UMesh:
    """Structured QUAD4 surface mesh in the plane ``z``."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    x, y = np.meshgrid(xs, ys, indexing="ij")
    coords = np.ascontiguousarray(np.c_[x.ravel(), y.ravel(), np.full(x.size, z)])
    conn = []
    ny = len(ys)
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            n0 = i * ny + j
            conn.append([n0, n0 + ny, n0 + ny + 1, n0 + 1])
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("QUAD4", np.ascontiguousarray(np.array(conn), np.uintp))
    return mesh


# --- remap timing + validation ---------------------------------------------
def bench_remap(dim: int, n: int, build_iter, poly: bool = False):
    """Returns (mf_build, mc_prepare, mf_apply, mc_transfer, checks)."""
    x = np.linspace(0.0, 1.0, n + 1)
    axes = [x] * dim
    shift = [0.5 / n] + [0.0] * (dim - 1)
    et = "QUAD4" if dim == 2 else "HEX8"
    vals = field_2d(n) if dim == 2 else field_3d(n)

    src = mf.build_cmesh(*axes)
    tgt = mf.build_cmesh(*[a + s for a, s in zip(axes, shift)])
    if poly:
        tgt = tgt.polyze()

    sm = mc_mesh(src, dim)
    tm = mc_mesh(mf.build_cmesh(*[a + s for a, s in zip(axes, shift)]), dim)
    if poly:
        tm.convertAllToPoly()

    # --- timing: build / prepare ---
    def mf_build():
        mf.ConservativeP0(src, tgt)

    vt = mc.MEDCouplingRemapper()

    def mc_prepare():
        vt.prepare(sm, tm, "P0P0")

    t_mf_build = median_time(mf_build, build_iter)
    t_mc_prepare = median_time(mc_prepare, build_iter)

    # --- timing: transfer ---
    src.set_field("T", {et: np.ascontiguousarray(vals)})
    op = mf.ConservativeP0(src, tgt)

    def mf_apply():
        op.apply_update(src, "T", tgt, "T", def_val=0.0)

    field = mc_field(sm, vals, MC_INTENSIVE)
    vt.prepare(sm, tm, "P0P0")

    def mc_transfer():
        vt.transferField(field, 0.0)

    t_mf_apply = median_time(mf_apply)
    t_mc_transfer = median_time(mc_transfer)

    # --- checks ---
    checks = {}

    def read_mf():
        parts = [np.asarray(v).ravel() for v in tgt.fields["T"].values().values()]
        return np.concatenate(parts)

    op.apply_update(src, "T", tgt, "T", def_val=0.0)
    out_mf = read_mf()
    out_mc = np.asarray(vt.transferField(field, 0.0).getArray().getValues())

    if not poly:
        diff = np.max(np.abs(out_mf - out_mc))
        checks["intensive match (mefi==mc)"] = (
            np.allclose(out_mf, out_mc, rtol=RTOL, atol=ATOL),
            diff,
        )

    # Extensive semantics differ between the two libraries:
    #   mefikit extensive=True  -> target cell integrals (mass): out_i = int_tgt_i f
    #   medcoupling EXTENSIVE   -> conservative weights that preserve the input sum
    # To compare both on the same footing, run on a *coincident* grid (full coverage)
    # and feed medcoupling the per-cell source integrals f*vol so that both totals are
    # the total mass  sum(f)*vol. Both must equal the analytic total mass.
    vol = 1.0 / n**dim
    mass_analytic = float(vals.sum() * vol)
    cs = mf.build_cmesh(*axes)
    ct = cs.polyze() if poly else mf.build_cmesh(*axes)
    cs.set_field("T", {et: np.ascontiguousarray(vals)})
    opc = mf.ConservativeP0(cs, ct)
    opc.apply_update(cs, "T", ct, "T", def_val=0.0, extensive=True)
    parts = [np.asarray(v).ravel() for v in ct.fields["T"].values().values()]
    mass_mf = float(np.concatenate(parts).sum())
    csm = mc_mesh(cs, dim)
    ctm = mc_mesh(mf.build_cmesh(*axes), dim)
    if poly:
        ctm.convertAllToPoly()
    mass_mc = float(
        np.asarray(
            vt.transferField(mc_field(csm, vals * vol, MC_EXTENSIVE), 0.0)
            .getArray()
            .getValues()
        ).sum()
    )
    tol = max(1e-9, mass_analytic * 1e-9)
    checks["mass (mefi == analytic)"] = (
        abs(mass_mf - mass_analytic) <= tol,
        (round(mass_analytic, 10), round(mass_mf, 10)),
    )
    checks["mass (mc == mefi)"] = (
        abs(mass_mc - mass_mf) <= tol,
        (round(mass_mf, 10), round(mass_mc, 10)),
    )

    return t_mf_build, t_mc_prepare, t_mf_apply, t_mc_transfer, checks


def bench_remap_2d():
    return bench_remap(2, N2D, build_iter=10, poly=False)


def bench_remap_2d_thread_worker() -> dict:
    """Time the 2D conservative P0 build/apply on this process' Rayon pool."""
    results = {}
    for n in N2D_THREAD_SIZES:
        x = np.linspace(0.0, 1.0, n + 1)
        src = mf.build_cmesh(x, x)
        tgt = mf.build_cmesh(x + 0.5 / n, x)
        src.set_field("T", {"QUAD4": field_2d(n)})

        # Warm up the allocator and any lazily initialized Rayon state.
        mf.ConservativeP0(src, tgt)

        build_times = []
        for _ in range(THREAD_ITERS):
            start = time.perf_counter()
            op = mf.ConservativeP0(src, tgt)
            build_times.append(time.perf_counter() - start)

        apply_times = []
        for _ in range(THREAD_APPLY_ITERS):
            start = time.perf_counter()
            op.eval("T")
            apply_times.append(time.perf_counter() - start)

        results[n] = {
            "build": float(np.median(build_times) * 1e3),
            "apply": float(np.median(apply_times) * 1e3),
        }
    return results


def bench_remap_2d_threads():
    """Time the 2D conservative P0 transfer for several Rayon thread counts.

    Rayon reads ``RAYON_NUM_THREADS`` when its global pool is initialized, so each thread
    count runs in a fresh interpreter of this same script.
    """
    rows = []
    for count in THREAD_COUNTS:
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = str(count)
        proc = subprocess.run(
            [sys.executable, __file__, "--thread-worker"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        for n, metrics in payload.items():
            rows.append((count, int(n), metrics["build"], metrics["apply"]))

    baseline = {}
    for count, n, build, apply in rows:
        if count == 1:
            baseline[(n, "build")] = build
            baseline[(n, "apply")] = apply

    print()
    print("=" * 70)
    print("2D conservative P0 thread scaling (mefikit only, half-cell shift)")
    print("=" * 70)
    print(
        f"grids: {', '.join(f'{n}^2' for n in N2D_THREAD_SIZES)} QUAD4 cells, "
        f"threads: {', '.join(map(str, THREAD_COUNTS))}"
    )
    print(f"iterations: {THREAD_ITERS} builds, {THREAD_APPLY_ITERS} applies (medians)")
    print()
    print(
        f"  {'threads':>7} {'cells':>9} {'build ms':>10} {'speedup':>8} "
        f"{'apply ms':>10} {'speedup':>8}"
    )
    print("  " + "-" * 58)
    for count, n, build, apply in sorted(rows, key=lambda row: (row[1], row[0])):
        build_speedup = baseline.get((n, "build"), build) / build
        apply_speedup = baseline.get((n, "apply"), apply) / apply
        print(
            f"  {count:>7d} {n * n:>9d} {build:>10.2f} {build_speedup:>7.2f}x "
            f"{apply:>10.2f} {apply_speedup:>7.2f}x"
        )


def bench_remap_3d():
    return bench_remap(3, N3D, build_iter=10, poly=False)


def bench_remap_3d_poly():
    return bench_remap(3, NPOLY, build_iter=5, poly=True)


def bench_remap_3d_to_2d():
    """Volume -> surface conservative remap, checked against MEDCoupling P0P0."""
    n = N3D_TO_2D
    x = np.linspace(0.0, 1.0, n + 1)
    src = mf.build_cmesh(x, x, x)
    tgt = plane_surface_3d(
        np.linspace(0.01, 0.99, n + 1),
        np.linspace(0.02, 0.98, n + 1),
        0.4,
    )
    vals = field_3d(n)

    sm = mc_mesh(src, 3)
    tm = mc_mesh(tgt, 2)

    def mf_build():
        mf.ConservativeP0(src, tgt)

    remapper = mc.MEDCouplingRemapper()

    def mc_prepare():
        remapper.prepare(sm, tm, "P0P0")

    t_mf_build = median_time(mf_build, 10)
    t_mc_prepare = median_time(mc_prepare, 10)

    src.set_field("T", {"HEX8": np.ascontiguousarray(vals)})
    operator = mf.ConservativeP0(src, tgt)

    def mf_apply():
        operator.apply_update(src, "T", tgt, "T", def_val=0.0)

    field = mc_field(sm, vals, MC_INTENSIVE)
    remapper.prepare(sm, tm, "P0P0")

    def mc_transfer():
        remapper.transferField(field, 0.0)

    t_mf_apply = median_time(mf_apply)
    t_mc_transfer = median_time(mc_transfer)

    operator.apply_update(src, "T", tgt, "T", def_val=0.0)
    out_mf = np.concatenate(
        [np.asarray(v).ravel() for v in tgt.fields["T"].values().values()]
    )
    out_mc = np.asarray(remapper.transferField(field, 0.0).getArray().getValues())

    checks = {
        "intensive match (mefi==mc)": (
            np.allclose(out_mf, out_mc, rtol=RTOL, atol=ATOL),
            float(np.max(np.abs(out_mf - out_mc))),
        )
    }

    # Mefikit extensive is the integral over the target: MC intensive * target measure.
    ext_operator = mf.ConservativeP0(src, tgt)
    ext_operator.apply_update(src, "T", tgt, "T", def_val=0.0, extensive=True)
    out_mf_ext = np.concatenate(
        [np.asarray(v).ravel() for v in tgt.fields["T"].values().values()]
    )
    target_area = np.asarray(tgt.measure()["QUAD4"]).ravel()
    expected_ext = out_mc * target_area
    checks["extensive == mc_int * target_area"] = (
        np.allclose(out_mf_ext, expected_ext, rtol=RTOL, atol=ATOL),
        float(np.max(np.abs(out_mf_ext - expected_ext))),
    )

    return t_mf_build, t_mc_prepare, t_mf_apply, t_mc_transfer, checks


def bench_merge():
    mesh = dump_merged_mesh(MERGE_N)
    mm = mesh.to_mc()
    t_mf = median_time(lambda: mesh.merge_nodes(1e-12))
    t_mc = median_time(lambda: mm.mergeNodes(1e-12))
    used_after = used_nodes(mesh.merge_nodes(1e-12))
    mc_ref = mc_mesh(mesh, 3)
    mc_ref.mergeNodes(1e-12)
    nodes_after = mc_ref.getNumberOfNodes()
    return (
        t_mf,
        t_mc,
        {
            "used nodes == 1875": (used_after == 1875, used_after),
            "mc nodes == mefi": (nodes_after == used_after, (used_after, nodes_after)),
        },
    )


def bench_descend():
    n = DESCEND_N
    axes = [np.linspace(0.0, 1.0, n + 1)] * 3
    mesh = mf.build_cmesh(*axes)
    mm = mc_mesh(mesh, 3)
    t_mf = median_time(functools.partial(mesh.descend))
    t_mc = median_time(functools.partial(mm.buildDescendingConnectivity))
    f_mf = int(mesh.descend().blocks()["QUAD4"].shape[0])
    f_mc = int(mm.buildDescendingConnectivity()[0].getNumberOfCells())
    expected = 3 * n * n * (n + 1)  # faces of a structured n^3 hexa grid
    return (
        t_mf,
        t_mc,
        {
            "faces == 3 n^2 (n+1)": (
                (f_mf == expected) and (f_mc == expected),
                (expected, f_mf, f_mc),
            )
        },
    )


def bench_overlay():
    n = OVERLAY_N
    m1 = mf.build_cmesh(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 1.0, n + 1))
    m2 = mf.build_cmesh(np.linspace(0.2, 0.7, 9), np.linspace(0.2, 0.7, 9))
    m1m = mc_mesh(m1, 2)
    m2m = mc_mesh(m2, 2)
    t_mf = median_time(lambda: m1.overlay(m2), 5)
    t_mc = median_time(
        lambda: mc.MEDCouplingUMesh.Intersect2DMeshes(m1m, m2m, 1e-12), 5
    )
    a_mf = area_2d(m1.overlay(m2))
    a_mc = float(
        sum(
            mc.MEDCouplingUMesh.Intersect2DMeshes(m1m, m2m, 1e-12)[0]
            .getMeasureField(True)
            .getArray()
            .getValues()
        )
    )
    return (
        t_mf,
        t_mc,
        {
            "area == 1 (both)": (
                abs(a_mf - 1.0) < ATOL and abs(a_mc - 1.0) < ATOL,
                (a_mf, a_mc),
            )
        },
    )


def bench_stitch():
    """Returns (mf_stitch, mc_conformize3D, checks).

    The input keeps the interface *exactly matching* but duplicated (two node sets at the same
    coordinates), which is the most favourable input MEDCoupling can be given. Its
    ``conformize3D`` precondition is that no two nodes be closer than ``eps``, so the duplicated
    interface is welded away with ``mergeNodes`` first; on an exactly matching interface
    ``conformize3D`` then has nothing left to do. mefikit does the welding and any refinement
    within ``stitch`` itself.
    """
    n, nz = STITCH_N, STITCH_NZ
    slabs, whole = hex_slabs(n, nz)

    def mc_conform():
        # `conformize3D` is polyhedron-only and rejects coincident nodes, so `mergeNodes` and
        # `convertAllToPoly` are part of the work.
        mesh = mc_mesh(whole, 3)
        mesh.mergeNodes(STITCH_TOL)
        mesh.convertAllToPoly()
        mesh.conformize3D(STITCH_TOL)

    t_mf = median_time(lambda: mf.stitch(slabs, STITCH_TOL))
    t_mc = median_time(mc_conform)

    out = mf.stitch(slabs, STITCH_TOL)
    mesh = mc_mesh(whole, 3)
    mesh.mergeNodes(STITCH_TOL)
    mesh.convertAllToPoly()
    mesh.conformize3D(STITCH_TOL)

    n_cells = nz * n * n
    n_nodes = 3 * (n + 1) ** 2
    vol_mf = float(sum(np.asarray(v).sum() for v in out.measure().values()))
    vol_mc = float(np.asarray(mesh.getMeasureField(True).getArray().getValues()).sum())
    nodes_mf = used_nodes_any(out)
    nodes_mc = int(mesh.getNumberOfNodes())
    return (
        t_mf,
        t_mc,
        {
            f"cells == {n_cells} (both)": (
                (out.num_elements() == n_cells)
                and (mesh.getNumberOfCells() == n_cells),
                (out.num_elements(), mesh.getNumberOfCells()),
            ),
            "volume == 1 (both)": (
                (abs(vol_mf - 1.0) < ATOL) and (abs(vol_mc - 1.0) < ATOL),
                (round(vol_mf, 10), round(vol_mc, 10)),
            ),
            # Both sides weld the duplicated interface nodes away: mefikit in `stitch`,
            # MEDCoupling with `mergeNodes`.
            f"used nodes == {n_nodes} (both)": (
                (nodes_mf == n_nodes) and (nodes_mc == n_nodes),
                (nodes_mf, nodes_mc),
            ),
        },
    )


def mismatched_slab(n: int) -> mf.UMesh:
    """An `n x n x 1` HEX8 layer under one big HEX8 spanning the whole footprint.

    The big cell's bottom face is a single quad while the layer below tiles the very same
    square, and the two parts share the four corner node ids of the interface: a
    partition-like non-conformity with no duplicated node. That is exactly the case
    MEDCoupling documents for ``conformize3D`` (it rejects coincident nodes and computes no
    real face intersection), and a case ``mefikit.conformize`` imprints as well.
    """
    g = np.linspace(0.0, 1.0, n + 1)
    px, py = np.meshgrid(g, g, indexing="ij")
    xy = np.c_[px.ravel(), py.ravel()]
    s = n + 1
    face = lambda i, j, l: [
        l * s * s + i * s + j,
        l * s * s + (i + 1) * s + j,
        l * s * s + (i + 1) * s + j + 1,
        l * s * s + i * s + j + 1,
    ]
    cells = [[*face(i, j, 0), *face(i, j, 1)] for i in range(n) for j in range(n)]

    # The big cell stands on the four corner node ids of the fine top plane (z = 0.5) and
    # reaches up to z = 1 with its own four corners, in the same (i, j) traversal as above.
    top_plane = s * s
    corners = [0, n * s, n * s + n, n]  # (0, 0), (n, 0), (n, n), (0, n)
    cells.append(
        [top_plane + c for c in corners] + [2 * top_plane + k for k in range(4)]
    )

    coords = np.ascontiguousarray(
        np.vstack(
            [
                np.c_[xy, np.zeros((top_plane,))],
                np.c_[xy, np.full((top_plane,), 0.5)],
                np.array(
                    [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]
                ),
            ]
        ),
        np.float64,
    )
    mesh = mf.UMesh(coords)
    mesh.add_regular_block("HEX8", np.ascontiguousarray(np.array(cells), np.uintp))
    return mesh


def bench_conformize():
    """Returns (mf_conformize, mc_conformize3D, checks).

    Both libraries get the very same mesh (see `mismatched_slab`): one big cell over a fine
    layer, a partition-like interface without any duplicated node. MEDCoupling's side runs the
    workflow its API expects -- ``convertAllToPoly`` (the method is polyhedron-only), then
    ``conformize3D``, then the ``orientCorrectlyPolyhedrons`` healing step shown in its user
    guide, without which the swapped-in faces keep the orientation they had in the cells below
    and the mesh measures wrong.
    """
    n = CONFORMIZE_N
    whole = mismatched_slab(n)

    def mc_conform():
        mesh = mc_mesh(whole, 3)
        mesh.convertAllToPoly()
        mesh.conformize3D(STITCH_TOL)
        mesh.orientCorrectlyPolyhedrons()

    t_mf = median_time(lambda: mf.conformize(whole, STITCH_TOL))
    t_mc = median_time(mc_conform)

    out = mf.conformize(whole, STITCH_TOL)
    mesh = mc_mesh(whole, 3)
    mesh.convertAllToPoly()
    mesh.conformize3D(STITCH_TOL)
    mesh.orientCorrectlyPolyhedrons()

    rep_mf = mf.is_conform(out, STITCH_TOL)
    rep_mc = mf.is_conform(mf.UMesh.from_mc(mesh), STITCH_TOL)
    n_cells = n * n + 1
    n_nodes = 2 * (n + 1) ** 2 + 4
    vol_mf = float(sum(np.asarray(v).sum() for v in out.measure().values()))
    vol_mc = float(np.asarray(mesh.getMeasureField(True).getArray().getValues()).sum())
    nodes_mf = used_nodes_any(out)
    nodes_mc = int(mesh.getNumberOfNodes())
    return (
        t_mf,
        t_mc,
        {
            f"cells == {n_cells} (both)": (
                (out.num_elements() == n_cells)
                and (mesh.getNumberOfCells() == n_cells),
                (out.num_elements(), mesh.getNumberOfCells()),
            ),
            "volume == 1 (both)": (
                (abs(vol_mf - 1.0) < ATOL) and (abs(vol_mc - 1.0) < ATOL),
                (round(vol_mf, 10), round(vol_mc, 10)),
            ),
            # Neither side creates nor drops a node: the imprint reuses the layer's nodes.
            f"nodes == {n_nodes} (both)": (
                (nodes_mf == n_nodes) and (nodes_mc == n_nodes),
                (nodes_mf, nodes_mc),
            ),
            # The two outputs are cross-judged by mefikit's own diagnostic.
            "mefi output conformal": (rep_mf.is_conform, rep_mf.n_issues),
            "mc output conformal (by mefikit)": (rep_mc.is_conform, rep_mc.n_issues),
        },
    )


# --- main -------------------------------------------------------------------
def row(case, step, mf_t, mc_t):
    ratio = mc_t / mf_t if mf_t > 0 else float("inf")
    print(f"  {case:18s} {step:18s} {mf_t:12.3f} {mc_t:12.3f} {ratio:9.1f}x")


def show_checks(tag, checks):
    for label, (ok, info) in checks.items():
        status = "OK " if ok else "FAIL"
        print(f"    [{status}] {tag}: {label}  {info}")


def main():
    if "--thread-worker" in sys.argv:
        print(json.dumps(bench_remap_2d_thread_worker()))
        return

    print("=" * 70)
    print("mefikit vs medcoupling benchmark")
    print("=" * 70)
    print(f"workloads: remap-2d {N2D}^2, remap-3d {N3D}^3, remap-3d-poly {NPOLY}^3,")
    print(f"           remap-3d-2d {N3D_TO_2D}^3 HEX8 -> {N3D_TO_2D}^2 QUAD4 surface,")
    print(f"           merge-nodes {MERGE_N}x{MERGE_N}x2 (duplicated interface),")
    print(f"           descend {DESCEND_N}^3, overlay {OVERLAY_N}^2 (+ embedded 8x8),")
    print(
        f"           stitch {STITCH_N}x{STITCH_N}x{STITCH_NZ} HEX8 layers "
        f"({STITCH_N * STITCH_N * STITCH_NZ} cells, matching interface),"
    )
    print(
        f"           conformize {CONFORMIZE_N}x{CONFORMIZE_N} layer + 1 big cell "
        f"({CONFORMIZE_N * CONFORMIZE_N + 1} cells, one-against-many interface),"
    )
    print(
        f"           thread scaling: remap-2d {N2D_THREAD_SIZES} at {THREAD_COUNTS} threads"
    )
    print(f"iterations: {N_ITER} per step (medians)")
    print()
    print(
        f"  {'case':<18s} {'step':<18s} {'mefikit ms':>12s} {'medcoup ms':>12s} {'mc/mf':>9s}"
    )
    print("  " + "-" * 66)

    checks_all = {}

    for name, fn in [
        ("remap-2d", bench_remap_2d),
        ("remap-3d", bench_remap_3d),
        ("remap-3d-poly", bench_remap_3d_poly),
        ("remap-3d-2d", bench_remap_3d_to_2d),
    ]:
        b, p, a, tr, checks = fn()
        row(name, "build/prepare", b, p)
        row(name, "transfer", a, tr)
        checks_all[name] = checks

    b, p, checks = bench_merge()
    row("merge-nodes", "merge", b, p)
    checks_all["merge-nodes"] = checks

    for name, fn in [
        ("descend", bench_descend),
        ("overlay", bench_overlay),
        ("stitch", bench_stitch),
        ("conformize", bench_conformize),
    ]:
        a, b, checks = fn()
        row(name, "run", a, b)
        checks_all[name] = checks

    print("  " + "-" * 66)
    print()
    print("correctness cross-checks (same geometry on both sides):")
    for tag, checks in checks_all.items():
        show_checks(tag, checks)

    bench_remap_2d_threads()

    print()
    print("done.")


if __name__ == "__main__":
    main()

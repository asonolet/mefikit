"""Generate mesh renderings for the technical note with mefikit + PyVista.

Run with the repository environment (PyVista is an optional dependency of
mefikit, included in the development environment):

    python make_mesh_figs.py

Produces, next to this script in ``figs/``, white-background renderings for:

- ``champ_cube.png``: polygon-outlined field on a structured mesh.
- ``extrusion_courbe.png``: parallel extrusion along a 3D line.
- ``transformation.png``: column of rotated copies built with ``duplicate``.
- ``couture.png``: stitching of independently meshed blocks.
- ``selection_complexe.png``: composed 3D selection extracted as a sub-mesh.
- ``champ_regional.png``: regional overwrite of a field by a selection.
- ``bulles_composantes.png``: spheres isolated by selection, cracking and
  connected components.
- ``transfert_surface.png``: measure transferred between two curved surfaces.
- ``coupe_oblique.png``: oblique slice of a volume carrying a transferred field.
- ``gradient.png``: gradient reconstructed by moving least squares.
- ``overlay_booleens.png``: 2D boolean overlay operations (matplotlib).
- ``empreinte_quadratique.png``: quadratic imprint with exact circular arcs
  (matplotlib).

All examples are built with ``mefikit`` and rendered off-screen by PyVista
on a white background, for print legibility.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.patches import Polygon as MplPolygon

import mefikit as mf

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

pv.OFF_SCREEN = True
STEEL = "#35618e"
FILL = "#7fa6b8"


def save(plotter, name, zoom=None):
    plotter.reset_camera()
    if zoom is not None:
        plotter.camera.zoom(zoom)
    path = OUT / name
    plotter.screenshot(str(path))
    plotter.close()
    print("wrote", path)


def champ_cube():
    mesh = mf.build_cmesh(
        np.linspace(0.0, 1.0, 30), np.linspace(0.0, 1.0, 20), np.linspace(0.0, 1.0, 10)
    )
    mesh.fields["T"] = 1.0 + 2.0 * mf.X
    pl = pv.Plotter(window_size=(1200, 950))
    pl.add_mesh(
        mesh.to_pyvista(),
        scalars="T",
        show_edges=True,
        line_width=2,
        edge_color="black",
    )
    save(pl, "champ_cube.png", zoom=0.82)


def extrusion_courbe():
    # Curvilinear sweep (extrude_curv): a 2D base is swept along a half-circle.
    base = mf.build_cmesh([0.0, 1.0], [0.0, 1.0])
    n = 20
    line = np.c_[
        np.zeros(n),
        np.cos(np.linspace(0.0, np.pi, n)),
        np.sin(np.linspace(0.0, np.pi, n)),
    ]
    extruded = base.extrude_curv(line)
    pl = pv.Plotter(window_size=(1200, 950))
    pl.add_mesh(extruded.to_pyvista(dim="all"), show_edges=True, color=FILL)
    save(pl, "extrusion_courbe.png")


def transformation():
    bloc = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    pas = mf.Transform.translation([0, 0, 1.5]) @ mf.Transform.rotation(
        [0, 0, 1], np.pi / 4
    )
    colonne = bloc.duplicate(pas, 3)
    pl = pv.Plotter(window_size=(1000, 950))
    pl.add_mesh(colonne.to_pyvista(), show_edges=True, color=FILL)
    save(pl, "transformation.png")


def couture():
    plate = mf.build_cmesh([0.0, 2.0], [0.0, 2.0], [0.0, 1.0])
    block = mf.build_cmesh([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [1.0, 2.0])
    other = mf.build_cmesh([0.0, 1.0, 1.9], [1.5, 2.0], [1.0, 2.0])
    stitched = mf.stitch([plate, block, other])
    pl = pv.Plotter(window_size=(1200, 950))
    pl.add_mesh(stitched.to_pyvista(), show_edges=True, color=FILL)
    save(pl, "couture.png")


def selection_complexe():
    axis = np.linspace(0.0, 1.0, 20)
    volumes = mf.build_cmesh(axis, axis, axis)
    sphere = mf.sel.sphere([0.5, 0.5, 0.5], 0.5)
    clip_x = mf.sel.bbox([0.5, -np.inf, -np.inf], [np.inf, np.inf, np.inf])
    clip_z = mf.sel.bbox([-np.inf, -np.inf, -np.inf], [np.inf, np.inf, 0.5])
    expr = (clip_x & sphere & clip_z) | (sphere & ~clip_x & ~clip_z)
    sub = volumes.select(expr).to_mesh()
    pl = pv.Plotter(window_size=(1200, 950))
    pl.add_mesh(sub.to_pyvista(), show_edges=True, color=FILL)
    save(pl, "selection_complexe.png")


def champ_regional():
    x = np.linspace(0.0, 2.0, 31)
    y = np.linspace(0.0, 1.0, 21)
    mesh = mf.build_cmesh(x, y)
    mesh.fields["T"] = mf.X + mf.Y
    region = mf.sel.rect([0.6, 0.25], [1.4, 0.75])
    mean_t = mesh.select(region).mean("T")
    before = mesh.fields["T"].values()["QUAD4"].reshape(20, 30).copy()
    mesh.fields["T"][region] = mean_t
    after = mesh.fields["T"].values()["QUAD4"].reshape(20, 30)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=200, sharex=True, sharey=True)
    for ax, data, title in zip(
        axes,
        (before, after),
        ("Champ initial", "Après réécriture de la zone"),
    ):
        im = ax.pcolormesh(x, y, data, shading="flat", cmap="viridis", vmin=0, vmax=3)
        ax.add_patch(
            plt.Rectangle(
                (0.6, 0.25),
                0.8,
                0.5,
                fill=False,
                edgecolor="white",
                linewidth=2,
                linestyle="--",
            )
        )
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("x")
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 0.5, 1])
    axes[0].set_ylabel("y")
    axes[1].text(
        1.0,
        0.5,
        f"T = {mean_t:.1f}".replace(".", ","),
        ha="center",
        va="center",
        color="white",
        fontsize=12,
        weight="bold",
    )
    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        orientation="horizontal",
        fraction=0.06,
        pad=0.17,
        label="T",
    )
    fig.savefig(OUT / "champ_regional.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "champ_regional.png")


def bulles():
    rng = np.random.default_rng(seed=123)
    r, nb = 0.17, 15
    xc = rng.uniform(r, 3.0 - r, nb)
    yc = rng.uniform(r, 1.0 - r, nb)
    zc = rng.uniform(r, 1.0 - r, nb)
    volumes = mf.build_cmesh(
        np.linspace(0.0, 3.0, 61), np.linspace(0.0, 1.0, 21), np.linspace(0.0, 1.0, 21)
    )
    spheres = [mf.sel.sphere([x, y, z], r) for x, y, z in zip(xc, yc, zc)]
    union = spheres[0]
    for s in spheres[1:]:
        union = union | s
    inner = volumes.select(union).to_mesh()
    components = inner.connected_components()

    pl = pv.Plotter(window_size=(1300, 800))
    pl.add_mesh(
        volumes.boundaries().to_pyvista(),
        color="#9db3c8",
        show_edges=True,
        opacity=0.35,
    )
    cmap = plt.get_cmap("tab10")
    for i, comp in enumerate(components):
        pl.add_mesh(
            comp.to_pyvista(),
            color=cmap(i % 10).rgb if hasattr(cmap(i), "rgb") else cmap(i % 10)[:3],
            show_edges=False,
        )
    save(pl, "bulles_composantes.png")


def sin_mesh(n=20):
    x = np.linspace(0.0, 1.0, n)
    coords = np.c_[x, 0.1 * np.sin(x * 2.0 * np.pi)]
    conn = np.c_[np.arange(0, n - 1, dtype=np.uintp), np.arange(1, n, dtype=np.uintp)]
    res = mf.UMesh(coords)
    res.add_regular_block("SEG2", conn)
    return res.extrude(np.linspace(0.0, 1.0, n) ** 2)


def transfert_surface():
    coarse = sin_mesh(9)
    coarse.measure_update()
    fine = sin_mesh(20)
    tr = mf.transfer.InverseDistance(coarse, fine)
    fine.fields["Measure"] = tr("Measure")

    vals = np.asarray(fine.fields["Measure"].numpy(), dtype=float)
    clim = (float(vals.min()), float(vals.max()))

    def render(mesh, with_bar):
        pl = pv.Plotter(window_size=(900, 850))
        pl.add_mesh(
            mesh.to_pyvista(),
            scalars="Measure",
            smooth_shading=True,
            clim=clim,
            show_scalar_bar=with_bar,
        )
        pl.reset_camera()
        img = pl.screenshot()
        pl.close()
        return img

    img_src = render(coarse, with_bar=False)
    img_tgt = render(fine, with_bar=True)

    # Side-by-side composition with a transfer arrow, as in the scheme figure.
    fig, axes = plt.subplots(
        1, 3, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 0.14, 1]}
    )
    axes[0].imshow(img_src)
    axes[0].set_title("Source : surface grossière", fontsize=12)
    axes[1].axis("off")
    axes[2].imshow(img_tgt)
    axes[2].set_title("Cible raffinée : champ transféré", fontsize=12)
    for ax in (axes[0], axes[2]):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[1].annotate(
        "",
        xy=(0.95, 0.5),
        xytext=(0.05, 0.5),
        xycoords="axes fraction",
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#1f3a5f",
            "lw": 3,
            "mutation_scale": 35,
        },
    )
    axes[1].text(
        0.5, 0.62, "transfert", ha="center", va="center", fontsize=12, color="#1f3a5f"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    path = OUT / "transfert_surface.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def coupe_oblique():
    axis = np.linspace(0.0, 1.0, 11)
    volume = mf.build_cmesh(axis, axis, axis)
    volume.fields["T"] = mf.X + 2.0 * mf.Y + 3.0 * mf.Z
    surface = volume.slice([0.37, 0.42, 0.51], [0.7, 1.1, 1.3])
    surface.fields["T"] = mf.transfer.ConstantPiecewise(volume, surface)("T")
    pl = pv.Plotter(window_size=(1200, 950))
    pl.add_mesh(volume.to_pyvista(), style="wireframe", color="#9db3c8", opacity=0.35)
    pl.add_mesh(surface.to_pyvista(), scalars="T", show_edges=True)
    save(pl, "coupe_oblique.png")


def gradient():
    n = 41
    src = mf.build_cmesh(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n))
    src.fields["f"] = (mf.X * np.pi).sin() * (mf.Y * np.pi).sin()
    grad = mf.Gradient(src, k=12)
    gvals = np.asarray(grad.eval("f")["QUAD4"], dtype=float)
    cx = np.asarray(src.eval(mf.X)["QUAD4"]).ravel()
    cy = np.asarray(src.eval(mf.Y)["QUAD4"]).ravel()
    step = 6  # few evaluation points: the scalar field stays visible underneath
    side = round(np.sqrt(cx.size))
    sel = np.s_[::step, ::step]
    gx = cx.reshape(side, side)[sel].ravel()
    gy = cy.reshape(side, side)[sel].ravel()
    gv = gvals.reshape(side, side, 2)[sel].reshape(-1, 2)
    pts = np.c_[gx, gy, np.full(gx.shape, 0.02)]
    vecs = np.c_[gv[:, 0], gv[:, 1], np.zeros(pts.shape[0])]
    cloud = pv.PolyData(pts)
    cloud["grad"] = vecs
    arrows = cloud.glyph(orient="grad", scale="grad", factor=0.055, geom=pv.Arrow())

    pl = pv.Plotter(window_size=(1200, 950))
    pl.add_mesh(src.to_pyvista(), scalars="f", show_edges=False)
    # Fuchsia arrows: readable on the viridis field, unlike red shades.
    pl.add_mesh(arrows, color="#ff00ff")
    save(pl, "gradient.png")


# ---------------------------------------------------------------------------
# 2D figures (matplotlib, white axes, French labels)
# ---------------------------------------------------------------------------
def arc_points(p0, pm, p1, npts=25):
    """Sample the circular arc through p0, pm, p1 (straight if collinear)."""
    p0, pm, p1 = (np.asarray(p, dtype=float) for p in (p0, pm, p1))
    d = 2.0 * (
        p0[0] * (pm[1] - p1[1]) + pm[0] * (p1[1] - p0[1]) + p1[0] * (p0[1] - pm[1])
    )
    if abs(d) < 1e-14:
        return np.array([p0, pm, p1])
    ux = (
        (p0[0] ** 2 + p0[1] ** 2) * (pm[1] - p1[1])
        + (pm[0] ** 2 + pm[1] ** 2) * (p1[1] - p0[1])
        + (p1[0] ** 2 + p1[1] ** 2) * (p0[1] - pm[1])
    ) / d
    uy = (
        (p0[0] ** 2 + p0[1] ** 2) * (p1[0] - pm[0])
        + (pm[0] ** 2 + pm[1] ** 2) * (p0[0] - p1[0])
        + (p1[0] ** 2 + p1[1] ** 2) * (pm[0] - p0[0])
    ) / d
    c = np.array([ux, uy])
    a0 = np.arctan2(*(p0 - c)[::-1])
    am = np.arctan2(*(pm - c)[::-1])
    a1 = np.arctan2(*(p1 - c)[::-1])
    ccw_total = (a1 - a0) % (2 * np.pi)
    ccw_mid = (am - a0) % (2 * np.pi)
    if ccw_mid <= ccw_total:
        angs = a0 + np.linspace(0, ccw_total, npts)
    else:
        angs = a0 - np.linspace(0, (a0 - a1) % (2 * np.pi), npts)
    r = np.linalg.norm(p0 - c)
    return c + r * np.c_[np.cos(angs), np.sin(angs)]


def cell_boundary(coords, conn, etype):
    """Boundary points of one 2D cell (arcs sampled for quadratic cells)."""
    conn = np.asarray(conn)
    if etype in ("QUAD8", "QPOLY"):
        n = len(conn) // 2
        verts, mids = conn[:n], conn[n:]
        pts = []
        for i in range(n):
            pts.append(
                arc_points(
                    coords[verts[i]], coords[mids[i]], coords[verts[(i + 1) % n]]
                )[:-1]
            )
        return np.vstack(pts)
    if etype == "QUAD4":
        return np.vstack([coords[conn], coords[conn[:1]]])
    return coords[conn]


def draw_mesh(ax, mesh, title, colors=None, bounds=None):
    coords = np.asarray(mesh.coords(), dtype=float)
    k = 0
    palette = colors or ["#7fa6b8"]
    for etype, block in mesh.blocks().items():
        if isinstance(block, tuple):
            flat, offsets = (
                np.asarray(block[0]).astype(int),
                np.asarray(block[1]).astype(int),
            )
            starts = np.concatenate([[0], offsets[:-1]])
            cells = [flat[s:e] for s, e in zip(starts, offsets)]
        else:
            cells = list(np.asarray(block))
        for conn in cells:
            bnd = cell_boundary(coords, conn, etype)
            fc = palette[k % len(palette)]
            ax.add_patch(
                MplPolygon(
                    bnd, closed=True, facecolor=fc, edgecolor="#35618e", linewidth=0.7
                )
            )
            k += 1
    if bounds is not None:
        ax.set_xlim(*bounds)
        ax.set_ylim(*bounds)
    else:
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        pad = 0.05 * np.maximum(hi - lo, 0.1)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#9db3c8")


def overlay_booleens():
    op = mf.OverlayOperation
    x = np.linspace(0.0, 3.0, 4)
    m1 = mf.build_cmesh(x, x)
    m2 = mf.build_cmesh(x + 1.25, x + 1.25)
    panels = [
        ("Maillage 1", m1),
        ("Maillage 2 (décalé)", m2),
        ("Union", m1.overlay(m2, op.UNION)),
        ("Intersection", m1.overlay(m2, op.INTERSECTION)),
        ("Différence", m1.overlay(m2, op.DIFFERENCE)),
        ("Différence symétrique", m1.overlay(m2, op.SYMMETRIC_DIFFERENCE)),
        ("Empreinte de 2 dans 1", m1.overlay(m2, op.IMPRINT)),
        ("Empreinte de 1 dans 2", m2.overlay(m1, op.IMPRINT)),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(8.5, 11))
    for ax, (title, mesh) in zip(axes.ravel(), panels):
        draw_mesh(ax, mesh, title, bounds=(-0.2, 4.45))
    fig.tight_layout()
    path = OUT / "overlay_booleens.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def empreinte_quadratique():
    # Unit square whose four mid-side nodes bulge outward by 0.2: every edge
    # is a circular arc, so the cutter rectangle intersects arcs on all sides
    # (same construction as the overlay notebook).
    coords = np.array(
        [
            [0, 0],
            [1, 0],
            [1, 1],
            [0, 1],
            [0.5, -0.2],
            [1.2, 0.5],
            [0.5, 1.2],
            [-0.2, 0.5],
        ],
        dtype=float,
    )
    subject = mf.UMesh(coords)
    subject.add_regular_block(
        "QUAD8", np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.uintp)
    )
    cutter = mf.build_cmesh([-0.25, 0.5, 1.25], [0.25, 0.75])
    imprinted = subject.overlay(cutter, mf.OverlayOperation.IMPRINT)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    # Left: subject + cutter outline
    ax = axes[0]
    bnd = cell_boundary(coords, np.arange(8), "QUAD8")
    ax.add_patch(
        MplPolygon(
            bnd, closed=True, facecolor="#7fa6b8", edgecolor="#35618e", linewidth=1.2
        )
    )
    cc = np.asarray(cutter.coords(), dtype=float)
    # cutter cells as orange outline
    for row in np.asarray(cutter.blocks()["QUAD4"]):
        pts = cc[row]
        ax.plot(
            np.r_[pts[:, 0], pts[0, 0]],
            np.r_[pts[:, 1], pts[0, 1]],
            color="#e08a1e",
            linewidth=2,
        )
    ax.set_title("Cellule quadratique et rectangle découpant", fontsize=11)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(-0.45, 1.45)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    # Right: imprinted pieces, distinct pastel colors
    palette = ["#7fb069", "#e0a458", "#d1603d", "#7fa6b8"]
    draw_mesh(
        axes[1], imprinted, "Après empreinte : les arcs sont conservés", colors=palette
    )
    fig.tight_layout()
    path = OUT / "empreinte_quadratique.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    champ_cube()
    extrusion_courbe()
    transformation()
    couture()
    selection_complexe()
    champ_regional()
    bulles()
    transfert_surface()
    coupe_oblique()
    gradient()
    overlay_booleens()
    empreinte_quadratique()

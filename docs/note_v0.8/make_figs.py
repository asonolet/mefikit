"""Generate the two schematic figures of the technical note.

Run with the repository environment, from this directory or anywhere:

    python make_figs.py

Produces, next to this script in ``figs/``:

- ``schema_transfert.png``: prepare once / apply many times transfer scheme.
- ``schema_architecture.png``: core, bindings and distribution scheme.
- ``schema_chaine.png``: simulation chain, actors and mefikit transverse band.
- ``familles_elements.png``: element families encountered in simulation chains.
- ``schema_publication.png``: commit to publication release chain.
- ``schema_validation.png``: validation funnel, what each stage settles.
- ``performances_operations.png``: speed ratios for mesh operations.
- ``performances_transferts.png``: conservative transfer ratios and polyhedral
  preparation scaling (data from tests/bench_vs_medcoupling.py).

Only matplotlib (and its bundled DejaVu fonts) is required.
"""

from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.patches import Polygon as MplPolygon

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

NAVY = "#1f3a5f"
STEEL = "#35618e"
LIGHT = "#dbe7f3"
ACCENT = "#c96a1e"
GREY = "#5a6b7d"


def box(ax, x, y, w, h, face, edge, text, fs=11, color="white", weight="bold"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.4,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=color,
        weight=weight,
    )


def arrow(ax, xy1, xy2, label=None, lx=0, ly=0, color=NAVY, lw=1.6):
    ax.add_patch(
        FancyArrowPatch(
            xy1, xy2, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw
        )
    )
    if label:
        ax.text(
            (xy1[0] + xy2[0]) / 2 + lx,
            (xy1[1] + xy2[1]) / 2 + ly,
            label,
            ha="center",
            va="center",
            fontsize=10,
            color=color,
        )


# --------------------------------------------------------------------------
# 1) Transfer scheme: prepare once, apply to many fields
# --------------------------------------------------------------------------
def transfer_schema():
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Source grid (left), coarse
    ax.text(
        1.15,
        3.85,
        "Maillage source",
        ha="center",
        fontsize=12,
        weight="bold",
        color=NAVY,
    )
    for i in range(3):
        for j in range(3):
            ax.add_patch(
                Rectangle(
                    (0.35 + 0.55 * i, 0.9 + 0.55 * j),
                    0.5,
                    0.5,
                    facecolor=LIGHT,
                    edgecolor=STEEL,
                    lw=1.1,
                )
            )

    # Sparse weights matrix (middle)
    ax.text(
        5.0,
        3.85,
        "Poids du transfert",
        ha="center",
        fontsize=12,
        weight="bold",
        color=NAVY,
    )
    n = 9
    cell = 0.19
    x0, y0 = 5.0 - n * cell / 2, 1.0
    # band-like sparse pattern
    import numpy as np

    rng = np.random.default_rng(7)
    for r in range(n):
        for c in range(n):
            if abs(r - c) <= 2 and rng.random() < 0.75:
                ax.add_patch(
                    Rectangle(
                        (x0 + c * cell, y0 + r * cell),
                        cell * 0.82,
                        cell * 0.82,
                        facecolor=ACCENT,
                        edgecolor="none",
                    )
                )
    ax.add_patch(
        Rectangle(
            (x0 - 0.04, y0 - 0.04),
            n * cell + 0.08,
            n * cell + 0.08,
            fill=False,
            edgecolor=GREY,
            lw=1.0,
        )
    )

    # Target grid (right), finer
    ax.text(
        8.85,
        3.85,
        "Maillage cible",
        ha="center",
        fontsize=12,
        weight="bold",
        color=NAVY,
    )
    for i in range(5):
        for j in range(5):
            ax.add_patch(
                Rectangle(
                    (7.75 + 0.42 * i, 0.9 + 0.42 * j),
                    0.38,
                    0.38,
                    facecolor="#fbe3cf",
                    edgecolor=ACCENT,
                    lw=0.9,
                )
            )

    arrow(ax, (2.35, 2.0), (3.9, 2.0), "préparation\n(une fois)", ly=0.55)
    arrow(ax, (6.1, 2.0), (7.65, 2.0), "application\n(chaque champ)", ly=0.55)

    ax.text(
        5.0,
        0.45,
        "intersections de cellules, recherche des voisines, assemblage épars",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        5.0,
        0.12,
        "produit matrice creuse par vecteur de valeurs",
        ha="center",
        fontsize=10,
        color=GREY,
    )

    fig.tight_layout()
    fig.savefig(OUT / "schema_transfert.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# 2) Software architecture and distribution scheme
# --------------------------------------------------------------------------
def architecture_schema():
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # User languages (top floor)
    box(
        ax, 0.3, 4.55, 2.9, 0.62, STEEL, NAVY, "Python\n(NumPy, PyVista, meshio)", fs=10
    )
    box(ax, 3.55, 4.55, 2.9, 0.62, STEEL, NAVY, "C++")
    box(ax, 6.8, 4.55, 2.9, 0.62, STEEL, NAVY, "Rust  (bibliothèque directe)")

    # Distribution channels (between user languages and bindings)
    box(
        ax, 0.3, 3.55, 2.9, 0.55, "#e8eef4", GREY, "PyPI  (wheels)", color=NAVY, fs=10.5
    )
    box(
        ax,
        3.55,
        3.55,
        2.9,
        0.55,
        "#e8eef4",
        GREY,
        "Spack  (paquet C++)",
        color=NAVY,
        fs=10.5,
    )
    box(
        ax,
        6.8,
        3.55,
        2.9,
        0.55,
        "#e8eef4",
        GREY,
        "crates.io  /  docs.rs",
        color=NAVY,
        fs=10.5,
    )

    # Bindings row
    box(
        ax,
        0.3,
        2.55,
        2.9,
        0.62,
        LIGHT,
        STEEL,
        "extension mefipy\n(PyO3, Maturin)",
        color=NAVY,
        fs=10,
    )
    box(
        ax,
        3.55,
        2.55,
        2.9,
        0.62,
        LIGHT,
        STEEL,
        "interface C++ mince (cxx)",
        color=NAVY,
        fs=10.5,
    )
    box(
        ax,
        6.8,
        2.55,
        2.9,
        0.62,
        LIGHT,
        STEEL,
        "api Rust idiomatique",
        color=NAVY,
        fs=10.5,
    )

    # Core at the bottom (wide enough that the three arrows land on its top edge)
    box(
        ax,
        0.9,
        1.15,
        8.2,
        1.0,
        NAVY,
        NAVY,
        "Cœur mefikit\nUMesh, champs, outils : topologie, géométrie,\ntransferts, sélections, entrées-sorties",
        fs=11,
    )

    for xc in (1.75, 5.0, 8.25):
        arrow(ax, (xc, 4.55), (xc, 4.15), color=GREY, lw=1.2)
        arrow(ax, (xc, 3.55), (xc, 3.22), color=GREY, lw=1.2)
        arrow(ax, (xc, 2.55), (xc, 2.20), color=GREY, lw=1.2)

    ax.text(
        5.0,
        0.6,
        "Paquets produits par Cargo et l'intégration continue (générée par Maturin pour les wheels Python).",
        ha="center",
        va="center",
        fontsize=10.5,
        color=GREY,
    )
    fig.tight_layout()
    fig.savefig(OUT / "schema_architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chaine_simulation():
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    stages = [
        ("1. Préparation\ndu maillage", "construire, transformer,\nréparer"),
        ("2. Simulation\net couplage", "transférer les champs\nentre discrétisations"),
        ("3. Post-traitement", "sélectionner, réduire,\nextraire"),
    ]
    xs = [0.2, 3.55, 6.9]
    w = 2.9
    for x, (stage, role) in zip(xs, stages):
        box(ax, x, 2.45, w, 0.8, STEEL, NAVY, stage, fs=12)
        box(ax, x, 1.25, w, 0.8, NAVY, NAVY, "mefikit : " + role, fs=10.5)
        arrow(ax, (x + w / 2, 2.45), (x + w / 2, 2.1))
    for x1, x2 in pairwise(xs):
        arrow(ax, (x1 + w + 0.05, 2.85), (x2 - 0.05, 2.85))
    fig.tight_layout()
    fig.savefig(OUT / "schema_chaine.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "schema_chaine.png")


def familles_elements():
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.0))
    for ax in axes.ravel():
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")

    def base(ax, label):
        ax.set_title(label, fontsize=11, color=NAVY, pad=2)
        for s in ax.spines.values():
            s.set_visible(False)

    # SEG2: segment with 2 nodes
    ax = axes[0, 0]
    ax.plot([-0.8, 0.8], [0, 0], color=STEEL, lw=2.5)
    ax.plot([-0.8, 0.8], [0, 0], "o", color=NAVY, ms=7)
    base(ax, "SEG2 — arête")

    # TRI3
    ax = axes[0, 1]
    ax.add_patch(
        MplPolygon(
            [[-0.8, -0.6], [0.8, -0.6], [0, 0.8]],
            closed=True,
            facecolor=LIGHT,
            edgecolor=STEEL,
            lw=1.8,
        )
    )
    ax.plot([-0.8, 0.8, 0, -0.8], [-0.6, -0.6, 0.8, -0.6], "o", color=NAVY, ms=5)
    base(ax, "TRI3 — triangle")

    # QUAD4
    ax = axes[0, 2]
    sq = [[-0.75, -0.75], [0.75, -0.75], [0.75, 0.75], [-0.75, 0.75]]
    ax.add_patch(MplPolygon(sq, closed=True, facecolor=LIGHT, edgecolor=STEEL, lw=1.8))
    ax.plot([p[0] for p in sq], [p[1] for p in sq], "o", color=NAVY, ms=5)
    base(ax, "QUAD4 — quadrilatère")

    # HEX8: projected cube (front and back faces joined by edges)
    ax = axes[0, 3]
    front = [(-0.55, -0.7), (0.55, -0.7), (0.55, 0.4), (-0.55, 0.4)]
    back = [(-0.15, -0.3), (0.95, -0.3), (0.95, 0.8), (-0.15, 0.8)]
    for poly in (front, back):
        xs_ = [q[0] for q in poly] + [poly[0][0]]
        ys_ = [q[1] for q in poly] + [poly[0][1]]
        ax.plot(xs_, ys_, color=STEEL, lw=1.8)
        ax.add_patch(
            MplPolygon(poly, closed=True, facecolor=LIGHT, edgecolor="none", alpha=0.55)
        )
    for a, b in zip(front, back):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=STEEL, lw=1.8)
    pts = front + back
    ax.plot([q[0] for q in pts], [q[1] for q in pts], "o", color=NAVY, ms=5)
    base(ax, "HEX8 — hexaèdre")

    # TET4: triangle with apex
    ax = axes[1, 0]
    tri = [[-0.8, -0.6], [0.8, -0.6], [0, 0.75]]
    apex = [0.15, -0.05]
    ax.add_patch(MplPolygon(tri, closed=True, facecolor=LIGHT, edgecolor=STEEL, lw=1.8))
    for q in tri:
        ax.plot([q[0], apex[0]], [q[1], apex[1]], color=STEEL, lw=1.4)
    ax.plot(
        [q[0] for q in tri] + [apex[0]],
        [q[1] for q in tri] + [apex[1]],
        "o",
        color=NAVY,
        ms=5,
    )
    base(ax, "TET4 — tétraèdre")

    # PGON: hexagon (variable nodes)
    ax = axes[1, 1]
    ang = np.linspace(0, 2 * np.pi, 7)[:-1] + 0.3
    hexpts = np.c_[0.85 * np.cos(ang), 0.85 * np.sin(ang)]
    ax.add_patch(
        MplPolygon(hexpts, closed=True, facecolor=LIGHT, edgecolor=STEEL, lw=1.8)
    )
    ax.plot(hexpts[:, 0], hexpts[:, 1], "o", color=NAVY, ms=5)
    base(ax, "PGON — polygone")

    # PHED: hexagon with inner vertex (polyhedron sketch)
    ax = axes[1, 2]
    ax.add_patch(
        MplPolygon(hexpts, closed=True, facecolor=LIGHT, edgecolor=STEEL, lw=1.8)
    )
    center = np.array([0.05, 0.1])
    for q in hexpts:
        ax.plot([q[0], center[0]], [q[1], center[1]], color=STEEL, lw=1.2)
    ax.plot(
        np.r_[hexpts[:, 0], center[0]],
        np.r_[hexpts[:, 1], center[1]],
        "o",
        color=NAVY,
        ms=5,
    )
    base(ax, "PHED — polyèdre")

    # QUAD8: square with bulging mid-side nodes (quadratic Bezier edges)
    ax = axes[1, 3]
    corners = [
        np.array([-0.7, -0.7]),
        np.array([0.7, -0.7]),
        np.array([0.7, 0.7]),
        np.array([-0.7, 0.7]),
    ]
    mids = [
        np.array([0.0, -1.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([-1.0, 0.0]),
    ]

    def arc(p0, pm, p1, npts=30):
        # Circular arc through p0, pm, p1 (mid-side node lies on the arc).
        d = 2.0 * (
            p0[0] * (pm[1] - p1[1]) + pm[0] * (p1[1] - p0[1]) + p1[0] * (p0[1] - pm[1])
        )
        c = np.array(
            [
                (
                    (p0[0] ** 2 + p0[1] ** 2) * (pm[1] - p1[1])
                    + (pm[0] ** 2 + pm[1] ** 2) * (p1[1] - p0[1])
                    + (p1[0] ** 2 + p1[1] ** 2) * (p0[1] - pm[1])
                )
                / d,
                (
                    (p0[0] ** 2 + p0[1] ** 2) * (p1[0] - pm[0])
                    + (pm[0] ** 2 + pm[1] ** 2) * (p0[0] - p1[0])
                    + (p1[0] ** 2 + p1[1] ** 2) * (pm[0] - p0[0])
                )
                / d,
            ]
        )
        a0 = np.arctan2(*(p0 - c)[::-1])
        am = np.arctan2(*(pm - c)[::-1])
        a1 = np.arctan2(*(p1 - c)[::-1])
        if (am - a0) % (2 * np.pi) <= (a1 - a0) % (2 * np.pi):
            angs = a0 + np.linspace(0, (a1 - a0) % (2 * np.pi), npts)
        else:
            angs = a0 - np.linspace(0, (a0 - a1) % (2 * np.pi), npts)
        return c + np.linalg.norm(p0 - c) * np.c_[np.cos(angs), np.sin(angs)]

    loop = []
    for i in range(4):
        loop.append(arc(corners[i], mids[i], corners[(i + 1) % 4])[:-1])
    ax.add_patch(
        MplPolygon(
            np.vstack(loop),
            closed=True,
            facecolor="#fbe3cf",
            edgecolor="#c96a1e",
            lw=1.8,
        )
    )
    allpts = corners + mids
    ax.plot([q[0] for q in allpts], [q[1] for q in allpts], "o", color=NAVY, ms=5)
    base(ax, "QUAD8 — quadratique")

    fig.tight_layout()
    fig.savefig(OUT / "familles_elements.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "familles_elements.png")


def schema_publication():
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    steps = [
        (0.25, "Commit", 1.9),
        (2.4, "CI : formatage,\nclippy, tests, couverture", 2.3),
        (5.0, "PR de version\nrelue", 1.9),
        (7.15, "Étiquette\nvX.Y.Z", 1.9),
    ]
    for x, label, w in steps:
        box(ax, x, 3.15, w, 0.8, STEEL, NAVY, label, fs=11)
    for x1, x2 in [(2.2, 2.4), (4.75, 5.0), (6.95, 7.15)]:
        arrow(ax, (x1, 3.55), (x2, 3.55))

    dests = [
        (0.25, "PyPI\nwheels automatiques"),
        (2.6, "crates.io + docs.rs\npackage Rust"),
        (5.35, "Spack\népingle vérifiée"),
        (7.5, "Documentation\nGitHub Pages"),
    ]
    for x, label in dests:
        box(ax, x, 1.55, 2.25, 0.8, "#e8eef4", GREY, label, color=NAVY, fs=10.5)
        arrow(ax, (8.1, 3.15), (x + 1.12, 2.4), color=GREY, lw=1.2)
    ax.text(
        5.0,
        0.85,
        "Artefacts attestés, publication par jetons à portée limitée propre à chaque registre.",
        ha="center",
        va="center",
        fontsize=10.5,
        color=GREY,
    )
    fig.tight_layout()
    fig.savefig(OUT / "schema_publication.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "schema_publication.png")


def schema_validation():
    fig, ax = plt.subplots(figsize=(10, 5.0), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    rows = [
        ("Proposition de code", "le compilateur statue en quelques secondes"),
        ("Compilateur + clippy", "cohérence : types, emprunts, motifs suspects"),
        ("Tests Rust et Python", "fonctionnement et cas limites"),
        (
            "Recoupement numérique",
            "justesse des valeurs calculées (MEDCoupling, analytique)",
        ),
        ("Bancs d'essai publiés", "performances mesurées, géométries identiques"),
    ]
    widths = [5.6, 5.0, 4.4, 3.8, 3.2]
    y = 4.25
    for (label, note), w in zip(rows, widths):
        x = (10 - w) / 2 - 1.2
        box(
            ax,
            x,
            y - 0.62,
            w,
            0.62,
            LIGHT if y > 2 else STEEL,
            STEEL,
            label,
            color=NAVY if y > 2 else "white",
            fs=11,
        )
        ax.text(
            x + w + 0.25,
            y - 0.31,
            note,
            ha="left",
            va="center",
            fontsize=10.5,
            color=GREY,
        )
        if y > 1.3:
            arrow(ax, (5 - 1.2, y - 0.62), (5 - 1.2, y - 0.9), color=GREY, lw=1.2)
        y -= 0.92
    fig.tight_layout()
    fig.savefig(OUT / "schema_validation.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "schema_validation.png")


def performances_operations():
    ops = [
        "Fusion de nœuds",
        "Descente dimensionnelle",
        "Superposition 2D",
        "Fissuration",
    ]
    ratios = [1.2, 2.1, 7.3, 8.8]
    fig, ax = plt.subplots(figsize=(8.5, 3.3), dpi=200)
    y = np.arange(len(ops))
    ax.barh(y, ratios, height=0.55, color=STEEL)
    ax.set_yticks(y, ops)
    ax.invert_yaxis()
    for yi, r in zip(y, ratios):
        label = f"{r:g}".replace(".", ",") + "×"
        ax.text(r + 0.18, yi, label, va="center", fontsize=10.5, color=NAVY)
    ax.axvline(1.0, color=GREY, linestyle="--", linewidth=1)
    ax.set_xlim(0, 10)
    ax.set_xlabel("Rapport des temps MEDCoupling / mefikit (×)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(
        OUT / "performances_operations.png", bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
    print("wrote", OUT / "performances_operations.png")


def performances_transferts():
    cases = ["2D", "3D structuré", "3D polyédrique"]
    prep = [1.5, 2.8, 18.6]
    apply = [5.7, 27.1, 28.6]
    cells = ["100", "200", "400"]
    poly_factors = [42, 64, 73]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.2), dpi=200, gridspec_kw={"width_ratios": [1.35, 1]}
    )

    y = np.arange(len(cases))
    h = 0.36
    ax1.barh(
        y - h / 2, prep, height=h, color=LIGHT, edgecolor=STEEL, label="Préparation"
    )
    ax1.barh(y + h / 2, apply, height=h, color=STEEL, label="Application")
    ax1.set_yticks(y, cases)
    ax1.invert_yaxis()
    for yi, v in zip(y - h / 2, prep):
        ax1.text(
            v + 0.4,
            yi,
            f"{v:g}".replace(".", ",") + "×",
            va="center",
            fontsize=10,
            color=NAVY,
        )
    for yi, v in zip(y + h / 2, apply):
        ax1.text(
            v + 0.4,
            yi,
            f"{v:g}".replace(".", ",") + "×",
            va="center",
            fontsize=10,
            color=NAVY,
        )
    ax1.axvline(1.0, color=GREY, linestyle="--", linewidth=1)
    ax1.set_xlim(0, 34)
    ax1.set_xlabel("Rapport des temps MEDCoupling / mefikit (×)")
    ax1.legend(frameon=False, loc="upper right")
    ax1.set_title(
        "Transferts conservatifs par dimension", loc="left", color=NAVY, fontsize=11.5
    )
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    x = np.arange(len(cells))
    ax2.bar(x, poly_factors, width=0.55, color=ACCENT)
    ax2.set_xticks(x, cells)
    ax2.set_ylim(0, 85)
    for xi, f in zip(x, poly_factors):
        ax2.text(xi, f + 2, f"{f}×", ha="center", fontsize=10.5, color=NAVY)
    ax2.set_xlabel("Nombre de cellules")
    ax2.set_ylabel("Rapport des temps (×)")
    ax2.set_title(
        "Préparation polyédrique selon la taille", loc="left", color=NAVY, fontsize=11.5
    )
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(
        OUT / "performances_transferts.png", bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
    print("wrote", OUT / "performances_transferts.png")


if __name__ == "__main__":
    transfer_schema()
    architecture_schema()
    chaine_simulation()
    familles_elements()
    schema_publication()
    schema_validation()
    performances_operations()
    performances_transferts()
    print("wrote", OUT / "schema_transfert.png")
    print("wrote", OUT / "schema_architecture.png")

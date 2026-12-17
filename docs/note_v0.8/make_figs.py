"""Generate the two schematic figures of the technical note.

Run with the repository environment, from this directory or anywhere:

    python make_figs.py

Produces, next to this script in ``figs/``:

- ``schema_transfert.png``: prepare once / apply many times transfer scheme.
- ``schema_architecture.png``: core, bindings and distribution scheme.

Only matplotlib (and its bundled DejaVu fonts) is required.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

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


if __name__ == "__main__":
    transfer_schema()
    architecture_schema()
    print("wrote", OUT / "schema_transfert.png")
    print("wrote", OUT / "schema_architecture.png")

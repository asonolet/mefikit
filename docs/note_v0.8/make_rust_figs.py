"""Generate the figures of the technical note on Rust for scientific computing.

Run with the repository environment, from this directory or anywhere:

    python make_rust_figs.py

Produces, next to this script in ``figs/``:

- ``rust_rayon_scaling.png``: measured Rayon scaling on this workstation
  (median of 3 runs, release build): dense GEMM 1024^3 and a Gray-Scott
  reaction-diffusion kernel, 1024x1024 grid, 100 steps.
- ``rust_timeline.png``: milestones 2021-2026 (studies, training, runtimes,
  RustConf 2026).
- ``rust_schema_interop.png``: interfaces around a Rust core (Python/PyO3,
  C/bindgen, C++/cxx).
- ``rust_schema_migration.png``: the two migration paths (incremental by
  seams vs complete rewrite) with the corresponding code categories.
- ``rust_schema_gpu.png``: the three ways of programming GPUs from Rust.
- ``rust_schema_boucle_ia.png``: AI-assisted development loop with the Rust
  compiler as a fast checker.

Only matplotlib (and its bundled DejaVu fonts) is required. The Rayon scaling
numbers were measured with two small standalone programs (dense GEMM in
i-k-j order with rows distributed by ``par_chunks_mut``, and a two-field
Gray-Scott stencil with disjoint mutable row chunks) on an Intel i5-8365U
(4 cores, 1 to 4 threads).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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


def bi_arrow(ax, xy1, xy2, color=NAVY, lw=1.6):
    ax.add_patch(
        FancyArrowPatch(
            xy1, xy2, arrowstyle="<|-|>", mutation_scale=16, color=color, lw=lw
        )
    )


# --------------------------------------------------------------------------
# 1) Rayon scaling measured on this workstation (see module docstring)
# --------------------------------------------------------------------------
def rayon_scaling(height=4.8, filename="rust_rayon_scaling.png"):
    threads = np.array([1, 2, 3, 4])
    gemm_t = np.array([0.6875, 0.3694, 0.2147, 0.1551])  # median of 3 runs
    gs_t = np.array([1.0931, 0.5936, 0.5716, 0.5559])
    gemm_sp = gemm_t[0] / gemm_t
    gs_sp = gs_t[0] / gs_t
    fig, ax = plt.subplots(figsize=(8.5, height), dpi=200)
    ax.plot(threads, threads, ls="--", color=GREY, lw=1.4, label="scaling idéal")
    ax.plot(threads, gemm_sp, "o-", color=STEEL, lw=2.2, ms=7, label="GEMM dense 1024³")
    ax.plot(
        threads,
        gs_sp,
        "s-",
        color=ACCENT,
        lw=2.2,
        ms=7,
        label="Gray-Scott 1024×1024, 100 pas",
    )
    for th, sp in zip(threads, gemm_sp, strict=True):
        ax.annotate(
            f"×{sp:.1f}",
            (th, sp),
            textcoords="offset points",
            xytext=(4, 7),
            fontsize=10,
            color=STEEL,
            weight="bold",
        )
    for th, sp in zip(threads, gs_sp, strict=True):
        ax.annotate(
            f"×{sp:.1f}",
            (th, sp),
            textcoords="offset points",
            xytext=(4, -15),
            fontsize=10,
            color="#8a4712",
            weight="bold",
        )
    ax.set_xlim(0.7, 4.3)
    ax.set_xticks(threads, threads)
    ax.set_xlabel("Threads d'exécution (pool Rayon)", fontsize=11)
    ax.set_ylabel("Accélération vs 1 thread", fontsize=11)
    ax.set_ylim(0, 5.5)
    ax.legend(fontsize=10, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d5dee8", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(OUT / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / filename)


# --------------------------------------------------------------------------
# 4) Timeline 2021-2026
# --------------------------------------------------------------------------
def timeline():
    events = [
        (2021, "Étude N-corps C/Rust (CLEI)\nperformance et effort", 1),
        (2023, "EPCC : CFD Rust vs C/Fortran\nmodule Open MPI en Rust (SC-W)", -1),
        (
            2024,
            "Formation IN2P3 Rust numérique\nLamellar (PNNL, SC24)\nTRACTOR (DARPA)",
            1,
        ),
        (2025, "NPB-Rust (arXiv)\nredémarrage Rust CUDA\nAIxCC (DARPA)", -1),
        (
            2026,
            "Atelier Scientific Computing in Rust\nNVIDIA CUDA Rust, RustConf Montréal\nRapport TRACTOR (MIT LL)",
            1,
        ),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.1), dpi=200)
    ax.set_xlim(2020.6, 2026.6)
    ax.set_ylim(-2.4, 2.4)
    ax.axis("off")
    ax.axhline(0, color=NAVY, lw=2.4)
    for year, label, side in events:
        ax.plot([year], [0], "o", color=ACCENT if side > 0 else STEEL, ms=11, zorder=3)
        ax.text(
            year + 0.22,
            0.45 * side,
            str(year),
            ha="left",
            va="bottom" if side > 0 else "top",
            fontsize=13,
            weight="bold",
            color=NAVY,
        )
        ax.annotate(
            label,
            xy=(year, 0),
            xytext=(year, 1.55 * side),
            ha="center",
            va="center",
            fontsize=10.5,
            color=NAVY,
            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 1.2},
        )
    fig.tight_layout()
    fig.savefig(OUT / "rust_timeline.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "rust_timeline.png")


# --------------------------------------------------------------------------
# 5) GPU: the three ways
# --------------------------------------------------------------------------
def schema_gpu():
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    box(ax, 0.3, 4.75, 3.2, 0.6, NAVY, NAVY, "Hôte Rust (stable)", fs=12)
    box(ax, 3.9, 4.75, 3.2, 0.6, NAVY, NAVY, "Hôte Rust (stable)", fs=12)
    box(ax, 7.5, 4.75, 3.2, 0.6, NAVY, NAVY, "rustc + LLVM (nightly)", fs=12)

    box(
        ax,
        0.3,
        2.9,
        3.2,
        1.45,
        LIGHT,
        STEEL,
        "Voie 1 — kernel externe stable\nWGSL / SPIR-V (wgpu, Naga)\nPTX, CUDA C++, OpenCL",
        color=NAVY,
        fs=10.5,
    )
    box(
        ax,
        3.9,
        2.9,
        3.2,
        1.45,
        LIGHT,
        STEEL,
        "Voie 2 — kernel Rust via DSL\nCubeCL, cutile-rs (Tile)\ncuda-oxide, rust-cuda, rust-gpu",
        color=NAVY,
        fs=10.5,
    )
    box(
        ax,
        7.5,
        2.9,
        3.2,
        1.45,
        LIGHT,
        STEEL,
        "Voie 3 — offload par le compilateur\nstd::offload, runtime LLVM Offload\n(héritage OpenMP libomptarget)",
        color=NAVY,
        fs=10.5,
    )

    for xc in (1.9, 5.5, 9.1):
        arrow(ax, (xc, 4.75), (xc, 4.38))

    box(
        ax,
        0.3,
        1.55,
        3.2,
        0.9,
        "#fbe3cf",
        ACCENT,
        "Vulkan, Metal, DX12,\nWebGPU, CUDA",
        color=NAVY,
        fs=10.5,
    )
    box(
        ax,
        3.9,
        1.55,
        3.2,
        0.9,
        "#fbe3cf",
        ACCENT,
        "CUDA, ROCm/HIP, WGSL,\nMetal, SPIR-V, CPU",
        color=NAVY,
        fs=10.5,
    )
    box(
        ax,
        7.5,
        1.55,
        3.2,
        0.9,
        "#fbe3cf",
        ACCENT,
        "NVIDIA, AMD, Intel\n(manifeste hôte/dispositif)",
        color=NAVY,
        fs=10.5,
    )

    for xc in (1.9, 5.5, 9.1):
        arrow(ax, (xc, 2.9), (xc, 2.48))

    ax.text(
        5.5,
        0.95,
        "Trois voies, trois contrats différents entre le compilateur Rust, le DSL et le pilote GPU.",
        ha="center",
        fontsize=11,
        color=GREY,
    )
    ax.text(
        5.5,
        0.55,
        "La voie 1 est en production ; la voie 2 atteint la production via Burn et cutile-rs ;\nla voie 3 (std::offload) est en nightly, en cours de finition dans le compilateur.",
        ha="center",
        fontsize=10.5,
        color=GREY,
    )
    fig.tight_layout()
    fig.savefig(OUT / "rust_schema_gpu.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "rust_schema_gpu.png")


# --------------------------------------------------------------------------
# 6) AI-assisted development loop
# --------------------------------------------------------------------------
def schema_boucle_ia():
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    titles = [
        (0.3, "Conception humaine\ninvariants, interfaces"),
        (2.95, "Proposition IA\nvariantes d'algorithmes,\ntests"),
        (5.6, "rustc + clippy\ntypes, emprunts,\nlints"),
        (8.25, "Tests et recoupement\nsolutions analytiques,\ncodes de référence"),
    ]
    for x, text in titles:
        box(ax, x, 2.85, 2.45, 1.25, STEEL if x < 5 else NAVY, NAVY, text, fs=10)
    for x in (2.75, 5.4, 8.05):
        arrow(ax, (x, 3.47), (x + 0.22, 3.47))

    # Feedback path back from tests to the AI proposal: an elbow routed
    # below the boxes (down from the last box, left, then up into box 2).
    ax.plot([9.475, 9.475, 4.175], [2.85, 2.1, 2.1], color=ACCENT, lw=1.8)
    arrow(ax, (4.175, 2.1), (4.175, 2.83), color=ACCENT, lw=1.8)
    ax.text(
        6.8,
        1.68,
        "diagnostics machines exploitables\npar le modèle (corrections d'emprunts et de types)",
        ha="center",
        fontsize=10.5,
        color="#8a4712",
    )
    ax.text(
        5.5,
        0.75,
        "Le compilateur statue sur la cohérence structurelle en quelques secondes ;\nles tests et le recoupement numérique statuent sur la justesse des valeurs.",
        ha="center",
        fontsize=11,
        color=GREY,
    )
    fig.tight_layout()
    fig.savefig(
        OUT / "rust_schema_boucle_ia.png", bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
    print("wrote", OUT / "rust_schema_boucle_ia.png")


# --------------------------------------------------------------------------
# Interoperability: interfaces around a Rust core
# --------------------------------------------------------------------------
def schema_interop():
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.96)
    ax.axis("off")

    box(
        ax,
        7.55,
        0.5,
        3.2,
        3.12,
        NAVY,
        NAVY,
        "Cœur Rust\nalgorithmes,\ndonnées,\nvalidation",
        fs=14,
    )
    box(
        ax,
        0.25,
        2.85,
        2.85,
        0.72,
        STEEL,
        NAVY,
        "Python\n(NumPy, PyVista, notebooks)",
        fs=10.6,
    )
    box(
        ax,
        0.25,
        1.72,
        2.85,
        0.72,
        STEEL,
        NAVY,
        "C et Fortran\n(bibliothèques existantes)",
        fs=10.0,
    )
    box(
        ax,
        0.25,
        0.59,
        2.85,
        0.72,
        STEEL,
        NAVY,
        "C++\n(solveurs, codes de simulation)",
        fs=9.6,
    )

    bi_arrow(ax, (3.16, 3.21), (7.49, 3.21))
    bi_arrow(ax, (3.16, 2.08), (7.49, 2.08))
    bi_arrow(ax, (3.16, 0.95), (7.49, 0.95))

    ax.text(
        5.33,
        3.48,
        "PyO3 + Maturin (wheels)\ncopie des tableaux à la frontière",
        ha="center",
        va="center",
        fontsize=10.3,
        color=NAVY,
    )
    ax.text(
        5.33,
        2.35,
        "ABI C stable\nbindgen (en-têtes C)",
        ha="center",
        va="center",
        fontsize=10.3,
        color=NAVY,
    )
    ax.text(
        5.33,
        1.22,
        "cxx\ninterface vérifiée des deux côtés",
        ha="center",
        va="center",
        fontsize=10.3,
        color=NAVY,
    )
    ax.text(
        5.5,
        0.18,
        "Le cœur reste en Rust ; conversions et copies seulement aux frontières (ex. tableaux NumPy).",
        ha="center",
        fontsize=10.2,
        color=GREY,
    )
    fig.tight_layout()
    fig.savefig(OUT / "rust_schema_interop.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "rust_schema_interop.png")


# --------------------------------------------------------------------------
# Migration: progressive by seams vs complete rewrite
# --------------------------------------------------------------------------
def schema_migration():
    fig, ax = plt.subplots(figsize=(10, 4.0), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    box(
        ax,
        0.25,
        3.72,
        5.2,
        0.48,
        STEEL,
        NAVY,
        "Migration par les coutures",
        fs=12.5,
    )
    box(ax, 5.55, 3.72, 5.2, 0.48, NAVY, NAVY, "Réécriture complète", fs=12.5)

    # Left mini-schema: C++ code with one Rust component replaced behind a seam.
    box(
        ax,
        0.45,
        2.85,
        1.85,
        0.72,
        LIGHT,
        STEEL,
        "Code C++\nexistant",
        color=NAVY,
        fs=10.5,
    )
    box(
        ax,
        3.35,
        2.85,
        1.85,
        0.72,
        LIGHT,
        STEEL,
        "Composant\nRust",
        color=NAVY,
        fs=10.5,
    )
    bi_arrow(ax, (2.38, 3.21), (3.27, 3.21), color=ACCENT)
    ax.text(
        2.82,
        2.64,
        "interopérabilité à chaque couture",
        ha="center",
        fontsize=9.5,
        color="#8a4712",
    )

    # Right mini-schema: one Rust core, only external interfaces at the edge.
    box(ax, 5.75, 2.85, 1.15, 0.72, LIGHT, STEEL, "Python", color=NAVY, fs=10.5)
    box(ax, 7.18, 2.85, 1.95, 0.72, NAVY, NAVY, "Cœur\nRust", fs=11.5)
    box(
        ax,
        9.5,
        2.85,
        1.25,
        0.72,
        LIGHT,
        STEEL,
        "C++ /\nFortran",
        color=NAVY,
        fs=10.0,
    )
    bi_arrow(ax, (6.94, 3.21), (7.14, 3.21), color=ACCENT)
    bi_arrow(ax, (9.17, 3.21), (9.46, 3.21), color=ACCENT)
    ax.text(
        8.25,
        2.64,
        "interopérabilité aux interfaces extérieures",
        ha="center",
        fontsize=9.5,
        color="#8a4712",
    )

    left_lines = [
        "• Production : oui, continuité de service",
        "• Taille : grande base C++ existante",
        "• Dépendances : nombreuses, à conserver",
        "• Interfaces : stables, à préserver",
        "• Interopérabilité : à chaque couture C++/Rust",
        "• Rythme : remplacement composant par composant",
        "• Validation : tests d'équivalence à chaque étape",
    ]
    right_lines = [
        "• Production : code neuf, prototype ou migration planifiée",
        "• Taille : base petite à moyenne, ou composant autonome",
        "• Dépendances : limitées ou isolables",
        "• Interfaces : extérieures, à repenser",
        "• Interopérabilité : aux seules interfaces extérieures",
        "• Rythme : bascule complète du cœur",
        "• Validation : comparaison avant/après, spécifications",
    ]
    for x, lines in ((0.25, left_lines), (5.55, right_lines)):
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.95),
                5.2,
                1.49,
                boxstyle="round,pad=0.02,rounding_size=0.04",
                facecolor="#edf2f7",
                edgecolor=STEEL,
                linewidth=1.4,
            )
        )
        ax.text(
            x + 0.16,
            2.27,
            "\n".join(lines),
            ha="left",
            va="top",
            fontsize=8.8,
            color=NAVY,
            linespacing=1.32,
        )

    ax.text(
        5.5,
        0.54,
        "Les deux voies gardent l'interopérabilité aux frontières ; le choix dépend de la production, de la taille et des dépendances.",
        ha="center",
        fontsize=9.6,
        color=GREY,
    )
    ax.text(
        5.5,
        0.29,
        "RustConf 2026 : retours de portages C vers Rust, atelier dédié, meetup C++/Rust.",
        ha="center",
        fontsize=9.4,
        color=GREY,
    )
    fig.tight_layout()
    fig.savefig(
        OUT / "rust_schema_migration.png", bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
    print("wrote", OUT / "rust_schema_migration.png")


if __name__ == "__main__":
    rayon_scaling()
    rayon_scaling(height=3.6, filename="rust_pres_rayon_scaling.png")
    timeline()
    schema_interop()
    schema_migration()
    schema_gpu()
    schema_boucle_ia()

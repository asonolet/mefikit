"""Generate the diagrams used by ``pres_note_rust.md`` (Beamer presentation).

Run from this directory (or anywhere):

    python make_pres_figs.py

The figures are written in ``figs/`` next to this script.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

NAVY = "#1f3a5f"
STEEL = "#35618e"
LIGHT = "#dbe7f3"
PALE = "#edf2f7"
ACCENT = "#c96a1e"
PEACH = "#fbe3cf"
GREY = "#5a6b7d"
GREEN = "#2f7d5c"
MINT = "#e2f0e8"


def box(
    ax, x, y, w, h, face, edge, text, fs=11, color=NAVY, weight="bold", align="center"
):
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
    if align == "center":
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            color=color,
            weight=weight,
            linespacing=1.35,
        )
    else:
        ax.text(
            x + 0.18,
            y + h / 2,
            text,
            ha="left",
            va="center",
            fontsize=fs,
            color=color,
            weight=weight,
            linespacing=1.35,
        )


def arrow(ax, p1, p2, color=NAVY, lw=1.8, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle=style,
            mutation_scale=16,
            color=color,
            lw=lw,
        )
    )


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def blank(figsize):
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    ax.axis("off")
    return fig, ax


def historique():
    fig, ax = blank((11, 4.4))
    ax.set_xlim(2008.4, 2027.6)
    ax.set_ylim(-1.65, 1.65)
    ax.plot([2009.2, 2026.8], [0, 0], color=NAVY, lw=2.4)
    events = [
        (2010, "Mozilla\nconception de Rust", 1, ACCENT),
        (2015, "Rust 1.0", -1, STEEL),
        (2021, "Fondation Rust\ngouvernance indépendante", 1, STEEL),
        (
            2026,
            "Atelier Scientific Computing in Rust\nRustConf 2026 (10e édition)",
            -1,
            ACCENT,
        ),
    ]
    for year, label, side, color in events:
        ax.plot([year], [0], "o", color=color, ms=11, zorder=3)
        ax.text(
            year,
            0.42 * side,
            str(year),
            ha="center",
            va="bottom" if side > 0 else "top",
            fontsize=16,
            weight="bold",
            color=NAVY,
        )
        ax.annotate(
            label,
            xy=(year, 0),
            xytext=(year, 1.18 * side),
            ha="center",
            va="center",
            fontsize=13.5,
            color=NAVY,
            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 1.2},
        )
    ax.text(
        2018.0,
        -1.45,
        "Dix ans en production systèmes avant l'évaluation par les centres de calcul",
        ha="center",
        fontsize=12.5,
        color=GREY,
    )
    save(fig, "rust_pres_historique.png")


def trois_contraintes():
    fig, ax = blank((11, 3.35))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.35)
    cards = [
        (0.3, "Vitesse", "Boucles internes à la\nvitesse du matériel", NAVY),
        (3.9, "Correction", "Erreurs de mémoire et\nde concurrence rares", STEEL),
        (7.5, "Durabilité", "Build, tests, diffusion\net interfaces durables", ACCENT),
    ]
    for x, title, text, color in cards:
        box(ax, x, 0.35, 3.1, 2.65, PALE, color, "", fs=11)
        ax.text(
            x + 1.55, 2.35, title, ha="center", fontsize=18, weight="bold", color=color
        )
        ax.text(
            x + 1.55,
            1.3,
            text,
            ha="center",
            va="center",
            fontsize=14,
            color=NAVY,
            linespacing=1.4,
        )
    save(fig, "rust_pres_trois_contraintes.png")


def trois_couches():
    fig, ax = blank((11, 4.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.5)
    rows = [
        (
            3.15,
            "Cœur numérique",
            "boucles, algèbre linéaire, géométrie, E/S",
            "Enjeu : performance\net accès mémoire",
            NAVY,
        ),
        (
            1.75,
            "Orchestration",
            "mémoire partagée, MPI, accélérateurs, asynchrones",
            "Enjeu : correction\net portabilité",
            STEEL,
        ),
        (
            0.35,
            "Diffusion",
            "build reproductible, paquets,\ninterfaces Python/C++/Fortran",
            "Enjeu : maintenance\nsur la durée",
            ACCENT,
        ),
    ]
    for y, title, content, enjeu, color in rows:
        box(ax, 0.25, y, 2.3, 1.1, color, color, title, fs=14.5, color="white")
        box(
            ax,
            2.75,
            y,
            4.7,
            1.1,
            LIGHT,
            color,
            content,
            fs=11.7,
            color=NAVY,
            weight="normal",
        )
        box(ax, 7.65, y, 3.1, 1.1, PALE, color, enjeu, fs=12.3, color=color)
    save(fig, "rust_pres_trois_couches.png")


def defauts_rust():
    fig, ax = blank((11, 4.65))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.65)
    ax.text(0.35, 4.45, "C / C++", fontsize=13, weight="bold", color=GREY, va="top")
    ax.text(0.35, 0.2, "Rust", fontsize=13, weight="bold", color=STEEL, va="bottom")
    cols = [
        (
            0.3,
            "Mémoire",
            "Non garantie\n~70 % des bugs graves",
            "Vérifiée à la compilation\npropriété, emprunts, bornes",
        ),
        (
            3.9,
            "Concurrence",
            "Verrous et OpenMP\nnon vérifiés à la compilation",
            "Send / Sync\ncompétition rejetée à la compilation",
        ),
        (
            7.5,
            "Maintenance",
            "Build, paquets et bindings\npar plateforme",
            "Un seul outil :\nbuild, tests, paquets",
        ),
    ]
    for x, title, problem, answer in cols:
        ax.text(
            x + 1.675, 4.3, title, ha="center", fontsize=15, weight="bold", color=NAVY
        )
        box(
            ax,
            x,
            2.75,
            3.35,
            1.25,
            "#fdece4",
            ACCENT,
            problem,
            fs=11.5,
            color=NAVY,
            weight="normal",
        )
        arrow(ax, (x + 1.675, 2.72), (x + 1.675, 2.15), color=GREY)
        box(
            ax,
            x,
            0.55,
            3.35,
            1.5,
            MINT,
            GREEN,
            answer,
            fs=11.0,
            color=NAVY,
            weight="normal",
        )
    save(fig, "rust_pres_defauts_rust.png")


def convergences():
    fig, ax = blank((11, 4.45))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.45)
    cards = [
        (
            0.3,
            2.35,
            "Écosystème",
            "bibliothèques de parallélisme, bindings MPI,\nkernels GPU et diffusion évalués",
            STEEL,
        ),
        (
            5.65,
            2.35,
            "Coût à l'échelle",
            "nœuds multicœurs, accélérateurs,\nexécutions longues, exascale",
            NAVY,
        ),
        (
            0.3,
            0.35,
            "Preuve industrielle",
            "adoption dans de grands codebases\net systèmes en production",
            GREEN,
        ),
        (
            5.65,
            0.35,
            "Formation et accès",
            "formations, programmes nationaux\net documentation des centres",
            ACCENT,
        ),
    ]
    for x, y, title, text, color in cards:
        box(ax, x, y, 5.05, 1.75, PALE, color, "", fs=11)
        ax.text(
            x + 0.25,
            y + 1.32,
            title,
            ha="left",
            va="center",
            fontsize=15,
            weight="bold",
            color=color,
        )
        ax.text(
            x + 0.25,
            y + 0.62,
            text,
            ha="left",
            va="center",
            fontsize=12.3,
            color=NAVY,
            linespacing=1.35,
        )
    save(fig, "rust_pres_convergences.png")


def surete():
    fig, ax = blank((11, 4.35))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.35)
    box(ax, 0.25, 0.55, 7.1, 3.25, LIGHT, STEEL, "", fs=11)
    ax.text(
        3.8,
        3.35,
        "Code sûr : vérifié à la compilation",
        ha="center",
        fontsize=16,
        weight="bold",
        color=NAVY,
    )
    chips = [
        (0.65, 2.25, "propriété\ngestion des emprunts"),
        (2.95, 2.25, "emprunts\npas de fuite mémoire"),
        (5.25, 2.25, "Send / Sync\ncompétition rejetée"),
    ]
    for x, y, text in chips:
        box(
            ax,
            x,
            y,
            2.05,
            0.85,
            "white",
            STEEL,
            text,
            fs=11.2,
            color=NAVY,
            weight="normal",
        )
    ax.text(
        3.8,
        1.55,
        "pas de ramasse-miettes · coût nul à l'exécution",
        ha="center",
        fontsize=12.5,
        color=GREY,
    )
    box(ax, 7.65, 0.55, 3.1, 3.25, PEACH, ACCENT, "", fs=11)
    ax.text(
        9.2, 3.35, "unsafe", ha="center", fontsize=16, weight="bold", color="#8a4712"
    )
    ax.text(
        9.2,
        2.15,
        "frontières C, allocations\nspécialisées\n\nsurface localisée,\nmarquée, auditable",
        ha="center",
        va="center",
        fontsize=12,
        color=NAVY,
        linespacing=1.45,
    )
    arrow(ax, (3.8, 3.95), (3.8, 3.82), color=NAVY)
    ax.text(
        3.8,
        4.12,
        "compilateur Rust",
        ha="center",
        fontsize=11,
        weight="bold",
        color=NAVY,
    )
    save(fig, "rust_pres_surete.png")


def perf():
    fig, axes = plt.subplots(
        1, 2, figsize=(10.8, 3.5), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]}
    )

    ax = axes[0]
    labels = ["Fortran", "Rust", "C++"]
    vals = [98.8, 100.0, 105.9]
    colors = [STEEL, ACCENT, "#8fb3d9"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_ylim(94, 109)
    ax.set_ylabel("Temps relatif (Rust = 100)", fontsize=12)
    ax.set_title("Benchmarks NAS en Rust", fontsize=14, color=NAVY, weight="bold")
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.4,
            f"{v:.1f}".replace(".", ","),
            ha="center",
            fontsize=12,
            weight="bold",
            color=NAVY,
        )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d5dee8", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)

    ax = axes[1]
    labels = ["Latence", "Bande passante"]
    vals = [7, 12]
    bars = ax.bar(labels, vals, color=[STEEL, ACCENT], width=0.5)
    ax.set_ylim(0, 15)
    ax.set_ylabel("Surcoût (%)", fontsize=12)
    ax.set_title(
        "Module mémoire partagée d'Open MPI en Rust",
        fontsize=13.5,
        color=NAVY,
        weight="bold",
    )
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.4,
            f"+{v} %",
            ha="center",
            fontsize=12,
            weight="bold",
            color=NAVY,
        )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d5dee8", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)

    fig.tight_layout()
    fig.savefig(OUT / "rust_pres_perf.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "rust_pres_perf.png")


def linalg():
    fig, ax = blank((11, 3.75))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.75)
    box(ax, 0.3, 0.95, 4.9, 2.45, LIGHT, STEEL, "", fs=11)
    ax.text(2.75, 3.02, "Pur Rust", ha="center", fontsize=16, weight="bold", color=NAVY)
    ax.text(
        2.75,
        1.98,
        "bibliothèques natives\n\ndense et creux : LU, QR, Cholesky, SVD\nsans BLAS/LAPACK ; portable et auditable",
        ha="center",
        va="center",
        fontsize=11.8,
        color=NAVY,
        linespacing=1.4,
    )
    box(ax, 5.8, 0.95, 4.9, 2.45, PALE, STEEL, "", fs=11)
    ax.text(
        8.25,
        3.02,
        "Bindings BLAS/LAPACK",
        ha="center",
        fontsize=16,
        weight="bold",
        color=NAVY,
    )
    ax.text(
        8.25,
        1.98,
        "appels à OpenBLAS, netlib\nou Intel MKL\n\nperformances de la machine cible",
        ha="center",
        va="center",
        fontsize=11.8,
        color=NAVY,
        linespacing=1.4,
    )
    arrow(ax, (5.3, 2.18), (5.7, 2.18), color=ACCENT, style="<|-|>")
    ax.text(
        5.5,
        0.5,
        "Choix par projet : portabilité et audit, ou performances BLAS/LAPACK",
        ha="center",
        fontsize=11.7,
        color=GREY,
    )
    ax.text(
        5.5,
        0.18,
        "Limite : algèbre creuse distribuée en maturation ; les solveurs établis (PETSc) restent la référence",
        ha="center",
        fontsize=11.0,
        color=GREY,
    )
    save(fig, "rust_pres_linalg.png")


def cargo():
    fig, ax = blank((11, 4.25))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.25)
    box(
        ax,
        0.25,
        1.35,
        2.55,
        1.55,
        PALE,
        STEEL,
        "Code source Rust\n+ versions\nverrouillées",
        fs=11.5,
        color=NAVY,
    )
    arrow(ax, (2.85, 2.12), (3.35, 2.12), color=ACCENT)
    box(
        ax,
        3.45,
        1.15,
        3.1,
        1.95,
        NAVY,
        NAVY,
        "Cargo\n\nbuild · dépendances\ntests · analyse statique\nformat · documentation",
        fs=12.2,
        color="white",
    )
    for y, text in [
        (3.08, "Bibliothèque Rust\n(documentation générée)"),
        (1.92, "Extension Python\n(wheels binaires)"),
        (0.38, "Paquet Spack\n(calculateurs HPC)"),
    ]:
        arrow(ax, (6.65, 2.12), (7.1, y + 0.38), color=ACCENT)
        box(
            ax,
            7.2,
            y,
            3.55,
            0.85,
            LIGHT,
            STEEL,
            text,
            fs=11.5,
            color=NAVY,
            weight="normal",
        )
    ax.text(
        5.5,
        0.08,
        "Même source, mêmes versions, même résultat (au bit près si l'ordre des additions ne change pas)",
        ha="center",
        fontsize=11,
        color=GREY,
    )
    save(fig, "rust_pres_cargo.png")


def portabilite():
    fig, ax = blank((11, 4.05))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.05)
    box(
        ax,
        0.3,
        1.55,
        2.8,
        1.3,
        NAVY,
        NAVY,
        "Même code\nsource Rust",
        fs=14,
        color="white",
    )
    arrow(ax, (3.2, 2.2), (3.8, 2.8), color=ACCENT)
    arrow(ax, (3.2, 2.2), (3.8, 1.45), color=ACCENT)
    box(
        ax,
        3.95,
        2.2,
        3.15,
        1.3,
        LIGHT,
        STEEL,
        "Station\ncargo test · wheels Python\nrelease en une commande",
        fs=11.7,
        color=NAVY,
        weight="normal",
    )
    box(
        ax,
        3.95,
        0.75,
        3.15,
        1.3,
        LIGHT,
        STEEL,
        "Calculateur\nSpack (C++ sans interpréteur)\nbinaire Rust + mpirun / rsmpi",
        fs=11.7,
        color=NAVY,
        weight="normal",
    )
    box(ax, 7.4, 0.75, 3.3, 2.75, PALE, GREEN, "", fs=11)
    ax.text(
        9.05,
        3.1,
        "Même sémantique",
        ha="center",
        fontsize=15,
        weight="bold",
        color=GREEN,
    )
    ax.text(
        9.05,
        1.85,
        "ni ramasse-miettes\nni interpréteur\nsur les nœuds de calcul\n\nmêmes tests en préparation,\ncouplage et post-traitement",
        ha="center",
        va="center",
        fontsize=11.7,
        color=NAVY,
        linespacing=1.4,
    )
    save(fig, "rust_pres_portabilite.png")


def gpu_voies():
    fig, ax = blank((11, 3.3))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.3)
    cols = [
        (
            0.25,
            "Voie 1 : kernel externe",
            STEEL,
            "Hôte Rust stable\n\nkernel écrit dans un langage GPU\nétabli : CUDA C++, OpenCL, WGSL\n\napproche la plus mature ;\nréutilise les kernels existants",
        ),
        (
            3.9,
            "Voie 2 : kernel en Rust",
            NAVY,
            "Hôte et kernel en Rust\n\nDSL de kernel (ex. CubeCL)\nou backend de compilation\n\nkernels portables, spécialisés\net autotunés",
        ),
        (
            7.55,
            "Voie 3 : déportement",
            ACCENT,
            "Hôte Rust nightly\n\ncode de style CPU ; le compilateur\ndécide du déportement GPU\n\nmodule expérimental std::offload\ncibles NVIDIA, AMD, Intel",
        ),
    ]
    for x, title, color, text in cols:
        box(ax, x, 0.15, 3.2, 3.0, PALE, color, "", fs=11)
        box(ax, x, 2.43, 3.2, 0.72, color, color, title, fs=13.6, color="white")
        ax.text(
            x + 0.2,
            2.25,
            text,
            ha="left",
            va="top",
            fontsize=11.0,
            color=NAVY,
            linespacing=1.38,
        )
    save(fig, "rust_pres_gpu_voies.png")


def cubeccl():
    fig, ax = blank((10.2, 3.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.667)
    stages = [
        (0.3, "Kernel Rust", "#[cube]\nfonction annotée", NAVY),
        (2.95, "IR CubeCL", "représentation\nintermédiaire propre", STEEL),
        (5.6, "Spécialisation", "comptime\nformes réelles", STEEL),
        (8.25, "Autotuning", "premier lancement\nconfiguration", ACCENT),
    ]
    for x, title, sub, color in stages:
        box(ax, x, 2.35, 2.45, 1.2, PALE, color, "", fs=11)
        ax.text(
            x + 1.225,
            3.25,
            title,
            ha="center",
            va="center",
            fontsize=15.2,
            weight="bold",
            color=color,
        )
        ax.text(
            x + 1.225,
            2.79,
            sub,
            ha="center",
            va="center",
            fontsize=11.8,
            color=NAVY,
            linespacing=1.35,
        )
    for x in (2.78, 5.43, 8.08):
        arrow(ax, (x, 2.95), (x + 0.14, 2.95), color=ACCENT)
    arrow(ax, (9.475, 2.32), (9.475, 1.86), color=ACCENT)
    ax.text(
        9.62, 2.1, "abaissement", ha="left", va="center", fontsize=11.5, color="#8a4712"
    )
    box(
        ax,
        0.3,
        0.8,
        10.4,
        0.84,
        LIGHT,
        STEEL,
        "Backends : CUDA · ROCm/HIP · Metal · SPIR-V/Vulkan · WGSL · CPU (JIT)",
        fs=14.5,
        color=NAVY,
    )
    ax.text(
        5.5,
        0.32,
        "Un seul code de kernel Rust ; le backend est choisi à la compilation ou au lancement",
        ha="center",
        fontsize=12.7,
        color=GREY,
    )
    save(fig, "rust_pres_cubeccl.png")


def rustbca():
    fig, ax = blank((11, 4.55))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.55)

    box(ax, 2.55, 0.72, 4.0, 2.42, PALE, STEEL, "", fs=11)
    for x in (3.0, 3.65, 4.3, 4.95, 5.6):
        for y in (1.05, 1.55, 2.05, 2.55):
            ax.plot(
                x,
                y,
                "o",
                color="#9fb3c8",
                ms=4.5,
                markeredgecolor=STEEL,
                markeredgewidth=0.6,
            )

    ax.text(
        0.35,
        4.25,
        "ions incidents",
        ha="left",
        fontsize=11.5,
        weight="bold",
        color="#8a4712",
    )
    arrow(ax, (0.65, 3.92), (3.25, 3.17), color=ACCENT, lw=2.2)
    ax.plot(
        [3.3, 3.95, 3.6, 4.45, 4.1],
        [3.15, 2.55, 1.98, 1.55, 1.02],
        "-o",
        color=ACCENT,
        lw=1.45,
        ms=4.2,
        zorder=4,
    )
    ax.plot(
        [3.95, 4.95, 4.65],
        [2.55, 2.25, 1.72],
        "-o",
        color=ACCENT,
        lw=1.2,
        ms=3.5,
        zorder=4,
    )
    ax.plot(
        [4.45, 5.35],
        [1.55, 1.22],
        "-o",
        color=ACCENT,
        lw=1.2,
        ms=3.5,
        zorder=4,
    )
    ax.text(
        5.35,
        2.82,
        "cascade de\ncollisions binaires",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#8a4712",
        weight="bold",
        linespacing=1.3,
    )

    arrow(ax, (3.45, 3.17), (2.25, 4.05), color=GREEN, lw=1.8)
    ax.text(
        2.25,
        4.23,
        "réflexion",
        ha="center",
        fontsize=11.2,
        weight="bold",
        color=GREEN,
    )
    arrow(ax, (5.25, 3.17), (6.25, 4.05), color=GREEN, lw=1.8)
    ax.text(
        6.2,
        4.23,
        "pulvérisation",
        ha="center",
        fontsize=11.2,
        weight="bold",
        color=GREEN,
    )
    arrow(ax, (6.2, 3.12), (6.25, 1.98), color=GREEN, lw=1.8)
    ax.plot(6.25, 1.86, "o", color=GREEN, ms=6.5, zorder=4)
    ax.text(
        4.55,
        0.36,
        "Sorties : réflexion · pulvérisation · implantation",
        ha="center",
        fontsize=11.0,
        weight="bold",
        color=GREEN,
    )

    ax.text(
        8.975,
        4.27,
        "Intégration",
        ha="center",
        fontsize=11.5,
        weight="bold",
        color=GREY,
    )
    box(
        ax,
        7.25,
        3.28,
        3.45,
        0.78,
        PALE,
        STEEL,
        "Plasma / paroi\nhPIC2 · STRIPE",
        fs=11.0,
    )
    arrow(ax, (8.975, 3.24), (8.975, 2.98), color=ACCENT)
    box(
        ax,
        7.25,
        2.02,
        3.45,
        0.94,
        NAVY,
        NAVY,
        "RustBCA\ncollisions binaires — Rayon",
        fs=11.4,
        color="white",
    )
    arrow(ax, (8.975, 1.98), (8.975, 1.72), color=ACCENT)
    box(
        ax,
        7.25,
        0.82,
        3.45,
        0.88,
        LIGHT,
        STEEL,
        "Interface C\nC · C++ · Fortran · Python",
        fs=10.8,
    )
    ax.text(8.975, 0.42, "Spack · JOSS 2021", ha="center", fontsize=10.8, color=GREY)
    save(fig, "rust_pres_rustbca.png")


def bph():
    fig, ax = blank((10, 3.3))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.63)
    stages = [
        (
            0.35,
            "1 · État particulaire",
            NAVY,
            "positions, vitesses\nmasse, énergie interne\n(tableaux GPU)",
        ),
        (
            3.0,
            "2 · Transport libre",
            STEEL,
            "déplacement d'un pas\nschéma explicite\nsans CFL classique",
        ),
        (
            5.65,
            "3 · Tri par cellule",
            STEEL,
            "indice de cellule\ncartésienne, tri GPU\npar clé (massively)",
        ),
        (
            8.3,
            "4 · Relaxation BPH",
            ACCENT,
            "équilibre local par\ncellule, tirage\nMonte-Carlo ; masse,\nP, énergie conservées",
        ),
    ]
    for x, title, color, text in stages:
        box(ax, x, 2.12, 2.35, 1.3, PALE, color, "", fs=11)
        box(ax, x, 2.98, 2.35, 0.44, color, color, title, fs=11.6, color="white")
        ax.text(
            x + 1.175,
            2.54,
            text,
            ha="center",
            va="center",
            fontsize=9.4,
            color=NAVY,
            linespacing=1.33,
        )
    for x in (2.72, 5.37, 8.02):
        arrow(ax, (x, 2.77), (x + 0.26, 2.77), color=ACCENT)
    ax.plot([9.475, 9.475, 1.525], [2.10, 1.55, 1.55], color=ACCENT, lw=1.8)
    arrow(ax, (1.525, 1.55), (1.525, 2.10), color=ACCENT)
    ax.text(
        5.5,
        1.34,
        "pas de temps suivant — intégration RK1",
        ha="center",
        fontsize=10.2,
        color=GREY,
    )
    box(ax, 0.35, 0.28, 10.3, 0.82, LIGHT, STEEL, "", fs=11)
    ax.text(
        5.5,
        0.84,
        "CubeCL : kernels Rust #[cube] → IR → backends CUDA · ROCm · Metal · Vulkan/WGPU · CPU",
        ha="center",
        fontsize=12.0,
        weight="bold",
        color=NAVY,
    )
    ax.text(
        5.5,
        0.52,
        "bph-gpu : opérations GPU sur CubeCL + massively — validation : Sod, choc sur paroi, Sjogreen, Noh",
        ha="center",
        fontsize=10.8,
        color=NAVY,
    )
    save(fig, "rust_pres_bph.png")


def rsmpi():
    fig, ax = blank((10, 3.3))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.63)
    box(ax, 3.6, 2.87, 3.8, 0.6, NAVY, NAVY, "Application Rust", fs=16, color="white")
    arrow(ax, (5.5, 2.83), (5.5, 2.36), color=ACCENT)
    box(ax, 0.45, 1.28, 10.1, 1.02, LIGHT, STEEL, "", fs=11)
    ax.text(
        5.5,
        1.94,
        "rsmpi : bibliothèque Rust offrant MPI 3.1",
        ha="center",
        fontsize=17,
        weight="bold",
        color=STEEL,
    )
    ax.text(
        5.5,
        1.54,
        "point à point · collectives · bloquant et non bloquant · types dérivés par macro",
        ha="center",
        va="center",
        fontsize=12.3,
        color=NAVY,
    )
    for x, name in ((0.65, "OpenMPI"), (4.0, "MPICH"), (7.35, "MS-MPI")):
        arrow(ax, (x + 1.5, 1.24), (x + 1.5, 1.06), color=ACCENT)
        box(ax, x, 0.42, 3.0, 0.64, PALE, STEEL, name, fs=15.5, color=NAVY)
    ax.text(
        5.5,
        0.12,
        "bindings générés pour chaque implémentation MPI",
        ha="center",
        fontsize=12.2,
        color=GREY,
    )
    save(fig, "rust_pres_rsmpi.png")


def tractor():
    fig, ax = blank((11, 3.1))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.1)
    cards = [
        (0.3, "98,7 %", "des tests réussis\n(meilleure équipe)", NAVY),
        (3.05, "17,8 %", "d'échecs en moyenne\nsur la batterie", STEEL),
        (5.8, "1,56", "opération unsafe par test\n(meilleure sûreté)", GREEN),
        (8.55, "+4 %", "de temps médian\n(plus rapide)", ACCENT),
    ]
    for x, big, label, color in cards:
        box(ax, x, 0.90, 2.45, 1.88, PALE, color, "", fs=11)
        ax.text(
            x + 1.225,
            2.30,
            big,
            ha="center",
            va="center",
            fontsize=26,
            weight="bold",
            color=color,
        )
        ax.text(
            x + 1.225,
            1.48,
            label,
            ha="center",
            va="center",
            fontsize=12.3,
            color=NAVY,
            linespacing=1.35,
        )
    ax.text(
        5.5,
        0.38,
        "TRACTOR : 6 équipes, environ 150 programmes, évaluation MIT Lincoln Laboratory",
        ha="center",
        fontsize=12,
        color=GREY,
    )
    save(fig, "rust_pres_tractor.png")


if __name__ == "__main__":
    historique()
    trois_contraintes()
    trois_couches()
    defauts_rust()
    tractor()
    convergences()
    surete()
    perf()
    linalg()
    cargo()
    portabilite()
    gpu_voies()
    cubeccl()
    rustbca()
    bph()
    rsmpi()

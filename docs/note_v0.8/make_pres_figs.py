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
        (2021, "Rust Foundation\ngouvernance indépendante", 1, STEEL),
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
            "Cargo : un seul outil\ncrates.io, PyPI, Spack",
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


def tractor():
    fig, ax = blank((11, 4.05))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.05)
    cards = [
        (0.3, "98,7 %", "des tests réussis\n(meilleure équipe)", NAVY),
        (3.05, "17,8 %", "d'échecs en moyenne\nsur la batterie", STEEL),
        (5.8, "1,56", "opération unsafe par test\n(meilleure sûreté)", GREEN),
        (8.55, "+4 %", "de temps médian\n(plus rapide)", ACCENT),
    ]
    for x, big, label, color in cards:
        box(ax, x, 1.05, 2.45, 2.05, PALE, color, "", fs=11)
        ax.text(
            x + 1.225,
            2.42,
            big,
            ha="center",
            va="center",
            fontsize=26,
            weight="bold",
            color=color,
        )
        ax.text(
            x + 1.225,
            1.55,
            label,
            ha="center",
            va="center",
            fontsize=12.3,
            color=NAVY,
            linespacing=1.35,
        )
    ax.text(
        5.5,
        0.52,
        "TRACTOR : 6 équipes, environ 150 programmes, évaluation MIT Lincoln Laboratory",
        ha="center",
        fontsize=12,
        color=GREY,
    )
    save(fig, "rust_pres_tractor.png")


def convergences():
    fig, ax = blank((11, 4.45))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.45)
    cards = [
        (
            0.3,
            2.35,
            "Écosystème",
            "crates de parallélisme, bindings MPI,\nwgpu, diffusion évalués (EPCC, NERSC)",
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
            "Google, Canonical, Microsoft, Firefox",
            GREEN,
        ),
        (
            5.65,
            0.35,
            "Formation et accès",
            "IN2P3, Gray-Scott, NumPEx, NERSC\nbarrière d'entrée en baisse",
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
    ax.text(3.8, 4.12, "rustc", ha="center", fontsize=11, weight="bold", color=NAVY)
    save(fig, "rust_pres_surete.png")


def perf():
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.1), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]}
    )

    ax = axes[0]
    labels = ["Fortran", "Rust", "C++"]
    vals = [98.8, 100.0, 105.9]
    colors = [STEEL, ACCENT, "#8fb3d9"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_ylim(94, 109)
    ax.set_ylabel("Temps relatif (Rust = 100)", fontsize=12)
    ax.set_title("NPB-Rust séquentiel", fontsize=14, color=NAVY, weight="bold")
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
    ax.set_title("Module Open MPI en Rust", fontsize=14, color=NAVY, weight="bold")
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
        "faer · nalgebra · ndarray\n\ndense et creux, sans BLAS/LAPACK\nportable, cross-compilable, auditable",
        ha="center",
        va="center",
        fontsize=12.3,
        color=NAVY,
        linespacing=1.4,
    )
    box(ax, 5.8, 0.95, 4.9, 2.45, PALE, STEEL, "", fs=11)
    ax.text(
        8.25,
        3.02,
        "Bindings LAPACK",
        ha="center",
        fontsize=16,
        weight="bold",
        color=NAVY,
    )
    ax.text(
        8.25,
        1.98,
        "ndarray-linalg\n\nOpenBLAS · netlib · Intel MKL\nperformances de la machine cible",
        ha="center",
        va="center",
        fontsize=12.3,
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
        "Limite : algèbre creuse distribuée en maturation ; PETSc expérimente des bindings Rust",
        ha="center",
        fontsize=11.7,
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
        "Code source\n+ Cargo.lock\n+ rust-toolchain.toml",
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
        "Cargo\n\nbuild · test\nclippy · rustfmt\ndoc",
        fs=13,
        color="white",
    )
    for y, text in [
        (3.08, "crates.io -> docs.rs\ndocumentation générée"),
        (1.92, "PyPI via Maturin\nwheels binaires"),
        (0.38, "Spack\ncalculateurs HPC"),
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


def gpu_compare():
    fig, ax = blank((11, 4.35))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.35)
    cols = [
        (
            0.25,
            "Voie 1",
            STEEL,
            "Kernel\nWGSL, PTX, CUDA C++,\nOpenCL\n\nChaîne\nRust stable\n\nPortabilité\nVulkan, Metal, DX12,\nWebGPU, CUDA\n\nMaturité\nproduction",
        ),
        (
            3.9,
            "Voie 2",
            NAVY,
            "Kernel\nRust restreint (DSL)\nou complet\n\nChaîne\nstable ou nightly épinglée\n\nPortabilité\nmulti-fabricants ou NVIDIA\n\nMaturité\nBurn/CubeCL, cutile-rs,\ncuda-oxide",
        ),
        (
            7.55,
            "Voie 3",
            ACCENT,
            "Kernel\nRust ordinaire\n\nChaîne\nnightly\n\nPortabilité\nNVIDIA, AMD, Intel\nvia LLVM Offload\n\nMaturité\nfinition dans le compilateur",
        ),
    ]
    for x, title, color, text in cols:
        box(ax, x, 0.3, 3.2, 3.75, PALE, color, "", fs=11)
        box(ax, x, 3.35, 3.2, 0.7, color, color, title, fs=15, color="white")
        ax.text(
            x + 0.2,
            3.18,
            text,
            ha="left",
            va="top",
            fontsize=10.2,
            color=NAVY,
            linespacing=1.28,
        )
    save(fig, "rust_pres_gpu_compare.png")


def ia_metrics():
    fig, ax = blank((11, 3.85))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.85)
    cards = [
        (
            0.3,
            "74 %",
            "RustAssistant (ICSE 2025)\nprécision maximale sur\nerreurs de compilation réelles",
            NAVY,
        ),
        (
            3.9,
            "73 %",
            "Oxidizer\nfonctions validées en équivalence\n(jusqu'à 9 700 lignes, 780 fonctions)",
            STEEL,
        ),
        (7.5, "+80 %", "COCOGEN\nen taux relatif avec\nretour du compilateur", GREEN),
    ]
    for x, big, label, color in cards:
        box(ax, x, 0.75, 3.2, 2.85, PALE, color, "", fs=11)
        ax.text(
            x + 1.6,
            2.75,
            big,
            ha="center",
            va="center",
            fontsize=28,
            weight="bold",
            color=color,
        )
        ax.text(
            x + 1.6,
            1.5,
            label,
            ha="center",
            va="center",
            fontsize=12.3,
            color=NAVY,
            linespacing=1.4,
        )
    ax.text(
        5.5,
        0.33,
        "Le compilateur filtre la cohérence ; les tests et le recoupement numérique statuent sur la justesse",
        ha="center",
        fontsize=11.5,
        color=GREY,
    )
    save(fig, "rust_pres_ia_metrics.png")


def cubeccl():
    fig, ax = blank((11, 4.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.5)
    stages = [
        (0.3, "Kernel Rust", "#[cube]\nfonction annotée", NAVY),
        (2.95, "IR CubeCL", "représentation\nintermédiaire propre", STEEL),
        (5.6, "Spécialisation", "comptime\nformes réelles", STEEL),
        (8.25, "Autotuning", "premier lancement\nconfiguration", ACCENT),
    ]
    for x, title, sub, color in stages:
        box(ax, x, 2.85, 2.45, 1.35, PALE, color, "", fs=11)
        ax.text(
            x + 1.225,
            3.75,
            title,
            ha="center",
            va="center",
            fontsize=14.5,
            weight="bold",
            color=color,
        )
        ax.text(
            x + 1.225,
            3.22,
            sub,
            ha="center",
            va="center",
            fontsize=11.3,
            color=NAVY,
            linespacing=1.35,
        )
    for x in (2.78, 5.43, 8.08):
        arrow(ax, (x, 3.52), (x + 0.14, 3.52), color=ACCENT)
    arrow(ax, (9.475, 2.82), (9.475, 2.32), color=ACCENT)
    ax.text(
        9.62, 2.57, "abaissement", ha="left", va="center", fontsize=11, color="#8a4712"
    )
    box(
        ax,
        0.3,
        0.95,
        10.4,
        1.25,
        LIGHT,
        STEEL,
        "Backends : CUDA · ROCm/HIP · Metal · SPIR-V/Vulkan · WGSL · CPU (JIT)",
        fs=13.2,
        color=NAVY,
    )
    ax.text(
        5.5,
        0.42,
        "Un seul code de kernel Rust ; le backend est choisi à la compilation ou au lancement",
        ha="center",
        fontsize=12,
        color=GREY,
    )
    save(fig, "rust_pres_cubeccl.png")


def burn():
    fig, ax = blank((11, 4.15))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.15)
    box(ax, 0.3, 1.15, 3.0, 2.25, PALE, NAVY, "", fs=11)
    ax.text(1.8, 2.95, "Burn", ha="center", fontsize=18, weight="bold", color=NAVY)
    ax.text(
        1.8,
        1.95,
        "apprentissage et inférence\nen Rust\nentraînement, évaluation",
        ha="center",
        va="center",
        fontsize=11.5,
        color=NAVY,
        linespacing=1.4,
    )
    arrow(ax, (3.4, 2.27), (3.85, 2.27), color=ACCENT)
    box(ax, 3.95, 1.15, 3.2, 2.25, LIGHT, STEEL, "", fs=11)
    ax.text(5.55, 2.95, "CubeCL", ha="center", fontsize=18, weight="bold", color=STEEL)
    ax.text(
        5.55,
        1.95,
        "kernels Rust portables\nDSL #[cube], IR, comptime\nautotuning",
        ha="center",
        va="center",
        fontsize=11.5,
        color=NAVY,
        linespacing=1.4,
    )
    arrow(ax, (6.9, 2.27), (7.35, 2.27), color=ACCENT)
    box(ax, 7.45, 1.15, 3.25, 2.25, PALE, ACCENT, "", fs=11)
    ax.text(
        9.075, 2.95, "Backends", ha="center", fontsize=16, weight="bold", color=ACCENT
    )
    ax.text(
        9.075,
        1.95,
        "CUDA · ROCm/HIP\nMetal · Vulkan/WebGPU\nCPU (JIT)",
        ha="center",
        va="center",
        fontsize=11.8,
        color=NAVY,
        linespacing=1.4,
    )
    ax.text(
        5.5,
        0.55,
        "Burn utilise CubeCL en production : un framework complet passe par des kernels Rust portables",
        ha="center",
        fontsize=11.5,
        color=GREY,
    )
    save(fig, "rust_pres_burn.png")


def rsmpi():
    fig, ax = blank((11, 4.35))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.35)
    box(ax, 3.65, 3.35, 3.7, 0.72, NAVY, NAVY, "Application Rust", fs=14, color="white")
    arrow(ax, (5.5, 3.3), (5.5, 2.78), color=ACCENT)
    box(ax, 0.65, 1.55, 9.7, 1.18, LIGHT, STEEL, "", fs=11)
    ax.text(
        5.5,
        2.38,
        "rsmpi : API MPI 3.1 en Rust",
        ha="center",
        fontsize=15,
        weight="bold",
        color=STEEL,
    )
    ax.text(
        5.5,
        1.92,
        "point à point · collectives · bloquant et non bloquant · #[derive(Equivalence)]",
        ha="center",
        va="center",
        fontsize=11.5,
        color=NAVY,
    )
    for x, name in ((0.65, "OpenMPI"), (4.0, "MPICH"), (7.35, "MS-MPI")):
        arrow(ax, (x + 1.5, 1.5), (x + 1.5, 1.13), color=ACCENT)
        box(ax, x, 0.35, 3.0, 0.75, PALE, STEEL, name, fs=13.5, color=NAVY)
    ax.text(
        5.5,
        0.1,
        "bindings générés pour chaque implémentation MPI",
        ha="center",
        fontsize=11.2,
        color=GREY,
    )
    save(fig, "rust_pres_rsmpi.png")


def lamellar():
    fig, ax = blank((11, 4.15))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.15)
    box(
        ax,
        0.4,
        2.95,
        10.2,
        0.92,
        LIGHT,
        STEEL,
        "Applications Rust sûres : tableaux distribués PGAS, tâches asynchrones",
        fs=13.2,
        color=NAVY,
    )
    arrow(ax, (5.5, 2.9), (5.5, 2.52), color=ACCENT)
    box(
        ax,
        0.4,
        1.45,
        10.2,
        1.02,
        NAVY,
        NAVY,
        "Runtime Lamellar (PNNL) : tâches asynchrones et mémoire globale partitionnée",
        fs=13.2,
        color="white",
    )
    arrow(ax, (5.5, 1.4), (5.5, 1.05), color=ACCENT)
    box(
        ax,
        0.4,
        0.3,
        4.85,
        0.72,
        PEACH,
        ACCENT,
        "unsafe confiné au runtime",
        fs=12.5,
        color="#8a4712",
    )
    box(
        ax,
        5.75,
        0.3,
        4.85,
        0.72,
        MINT,
        GREEN,
        "comparé à C, C++ et Chapel sur plusieurs noyaux",
        fs=11.8,
        color=NAVY,
        weight="normal",
    )
    save(fig, "rust_pres_lamellar.png")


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
    gpu_compare()
    ia_metrics()
    cubeccl()
    burn()
    rsmpi()
    lamellar()

"""Generate the figures of the technical note on Rust for scientific computing.

Run with the repository environment, from this directory or anywhere:

    python make_rust_figs.py

Produces, next to this script in ``figs/``:

- ``rust_vulnerabilites_memoire.png``: share of memory-safety vulnerabilities
  in large C/C++ codebases (Google, "Secure by Design", 2024).
- ``rust_npb.png``: NPB-Rust sequential relative time differences vs Fortran
  and C++ per kernel (Martins et al., 2025, Table II).
- ``rust_rayon_scaling.png``: measured Rayon scaling on this workstation
  (median of 3 runs, release build): dense GEMM 1024^3 and a Gray-Scott
  reaction-diffusion kernel, 1024x1024 grid, 100 steps.
- ``rust_timeline.png``: milestones 2021-2026 (studies, training, runtimes,
  RustConf 2026).
- ``rust_schema_gpu.png``: the three ways of programming GPUs from Rust.
- ``rust_schema_boucle_ia.png``: AI-assisted development loop with the Rust
  compiler as a fast checker.

Only matplotlib (and its bundled DejaVu fonts) is required. The Rayon scaling
numbers were measured with two small standalone programs (dense GEMM in
i-k-j order with rows distributed by ``par_chunks_mut``, and a two-field
Gray-Scott stencil with disjoint mutable row chunks) on an Intel i5-8365U
(4 physical cores, 8 logical threads).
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


# --------------------------------------------------------------------------
# 1) Memory-safety vulnerabilities remain ~70% in big C/C++ codebases
# --------------------------------------------------------------------------
def vulnerabilites():
    labels = ["Chrome", "Android", "Microsoft\n(CVE/an)", "Project Zero\n(zero-days)"]
    values = [70, 70, 70, 68]
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=200)
    bars = ax.bar(labels, values, color=STEEL, edgecolor=NAVY, width=0.58)
    for bar, v in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.2,
            f"~{v} %",
            ha="center",
            fontsize=12,
            weight="bold",
            color=NAVY,
        )
    ax.set_ylim(0, 82)
    ax.set_ylabel(
        "Part des vulnérabilités graves\nliée à la sûreté mémoire (%)", fontsize=11
    )
    ax.axhline(70, color=ACCENT, lw=1.4, ls="--")
    ax.text(
        3.45,
        71.5,
        "plateau ~70 % documenté sur plusieurs grands\ncodebases C/C++ (Google, 2024)",
        fontsize=10,
        color=ACCENT,
        ha="right",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=11)
    ax.set_title(
        "Vulnérabilités de sûreté mémoire dans les grands codebases C/C++",
        fontsize=12,
        color=NAVY,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        OUT / "rust_vulnerabilites_memoire.png", bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
    print("wrote", OUT / "rust_vulnerabilites_memoire.png")


# --------------------------------------------------------------------------
# 2) NPB-Rust: sequential relative differences (Martins et al., Table II)
# --------------------------------------------------------------------------
def npb_rust():
    kernels = ["EP", "CG", "FT", "IS", "MG", "BT", "SP", "LU"]
    # Relative execution-time difference of Rust vs Fortran / vs C++ (%),
    # Martins et al. 2025, Table II. Negative = Rust faster.
    vs_fortran = [3.23, -2.92, 18.18, -1.62, 1.67, -7.31, 0.75, -6.54]
    vs_cpp = [5.77, -29.92, 12.93, 0.0, -11.54, 2.44, -3.91, -19.21]
    x = np.arange(len(kernels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    ax.bar(
        x - w / 2, vs_fortran, w, label="Rust vs Fortran", color=STEEL, edgecolor=NAVY
    )
    ax.bar(x + w / 2, vs_cpp, w, label="Rust vs C++", color=ACCENT, edgecolor="#8a4712")
    ax.axhline(0, color=NAVY, lw=1.2)
    ax.fill_between([-0.6, 7.6], -5, 5, color=LIGHT, alpha=0.45, zorder=0)
    ax.text(7.55, 6.0, "bande ±5 % : parité", fontsize=10, color=GREY, ha="right")
    ax.set_xticks(x, kernels)
    ax.set_xlabel("Noyaux et pseudo-applications NPB", fontsize=11)
    ax.set_ylabel(
        "Écart de temps d'exécution (%)\nnégatif = Rust plus rapide", fontsize=11
    )
    ax.legend(fontsize=10, frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=11)
    ax.set_title(
        "NPB-Rust (séquentiel) : écarts relatifs à Fortran et C++ par noyau",
        fontsize=12,
        color=NAVY,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "rust_npb.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "rust_npb.png")


# --------------------------------------------------------------------------
# 3) Rayon scaling measured on this workstation (see module docstring)
# --------------------------------------------------------------------------
def rayon_scaling():
    threads = np.array([1, 2, 4, 8])
    gemm_t = np.array([0.5778, 0.3094, 0.1433, 0.1448])  # median of 3 runs
    gs_t = np.array([1.1401, 0.5899, 0.5073, 0.4908])
    gemm_sp = gemm_t[0] / gemm_t
    gs_sp = gs_t[0] / gs_t
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)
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
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads, threads)
    ax.set_xlabel("Fils d'exécution (pool Rayon)", fontsize=11)
    ax.set_ylabel("Accélération vs 1 fil", fontsize=11)
    ax.set_ylim(0, 9)
    ax.legend(fontsize=10, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d5dee8", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=11)
    ax.set_title(
        "Scaling Rayon mesuré (i5-8365U, 4 cœurs / 8 fils, médiane de 3)",
        fontsize=12,
        color=NAVY,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "rust_rayon_scaling.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "rust_rayon_scaling.png")


# --------------------------------------------------------------------------
# 4) Timeline 2021-2026
# --------------------------------------------------------------------------
def timeline():
    events = [
        (2021, "Étude N-corps C/Rust (CLEI)\nperformance et effort", 1),
        (2023, "EPCC : CFD Rust vs C/Fortran\nmodule Open MPI en Rust (SC-W)", -1),
        (2024, "Formation IN2P3 Rust numérique\nLamellar (PNNL, SC24)", 1),
        (2025, "NPB-Rust (arXiv)\nredémarrage Rust CUDA", -1),
        (
            2026,
            "Atelier Scientific Computing in Rust\nNVIDIA CUDA Rust, RustConf Montréal",
            1,
        ),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
    ax.set_xlim(2020.6, 2026.6)
    ax.set_ylim(-2.2, 2.2)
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
    ax.set_title(
        "Jalons Rust et calcul scientifique, 2021-2026",
        fontsize=13,
        color=NAVY,
        weight="bold",
        pad=12,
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
        (2.95, "Proposition IA\nvariantes d'algorithmes, tests"),
        (5.6, "rustc + clippy\ntypes, emprunts, lints"),
        (8.25, "Tests et recoupement\nsolutions analytiques, codes de référence"),
    ]
    for x, text in titles:
        box(ax, x, 2.7, 2.45, 1.15, STEEL if x < 5 else NAVY, NAVY, text, fs=10.5)
    for x in (2.75, 5.4, 8.05):
        arrow(ax, (x, 3.27), (x + 0.22, 3.27))

    # Feedback arrow back from tests to AI proposal, passing below.
    ax.annotate(
        "",
        xy=(4.15, 2.62),
        xytext=(9.45, 2.62),
        arrowprops={
            "arrowstyle": "-|>",
            "color": ACCENT,
            "lw": 1.8,
            "connectionstyle": "arc3,rad=0.18",
        },
    )
    ax.text(
        6.8,
        1.55,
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


if __name__ == "__main__":
    vulnerabilites()
    npb_rust()
    rayon_scaling()
    timeline()
    schema_gpu()
    schema_boucle_ia()

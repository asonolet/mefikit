---
title: "Rust pour les outils de calcul scientifique"
subtitle: "Synthèse de la note Rust"
author: "A. Sonolet"
date: "18 décembre 2026"
aspectratio: 169
---

# Contexte : Rust et le calcul scientifique

## Rust en quelques repères

![Repères historiques de Rust, 2010-2026](figs/rust_pres_historique.png){width=72%}

### Des systèmes au calcul scientifique

- Dix ans en production systèmes avant l'évaluation par les centres de calcul
- 2026 : atelier Scientific Computing in Rust et dixième édition de RustConf

## Trois contraintes des outils de calcul

![Vitesse, correction et durabilité](figs/rust_pres_trois_contraintes.png){width=82%}

### Réponse de Rust

- Performance comparable à C, Fortran et C++ sur les noyaux mesurés
- Sûreté mémoire et concurrence vérifiées à la compilation
- Outillage unifié et écosystème de parallélisme

## Les trois couches d'un outil de calcul

![Cœur numérique, orchestration et diffusion](figs/rust_pres_trois_couches.png){width=75%}

### Cohérence des trois couches

- Un compilateur qui vérifie mémoire et accès concurrents
- Une bibliothèque standard et des crates de parallélisme
- Cargo, Maturin et Spack pour la diffusion

## Des défauts C/C++ à la réponse Rust

![Trois défauts récurrents et les réponses de Rust](figs/rust_pres_defauts_rust.png){width=70%}

### Forces historiques à préserver

- Fortran : calcul numérique tabulaire et type complexe natif
- C et C++ : bibliothèques d'infrastructure HPC (MPI, solveurs creux)
- Codes existants : résultats validés et expertise des équipes

## Migrer un code C++ vers Rust : deux voies

![Deux voies de portage C++ vers Rust](figs/rust_schema_migration.png){width=58%}

### En pratique

- Coutures : wrapper sûr, remplacement composant par composant, preuve d'équivalence (SAW, Z3)
- Réécriture complète : cœur en Rust, interopérabilité aux interfaces extérieures
- Retours RustConf 2026 : Jonas Kruckenberg pour RediSearch, atelier C-to-Rust, meetup C++/Rust

## Traduction automatique : TRACTOR

![Résultats de la première évaluation TRACTOR](figs/rust_pres_tractor.png){width=65%}

### Enseignements

- Analyse statique : code plus fidèle ; modèles de langage : Rust plus naturel mais moins fiable
- Pipelines hybrides : aucun test échoué chez les six équipes à la fois
- Difficultés : équivalence au-delà des tests, comportement indéfini du C, grandes bases
- TRACTOR impose des modèles interchangeables

## Pourquoi maintenant : quatre convergences

![Écosystème, coût à l'échelle, preuve industrielle et formation](figs/rust_pres_convergences.png){width=72%}

### En France et à l'international

- France : PEPR NumPEx, CEA à la HPSF et à Kokkos, formations IN2P3 et Gray-Scott
- NERSC documente Rust pour ses utilisateurs HPC depuis 2025

## Jalons publics 2021-2026

![Jalons de Rust pour le calcul scientifique, 2021-2026](figs/rust_timeline.png){width=72%}

### À retenir

- Études comparatives, formations, runtimes et benchmarks
- Traduction assistée et sécurité, atelier dédié, RustConf 2026

## Positionnement : cœur Rust et interfaces

### Périmètre

- Code nouveau maintenu dix ans : maillages, champs, noyaux, runtimes, E/S, coutures
- Rust ne remplace ni solveurs, ni mailleurs, ni BLAS/LAPACK, ni MPI

### Interfaces

- Bindings vers l'existant : `ndarray-linalg` (BLAS/LAPACK), `rsmpi` (MPI), HDF5
- Codes historiques consomment le cœur via C, C++ ou Python
- Comparaison à Julia : Rust pour l'infrastructure de longue vie, Julia pour le prototypage (Bitar, 2024)

# Sûreté et performance

## Sûreté mémoire par le compilateur

![Code sûr vérifié à la compilation et unsafe borné](figs/rust_pres_surete.png){width=78%}

### En pratique

- `unsafe` : frontières C et allocations spécialisées, surface localisée et auditable
- Android : part des vulnérabilités mémoire sous la majorité dans le code neuf en Rust ; densités inférieures à C/C++

## Performance : les mesures convergent

![Écarts mesurés NPB-Rust et Open MPI en Rust](figs/rust_pres_perf.png){width=76%}

### Autres études

- EPCC : modèle CFD Rust au niveau de C et Fortran en séquentiel
- HPCCG/Mantevo : proche de C++ ; N-corps : performance acceptable, effort réduit
- ESA / PARMA-DITAM 2025 : performances comparables à C, sans les défauts des versions bas niveau

## Limites mesurées et explicables

### Rapports

- EPCC : version parallèle Rust plus lente que C/Fortran (duplication de tableaux dans la première écriture)
- NPB-Rust : Rayon globalement plus lent qu'OpenMP, compétitif sur la plupart des noyaux
- Open MPI en Rust : surcoûts de 7 % en latence et 12 % en bande passante

### Interprétation

- Coûts d'implémentation identifiés et corrigeables
- Même nature que les écarts entre compilateurs C++ sur un noyau donné
- Aucune garantie de résultat identique au bit près si l'ordre des additions change

## Parallélisme en mémoire partagée

### Standard et Rayon

- Threads et threads scopés (Rust 1.63) : emprunts de données locales vérifiés
- Rayon : vol de travail (`par_iter`), charges irrégulières sans dimensionner les blocs
- `chunks_mut` : lignes disjointes mutables, sûreté vérifiée par le compilateur

### Exemple d'usage

```rust
rows.par_iter_mut().enumerate().for_each(|(i, row)| {
    for j in 1..n - 1 {
        row[j] = 0.5 * src[i * n + j]
            + 0.125 * (src[(i - 1) * n + j] + src[(i + 1) * n + j]);
    }
});
```

## Scaling Rayon mesuré

![Scaling Rayon mesuré (i5-8365U, 4 cœurs)](figs/rust_rayon_scaling.png){width=55%}

### Résultats

- GEMM dense $1024^3$ en i-k-j : facteur 4,4 à 4 threads (borné par les opérations)
- Gray-Scott 1024 x 1024, 100 pas : facteur 2,0 à 4 threads (borné par la bande passante)
- Médiane de trois exécutions, compilation release, 1 à 4 threads

## Vectorisation et SIMD

### Moyens

- Boucles d'itérateurs simples vectorisées par LLVM
- `&`/`&mut` donnent l'aliasing à LLVM, absent d'un pointeur C++ nu
- SIMD via `std::arch` ; `std::simd` portable progresse en nightly

### En production et en formation

- IN2P3 : SIMD, parallélisme instruction et multithreading au programme
- RustConf 2026 : Eric Karl profile un pipeline d'imagerie médicale en Rust (Tokio, Rayon, GPU)

# Écosystème scientifique

## Algèbre linéaire : deux voies

![Pur Rust et bindings LAPACK](figs/rust_pres_linalg.png){width=80%}

### Aujourd'hui

- `faer`, `nalgebra` et `ndarray` couvrent dense et creux local ; `ndarray-linalg` donne accès à LAPACK
- Limite : algèbre creuse distribuée en maturation ; PETSc expérimente des bindings Rust

## Interopérabilité : C, C++, Fortran et Python

![Interfaces autour d'un cœur Rust](figs/rust_schema_interop.png){width=58%}

### Interfaces et coût de frontière

- C et Fortran (ABI C) : `bindgen` ; C++ : `cxx` ; Python : PyO3 + Maturin, wheels binaires
- Tableaux copiés aux frontières (pas de propriété partagée) ; le cœur garde la logique
- Traitements internes sur vues ; coût circonscrit aux échanges

## rsmpi : MPI 3.1 depuis Rust

![rsmpi et les implémentations MPI](figs/rust_pres_rsmpi.png){width=68%}

### Ce que la crate expose

- communications point à point et collectives, sous formes bloquantes et non bloquantes
- types dérivés par `#[derive(Equivalence)]` ; bindings adaptés à OpenMPI, MPICH et MS-MPI
- limites : RMA et E/S parallèles MPI pas encore exposées côté Rust

## Lamellar : un runtime PGAS en Rust

![Lamellar : tâches asynchrones et PGAS](figs/rust_pres_lamellar.png){width=62%}

### Ce que ça démontre

- runtime de tâches asynchrones et de mémoire globale partitionnée écrit en Rust au PNNL
- applications en Rust sûr avec tableaux distribués ; `unsafe` confiné au runtime
- performances comparables aux implémentations C/C++ et à Chapel sur plusieurs noyaux
- NERSC documente Rust pour ses utilisateurs HPC depuis 2025

## Génie logiciel : Cargo comme outil unique

![Chaîne Cargo et diffusion](figs/rust_pres_cargo.png){width=72%}

### Reproductibilité et diffusion

- Même source, mêmes versions, même découpage donnent le même résultat (pas forcément au bit près)
- `rust-toolchain.toml` fige la chaîne ; `cargo test` statue partout
- Écosystème au-delà du HPC : Polars, Burn, Candle, GeoRust

## Portabilité : de la station au calculateur

![Même code source sur station et calculateur](figs/rust_pres_portabilite.png){width=76%}

### Continuité

- Mêmes tests et même sémantique du développement à la production
- Un seul outil en préparation, couplage et post-traitement

# GPU en Rust

## Trois voies GPU

![Trois voies GPU en Rust](figs/rust_schema_gpu.png){width=58%}

### Vue d'ensemble

- Voie 1 : hôte Rust, kernel dans un langage GPU établi
- Voie 2 : hôte et kernel en Rust via DSL ou backend de compilation
- Voie 3 : `std::offload`, déportement décidé par le compilateur

## Voie 1 : hôte Rust, kernel établi

### Outils et exemples

- `wgpu` : WebGPU en Rust pur, WGSL via Naga vers SPIR-V, MSL, HLSL
- `cudarc` : bindings sûrs du pilote CUDA, kernels PTX ou CUDA C++
- OpenCL avec `minicl` (Helluy) ; `tutorust`, prototype MHD à 6 M tétraèdres

### Maturité

- Production : Firefox, Servo, Deno
- RustConf 2026 : runtime ONNX d'Ada Hieta génère des compute shaders WGSL
- Choix par défaut si kernels CUDA/OpenCL/GLSL existants ou portabilité multi-fabricants

## CubeCL : un kernel Rust portable

![Pipeline CubeCL : de #[cube] aux backends](figs/rust_pres_cubeccl.png){width=68%}

### Ce que fait CubeCL

- fonction Rust annotée `#[cube]` réécrite en une représentation intermédiaire propre
- spécialisation `comptime`, autotuning au premier lancement
- abaissement vers CUDA, ROCm/HIP, Metal, SPIR-V/Vulkan, WGSL ou CPU ; API encore alpha

## Burn : un framework complet sur CubeCL

![Burn, CubeCL et les backends](figs/rust_pres_burn.png){width=70%}

### Un exemple démonstratif

- framework d'apprentissage et d'inférence écrit en Rust, avec backends GPU et CPU
- Burn s'appuie sur CubeCL en production pour viser CUDA, ROCm/HIP, Metal, Vulkan/WebGPU et CPU
- la session CubeCL de RustConf 2026 a détaillé le backend JIT CPU et ses choix LLVM (M.-A. Manningham)

## cutile-rs : tuilage et concurrence sûre

### Ce qui est fait

- modèle tuile CUDA Tile, Rust stable (1.89+), JIT vers CUDA Tile IR au premier lancement
- ownership Rust étendu hôte/dispositif : sorties mutables partitionnées, entrées en lecture seule
- les compétitions de données sont rejetées par construction

### Usage et statut

- créé par Melih Elibol (NVIDIA), présenté à RustConf 2026 avec « Fearless Concurrency on the GPU »
- usage rapporté dans le moteur d'inférence Grout (HuggingFace) et dans mistral.rs
- API encore précoce

## Voie 2 (suite) : compilation Rust vers GPU

### cuda-oxide et rust-cuda

- `cuda-oxide` (NVIDIA) : backend `rustc`, MIR vers MLIR (Pliron) puis PTX, `#[kernel]`
- `cargo oxide run` ; GEMM en Rust pur sur GPU Blackwell
- `rust-cuda` (Rust-GPU, redémarré en 2025) : vers NVVM IR, réutiliser des crates crates.io

### rust-gpu et vision

- `rust-gpu` : Rust vers SPIR-V pour Vulkan, nightly épinglée
- Christian Legnitto (RustConf 2026) : « Making GPUs Feel Native in Rust », GPU comme cible ordinaire du compilateur

## Voie 3 : `std::offload`

### Fonctionnement

- Module expérimental nightly (rust-lang/rust#131513), Rust Project Goals 2025H2
- `#[offload_kernel]`, `offload!` ; compilation hôte, dispositif, hôte finale
- Aliasing explicite : `&[f32]` transféré sans recopie retour, `&mut` dans les deux sens

### État et limites

- Runtime LLVM Offload, issu de `libomptarget`, appelable via `liboffload` (LLVM 22)
- Combinable avec `std::autodiff` ; cibles NVIDIA, AMD, Intel à terme
- Finition 2025H2-2026, stabilisation non demandée ; `dyn Trait` non supporté
- Manuel Drehwald a présenté l'état du projet à RustConf 2026

## Comparaison des voies GPU

![Comparaison des trois voies GPU](figs/rust_pres_gpu_compare.png){width=78%}

### Lecture

- Voie 1 mature ; voie 2 en production partielle ; voie 3 en finition dans le compilateur

# Développement assisté et perspectives

## Le compilateur comme oracle local

![Boucle de développement assisté en Rust](figs/rust_schema_boucle_ia.png){width=60%}

### Boucle

- Conception humaine des invariants
- Proposition, puis `rustc` et `clippy`, puis tests et recoupement numérique
- Diagnostics structurés et localisés renvoyés au modèle

## Ce que la littérature mesure

![Trois mesures de l'apport du compilateur](figs/rust_pres_ia_metrics.png){width=78%}

### Propriétés de Rust

- Corpus homogène : Cargo, `rustfmt`, `clippy`, documentation générée
- Verbosité utile : propriété, durées de vie, erreurs explicitées
- Limite : le compilateur garantit la cohérence, pas la justesse scientifique

## Limites de la boucle agentique

### Constat de Lisa Crossman (RustConf 2026)

- Un parseur bioinformatique passe `clippy` et les tests, avec un défaut d'efficacité de conception
- Revue humaine révèle le problème ; gain corrigé de 7 à 9,7 face à Biopython
- Une boucle agentique peut tourner des centaines d'itérations sans garde-fou

### Bonnes pratiques

- Arrêts durs, revue des spécifications et des diffs
- L'humain fixe les invariants et arbitre les compromis d'interface
- Le compilateur attrape emprunts, bornes de traits et crates inventées

## Acquis présents

### Performance et parallélisme

- Séquentiel au niveau de C, Fortran et C++ sur les noyaux mesurés
- Parallélisme partagé sûr et mesuré (threads scopés, Rayon)
- Distribué : `rsmpi`, runtime PGAS Lamellar, module Open MPI en Rust

### GPU et communauté

- Voie 1 en production (`wgpu`, kernels existants)
- Voie 2 en production (Burn/CubeCL, cutile-rs) ; voie 3 en finition (`std::offload`)
- Atelier dédié 2026, RustConf 2026, formations IN2P3 et Gray-Scott

## Perspectives

### Chantiers identifiés

- Algèbre linéaire creuse distribuée ; MPI avancé (RMA, E/S parallèles)
- Stabilisation de `std::offload` et `std::autodiff`
- Convergence des projets GPU Rust (`rust-gpu`, `rust-cuda`, `cuda-oxide`)
- Intégration dans les codes existants : coutures Python/C++/BLAS/MPI ou réécriture testée

### Conditions de durabilité

- Périmètre par périmètre, équivalence mesurée
- Conception humaine des invariants, propositions statuées, recoupement numérique systématique
- Rust peut alors servir durablement les outils de calcul scientifique

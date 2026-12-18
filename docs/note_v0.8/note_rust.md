---
documentclass: docISAS
classoption:
  - lesim
  - nt
---

# Contexte : un langage compilé moderne pour les outils de calcul scientifique

Les outils de calcul scientifique (bibliothèques de maillage, solveurs,
chaînes de pré- et post-traitement, runtimes parallèles) sont des logiciels
de longue vie, exécutés sur des données volumineuses, souvent en parallèle,
et partagés par de nombreux utilisateurs. Ils partagent trois contraintes.
Les boucles internes doivent tourner à la vitesse du matériel. Les erreurs
de mémoire ou de concurrence doivent être rares, parce qu'elles coûtent
des heures de calculateur et produisent des résultats faux sans prévenir.
Le logiciel doit enfin pouvoir être construit, testé, diffusé et interfacé
durablement, de la station de travail au calculateur.

La présente note examine ce qu'apporte Rust à ces trois contraintes, en
comparaison avec Fortran, C et C++, qui restent les langages de référence
du calcul scientifique. Elle s'appuie sur la littérature publiée (rapports
de centres de calcul, études comparatives sur des noyaux et des
pseudo-applications, revues et actes de conférences), sur des mesures
reproductibles effectuées pour cette note, et sur des exemples de logiciels
existants, en France comme à l'international.

La thèse défendue tient en trois points. Premièrement, Rust atteint le
niveau de performance de C, Fortran et C++ sur les noyaux mesurés, tout en
garantissant à la compilation l'absence d'erreurs de mémoire et de
compétition de données dans le code sûr : les études de l'EPCC sur un
modèle de mécanique des fluides [1], la suite NPB portée en Rust [2] et
les travaux sur l'infrastructure MPI aboutissent à ce constat.
Deuxièmement, l'essentiel du gain pour un outil de calcul ne se situe pas
dans les boucles, mais dans le génie logiciel : un outil unique pour la
construction, les dépendances, les tests, l'analyse statique et la
documentation, des interfaces fines vers Python et C++, et un écosystème
parallèle (Rayon et les fils scopés en mémoire partagée, MPI en mémoire
distribuée), déjà utilisable et mesuré. Troisièmement, ces propriétés se
renforcent mutuellement avec le développement assisté par modèle de
langage : le compilateur Rust fournit à l'outil de génération un oracle
rapide, déterministe et localisé, ce que la littérature récente quantifie
et ce que des projets mixtes, dont mefikit, pratiquent au quotidien.

## Les trois couches d'un outil de calcul scientifique

Tout outil de calcul scientifique se décompose en trois couches. La
première est le cœur numérique : boucles, algèbre linéaire dense ou
creuse, géométrie, entrées-sorties binaires. Elle est dominée par la
performance et l'accès à la mémoire. La deuxième est l'orchestration :
parallélisme en mémoire partagée sur un nœud, mémoire distribuée entre
nœuds, accélérateurs, tâches asynchrones. Elle est dominée par la
correction (une compétition de données y produit un résultat faux sans
message d'erreur) et par la portabilité entre machines. La troisième est
la diffusion : construction reproductible, paquets pour les stations et
les calculateurs, interfaces depuis les langages des utilisateurs, Python
en tête, et depuis les codes existants en C, C++ ou Fortran. Elle est
dominée par le coût de maintenance, qui se paie pendant des années.

Fortran, C et C++ couvrent ces trois couches depuis des décennies, avec
des écosystèmes qui se sont constitués par sédimentation : un système de
construction par projet, un gestionnaire de paquets par plateforme, des
bindings rédigés à la main. Rust a été conçu, dès 2010, avec les trois
couches présentes à l'esprit : un compilateur qui vérifie la mémoire et
les accès concurrents, une bibliothèque standard et des crates de
parallélisme fondés sur ces mêmes vérifications, et un outil de
construction unique qui produit aussi bien une bibliothèque pour crates.io
qu'une extension Python par Maturin ou un module Spack pour les
calculateurs. C'est cette cohérence entre les trois couches, plus encore
que la performance des boucles, qui distingue Rust pour les outils de
longue vie.

## Pourquoi Rust arrive maintenant dans le calcul scientifique

Rust a été conçu chez Mozilla dès 2010, pour un navigateur où les erreurs
de mémoire coûtaient cher en plantages et en failles de sécurité. La
version 1.0 date de 2015, la gouvernance est passée à une fondation
indépendante, et RustConf a fêté sa dixième édition en 2026 [42]. Le
langage a donc passé une décennie en production dans les systèmes avant
que les centres de calcul ne l'évaluent.

L'adoption industrielle est aujourd'hui documentée par des chiffres.
Google rapporte pour Android une densité de
vulnérabilités de sûreté mémoire environ mille fois inférieure en Rust
qu'en C et C++, des changements quatre fois moins souvent annulés après
mise en production, et des revues de code raccourcies d'environ un quart
[4]. Canonical a remplacé des utilitaires système d'Ubuntu par des
réécritures Rust en 2025 et les porte avec un support de quinze ans en
version LTS [39]. Microsoft présente à RustConf 2026 des preuves
d'équivalence automatisées, avec SAW et Z3, qui valident des réécritures
de code C++ en Rust avant leur mise en service [47]. Firefox intègre des
crates Rust par FFI (interface d'appel vers un autre langage) dans un
navigateur C++ mature [45]. Le fil BorrowSanitizer
de la même conférence part du constat que Rust entre dans des applications
C++ critiques du noyau Linux à Chromium [48].

La migration de code C ou C++ vers Rust était un sujet récurrent de
RustConf 2026, avec un fil complet de sessions sur ce thème. Un atelier,
« C-to-Rust, Beyond the Basics », y était consacré [44].
Jonas Kruckenberg y a présenté la migration de RediSearch, une base de
code C complexe et critique, avec ses difficultés techniques et
organisationnelles [43]. Amelia Payne (Microsoft Azure) y a présenté les
preuves d'équivalence déjà citées [47]. Un meetup dédié aux traductions
C++ vers Rust a réuni des praticiens pour coordonner leurs efforts et
éviter de fragmenter les écosystèmes ouverts [46]. David Sankel y a
présenté Zngur, l'intégration Rust/C++ simplifiée [37], et Divya
Chakarwarti les motifs de conception qui transforment des API C++ en Rust
idiomatique [36]. Ces retours montrent qu'une migration progressive par les
coutures fonctionne : encapsuler une API C++ existante derrière un wrapper
sûr, remplacer un composant par une crate derrière la même interface,
prouver l'équivalence avec l'ancien code, puis étendre le périmètre. Ce
n'est pas une obligation. Une réécriture complète, avec une interface
repensée, est aussi une voie défendable, comme mefikit face à MEDCoupling.

Cette arrivée en HPC au moment présent tient à cinq convergences. La
première est la maturité de l'écosystème : les crates de parallélisme, les
bindings MPI et les outils de diffusion existent et ont été évalués par
des tiers, EPCC [1] et NERSC [40]. La deuxième est le coût des
défauts à l'échelle actuelle : nœuds multicœurs et accélérateurs, exécutions
longues, programmes exascale qui cherchent la productivité de leurs équipes
[15]. Une compétition de données ou un débordement y coûte des heures de
calculateur, et la garantie du compilateur se paie avant la production.
La troisième est la preuve industrielle. Les usages mesurés chez Google,
Canonical ou Microsoft déplacent la question du risque pour un
département de simulation.
La quatrième est la baisse de la barrière d'entrée : formations dédiées
[12][13], documentation des centres pour leurs utilisateurs [40], et
développement assisté où le compilateur statue sur les propositions [33].
La cinquième est la baisse du coût de migration. Le programme TRACTOR de
la DARPA finance depuis 2024 la traduction automatique de C ancien vers
Rust [50], et son premier rapport d'évaluation indépendant mesure six
équipes sur 150 tests [51]. La méthode nous concerne directement : traduire
en gardant des tests, comparer les résultats avant et après sur les mêmes
entrées, et garder une revue humaine là où les tests ne suffisent pas ;
Microsoft décrit la même trajectoire en production [52].
Il y a dix ans, les briques manquaient encore pour brancher un outil de
calcul sur MPI, BLAS et Python de façon durable. Elles existent, et les
centres les testent. C'est ce croisement qui explique l'arrivée de Rust en
HPC à ce moment précis.

## Fortran, C et C++ : des références établies, un coût de maintenance réel

Fortran reste excellent pour le calcul numérique tabulaire : la suite NPB
en témoigne. Son noyau FT exploite le type complexe natif, absent de C++
et de Rust [2]. C et C++ portent l'essentiel des
bibliothèques d'infrastructure du calcul haute performance, de MPI aux
solveurs creux. Les codes existants, leurs résultats validés et
l'expertise de leurs équipes constituent un actif qu'aucun langage ne
remplace par simple décision.

Trois classes de défauts et de maintenance reviennent sans cesse. La première est
la sûreté mémoire, c'est-à-dire l'absence d'erreurs d'accès à la mémoire.
Une synthèse Google de 2024 estime qu'environ 70 pour cent des
vulnérabilités graves des grands codebases C et C++ sont de telles
erreurs [4]. Pour nos codes de simulation, l'enjeu est la fiabilité des
résultats. Dépassements de tableaux, lectures après
libération et écritures concurrentes produisent des résultats faux ou des
heures de calculateur perdues, et les tests ne peuvent que les
échantillonner.

La deuxième classe est la concurrence : C et C++ laissent au programmeur
la discipline des verrous et des partages, et OpenMP ajoute des directives
dont la correction ne se vérifie pas à la compilation. La troisième est
la maintenance de l'outillage : construire la même bibliothèque sur dix
plateformes, l'interfacer en Python, la packager pour un centre de
calcul, relèvent de procédures propres à chaque projet, entretenues
configuration par configuration. Ajouter une opération, la tester et la
livrer partout doit coûter peu, faute de quoi un outil vieillit avec ses
utilisateurs. C'est sur ces trois classes (mémoire, concurrence,
maintenance) que Rust change la donne, sans rien céder sur
les boucles.

## Positionnement : un cœur Rust branché sur les bibliothèques établies

Rust ne remplace ni les solveurs, ni les générateurs de maillages, ni les
bibliothèques d'algèbre linéaire éprouvées, ni les implémentations MPI.
Son positionnement pour les outils de calcul est celui d'un cœur nouveau,
interface vers l'existant : les algorithmes propres vivent en Rust, les
briques matures restent accessibles par bindings (BLAS et LAPACK
derrière `ndarray-linalg`, MPI derrière `rsmpi`, HDF5 derrière la crate
homonyme) et les codes historiques consomment le cœur par des interfaces
minces en C, C++ ou Python. Le périmètre naturel de Rust est donc le code
que l'on écrit aujourd'hui et que l'on maintiendra pendant dix ans :
utilitaires de maillage et de champs, noyaux de calcul nouveaux, runtimes,
outils d'entrée-sortie, et les coutures entre codes. La littérature le
formule ainsi dès 2024 : Rust se place pour le calcul scientifique comme
un langage compilé sûr et concurrent, là où Julia vise le prototypage
performant ; le choix dépend du projet, et les projets d'infrastructure
de longue vie relèvent du premier cas [8].

| Aspect | Fortran | C | C++ | Rust |
|---|---|---|---|---|
| Performance des boucles | référence | référence | référence | au niveau mesuré (partie suivante) |
| Sûreté mémoire | partielle (bornes optionnelles) | non garantie | non garantie | garantie dans le code sûr, à la compilation |
| Compétition de données | non vérifiée | non vérifiée | non vérifiée | rejetée à la compilation (`Send`/`Sync`) |
| Construction et dépendances | par projet | par projet | par projet (CMake et autres) | un outil unique : Cargo |
| Diffusion Python / HPC | bindings ad hoc | bindings ad hoc | bindings ad hoc | PyO3/Maturin (wheels), Spack, crates.io |
| Parallèle mémoire partagée | OpenMP | OpenMP, pthreads | OpenMP, threads | bibliothèque standard, Rayon |

# Avantages de Rust pour le calcul scientifique

## Sûreté mémoire et concurrence sans compétition de données

Le système de propriété et d'emprunts de Rust (qui vérifie quel code possède
et peut lire ou modifier chaque donnée) interdit à la compilation
les accès après libération, les doubles libérations et les dépassements
de tableaux, sans ramasse-miettes et sans pause imprévisible : le coût
des vérifications strictement nécessaires est nul à l'exécution, parce
qu'elles ont été acquittées une fois par le compilateur. Le même système
garantit l'absence de compétition de données : un programme accepté peut
partager des données entre fils d'exécution, et le compilateur refuse
toute écriture concurrente non synchronisée. Pour un parcours parallèle
sur un grand maillage ou un grand tableau, l'absence de compétition de
données n'est donc plus une discipline de relecture. C'est une propriété
démontrée par le compilateur sur le code sûr.

Le code `unsafe`, nécessaire aux frontières avec les bibliothèques C et
aux allocations spécialisées, reste possible ; il est localisé,
explicitement marqué et auditable comme tel. C'est d'ailleurs là que se
concentrent les vulnérabilités résiduelles de l'écosystème Rust, ce que
les études d'écosystème le documentent : la surface dangereuse
devient visible et bornée, au lieu d'être diffuse dans tout le programme. Les gains mesurés en
production vont dans le même sens : chez Google, la part des
vulnérabilités de sûreté mémoire dans les nouveautés d'Android est
tombée sous la majorité à mesure que le code neuf en Rust croissait, avec
des densités par ligne de code ordres de grandeur inférieures à celles du
C et du C++ historiques [4].

## Performance : le niveau de C, Fortran et C++ sur les noyaux mesurés

Rust compile vers LLVM, comme Clang. Ses abstractions à coût nul
(itérateurs fusionnés, génériques monomorphisés, vues empruntées sans
copie) n'ajoutent pas d'instruction. Deux informations supplémentaires
sont disponibles pour l'optimiseur et absentes de C ou C++ : l'aliasing
est explicite dans les types (`&` partagé ou `&mut` exclusif), ce qui
fonde des vectorisations sûres, et les entiers ont des tailles et des
signes portés par le type, sans conversions implicites. Le rapport
technique de l'EPCC, centre de calcul d'Édimbourg, rend compte d'un
modèle de mécanique des fluides réimplémenté en Rust, C et Fortran, en
sériel et en parallèle, sur plusieurs tailles : en sériel, Rust est aussi
performant que C et Fortran [1]. La suite de benchmarks NAS Parallel
Benchmarks portée en Rust (NPB-Rust) donne, en séquentiel, un temps
global 1,23 pour cent plus lent que Fortran et 5,59 pour cent plus rapide
que C++. Les écarts par noyau sont contrastés : de $-30$ pour cent
sur CG face à C++ à $+18$ pour cent sur FT face à Fortran, noyau à
transformées de Fourier complexes où le type complexe natif de Fortran
explique l'écart [2]. La figure \ref{fig:rust-npb} rassemble ces écarts.

![NPB-Rust, version séquentielle : écarts relatifs de temps d'exécution par noyau, Rust face à Fortran et face à C++, d'après Martins et al. [2]. La plupart des écarts restent à quelques pour cent ; CG et LU favorisent nettement Rust face à C++, FT favorise Fortran.](figs/rust_npb.png){#fig:rust-npb}

Les autres études convergent. L'étude N-corps de Costanzo et al. conclut
que Rust maintient une performance acceptable tout en réduisant l'effort
de programmation par rapport à C [3]. Le portage en Rust de HPCCG, la
mini-application de référence de la suite Mantevo, montre un code proche
de C++ en performance, avec les garanties du compilateur en plus [9].
Le module de mémoire partagée d'Open MPI réécrit en Rust par Tronge et
Pritchard n'accuse que 7 pour cent de surcoût de latence et 12 pour cent
de bande passante sur les micro-benchmarks OSU, au prix d'un code dont
la sûreté mémoire est garantie par construction [7]. Portée sur des
benchmarks de systèmes spatiaux de l'ESA, l'évaluation PARMA-DITAM 2025
trouve des performances séquentielles et parallèles comparables à C, avec
des implémentations Rust exemptes des défauts détectés dans les versions
bas niveau [10]. Deux limites ont été mesurées. Dans le rapport EPCC, la
version parallèle Rust est plus lente que C et Fortran parce que sa
première écriture dupliquait des tableaux pour satisfaire l'analyse
d'emprunts [1]. Dans NPB-Rust, Rayon est globalement plus lent qu'OpenMP
sur cette suite, tout en étant compétitif sur la plupart des noyaux [2].
Ce sont des coûts d'implémentation identifiés et corrigeables, au même
titre que les écarts entre compilateurs C++ sur un noyau donné.

## Multithreading : Rayon, fils scopés et vectorisation

La bibliothèque standard fournit les fils d'exécution et, depuis Rust
1.63, les fils scopés, qui empruntent des données locales avec vérification
des emprunts. Sur cette base, Rayon met en œuvre un ordonnanceur à vol de
travail (*work stealing*) : les itérateurs parallèles `par_iter` se
découpent dynamiquement, ce qui traite proprement les charges irrégulières
(cellules polyédriques, particules, voisinages de tailles variables)
sans que l'utilisateur ait à dimensionner les blocs. L'idiome central
pour les tableaux est le découpage en morceaux disjoints mutables,
`chunks_mut`, dont la sûreté est exactement celle que le compilateur
vérifie :

```rust
// Lignes de sortie disjointes, lues depuis le tableau source immuable.
// Le compilateur prouve l'absence d'écritures concurrentes sur une même ligne.
rows.par_iter_mut().enumerate().for_each(|(i, row)| {
    for j in 1..n - 1 {
        row[j] = 0.5 * src[i * n + j]
            + 0.125 * (src[(i - 1) * n + j] + src[(i + 1) * n + j]
                     + src[i * n + j - 1] + src[i * n + j + 1]);
    }
});
```

La figure \ref{fig:rust-rayon} donne des mesures effectuées pour cette note
sur une station de travail (Intel i5-8365U, 4 cœurs physiques et 8 fils
logiques, médiane de trois exécutions, compilation release). Un produit
matriciel dense $1024^3$ en ordre i-k-j, lignes distribuées par
`chunks_mut`, est accéléré d'un facteur 4,0 dès 4 fils, le plafond physique
de la machine. Un noyau de réaction-diffusion de Gray-Scott sur grille
$1024 \times 1024$ (deux champs, 100 pas, même idiome) atteint un facteur
2,3 à 8 fils et sature plus tôt, parce qu'il est borné par la bande
passante mémoire. Le scaling suit donc les cœurs physiques quand le
calcul est borné par les opérations, et la bande passante quand il est
borné par les données. À RustConf 2026, le retour d'expérience d'Eric Karl
sur un pipeline d'imagerie médicale porté de Python à Rust illustre le
même écosystème en production, avec Tokio pour l'asynchrone, Rayon pour
le CPU et le GPU pour l'inférence [35].

![Scaling Rayon mesuré pour cette note (station i5-8365U, 4 cœurs / 8 fils, médiane de trois exécutions). Le GEMM dense suit les cœurs physiques jusqu'à 4 fils (facteur 4,0) ; le noyau Gray-Scott, borné par la bande passante, sature à 2,3. Protocole et code dans `make_rust_figs.py`.](figs/rust_rayon_scaling.png){#fig:rust-rayon}

Côté vectorisation, le compilateur vectorise les boucles d'itérateurs
simples comme en C++, et l'explicitation de l'aliasing par `&`/`&mut`
donne à LLVM des informations qu'un pointeur C++ nu ne porte pas. Les
intrinsèques SIMD sont accessibles via `std::arch`, et le SIMD portable
(`std::simd`) progresse en nightly. La formation IN2P3 décrite plus loin
met précisément ce trio (SIMD, parallélisme au niveau instruction,
multithreading) au programme de ses travaux pratiques [12].

## Algèbre linéaire : pur Rust et bindings BLAS/LAPACK

L'algèbre linéaire est le premier besoin d'un outil de calcul, et Rust y
répond par deux voies complémentaires. La voie pur Rust d'abord : `faer`
fournit une algèbre linéaire dense et creuse complète (décompositions
LU, QR, Cholesky, SVD, formats creux CSC et CSR avec ordonnancements
AMD/COLAMD), écrite en Rust pur, sans dépendance à BLAS ou LAPACK, donc
portable, cross-compilable et vérifiable par les tests du projet [18]. `nalgebra`
couvre les matrices de petite taille des applications géométriques ;
`ndarray` fournit les vues multidimensionnelles sur lesquelles la plupart
des codes numériques se construisent, avec la multiplication BLAS en
option ou le noyau `matrixmultiply` intégré. La voie des bindings ensuite :
`ndarray-linalg` expose QR, Cholesky, valeurs propres et SVD au-dessus
de LAPACK, en liant au choix OpenBLAS, le LAPACK netlib ou Intel MKL par
une simple feature Cargo [19]. Un projet choisit donc son curseur :
cœur pur Rust quand la portabilité et l'audit priment, backend historique
derrière le même trait quand les performances de BLAS/LAPACK sur la
machine cible sont requises. La limite actuelle, documentée par une
évaluation HPC de 2025, est l'algèbre linéaire creuse distribuée : les
outils creux en Rust pur sont en maturation et les grands solveurs
distribués restent à brancher par interopérabilité [11]. Le chantier est
identifié, et il avance par bindings : la roadmap de PETSc liste des
bindings Rust parmi ses axes de développement, aux côtés de Python et
Julia, et un dépôt petsc-rs expérimental existe sous l'organisation
PETSc du GitLab depuis 2021 [49]. Il n'est pas question de réécrire PETSc
en Rust.

## Interopérabilité : C, C++, Fortran et Python depuis le même cœur

Un outil de calcul ne vit jamais seul : il est lu depuis Python dans le
pré-traitement, lié dans un code C++ de simulation, et alimenté par des
bibliothèques C et Fortran historiques. Rust est conçu pour ces coutures.
L'interface avec C passe par l'ABI C, stable : `bindgen` génère les
bindings depuis les en-têtes C (et, à travers eux, depuis les
bibliothèques Fortran exposées en C), `cxx` génère les interfaces
bidirectionnelles Rust/C++ vérifiées par les types des deux côtés, et
PyO3 avec Maturin produit les extensions Python distribuées en wheels
binaires. La discipline qui rend l'ensemble tenable est celle que mefikit
applique : le cœur contient toute la logique, les bindings ne convertissent
que les types et traduisent les erreurs. Validation, invariants et règles
de repli vivent une seule fois.

RustConf 2026 a aussi traité cette couture : Divya
Chakarwarti (Google) y présente les motifs de conception qui transforment
des API C++ en Rust idiomatique [36], David Sankel (Adobe) y présente
Zngur, l'intégration Rust/C++ simplifiée [37], et Tomáš Šedovič y donne
le point d'avancement du projet « Bringing Rust into Python » [38]. Le
coût de frontière est réel et doit être énoncé : faute de propriété
partagée de la mémoire entre Rust et Python, les tableaux se copient au
passage de la frontière dans la plupart des bindings actuels. C'est le
compromis déjà documenté pour mefikit vers NumPy et vers C++.
Les traitements internes opèrent sur des vues. Le coût est circonscrit
aux échanges avec l'extérieur, là où l'alternative C++ historique paie le
même prix en procédures de construction multiplateformes.

## MPI, PGAS et calcul distribué

Les briques de base du calcul distribué existent en Rust. La crate
`rsmpi` expose MPI 3.1 depuis Rust (communications point à point et
collectives, sous leurs formes bloquantes et non bloquantes, types dérivés
par `#[derive(Equivalence)]`), sur OpenMPI, MPICH et MS-MPI, avec génération
des bindings adaptée à chaque implémentation [17]. Ses limites actuelles
sont explicites : la communication unilatérale (RMA) et les entrées-sorties
parallèles MPI ne sont pas encore exposées côté Rust. Au-dessus de MPI,
deux travaux montrent la direction. Lamellar, runtime PGAS (mémoire globale
partitionnée) et de tâches écrit en Rust au Pacific Northwest National
Laboratory, présente des
performances comparables aux implémentations C, C++ et Chapel sur un
sous-ensemble de la suite BALE. Le code `unsafe` est confiné au runtime
et les applications utilisent des tableaux distribués en Rust sûr
[6] ; le module de mémoire partagée d'Open MPI réécrit en Rust [7] montre
que même l'infrastructure MPI elle-même est un candidat naturel. Le NERSC,
l'un des grands centres américains, documente depuis 2025 l'usage de Rust
pour ses utilisateurs HPC (modules, documentation et écosystème curaté
pour des chercheurs familiers de C++, OpenMP et MPI mais non de Rust [40]).

## Génie logiciel modernisé : un seul outil, de Cargo aux wheels

Le gain le plus durable tient à l'outillage. Cargo est à la fois le
compilateur pilote, le gestionnaire de dépendances résolues dans un
fichier de verrouillage, l'exécuteur de tests,
le lanceur d'analyse statique `clippy`, le formateur `rustfmt` et le
générateur de documentation. Il n'y a ni CMake par projet, ni procédure de
paquet par plateforme à inventer : un projet déclare ses dépendances une
fois, fige la chaîne de production par `rust-toolchain.toml`, et la même
commande `cargo test` statue partout. Le même code source, avec les mêmes
versions de dépendances verrouillées et le même compilateur épinglé, donne
le même résultat sur un poste de travail et sur un calculateur. C'est la
reproductibilité, et elle facilite les comparaisons entre machines. Elle ne
garantit pas un résultat identique au bit près : comme en C++ ou Fortran,
si l'ordre des additions change avec le découpage parallèle, les derniers
chiffres peuvent différer ; le même code, les mêmes versions et le même
découpage donnent le même résultat. La publication sur crates.io génère
la documentation sur docs.rs ; la publication Python par Maturin produit,
d'après la configuration d'intégration continue de mefikit, de l'ordre
d'une centaine de configurations binaires (plateformes croisées avec les
versions de CPython) en une vingtaine de minutes, avec publication
automatisée sur PyPI ; l'empaquetage Spack sert les environnements de
calcul intensif. Lorsque la matrice doit évoluer, on régénère le fichier
d'intégration continue et l'on relance : le coût de portage cesse d'être
proportionnel au nombre de plateformes. La keynote de RustConf 2026 de
Jon Seager illustre la même mécanique à grande échelle : Ubuntu 25.10 a
remplacé des utilitaires système par des réécritures Rust, et Ubuntu
26.04 LTS les porte avec un engagement de support de quinze ans [39].

## De la station de travail au calculateur HPC

La même source sert les deux mondes. Sur la station : `cargo test`, les
wheels Python pour les notebooks et le pré-traitement, la compilation
release en une commande. Sur le calculateur : la même bibliothèque
consommée par Spack depuis un code C++ sans interpréteur embarqué, ou le
binaire Rust lancé sous `mpirun` avec la crate MPI adaptée à
l'implémentation du centre. Il n'y a ni ramasse-miettes dont les pauses
perturberaient les mesures, ni dépendance à un interpréteur sur les
nœuds de calcul, ni écart de sémantique entre le développement et la
production. Pour un outil de calcul, cette continuité station-calculateur
est nécessaire : un même outil sert alors en préparation, en couplage et
en post-traitement, avec les mêmes tests.

# Logiciels scientifiques en Rust et démarches en cours

## Exemples établis et prototypes aboutis

Les exemples se sont multipliés en quelques années, de l'étude comparative
au logiciel diffusé. Polars, moteur de requêtes sur DataFrames écrit en
Rust et exposé en Python et en Rust, exécute ses requêtes en multithread
vectorisé sur le modèle colonne Arrow, avec déversement sur disque quand
les données dépassent la mémoire [20]. Dans
l'apprentissage automatique, Burn et Candle fournissent des frameworks
d'entraînement et d'inférence écrits en Rust, avec des backends GPU. Pour les tableaux et
l'algèbre linéaire, `ndarray`, `faer` et `nalgebra` forment l'écosystème
de base [18][19]. Pour la géométrie et les données spatiales, l'écosystème
GeoRust (`geo`, GeoArrow) prolonge les mêmes briques vers la donnée
géo-spatialisée. Pour le calcul parallèle lui-même, Lamellar [6],
NPB-Rust [2], HPCCG en Rust [9] et le module Open MPI en Rust [7] en
marquent les jalons publics. La figure \ref{fig:rust-timeline} situe ces
étapes entre 2021 et 2026.

![Jalons publics de Rust pour le calcul scientifique, 2021-2026 : études comparatives, formation, runtimes et benchmarks, traduction assistée et sécurité, atelier dédié et RustConf 2026.](figs/rust_timeline.png){#fig:rust-timeline}

Mefikit, bibliothèque de maillages portée par le laboratoire, s'inscrit dans ce
paysage comme un exemple de projet complet : cœur Rust écrit à la main,
interface Python idiomatique distribuée en wheels, interface C++ mince
empaquetée par Spack pour les codes de simulation (TRUST), et
entrées-sorties vers les formats des chaînes existantes. Elle montre
qu'un même cœur peut servir le prototypage Python sur station, le code
HPC en C++ sur calculateur et la bibliothèque Rust directe, sans dupliquer
la logique.

## En France : formation, codes et cadre HPC

La démarche française est réelle, et elle prend trois formes. La première
est la formation. Le CNRS-IN2P3 a organisé en novembre 2024 la formation
en ligne « Numerical Computing with Rust on CPU » : trois demi-journées
consacrées au calcul numérique efficace en Rust sur CPU (fonctions
simples puis modèle de réaction-diffusion de Gray-Scott). Le programme
couvre SIMD, parallélisme au niveau instruction, multithreading,
interfaces en ligne de commande et entrées-sorties HDF5, avec le propos
explicite que les
développeurs scientifiques, lassés de l'ergonomie de C++, cherchent
l'ergonomie, la maintenabilité et la performance à la fois [12]. Cette
formation s'inscrit dans l'école d'été Gray-Scott du LAPP (IN2P3/CNRS) et
du HLRS, reconduite en 2025 sur place et en ligne, dont l'édition 2026
(hub principal au LAPP, EuroCC France) enseigne Rust aux côtés de
C++17/20, CUDA, Fortran, Python et Julia, et des outils de profilage
habituels du HPC [13].

La deuxième forme est le code de recherche. Philippe Helluy (IRMA,
Université de Strasbourg ; équipe Inria Macaron) a présenté en juin 2024,
à l'atelier GPU du programme NumPEx à Bordeaux. Il y a présenté un solveur
d'équation des ondes écrit en Rust (`tutorust`), un prototype MHD et un
wrapper OpenCL en Rust (`minicl`) appliqué à
l'équation des ondes sur GPU, avec pour conclusions pratiques un nombre
de bugs réduit, un parallélisme automatique rapide et robuste via Rayon,
et un environnement favorable ; le prototype MHD traite un cas « Kyoto »
de 6 millions de tétraèdres [14]. C'est aujourd'hui l'un des retours
d'expérience français publiés les plus complets sur Rust en calcul
scientifique, y compris sur GPU.

La troisième forme est le cadre. Le PEPR NumPEx (2023-2029, coordonné par
Inria avec le CEA, le CNRS, Télécom SudParis, l'Université Paris-Saclay et,
depuis 2025, IFPEN) prépare l'écosystème logiciel exascale français
(modèles de programmation, bibliothèques, productivité des développeurs,
portabilité de performance) [15]. Le CEA a réaffirmé en 2025 son
engagement dans la High Performance Software Foundation et le projet
Kokkos pour structurer un écosystème HPC ouvert et collaboratif [16]. Ces
programmes cadrent la question du langage pour les nouveaux outils ; ils
ne désignent pas Rust en particulier. Les équipes françaises (formation
IN2P3, codes de Strasbourg et mefikit) y font leurs démonstrations.
L'adoption progresse donc par des
résultats mesurables : des noyaux, des formations, des prototypes, puis
des bibliothèques partagées.

## RustConf 2026 et l'atelier Scientific Computing in Rust

RustConf 2026, à Montréal en septembre 2026, a montré l'état de
l'écosystème avec une densité de sessions directement pertinentes pour le
calcul scientifique. Manuel Drehwald (Université de Toronto), l'auteur de
`std::offload` et de `std::autodiff` dans le compilateur, y a présenté
« When Safe Code is Fast — Scientific Computing in Rust » [29]. Melih
Elibol (NVIDIA) y a présenté « Fearless Concurrency on the GPU », issu de
son travail sur cutile-rs [30]. Christian Legnitto (VectorWare,
mainteneur de rust-gpu et rust-cuda) y a présenté « Making GPUs Feel
Native in Rust » [31]. Marc-Antoine Manningham (Tracel) y a animé la
session CubeCL sur la programmation parallèle portable CPU/GPU [32]. Lisa
Crossman y a présenté « Good or Bad Vibes? Coding with AI in Rust » [33].
Ada Hieta y a présenté Onyxia, un runtime ONNX accéléré GPU qui génère du
WGSL [34]. Eric Karl y a restitué le profilage d'un pipeline d'imagerie
médicale Tokio/Rayon/GPU [35]. S'y ajoutent les sessions d'interopérabilité
C++/Python déjà citées [36][37][38] et la keynote d'adoption à grande
échelle d'Ubuntu [39]. En amont, l'atelier « Scientific Computing in Rust
2026 » (juillet 2026) a réuni une communauté dédiée : solveur éléments
finis 2D rapide en Rust (Commonwealth Fusion Systems), localisation
point-dans-cellule déterministe CPU et GPU (Jaali), stockage de tableaux
N-dimensionnels (Icechunk), comparaisons flottantes (crate `approx`)
[28].

# GPU avec Rust : trois voies

La programmation GPU depuis Rust prend aujourd'hui trois voies
désignées, qui se distinguent par le contrat entre le compilateur, le
langage de kernel et le pilote. La figure \ref{fig:rust-gpu} les résume :
l'hôte est en Rust stable dans les deux premières voies ; seule la
troisième confie l'offload au compilateur lui-même.

![Les trois voies du GPU en Rust : kernel externe stable depuis un hôte Rust, kernel Rust via DSL ou backend de compilation, et offload par `std::offload` sur le runtime LLVM Offload.](figs/rust_schema_gpu.png){#fig:rust-gpu}

## Voie 1 : hôte Rust, kernel dans un langage GPU établi

La voie la plus simple, et la plus établie, conserve un langage de kernel
spécialisé et écrit tout le reste en Rust stable. Avec `wgpu`, l'API
WebGPU est implémentée en Rust pur au-dessus de Vulkan, Metal, DirectX 12
et WebGPU navigateur ; les shaders sont écrits en WGSL et traduits par
Naga vers SPIR-V, MSL ou HLSL selon la plateforme [21]. Avec `cudarc`, les
bindings sûrs du pilote CUDA lancent des kernels PTX ou CUDA C++
existants. Avec OpenCL, les bindings Rust (comme `minicl` de Helluy [14]) lancent
des kernels OpenCL classiques. Un kernel de calcul élémentaire
s'écrit ainsi, avec un hôte entièrement en Rust :

```rust
// Hôte Rust (stable) : allocation, liaison du buffer, dispatch, relecture.
let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: None,
    source: wgpu::ShaderSource::Wgsl(include_str!("repeter.wgsl").into()),
});
let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
    label: None,
    layout: Some(&layout),
    module: &shader,
    entry_point: Some("main"),
    compilation_options: Default::default(),
    cache: None,
});
// queue.submit(&[encoder.finish()]); puis relecture du buffer (mapping).
```

```wgsl
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&data)) {
        data[i] = data[i] * 2.0;
    }
}
```

Cette voie est en production : `wgpu` est le cœur de l'intégration WebGPU
de Firefox, Servo et Deno [21], et à RustConf 2026, le runtime ONNX
d'Ada Hieta génère précisément des compute shaders WGSL depuis un graphe
ONNX compilé en Rust [34]. Elle est le choix par défaut quand les kernels
existent déjà en CUDA C++, OpenCL ou GLSL, ou quand la portabilité entre
fabricants de GPU prime sur l'unicité de langage.

## Voie 2 : hôte et kernel en Rust, par DSL ou backend de compilation

La deuxième voie écrit le kernel en Rust, au moyen d'un DSL embarqué ou
d'un backend du compilateur. Plusieurs projets la structurent.

CubeCL (Tracel, le projet derrière le framework d'apprentissage Burn)
définit un DSL embarqué par macro `#[cube]` : la fonction Rust est
réécrite en une représentation intermédiaire propre, spécialisée à la
compilation par `comptime` (valeurs calculées à la compilation) aux formes
réelles et autotunée au premier
lancement, puis abaissée vers CUDA, ROCm/HIP, Metal, SPIR-V/Vulkan, WGSL
ou un runtime CPU [22]. L'API publique est encore en alpha (ruptures
possibles entre versions mineures), mais le système est exploité en
production par Burn ; la
session CubeCL de RustConf 2026 a détaillé le backend JIT CPU et ses
choix de compilation LLVM [32]. Une branche de travail de mefikit a
exploré cette voie pour des statistiques, un gradient et un transfert
GPU exposés en Python ; elle n'est pas livrée dans la version actuelle et
en illustre les possibilités comme les exigences en ergonomie.

`cutile-rs` (NVIDIA, 2026) vise le modèle « tuile » de CUDA Tile : les
kernels s'écrivent en Rust stable (1.89 et ultérieur, sans toolchain
nightly ni LLVM propre), JIT-compilés vers CUDA Tile IR au premier
lancement. L'ownership de Rust y est étendu à travers la frontière
hôte/dispositif : la sortie mutable est partitionnée côté hôte en
morceaux disjoints, les entrées sont partagées en lecture seule, et les
compétitions de données sont rejetées par construction [23]. NVIDIA
rapporte un usage existant dans le moteur d'inférence Grout de
HuggingFace et dans mistral.rs [23]. C'est le travail présenté à RustConf
2026 par Melih Elibol, le créateur de cutile-rs : « Fearless Concurrency
on the GPU », fondé sur un DSL tuiles ciblant le dialecte MLIR Tile IR,
sans Rust `unsafe` [30].

À l'autre extrémité du contrôle, `cuda-oxide` (NVIDIA) est un backend de
`rustc` qui compile des fonctions Rust ordinaires, marquées `#[kernel]`,
de la forme intermédiaire MIR vers PTX via une représentation de type
MLIR (Pliron) puis LLVM : un même fichier source, un seul `cargo oxide
run`, et un GEMM écrit en Rust pur exécuté sur GPU Blackwell en
démonstration [23]. Le projet `rust-cuda` (organisation Rust-GPU,
redémarré en 2025 après trois ans de dormance) suit la même idée vers
NVVM IR, avec pour ambition de réutiliser des crates crates.io inchangées
sur le GPU. Le remplacement de `vek` par `glam` et le support d'`i128`
ont été livrés en 2025 [25]. `rust-gpu`, enfin, compile Rust vers SPIR-V
pour Vulkan, en nightly épinglée [25]. La session de Christian Legnitto à
RustConf 2026, « Making GPUs Feel Native in Rust », pose la question
suivante : faire du GPU une cible ordinaire du compilateur, où le code
Rust habituel (fils, SIMD) tourne sans bibliothèque spéciale. Il en
présente un prototype [31].

## Voie 3 : `std::offload` et LLVM Offload, le déportement par le compilateur

La troisième voie est la plus radicale : l'utilisateur écrit du code de
style CPU, et le compilateur décide du déportement. C'est l'objet de
`std::offload`, module expérimental en nightly du compilateur Rust
(dossier `#131513`), porté par Manuel Drehwald dans le cadre des Rust
Project Goals [24]. Deux macros structurent l'usage :
`#[offload_kernel]` déclare la fonction à déporter, `offload!` lance le
kernel avec ses dimensions de groupes de travail et ses arguments. La
compilation se fait en trois passes : compilation hôte produisant un
manifeste des
instanciations de kernels requises, compilation dispositif (NVPTX, AMDGPU,
à terme Intel) prenant ces instanciations comme racines de monomorphisation,
puis compilation hôte finale qui branche le lancement sur le runtime
d'offload. L'information d'aliasing portée par les types est l'atout de
Rust ici : un argument `&[f32]` est transféré vers le dispositif
sans recopie retour, un `&mut` dans les deux sens ; le compilateur
connaît les directions de transfert sans annotation supplémentaire.

Le runtime sous-jacent est LLVM Offload, l'infrastructure née du runtime
d'offload d'OpenMP de Clang/LLVM (`libomptarget`), que LLVM 22 permet
d'appeler directement sans la couche OpenMP, via `liboffload` [24].
L'infrastructure est donc celle, éprouvée en C++ et
Fortran, de l'offload OpenMP, portée dans `rustc` ; `std::offload` se
combine en outre avec `std::autodiff`, autre module expérimental du même
auteur, parce que différenciation automatique et déportement bénéficient
tous deux de l'information d'aliasing. Côté hôte, le support est abouti.
Côté dispositif, il se termine. Le projet de finition 2025H2-2026 ne
demande pas encore la stabilisation, qui exigera des utilisateurs nightly
et des retours [24]. C'est le propos de la session de Drehwald à RustConf
2026 [29] : les types de Rust donnent au compilateur assez d'information
pour participer au calcul, et pas seulement le vérifier. Les limites
sont explicites : types pris en charge
par le mapping dispositif, `dyn Trait` non supporté [24].

| Critère | Voie 1 : kernel externe | Voie 2 : kernel Rust (DSL/backend) | Voie 3 : `std::offload` |
|---|---|---|---|
| Langage du kernel | WGSL, SPIR-V, PTX, OpenCL | Rust restreint (CubeCL, cutile) ou Rust complet (cuda-oxide, rust-cuda) | Rust ordinaire |
| Chaîne de production | Rust stable | Rust stable (CubeCL, cutile) ; nightly épinglée (cuda-oxide, rust-gpu) | nightly |
| Portabilité GPU | Vulkan, Metal, DX12, WebGPU, CUDA | multi-fabricants (CubeCL) ou NVIDIA (cutile, cuda-oxide) | NVIDIA, AMD, Intel via LLVM Offload |
| Contrôle des threads | dans le langage de kernel | implicite (tuiles) ou explicite (SIMT) | implicite, par le compilateur |
| Maturité | production (Firefox, Servo, Deno) | Burn en production ; cutile-rs utilisé par Grout et mistral.rs, API encore précoce | finition en cours, stabilisation non demandée |

## Portabilité : Kokkos, SYCL, OpenMP et les briques Rust

Les couches de portabilité historiques du HPC, OpenMP, SYCL et Kokkos,
restent des références : Kokkos fournit des espaces d'exécution et de
mémoire, et des motifs parallèles portables sur CPU et GPU, avec un long
historique sur calculateurs et une gouvernance HPSF [16]. Pour un code C++
existant, les adopter est souvent la voie la plus directe. Côté Rust, les
recoupements sont réels et les briques progressent : Rayon pour le CPU,
`rsmpi` pour le distribué, `wgpu`, CubeCL, `cutile-rs`, `cuda-oxide` et
`std::offload` pour le GPU. CubeCL vise comme Kokkos la performance
portable multi-backend, avec spécialisation à la compilation et autotuning ;
il est utilisé en production par Burn ainsi que dans Grout et mistral.rs
[22][23][30]. `cutile-rs` et `cuda-oxide` ouvrent la voie NVIDIA [23], et
`std::offload` celle d'un déportement par le compilateur [24]. Les périmètres
et la maturité diffèrent : Kokkos est une bibliothèque HPC complète,
éprouvée à grande échelle, tandis que CubeCL est un langage de noyaux et un
runtime JIT encore en alpha, davantage centré sur les noyaux de calcul que
sur toute une application HPC, et que `cutile-rs`, `cuda-oxide` et
`std::offload` sont plus jeunes. Les deux écosystèmes coexistent, et
l'écosystème Rust GPU progresse rapidement.

# Intelligence artificielle et développement en Rust

## Le compilateur, premier filtre des propositions automatiques

Le développement assisté par modèle de langage change la nature du
travail : la proposition coûte peu, la vérification devient le goulot.
Rust est l'un des langages où cette vérification est la plus favorable,
pour trois raisons mesurées dans la littérature. Premièrement, le
compilateur statue en quelques secondes, avec des diagnostics structurés
et localisés : emprunt invalide, borne de trait manquante, type
d'indice confondu avec un type de valeur, accès concurrent à une donnée
mutée. Deuxièmement, ces erreurs sont précisément celles que produisent
les brouillons automatiques (y compris les crates hallucinées) et le
diagnostic est directement réutilisable par le modèle pour sa proposition
suivante. Troisièmement, `clippy`, érigé en erreur dans l'intégration
continue, signale les motifs suspects avant l'exécution, et la suite de
tests associée statue sur le comportement (figure \ref{fig:rust-ia}).

La littérature quantifie cette boucle. RustAssistant (ICSE 2025) itère
entre un grand modèle de langage et le compilateur pour réparer des
erreurs de compilation réelles issues de dépôts ouverts : sa précision
maximale atteint environ 74 pour cent sur ces erreurs, avec un jeu de
données publié pour la recherche [26]. Oxidizer, qui traduit des projets
Go entiers vers Rust (jusqu'à 9 700 lignes et 780 fonctions), obtient un
code qui compile presque toujours, avec en moyenne 73 pour cent des
fonctions validées en équivalence entrée-sortie par rapport au projet
source [27]. Le compilateur y a filtré l'essentiel des propositions
incohérentes avant tout test. Le mécanisme est général : COCOGEN montre,
sur la génération de code dépendant du contexte d'un projet, que le
retour du compilateur améliore les modèles de plus de 80 pour cent en
taux relatifs par rapport aux générations sans retour [41].

![Boucle de développement assisté en Rust : la conception humaine fixe les invariants, la proposition automatique est statuée par le compilateur et `clippy`, puis par les tests et le recoupement numérique ; les diagnostics reviennent au modèle.](figs/rust_schema_boucle_ia.png){#fig:rust-ia}

RustConf 2026 a consacré une session à ce retour d'expérience :
« Good or Bad Vibes? Coding with AI in Rust », de Lisa Crossman,
développeuse bioinformatique et mainteneuse de crate ouverte [33]. Ses
constats rejoignent la littérature et les bornent proprement : le
compilateur attrape les erreurs d'emprunt, les bornes de traits manquantes
et les crates inventées, et ses messages numérotés et contextuels
permettent à l'agent de se corriger ; mais un programme peut compiler,
passer `clippy` et les tests, et rester mauvais. Dans son retour
d'expérience, un parseur bioinformatique écrit avec un agent est passé au
travers des trois filtres, puis une conversation avec un développeur
expérimenté a révélé un problème d'efficacité de conception. Sa correction
a porté son gain propre mesuré de 7 à 9,7 face à Biopython. Une boucle
agentique peut aussi tourner des centaines d'itérations sur la
même erreur sans garde-fou : les arrêts durs et la revue des
spécifications et des diffs restent indispensables [33]. Le compilateur
garantit la cohérence du code. La justesse des résultats reste l'affaire
des tests.

## Traduire du C vers Rust avec des agents

Le programme TRACTOR de la DARPA (« Translating All C to Rust », lancé en
2024) finance six équipes qui traduisent du C ancien vers Rust en combinant
analyse de programmes et modèles de langage [50]. Le MIT Lincoln Laboratory
évalue leurs résultats de façon indépendante, avec des batteries
d'environ 150 programmes publiées tous les six mois et deux projets plus
réels, une bibliothèque de bruit de Perlin et la bibliothèque
cryptographique SPHINCS [51]. Quatre grandeurs sont mesurées : les tests
réussis, le nombre d'opérations `unsafe` restantes, le temps d'exécution
par rapport au C d'origine, et la qualité idiomatique du Rust produit. Sur
la première batterie, la meilleure équipe réussit 98,7 pour cent des
tests, la moyenne des échecs est de 17,8 pour cent, la meilleure équipe
pour la sûreté laisse 1,56 opération `unsafe` par test, et la plus rapide
n'ajoute que 4 pour cent de temps médian [51]. Deux enseignements reviennent.
Les approches par analyse statique produisent du code plus fidèle, mais
souvent plus proche du C d'origine ; les approches par modèles de langage
produisent du Rust plus naturel, mais moins fiable fonctionnellement. Les
pipelines hybrides combinent donc les deux. Aucun test de la batterie
n'a échoué chez les six équipes à la fois, signe qu'une chaîne combinant
plusieurs stratégies couvre plus de cas qu'une seule. Le rapport conclut
que la traduction automatique est déjà faisable sur une partie non
triviale des programmes C, mais que l'équivalence au-delà des tests, le
comportement indéfini du C et les grandes bases restent les difficultés
principales [51]. TRACTOR impose aussi que les modèles de langage soient
interchangeables dans les chaînes de traduction, pour ne pas lier un outil
de longue vie à un fournisseur ou à une version précise de modèle.

Microsoft applique la même démarche en production, sur Windows et Azure.
Entre janvier 2025 et février 2026, ses agents sont passés de code Rust qui
ne compile pas à la modernisation de grandes bases C et C++ avec une
automatisation significative [52]. Leur méthode n'est pas la traduction
ligne à ligne : ils migrent fonctionnalité par fonctionnalité, comparent
les sorties de l'ancien et du nouveau code sur les mêmes entrées, gardent
des tests que l'agent ne voit pas pour éviter qu'il ne s'y adapte, puis
extraient des spécifications formelles vérifiées avec Verus. La leçon est
directe pour nous : ce qui rend une traduction crédible, ce n'est pas la
vitesse de génération, ce sont les tests conservés, les comparaisons avant
et après, et les preuves là où elles existent. Pour un code de simulation,
le bénéfice est un code traduit qui produit les mêmes résultats, plus
facile à relire et à faire évoluer, avec moins d'erreurs d'accès à la
mémoire qui faussent un calcul
sans message d'erreur. Le contexte qui pousse ces programmes est aussi
défensif : lors de l'AI Cyber Challenge de la DARPA (2025), des systèmes
autonomes ont trouvé 86 pour cent des failles plantées sur 54 millions de
lignes de code et en ont corrigé 68 pour cent [53].

## Un corpus uniforme et une verbosité qui force l'explicite

Deux propriétés structurelles renforcent la boucle. La première est
l'uniformité du corpus public : disposition Cargo unique, formatage
`rustfmt` appliqué partout, `clippy` dans les intégrations continues,
documentation générée : les modèles voient un code Rust plus homogène
que celui des écosystèmes sans discipline d'outillage, et reproduisent
des motifs idiomatiques, y compris les idiomes de gestion d'erreur. La
seconde est la verbosité même de Rust : ce qu'un brouillon automatique
laisse volontiers implicite (qui possède la donnée, quelle durée de vie
a la référence, quel cas d'erreur est retourné, quel partage entre fils
est permis) doit être écrit explicitement, et le compilateur le renvoie
aussitôt s'il manque ou se contredit. L'assistance automatisée excelle
alors à produire des variantes d'algorithmes connus, les tests qui les
entourent, les refactorisations suggérées par la compilation ; elle reste
faible à inventer les invariants d'une opération nouvelle (conditions
sous lesquelles une intersection est exacte, un recouvrement conforme,
une reconstruction stable au bord) et à arbitrer les compromis
d'interface. Ces décisions demeurent humaines, et le langage les rend
visibles plutôt que latentes.

## Exemple mefikit : un projet mixte, cœur manuel et fonctionnalités assistées

Mefikit illustre ce régime de développement à l'échelle d'une bibliothèque
réelle. Son cœur (modèle de données par blocs, géométrie, transferts)
a été développé entièrement à la main, avec des invariants posés par la
conception avant tout code. Les fonctionnalités récentes y sont
développées avec une part croissante d'assistance automatisée : la
tétraédrisation des cellules (simplexisation des wedges et des hexaèdres
en tétraèdres), dont les conditions de validité (diagonales cohérentes
entre cellules voisines partageant une face) ont été arrêtées par la
conception, puis implémentées et testées par propositions successives
statuées par `rustc`, `clippy` et la suite de tests. Le projet porte deux
exigences simultanées qui bornent le travail automatisé : une utilisation
simple en Python, où l'utilisateur écrit des régions et des grandeurs
physiques plutôt que des indices, et une intégration HPC dans les codes de
simulation comme TRUST, par l'interface C++ mince empaquetée Spack, sans
interpréteur embarqué. La boucle qui en résulte est celle de la
figure \ref{fig:rust-ia} : le compilateur garantit la cohérence
structurelle des propositions, `clippy` leurs motifs, les tests Python et
Rust leur comportement, et le recoupement avec les résultats d'outils de
référence sur géométries identiques et avec les solutions analytiques la
justesse des valeurs calculées. Le gain constaté tient au coût de mise en
œuvre vérifiée d'un
algorithme déjà borné, qui baisse sensiblement : chaque proposition est
statuée en secondes et l'erreur renvoyée est exploitable par le modèle
lui-même.

# Conclusion et perspectives

## Acquis présents

Plusieurs points souvent présentés comme des perspectives sont des
acquis mesurés. En séquentiel, Rust est au niveau de C, Fortran et C++ sur
les noyaux des suites publiques : l'EPCC [1], NPB-Rust [2], l'étude
N-corps [3] et HPCCG [9] convergent, avec des écarts par noyau de l'ordre
de quelques pour cent et des explications identifiées lorsqu'ils
s'écartent. Le parallélisme en mémoire partagée est utilisable et sûr par
construction (fils scopés et Rayon), avec un scaling mesuré qui suit les
cœurs physiques sur le calcul borné par les opérations
(figure \ref{fig:rust-rayon}). En mémoire distribuée existent déjà
`rsmpi` [17], un runtime PGAS en Rust sûr [6] et la preuve qu'un
module d'Open MPI peut être écrit en Rust à quelques pour cent près [7].
Une voie GPU stable est en production (WGSL via `wgpu` [21], kernels
CUDA existants depuis un hôte Rust). Une deuxième voie
atteint la production par Burn/CubeCL [22] et par cutile-rs [23] ; la
troisième voie, `std::offload` sur LLVM Offload, est en finition dans le
compilateur [24]. La communauté scientifique s'est structurée (atelier
dédié en 2026 [28], sessions au programme principal de RustConf 2026
[29][30][31][33]) et la France dispose de formations [12][13], de codes de recherche
publiés [14] et de bibliothèques partagées en développement, dont mefikit.

## Perspectives

Les perspectives portent sur la maturation des briques restantes plutôt que
sur les acquis. La première est un chantier identifié par les évaluations
HPC [11][17][49] : l'algèbre creuse distribuée et les fonctionnalités MPI
avancées (communications unilatérales, entrées-sorties parallèles). La
deuxième est la stabilisation de
`std::offload` et de `std::autodiff`, et la convergence des projets GPU
en Rust compilé (rust-gpu, rust-cuda, cuda-oxide, plus la vision d'un GPU
cible ordinaire du compilateur présentée à RustConf 2026 [29][31]), avec
en parallèle la stabilisation des API CubeCL et cutile-rs [22][23]. La
troisième est l'intégration continue dans les codes existants : Rust aux
coutures (Python pour le pré-traitement, C++ mince pour les solveurs
historiques, bindings BLAS/LAPACK/MPI pour l'infrastructure) ou par
réécriture complète lorsque les tests et la vérification la rendent sûre,
à l'image de l'intégration de mefikit dans TRUST. La
quatrième, enfin, est la poursuite du développement assisté dans le
régime décrit : conception humaine des invariants, propositions
statuées par le compilateur, recoupement numérique systématique. À ces
conditions (périmètre par périmètre, équivalence mesurée), Rust peut
servir durablement les outils de calcul scientifique. Sa performance est
celle de C et Fortran. Ses défauts de
mémoire et de concurrence se paient à la compilation plutôt qu'en
production. Son outillage se paie une fois plutôt qu'à chaque plateforme.

# Références

[1] Moran, L. et Bull, J. M. (EPCC, University of Edinburgh). *Emerging
Technologies: Rust in HPC*. Rapport technique, février 2023.
DOI : 10.5281/zenodo.7620406.

[2] Martins, E. M., Faé, L. G., Hoffmann, R. B., Bianchessi, L. S. et
Griebler, D. *NPB-Rust: NAS Parallel Benchmarks in Rust*. arXiv:2502.15536,
février 2025.

[3] Costanzo, M., Rucci, E., Naiouf, M. et De Giusti, A. *Performance vs
Programming Effort between Rust and C on Multicore Architectures: Case
Study in N-Body*. CLEI 2021 ; arXiv:2107.11912.

[4] Google. *Secure by Design: Google's Perspective on Memory Safety*.
Note technique, mars 2024 ; et Google Security Blog, *Rust in Android:
move fast and fix things*, 2025.

[5] Cybersecurity and Infrastructure Security Agency (CISA) et National
Security Agency (NSA). *The Case for Memory Safe Roadmaps*, décembre 2023 ;
The White House, *Back to the Building Blocks: A Path Toward Secure and
Measurable Software*, février 2024.

[6] Friese, R. D., Gioiosa, R., Cottam, J., Mutlu, E., Roek, G.,
Thomadakis, P. et Raugas, M. *Lamellar: A Rust-based Asynchronous Tasking
and PGAS Runtime for High Performance Computing*. SC-W 2024, pp. 1236-1251.
DOI : 10.1109/SCW63240.2024.00165.

[7] Tronge, J. et Pritchard, H. *Embedding Rust within Open MPI*. SC-W 2023.
DOI : 10.1145/3624062.3624112.

[8] Bitar, M. *Rust and Julia for Scientific Computing*. Computing in
Science \& Engineering, vol. 26, 2024, pp. 72-76.
DOI : 10.1109/MCSE.2024.3369988.

[9] Goodman, E. *Assessing the suitability of Rust for performant and
productive implementations of HPC codebases* (HPCCG, suite Mantevo).
Mémoire, University of Warwick, 2024. Dépôt et dissertation publics.

[10] *Evaluation of the Parallel Features of Rust for Space Systems*
(bibliothèque GPU4S / OBPMark, Agence spatiale européenne). PARMA-DITAM
2025, OASIcs. DOI : 10.4230/OASIcs.PARMA-DITAM.2025.5.

[11] Rousselle, S. *Evaluation of the Development Effort and Scalability
Performance of Graph Algorithms in Rust*. Rapport de projet, University
of Basel, juillet 2025.

[12] CNRS-IN2P3. *Numerical Computing with Rust on CPU*. Formation en
ligne, 25-27 novembre 2024. Indico, événement 34442.

[13] LAPP-IN2P3/CNRS et HLRS. *Gray-Scott HPC Summer School* (éditions
2025 et 2026, EuroCC France) : Rust parmi les langages enseignés
(C++17/20, CUDA, Fortran, Python, Julia).

[14] Helluy, P. (IRMA, Université de Strasbourg ; Inria Macaron).
*Rust, OpenCL, GPU*. Atelier GPU NumPEx, Bordeaux, juin 2024.
Projet `tutorust` (équation des ondes), prototype MHD, et `minicl`
(wrapper OpenCL).

[15] PEPR NumPEx. *Exa-SofT: HPC software and tools* (2023-2029, coordonné
par Inria ; CEA, CNRS, Télécom SudParis, Université Paris-Saclay, IFPEN).
Page de programme, numpex.org.

[16] CEA. *La High Performance Software Foundation fête ses un an : le CEA
réaffirme son engagement pour un écosystème logiciel HPC open source et
collaboratif*. Actualité, 6 juin 2025 (gouvernance HPSF, projet Kokkos).

[17] Projet rsmpi. *MPI bindings for Rust* (crate `mpi`, MPI 3.1 ;
OpenMPI, MPICH, MS-MPI). Documentation et dépôt publics.

[18] Projet faer. *faer: linear algebra library for Rust* (dense et
creuse, pur Rust). Documentation docs.rs, crate `faer`.

[19] Projets rust-ndarray. *ndarray* et *ndarray-linalg* (LAPACK via
OpenBLAS, netlib ou Intel MKL). Documentation docs.rs.

[20] Polars. *Extremely fast Query Engine for DataFrames, written in
Rust*. Dépôt et documentation publics.

[21] Projet wgpu (gfx-rs). *wgpu: cross-platform, safe, pure-Rust
graphics API* (Vulkan, Metal, DirectX 12, WebGPU ; WGSL via Naga).
Documentation docs.rs.

[22] Tracel AI. *CubeCL: Multi-platform high-performance compute language
extension for Rust* ; Burn, *End of the Year Review*, décembre 2025
(CubeCL en production dans Burn : CUDA, ROCm, Metal, Vulkan, WebGPU, CPU).

[23] NVIDIA Technical Blog. *Introducing CUDA Rust: Two Tracks for Writing
GPU Kernels* (cuda-oxide, backend `rustc` vers PTX ; cutile-rs, modèle
Tile en Rust stable), septembre 2026 ; dépôts NVlabs/cuda-oxide et
NVlabs/cutile-rs.

[24] Drehwald, M. et al. *Finish the std::offload module*. Rust Project
Goals 2025H2 ; *GPU offload internals*, Rust Compiler Development Guide ;
dossier rust-lang/rust#131513 ; migration LLVM Offload, rust-lang/rust
#151761 (2026).

[25] Rust-GPU. *Rebooting the Rust CUDA project* ; *Rust CUDA May /
August 2025 project update* ; *Rust running on every GPU*. Blog
rust-gpu.github.io, 2025.

[26] *RustAssistant: Using LLMs to Fix Compilation Errors in Rust Code*.
ICSE 2025, pp. 3097-3109. DOI : 10.1109/ICSE55347.2025.00022.

[27] *Scalable, Validated Code Translation of Entire Projects using Large
Language Models* (Oxidizer). Proceedings of the ACM on Programming
Languages, 2025. DOI : 10.1145/3729315.

[28] *Scientific Computing in Rust 2026*. Atelier, 8-10 juillet 2026
(programme : solveur FEM 2D, Jaali point-in-cell CPU/GPU, Icechunk,
`approx`). scientificcomputing.rs/2026.

[29] Drehwald, M. (University of Toronto). *When Safe Code is Fast —
Scientific Computing in Rust*. RustConf 2026, Montréal, septembre 2026.

[30] Elibol, M. (NVIDIA). *Fearless Concurrency on the GPU*. RustConf
2026 ; et *Fearless Concurrency on the GPU*, arXiv:2606.15991.

[31] Legnitto, C. (VectorWare). *Making GPUs Feel Native in Rust*.
RustConf 2026 ; compte rendu LWN, *Native support for Rust on the GPU*,
29 septembre 2026.

[32] Manningham, M.-A. (Tracel AI). *Using Rust for Portable Parallel
Programming on CPU and GPU* (session CubeCL). RustConf 2026.

[33] Crossman, L. *Good or Bad Vibes? Coding with AI in Rust*. RustConf
2026, Montréal, septembre 2026.

[34] Hieta, A. *Rust for ML Infrastructure: A Case Study in Building an
ONNX Runtime* (Onyxia, génération de shaders WGSL). RustConf 2026.

[35] Karl, E. *Tokio, Rayon, and the GPU: Profiling a Radiology AI
Pipeline in Rust*. RustConf 2026.

[36] Chakarwarti, D. (Google). *From C++ APIs to Idiomatic Rust: Wrapper
Design Patterns*. RustConf 2026.

[37] Sankel, D. (Adobe). *Zngur: Simplified Rust/C++ Integration*.
RustConf 2026.

[38] Šedovič, T. *Project Update: Bringing Rust into Python*. RustConf
2026.

[39] Seager, J. (Canonical). Keynote *Rust Adoption at Scale With Ubuntu*.
RustConf 2026 ; adoption Rust dans Ubuntu 25.10 et 26.04 LTS.

[40] NERSC / Lawrence Berkeley National Laboratory. *Rust documentation
for HPC users*. docs.nersc.gov, 2025.

[41] *Iterative Refinement of Project-Level Code Context for Precise Code
Generation with Compiler Feedback* (COCOGEN). Findings of ACL 2024.

[42] Rust Foundation. *RustConf 2026* (dixième édition, Montréal,
8-11 septembre 2026). rustconf.com et programme sur rustconf2026.sched.com.

[43] Kruckenberg, J. *Migrating RediSearch from C to Rust: Challenges and
Techniques*. RustConf 2026.

[44] Palmieri, L. (Mainmatter). *C-to-Rust, Beyond the Basics*. Atelier,
RustConf 2026.

[45] Guloien, E. *Crates in Firefox Over FFI*. RustConf 2026.

[46] *C++ to Rust Translations Meetup*. RustConf 2026 (coordination des
traductions C++ vers Rust dans l'open source).

[47] Payne, A. (Microsoft Azure). *Automating C++ to Rust Equivalence
Proofs with SAW and Z3*. RustConf 2026.

[48] McCormack, I. *BorrowSanitizer: Securing Rust Across Foreign Function
Boundaries*. RustConf 2026.

[49] PETSc Development Team. *PETSc Roadmap* (documentation, release
3.26 : « Enhanced language bindings » dont « Rust bindings »).
petsc.org/release/community/roadmap ; dépôt petsc/petsc-rs, GitLab
(interface Rust expérimentale, créé en 2021).

[50] DARPA. *TRACTOR: Translating All C to Rust*. Page programme,
darpa.mil/program/translating-all-c-to-rust ; et *Eliminating Memory
Safety Vulnerabilities Once and For All*, 31 juillet 2024.

[51] Okhravi, H., Luther, N., McQuoid, I., Ogden, B., Mak, H., Strega, N.
et Burow, N. (MIT Lincoln Laboratory). *First Test \& Evaluation Report
for TRACTOR C to Rust Translators*, 13 octobre 2026.

[52] Rajamani, S. et Bozarth, T. (Microsoft). *Cheap code, precious trust:
Code modernization at scale*. Microsoft Command Line, 26 octobre 2026.

[53] DARPA. *AI Cyber Challenge marks pivotal inflection point for cyber
defense*, 8 août 2025 (86 pour cent des vulnérabilités synthétiques
trouvées, 68 pour cent corrigées, 18 vulnérabilités réelles découvertes).

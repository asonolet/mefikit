---
documentclass: docISAS
classoption:
  - lesim
  - nt
---

# Contexte : la place de mefikit dans les chaînes de simulation

Mefikit est une bibliothèque récente, écrite en Rust et utilisable depuis
Python comme depuis C++, destinée à construire, transformer et analyser les
maillages non structurés et les champs qui leur sont associés. Elle vise le
rôle aujourd'hui tenu, dans de nombreuses chaînes de simulation, par
MEDCoupling : lire et écrire des maillages, en modifier la topologie,
calculer des grandeurs géométriques, sélectionner des régions, puis transférer
des champs entre discrétisations différentes. La présente note décrit ce
positionnement, les choix de conception qui distinguent mefikit de l'outil de
référence, les gains mesurés, et la trajectoire envisagée pour une adoption
progressive.

La thèse défendue ici tient en trois points. Premièrement, la manipulation des
maillages et des champs est une fonction transverse aux codes de simulation,
et elle mérite une bibliothèque dédiée, plutôt que des réimplémentations
propres à chaque application. Deuxièmement, les choix structurants de mefikit
tiennent à la représentation par blocs, aux expressions symboliques et aux
sélections composables, ainsi qu'aux opérateurs de transfert préparés une
fois puis appliqués à volonté. Ils répondent à des besoins récurrents et
mesurables. Troisièmement, Rust apporte, au-delà de la vitesse d'exécution,
une discipline de compilation et un écosystème de diffusion (Cargo, Maturin)
qui réduisent durablement le coût de maintenance du projet, y compris lorsque
le projet est développé par IA avec des modèles de langage. Chacun de ces points
est étayé, dans la suite, par des exemples et par des mesures effectuées sur
des géométries identiques des deux côtés.

## Les trois étapes d'une chaîne, leurs acteurs et leurs objets

Une simulation numérique se déploie en trois étapes, et le maillage intervient
à chacune d'elles sous des formes différentes. La première est la préparation
du maillage : il faut produire ou recevoir une discrétisation du domaine,
lui adjoindre des frontières et des groupes pour les conditions aux limites
et les matériaux, réparer ses interfaces lorsque des blocs ont été maillés
indépendamment, le découper en domaines ou en extraire des régions. La
deuxième est la simulation elle-même, et plus précisément le couplage entre
codes ou entre discrétisations : un champ calculé sur un maillage volumique
doit rejoindre une surface d'interface, un maillage de neutronique ou une
partition parallèle, avec des propriétés précises selon la grandeur
transportée : une température se moyenne, une masse se conserve. La
troisième est le post-traitement : extraire des régions pertinentes, calculer
des intégrales, des moyennes ou des extrema sur des critères géométriques ou
physiques, préparer des sous-maillages pour la visualisation ou pour un calcul
ultérieur, et suivre l'évolution temporelle des champs.

Chaque étape mobilise des outils spécialisés. Les générateurs de maillage
externes produisent les discrétisations, les solveurs portent la physique
discrétisée, et les environnements de pré-traitement et de post-traitement,
SALOME en tête, assemblent les modèles et lisent les résultats. Les échanges
entre ces outils passent par des formats établis : MED pour l'écosystème
historique, VTK et ses variantes pour l'interopérabilité scientifique, CGNS
pour l'aéronautique, HDF5 en substrat. La figure \ref{fig:chaine} situe
mefikit dans cette chaîne : une même bibliothèque sert les trois étapes, sans
remplacer aucun de ces outils.

![Chaîne de simulation en trois étapes, et le rôle de mefikit à chacune d'elles.](figs/schema_chaine.png){#fig:chaine}

Les objets qui circulent dans cette chaîne ne se réduisent pas au maillage
tétraédrique ou hexaédrique d'un solveur pris isolément. On y rencontre des
grilles structurées, des maillages polyédriques issus de volumes finis centrés
aux cellules ou de diagrammes de Voronoï, des éléments quadratiques là où les
frontières sont courbes, et des modèles mixtes où coïncident volumes, surfaces
de couplage et lignes de sonde. Les champs associés sont intensifs
(température, densité) ou extensifs (masse, énergie), portés par les cellules
ou par les nœuds, scalaires ou multi-composantes. S'y ajoutent les groupes qui
désignent frontières et matériaux, et le découpage parallèle des domaines.
La figure \ref{fig:familles} rappelle les familles d'éléments ainsi
rencontrées, des arêtes aux polyèdres en passant par les éléments quadratiques.

![Familles d'éléments rencontrées dans les chaînes de simulation : éléments de dimension un à trois, polygones et polyèdres à connectivité variable, et quadrilatère quadratique à bord courbe.](figs/familles_elements.png){#fig:familles}

Ces trois étapes partagent les mêmes objets de travail : nœuds,
connectivités, entités de dimensions différentes et tableaux de valeurs
attachés à ces entités. Elles partagent aussi des besoins communs aux
disciplines du département. Elles diffèrent par l'opération dominante :
modifier en amont, transporter pendant le calcul, interroger en aval. Une
bibliothèque transversale doit donc
traiter ensemble la topologie, la géométrie et les valeurs, et non seulement
convertir des fichiers d'un format à un autre. L'enjeu est aussi organisationnel :
lorsque chaque code réimplémente ses utilitaires de maillage, les efforts se
dispersent, les comportements divergent aux interfaces et les corrections
géométriques se répètent ; une bibliothèque commune, testée une fois, déplace
ces efforts vers un lieu unique et rend les comportements comparables d'une
application à l'autre.

## MEDCoupling, référence établie, et les limites qui motivent mefikit

MEDCoupling est la bibliothèque de référence de l'écosystème SALOME. Le format
`.med` ne vient pas d'elle : il est défini par MEDfichier, une bibliothèque
en C. Mature, très largement diffusée et éprouvée dans des contextes
industriels, elle couvre la lecture et l'écriture de maillages et de champs,
les opérations topologiques et géométriques usuelles, et le transfert
conservatif de champs entre maillages. Sa présence historique dans les chaînes
de calcul du département en fait une dépendance structurante : beaucoup
d'outils supposent qu'elle est disponible, et ses fichiers `.med` sont
un langage d'échange commun (dont les évolutions ne se font pas sans poser
problème). Mefikit lit et écrit les mêmes fichiers et peut convertir ses
maillages vers MEDCoupling en mémoire. Il ajoute à côté une implémentation dont
on maîtrise entièrement le code. Le remplacement progressif d'un tel outil se
justifie par des besoins précis : les langages, les outillages et les pratiques
ont changé en vingt ans, certains algorithmes présentent des faiblesses
structurelles et certaines méthodes aux performances limitantes demandaient à
être challengée.

Trois limites ont motivé le projet. La première est la performance sur les
maillages réels, en particulier les maillages polyédriques issus de générateurs
modernes ou de discrétisations en volumes finis : la préparation d'un transfert
conservatif entre deux tels maillages y est nettement plus lente que les autres
opérations, alors même qu'elle conditionne les couplages répétés. Rust a ici
un avantage structurel : l'absence de compétition de données entre threads est
garantie à la compilation, ce qui rend la parallélisation des parcours lourds
sûre par construction. La remise à plat de MEDCoupling a permis aussi de
développer un nouvel algorithme de couplage conservatif, plus adapté au cas
polyédriques.

La deuxième limite est l'ergonomie. MEDCoupling a
accumulé ses fonctionnalités au fil de l'eau, souvent pour un besoin
particulier : la couverture n'est pas uniforme selon les concepts et les cas,
et quelques algorithmes géométriques ne donnent pas des résultats robustes.
Son API C++ est très large, seulement documentée par la Doxygen, mal
adaptée aux utilisateurs Python : découvrabilité
faible, code verbeux. Mefikit part de la philosophie inverse : l'utilisateur
manipule des objets de haut niveau, comme des expressions composables, pas des tableaux d'indices, et la
bibliothèque interprète ces expressions en code natif, en parallélisant les
filtres sélectifs quand c'est utile. Les tableaux d'indices restent accessibles
si besoin, mais ce n'est pas le mode par défaut.

La troisième limite est la facilité d'évolution et de diffusion. Les progrès
substantiels accomplis dans les dernières années en
génie logiciel : les registres de paquets centralisés, l'intégration continue,
l'analyse statique systématique et les constructions reproductibles
bénéficient directement à un projet écrit en Rust, alors qu'ils sont plus
coûteux à mobiliser dans un environnement historiquement fondé sur C++ et des
procédures de construction maison propres à chaque plateforme. Ajouter une opération
nouvelle, la tester et la livrer sur de nombreuses machines doit coûter peu,
faute de quoi une bibliothèque vieillit avec ses utilisateurs.

La version 0.8, désormais publiée, ajoute notamment les champs aux nœuds et
porte mefikit à un niveau de maturité comparable à celui de MEDCoupling sur le
socle commun : lecture et écriture MED, topologie, géométrie et transferts
conservatifs. Sur plusieurs algorithmes, mefikit est même devant en terme de
fonctionnalité, comme concernant l'empreinte quadratique ou les opérations
booléennes de maillages bidimensionnels. Le travail restant porte surtout sur
la meilleure prise en charge des formats VTK et CGNS, sur l'intégration au C++
et dans un contexte HPC.

## Positionnement : une bibliothèque entre les outils, pas à leur place

Mefikit s'adresse aux trois étapes de la chaîne : la préparation des maillages
(construction, topologie, géométrie), le couplage (transferts de champs entre
discrétisations, y compris en calcul distribué) et le post-traitement
(sélections, réductions, extractions, gestion de séries temporelles). Cette transversalité
en borne aussi le périmètre. Aucun solveur n'y est intégré : les codes de
calcul conservent la responsabilité de la physique discrétisée, des schémas numériques
et de l'orchestration des couplages. Ce n'est pas non plus un générateur de maillages tetraèdriques :
il peut générer des maillages réguliers (hexas) par blocs, ou il reçoit les fichiers des générateurs externes (smesh).
Mefikit ne choisit pas de format fédérateur et ne remplace pas les outils de
visualisation : il lit et écrit plusieurs formats établis et propose des
conversions en mémoire. Chaque chaîne conserve ainsi ses générateurs, ses
solveurs et ses outils de visualisation, et utilise la bibliothèque comme un
point de passage.

Le périmètre fonctionnel couvre la construction, la topologie, la géométrie,
les champs et leurs expressions, les sélections et les groupes, les transferts
et les gradients, ainsi que les entrées-sorties MED, VTK, VTKHDF, CGNS, JSON et
YAML. La partie suivante détaille chaque famille.

## Le modèle de données : un maillage, des blocs, des champs et des groupes

Le type central, `UMesh`, suit une organisation simple et commune aux
bibliothèques de maillage non structuré : un tableau global de coordonnées de
nœuds, et un ensemble de blocs de connectivité, un par type d'élément. Un bloc
régulier stocke une table dense : par exemple six hexaèdres `HEX8`, sous la
forme d'une suite de huit indices de nœuds par cellule. Un bloc polyédrique
stocke pour sa part une suite plate de nœuds délimitée par des décalages. Un même maillage
peut donc mélanger triangles et quadrilatères, ou volumes et surfaces, sans
dupliquer les coordonnées ni les champs. La figure \ref{fig:polyedres} montre un
maillage volumique entièrement polyédrique, cas de figure fréquent en volumes
finis centrés aux cellules, où chaque cellule compte un nombre variable de
faces.

![Maillage volumique polyédrique (cellules `PHED`) et champ associé. La représentation par blocs de mefikit traite ces cellules à nœuds variables sur le même pied que les éléments réguliers.](figs/polyhedral_mesh.png){#fig:polyedres}

À ce squelette géométrique s'attachent deux sortes de données nommées. Les
champs associent un tableau de valeurs, scalaire, vectoriel ou tensoriel,
à toutes les entités d'une même dimension topologique. Un champ défini sur
les volumes couvre chaque volume, un champ de nœuds couvre chaque nœud
utilisé par la connectivité. Les groupes sont des sous-ensembles nommés
d'entités, librement superposables, destinés aux conditions aux limites, aux
matériaux ou aux régions d'analyse. Cette discipline a une conséquence
pratique : un maillage mixte ne porte pas un champ unique et hétérogène, mais
une famille cohérente de champs par dimension, que les algorithmes parcourent
bloc par bloc, sans conversion préalable.

Le modèle distingue en outre la dimension topologique d'une entité (sommet,
arête, face ou volume) de la dimension de l'espace ambiant qui la plonge. Une
surface peut ainsi vivre dans l'espace à trois dimensions, et un transfert
peut descendre d'un volume vers une surface, une ligne ou un point dans le
même espace. Cette distinction rend possibles les opérations de coupe, de
transfert inter-dimensionnel et d'extraction de frontières au sein d'un même
langage. Enfin, la validité
topologique est posée comme hypothèse explicite : les entités de dimension
inférieure dérivent des entités supérieures, sans éléments orphelins ni
recouvrements illicites. Les outils de descente et de frontière reposent sur
cette hypothèse, et la couverture des champs lus est contrôlée avant traitement.

# Fonctionnalités et algorithmes

## Construction, topologie et géométrie : préparer et réparer les maillages

La préparation d'un modèle commence par la construction : grilles cartésiennes
, extrusions droites ou courbes d'une base bidimensionnelle vers le
volume, assemblage manuel de blocs à partir de coordonnées et de
connectivités fournies. L'extrusion décline en trois
saveurs : `extrude` empile les copies de la base le long d'un axe existant,
`extrude_parallel` balaye le long d'une ligne 3D quelconque en gardant des
couches parallèles, et `extrude_curv` suit une courbe, ce qui convient aux
tuyaux ou aux pales. Dans tous les cas, chaque bloc monte d'une dimension :
un `VERTEX` devient un `SEG2`, un `SEG2` un `QUAD4`, un `QUAD4` un `HEX8`.
La figure \ref{fig:extrusion} montre une extrusion parallèle suivant un arc.

![Extrusion courbe d'une base bidimensionnelle le long d'une trajectoire circulaire. Le volume obtenu est directement utilisable comme maillage tridimensionnel.](figs/extrusion_courbe.png){#fig:extrusion}

Sur cette base s'appliquent les opérations de structure. La descente dimensionnelle décompose chaque
cellule en ses sous-entités : les volumes donnent leurs faces, les faces
leurs arêtes, en une seule traversée ou par étapes successives. La frontière
ne conserve que les
entités extérieures, non partagées, c'est-à-dire précisément celles qui portent
des conditions aux limites ou des flux. Deux cellules sont voisines
lorsqu'elles partagent une sous-entité, et cette notion fonde à la fois les
composantes connexes, qui isolent les parties du domaine séparées les unes des
autres, et la fissuration, qui dédouble les nœuds le long d'une interface pour
rendre deux domaines indépendants. L'opération inverse existe également :
fusionner des nœuds dupliqués en recâblant la connectivité, sans déplacer le
tableau de coordonnées, ce qui limite les copies. Le découpage régulier divise
chaque cellule sans changer le domaine, et la conversion polyédrique permet le
va-et-vient entre éléments réguliers et éléments à nombre variable de nœuds.

La descente accepte une dimension cible : `descend(target_dim=1)` donne les
arêtes directement, sans chaîner les appels, et `boundaries` s'utilise de même
aux arêtes et aux sommets. Les composantes connexes se règlent par `link_dim` :
deux cellules sont collées si elles partagent un nœud (`link_dim=0`) ou une
arête (`link_dim=1`), ce qui sépare différemment un ruban qui ne se touche
qu'aux coins. Les variantes en place (`descend_update`, `boundaries_update`)
modifient le maillage au lieu d'en retourner un nouveau.

La couture rend conformes des blocs maillés
indépendamment, en découpant les faces d'interface pour les faire coïncider
avec celles de leurs voisines, y compris lorsque les discrétisations
diffèrent. Trois blocs ainsi recollés forment un seul maillage polyédrique
conforme, dont les faces d'interface ont été découpées pour coïncider avec
celles de leurs voisines (figure \ref{fig:couture}) :

![Couture de trois blocs maillés indépendamment. Les faces d'interface sont découpées pour rendre l'assemblage conforme, et le résultat est un maillage polyédrique unique.](figs/couture.png){#fig:couture}

La superposition de maillages bidimensionnels réalise les
opérations booléennes usuelles (union, intersection, différence et différence
symétrique), ainsi que l'empreinte, qui raffine un maillage par les arêtes
d'un second sans changer son domaine, exactement l'opération requise pour
imposer une géométrie fine dans un fond grossier. La figure \ref{fig:superposition}
illustre ces cinq résultats sur deux grilles décalées.

![Superposition de deux grilles bidimensionnelles décalées : union, intersection, différence, différence symétrique et empreinte dans les deux sens. L'empreinte conserve le domaine tout en raffinant la discrétisation.](figs/overlay_booleens.png){#fig:superposition}

L'empreinte a été étendue aux éléments quadratiques. Le bord d'un élément quadratique (`TRI6`, `TRI7`,
`QUAD8`, `QUAD9`, `QPOLY`) est un arc de cercle passant par ses extrémités et
son nœud médian ; l'intersection d'arcs est calculée exactement, et les
morceaux produits ont de nouveaux nœuds médians recalculés sur les cercles
d'origine. La surface courbe est donc conservée à une tolérance près. La figure \ref{fig:empreinte} montre une cellule
quadratique découpée par un rectangle : les morceaux produits suivent les arcs
du bord d'origine, et la surface exacte est conservée.

![Empreinte d'une cellule quadratique `QUAD8` par un maillage rectangulaire. À gauche la cellule initiale et le rectangle découpant en orange, à droite les morceaux obtenus, dont les bords gardent les arcs de cercle d'origine.](figs/empreinte_quadratique.png){#fig:empreinte}

Les booléens, en revanche, restent réservés au
premier ordre : leur classification intérieur-extérieur suppose des arêtes
droites, et un élément quadratique passé à un booléen est refusé explicitement
plutôt que traité approximativement. La frontière entre ce qui est traité
exactement et ce qui est refusé est délibérée, et elle s'applique aussi à la
superposition de surfaces en trois dimensions, qui imprime deux surfaces
coïncidentes l'une dans l'autre pour les rendre mutuellement conformes sur
leur recouvrement. Deux limites connues de l'empreinte : une courbe fermée
strictement intérieure à une cellule est ignorée, car le modèle ne contient
pas d'éléments à trou, et les découpeurs 1D (segments ou polylignes) ne doivent
pas se croiser entre eux. La coupe par un plan ou par une droite complète cet
arsenal : couper un volume par un plan oblique produit un maillage surfacique
polygonal plongé dans l'espace, et les champs peuvent ensuite y être transférés. S'y
ajoutent les transformations géométriques, translations, rotations, réflexions
et compositions.

Les transformations géométriques sont simples à composer. `translate`,
`rotate`, `mirror` et `scale` retournent un nouveau maillage sans modifier
la source, champs et groupes compris. Deux transformations se composent avec
`@` ou avec `.then()`, et `duplicate` produit une série de copies
transformées, comme dans l'exemple suivant qui empile trois cubes tournés :

```python
import numpy as np
import mefikit as mf

bloc = mf.build_cmesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
pas = mf.Transform.translation([0, 0, 1.5]) @ mf.Transform.rotation(
    [0, 0, 1], np.pi / 4
)
colonne = bloc.duplicate(pas, 3)
```

La figure \ref{fig:transformation} montre le résultat : trois copies du même
bloc, tournées de 45 degrés à chaque étage et décalées en hauteur. Pour un
changement de coordonnées non affine, une déformation par exemple,
`UMesh.from_mesh(mesh, coords)` reconstruit le maillage sur de nouvelles
coordonnées en gardant connectivités et champs.

![Colonne de trois cubes obtenue par duplication transformée d'un bloc hexaédrique : chaque copie est tournée de 45 degrés et décalée en hauteur.](figs/transformation.png){#fig:transformation}

Sur ces opérations de préparation, les mesures comparatives à MEDCoupling
(voir le protocole en fin de partie) donnent, en monothread et sur géométries
identiques, des facteurs de vitesse de 1,2 pour la fusion de nœuds, 2,1 pour
la descente dimensionnelle, 7,3 pour la superposition bidimensionnelle et
8,8 pour la fissuration. L'écart le plus modeste concerne la fusion de nœuds,
opération déjà très efficace des deux côtés ; il croît dès que l'opération
combine recherche géométrique et réécriture de connectivités.

## Champs, expressions, sélections et groupes : interroger et transformer les données

La gestion des champs repose sur un système d'expressions symboliques.
Construire une expression ne calcule rien : elle compose l'arbre. L'évaluation
est déclenchée par l'affectation à `mesh.fields[...]`, qui évalue l'arbre sur
le maillage et stocke le champ résultant, ou explicitement par
`mesh.eval(...)`, qui retourne les tableaux sans les stocker. L'exemple
suivant prépare d'abord l'expression, puis l'affecte :

```python
import numpy as np
import mefikit as mf

mesh = mf.build_cmesh(
    np.linspace(0.0, 1.0, 30), np.linspace(0.0, 1.0, 20), np.linspace(0.0, 1.0, 10)
)
expr = 1.0 + 2.0 * mf.X  # arbre d'expression : aucun calcul à ce stade
mesh.fields["T"] = expr  # l'affectation évalue l'expression et stocke le champ
print(mesh.fields["T"].min(), mesh.fields["T"].mean(), mesh.fields["T"].max())
```

L'affectation a évalué l'expression sur tout le maillage. Le champ stocké,
visualisé sur la figure \ref{fig:champ-cube}, varie linéairement le long
de `x` :

![Champ de température `T = 1 + 2x` évalué sur une grille cartésienne et stocké dans le maillage.](figs/champ_cube.png){#fig:champ-cube}

Une expression combine des champs nommés, des constantes et des primitives
géométriques : `X`, `Y`, `Z` pour les composantes du centre des nœuds d'une
cellule, `M` pour sa mesure, longueur, aire ou volume selon sa dimension,
`C` pour le centre complet, ou `Normal` pour la normale des entités de
dimension inférieure plongées dans l'espace. Ces formules forment un arbre
interprété par la bibliothèque ; elles expriment les opérations
arithmétiques usuelles, les fonctions élémentaires, le produit scalaire et
matriciel, et la composition libre.

Cette séparation entre description et évaluation a deux conséquences. D'une
part, une même expression peut être préparée une fois puis évaluée sur
plusieurs maillages, réutilisée dans une sélection, un transfert ou un
gradient : la formule se déplace entre ces contextes sans être retraduite en
manipulations de tableaux. D'autre part, l'évaluation étant confiée au code
compilé qui interprète l'arbre sur le maillage entier, plusieurs optimisations
deviennent possibles : certains filtres de sélection sont évalués en
parallèle, les plus discriminants peuvent l'être en premier, et une expression
comme la mesure n'est jamais stockée si elle n'est consommée que par une
réduction évaluée à la volée. Le stockage reste explicite : ce qui est affecté
à `mesh.fields[...]` est calculé et conservé sur le maillage, et c'est cette
évaluation à l'affectation qui rend ensuite les lectures régionales et les
transferts directs. Les champs de nœuds relèvent du même mécanisme, avec un
support différent. Le contexte d'évaluation, affectation à `node_fields` ou
fonction dédiée, choisit les nœuds utilisés plutôt que les cellules, sans
exiger une syntaxe distincte. Un champ peut enfin être réécrit
localement : affecter une expression sur une région sélectionnée, ou y
substituer la moyenne régionale courante, revient à formuler la modification
plutôt qu'à la coder par indices. La figure \ref{fig:champ-regional} montre une telle
réécriture : la région centrale a reçu la moyenne régionale courante du champ,
les autres cellules gardant leurs valeurs d'origine.

![Réécriture locale d'un champ : la région centrale, délimitée par une sélection, a été remplacée par sa moyenne régionale, le reste du maillage conservant le champ initial.](figs/champ_regional.png){#fig:champ-regional}

Les champs ne sont pas que scalaires. Un champ vectoriel ou tensoriel
s'exprime avec les mêmes opérateurs : produit scalaire et matriciel par
`(f @ g)` ou `f.dot(g)`, extraction d'une composante par indexation. Les
normales des éléments de surface s'obtiennent par la primitive `Normal` (et
ses composantes `Nx`, `Ny`, `Nz`) une fois les frontières ajoutées au maillage
par `boundaries_update()`. À la lecture, chaque champ stocké se réduit en une
ligne (`min`, `max`, `mean`, `sum`) sur tout le maillage, ou sur une sélection,
et s'exporte en tableaux NumPy par type d'élément, avec contrôle de couverture
à l'import : un champ doit couvrir toutes les entités de sa dimension. Dans
l'autre sens, un dictionnaire de tableaux par type d'élément s'importe comme
nouveau champ, et `eval_node` évalue une expression directement sur les nœuds
sans la stocker.

Une sélection est un filtre sur les entités du maillage : par type et par
indices, par appartenance à un groupe, par position du centre ou des nœuds
(boîte, sphère, rectangle, cercle), ou par seuil sur une expression de champ.
Les filtres se composent par les opérateurs ensemblistes usuels, union,
intersection, différence, complément, et forment eux aussi des expressions
composables, indépendantes d'un maillage particulier : la même sélection peut
être appliquée à plusieurs discrétisations et persiste dans un groupe nommé,
modifiable et interrogeable comme un dictionnaire. Les filtres géométriques
et les seuils sur les champs se combinent librement avec ces opérateurs, ce
qui permet de décrire en une expression une région définie à la fois par sa
forme et par une condition physique. `mesh.select(...)` retourne une référence
à la sélection évaluée sur ce maillage : l'appartenance des éléments est
déterminée, mais aucun nouveau maillage n'est construit. Les réductions
(cardinal, somme, moyenne) s'appliquent directement à cette référence, et seul
`.to_mesh()` matérialise un sous-maillage autonome lorsque le besoin s'en fait
sentir :

```python
sph = mf.sel.sphere([0.5, 0.5, 0.5], 0.3)
hot_in_sphere = (mf.Field("T") > 1.25) & sph  # composition booléenne d'expressions
sel = mesh.select(hot_in_sphere)  # référence évaluée, pas de nouveau maillage
print(len(sel), sel.sum(mf.M), sel.mean(mf.C))  # cardinal, volume chaud, centre moyen
sub = sel.to_mesh()  # matérialisation seulement si requis
```

Outre les filtres sur les centres, les sélections par nœuds existent
(`nbbox`, `nsphere`, `nrect`, `ncircle`, `nids`) : une entité est retenue si
tous ses nœuds ou au moins un de ses nœuds vérifient le critère. Les
appartenances à un groupe (`group`, `exclude_group`) et les seuils de champs se
composent avec ces filtres dans la même expression. Les jokers `None`, `...`
et `[:]` désignent toutes les entités, la forme explicite étant `mf.sel.all()`.
Côté réductions, `sum` et `mean` portent sur les valeurs, tandis que `integral`
pondère par la mesure des entités pour donner une grandeur intégrale régionale.

Composée avec des intersections et des compléments, une sélection sphérique
coupée par deux demi-espaces donne par exemple les deux quarts de sphère
opposés (figure \ref{fig:selection}), extraits en sous-maillage :

![Sélection tridimensionnelle composée par intersections et compléments de filtres sphérique et de demi-espaces : deux quarts de sphère opposés extraits du maillage hôte.](figs/selection_complexe.png){#fig:selection}

Les analyses régionales deviennent alors directes. Calculer le volume total des
cellules chaudes et leur température moyenne, ou isoler une région sphérique
pour l'extraire en maillage autonome, devient une question posée au maillage
plutôt qu'un programme de filtrage de tableaux. L'exemple complet des «
bulles » de la documentation applique ce principe à un cas complet : quinze sphères
sont réunies en une sélection, stockées dans un groupe, fissurées hors de la
matrice, séparées en
composantes connexes, chaque composante correspondant à une bulle,
éventuellement en amas, et leurs volumes sont comparés à la valeur analytique
des sphères.
Aucune copie du maillage n'est fabriquée pour répondre à une question
régionale ; seule l'extraction matérialise le sous-ensemble. La figure
\ref{fig:bulles} montre ces bulles isolées, colorées par composante connexe
dans la boîte hôte.

![Quinze bulles sphériques isolées par sélection, fissuration et composantes connexes sur un maillage hexaédrique. Seules les entités sélectionnées sont matérialisées.](figs/bulles_composantes.png){#fig:bulles}

## Transferts, gradients et couplage : déplacer les champs entre discrétisations

Le transfert de champ d'un maillage source vers un maillage cible se ramène,
pour chaque cellule cible, à une combinaison pondérée des cellules sources
contributrices. Deux familles d'opérateurs existent, qui répondent à des cas
d'usage différents.

Les transferts géométriques s'appuient sur les cellules des deux maillages.
`ConstantPiecewise` affecte à chaque cellule cible la valeur de la cellule
source contenant son centre : copie fidèle d'un champ constant par morceaux,
adaptée au raffinement et au grossissement, sans conservation.
`ConservativeP0` pondère chaque contribution par la mesure d'intersection des
cellules : l'intégrale des grandeurs extensives (masse, énergie) est conservée
exactement, et les grandeurs intensives sont normalisées par la mesure cible,
ce qui la rend comparable à une interpolation.

Pour une grandeur extensive (masse, énergie), `extensive=True` conserve la
somme brute pondérée par les intersections, donc l'intégrale exacte. Ces deux
opérateurs supposent des cellules de premier ordre et convexes, et des
surfaces plongées en 3D planes à une tolérance près.

Les transferts entre nuages de points, dits meshless, n'utilisent que les
centres des cellules sources. `InverseDistance` combine les `k` centres les
plus proches avec des poids en `1 / r` à la puissance donnée : combinaison
convexe, sans extrapolation, adaptée aux nuages sans rapport géométrique avec
la cible. `MovingLeastSquares` reconstruit une tendance locale par moindres
carrés mobiles : il lisse le champ, mais peut aussi extrapoler hors du domaine
source. Les mêmes opérateurs travaillent entre surfaces : la figure
\ref{fig:transfert-surface} montre un champ de mesure transféré par pondération
inverse de la distance d'une surface courbe grossière (à gauche) vers sa
version raffinée (à droite), reliées par une flèche.

![Transfert d'un champ de mesure entre deux surfaces courbes : à gauche la discrétisation grossière source, à droite la discrétisation fine portant le champ transféré par pondération inverse de la distance.](figs/transfert_surface.png){#fig:transfert-surface}

Les deux opérateurs meshless acceptent aussi les champs aux nœuds des deux
côtés (`src_support="nodes"`, `tgt_support="nodes"`), sur des maillages
ordinaires, sans bloc de points supplémentaire. Le noyau de pondération des
moindres carrés mobiles se choisit parmi `Constant`, `InverseDistance` (avec
son exposant) et `Gaussian` ; celui de la distance inverse se règle par le
nombre de voisines `k` et l'exposant, `k = 1` revenant au plus proche voisin.

Le schéma est le même pour tous les opérateurs, en deux temps. La préparation
regroupe la recherche géométrique des voisines, les intersections de cellules
et l'assemblage des poids épars. Elle est coûteuse, mais effectuée une seule
fois pour un couple de maillages donné. L'application est alors un produit
matrice creuse-vecteur, très rapide, réutilisable pour tout champ et à chaque
pas de temps d'une simulation transitoire ou d'un couplage. La figure
\ref{fig:schema-transfert} résume ce schéma en deux temps.

![Schéma d'un transfert de champ : la préparation assemble une fois les poids épars entre cellules source et cible, l'application multiplie ensuite cette matrice par les valeurs de chaque champ.](figs/schema_transfert.png){#fig:schema-transfert}

L'exemple suivant
le montre sur le cas conservatif, qui transporte aussi une expression et pas
seulement un nom de champ. L'affectation évalue ensuite l'application sur le
maillage cible :

```python
src = mf.build_cmesh(np.linspace(0.0, 1.0, 20), np.linspace(0.0, 1.0, 20))
tgt = mf.build_cmesh(np.linspace(0.0, 1.0, 24), np.linspace(0.0, 1.0, 24))
src.fields["T"] = 1.0 + (mf.X - 0.5) ** 2 + 0.5 * mf.Y

op = mf.transfer.ConservativeP0(src, tgt)  # préparation, une fois
tgt.fields["T"] = op("T")  # application, répétable
tgt.fields["rhoCp"] = op(3.0 * mf.X + mf.Y.square())  # toute expression source
```

Cette séparation a des conséquences directes sur les coûts. Dans un couplage
où les maillages de deux codes ne bougent pas, la géométrie d'intersection
est acquittée une fois pour toutes, et chaque échange se réduit à l'application
d'une matrice constante. Lorsque les maillages bougent de façon arbitraire,
comme en mécanique des fluides à maillage mobile, le coût de préparation reste
le coût dominant et doit être assumé ; la bibliothèque ne le dissimule pas.
Les cellules cibles non recouvertes reçoivent une valeur par défaut explicite,
zéro, ou `NaN` si l'on veut rendre les trous visibles. Le transfert conservatif
descend aussi du volume vers la surface, la ligne et le point dans le même
espace, avec la mesure
d'intersection appropriée à chaque dimension cible. La coupe oblique de la
figure \ref{fig:coupe} illustre ce dernier usage : le plan de coupe, maillage
polygonal plongé en trois dimensions, porte le champ température transféré
depuis le volume.

![Coupe oblique d'un volume par un plan : le plan de coupe, maillage polygonal plongé en trois dimensions, porte le champ température transféré depuis le volume.](figs/coupe_oblique.png){#fig:coupe}

La reconstruction de gradient partage la même machinerie des moindres carrés
mobiles : l'opérateur est préparé une fois sur les centres sources, puis
appliqué à tout champ scalaire, sur les cellules sources, sur un maillage
cible ou en des points arbitraires, et ses composantes entrent dans le langage
d'expressions ordinaire. Une reconstruction de degré un reproduit exactement
les champs affines, vérifié à la précision machine dans la documentation,
tandis que la qualité sur champ lisse dépend du nombre de voisines et du
noyau de distance, meilleurs à l'intérieur du domaine qu'au bord. Le nombre de voisines `k` et le noyau de distance (`Constant`,
`InverseDistance`, `CompactSupport`, `Gaussian`) règlent le compromis entre
fidélité locale et lissage : un petit `k` suit mieux un champ lisse, un grand
`k` lisse davantage mais dégrade le bord, où toutes les voisines sont d'un
seul côté. `Gradient.at_points(src, points)` évalue en des points explicites,
par exemple le long d'une courbe de sondes, sans maillage cible.

La figure
\ref{fig:gradient} montre le champ de gradient reconstruit sur un champ
lisse : les
flèches suivent la direction du gradient analytique sur la grille régulière.

![Gradient reconstruit par moindres carrés mobiles sur les centres sources d'une grille régulière, superposé au champ scalaire d'origine.](figs/gradient.png){#fig:gradient}

Le transfert conservatif distribué prolonge la liste : le
maillage parallèle est découpé par processus et où seuls les échanges
effectivement nécessaires transitent entre processus. L'opérateur reste
préparé une fois et appliqué localement ; son extension parallèle ne change
ni l'interface ni le résultat, vérifié identique au calcul séquentiel.

Pour un transfert unique, `mf.transfer.distributed(src, expr, tgt, comm=...)`
enchaîne préparation et application en un appel ; pour des champs répétés,
l'objet préparé `DistributedConservativeP0` se conserve et se réapplique, en
boucle temporelle par exemple.

Les rapports de performance des transferts conservatifs, établis en monothread
sur géométries identiques avec recoupement systématique des résultats
(valeurs concordantes à $10^{-12}$ près, masses analytiques retrouvées),
sont de 1,5 en préparation et 5,7 en application en bidimensionnel, de 2,8 et
27 en tridimensionnel structuré, et de 19 et 29 sur maillages polyédriques.
Sur ces derniers, la préparation croît fortement avec la taille : dans le
balayage dédié de la documentation, elle est 42 fois plus rapide à 100
cellules et 73 fois plus rapide à 400 cellules, l'écart grandissant avec le
nombre de cellules. Les temps d'application, inférieurs à la milliseconde dans
ces exemples, doivent être lus avec prudence. Ils confirment surtout la
séparation entre préparation et application, la seconde étant presque gratuite
une fois la matrice assemblée. La figure \ref{fig:performances}
rassemble ces facteurs ; les mesures brutes et le protocole complet
sont dans la documentation comparative, reproductibles par les bancs d'essai
fournis avec le projet.

![Rapport des temps MEDCoupling / mefikit par opération, sur géométries identiques et résultats recoupés. Au-dessus de 1, mefikit est plus rapide ; l'écart est maximal sur les transferts conservatifs, notamment polyédriques.](figs/performances_ratio.png){#fig:performances}

Ces chiffres proviennent d'une machine et d'une version données. Les bancs
d'essai doivent être rejoués sur le matériel cible
avant toute décision chiffrée. La méthode rend néanmoins le chiffre crédible :
mêmes entrées des deux côtés, résultats recoupés avant toute comparaison de
temps. Le sens des écarts est corroboré par les choix de structure :
parcours directs des tableaux et intersections calculées une fois. Rust
interdit les data races entre threads, ce qui permet de paralléliser certains
de ces parcours en toute sûreté, au-delà des rapports monothread ci-dessus.

## Entrées-sorties et interopérabilité en mémoire : formats, PyVista, meshio et séries temporelles

Mefikit lit et écrit les fichiers MED, au format de la bibliothèque C
MEDfichier, ainsi que VTK et VTU anciens, VTKHDF et CGNS fondés sur HDF5,
ainsi que JSON et YAML, avec des règles explicites par format : champs et
groupes sont conservés là où le format les représente. Les restrictions
propres aux formats fondés sur HDF5 sont documentées plutôt que subies :
champs scalaires seulement en CGNS, dimension topologique unique pour les
champs VTKHDF, géométrie seule pour le VTK historique. Un fichier MED peut en
outre contenir plusieurs maillages nommés, chacun avec ses champs et ses pas
de temps ; ils se lisent et s'écrivent partiellement, par sélection de
maillages, de champs et de pas, sans charger l'intégralité du conteneur ni
réécrire le reste du fichier :

```python
container = mf.MedFile()
container["fluid"] = volumes  # maillage et ses champs
container["solid"] = volumes.boundaries()  # second maillage nommé
container.write("cas.med")
one = mf.MedFile.read_mesh("cas.med", "fluid", {"T": 0})  # un maillage, un pas
```

`write(..., mode="update")` réécrit le fichier en ne touchant que les entrées
fournies : les autres maillages et pas restent intacts.

Les séries temporelles associent à un champ nommé une suite d'étapes datées.
`mesh.time_series["T"].add(values, time=t)` ajoute un pas, `steps()` et
`times()` les énumèrent dans l'ordre, les dates se réécrivent en place, un pas
se retire par `remove(i)` et la série se renomme par `rename`. Une série
coexiste avec les champs simples, qui restent le mode d'accès courant.
Nuance d'export : les pas d'un fichier MED multi-pas se lisent sélectivement
par le conteneur `MedFile`, mais la conversion d'une `time_series` mefikit vers
MED ne porte actuellement que sur son premier pas.

L'interopérabilité en mémoire avec PyVista est directe, et c'est elle qui sert
à afficher les maillages dans les notebooks comme dans les scripts.
`mesh.to_pyvista()` convertit chaque bloc, y compris les polyèdres, les
polygones, les polygones quadratiques et les éléments quadratiques, en un
`UnstructuredGrid` VTK. Par défaut, seuls les blocs de la dimension maximale
sont repris ; `dim="all"` garde toutes les dimensions mélangées (sommets,
arêtes, faces, volumes), et `with_fields` choisit les champs repris. Les
champs de cellules deviennent des `cell_data`, les champs de nœuds des
`point_data` dispersés sur toutes les coordonnées. Le maillage se visualise
alors en une ligne, `mesh.to_pyvista().plot(scalars="T", show_edges=True)`, avec
les coupes, seuils et rendus volumiques de PyVista, ou hors écran
(`off_screen=True`, comme dans les scripts qui génèrent les figures de cette
note) pour produire des images en batch. Aucun fichier intermédiaire n'est
nécessaire entre le calcul mefikit et l'affichage.

meshio couvre l'autre versant : les formats que mefikit ne lit pas
nativement. `mesh.to_meshio()` convertit les blocs en un objet `meshio.Mesh`
(les `PGON` en cellules `polygon`, les champs de nœuds en `point_data`) ;
l'utilisateur écrit ensuite dans n'importe quel format porté par meshio, par
exemple Gmsh ou XDMF, avec
`meshio.write("maillage.msh", mesh.to_meshio(), file_format="gmsh")` (l'extension
`.msh` étant ambiguë avec ANSYS, le format explicite est nécessaire). Deux
limites à connaître :
meshio n'a pas de cellule polygone quadratique, donc un maillage `QPOLY` est
refusé plutôt que dégradé, et les champs de cellules ne sont pas repris par
cette conversion. Pour un aller-retour complet avec champs et groupes, les
formats natifs restent préférables, MED, JSON et YAML conservant champs et
groupes. Avec MEDCoupling, `to_mc()` exporte la géométrie (les champs vivent
dans des objets séparés côté MEDCoupling), tandis que `UMesh.from_mc(mesh,
fields)` importe le maillage, ses groupes et ses champs de cellules ou de
nœuds. Ces conversions sont installées quand meshio, medcoupling et pyvista
sont présents, au travers de l'extra `mefikit[io]`.

Cette prise en charge bornée et explicite des formats est cohérente avec le
positionnement de la première partie : mefikit manipule les maillages et les
champs dans les formats des chaînes existantes, sans imposer le sien.

# Génie logiciel : Rust, interfaces, diffusion et fiabilité

## Libre, architecture en couches et règles vérifiées automatiquement

Mefikit est un logiciel libre, publié sous licence MIT ou Apache 2.0 au choix
de l'utilisateur, développé publiquement sur GitHub, comme MEDCoupling dans
l'écosystème SALOME. Une bibliothèque d'infrastructure, destinée à être
partagée par de nombreux codes pendant de longues années, doit pouvoir être
auditée, reprise et redistribuée sans
dépendance à un éditeur unique. La licence permissive adoptée autorise
l'usage industriel comme la redistribution, et le développement ouvert rend
le code, les tests et l'historique des décisions inspectables par tous les
utilisateurs. La bibliothèque est maintenue avec des versions numérotées, un
journal des changements tenu automatiquement à chaque version, une
documentation et des exemples publics. Le versionnement suit les conventions du
projet : le numéro de version se déduit du type des commits (correctif,
fonctionnalité, changement incompatible), une proposition de version
préparée automatiquement est relue avant fusion, le journal des changements
est généré à partir des messages de commit, et l'étiquette de version
déclenche la diffusion décrite plus bas.

L'architecture sépare nettement le cœur algorithmique de ses interfaces. Le
cœur est la bibliothèque Rust `mefikit`, structurée en deux couches : une
couche de données de maillage, qui ne dépend d'aucun algorithme, et une
couche d'outils (expressions de champs, transferts, mesures, sélections,
géométrie) implémentée au-dessus d'elle. Cette discipline est vérifiée
automatiquement à chaque proposition de modification. Les interfaces ne
contiennent pas de logique métier : elles convertissent les types,
effectuent l'analyse des arguments propre à chaque langage et traduisent les
erreurs, puis délèguent au cœur commun. Validation, invariants et règles de
repli vivent donc une seule fois, dans le cœur, et sont partagés par toutes
les interfaces. La figure \ref{fig:architecture} résume cette organisation, des interfaces
au cœur et à la diffusion.

![Organisation logicielle de mefikit : un cœur Rust unique en bas, utilisé depuis Python, C++ ou Rust au travers des canaux de diffusion PyPI, Spack et crates.io et des interfaces fines propres à chaque langage.](figs/schema_architecture.png){#fig:architecture}

## Interfaces, interopérabilité et diffusion automatisée

La couche Python est idiomatique, au sens où elle épouse les usages de
l'écosystème scientifique, sans transposer les usages de C++ : les champs
et les groupes sont des collections nommées accessibles par crochets, les
expressions de champs se composent avec les opérateurs usuels et s'évaluent
à l'affectation, les sélections se combinent par les opérateurs ensemblistes,
et les tableaux circulent sous forme NumPy. L'utilisateur écrit des régions
et des grandeurs physiques, un volume chaud ou une température moyenne par
exemple, plutôt que des indices par type d'élément. L'interface C++, générée
avec `cxx`,
expose construction, validation, lecture-écriture MED, connectivités, champs,
groupes, séries temporelles et l'opérateur de transfert aux applications
compilées, sans qu'elles aient à embarquer un interpréteur ; elle est
empaquetée pour les environnements de calcul intensif par Spack, avec ses
propres tests de construction et de consommation. Les applications natives
peuvent aussi utiliser directement la bibliothèque Rust. Cette répartition
permet une adoption sans point de bascule : un programme scientifique utilise
l'interface Python, un outil de pré-traitement consomme les mêmes algorithmes
depuis C++, un code de simulation remplace ses utilitaires internes par le
cœur Rust ou par son interface C++, en conservant ses propres conversions
vers ses structures internes.

Cargo, le gestionnaire de tâches et de dépendances du langage, concentre
l'outillage du projet en un seul outil : compilation, résolution des
dépendances, verrouillage des versions
par un fichier de verrouillage, les tests, l'analyse statique et la
documentation. Les dépendances sont déclarées une fois, de façon
reproductible, et l'intégration continue exécute sur chaque proposition les
mêmes contrôles qui protègent le code : formatage, analyse statique érigée
en erreur, compilation et tests du cœur, tests Python. La couche
supplémentaire qui interdit au cœur de maillage de dépendre des algorithmes
d'application est elle-même vérifiée automatiquement à chaque proposition. Le
projet n'a pas eu à inventer cette discipline : elle vient avec le langage. La
reproductibilité tient aussi aux dépendances : versions verrouillées dans
`Cargo.lock`, et dépendance tierce `lzma-sys` versionnée dans le dépôt,
régénérée par script depuis une archive épinglée puis revérifiée octet par
octet en intégration continue.

La diffusion est entièrement automatisée à partir d'une étiquette de version.
Le fichier d'intégration continue de mefikit est généré par
`maturin generate-ci github`, le fichier présent dans le dépôt portant la
mention de régénération, et produit, pour chaque version, les paquets
binaires de la bibliothèque pour l'ensemble de la matrice des cibles : Linux
(variantes glibc et musl) sur x86-64, x86, ARM64, ARMv7 et PPC64le, Windows sur
x64, x86 et ARM64, macOS sur x86-64 et ARM64, croisés avec les versions
supportées de CPython. Au total, d'après la configuration d'intégration
continue du projet, de l'ordre d'une centaine de configurations matérielles
et logicielles sont construites en parallèle en une vingtaine de minutes,
avec publication automatisée sur PyPI. L'effort de maintenance correspondant
est, en pratique, quasi nul : lorsque la matrice doit évoluer, on régénère le
fichier et l'on relance ; aucune procédure de construction sur mesure n'est à
entretenir configuration par configuration, comme c'est le cas pour les
extensions compilées en C++ à matrices de plateformes comparables. Le même
automatisme publie le package Rust sur crates.io, dont la documentation
d'API est générée sur docs.rs, et déploie la documentation constituée des
notebooks d'exemples sur GitHub Pages à chaque évolution. Le coût de portage
cesse ainsi d'être proportionnel au nombre de plateformes, et la bibliothèque
peut être livrée là où les utilisateurs se trouvent, du poste de travail au
calculateur. Les artefacts de version portent une attestation de provenance
générée par l'intégration continue, et la publication PyPI et crates.io
passe par des jetons à portée limitée propres à chaque registre. La figure
\ref{fig:publication} résume cette chaîne, du commit à la publication.

![Chaîne de publication de mefikit : contrôles en intégration continue, proposition de version relue, étiquette de version, puis paquets PyPI, crates.io et Spack.](figs/schema_publication.png){#fig:publication}

## Tests, validation numérique et fiabilité du code sûr

Les tests du cœur Rust et les tests Python des liaisons s'exécutent en
intégration continue sur chaque proposition, avec une couverture mesurée sur
le package `mefikit` et un seuil plancher en échec si elle passe dessous.
La validation numérique procède par recoupement : mêmes géométries chez
MEDCoupling et solutions analytiques (masses, aires, champs transférés)
sont comparées avant toute mesure de performance, et les bancs d'essai
complets sont publiés avec le projet. Un point de méthode, factuel : le
job de benchmarks automatiques en intégration continue est pour l'instant
commenté dans la configuration, il n'y a donc pas encore de suivi automatique
des régressions de performance.

La figure \ref{fig:validation} résume cette chaîne de validation, de la
proposition de code aux bancs d'essai publiés.

![Chaîne de validation d'une proposition de code : compilateur et clippy pour la cohérence, tests pour le fonctionnement, recoupement numérique pour la justesse des valeurs, bancs d'essai pour les performances.](figs/schema_validation.png){#fig:validation}

Côté langage, les garanties suivantes tiennent à la compilation.

Le choix de Rust apporte des garanties qui portent directement sur les
propriétés critiques d'une bibliothèque de calcul. Son système de propriété et
d'emprunts interdit à la compilation les erreurs de gestion mémoire (accès
après libération, doubles libérations, dépassements), sans ramasse-miettes
ni pauses imprévisibles. Le même système garantit l'absence de compétition de
données entre threads : un programme accepté peut partager des données entre
threads, travailler en parallèle, sans qu'aucune écriture concurrente
ne corrompe silencieusement un résultat. Le code sûr de Rust ne peut pas
produire de comportement indéfini : les débordements, les accès invalides et
les lectures non initialisées sont rejetés à la compilation ou convertis en
erreurs contrôlées à l'exécution. Enfin, le système de types exprime les
invariants structurels, dimension topologique, types d'éléments et familles
de champs, et détecte les incohérences dès la compilation. Ces garanties
ne remplacent pas les tests numériques, qui restent indispensables, mais elles
éliminent toute une classe de défauts que les tests ne peuvent qu'échantillonner.

## Développement par IA

Le projet a été développé, pour une part croissante, par IA avec des modèles
de langage. Ce constat illustre un second bénéfice de l'environnement Rust :
le compilateur statue de façon déterministe et rapide. Chaque
proposition de code y est statuée en quelques secondes, l'erreur y est
localisée dans le type ou l'emprunt fautif, et l'analyse statique signale les
motifs suspects avant l'exécution. Les erreurs les plus fréquentes des
brouillons automatiques (variable non définie, type confondu entre indice et
valeur, accès concurrent à une donnée mutée) sont précisément celles
que le système de types et l'emprunt rejettent à la compilation, avec un
message exploitable par le modèle lui-même pour corriger sa proposition
suivante. La boucle de développement qui en résulte est courte et vérifiable :
compilateur, analyse statique érigée en erreur, suite de tests du cœur et
tests Python, puis, là où ni les uns ni les autres ne suffisent, le
recoupement avec les résultats de MEDCoupling sur géométries identiques et
avec des solutions analytiques, qui établissent la justesse des valeurs
calculées là où le compilateur ne garantit que la cohérence structurelle.
Le développement par IA a ses limites, précisément identifiées dans la
pratique. Il excelle à produire des variantes d'algorithmes connus, à écrire
les tests qui les entourent et à appliquer les raffinements que la compilation
suggère ; il reste faible à inventer les invariants
géométriques d'une opération nouvelle, qu'il s'agisse des conditions sous
lesquelles une intersection est exacte, un recouvrement conforme ou une
reconstruction stable au bord, et à décider des compromis d'interface. Ces
décisions demeurent humaines. En revanche, lorsque la conception est
arrêtée, le coût de mise en
œuvre vérifiée d'un algorithme déjà borné est sensiblement réduit, et le
langage y contribue par sa verbosité même. Ce que Rust exige d'explicite est
précisément ce qu'un brouillon automatique a tendance à laisser implicite :
la propriété des données, les cas d'erreur, la vivacité des références. Le
compilateur le renvoie aussitôt.

# Conclusion et perspectives

Mefikit vise à reprendre progressivement le rôle de MEDCoupling dans les
chaînes de simulation, à toutes les étapes, sans se substituer aux solveurs. Les parties précédentes en ont détaillé les
mécanismes. Restent les acquis déjà en service et les perspectives
d'intégration.

## Acquis présents

Les maillages polyédriques sont représentés et
traités nativement, et c'est sur eux que l'avance de performance est la plus
nette. Les intersections quadratiques sont exactes, arcs de cercle compris,
dans l'empreinte de maillages bidimensionnels. Certains algorithmes lourds
sont déjà parallélisés entre threads sans risque de compétition de données,
et le transfert conservatif existe en
version distribuée pour le calcul réparti. La diffusion automatisée est en
service : une centaine de configurations de paquets binaires en une vingtaine
de minutes, le package Rust sur crates.io, la documentation en ligne. La
couche Python idiomatique et les conversions vers MEDCoupling,
PyVista et meshio. Tous ces points ont été mesurés ou vérifiés sur des cas
repérables dans la documentation publiée avec le projet.

## Perspectives

Les perspectives portent sur l'intégration et sur l'extension du périmètre.
La première est l'intégration dans les codes
existants : le code de simulation TRUST, au travers de l'interface C++ et de
son empaquetage Spack, les chaînes de pré-traitement de neutronique, et à terme
la plateforme SALOME, dont mefikit partagerait alors le format MED natif tout
en apportant ses algorithmes propres. La deuxième est la montée en charge sur
les environnements de calcul haute performance : le transfert distribué
existant est une première brique, à étendre aux autres opérations lourdes et
aux entrées-sorties parallèles à mesure que les cas réels l'exigeront. La
troisième est l'enrichissement fonctionnel là où le besoin se fera sentir :
des outils de contrôle de la qualité des maillages (mesures de déformation des
cellules, critères de validité, diagnostics). La
quatrième est la poursuite des formats VTK et CGNS, notamment pour les
groupes et les champs aux nœuds, au rythme des applications migrées.

Il s'agit de disposer, pour la manipulation des maillages et des champs,
d'une infrastructure commune, maîtrisée de bout en bout, de l'algorithme à la
diffusion, que les codes du département peuvent partager et faire évoluer
sans réimplémenter chacun leurs propres utilitaires. Périmètre par périmètre,
avec une équivalence mesurée à chaque substitution, mefikit peut remplacer
durablement MEDCoupling, avec des performances meilleures,
une gestion logicielle moderne et une interface plus simple à prendre en main.

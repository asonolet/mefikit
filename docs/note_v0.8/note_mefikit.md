---
documentclass: docISAS
classoption:
  - lesim
  - nt
---

# Mefikit : manipulation des maillages et des champs pour les codes de simulation {.unnumbered}

Mefikit est une bibliothèque récente, écrite en Rust et utilisable depuis
Python comme depuis C++, destinée à construire, transformer et analyser les
maillages non structurés et les champs qui leur sont associés. Elle vise le
rôle aujourd'hui tenu, dans de nombreuses chaînes de simulation, par
MEDCoupling : lire et écrire des maillages, en modifier la topologie,
calculer des grandeurs géométriques, sélectionner des régions, puis transférer
des champs entre discrétisations différentes. La présente note décrit ce
positionnement, les choix de conception qui distinguent mefikit de l'outil de
référence, les gains mesurés, et la trajectoire envisagée pour une adoption
progressive. Elle ne remplace ni la documentation d'utilisation ni la
référence d'interface : elle vise un regard d'ensemble, factuel, sur l'objet
logiciel et sur les raisons techniques du changement de langage et
d'environnement de développement qui l'accompagnent.

La thèse défendue ici tient en trois points. Premièrement, la manipulation des
maillages et des champs est une fonction transverse aux codes de simulation,
et elle mérite une bibliothèque dédiée, plutôt que des réimplémentations
propres à chaque application. Deuxièmement, les choix structurants de mefikit
--- représentation par blocs, expressions symboliques composables, sélections composables,
opérateurs de transfert préparés une fois puis appliqués à volonté --- répondent
à des besoins récurrents et mesurables, et pas seulement à une préférence
d'outillage. Troisièmement, Rust apporte, au-delà de la vitesse d'exécution,
une discipline de compilation et un écosystème de diffusion (Cargo, Maturin)
qui réduisent durablement le coût de maintenance du projet, y compris lorsque
le développement est assisté par des modèles de langage. Chacun de ces points
est étayé, dans la suite, par des exemples et par des mesures effectuées sur
des géométries identiques des deux côtés.

# Contexte : pourquoi une bibliothèque commune de maillage

## Les maillages occupent toute la chaîne de simulation

Un maillage n'intervient pas seulement au moment où le solveur lit ses degrés
de liberté. En amont, il faut le construire, le réparer, le découper en
domaines, lui adjoindre des frontières et des groupes pour conditions aux
limites, et parfois le générer procéduralement par extrusion ou par
superposition de blocs décrits indépendamment. Pendant le calcul, il faut
échanger des champs entre codes ou entre discrétisations, par exemple entre
un maillage volumique et une surface de couplage, ou entre deux partitions
d'un même domaine. En aval, il faut extraire des régions, calculer des
intégrales, des moyennes ou des extrema sur des critères géométriques ou
physiques, et préparer des sous-maillages pour la visualisation ou pour un
calcul ultérieur. Ces opérations sont d'apparence disparate, mais elles
partagent une même matière : des nœuds, des connectivités, des entités de
dimensions différentes, et des tableaux de valeurs attachés à ces entités.

Cette transversalité se vérifie dans les trois contextes classiques du
pré-traitement, du couplage et du post-traitement. Le pré-traitement a besoin
de modifier la topologie sans détruire la géométrie : descendre des volumes
vers leurs faces, extraire la frontière extérieure, séparer des blocs
superposés, recoller des interfaces maillées indépendamment. Le couplage a
besoin de déplacer fidèlement des grandeurs physiques d'un maillage vers un
autre, avec des propriétés précises selon la grandeur transportée : une
température se moyenne, une masse se conserve. Le post-traitement a besoin de
restreindre l'analyse à une région pertinente --- les cellules situées dans une
sphère et dont la température dépasse un seuil, par exemple --- sans pour autant
matérialiser systématiquement un nouveau maillage à chaque question posée aux
données. Une bibliothèque transversale doit donc traiter ensemble la
topologie, la géométrie et les valeurs, et non pas seulement convertir des
fichiers d'un format à un autre.

L'enjeu organisationnel est aussi important que l'enjeu technique. Lorsque
chaque code réimplémente ses propres utilitaires de maillage, les efforts se
dispersent, les comportements divergent --- notamment aux interfaces entre
domaines --- et les corrections d'erreurs géométriques se répètent. Une
bibliothèque commune, testée une fois, déplace ces efforts vers un lieu
unique et rend les comportements comparables d'une application à l'autre. Tel
est le positionnement de mefikit : une brique d'infrastructure, indépendante
des solveurs, que les codes du département peuvent partager sans adopter un
format de maillage unique ni un environnement d'exécution unique.

## MEDCoupling, référence établie et limites visées

MEDCoupling est la bibliothèque de référence de l'écosystème SALOME et du
format MED. Mature, très largement diffusée et éprouvée dans des contextes
industriels, elle couvre la lecture et l'écriture de maillages et de champs,
les opérations topologiques et géométriques usuelles, et le transfert
conservatif de champs entre maillages. Sa présence historique dans les chaînes
de calcul du département en fait une dépendance structurante : beaucoup
d'outils supposent qu'elle est disponible, et ses fichiers `.med` constituent
un langage d'échange commun. Mefikit lit et écrit les mêmes fichiers et peut
convertir ses maillages vers MEDCoupling en mémoire ; il ne s'agit donc pas de
rompre avec cet héritage, mais de disposer, à côté, d'une implémentation dont
on maîtrise entièrement le code.

Le remplacement progressif d'un outil de cette qualité se justifie par des
besoins précis, et non par une remise en cause de son intérêt : il s'agit de
remplacer un bon logiciel d'il y a vingt ans par un bon logiciel d'aujourd'hui,
construit avec les langages, les outillages et les pratiques actuels. Trois
limites ont motivé le projet. La première est la performance sur les maillages
réels, en particulier les maillages polyédriques issus de générateurs modernes
ou de discrétisations en volumes finis : la préparation d'un transfert
conservatif entre deux tels maillages y est nettement plus lente que les
autres opérations, alors même qu'elle conditionne les couplages répétés. S'y
ajoute un avantage structurel de Rust sur ce point : l'absence de compétition
de données entre fils d'exécution est garantie à la compilation, ce qui rend
la parallélisation des parcours lourds sûre par construction. La deuxième est
l'ergonomie des opérations courantes depuis Python : construire un champ de
mesure, sélectionner des cellules selon un seuil et calculer une moyenne
régionale y exigent un enchaînement d'objets explicites, là où une écriture
symbolique compacte suffit. La troisième est la facilité d'évolution et de
diffusion : les progrès substantiels accomplis dans les dernières années en
génie logiciel --- registres de paquets centralisés, intégration continue
générée, analyse statique systématique, constructions reproductibles ---
bénéficient directement à un projet écrit en Rust, alors qu'ils sont plus
coûteux à mobiliser dans un environnement historiquement fondé sur C++ et des
procédures de construction propres à chaque plateforme. Ajouter une opération
nouvelle, la tester et la livrer sur de nombreuses machines doit coûter peu,
faute de quoi une bibliothèque vieillit avec ses utilisateurs.

L'écart de périmètre entre les deux bibliothèques est réel mais limité, et il
se réduit nettement avec la version 0.8 actuellement en développement. Il
porte, à ce jour, sur des pans spécialisés sans équivalent direct dans
mefikit : les parties les plus avancées de la machinerie de champs, la
cartographie par splines et certains formats d'échange supplémentaires,
notamment ENSIGHT. Sur le socle commun --- lecture et écriture MED,
topologie, géométrie, transferts conservatifs ---, mefikit couvre les
opérations requises par les chaînes actuelles, les étend aux polyèdres, aux
éléments quadratiques, aux coupes et aux maillages mixtes de dimensions
différentes dans un même transfert, et offre un cadre de développement et de
diffusion moins coûteux à maintenir. Sur un point, en revanche, l'outil de
référence reste devant : il gère très correctement la mémoire des gros
tableaux, avec très peu de copies, là où mefikit copie encore les données
lorsqu'elles traversent la frontière vers NumPy ou vers C++, faute de propriété
partagée de la mémoire entre les deux environnements. Ce coût de frontière est
aujourd'hui circonscrit aux échanges avec l'extérieur, les traitements internes
opérant sur des vues des tableaux.

## Périmètre fonctionnel de mefikit

Le périmètre actuel couvre l'ensemble des opérations nécessaires aux trois
contextes décrits plus haut. Le tableau ci-dessous en donne la vue
synthétique ; les sections suivantes en détaillent les choix de conception.

| Domaine | Principales fonctionnalités |
|---|---|
| Entrées-sorties | Lecture et écriture MED (y compris conteneurs multi-maillages), VTK, VTKHDF, CGNS, JSON, YAML ; conversions en mémoire vers MEDCoupling, PyVista et meshio |
| Construction de maillages | Grilles cartésiennes, extrusions droites ou courbes, assemblage de blocs explicites |
| Topologie | Descente dimensionnelle, frontières, voisinages, composantes connexes, fissuration, découpage, polyédrisation et retour, couture d'interfaces non conformes |
| Géométrie | Mesures, centres, normales, transformations rigides et affines, coupes par plan ou par droite, fusion de nœuds, accrochage, superposition booléenne bidimensionnelle et empreinte de maillages |
| Champs et groupes | Champs sur cellules et sur nœuds, scalaires, vectoriels et tensoriels, expressions symboliques évaluées à l'affectation, séries temporelles, groupes nommés |
| Sélections | Filtres géométriques, topologiques et physiques composables, réductions régionales, extraction de sous-maillages |
| Transferts et dérivation | Interpolation constante, pondération par distance inverse, moindres carrés mobiles, transfert conservatif par intersection ; reconstruction de gradients par moindres carrés mobiles |

Deux précisions s'imposent d'emblée. D'une part, mefikit ne choisit pas un
format fédérateur : il lit et écrit plusieurs formats établis et propose des
conversions en mémoire, de sorte que chaque chaîne conserve ses outils ---
générateur de maillage, visualisation, solveur --- et utilise la bibliothèque
comme un point de passage plutôt que comme un guichet unique. D'autre part,
le cœur est écrit en Rust et exposé à la fois à Python, par l'extension
`mefipy` construite avec Maturin, et à C++, par une interface mince adossée au
même cœur. Les applications natives ne sont donc pas contraintes de passer par
Python pour bénéficier des algorithmes.

## Le modèle de données : un maillage, des blocs, des champs

Le type central, `UMesh`, suit une organisation simple et commune aux
bibliothèques de maillage non structuré : un tableau global de coordonnées de
nœuds, et un ensemble de blocs de connectivité, un par type d'élément. Un bloc
régulier stocke une table dense --- par exemple six hexaèdres `HEX8` comme
suite de huit indices de nœuds par cellule --- tandis qu'un bloc polyédrique
stocke une suite plate de nœuds délimitée par des décalages. Un même maillage
peut donc mélanger triangles et quadrilatères, ou volumes et surfaces, sans
dupliquer les coordonnées ni les champs. La figure 1 montre un maillage
volumique entièrement polyédrique, cas de figure fréquent en volumes finis
centrés aux cellules, où chaque cellule compte un nombre variable de faces.

![Maillage volumique polyédrique (cellules `PHED`) et champ associé. La représentation par blocs de mefikit traite ces cellules à nœuds variables sur le même pied que les éléments réguliers.](figs/polyhedral_mesh.png)

À ce squelette géométrique s'attachent deux sortes de données nommées. Les
champs associent un tableau de valeurs --- scalaire, vectoriel ou tensoriel ---
à toutes les entités d'une même dimension topologique : un champ défini sur
les volumes couvre chaque volume, un champ de nœuds couvre chaque nœud
utilisé par la connectivité. Les groupes sont des sous-ensembles nommés
d'entités, librement superposables, destinés aux conditions aux limites, aux
matériaux ou aux régions d'analyse. Cette discipline a une conséquence
pratique : un maillage mixte ne porte pas un champ unique et hétérogène, mais
une famille cohérente de champs par dimension, que les algorithmes parcourent
bloc par bloc, sans conversion préalable.

Le modèle distingue en outre la dimension topologique d'une entité --- sommet,
arête, face, volume --- de la dimension de l'espace ambiant qui la plonge. Une
surface peut ainsi vivre dans l'espace à trois dimensions, et un transfert
peut descendre d'un volume vers une surface, une ligne ou un point dans le
même espace. Cette distinction, loin d'être un raffinement, est celle qui
rend possibles les opérations de coupe, de transfert inter-dimensionnel et
d'extraction de frontières au sein d'un même langage. Enfin, la validité
topologique est posée comme hypothèse explicite : les entités de dimension
inférieure dérivent des entités supérieures, sans éléments orphelins ni
recouvrements illicites. Les outils de descente et de frontière reposent sur
cette hypothèse, et la couverture des champs lus est contrôlée avant
traitement.

# Apports fonctionnels : des algorithmes repensés, pas seulement traduits

## Topologie et géométrie : préparer, recoller, couper

La première famille d'opérations concerne la structure du maillage. La
descente dimensionnelle décompose chaque cellule en ses sous-entités ---
volumes en faces, faces en arêtes --- en une seule traversée ou par étapes
successives ; la frontière ne conserve que les entités extérieures, non
partagées, c'est-à-dire précisément celles qui portent des conditions aux
limites ou des flux. Deux cellules sont voisines lorsqu'elles partagent une
sous-entité, et cette notion fonde à la fois les composantes connexes, qui
isolent les parties du domaine séparées les unes des autres, et la
fissuration, qui dédouble les nœuds le long d'une interface pour rendre deux
domaines indépendants. L'opération inverse existe également : fusionner des
nœuds dupliqués en recâblant la connectivité, sans déplacer le tableau de
coordonnées, ce qui limite les copies. Le découpage régulier divise chaque
cellule sans changer le domaine, et la conversion polyédrique permet le
va-et-vient entre éléments réguliers et éléments à nombre variable de nœuds
que de nombreux générateurs produisent.

La préparation de modèles y gagne des outils peu présents dans les
bibliothèques généralistes. La couture rend conformes des blocs maillés
indépendamment, en découpant les faces d'interface pour les faire coïncider
avec celles de leurs voisines, y compris lorsque les discrétisations
diffèrent. La superposition de maillages bidimensionnels réalise les
opérations booléennes usuelles --- union, intersection, différence, différence
symétrique --- ainsi que l'empreinte, qui raffine un maillage par les arêtes
d'un second sans changer son domaine. La figure 2 illustre ces cinq résultats
sur deux grilles décalées : l'empreinte conserve le domaine du premier
maillage en y insérant les lignes du second, ce qui est exactement
l'opération requise pour imposer une géométrie fine dans un fond grossier.

![Superposition de deux grilles bidimensionnelles décalées : union, intersection, différence, différence symétrique et empreinte dans les deux sens. L'empreinte conserve le domaine tout en raffinant la discrétisation.](figs/overlay_booleens.png)

L'empreinte mérite une mention particulière, car elle a été étendue aux
éléments quadratiques. Le bord d'un élément quadratique (`TRI6`, `TRI7`,
`QUAD8`, `QUAD9`, `QPOLY`) est un arc de cercle passant par ses extrémités et
son nœud médian ; l'intersection d'arcs est calculée exactement, et les
morceaux produits héritent de nœuds médians recalculés sur les cercles
d'origine. La surface courbe est donc conservée à $10^{-12}$ près dans les cas
vérifiés de la documentation, là où une linéarisation transformerait une
frontière courbe en polygone. Les booléens, en revanche, restent réservés au
premier ordre : leur
classification intérieur-extérieur suppose des arêtes droites, et un élément
quadratique passé à un booléen est refusé explicitement plutôt que traité
approximativement. Cette frontière entre ce qui est exact et ce qui est
refusé est une propriété délibérée du projet : mieux vaut une erreur claire
qu'un résultat silencieusement dégradé.

La coupe par un plan ou par une droite complète cet arsenal. Couper un volume
par un plan oblique produit un maillage surfacique polygonal plongé dans
l'espace, et couper par une droite un maillage de segments ; les champs ne
suivent pas automatiquement --- les cellules cibles ne sont pas les cellules
sources --- mais un transfert les y transporte. La figure 3 montre une telle
coupe oblique portant le champ source. S'y ajoutent les
transformations géométriques --- translations, rotations, réflexions,
compositions --- et les extrusions, droites ou courbes, qui construisent des
volumes à partir d'une base bidimensionnelle. Prises ensemble, ces opérations
couvrent la fabrication et la réparation des modèles bien au-delà d'une
simple lecture de fichiers.

![Coupe oblique d'un volume par un plan : le plan de coupe, maillage polygonal plongé en trois dimensions, porte le champ température transféré depuis le volume.](figs/coupe_oblique.png)

## Champs et expressions : décrire le calcul, évaluer à l'affectation

La gestion des champs repose sur un système d'expressions symboliques. Un
champ se décrit par une formule combinant des champs nommés, des constantes
et des primitives géométriques : `X`, `Y`, `Z` pour les composantes du centre
des nœuds d'une cellule, `M` pour sa mesure --- longueur, aire ou volume selon
sa dimension --- `C` pour le centre complet, ou `Normal` pour la normale des
entités de dimension inférieure plongées dans l'espace. Ces formules forment
un arbre que la bibliothèque interprète ; elles supportent les opérations
arithmétiques usuelles, les fonctions élémentaires, le produit scalaire et
matriciel, et la composition libre. Construire une expression ne calcule rien :
elle compose l'arbre. L'évaluation est déclenchée par l'affectation à
`mesh.fields[...]`, qui évalue l'arbre sur le maillage et stocke le champ
résultant, ou explicitement par `mesh.eval(...)`, qui retourne les tableaux
sans les stocker. L'exemple suivant prépare d'abord l'expression, puis
l'affecte :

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
transferts directs.

Les champs de nœuds relèvent du même mécanisme, avec un support différent :
le contexte d'évaluation --- affectation à `node_fields` ou fonction dédiée ---
choisit les nœuds utilisés plutôt que les cellules, sans exiger une syntaxe
distincte. Un champ peut enfin être réécrit localement : affecter une
expression sur une région sélectionnée, ou y substituer la moyenne régionale
courante, revient à formuler la modification plutôt qu'à la coder par
indices. Les séries temporelles, qui associent à un champ une suite d'étapes
datées, complètent le dispositif et vivent dans les mêmes fichiers MED que
les champs eux-mêmes.

## Sélections et groupes : interroger sans matérialiser

Une sélection est un filtre sur les entités du maillage : par type et par
indices, par appartenance à un groupe, par position du centre ou des nœuds ---
boîte, sphère, rectangle, cercle --- ou par seuil sur une expression de champ.
Les filtres se composent par les opérateurs ensemblistes usuels, union,
intersection, différence, complément, et forment eux aussi des expressions
composables, indépendantes d'un maillage particulier : la même sélection peut
être appliquée à plusieurs discrétisations et persiste dans un groupe nommé,
modifiable et interrogeable comme un dictionnaire. Les filtres géométriques
et les seuils sur les champs se combinent librement avec ces opérateurs, ce
qui permet de décrire en une expression une région définie à la fois par sa
forme et par une condition physique.

`mesh.select(...)` retourne une référence à la sélection évaluée sur ce
maillage : l'appartenance des éléments est déterminée, mais aucun nouveau
maillage n'est construit. Les réductions (cardinal, somme, moyenne) s'appliquent
directement à cette référence, et seul `.to_mesh()` matérialise un sous-maillage
autonome lorsque le besoin s'en fait sentir. Le même code ci-dessus se
prolonge ainsi, en combinant un seuil de champ et un filtre géométrique :

```python
sph = mf.sel.sphere([0.5, 0.5, 0.5], 0.3)
chaud_dans_sphere = (mf.Field("T") > 1.25) & sph  # composition booléenne d'expressions
sel = mesh.select(chaud_dans_sphere)  # référence évaluée, pas de nouveau maillage
print(len(sel), sel.sum(mf.M), sel.mean(mf.C))  # cardinal, volume chaud, centre moyen
sub = sel.to_mesh()  # matérialisation seulement si requis
```

Cette discipline change la nature des analyses. Calculer le volume total des
cellules chaudes et leur température moyenne, ou isoler une région sphérique
pour l'extraire en maillage autonome, devient une question posée au maillage
plutôt qu'un programme de filtrage de tableaux. L'exemple complet des «
bulles » de la documentation pousse ce principe jusqu'au bout sur un maillage
d'environ deux millions d'hexaèdres : quinze sphères sont réunies en une
sélection, stockées dans un groupe, fissurées hors de la matrice, séparées en
composantes connexes --- chaque composante est une bulle, éventuellement en
amas --- et leurs volumes sont comparés à la valeur analytique des sphères.
La figure 4 montre le résultat : les bulles isolées, colorées par composante
connexe, dans la boîte hôte.

![Quinze bulles sphériques isolées par sélection, fissuration et composantes connexes sur un maillage d'environ deux millions de cellules. Seules les entités sélectionnées sont matérialisées.](figs/bulles_composantes.png)

L'économie ainsi réalisée est double. En mémoire d'abord : aucune copie du
maillage n'est fabriquée pour répondre à une question régionale. En effort
ensuite : le code utilisateur manipule des régions et des grandeurs physiques
--- volume, centre moyen --- et non des indices par type d'élément. Les groupes,
qui sont des sélections nommées et persistantes, jouent le rôle de l'étiquetage
que les générateurs et les solveurs attachent aux frontières et aux matériaux ;
ils se lisent, se renomment et se modifient en place avec la même syntaxe.

## Transferts et gradients : préparer une fois, appliquer à volonté

Le transfert de champ d'un maillage source vers un maillage cible se ramène,
pour chaque cellule cible, à une combinaison pondérée des cellules sources
contributrices. Ce que les méthodes changent, c'est la manière d'obtenir ces
poids. `ConstantPiecewise` affecte à chaque cellule cible la valeur de la
cellule source contenant son centre : copie fidèle d'un champ constant par
morceaux, adaptée au raffinement et au grossissement, sans conservation. Les
méthodes sans maillage --- pondération par distance inverse sur les centres
sources les plus proches, et moindres carrés mobiles qui reconstruisent une
tendance locale --- remplissent les zones non recouvertes et les nuages de
points sans rapport géométrique avec la source, au prix de propriétés
différentes : la première est une combinaison convexe qui n'extrapole jamais,
la seconde lisse et peut dépasser les valeurs sources hors du domaine.
`ConservativeP0`, enfin, pondère chaque contribution par la mesure
d'intersection des cellules : l'intégrale des grandeurs extensives --- masse,
énergie --- est conservée exactement, et les grandeurs intensives sont
normalisées par la mesure cible, ce qui la rend comparable à une
interpolation.

Le schéma en deux temps est uniforme et constitue le cœur du dispositif.
La préparation --- recherche géométrique des voisines, intersections de
cellules, assemblage des poids épars --- est coûteuse mais effectuée une seule
fois pour un couple de maillages donné. L'application est alors un produit
matrice creuse-vecteur, très rapide, réutilisable pour tout champ et à chaque
pas de temps d'une simulation transitoire ou d'un couplage. L'exemple suivant
le montre sur le cas conservatif, transposant aussi une expression et pas
seulement un nom de champ :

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
le coût dominant et doit être assumé ; la bibliothèque ne le dissimule pas, et
les mesures comparatives ci-dessous distinguent toujours les deux phases.
Ajoutons que les cellules cibles non recouvertes reçoivent une valeur par
défaut explicite --- zéro, ou `NaN` lorsque l'on veut voir les trous plutôt que
les taire --- et que le transfert conservatif descend aussi du volume vers la
surface, la ligne et le point dans le même espace, avec la mesure
d'intersection appropriée à chaque dimension cible.

La reconstruction de gradient partage la même machinerie des moindres carrés
mobiles : l'opérateur est préparé une fois sur les centres sources, puis
appliqué à tout champ scalaire, sur les cellules sources, sur un maillage
cible ou en des points arbitraires, et ses composantes entrent dans le langage
d'expressions ordinaire. Une reconstruction de degré un reproduit exactement
les champs affines --- vérifié à la précision machine dans la documentation ---
tandis que la qualité sur champ lisse dépend du nombre de voisines et du
noyau de distance, meilleurs à l'intérieur du domaine qu'au bord. Un dernier
prolongement mérite d'être cité : le transfert conservatif distribué, où le
maillage parallèle est découpé par rangs de calcul et où seuls les échanges
effectivement nécessaires transitent entre processus. L'opérateur reste
préparé une fois et appliqué localement ; son extension parallèle ne change
ni l'interface ni le résultat, vérifié identique au calcul séquentiel.

# Les bénéfices de Rust : mesure, intégration et pérennité

## Des performances mesurées, pas seulement espérées

Le cœur algorithmique de mefikit est écrit en Rust et exécuté en code natif ;
aucune boucle élémentaire ne repose sur l'interpréteur Python. Cette
architecture, jointe aux structures par blocs et à l'évaluation des expressions
en code compilé, limite les copies internes et les allocations intermédiaires :
les coordonnées et les connectivités restent des tableaux plats, les éléments
sont des vues sans copie construites à la traversée, et les expressions comme
la mesure ou le centre ne sont matérialisées que lorsqu'elles sont évaluées
pour un consommateur --- affectation, réduction ou transfert. Les copies se
concentrent aux frontières avec l'extérieur, lors du passage des données vers
NumPy ou vers C++, faute de propriété partagée de la mémoire entre les
environnements. Mais l'argument
décisif n'est pas architectural, il est métrologique. La documentation publiée
compare les deux bibliothèques sur des géométries strictement identiques,
avec recoupement systématique des résultats --- valeurs transférées concordantes
à $10^{-12}$ près, masses analytiques retrouvées, nombres de faces identiques --- et
des temps médians de plusieurs exécutions. Le tableau suivant en résume les
facteurs d'écart mesurés sur la machine de référence des exemples. Les rapports
sont établis en monothread --- un seul fil d'exécution, des deux côtés --- et
ne créditent donc aucune parallélisation interne : le fil sûr de Rust, qui
interdit les compétitions de données à la compilation, rend au contraire cette
parallélisation exploitable sans risque sur les parcours lourds, au-delà de
ces rapports.

| Opération | Facteur mesuré (MEDCoupling / mefikit) |
|---|---|
| Préparation d'un transfert conservatif bidimensionnel | 1,5 |
| Application du même transfert | 5,7 |
| Préparation d'un transfert conservatif tridimensionnel | 2,8 |
| Application du même transfert | 27 |
| Préparation d'un transfert conservatif polyédrique | 19 |
| Application du même transfert | 29 |
| Fusion de nœuds dupliqués | 1,2 |
| Descente dimensionnelle | 2,1 |
| Superposition bidimensionnelle | 7,3 |
| Fissuration | 8,8 |

La lecture de ce tableau appelle deux remarques. La première est que l'écart
croît avec la difficulté géométrique : sur les maillages mixtes et structurés
quotidiens, mefikit est plus rapide partout mais par des facteurs modestes ;
sur les polyèdres, où l'intersection des cellules domine, la préparation
d'un transfert entre deux maillages de quelques centaines de cellules
polyédriques est 42 fois plus rapide à 100 cellules et 73 fois plus rapide à
400 cellules dans le balayage dédié de la documentation, et l'écart croît avec
la taille. La seconde est que les temps d'application, inférieurs à la
milliseconde dans ces exemples, doivent être lus avec prudence : ils confirment la
séparation préparation-application --- l'application est presque gratuite une
fois la matrice assemblée --- plutôt qu'un ordre de grandeur absolu. La figure 5
rassemble ces facteurs ; les mesures brutes et le protocole complet sont dans
la documentation comparative, reproductibles par les bancs d'essai fournis
avec le projet.

![Rapport des temps MEDCoupling / mefikit par opération, sur géométries identiques et résultats recoupés. Au-dessus de 1, mefikit est plus rapide ; l'écart est maximal sur les transferts conservatifs, notamment polyédriques.](figs/performances_ratio.png)

Il faut enfin situer ces chiffres. Ils proviennent d'une machine et d'une
version données, et les bancs d'essai doivent être rejoués sur le matériel
cible avant toute décision chiffrée. Mais la méthode --- mêmes entrées,
résultats recoupés avant toute comparaison de temps --- est celle qui rend le
chiffre crédible, et le sens des écarts est corroboré par les choix de
structure : parcours directs des tableaux, intersections calculées une fois,
et absence de matérialisations intermédiaires inutiles.

## Une intégration en trois niveaux, sans rupture d'écosystème

L'intégration dans des chaînes hétérogènes repose sur trois niveaux
complémentaires. Le premier est l'entrée-sortie sur disque. Mefikit lit et
écrit MED, VTK et VTU anciens, VTKHDF et CGNS fondés sur HDF5, ainsi que JSON
et YAML, avec des règles explicites par format : champs et groupes sont
conservés là où le format les représente, et les restrictions propres aux
formats fondés sur HDF5 --- champs scalaires seulement en CGNS, dimension
topologique unique pour les champs VTKHDF, géométrie seule pour le VTK
historique --- sont documentées plutôt que subies. Un fichier MED peut en outre
contenir plusieurs maillages nommés, chacun avec ses champs et ses pas de
temps ; ils se lisent et s'écrivent partiellement, par sélection de maillages,
de champs et de pas, sans charger l'intégralité du conteneur ni réécrire le
reste du fichier.

```python
container = mf.MedFile()
container["fluid"] = volumes  # maillage et ses champs
container["solid"] = volumes.boundaries()  # second maillage nommé
container.write("cas.med")
one = mf.MedFile.read_mesh("cas.med", "fluid", {"T": 0})  # un maillage, un pas
```

Le deuxième niveau est l'échange en mémoire. Depuis Python, les coordonnées,
les connectivités et les valeurs de champs circulent sous forme de tableaux
NumPy, avec copie au passage de la frontière --- faute de propriété partagée
de la mémoire entre Rust et Python ---, et un maillage se convertit en une ligne
vers MEDCoupling avec `to_mc()`, vers PyVista pour la visualisation et les
coupes, ou vers meshio pour les formats que ni l'un ni l'autre ne couvrent.
L'utilisateur n'est donc pas enfermé : un code peut produire ses résultats dans
mefikit et les poursuivre dans l'outil de son choix. Le troisième niveau est
l'intégration native. Le cœur Rust est utilisable directement, et une
interface C++ mince, générée par `cxx`, expose construction, validation,
lecture-écriture MED, connectivités, champs, groupes, séries temporelles et
l'opérateur de transfert aux applications compilées, sans qu'elles aient à
embarquer un interpréteur. Cette interface est empaquetée pour les
environnements de calcul intensif par Spack, avec ses propres tests de
construction et de consommation. La logique --- validation, invariants, règles
de repli --- demeure dans le cœur et est partagée par toutes les interfaces ;
les adaptateurs se bornent à convertir les types.

Cette organisation permet une adoption sans point de bascule. Un programme
scientifique utilise l'interface Python ; un outil de pré-traitement consomme
les mêmes algorithmes depuis C++ ; un code de simulation remplace ses
utilitaires internes par le cœur Rust ou par son interface C++, en conservant
ses propres conversions vers ses structures internes. À aucun moment la
diversité des formats et des outils existants n'est remise en cause : mefikit
se place entre eux, comme une bibliothèque de passage et de calcul.

## Cargo et Maturin : la diffusion comme conséquence du choix de langage

Le bénéfice le plus sous-estimé de Rust tient à son outillage. Cargo, le
gestionnaire de tâches et de dépendances du langage, fournit en un seul
outil la compilation, la résolution des dépendances, le verrouillage des
versions par un fichier de verrouillage, les tests, l'analyse statique et la
documentation. Mefikit déclare ses dépendances une fois, de façon
reproductible, et l'intégration continue exécute sur chaque proposition les
mêmes contrôles qui protègent le code : formatage, analyse statique érigée
en erreur, compilation et tests du cœur, tests Python. La couche
supplémentaire qui interdit au cœur de maillage de dépendre des algorithmes
d'application est elle-même vérifiée automatiquement à chaque proposition. Le
projet n'a pas eu à inventer cette discipline : elle vient avec le langage.

La diffusion Python illustre le gain de façon spectaculaire. Le fichier
d'intégration continue de mefikit est généré par `maturin generate-ci github`
--- le fichier présent dans le dépôt porte la mention de régénération --- et
produit, pour chaque étiquette de version, les paquets binaires de la
bibliothèque pour l'ensemble de la matrice des cibles : Linux (variantes glibc
et musl) sur x86-64, x86, ARM64, ARMv7 et PPC64le,
Windows sur x64, x86 et ARM64, macOS sur x86-64 et ARM64, croisés avec les
versions supportées de CPython. Au total, d'après la configuration
d'intégration continue du projet, de l'ordre d'une centaine de configurations
matérielles et logicielles sont construites en parallèle en une vingtaine de
minutes, avec publication automatisée sur PyPI et pièces
jointes à la version publiée. L'effort de maintenance correspondant est, en
pratique, quasi nul : lorsque la matrice doit évoluer, on régénère le fichier
et l'on relance ; aucune procédure de construction sur mesure n'est à
entretenir configuration par configuration, comme c'est le cas pour les extensions
compilées en C++ à matrices de plateformes comparables. C'est un avantage de
génie logiciel autant que de langage : le coût de portage cesse d'être
proportionnel au nombre de plateformes, et la bibliothèque peut être livrée
là où les utilisateurs se trouvent, du poste de travail au calculateur.

Le même raisonnement vaut pour l'écosystème des dépendances. Les
bibliothèques consommées par Rust --- tableaux multidimensionnels, algèbre
linéaire, géométrie robuste, lecture des formats fondés sur HDF5 --- sont
distribuées par le registre central du langage, versionnées et résolues
automatiquement. Le risque de dépendance ne disparaît pas, il change
de nature : il devient explicite, verrouillé et auditable, au lieu de se
disséminer en bibliothèques système attendues par des procédures de
construction locales. Pour une bibliothèque d'infrastructure destinée à durer, cette
propriété pèse autant que la vitesse d'exécution.

## Rust et développement assisté par intelligence artificielle

Le projet mefikit a été développé, pour une part croissante, avec l'aide de
modèles de langage. Ce constat, qui aurait pu être un risque, s'est révélé
être un argument supplémentaire en faveur de Rust, et il convient d'en
expliquer le mécanisme plutôt que de le proclamer. Un modèle qui propose du
code produit des brouillons plausibles mais occasionnellement faux ; la
question est donc de savoir si l'environnement signale ces erreurs tôt,
précisément et à bas coût. Sur ce terrain, Rust est remarquablement adapté :
le compilateur est un oracle déterministe qui statue sur chaque proposition
en quelques secondes, il localise l'erreur dans le type ou l'emprunt fautif,
et l'analyse statique intégrée signale les motifs suspects avant même
l'exécution. Les erreurs les plus fréquentes des brouillons automatiques ---
variable non définie, type confondu entre indice et valeur, accès concurrent
à une donnée mutée --- sont précisément celles que le système de types et
l'emprunt rejettent à la compilation, avec un message exploitable par le
modèle lui-même pour corriger sa proposition suivante.

La boucle de développement qui en résulte est courte et vérifiable plutôt
qu'argumentée. Une proposition de code est soumise au compilateur, puis à
l'analyse statique, puis à la suite de tests du cœur et aux tests Python,
qui couvrent les opérations et leurs cas limites ; les non-conformités sont
soit rejetées par la compilation, soit débusquées par les tests, soit ---
là où ni l'un ni les autres ne suffisent --- par la comparaison aux résultats
de MEDCoupling sur géométries identiques, qui joue le rôle d'oracle indépendant
pour les valeurs numériques. Cette dernière pratique est essentielle : le
compilateur garantit la cohérence structurelle, pas la justesse d'une
formule ; seul le recoupement avec une implémentation de référence et avec
des solutions analytiques établit que le nombre calculé est le bon. Le projet
l'applique systématiquement, et c'est elle qui autorise à lire les mesures de
performance du tableau précédent comme des mesures, non comme des assertions.

L'assistance automatisée a ses limites, précisément identifiées dans la
pratique. Elle excelle à
produire des variantes d'algorithmes connus, à écrire les tests qui les
entourent et à appliquer les raffinements que la compilation suggère ; elle
reste faible à inventer les invariants géométriques d'une opération nouvelle
--- les conditions sous lesquelles une intersection est exacte, un recouvrement
conforme, une reconstruction stable au bord --- et à décider des compromis
d'interface. Ces décisions demeurent humaines et se paient en temps de
conception, d'autant plus nécessaires que le compilateur ne les validera pas.
En revanche, lorsque la conception est arrêtée, le coût de mise en œuvre
vérifiée d'un algorithme déjà borné est sensiblement réduit, et le langage y
contribue par sa verbosité même : ce que Rust exige d'explicite --- propriété
des données, cas d'erreur, vivacité des références --- est précisément ce
qu'un brouillon automatique a le plus tendance à laisser implicite, et le
compilateur le lui renvoie aussitôt. Le choix de Rust, fait pour des raisons
de performance et de robustesse, se trouve ainsi justifié a posteriori par
une seconde propriété, non anticipée : il rend le développement assisté
vérifiable à bas coût.

# Conclusion : adoption progressive et perspectives

## Une migration par substitution locale, non par rupture

Le remplacement de MEDCoupling ne peut pas être un événement unique. Les
chaînes existantes dépendent de la bibliothèque à de multiples endroits, et
chacun n'utilise qu'un sous-ensemble de ses fonctionnalités. La trajectoire
proposée est donc une substitution locale et réversible, en trois temps.
D'abord, un inventaire des usages réels dans chaque application --- opérations
effectivement appelées, formats lus, hypothèses tacites sur les éléments ---
permet d'établir la couverture de mefikit et les écarts restants. Ensuite,
chaque opération substituée est validée par recoupement : mêmes entrées,
résultats comparés à la référence et, lorsque c'est possible, à une valeur
analytique, avant toute comparaison de temps. Enfin, la bascule se fait
fonction par fonction, en conservant les passerelles --- conversion vers
MEDCoupling en mémoire, formats de fichiers identiques --- pour les zones non
encore migrées.

Cette méthode a l'avantage de transformer une croyance en un programme de
vérification. Là où le recoupement réussit, la substitution est un fait
mesuré ; là où il échoue, l'écart est localisé et peut être traité avant
qu'il ne devienne un incident en production. Les comparaisons publiées avec
le projet donnent le ton : construction d'une même grille, ensembles de
faces de comptage identique après descente, fusion de nœuds produisant les
mêmes nœuds utilisés, empreinte conservant l'aire unité, transferts
conservatifs concordant à quelques $10^{-15}$ près sur des maillages structurés comme
polyédriques. Aucune de ces vérifications ne prouve l'équivalence générale
des deux bibliothèques ; ensemble, elles établissent l'équivalence sur le
périmètre migré, qui est la seule définition utile d'une migration.

## Périmètre restant et conditions de validité

Le périmètre restant par rapport à MEDCoupling tient aux pans spécialisés
nommés plus haut --- parties avancées de la machinerie de champs, cartographie
par splines, formats supplémentaires tels ENSIGHT --- que la version 0.8 en
développement réduit encore. Plusieurs algorithmes portent des hypothèses
explicites, documentées au même endroit que les fonctionnalités : le
transfert conservatif suppose des cellules de premier ordre et convexes ---
les cas quadratiques et non convexes relèvent d'autres opérateurs ou sont
refusés --- les booléens de superposition sont réservés au premier ordre,
l'empreinte quadratique traite exactement les arcs mais pas les trous fermés
dans une cellule, et la reconstruction de gradient par moindres carrés
mobiles exige un voisinage de pleine dimension et rend alors un gradient nul,
plutôt qu'une erreur, sur une surface plongée. Les méthodes
sans maillage peuvent extrapoler hors du domaine source, et la valeur
attribuée aux cellules non recouvertes est un choix de l'appelant.

Cette précision des conditions de validité est un atout pour l'adoption en
production : une bibliothèque d'infrastructure gagne à refuser nettement ce
qu'elle ne traite pas exactement plutôt qu'à produire une approximation
silencieuse, l'appelant conservant la maîtrise du compromis et les tests
verrouillant le comportement sur les cas limites connus. La bibliothèque
s'étend au rythme des besoins réels --- nouveaux algorithmes, nouveaux
formats, parallélisation --- dans le même cadre de validation, ce qui permet
une migration conduite périmètre par périmètre, avec des gains de performance
et une interface plus simple à prendre en main dès les premières substitutions.

## Perspectives : polyèdres, quadratique et calcul parallèle

Trois directions structurent la suite du projet, toutes dans le prolongement
des choix décrits. La première est l'assimilation complète des maillages
réels : polyèdres à connectivité variable, éléments quadratiques et leurs
bords courbes, maillages mixtes combinant dimensions et types dans un même
transfert. L'empreinte quadratique exacte sur arcs de cercle et le transfert
conservatif inter-dimensionnel --- du volume vers la surface, la ligne et le
point --- montrent la voie : chaque extension est bornée par une condition de
validité énoncée et testée, plutôt que généralisée par approximation. La
seconde direction est le calcul parallèle. Le transfert conservatif
distribué, préparé une fois et appliqué localement sur des maillages
partitionnés entre processus, échange uniquement les valeurs source nécessaires ;
les mêmes opérateurs servent en séquentiel sur poste de travail et en
parallèle sur calculateur, sans changer d'interface pour l'utilisateur. La
troisième est la consolidation des interfaces natives : l'extension du
cœur C++ vers les usages des codes compilés, son empaquetage Spack pour les
plateformes de calcul intensif, et la poursuite des formats établis au rythme
des besoins --- chaque format ajouté étant assorti de ses règles explicites de
conservation des champs et des groupes.

Le critère de réussite de ces perspectives est concret : chaque fonction
migrée l'est avec une équivalence vérifiée, un coût mesuré et une maintenance
soutenable, sur une interface volontairement courte et régulière. C'est à ce
prix que la bibliothèque peut devenir durablement la brique commune de
manipulation des maillages pour les codes du département.

Ses apports ne
tiennent pas à un seul choix, mais à un faisceau cohérent : une représentation
des maillages par blocs qui traite à l'égal éléments réguliers, polyèdres et
dimensions mélangées ; des champs décrits par des expressions symboliques,
évaluées à l'affectation ou à la demande, plutôt que par des tableaux manipulés
à la main ; des sélections composables
et des groupes qui font d'une question régionale une expression plutôt qu'un
programme ; et des opérateurs de transfert et de gradient dont la préparation
géométrique, coûteuse, est acquittée une fois et réutilisée pour chaque champ
et chaque pas de temps. À ces choix de conception s'ajoutent des extensions
que l'outil de référence ne couvre pas au même niveau --- empreinte sur
éléments quadratiques à arcs exacts, couture d'interfaces non conformes,
coupes obliques, transfert conservatif descendant en dimension --- chacune
bornée par des conditions de validité explicites.

La réécriture en Rust se justifie alors à trois titres que les mesures
étayent. Les performances, comparées sur géométries identiques et résultats
recoupés, sont supérieures sur toutes les opérations du quotidien et très
nettement sur les transferts polyédriques. L'intégration est triple --- Python
et NumPy, conversions vers les outils existants, interface C++ empaquetée pour
le calcul intensif --- de sorte qu'aucune chaîne n'a à choisir
entre adopter la bibliothèque et conserver son environnement. Enfin, Cargo
et Maturin rendent la diffusion ordinaire : une centaine de configurations
construites en une vingtaine de minutes par une intégration continue générée,
et un effort de maintenance de la matrice de diffusion pratiquement nul. À
ces titres s'en ajoute un quatrième, venu a posteriori : le compilateur strict
et l'analyse statique du langage font du développement assisté par modèles de
langage une pratique vérifiable à bas coût, le compilateur rejetant tôt les
propositions structurellement incohérentes et les tests ainsi que le
recoupement avec la référence statuant sur la justesse numérique.

L'enjeu dépasse ainsi le remplacement d'une dépendance. Il s'agit de disposer,
pour la manipulation des maillages et des champs, d'une infrastructure commune,
maîtrisée de bout en bout --- algorithmes, tests, diffusion --- que les codes du
département peuvent partager et faire évoluer sans réimplémenter chacun ses
propres utilitaires. Mefikit offre cette infrastructure sur un périmètre
vérifié, avec une trajectoire de migration explicite depuis l'existant.
C'est à la condition de cette discipline --- périmètre par périmètre,
équivalence mesurée --- qu'elle peut tenir durablement le rôle que
MEDCoupling joue aujourd'hui, avec des performances meilleures, une gestion
logicielle moderne et une interface plus simple à prendre en main.

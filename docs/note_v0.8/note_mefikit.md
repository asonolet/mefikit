---
title: "Mefikit : manipulation des maillages et des champs pour les codes de simulation"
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
--- représentation par blocs, expressions symboliques composables, sélections composables,
opérateurs de transfert préparés une fois puis appliqués à volonté --- répondent
à des besoins récurrents et mesurables, et pas seulement à une préférence
d'outillage. Troisièmement, Rust apporte, au-delà de la vitesse d'exécution,
une discipline de compilation et un écosystème de diffusion (Cargo, Maturin)
qui réduisent durablement le coût de maintenance du projet, y compris lorsque
le développement est assisté par des modèles de langage. Chacun de ces points
est étayé, dans la suite, par des exemples et par des mesures effectuées sur
des géométries identiques des deux côtés.

## Les trois étapes d'une chaîne de simulation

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
transportée --- une température se moyenne, une masse se conserve. La
troisième est le post-traitement : extraire des régions pertinentes, calculer
des intégrales, des moyennes ou des extrema sur des critères géométriques ou
physiques, préparer des sous-maillages pour la visualisation ou pour un calcul
ultérieur, et suivre l'évolution temporelle des champs.

Ces trois étapes partagent une même matière --- nœuds, connectivités,
entités de dimensions différentes, tableaux de valeurs attachés à ces
entités --- et des besoins communs aux disciplines du département. Elles
diffèrent par l'opération dominante : modifier en amont, transporter pendant
le calcul, interroger en aval. Une bibliothèque transversale doit donc
traiter ensemble la topologie, la géométrie et les valeurs, et non seulement
convertir des fichiers d'un format à un autre. L'enjeu est aussi organisationnel :
lorsque chaque code réimplémente ses utilitaires de maillage, les efforts se
dispersent, les comportements divergent aux interfaces et les corrections
géométriques se répètent ; une bibliothèque commune, testée une fois, déplace
ces efforts vers un lieu unique et rend les comportements comparables d'une
application à l'autre.

## MEDCoupling, référence établie, et les limites qui motivent mefikit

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
on maîtrise entièrement le code. Le remplacement progressif d'un outil de
cette qualité se justifie par des besoins précis, et non par une remise en
cause de son intérêt : il s'agit de remplacer un bon logiciel d'il y a vingt
ans par un bon logiciel d'aujourd'hui, construit avec les langages, les
outillages et les pratiques actuels.

Trois limites ont motivé le projet. La première est la performance sur les
maillages réels, en particulier les maillages polyédriques issus de générateurs
modernes ou de discrétisations en volumes finis : la préparation d'un transfert
conservatif entre deux tels maillages y est nettement plus lente que les autres
opérations, alors même qu'elle conditionne les couplages répétés. S'y ajoute
un avantage structurel de Rust sur ce point : l'absence de compétition de
données entre fils d'exécution est garantie à la compilation, ce qui rend la
parallélisation des parcours lourds sûre par construction. La deuxième est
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

## Positionnement et périmètre : toutes les étapes, sans se substituer aux solveurs ni aux générateurs

Mefikit s'adresse aux trois étapes de la chaîne : la préparation des maillages
(construction, topologie, géométrie), le couplage (transferts de champs entre
discrétisations, y compris en calcul distribué) et le post-traitement
(sélections, réductions, extractions, séries temporelles). Cette transversalité
en borne aussi le périmètre, et il importe de l'énoncer nettement. Mefikit ne
réalise pas la simulation elle-même : aucun solveur n'y est intégré, et les
codes de calcul conservent la responsabilité de la physique discrétisée, des
schémas et des couplages modèles. Mefikit ne génère pas non plus de maillages
tétraédriques : la génération de maillages non structurés, en particulier
tétraédriques, relève des générateurs dédiés, dont mefikit reçoit les fichiers
et prépare les résultats. Enfin, mefikit ne choisit pas un format fédérateur
ni ne remplace les outils de visualisation : il lit et écrit plusieurs formats
établis et propose des conversions en mémoire, de sorte que chaque chaîne
conserve ses outils --- générateur, solveur, visualisation --- et utilise la
bibliothèque comme un point de passage et de calcul plutôt que comme un guichet
unique.

Le périmètre fonctionnel actuel couvre la construction de grilles cartésiennes
et les extrusions ; la topologie (descente dimensionnelle, frontières,
voisinages, composantes connexes, fissuration, découpage, polyédrisation,
couture d'interfaces non conformes) ; la géométrie (mesures, centres, normales,
transformations, coupes, fusion de nœuds, accrochage, superposition booléenne
bidimensionnelle et empreinte de maillages) ; les champs sur cellules et sur
nœuds, scalaires, vectoriels et tensoriels, leurs expressions symboliques et
leurs séries temporelles ; les sélections et les groupes ; les transferts de
champs et la reconstruction de gradients ; et les entrées-sorties MED, VTK,
VTKHDF, CGNS, JSON et YAML. La deuxième partie détaille ces fonctionnalités
et leurs performances mesurées ; la troisième décrit le cadre de génie
logiciel qui les porte.

## Le modèle de données : un maillage, des blocs, des champs et des groupes

Le type central, `UMesh`, suit une organisation simple et commune aux
bibliothèques de maillage non structuré : un tableau global de coordonnées de
nœuds, et un ensemble de blocs de connectivité, un par type d'élément. Un bloc
régulier stocke une table dense --- par exemple six hexaèdres `HEX8` comme
suite de huit indices de nœuds par cellule --- tandis qu'un bloc polyédrique
stocke une suite plate de nœuds délimitée par des décalages. Un même maillage
peut donc mélanger triangles et quadrilatères, ou volumes et surfaces, sans
dupliquer les coordonnées ni les champs. La figure ci-dessous montre un
maillage volumique entièrement polyédrique, cas de figure fréquent en volumes
finis centrés aux cellules, où chaque cellule compte un nombre variable de
faces.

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
cette hypothèse, et la couverture des champs lus est contrôlée avant traitement.

# Fonctionnalités et algorithmes

## Construction, topologie et géométrie : préparer et réparer les maillages

La préparation d'un modèle commence par la construction : grilles cartésiennes
en un appel, extrusions droites ou courbes d'une base bidimensionnelle vers le
volume, assemblage de blocs explicites à partir de coordonnées et de
connectivités fournies par un générateur externe. Sur cette base s'appliquent
les opérations de structure. La descente dimensionnelle décompose chaque
cellule en ses sous-entités --- volumes en faces, faces en arêtes --- en une
seule traversée ou par étapes successives ; la frontière ne conserve que les
entités extérieures, non partagées, c'est-à-dire précisément celles qui portent
des conditions aux limites ou des flux. Deux cellules sont voisines
lorsqu'elles partagent une sous-entité, et cette notion fonde à la fois les
composantes connexes, qui isolent les parties du domaine séparées les unes des
autres, et la fissuration, qui dédouble les nœuds le long d'une interface pour
rendre deux domaines indépendants. L'opération inverse existe également :
fusionner des nœuds dupliqués en recâblant la connectivité, sans déplacer le
tableau de coordonnées, ce qui limite les copies. Le découpage régulier divise
chaque cellule sans changer le domaine, et la conversion polyédrique permet le
va-et-vient entre éléments réguliers et éléments à nombre variable de nœuds
que de nombreux générateurs produisent.

La préparation de modèles complexes y gagne des outils peu présents dans les
bibliothèques généralistes. La couture rend conformes des blocs maillés
indépendamment, en découpant les faces d'interface pour les faire coïncider
avec celles de leurs voisines, y compris lorsque les discrétisations
diffèrent. La superposition de maillages bidimensionnels réalise les
opérations booléennes usuelles --- union, intersection, différence, différence
symétrique --- ainsi que l'empreinte, qui raffine un maillage par les arêtes
d'un second sans changer son domaine, exactement l'opération requise pour
imposer une géométrie fine dans un fond grossier. La figure ci-dessous
illustre ces cinq résultats sur deux grilles décalées.

![Superposition de deux grilles bidimensionnelles décalées : union, intersection, différence, différence symétrique et empreinte dans les deux sens. L'empreinte conserve le domaine tout en raffinant la discrétisation.](figs/overlay_booleens.png)

L'empreinte mérite une mention particulière, car elle a été étendue aux
éléments quadratiques. Le bord d'un élément quadratique (`TRI6`, `TRI7`,
`QUAD8`, `QUAD9`, `QPOLY`) est un arc de cercle passant par ses extrémités et
son nœud médian ; l'intersection d'arcs est calculée exactement, et les
morceaux produits héritent de nœuds médians recalculés sur les cercles
d'origine. La surface courbe est donc conservée à $10^{-12}$ près dans les cas
vérifiés de la documentation, là où une linéarisation transformerait une
frontière courbe en polygone. Les booléens, en revanche, restent réservés au
premier ordre : leur classification intérieur-extérieur suppose des arêtes
droites, et un élément quadratique passé à un booléen est refusé explicitement
plutôt que traité approximativement. Mieux vaut une erreur claire qu'un résultat
silencieusement dégradé : cette frontière entre ce qui est exact et ce qui est
refusé est une propriété délibérée du projet, et elle s'applique aussi à la
superposition de surfaces en trois dimensions, qui imprime deux surfaces
coïncidentes l'une dans l'autre pour les rendre mutuellement conformes sur
leur recouvrement. La coupe par un plan ou par une droite complète cet
arsenal : couper un volume par un plan oblique produit un maillage surfacique
polygonal plongé dans l'espace, et les champs y sont ensuite transportés par
un transfert, les cellules cibles n'étant pas les cellules sources. S'y
ajoutent les transformations géométriques --- translations, rotations,
réflexions, compositions --- et l'accrochage géométrique de nœuds sur des
entités de référence.

Sur ces opérations de préparation, les mesures comparatives à MEDCoupling
(voir le protocole en fin de partie) donnent, en monothread et sur géométries
identiques, des facteurs de vitesse de 1,2 pour la fusion de nœuds, 2,1 pour
la descente dimensionnelle, 7,3 pour la superposition bidimensionnelle et
8,8 pour la fissuration. L'écart le plus modeste concerne la fusion de nœuds,
opération déjà très efficace des deux côtés ; il croît dès que l'opération
combine recherche géométrique et réécriture de connectivités.

## Champs, expressions, sélections et groupes : interroger et transformer les données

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
transferts directs. Les champs de nœuds relèvent du même mécanisme, avec un
support différent : le contexte d'évaluation --- affectation à `node_fields`
ou fonction dédiée --- choisit les nœuds utilisés plutôt que les cellules,
sans exiger une syntaxe distincte. Un champ peut enfin être réécrit
localement : affecter une expression sur une région sélectionnée, ou y
substituer la moyenne régionale courante, revient à formuler la modification
plutôt qu'à la coder par indices.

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
forme et par une condition physique. `mesh.select(...)` retourne une référence
à la sélection évaluée sur ce maillage : l'appartenance des éléments est
déterminée, mais aucun nouveau maillage n'est construit. Les réductions
(cardinal, somme, moyenne) s'appliquent directement à cette référence, et seul
`.to_mesh()` matérialise un sous-maillage autonome lorsque le besoin s'en fait
sentir :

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
Aucune copie du maillage n'est fabriquée pour répondre à une question
régionale ; seule l'extraction matérialise le sous-ensemble.

![Quinze bulles sphériques isolées par sélection, fissuration et composantes connexes sur un maillage d'environ deux millions de cellules. Seules les entités sélectionnées sont matérialisées.](figs/bulles_composantes.png)

## Transferts, gradients et couplage : déplacer les champs entre discrétisations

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
normalisées par la mesure cible, ce qui la rend comparable à une interpolation.

Le schéma en deux temps est uniforme et constitue le cœur du dispositif.
La préparation --- recherche géométrique des voisines, intersections de
cellules, assemblage des poids épars --- est coûteuse mais effectuée une seule
fois pour un couple de maillages donné. L'application est alors un produit
matrice creuse-vecteur, très rapide, réutilisable pour tout champ et à chaque
pas de temps d'une simulation transitoire ou d'un couplage. L'exemple suivant
le montre sur le cas conservatif, transposant aussi une expression et pas
seulement un nom de champ --- l'affectation évalue l'application au maillage
cible :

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
Ajoutons que les cellules cibles non recouvertes reçoivent une valeur par
défaut explicite --- zéro, ou `NaN` lorsque l'on veut voir les trous plutôt que
les taire --- et que le transfert conservatif descend aussi du volume vers la
surface, la ligne et le point dans le même espace, avec la mesure
d'intersection appropriée à chaque dimension cible. La coupe oblique de la
figure ci-dessous illustre ce dernier usage : le plan de coupe, maillage
polygonal plongé en trois dimensions, porte le champ température transféré
depuis le volume.

![Coupe oblique d'un volume par un plan : le plan de coupe, maillage polygonal plongé en trois dimensions, porte le champ température transféré depuis le volume.](figs/coupe_oblique.png)

La reconstruction de gradient partage la même machinerie des moindres carrés
mobiles : l'opérateur est préparé une fois sur les centres sources, puis
appliqué à tout champ scalaire, sur les cellules sources, sur un maillage
cible ou en des points arbitraires, et ses composantes entrent dans le langage
d'expressions ordinaire. Une reconstruction de degré un reproduit exactement
les champs affines --- vérifié à la précision machine dans la documentation ---
tandis que la qualité sur champ lisse dépend du nombre de voisines et du
noyau de distance, meilleurs à l'intérieur du domaine qu'au bord. Un dernier
prolongement mérite d'être cité : le transfert conservatif distribué, où le
maillage parallèle est découpé par processus et où seuls les échanges
effectivement nécessaires transitent entre processus. L'opérateur reste
préparé une fois et appliqué localement ; son extension parallèle ne change
ni l'interface ni le résultat, vérifié identique au calcul séquentiel.

Les rapports de performance des transferts conservatifs, établis en monothread
sur géométries identiques avec recoupement systématique des résultats
(valeurs concordantes à $10^{-12}$ près, masses analytiques retrouvées),
sont de 1,5 en préparation et 5,7 en application en bidimensionnel, de 2,8 et
27 en tridimensionnel structuré, et de 19 et 29 sur maillages polyédriques.
Sur ces derniers, la préparation croît fortement avec la taille : dans le
balayage dédié de la documentation, elle est 42 fois plus rapide à 100
cellules et 73 fois plus rapide à 400 cellules, l'écart grandissant avec le
nombre de cellules. Les temps d'application, inférieurs à la milliseconde dans
ces exemples, doivent être lus avec prudence : ils confirment la séparation
préparation-application --- l'application est presque gratuite une fois la
matrice assemblée --- plutôt qu'un ordre de grandeur absolu. La figure
ci-dessous rassemble ces facteurs ; les mesures brutes et le protocole complet
sont dans la documentation comparative, reproductibles par les bancs d'essai
fournis avec le projet.

![Rapport des temps MEDCoupling / mefikit par opération, sur géométries identiques et résultats recoupés. Au-dessus de 1, mefikit est plus rapide ; l'écart est maximal sur les transferts conservatifs, notamment polyédriques.](figs/performances_ratio.png)

Il faut situer ces chiffres : ils proviennent d'une machine et d'une version
données, et les bancs d'essai doivent être rejoués sur le matériel cible
avant toute décision chiffrée. Mais la méthode --- mêmes entrées, résultats
recoupés avant toute comparaison de temps --- est celle qui rend le chiffre
crédible, et le sens des écarts est corroboré par les choix de structure :
parcours directs des tableaux, intersections calculées une fois, et absence
de matérialisations intermédiaires inutiles. Le fil sûr de Rust permet en
outre de paralléliser certains de ces parcours sans risque de compétition de
données, au-delà des rapports monothread ci-dessus.

## Entrées-sorties : formats, conteneurs et séries temporelles

Mefikit lit et écrit MED, VTK et VTU anciens, VTKHDF et CGNS fondés sur HDF5,
ainsi que JSON et YAML, avec des règles explicites par format : champs et
groupes sont conservés là où le format les représente, et les restrictions
propres aux formats fondés sur HDF5 --- champs scalaires seulement en CGNS,
dimension topologique unique pour les champs VTKHDF, géométrie seule pour le
VTK historique --- sont documentées plutôt que subies. Un fichier MED peut en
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

Les séries temporelles, qui associent à un champ une suite d'étapes datées,
vivent dans les mêmes fichiers MED que les champs eux-mêmes, avec lecture
sélective d'un pas ou du dernier pas disponible. Cette prise en charge bornée
et explicite des formats est cohérente avec le positionnement de la première
partie : mefikit manipule les maillages et les champs dans les formats des
chaînes existantes, sans imposer le sien.

# Génie logiciel : Rust, interfaces, diffusion et fiabilité

## Un logiciel libre, comme son prédécesseur

Mefikit est un logiciel libre, publié sous licence MIT ou Apache 2.0 au choix
de l'utilisateur, développé publiquement sur GitHub --- comme MEDCoupling dans
l'écosystème SALOME. Ce n'est pas un détail juridique : une bibliothèque
d'infrastructure, destinée à être partagée par de nombreux codes pendant de
longues années, doit pouvoir être auditée, reprise et redistribuée sans
dépendance à un éditeur unique. La licence permissive adoptée autorise
l'usage industriel comme la redistribution, et le développement ouvert rend
le code, les tests et l'historique des décisions inspectables par tous les
utilisateurs. C'est dans ce cadre que la bibliothèque est maintenue :
versions numérotées, journal des changements tenu automatiquement à chaque
version, documentation et exemples publics.

## Un cœur Rust, des interfaces fines et une couche Python idiomatique

L'architecture sépare nettement le cœur algorithmique de ses interfaces. Le
cœur est la bibliothèque Rust `mefikit`, structurée en deux couches : une
couche de données de maillage, qui ne dépend d'aucun algorithme, et une
couche d'outils --- expressions de champs, transferts, mesures, sélections,
géométrie --- implémentée au-dessus d'elle. Cette discipline est vérifiée
automatiquement à chaque proposition de modification. Les interfaces ne
contiennent pas de logique métier : elles convertissent les types,
effectuent l'analyse des arguments propre à chaque langage et traduisent les
erreurs, puis délèguent au cœur commun. Validation, invariants et règles de
repli vivent donc une seule fois, dans le cœur, et sont partagés par toutes
les interfaces.

La couche Python est idiomatique, au sens où elle épouse les usages de
l'écosystème scientifique plutôt que de les transposer depuis C++ : les champs
et les groupes sont des collections nommées accessibles par crochets, les
expressions de champs se composent avec les opérateurs usuels et s'évaluent
à l'affectation, les sélections se combinent par les opérateurs ensemblistes,
et les tableaux circulent sous forme NumPy. L'utilisateur écrit des régions
et des grandeurs physiques --- volume chaud, température moyenne --- plutôt
que des indices par type d'élément. L'interface C++, générée avec `cxx`,
expose construction, validation, lecture-écriture MED, connectivités, champs,
groupes, séries temporelles et l'opérateur de transfert aux applications
compilées, sans qu'elles aient à embarquer un interpréteur ; elle est
empaquetée pour les environnements de calcul intensif par Spack, avec ses
propres tests de construction et de consommation. Les applications natives
peuvent aussi utiliser directement la bibliothèque Rust.

## Interopérabilité avec l'écosystème scientifique

L'intégration dans un environnement logiciel hétérogène repose sur la
diversité des formats et des conversions en mémoire, détaillées dans la
partie précédente. Un maillage mefikit se convertit en une ligne vers
MEDCoupling avec `to_mc()`, vers PyVista pour la visualisation et les coupes,
ou vers meshio pour les formats que ni l'un ni l'autre ne couvrent ; les
coordonnées, connectivités et valeurs de champs circulent sous forme de
tableaux NumPy, avec copie au passage de la frontière --- faute de propriété
partagée de la mémoire entre Rust et Python. L'utilisateur n'est donc pas
enfermé : un code peut produire ses résultats dans mefikit et les poursuivre
dans l'outil de son choix, et réciproquement importer des données produites
ailleurs. Cette organisation permet une adoption sans point de bascule : un
programme scientifique utilise l'interface Python, un outil de
pré-traitement consomme les mêmes algorithmes depuis C++, un code de simulation
remplace ses utilitaires internes par le cœur Rust ou par son interface C++,
en conservant ses propres conversions vers ses structures internes.

## Diffusion automatisée : crates.io, PyPI, wheels et documentation

Le bénéfice le plus sous-estimé de Rust tient à son outillage. Cargo, le
gestionnaire de tâches et de dépendances du langage, fournit en un seul outil
la compilation, la résolution des dépendances, le verrouillage des versions
par un fichier de verrouillage, les tests, l'analyse statique et la
documentation. Les dépendances sont déclarées une fois, de façon
reproductible, et l'intégration continue exécute sur chaque proposition les
mêmes contrôles qui protègent le code : formatage, analyse statique érigée
en erreur, compilation et tests du cœur, tests Python. La couche
supplémentaire qui interdit au cœur de maillage de dépendre des algorithmes
d'application est elle-même vérifiée automatiquement à chaque proposition. Le
projet n'a pas eu à inventer cette discipline : elle vient avec le langage.

La diffusion est entièrement automatisée à partir d'une étiquette de version.
Le fichier d'intégration continue de mefikit est généré par
`maturin generate-ci github` --- le fichier présent dans le dépôt porte la
mention de régénération --- et produit, pour chaque version, les paquets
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
calculateur.

## Fiabilité : mémoire, fils d'exécution, comportement indéfini, et développement assisté

Le choix de Rust apporte des garanties qui portent directement sur les
propriétés critiques d'une bibliothèque de calcul. Son système de propriété et
d'emprunts interdit à la compilation les erreurs de gestion mémoire --- accès
après libération, doubles libérations, dépassements --- sans ramasse-miettes
ni pauses imprévisibles. Le même système garantit l'absence de compétition de
données entre fils d'exécution : un programme accepté peut partager des
données entre fils, travailler en parallèle, sans qu'aucune écriture concurrente
ne corrompe silencieusement un résultat --- propriété décisive pour les
parcours parallèles sur de grands maillages. Le code sûr de Rust ne peut pas
produire de comportement indéfini : les débordements, les accès invalides et
les lectures non initialisées sont rejetés à la compilation ou convertis en
erreurs contrôlées à l'exécution. Enfin, le système de types exprime les
invariants structurels --- dimension topologique, types d'éléments, familles
de champs --- et détecte les incohérences dès la compilation. Ces garanties
ne remplacent pas les tests numériques, qui restent indispensables, mais elles
éliminent toute une classe de défauts que les tests ne peuvent qu'échantillonner.

Le projet a été développé, pour une part croissante, avec l'aide de modèles
de langage. Ce constat illustre un second bénéfice de l'environnement Rust :
le compilateur y joue le rôle d'un oracle déterministe et rapide. Chaque
proposition de code y est statuée en quelques secondes, l'erreur y est
localisée dans le type ou l'emprunt fautif, et l'analyse statique signale les
motifs suspects avant l'exécution. Les erreurs les plus fréquentes des
brouillons automatiques --- variable non définie, type confondu entre indice
et valeur, accès concurrent à une donnée mutée --- sont précisément celles
que le système de types et l'emprunt rejettent à la compilation, avec un
message exploitable par le modèle lui-même pour corriger sa proposition
suivante. La boucle de développement qui en résulte est courte et vérifiable :
compilateur, analyse statique érigée en erreur, suite de tests du cœur et
tests Python, puis --- là où ni les uns ni les autres ne suffisent ---
recoupement avec les résultats de MEDCoupling sur géométries identiques et
avec des solutions analytiques, qui établissent la justesse des valeurs
calculées là où le compilateur ne garantit que la cohérence structurelle.
L'assistance automatisée a ses limites, précisément identifiées dans la
pratique : elle excelle à produire des variantes d'algorithmes connus, à
écrire les tests qui les entourent et à appliquer les raffinements que la
compilation suggère ; elle reste faible à inventer les invariants
géométriques d'une opération nouvelle --- les conditions sous lesquelles une
intersection est exacte, un recouvrement conforme, une reconstruction stable
au bord --- et à décider des compromis d'interface. Ces décisions demeurent
humaines. En revanche, lorsque la conception est arrêtée, le coût de mise en
œuvre vérifiée d'un algorithme déjà borné est sensiblement réduit, et le
langage y contribue par sa verbosité même : ce que Rust exige d'explicite ---
propriété des données, cas d'erreur, vivacité des références --- est
précisément ce qu'un brouillon automatique a tendance à laisser implicite, et
le compilateur le lui renvoie aussitôt.

# Conclusion et perspectives

Mefikit reprend progressivement le rôle de MEDCoupling dans les chaînes de
simulation, à toutes les étapes --- préparation, couplage, post-traitement ---
sans se substituer aux solveurs ni aux générateurs de maillages. Ses apports
tiennent à un faisceau cohérent plutôt qu'à un choix unique : une représentation
des maillages par blocs qui traite à l'égal éléments réguliers, polyèdres et
dimensions mélangées ; des champs décrits par des expressions symboliques,
évaluées à l'affectation ou à la demande, plutôt que par des tableaux manipulés
à la main ; des sélections composables et des groupes qui font d'une question
régionale une expression plutôt qu'un programme ; et des opérateurs de transfert
et de gradient dont la préparation géométrique, coûteuse, est acquittée une
fois et réutilisée pour chaque champ et chaque pas de temps. À ces choix de
conception s'ajoutent des extensions que l'outil de référence ne couvre pas au
même niveau --- empreinte sur éléments quadratiques à arcs exacts, couture
d'interfaces non conformes, coupes obliques, transfert conservatif descendant
en dimension --- chacune bornée par des conditions de validité explicites.

## Acquis présents

Plusieurs points souvent présentés comme des perspectives sont en réalité des
acquis de la version actuelle. Les maillages polyédriques sont représentés et
traités nativement, et c'est sur eux que l'avance de performance est la plus
nette. Les intersections quadratiques sont exactes, arcs de cercle compris,
dans l'empreinte de maillages bidimensionnels. Certains algorithmes lourds
sont déjà parallélisés en fil sûr, et le transfert conservatif existe en
version distribuée pour le calcul réparti. La diffusion automatisée --- une
centaine de configurations de paquets binaires en une vingtaine de minutes,
package Rust sur crates.io, documentation en ligne --- est en service, de
même que la couche Python idiomatique et les conversions vers MEDCoupling,
PyVista et meshio. Tous ces points ont été mesurés ou vérifiés sur des cas
repérables dans la documentation publiée avec le projet.

## Perspectives

Les perspectives portent sur l'intégration et sur l'extension du périmètre,
plutôt que sur ces acquis. La première est l'intégration dans les codes
existants : le code de simulation TRUST, au travers de l'interface C++ et de
son empaquetage Spack, les chaînes de pré-traitement de neutronique, et à terme
la plateforme SALOME, dont mefikit partagerait alors le format MED natif tout
en apportant ses algorithmes propres. La deuxième est la montée en charge sur
les environnements de calcul haute performance : le transfert distribué
existant est une première brique, à étendre aux autres opérations lourdes et
aux entrées-sorties parallèles à mesure que les cas réels l'exigeront. La
troisième est l'enrichissement fonctionnel là où le besoin se fera sentir :
des outils de contrôle de la qualité des maillages --- mesures de déformation
des cellules, critères de validité, diagnostics --- et, à plus long terme, la
génération de maillages tétraédriques, aujourd'hui hors périmètre. La
quatrième, enfin, est la poursuite de la réduction de l'écart avec
MEDCoupling --- machinerie de champs avancée, cartographie par splines,
formats supplémentaires --- au rythme des applications migrées. La trajectoire
reste celle décrite plus haut : substitution locale et réversible, fonction
par fonction, chaque opération validée par recoupement avant bascule.

L'enjeu dépasse ainsi le remplacement d'une dépendance. Il s'agit de disposer,
pour la manipulation des maillages et des champs, d'une infrastructure commune,
maîtrisée de bout en bout --- algorithmes, tests, diffusion --- que les codes du
département peuvent partager et faire évoluer sans réimplémenter chacun ses
propres utilitaires. C'est à la condition de cette discipline --- périmètre par
périmètre, équivalence mesurée --- qu'elle peut tenir durablement le rôle que
MEDCoupling joue aujourd'hui, avec des performances meilleures, une gestion
logicielle moderne et une interface plus simple à prendre en main.

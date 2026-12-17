---
documentclass: docISAS
classoption:
  - lesim
  - nt
---

# Mefikit : manipulation des maillages et des champs pour les codes de simulation

## La manipulation des maillages et des champs dans les chaînes de simulation

Les maillages constituent un élément central des simulations numériques, mais
leur manipulation dépasse largement le cadre de leur utilisation par les
solveurs. De nombreuses opérations interviennent en amont et en aval des calculs
: génération procédurale, modification topologique, extraction de frontières,
calcul de grandeurs géométriques, sélection de domaines ou manipulation des
champs physiques associés.

Ces opérations répondent à des besoins communs aux différentes disciplines du
département. Elles interviennent notamment dans trois grands contextes :

- Pré-traitement : construction, modification et préparation des maillages avant
  calcul.
- Couplage : échanges de données entre codes ou entre discrétisations
  différentes.
- Post-traitement : extraction, transformation et analyse des résultats de
  simulation.

La mutualisation de ces fonctionnalités dans une bibliothèque indépendante des
solveurs permet de limiter les développements redondants et de disposer d'outils
communs aux différentes applications.

## MEDCoupling : un outil de référence dans l'écosystème existant

MEDCoupling constitue une bibliothèque de référence pour la manipulation des
maillages et des champs, notamment dans l'écosystème SALOME/MED. Elle fournit
des fonctionnalités de lecture et d'écriture, de traitement topologique et
géométrique, de gestion des champs et de transfert de données.

Son utilisation dans les outils et les codes de simulation de l'entreprise en
fait une dépendance importante de plusieurs chaînes de calcul.

Le remplacement de cette bibliothèque soulève plusieurs enjeux :

- assurer une couverture fonctionnelle suffisante pour les applications
  existantes ;
- améliorer les performances et la maîtrise des ressources mémoire ;
- proposer des interfaces adaptées aux environnements de développement actuels ;
- faciliter l'ajout de nouvelles fonctionnalités et la maintenance à long terme.

Mefikit s'inscrit dans cette démarche, avec l'ambition de constituer une
alternative à MEDCoupling tout en élargissant progressivement les possibilités
offertes aux développeurs et aux utilisateurs.

## Périmètre fonctionnel et positionnement de Mefikit

Mefikit propose un ensemble de fonctionnalités couvrant les principales
opérations de manipulation des maillages et des champs :

| Domaine | Principales fonctionnalités |
| ---------------------------------- | ---------------------------------------------------------------------------------------------- |
| Entrées-sorties | Lecture et écriture de fichiers MED, VTK, VTKHDF, CGNS, JSON et YAML |
| Manipulation des maillages | Construction, extrusion, transformations, modification et conversion topologique |
| Analyse topologique et géométrique | Frontières, voisinages, composantes connexes, mesures et intersections |
| Champs et groupes | Gestion des champs, expressions, sélections et réductions |
| Transferts | Interpolation, extrapolation et projection conservative |
| Interopérabilité | Échanges en mémoire avec Python, NumPy et conversion vers d'autres bibliothèques scientifiques |

La bibliothèque ne cherche pas à imposer un format de maillage particulier. Elle
prend en charge plusieurs formats et propose des mécanismes de conversion et
d'échange permettant de faire le lien entre les différents outils de
l'écosystème scientifique.

## Une bibliothèque transversale : du pré-traitement au post-traitement

Le positionnement de Mefikit repose sur sa capacité à intervenir à différentes
étapes des chaînes de simulation.

En pré-traitement, elle permet notamment de construire des maillages, de
modifier leur topologie, de raccorder des domaines ou d'extraire des régions
particulières.

Dans les chaînes de couplage, elle fournit des méthodes de transfert de champs
entre maillages de discrétisations différentes, avec notamment des possibilités
de projection conservative.

En post-traitement, ses mécanismes de sélection et de manipulation des champs
permettent d'extraire des grandeurs physiques, de calculer des statistiques
régionales ou de construire des sous-maillages correspondant à des critères
géométriques ou physiques.

Cette polyvalence permet d'envisager Mefikit comme une brique logicielle commune
aux différents codes et outils de simulation du département.

# Une refonte des algorithmes et des interfaces : les apports fonctionnels de Mefikit

## Représentation des maillages et gestion des données

Mefikit repose sur une représentation des maillages non structurés conçue pour
faciliter les opérations topologiques, géométriques et numériques.

La structure `UMesh` permet notamment de manipuler des maillages mixtes,
constitués de plusieurs types d'éléments, ainsi que des maillages polyédriques.
Les coordonnées et les connectivités sont organisées de manière à faciliter les
parcours et les opérations sur les données.

La gestion des connectivités régulières et polyédriques permet de couvrir
différentes familles de maillages rencontrées dans les applications de
simulation.

La conception de ces structures vise également à limiter les copies de données
et les allocations intermédiaires. Des mécanismes d'accès aux tableaux
sous-jacents permettent notamment d'interagir avec les données depuis Python et
NumPy sans imposer systématiquement de conversion ou de sérialisation.

Il s'agit ainsi de disposer d'une représentation interne adaptée aux
traitements, tout en conservant la possibilité d'échanger des maillages avec les
nombreux formats et outils existants.

## Des opérations topologiques et géométriques repensées

Mefikit propose un ensemble d'opérations permettant de modifier, analyser et
transformer les maillages.

Les fonctionnalités topologiques comprennent notamment :

- la descente dimensionnelle (`descend`) et l'extraction des frontières
  (`boundaries`) ;
- le calcul des composantes connexes (`connected_components`) ;
- la fissuration des maillages (`crack`) ;
- la séparation et la conversion des éléments (`split`, `polyze`, `unpolyze`).

Les opérations géométriques comprennent notamment :

- la fusion de nœuds proches (`merge_nodes`) ;
- le raccordement de maillages (`stitch`) ;
- l'accrochage géométrique (`snap`) ;
- les opérations booléennes et d'intersection (`overlay`, `overlay_surfaces`).

Certaines de ces fonctionnalités répondent à des problématiques particulièrement
intéressantes pour la préparation de modèles complexes. Le raccordement de
maillages non conformes, par exemple, permet de traiter des interfaces entre
domaines discrétisés indépendamment. Les opérations booléennes offrent quant à
elles des possibilités de construction et de modification géométrique
directement à partir de maillages.

Ces fonctionnalités illustrent le travail de conception algorithmique réalisé
dans Mefikit, au-delà du simple portage de fonctionnalités existantes.

## Une approche différente de la gestion des champs et des sélections

La gestion des champs constitue un autre volet important de Mefikit.

Les champs peuvent être associés aux différentes entités du maillage et
manipulés à travers un système d'expressions symboliques. Ces expressions
permettent notamment de composer des opérations sur les coordonnées, les
grandeurs géométriques et les champs physiques existants.

Le recours à l'évaluation différée (lazy evaluation) permet de construire des
expressions sans matérialiser immédiatement tous les résultats intermédiaires.

La bibliothèque propose également des mécanismes de sélection composables,
reposant sur des critères géométriques, topologiques ou physiques. Ces
sélections peuvent ensuite être utilisées pour effectuer des réductions
statistiques, calculer des grandeurs intégrales ou extraire des sous-maillages.

Un exemple d'utilisation consiste à sélectionner les éléments dont la
température dépasse un seuil donné, puis à calculer le volume total de cette
région et la température moyenne correspondante.

Cette approche permet de décrire des opérations d'analyse physique de manière
concise, tout en limitant les manipulations explicites de tableaux et les
allocations intermédiaires.

## Des opérateurs de transfert de champs adaptés au couplage

Le transfert de champs entre maillages constitue une fonctionnalité essentielle
pour les applications de couplage multiphysique ou multi-code.

Mefikit propose plusieurs méthodes complémentaires :

- `ConstantPiecewise` : interpolation constante par cellule ;
- `InverseDistance` : interpolation par pondération en fonction de la distance ;
- `MovingLeastSquares` : reconstruction locale par moindres carrés mobiles ;
- `ConservativeP0` : transfert conservatif par intersection géométrique.

Ces méthodes répondent à des besoins différents, selon la nature des grandeurs
transférées, la relation entre les maillages et les propriétés numériques
recherchées.

Un choix de conception important réside dans la séparation entre la préparation
de l'opérateur de transfert et son application aux champs. La préparation, qui
peut nécessiter des recherches géométriques et des calculs d'intersection, peut
ainsi être réalisée une seule fois puis réutilisée pour transférer plusieurs
champs lorsque les maillages restent inchangés.

Cette approche est particulièrement intéressante pour les simulations
transitoires et les couplages dans lesquels plusieurs grandeurs physiques
doivent être échangées à chaque pas de temps.

La conservation des grandeurs intégrales constitue par ailleurs un enjeu
spécifique des transferts conservatifs, notamment pour les bilans de masse et
d'énergie.

# Les bénéfices de la réécriture en Rust : performances, intégration et pérennité

## Performances et maîtrise des ressources mémoire

Le cœur algorithmique de Mefikit est développé en Rust et exécuté sous forme de
code natif. Cette architecture permet de bénéficier de performances adaptées aux
traitements intensifs sur de grands maillages, sans faire reposer les opérations
élémentaires sur des boucles Python.

Plusieurs choix de conception contribuent à cet objectif :

- accès aux données par itérateurs et mécanismes zero-copy lorsque cela est
  possible ;
- réduction des copies et des allocations intermédiaires ;
- expressions différées pour éviter certaines matérialisations de tableaux ;
- structures de données adaptées aux opérations topologiques et géométriques ;
- séparation entre préparation et application des opérateurs de transfert.

Les gains attendus proviennent à la fois du langage utilisé et de la refonte des
algorithmes et des structures de données.

L'évaluation de ces gains doit s'appuyer sur des benchmarks représentatifs,
comparant les temps de calcul, les consommations mémoire et le passage à
l'échelle sur différentes tailles de maillages. La comparaison avec MEDCoupling
constitue notamment un moyen de quantifier l'intérêt de cette nouvelle
implémentation.

## Interfaces et interopérabilité avec l'écosystème existant

L'intégration dans un environnement logiciel hétérogène constitue un objectif
central de Mefikit.

La bibliothèque propose plusieurs niveaux d'interopérabilité.

Entrées-sorties sur disque

La prise en charge de plusieurs formats, notamment MED, VTK, VTKHDF, CGNS, JSON
et YAML, permet de manipuler des données issues de différents générateurs de
maillage et codes de simulation.

Échanges en mémoire depuis Python

L'interface Python permet d'accéder aux données sous forme de tableaux NumPy et
de manipuler les maillages et les champs directement depuis les environnements
scientifiques existants.

Des conversions vers d'autres bibliothèques, notamment MEDCoupling, PyVista et
meshio, facilitent également les échanges avec les outils déjà utilisés.

Intégration native

Le cœur Rust peut être utilisé directement dans des applications natives, sans
nécessairement passer par l'interface Python.

Cette organisation permet d'envisager une intégration progressive dans les
chaînes de calcul : utilisation depuis les scripts scientifiques, intégration
dans les outils de pré-traitement et de post-traitement, puis remplacement de
certaines dépendances dans les codes de simulation.

Mefikit ne remet ainsi pas en cause la diversité des formats et des outils
existants, mais cherche à faciliter leur manipulation et leur interconnexion.

## Maintenance, robustesse et évolutivité

Le choix de Rust apporte plusieurs garanties intéressantes pour le développement
et la maintenance de la bibliothèque.

Son système de propriété et d'emprunts permet de prévenir à la compilation de
nombreuses erreurs liées à la gestion mémoire et aux accès concurrents aux
données. Le système de types permet également d'exprimer certaines contraintes
structurelles et de détecter précocement des incohérences.

L'architecture de Mefikit sépare le cœur algorithmique de ses interfaces, ce qui
facilite l'évolution des fonctionnalités et leur réutilisation dans différents
environnements.

La centralisation des opérations de manipulation des maillages et des champs
présente également un intérêt organisationnel : les développements, tests et
améliorations peuvent être mutualisés entre les différentes applications plutôt
que réimplémentés indépendamment dans chaque code.

La pérennité de la bibliothèque reposera néanmoins sur des pratiques de
développement adaptées : tests unitaires, validations numériques, tests de
non-régression, benchmarks, documentation et gestion maîtrisée des versions.

## Vers le remplacement progressif de MEDCoupling dans les codes de simulation

L'objectif à terme est de permettre une substitution progressive de MEDCoupling
par Mefikit dans les applications du département.

Cette évolution nécessite d'identifier les fonctionnalités effectivement
utilisées dans les différents codes, de vérifier leur disponibilité dans Mefikit
et de caractériser les éventuels écarts fonctionnels ou numériques.

Une stratégie de migration progressive permettra de limiter les risques :

- inventaire des dépendances actuelles à MEDCoupling ;
- comparaison fonctionnelle et numérique des opérations ;
- adaptation des interfaces des applications ;
- validation sur des cas représentatifs ;
- comparaison des performances et des consommations mémoire ;
- maintien temporaire de passerelles avec MEDCoupling lorsque cela est
  nécessaire.

Cette démarche permettra de faire évoluer progressivement l'écosystème logiciel
sans imposer une transformation simultanée de l'ensemble des codes de
simulation.

# Conclusion

Mefikit propose une nouvelle bibliothèque de manipulation des maillages et des
champs destinée à reprendre le rôle actuellement assuré par MEDCoupling dans les
chaînes de simulation de l'entreprise.

Au-delà du changement de langage, le projet repose sur une refonte des
structures de données, des algorithmes topologiques et géométriques, des
mécanismes de gestion des champs et des opérateurs de transfert. Il apporte
également des interfaces adaptées aux environnements Python et natifs, ainsi
qu'une prise en charge de plusieurs formats de maillage et de mécanismes
d'échange en mémoire.

La réécriture en Rust vise à améliorer les performances, la maîtrise des
ressources mémoire et la robustesse de l'implémentation. Elle fournit également
un cadre favorable à la maintenance et à l'évolution de la bibliothèque.

L'enjeu dépasse ainsi le remplacement d'une dépendance logicielle : il s'agit de
disposer d'une infrastructure commune, maîtrisée et évolutive pour la
manipulation des maillages et des champs, au service des différents codes et
outils de simulation du département.

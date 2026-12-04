# TALOS Recon — reconnaissance de bâtiment par humanoïde Unitree G1

Hackathon Humanoid Defense Robot — Grand Palais, Paris, 2–4 décembre 2026 (équipe TALOS).

Un humanoïde Unitree G1 entre seul dans un bâtiment inconnu dont il ne connaît que le contour extérieur, l'explore et
rend une **carte des objets détectés pièce par pièce**, avec une image de preuve par objet. Validé en simulation
MuJoCo (règlement : validation sous MuJoCo obligatoire avant le robot réel, via unitree_mujoco et DDS).

- Cahier des charges (problématique, pourquoi un humanoïde, exigences escaliers / portes / armes / personnes) :
  document partagé de l'équipe, et sa vérification sourcée dans [`docs/validation_cahier_des_charges.md`](docs/validation_cahier_des_charges.md).
- Règles de travail à plusieurs : [`TEAM.md`](TEAM.md). Consignes pour les agents IA : [`CLAUDE.md`](CLAUDE.md).

> Tout chiffre ci-dessous sort d'un run reproductible (commande + graines). Aucun chiffre sans run.

## Démarrer

```bash
# à la racine du dépôt : modèle G1 et politique de marche Unitree (BSD-3), non redistribués ici
git clone https://github.com/unitreerobotics/unitree_rl_gym
cd talos2
pip install -r requirements.txt
python -m talos2.recon_g1.fetch            # mobilier Poly Haven CC0 + textures + poids YOLOX ONNX (vérifiés)
python -m pytest -q                        # 5 tests
python -m talos2.recon_g1.mission --seeds 0 1 2 3 4 5          # plan fixe -> results/recon_g1/
python -m talos2.recon_g1.housegen --n 12                       # maisons aléatoires, vues de dessus
python -m talos2.recon_g1.mission --houses --seeds 0 1 2 --tmax 1500 --out results/recon_g1_maisons
python -m talos2.recon_g1.demo_render --look presentation      # vidéo de démo (rendu présentation)
```

## Le système

- **Scène** (`recon_g1/building.py`, `housegen.py`) : bâtiment de plain-pied procédural (MjSpec), plan fixe 16 × 12 m
  ou maisons aléatoires (6 à 11 zones, portes garanties, mobilier par type de pièce, aucun passage bloqué) ; objets
  Poly Haven CC0 dont des leurres hors COCO ; G1 Unitree + caméra tête RGB-D 640 × 480 rendue par `mujoco.Renderer`.
  `look="presentation"` : textures photo CC0, ombres, bras le long du corps (rendu seulement).
- **Marche** : politique Unitree `motion.pt` (`mujoco_g1/g1_policy.py`, inchangée), vx ≤ 0,45 m/s, wz ≤ 0,6 rad/s.
- **Exploration** (`explore.py`) : carte d'occupation 10 cm par LiDAR 5 nappes (`mj_multiRay`), frontières + couverture
  caméra, Dijkstra sur la carte gonflée de 0,42 m, poursuite pure, tour sur place à chaque cible.
- **Détection** (`perception.py`) : YOLOX-S ONNX officiel (Apache-2.0) via onnxruntime ; position 3D par la profondeur.
  **Fusion** (`tracker.py`) : objet confirmé après ≥ 5 images, la classe la mieux étayée l'emporte au même endroit.
- **Mission** (`mission.py`) : boucle complète, vidéo caméra avec boîtes, carte des détections, liste par pièce,
  métriques (trouvés / posés, faux positifs, chutes, contacts).

## Résultats

**Résultats** (`python -m talos2.recon_g1.mission --seeds 0 1 2 3 4 5`, fichiers `results/recon_g1/`) :

| graine | trouvés / posés | faux positifs (mauvaise classe, leurre, rien) | doublons | chutes | contacts | durée (s) | sol vu par la caméra |
|---|---|---|---|---|---|---|---|
| 0 (réglage) | 16 / 21 | 10 (8, 2, 0) | 2 | 0 | 1 | 358 | 88 % |
| 1 | 18 / 22 | 11 (8, 2, 1) | 4 | 0 | 1 | 384 | 90 % |
| 2 | 17 / 21 | 13 (11, 1, 1) | 5 | 0 | 0 | 445 | 93 % |
| 3 | 20 / 22 | 9 (6, 2, 1) | 2 | 0 | 0 | 360 | 89 % |
| 4 | 19 / 22 | 6 (5, 0, 1) | 4 | 0 | 0 | 352 | 90 % |
| 5 | 19 / 21 | 12 (8, 2, 2) | 4 | 0 | 0 | 398 | 89 % |

- Graines 1–5 (non vues pendant le réglage) : **93 / 108 objets trouvés (86 %)**, 51 faux positifs (précision 65 %),
  **0 chute**, 1 contact léger avec un meuble, les 7 zones visitées à chaque mission, erreur de position médiane
  0,19–0,21 m. Toutes graines : 109 / 129 (84 %), 61 faux positifs.
- Objets manqués (6 graines) : table basse `WoodenTable_01` 6/6 (vue comme « bench »), canapé `Sofa_01` 5/6,
  petit téléviseur `television_02` 5/6 (vu surtout comme « laptop », comme l'ordinateur ancien posé à côté),
  table nappée `dining_table` 3/12.
- Faux positifs : surtout de **mauvaises classes sur de vrais meubles** (table nappée → « bed », table basse →
  « bench ») et la caisse militaire → « suitcase » (9 faux positifs en 6 missions). C'est la limite d'un détecteur COCO
  générique : pas de classe « caisse », « arme », « munitions ». Un affinage sur des images de la cible est nécessaire.
- Sorties par graine : `camera_yolo.mp4` (caméra + boîtes, vert = objet confirmé ; hors git), `carte.png` (carte des
  détections : vrai / faux positif / doublon, trajectoire, sol vu), `detections.json` (objets par pièce, verdicts,
  vérité terrain, événements), `images/` (meilleure vue de chaque objet). Résumé : `resume.md`, `resume.json`.
- Réglages (MIN_HITS, MIN_SCORE, fusion, marge 0,42 m) choisis en regardant la graine 0 seulement.
- **Maisons aléatoires** (`housegen.py` : emprise 9 × 11 à 20 × 13 m, 6 à 11 zones, couloir une fois sur deux ou
  plus, portes garanties par un arbre couvrant, mobilier selon le type de pièce, face avant vers la pièce, aucun
  meuble qui coupe un passage) : `python -m talos2.recon_g1.housegen --n 12` (vues de dessus + mosaïque) puis
  `python -m talos2.recon_g1.mission --houses --seeds 0 … 11 --tmax 1500 --out results/recon_g1_maisons` :
  **301 / 330 objets trouvés (91 %)**, 140 faux positifs, **0 chute**, 15 contacts ; une pièce ou plus non visitée
  dans 3 maisons sur 12. Le plan fixe reste le défaut (relancé après la refonte : résultats identiques).
- **YOLOX-M au lieu de YOLOX-S** (`--detector yolox_m --out results/recon_g1_yolox_m`, mêmes graines, mêmes
  trajectoires car la navigation ne dépend pas des détections) : **122 / 129 (95 %)**, graines 1–5 : 103 / 108 (95 %),
  63 faux positifs (précision 66 %), 0 chute ; ≈ 0,48 s par image sur CPU au lieu de ≈ 0,19 s. Les seuils du suivi
  ont été réglés avec YOLOX-S. YOLOX-S reste le défaut (2,5 images/s tenables sur CPU) ; YOLOX-M est meilleur si
  le calcul embarqué le permet.

## Limites (à annoncer au jury)

- Pose du robot = pose vraie du simulateur : pas encore de SLAM (prochaine étape : GLIM, licence MIT).
- Profondeur rendue sans bruit ; temps de calcul de YOLOX non répercuté sur le temps simulé.
- Plain-pied, portes ouvertes, sol plat : escaliers et ouverture de portes restent à faire (G1 29 ddl + mains Dex3-1).
- Détecteur COCO générique : pas encore d'armes, munitions ni catégories de personnes ; ~1 objet signalé sur 3 est une
  erreur de classe.
- Aucune personne dans la scène ; le G1 ne se relève pas après une chute.

## Structure

```
talos2/recon_g1/        système de reconnaissance (scène, générateur, perception, exploration, suivi, mission, rendu)
talos2/mujoco_g1/       briques partagées : politique de marche G1 (Unitree), textures, conversion glTF Poly Haven
tests/test_recon_g1.py  tests (scène, carte LiDAR, fusion, YOLOX, générateur de maisons)
results/recon_g1*/      résultats reproductibles (résumés, cartes, détections ; vidéos hors git)
assets/recon/           crédits et faces avant des modèles (modèles et poids téléchargés hors git)
docs/                   vérification sourcée du cahier des charges
tools/                  réseau d'équipe (Tailscale, SSH, dossier partagé)
```

## Sources, crédits et licences

Le règlement impose de créditer tout élément tiers (sinon disqualification).

- **Unitree Robotics, BSD-3-Clause** : `unitree_rl_gym` — modèle `g1_12dof.xml` et maillages, politique pré-entraînée
  `deploy/pre_train/g1/motion.pt`, boucle et gains de `deploy_mujoco.py` + `configs/g1.yaml` (réécrits en classe dans
  `talos2/mujoco_g1/g1_policy.py`). Clonés à part, non redistribués.
- **MuJoCo** (Google DeepMind, Apache-2.0) : simulation, rendu caméra, rayons LiDAR.
- **MuJoCo Warp** (`mujoco-warp`, Google DeepMind et NVIDIA, Apache-2.0, https://github.com/google-deepmind/mujoco_warp)
  et **NVIDIA Warp** (`warp-lang`, Apache-2.0) : simulation de la scène de porte en lot sur GPU pour l'entraînement
  (`talos2/poignee/gpu`). **PyTorch** (BSD-3) : contrôleur et politiques GR00T exécutés en lot sur GPU.
- **YOLOX** (Megvii-BaseDetection, Apache-2.0, https://github.com/Megvii-BaseDetection/YOLOX) : poids ONNX officiels
  `yolox_s` / `yolox_m` (release 0.1.1rc0, SHA-256 épinglé dans `recon_g1/fetch.py`) ; pré- et post-traitement réécrits
  d'après `yolox/data/data_augment.py` et `yolox/utils/demo_utils.py`. Poids entraînés sur **COCO 2017** (annotations
  CC BY 4.0).
- **NVIDIA GR00T-WholeBodyControl** (https://github.com/NVlabs/GR00T-WholeBodyControl ; code Apache-2.0, poids
  NVIDIA Open Model License) : politiques ONNX « Balance » et « Walk » des jambes et de la taille, configuration
  `g1_gear_wbc.yaml` (module `talos2/poignee`). Cloné à part dans `$TALOS_EXT`, non redistribué.
- **unitree_rl_gym, modèle `g1_29dof_with_hand.xml`** (Unitree, BSD-3) : G1 29 ddl avec mains Dex3-1 (module poignée).
- **mjlab** (BSD-3) : semelles en capsules (7 par pied) reprises pour le contact des pieds (module poignée).
- **Poly Haven** (https://polyhaven.com), **CC0** : mobilier, objets et textures des scènes ; liste et liens dans
  `assets/recon/CREDITS.md`.
- ONNX Runtime (MIT), ONNX (Apache-2.0), OpenCV (Apache-2.0), SciPy (BSD-3), NumPy (BSD-3), Matplotlib (PSF),
  Pillow (HPND), trimesh (MIT), imageio + imageio-ffmpeg (BSD-2 ; binaire FFmpeg LGPL/GPL).
- **Ultralytics YOLO n'est pas utilisé** (AGPL-3.0).
- **KISS-ICP** (PRBonn, MIT, https://github.com/PRBonn/kiss-icp, `pip install kiss-icp`, v1.3.0) : odométrie LiDAR de
  `recon_g1/slam.py` (option `--pose slam`). FAST-LIO2 (GPL-2.0) non utilisé.

## Découpage des pièces et rapport opérateur

`talos2.recon_g1.rooms.segment_grid(grid)` accepte une `GridMap` et retourne une grille
`labels` (0 hors sol libre), des pièces (surface et centre en mètres) et des passages candidats
(identifiants des pièces, centre et largeur estimée). La segmentation utilise une transformée de
distance, des noyaux séparés par les passages de 1,4 m et une propagation sur le sol libre.
Les cellules inconnues sont exclues ; sur une carte incomplète ou encombrée, les pièces peuvent
être fragmentées et les passages ne sont pas nécessairement des portes. Les identifiants ne sont
pas des noms sémantiques. Les coordonnées suivent `GridMap` (premier indice x, origine −1 m).

Depuis `talos2/` : `python -m talos2.recon_g1.eval_rooms --out results/rooms` évalue le plan
fixe et les graines 0 à 11 de `housegen.random_plan`. Les sorties JSON et PNG comparent les
pièces par affectation optimale cellule à cellule. Les cartes sont **idéales**, construites à
partir des murs des plans, sans mobilier, bruit ni inconnues : elles ne mesurent pas la qualité
sur les cartes LiDAR réelles. Aucun composant tiers supplémentaire n'est nécessaire.

`python ihm/generate.py results/recon_g1/seed_0` génère `rapport.html` autonome dans le
dossier de mission. La carte et les images présentes sont intégrées au HTML ; une image absente
est signalée. La trajectoire est celle déjà dessinée sur `carte.png` par la mission. Les alertes
proviennent des événements existants et ne constituent pas une nouvelle détection.

## Module poignée

`talos2/poignee/` contient la scène de porte (`scene.py`), les contrôleurs (`controle.py`,
`controle_v2.py`), le montage Dex5 (`dex5.py`), les séquences (`sequence.py`), la démo
fusionnée (`fusion.py`) et le tracé des journaux (`courbes.py`). Depuis `talos2/` :

```bash
python -m pytest -q tests/test_poignee.py tests/test_dex5.py tests/test_fusion_profondeur.py
python -m talos2.poignee.courbes
python -m talos2.poignee.fusion --out results/poignee/fusion
```

Les fichiers `results/poignee/evaluation_100.json` et `evaluation_100_v2.json` rapportent
respectivement 95/100 et 94/100 ouvertures sur portes inédites, avec 0 chute dans chaque
campagne. Ces chiffres préexistants ne sont pas des mesures du montage Dex5.
Le tracé signale les journaux manquants et ne représente que ceux disponibles.

Hypothèses Dex5 de `dex5.py`, à vérifier sur le robot réel : bride à x=0,041 m dans le
poignet, même orientation que Dex3, centre sur la face −y de la Dex5 ; couple retenu de
0,93 N·m pour les doigts 2 à 5 dont le fichier Unitree indique zéro ; 16 degrés actifs
et 4 distaux supposés couplés à 0,9 fois la phalange médiane ; masses et inerties Unitree
conservées (main 0,98 kg). L'assemblage G1 + Dex5 est une hypothèse du projet.

### Crochet et enrouleur simulés physiquement

`talos2/poignee/enrouleur_physique.py` (+ `sequence_physique.py`) remplace le modèle « tendon » de
`enrouleur.py`, où la corde était un trait droit sans masse qui traversait la porte, le sol et le robot, où le
crochet était repris par une liaison « aimant » à 8 cm près et où le bras traversait le boîtier. Ici : corde de
36 segments de 8 cm (50 g/m) avec contacts, treuil à force et vitesse limitées qui dévide ou avale un segment à
la fois, boîtiers solides, verrou de l'outil qui ne se ferme que si le crochet est à moins de 2,5 cm et 35° de sa
place. Depuis `talos2/` (MuJoCo 4.1, 15 portes à tirer jamais vues, graines 40000010 à 40000024, sans ferme-porte) :

```bash
python -m pytest -q tests/test_enrouleur_physique.py
python -m talos2.poignee.evaluation_crochet --variante physique --graine0 40000010 --portes 15 --sans-ferme-porte
python -m talos2.poignee.enrouleur_physique --graine 40000019
```

Séquence : pose du crochet sur la béquille (à 3 cm au moins de son bout), recul FACE à la porte jusqu'à 0,7 m
(demi-tour sur place près de la porte : la corde traînée faisait glisser le crochet jusqu'au bout de la béquille,
8 crochets perdus sur 30 ; il ne résiste qu'à ~0,9 N de côté), reprise du mou par la bobine, demi-tour toujours par
la gauche (par la droite, la corde passait entre les jambes), puis le treuil-bloqueur de la cheville se ferme et c'est le ROBOT qui tire en marchant, à vitesse réglée sur la tension (visée 80 N), la cheville guidée
vers la racine de la béquille. Le bloqueur a un amortisseur (ressort 500 N/m, 30 N·s/m, embrayage à 110 N) qui
lisse les à-coups des pas. Porte ouverte (25° + 0,6 s) : le treuil passe en roue libre et le crochet RESTE sur la
béquille (la porte reste ouverte). Si le crochet est tombé avant, l'enrouleur du bassin le ramène au boîtier.
Le « décrochage » de la version précédente (coup du treuil de la cheville) ne marchait qu'en faisant passer le
crochet à travers le cou de la béquille (1,3 cm) : une fois la porte ouverte, la corde tire le crochet vers la
racine, jamais vers le bout. Cou rigide : crochet toujours accroché, et le rembobinage tirait le robot (chute) ou
refermait la porte. Contacts du crochet avec le décor fixe (sol, montants, murs) et le cou de la béquille rigides
(traîné par la corde, il s'enfonçait de 2,2 cm dans le sol) ; avec la béquille elle-même, contact d'origine (rigide
aussi : 4/15 portes ouvertes au lieu de 6, enfoncement mesuré 2 à 5 mm pendant la traction).
Physique de la corde : liaisons entre segments et brin du treuil rigides (au départ, une raideur « absolue » était
multipliée par la masse d'un segment de 4 g, et la corde s'étirait comme un élastique : +34 cm de brin et +10 cm
de liaisons sous 50 N) ; allongement du nylon (5 kN/m) calculé à part. Pieds solides pour la corde (le G1 n'a que
des sphères sous la semelle : la corde traversait le pied dessiné). Ressorts de rappel de la bobine = forces
constantes (0,5 N au départ : la corde pend sans s'étaler au sol ; 40 cm de mou après le lâcher, pour le recul).
Résultat sur les 15 portes de réglage (`results/poignee/enrouleur_physique/evaluation/evaluation.json`) : crochet
posé 15/15, porte déverrouillée (pêne rentré, mesuré) 13/15, ouverte d'au moins 15° 12/15 (médiane 80°), 0 chute. Sur 15 portes jamais
utilisées pour le réglage (graines 40000025 à 40000039, `--graine0 40000025 --out
results/poignee/enrouleur_physique/evaluation_test`) : posé 15/15, déverrouillée 10/15, ouverte 9/15, 0 chute (version
précédente : 7/15 et 6/15). Troisième lot, 15 portes nouvelles regardées une seule fois, après tous les réglages
(`--graine0 40000040 --out results/poignee/enrouleur_physique/evaluation_test2`) : posé 14/15, déverrouillée 13/15,
ouverte 11/15, 0 chute. Total : 32 portes ouvertes sur 45, aucune chute. Les béquilles courtes (9-12 cm) à forte précharge échouaient : le couple (force × bras de
levier) n'atteignait pas le seuil avant que le crochet glisse ; crochet posé plus près du bout (3 cm au lieu de
4,5) et traction plus près de la porte (0,7 m au lieu de 0,8, corde plus inclinée vers le bas) : 21/30 au lieu de 17
(voisins : 2 cm/0,7 m 20/30, 3 cm/0,65 m 20/30 et 1 chute). Les portes ouvertes le restent (crochet laissé sur la béquille, corde en roue libre).
Essais écartés (30 portes, même commande) : bobine plus douce (0,2 / 0,5 N) 12/30 ; tirer en reculant face à la porte
(`ENR_FACE=1`) 13/30 mais 17 chutes ; ancien demi-tour près de la porte (`ENR_FACE=0`) 13/30 ; frottement du crochet
1,0 ou cheville plus décalée vers la racine : pas de gain.
Traversées mesurées (contacts enfoncés de plus de 5 mm, épisodes complets 40000015, 40000019, 40000026) :
crochet dans le sol 0 (2,2 cm avant) ; crochet sur la béquille 7 mm au plus (1,1 cm à l'impact du lâcher sur
40000026) ; corde contre la cheville et le genou droits (sortie du treuil, guide du genou) jusqu'à 1,7 cm pendant
0,14 s au lâcher (40000019) ; poignet contre le bassin jusqu'à 1,7 cm pendant la reprise au boîtier (40000026, porte
ratée, crochet rembobiné) ;
pouce gauche contre la hanche 5 mm pendant 0,1 s au départ (4,7 cm avant : le bras gauche part un peu écarté) ; pieds
dans le sol 7 mm au plus (sphères de semelle d'origine du G1). La béquille ne s'abaisse jamais sans contact.
Échecs restants : le crochet glisse le long de la béquille sous traction (55-60 N) avant que la porte bouge
(béquilles raides ou courtes) ; pêne pressé contre la gâche par la traction : il reste coincé alors que la béquille
dépasse son seuil (40000031 : béquille 23° pour un seuil de 14,6°, pêne rentré de 8 mm au lieu de 11,8 ; la liaison
béquille-pêne de la scène est souple). « Déverrouillée » est donc mesuré sur la position du PÊNE (ou porte qui
bouge), plus sur l'angle de la béquille (`bequille_au_dela_du_seuil` : 28/30, pêne rentré : 23/30).
Même commande avec `--variante hanche` (ancien modèle tendon) :
`results/poignee/enrouleur/evaluation_hanche/evaluation.json`. La reprise en main reste à revoir : sous le boîtier,
le crochet pend tête en bas et tourne au bout de sa corde ; il faudrait un support qui le présente à l'endroit.

Vidéo de présentation (vue d'ensemble + gros plan sur la béquille, phase, tension de la corde, angles mesurés) :
`python -m talos2.poignee.enrouleur_physique --graine 40000019` (`--simple` : vue d'ensemble seule) : porte ouverte
à 77°, qui le reste, crochet sur la béquille.
Quatre portes de TEST (jamais vues au réglage, béquilles ronde, ronde, plate, carrée), toutes ouvertes à 100° :
`for g in 40000025 40000030 40000034 40000037; do python -m talos2.poignee.enrouleur_physique --graine $g; done`,
puis mosaïque 2×2 des quatre vidéos avec `ffmpeg ... -filter_complex xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0`.

La béquille ne s'abaisse que si la corde tire VERS LE BAS (treuil à la cheville) :
`python -m talos2.poignee.essai_angle_traction` (crochet posé, robot retiré, 60 N, mêmes 15 portes) -> traction
horizontale : béquille au-delà du seuil de déverrouillage 0/15 (médiane 0°) ; 35° vers le bas : 15/15 (médiane
44,6°) ; 60° : 15/15 (`results/poignee/enrouleur_physique/angle_traction.json`).

Composants tiers de la détection :
- **D-FINE** (Peterande, Apache-2.0, https://github.com/Peterande/D-FINE, commit 956d170) : détecteur D-FINE-S affiné
  (`talos2/detection/`), backbone HGNetV2-B0 initialisé avec les poids ImageNet publiés par D-FINE ; aucun poids
  COCO ni Objects365. Code D-FINE cloné à part, non redistribué.
- **Open Images V7** (Google, annotations CC BY 4.0, images CC BY 2.0,
  https://storage.googleapis.com/openimages/web/factsfigures_v7.html) : sous-ensemble de 11 classes pour l'affinage ;
  auteur et licence de chaque image dans `manifest_*.csv` (dossier partagé `nuit/detection/`).

## Fouille en une commande (branche `integration/fouille`)

```bash
python -m talos2.fouille --maison 3 --out results/fouille/maison_3
```
Le G1 fouille seul une maison aléatoire (`housegen`, graine 3), sans la pose du simulateur (`--pose slam`, KISS-ICP),
puis la commande enchaîne : pièces (`recon_g1.pieces`), carte 3D (`talos2.carte3d` : `carte_3d.ply` + `carte_3d.png`)
et rapport HTML autonome (`ihm/generate.py`). Sorties : `rapport.html`, `fouille.json` (étapes et fichiers),
`maison_3/` (tout ce que la mission écrit). Une étape dont la brique n'est pas encore disponible est sautée et notée.
Aucun composant tiers supplémentaire (`carte3d.py` : NumPy + OpenCV, déjà crédités).

# Notes SLAM — nuit du 3 au 4 déc. 2026 (Claude, PC Arlann, branche `slam/nuit`)

## Fait
- `recon_g1/lidar3d_sim.py` : LiDAR 3D simulé type Livox MID-360 (360° × −7°…+52°, 6000 rayons par image à 10 Hz,
  motif quasi aléatoire Halton décalé à chaque image, bruit σ = 2 cm, 3 % de pertes, 0,1–40 m) depuis un repère
  fixé au pelvis (le capteur suit roulis, tangage et oscillations de la marche). Murs, mobilier, boîtes de collision
  et plafond par `mj_multiRay` ; sol (groupe 0, partagé avec le robot) intersecté analytiquement → le robot n'est
  jamais touché. IMU simulée (gyro + accéléro, bruit + biais) disponible, **pas encore utilisée** par l'odométrie.
  Hypothèses marquées ASSUMPTION dans le code (champ exact du MID-360 et position de montage non vérifiés).
- `recon_g1/slam.py` : odométrie LiDAR KISS-ICP 1.3.0 (MIT, `pip install kiss-icp`, roues Windows OK), sans
  correction de distorsion (image instantanée en simulation), pose initiale supposée connue (entrée du bâtiment,
  comme l'emprise). Mesures APE / cap / dérive finale / RPE 5 m (`pose_errors`).
- `mission.py --pose {vrai,slam,eval}` : `vrai` = défaut inchangé ; `slam` = carte d'occupation, exploration,
  arrêt sur blocage et placement des objets à la pose estimée ; `eval` = pose vraie + odométrie mesurée en parallèle.
  Les rayons de la carte 2D partent toujours de la position vraie (c'est la physique), mais sont reportés à la pose
  estimée (`explore.GridMap.scan(..., est=)`). Les positions caméra des objets sont reportées de la pose vraie vers
  la pose estimée (`mission.body_to_world`) sans toucher `perception.py`. Les métriques (distance, pièces visitées,
  couverture) restent calculées sur la trajectoire vraie.
- Tests ajoutés à la fin de `tests/test_recon_g1.py` : nombre de points et robot exclu, erreur bornée sur un trajet
  court, `pose_errors`.

## Réglage (graine 0 du plan fixe uniquement)
`python -m talos2.recon_g1.slam --seeds 0 --tmax 300 --voxel V` (pose vraie pour la commande, 67 m parcourus) :

| voxel | APE médiane | APE max | dérive finale | RPE 5 m | ICP ms/image (CPU chargé, 5 processus) |
|---|---|---|---|---|---|
| 0,08 | 2,0 cm | 5,3 cm | 0,03 % | 0,20 % | 416 |
| 0,10 | 2,7 cm | 6,0 cm | 0,07 % | 0,22 % | 299 |
| 0,15 | 3,9 cm | 10,4 cm | 0,04 % | 0,42 % | 150 |

Retenu : 0,10 m. Sur un trajet cinématique droit dans le couloir (test unitaire), l'odométrie surestime l'avance
de 4 à 8 % (couloir = dégénérescence le long de l'axe) : c'est la faiblesse connue, à surveiller.

**Avertissement honnête** : la simulation est optimiste (géométrie parfaite, pas de distorsion de mouvement, pas de
verre, pas de personnes qui bougent, bruit gaussien seul). Ces erreurs centimétriques sont une borne basse.

## En cours
- `python -m talos2.recon_g1.mission --pose slam --seeds 0 1 2 3 4 5 --no-video --out results/recon_g1_slam`
  (3 processus de 2 graines) → comparaison au tableau du README.

## Questions pour le matin
- `talos2/assets/recon/CREDITS.md` est modifié par `fetch.py` (textures) : pas à moi, non commité.

## Campagne `--pose slam` (plan fixe) — état à 04:00
Commande : `python -m talos2.recon_g1.mission --pose slam --seeds <k> --no-video --out results/recon_g1_slam`
(odométrie KISS-ICP voxel 0,10 m en boucle fermée : carte, exploration et placement des objets à la pose estimée).

| graine | trouvés / posés : pose vraie (README) → slam | faux positifs vrai → slam | contacts vrai → slam | chutes | APE médiane / max | dérive finale | distance |
|---|---|---|---|---|---|---|---|
| 0 (réglage) | 16 / 21 → 17 / 21 | 10 → 14 | 1 → 4 | 0 | 1,9 / 4,5 cm | 0,03 % | 80 m |
| 4 | 19 / 22 → 19 / 22 | 6 → 8 | 0 → 1 | 0 | 2,5 / 5,3 cm | 0,04 % | 80 m |

Graines 1, 2, 3, 5 : non terminées. Deux tentatives tuées par manque de mémoire (15 Go de RAM partagés avec
l'entraînement D-FINE et l'optimisation de la poignée) ; à relancer quand le GPU/CPU sera libre. Temps ICP mesuré
sous forte charge (390–500 ms/image) : non représentatif du temps réel.

## Campagne `--pose slam` (plan fixe) — complète à 11:42
Mêmes commandes que ci-dessus (3 processus de 2 graines) ; résumé : `results/recon_g1_slam/resume.md`.

| graine | trouvés / posés : pose vraie (README) → slam | faux positifs vrai → slam | contacts vrai → slam | chutes | APE médiane / max | dérive finale | distance |
|---|---|---|---|---|---|---|---|
| 0 (réglage) | 16 / 21 → 17 / 21 | 10 → 14 | 1 → 4 | 0 | 1,9 / 4,5 cm | 0,03 % | 74 m |
| 1 | 18 / 22 → 18 / 22 | 11 → 11 | 1 → 0 | 0 | 1,5 / 4,5 cm | 0,03 % | 80 m |
| 2 | 17 / 21 → 17 / 21 | 13 → 9 | 0 → 2 | 0 | 2,8 / 5,7 cm | 0,04 % | 86 m |
| 3 | 20 / 22 → 20 / 22 | 9 → 11 | 0 → 0 | 0 | 3,3 / 6,4 cm | 0,01 % | 86 m |
| 4 | 19 / 22 → 19 / 22 | 6 → 8 | 0 → 1 | 0 | 2,5 / 5,3 cm | 0,04 % | 74 m |
| 5 | 19 / 21 → 20 / 21 | 12 → 13 | 0 → 2 | 0 | 3,1 / 5,9 cm | 0,04 % | 81 m |
| **total** | **109 / 129 → 111 / 129** | **61 → 66** | **2 → 9** | **0** | | | |

(Distances : champ `distance_m` des métriques ; le tableau de 04:00 arrondissait autrement.)

Lecture : sans la pose du simulateur, le robot trouve autant d'objets (+2, dans le bruit) et ne tombe pas. Le coût
visible est **plus de contacts avec les murs (2 → 9)** : quelques centimètres d'erreur suffisent à frôler un
chambranle avec les marges actuelles. Piste : marge de navigation +5 cm en mode slam. Les faux positifs (+5) restent
dans la variation d'une graine à l'autre.

## Odométrie seule dans les maisons générées (pose vraie pour la commande)
`python -m talos2.recon_g1.slam --houses --seeds 0 1 --tmax 1500 --out results/slam_odometrie_maisons_0_1`

| maison | distance | APE médiane / max | cap médian / max | dérive finale | RPE 5 m |
|---|---|---|---|---|---|
| 0 | 42 m | 1,6 / 5,7 cm | 0,11 / 0,87° | 0,06 % | 0,25 % |
| 1 | 102 m | **9,0 / 16,4 cm** | 0,34 / 2,19° | 0,06 % | 0,25 % |

Maison 1 : l'erreur absolue monte à ~9 cm sur un trajet 2,5 fois plus long, mais l'erreur finale reste à 6 cm :
erreur transitoire (cause non vérifiée ; couloir long probable, cf. faiblesse connue), pas une dérive qui
s'accumule.
Maison 2 (`--seeds 2`, `results/slam_odometrie_maisons_2`) : 146 m, APE médiane 4,3 cm, max 8,7 cm, cap max 1,16°,
erreur finale 1,1 cm (dérive 0,01 %). Sur les 3 maisons : APE médiane 1,6 / 9,0 / 4,3 cm.

## Fouille complète, robot commandé par la pose SLAM (3 déc., plan d'équipe § 5.1)
Commande, une graine par processus, 3 en parallèle :
`python -m talos2.recon_g1.mission --houses --seeds N --pose slam --sorties-fouille --no-video --tmax 1500 --out results/fouille_test`.
La carte, l'exploration et le placement des objets utilisent la pose KISS-ICP. La pose vraie ne sert qu'aux erreurs ci-dessous.

| maison | fin | durée simulée | distance | objets trouvés | fausses alertes | chutes | contacts | APE médiane / max | erreur finale | cap max | calcul |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | maison entièrement fouillée | 248 s | 40 m | 17 / 17 | 9 | 0 | 4 | 1,4 / 5,7 cm | 2,6 cm | 0,97° | 21 min |
| 1 | maison entièrement fouillée | 518 s | 91 m | 28 / 33 | 17 | 0 | 0 | 9,2 / 17,6 cm | 9,3 cm | 2,04° | 48 min |
| 2 | maison entièrement fouillée | 779 s | 151 m | 36 / 40 | 16 | 0 | 0 | 4,4 / 9,6 cm | 1,7 cm | 0,99° | 69 min |

Aucune graine ne dépasse le seuil de 30 cm fixé par le plan d'équipe. La maison 1 reste la plus difficile, comme
avec l'odométrie seule (9 cm de médiane, même ordre). Les 3 dossiers contiennent `grille.npz` (de 110 x 130 à
220 x 150 cases), `nuage_3d.npz` (de 231 000 à 586 000 points, z de −0,2 à 2,6 m) et `trajectoire.npz` (10 Hz).
Calcul : environ 5 fois le temps simulé, avec 3 missions en parallèle sur 16 cœurs.

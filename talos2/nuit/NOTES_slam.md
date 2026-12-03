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

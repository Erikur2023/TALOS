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
- **YOLOX** (Megvii-BaseDetection, Apache-2.0, https://github.com/Megvii-BaseDetection/YOLOX) : poids ONNX officiels
  `yolox_s` / `yolox_m` (release 0.1.1rc0, SHA-256 épinglé dans `recon_g1/fetch.py`) ; pré- et post-traitement réécrits
  d'après `yolox/data/data_augment.py` et `yolox/utils/demo_utils.py`. Poids entraînés sur **COCO 2017** (annotations
  CC BY 4.0).
- **Poly Haven** (https://polyhaven.com), **CC0** : mobilier, objets et textures des scènes ; liste et liens dans
  `assets/recon/CREDITS.md`.
- ONNX Runtime (MIT), ONNX (Apache-2.0), OpenCV (Apache-2.0), SciPy (BSD-3), NumPy (BSD-3), Matplotlib (PSF),
  Pillow (HPND), trimesh (MIT), imageio + imageio-ffmpeg (BSD-2 ; binaire FFmpeg LGPL/GPL).
- **Ultralytics YOLO n'est pas utilisé** (AGPL-3.0).

---

## Équilibre, arrêt stable et manipulation porte 29 ddl (`g1-equilibre`)

Améliorations autonomes vérifiées en physique pure MuJoCo ($g = -9{,}81\text{ m/s}^2$, `xfrc_applied = 0` hors impulsions calibrées, $F_N / (mg) \approx 1{,}00$) :

### 1. Mode « arrêt stable » 12 ddl (`talos2/mujoco_g1/g1_policy.py`)

`G1Walker(stable_stand=True)` (activé par défaut, désactivable via `TALOS_G1_STAND=0`) supprime le piétinement à vide (`1,25 Hz`) lorsque `cmd = [0, 0, 0]` en basculant en rampe lissée (`0,25 s`) vers une posture statique à double appui avec asservissement PI aux chevilles (gravité projetée + gyro `w_filt`) et réflexe immédiat de reprise de marche sur perturbation (`python -m talos2.equilibre.bench --procs 8 --out results/equilibre_bench.json`, 97,8 s) :

| Métrique (12 ddl `motion.pt`) | Référence (`stable_stand=False`) | **Piste 1 (`stable_stand=True`)** |
|---|---:|---:|
| Dérive à l'arrêt plat $0^\circ$ ($30\text{ s}, n=5$) | 0,0249 m/s (`1,25 Hz`, 10 % double) | **0,0005 m/s** (`0,00 Hz`, 100 % double, $F_N/mg = 0{,}9998$) |
| Dérive à l'arrêt pente $3^\circ / 5^\circ / 8^\circ$ ($n=5$) | 0,0607 / 0,1085 / 0,1901 m/s | **0,0012 / 0,0020 / 0,0033 m/s** (`0/5` chute) |
| Charge rigide `2 kg` aux mains (`arms_down`) plat / $5^\circ$ | 0,0235 / 0,1304 m/s | **0,0006 / 0,0030 m/s** |
| Arrêt net depuis `0,45 m/s` ($0^\circ$ et descente $-5^\circ$, $n=3$) | $0^\circ$ : `0,193 / 0,208 m` · $-5^\circ$ : `0,468 / 0,734 m` | **$0^\circ$ : `0,171 / 0,176 m` · $-5^\circ$ : `0,245 / 0,259 m`** |

### 2. Non-régression sur 30 missions `recon_g1` (`--no-video`, `G1Walker(stable_stand=True)`)

Résumé enregistré dans [`results/recon_g1_equilibre_check.json`](results/recon_g1_equilibre_check.json) :

| Suite (`recon_g1.mission --no-video`) | Missions | Objets trouvés | Rappel | Précision | Chutes | Blocages |
|---|---:|---:|---:|---:|---:|---:|
| Plan fixe YOLOX-S (`seeds 0..5`) | 6 | **112 / 129** (réf. 109) | **86,8 %** | 64,7 % | **0 / 6** | **0 / 6** |
| Plan fixe YOLOX-M (`seeds 0..5`) | 6 | 121 / 129 (réf. 122) | 93,8 % | 64,7 % | **0 / 6** | **0 / 6** |
| Maisons aléatoires (`--houses --seeds 0..17`) | 18 | 442 / 494 | 89,5 % | 64,3 % | **0 / 18** | **0 / 18** |
| **Total** | **30** | **675 / 752** | **89,8 %** | **64,4 %** | **0 / 30** | **0 / 30** |

### 3. Étude G1 29 ddl + mains Dex3-1 et banc porte articulée (`talos2/equilibre/`)

Sur `g1_29dof_with_hand.xml` (44 articulations, semelles capsules $18{,}6 \times 5{,}4\text{ cm}$, doigts Dex3-1 en PD avec `dof_armature=0,001, dof_damping=0,02`), comparaison de trois politiques publiques 29 ddl :
- **Poussées $45\text{ N}\cdot\text{s}$ (8 directions)** : **0/8 chute** à l'arrêt et en marche pour `unitree_mjlab`, `holo_g1` et `gr00t_wbc` (contre `>50 %` de chutes sur 12 ddl).
- **Manipulation bimanuelle de porte articulée** (béquille à ressort + pêne mécanique + vantail 5–8 kg, 6 scénarios perturbés `door_x ∈ [0,40..0,44]`, `door_yaw ∈ [-3°..+3°]`) :
  - `unitree_mjlab` et `holo_g1` (couplées corps entier) : 6/6 chutes dès l'asservissement PD des bras.
  - **`gr00t_wbc` (découplée)** : **0/6 chute**, **5/6 ouvertures franches de `85,1°` à `90,4°`** (rétractation du pêne `-33,6 .. -40,5 mm`), blocage honnête à `-26,3 mm` / `0,3°` sur le cas raide `k_h=4,0 Nm/rad, 8 kg`.

### Crédits tiers supplémentaires (banc 29 ddl)

Politiques externes chargées localement via `TALOS_EXT` (non redistribuées dans le dépôt) :
- **`unitree_rl_mjlab`** (Unitree Robotics, Apache-2.0) : politique G1 29 ddl (`velocity/v0/policy.onnx`).
- **GR00T-WholeBodyControl** (`decoupled_wbc`, NVIDIA, Apache-2.0) : contrôleur découplé `GR00T-WholeBodyControl-Walk.onnx` (15 ddl bas du corps + bras PD).
- **Holosoma** (Amazon FAR / Stanford, Apache-2.0) : politique locomotion `fastsac_g1_29dof.onnx`.

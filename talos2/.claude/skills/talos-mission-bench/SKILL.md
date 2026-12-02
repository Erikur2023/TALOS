---
name: talos-mission-bench
description: Lancer des missions MuJoCo CPU et des benchmarks TALOS (talos2/mujoco_g1/run.py, benchmark.py, rl/eval_cpu.py), choisir robot/mode/relief, lire results/*/benchmark.json, connaître le seuil de chute et les variables TALOS_*. À utiliser pour « relancer le benchmark », « tester un robot sur 16 graines », « mesurer les pentes sur CPU », ou avant de citer un chiffre de réussite.
---

# Missions et benchmarks (MuJoCo CPU, Windows)

Depuis la racine `talos2/` (Python 3.12, mujoco, torch, onnxruntime, pyyaml). Pas de GPU nécessaire.

## Une mission : `talos2/mujoco_g1/run.py`
```bash
python -m talos2.mujoco_g1.run --seed 105 --relief 0.4 --delivery --lidar3d        # sans affichage
python -m talos2.mujoco_g1.run --seed 105 --relief 0.4 --delivery --viewer         # visionneuse MuJoCo
```
Flags : `--seed` (100), `--dr` (odométrie seule, sans recalage), `--viewer`, `--relief` (1,0), `--max-time`, `--lidar3d`, `--osm`, `--delivery`.
`run(seed, ..., robot=...)` : le G1 12 ddl Unitree = `G1Mission` ; les autres robots passent par `quad.QuadMission` (Go1) ou `quad.ExtMission` (humanoïdes / politiques tierces), même `Navigator`.

## Benchmark : `talos2/mujoco_g1/benchmark.py`
```bash
python -m talos2.mujoco_g1.benchmark --seeds 100 116 --relief 1.0 --robot go1 \
   --policy results/rl/go1_terrain_ua_long/policy.npz --out results/mujoco_xxx --procs 12
```
Flags : `--seeds A B` (graines `range(A,B)`, défaut 100 116 = 16 missions), `--relief` (défaut 0,4 ; ×1,0 = cas dur non atténué),
`--mode {lidar2d,lidar3d,osm}`, `--no-dr` (saute la référence odométrie seule), `--procs` (12), `--out` (défaut `results/mujoco`),
`--robot {g1,go1,unitree_mjlab,gr00t_wbc,isaac_go1_rough,holo_g1}`, `--policy` (Go1 : `policy.npz`, positionne `TALOS_GO1_POLICY`).
Sortie : `<out>/benchmark.json` (n, success + IC95 de Wilson, falls, erreurs de localisation, `statuses` : chute / blocage / temps / `error: ...`).
Une mission qui plante compte comme échec (`error: ...`) : lire les statuts, pas seulement le taux. Une mission dure 5-10 min simulées ; prévoir 20+ min pour 16 graines.
Les robots tiers exigent que les dépôts soient dans `../ext` (voir `talos-ext-policies`) ; `ext_policies.available()` liste ce qui est présent.

## Tests
`python -m pytest -q` (dossier `tests/` : test_core, test_quad, test_v2, test_planner_risk, test_real, test_app ; ~4 min selon le README).

## Évaluation pentes CPU : `rl/eval_cpu.py`
`python rl/eval_cpu.py --trials 8` -> `results/robots/slopes_cpu.json` (plan incliné 0-25°, vx 0,5, 15 s, 3 kg, cap initial ±0,1 rad, poussée latérale à 5 s).
Même protocole que `rl/evaluate.py` (GPU) : vérifie le transfert MJX -> MuJoCo C.

## Définition de la chute et paramètres
- Quadrupèdes / ExtMission (`quad.py`) : chute = `walker.upright(d) < 0.5` (tronc incliné de ~60°).
- `rl/eval_cpu.py` : chute = `upright < 0.5` **ou** hauteur du tronc au-dessus du plan < `0.5 * home_z`.
- G1 12 ddl (`run.py`) : hauteur au-dessus du relief < 0,45 m ou gravité projetée z > -0,5.
- Variables d'environnement lues dans le code :
  - `TALOS_GO1_POLICY` : chemin du `policy.npz` Go1 (défaut : `results/rl/go1_terrain_ua/policy.npz`, sinon `go1_sol_plat`) ;
  - `TALOS_PAYLOAD_KG` : charge de `ExtMission` (défaut 3 kg) ;
  - `TALOS_EXT` : dossier des dépôts tiers (défaut `../ext` relatif au dépôt) ;
  - `TALOS_ISAAC_PD=1` (PD au lieu du réseau d'actionneurs Isaac Go1), `TALOS_ISAAC_SCAN_OBST=1` (troncs visibles dans le scan de hauteurs), `TALOS_HOLO_ALGO` (`fastsac` par défaut).

## Tableau mesuré [M] (graines 100-115, relief ×1,0, recalage LiDAR 2D, dépôt)
Sources : README.md (« Comparatif »), RECHERCHE.md §9/9b, NOTES_NUIT.md. Sorties brutes : `results/robots/nav_*.log`, `results/mujoco_step*/benchmark.json`, `results/final_mujoco*/`.

| Robot | Réussites | Chutes | Remarque |
|---|---|---|---|
| G1 12 ddl Unitree (unitree_rl_gym) | 0/16 [M] | 14 | 2 blocages |
| G1 29 ddl Unitree officiel (mjlab) | 0/16 [M] | 7 | 9 blocages |
| G1 29 ddl NVIDIA GR00T | 0/16 [M] | 12 | 4 blocages |
| Go1 NVIDIA Isaac Lab rough | 0/16 [M] | 16 | après 60-90 s ; avec le vrai réseau d'actionneurs : chute médiane à 49 s |
| G1 Amazon Holosoma | 0/16 [M] | 11 | 5 blocages, durée médiane 120 s |
| Go1 TALOS terrain UA | 5/16 [M] | 11 | |
| Go1 TALOS prolongé (+150 M pas) | 9/16 [M] | 5 | 16 graines |
| Go1 TALOS prolongé, 64 missions | 21/64 = 33 % [M] (IC95 23-45 %) | 20 | 19 blocages ; référence 15/64, 32 chutes |
| G1 12 ddl, relief ×0,4, LiDAR 2D / 3D | 13/16 / 10/16 [M] | | odométrie seule 0/16 |
| Sim point, carte arbre par arbre / OSM | 15/16 / 4/16 [M] | | OSM : dégradation à annoncer |

Pentes (README) : Go1 TALOS (0,40 m/s) et Isaac Go1 (0,43) tiennent 20° ; G1 Unitree et GR00T chutent 8/8 à 20°.

## Règle absolue
**Ne jamais publier (README, pitch, IHM) un chiffre qui ne sort pas d'un run reproductible** (noter graines, relief, mode, politique). Convention de RECHERCHE.md :
[M] mesuré chez nous, [P] papier/fabricant, [E] estimation. Toujours donner n et l'IC95 (Wilson) pour un taux : sur 16 graines les écarts sont souvent dans le bruit.
Les chiffres de l'ancien projet racine (`Hackathon/`) sont audités et NON réutilisables (CLAUDE.md).

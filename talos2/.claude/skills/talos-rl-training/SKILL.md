---
name: talos-rl-training
description: Entrainer, reprendre ou évaluer (GPU) les politiques de marche Go1 / G1 de TALOS avec MuJoCo Playground + Brax dans WSL (rl/run.sh, rl/train.py, rl/evaluate.py, scripts nuit*.sh). À utiliser pour toute demande « lancer / reprendre / prolonger un entraînement RL », « checkpoint », « --restore », « épisodes longs », « évaluer les pentes », ou quand un process WSL/GPU doit être lancé ou tué.
---

# Entraînement RL (GPU, WSL) — Go1 / G1

Tout est dans `rl/` (dépôt `talos2/`). Sorties dans `results/rl/<run>/`.

## Environnement (piège principal)
- Le venv `~/talos_rl` existe dans la distro **Ubuntu** de WSL, PAS dans Debian (distro par défaut). Toujours `wsl -d Ubuntu ...`.
- Depuis Git Bash, désactiver la conversion de chemins :
  `MSYS_NO_PATHCONV=1 wsl -d Ubuntu -- bash /mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh train.py ...`
- `rl/run.sh` : active `~/talos_rl`, `MUJOCO_GL=egl`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.85`, se place dans `rl/` et lance `python "$@"`
  (filtre les lignes « Warning »). Donc `bash rl/run.sh <script.py> <args>` ; les chemins relatifs des arguments sont relatifs à `rl/`.
- Installation initiale : `bash rl/setup_wsl.sh && bash rl/fix_versions.sh` (JAX CUDA, MJX, Brax, Playground 0.0.5). GPU de référence : RTX 5060 Laptop 8 Go.

## Entraîner : `rl/train.py`
Flags réels : `--env` (défaut `Go1JoystickRoughTerrain`, aussi `G1JoystickRoughTerrain`), `--run` (nom du dossier de sortie),
`--steps` (défaut 100e6), `--num-envs` (4096), `--terrain {ua,ua_doux,default}`, `--restore`, `--payload` (kg, défaut 3),
`--seed`, `--evals` (12), `--episode-s` (durée d'épisode en s, défaut Playground 20 s), `--no-shaping`.

```bash
bash rl/run.sh train.py --env Go1JoystickRoughTerrain --run go1_terrain_ua_long --terrain ua --payload 3 \
   --steps 150e6 --num-envs 8192 --evals 20 --seed 1 --restore go1_terrain_ua
```
- `--restore NOM` charge `results/rl/NOM/params.pkl` ; un argument finissant par `.pkl` est pris comme chemin de fichier
  (ex. `results/rl/g1_terrain_ua/reprise_8.8M.pkl`, voir `rl/train_g1_reprise.sh`, qui utilise un chemin /mnt/c complet). Seuls les paramètres du réseau sont repris (curriculum), pas l'état de l'optimiseur.
- Curriculum utilisé : sol plat -> `--terrain ua_doux` -> `--terrain ua` (voir `rl/train_all.sh`, `rl/train_g1.sh`, `rl/train_g1_fin.sh`).
- Mise en forme de récompense `SHAPING` (dans train.py) appliquée par défaut ; `--no-shaping` pour la couper.
- `--episode-s 50` : épisodes de 50 s (les chutes en mission arrivent après 60-90 s) ; ctrl_dt = 0,02 s pour Go1 et G1.
- `nan_guard(env)` (train.py) : le G1 + randomisation de domaine diverge (~1 robot / 128) ; l'épisode concerné est terminé, obs nettoyées. Ne pas l'enlever.
- Checkpoint : à chaque évaluation intermédiaire, `results/rl/<run>/checkpoint.pkl` (+ `checkpoint.json` avec le pas) est écrit de façon atomique.
  Reprise après coupure/veille : `--restore results/rl/<run>/checkpoint.pkl` (chemin fichier ; relatif à `rl/` donc préférer le chemin /mnt/c complet, comme `train_g1_reprise.sh`).
  Penser à réduire `--steps` du nombre de pas déjà faits.
- Sorties finales : `params.pkl`, `policy.npz` (MLP numpy, utilisé par `talos2/mujoco_g1/quad.py`), `config.json`, `progress.json`, `terrain.png`.
- Charge utile : `--payload` kg ajoutés sur `trunk` (Go1) ou `torso_link` (G1).

## Évaluer : `rl/evaluate.py` (GPU, MJX)
`bash rl/run.sh evaluate.py` : pentes 0-25° (128 robots, vx 0,5, 15 s) et terrains UA inédits (graines 101-102, 256 robots).
La liste des runs évalués est la constante `RUNS` en tête du fichier : **y ajouter le nouveau run** pour qu'il soit évalué.
Sorties : `results/robots/slopes.json`, `results/robots/benchmark.json`, `results/rl/<run>/eval.json`.
Évaluation CPU sans GPU : skill `talos-mission-bench` (`rl/eval_cpu.py`).

## Enchaînements de nuit (modèle à copier)
`rl/nuit.sh`, `rl/nuit2.sh`, `rl/train_g1_reprise.sh`, `rl/eval_seul.sh` : variable `R=/mnt/c/.../rl/run.sh`, plusieurs `bash $R train.py ...`, puis
`bash $R evaluate.py`, puis un `echo ..._TERMINEE` (marqueur à chercher dans le log). Lancement type en arrière-plan :
```bash
MSYS_NO_PATHCONV=1 wsl -d Ubuntu -- bash -c "nohup bash /mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/nuit2.sh > /mnt/c/Users/fredb/Documents/Hackathon/talos2/results/rl/nuit2.log 2>&1 &"
```
Suivre : `tail` du log et `results/rl/<run>/progress.json`.

## GPU et processus : ne pas se tuer soi-même
- 8 Go de GPU avec `MEM_FRACTION=0.85` : **un seul entraînement (ou évaluation) à la fois**. Vérifier avant :
  `wsl -d Ubuntu -- nvidia-smi` et `wsl -d Ubuntu -- pgrep -af "python.*train"`.
- Ne PAS faire `pkill -f train.py` depuis un `bash -c "..."` dont la ligne de commande contient « train.py » : `-f` tue ton propre shell.
  Lire les PID avec `pgrep -af "python.*train"` puis `kill <PID>` ciblé (ou motif à crochet : `pkill -f "python train[.]py"`).
- Mise en veille du PC = process WSL gelé/tué : d'où les checkpoints ; lire `checkpoint.json` avant de relancer.
- Divergences NaN G1 : sondes dans `rl/probe_g1nan*.py`, `rl/diag_g1.sh` (diagnostic uniquement).

## Résultats connus (ne pas refaire à l'aveugle)
Go1 curriculum UA : 5/16 missions ; prolongé (+150 M pas) : 9/16 sur 16 graines et 21/64 sur 64 missions [M].
G1 29 ddl maison (200 M pas puis +150 M) : récompense plateau ~7,3, chutes dès le sol plat, inutilisable en mission. Détails : skill `talos-research-index`.

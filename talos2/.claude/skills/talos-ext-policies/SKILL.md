---
name: talos-ext-policies
description: Brancher, modifier ou charger en sécurité des politiques de marche pré-entraînées tierces (Unitree mjlab, NVIDIA GR00T WBC, Isaac Lab Go1, Amazon Holosoma) dans talos2/mujoco_g1/ext_policies.py. À utiliser pour ajouter un nouveau robot/politique tiers, comprendre leurs conventions obs/action, retrouver où sont les poids (../ext), ou rédiger les crédits obligatoires du hackathon.
---

# Politiques tierces (`talos2/mujoco_g1/ext_policies.py`)

Chaque politique = un couple `(spec_fn, Walker)` dans `REGISTRY` (fin du fichier) : `holo_g1`, `unitree_mjlab`, `gr00t_wbc`, `isaac_go1_rough`.
Interface commune d'un Walker (la même que `quad.Go1Walker`) : `reset(d)`, `control_step(m, d, cmd)` avec `cmd=[vx, vy, wz]`, `upright(d)`, attributs `home_z`, `label`.
`quad.ExtMission` (`talos2/mujoco_g1/quad.py`) construit la scène via `spec_fn(payload_kg)`, instancie `Walker(m)` et branche le même `Navigator`.
`ext_policies.available()` liste les clés dont les fichiers existent. Sélection en benchmark : `--robot <clé>` (voir `talos-mission-bench`).
Pour ajouter une politique : écrire `xxx_spec(payload_kg)` + `XxxWalker`, l'ajouter à `REGISTRY`, à `available()`, et à `choices` de `--robot` dans `talos2/mujoco_g1/benchmark.py`
(et `eval_cpu.py` si on veut les pentes), puis créditer (voir plus bas).

## Où sont les poids
Dépôts clonés dans `../ext` (dossier frère de `talos2/`, hors dépôt git TALOS ; autre emplacement via `TALOS_EXT`). Présents : `unitree_rl_mjlab`, `GR00T-WholeBodyControl`, `holosoma`, `isaaclab`, `unitree_rl_lab`, `walk-these-ways`.
- `unitree_mjlab` : `../ext/unitree_rl_mjlab/deploy/robots/g1/config/policy/velocity/v0/{exported/policy.onnx, params/deploy.yaml}` ; modèle `src/assets/robots/unitree_g1/xmls/g1.xml`.
- `gr00t_wbc` : `../ext/GR00T-WholeBodyControl/decoupled_wbc/sim2mujoco/resources/robots/g1/` (`policy/GR00T-WholeBodyControl-{Balance,Walk}.onnx`, `g1_gear_wbc.yaml`).
- `holo_g1` : `../ext/holosoma/src/holosoma_inference/holosoma_inference/models/loco/g1_29dof/{fastsac,ppo}_g1_29dof.onnx` (choix par `TALOS_HOLO_ALGO`, défaut fastsac) ; modèle `holosoma/holosoma/data/robots/g1/g1_29dof.xml`.
- `isaac_go1_rough` : `../ext/isaaclab/go1_rough_actor.npz` (acteur MLP 235 -> ... -> 12, ELU) et `../ext/isaaclab/go1_actuator_net.npz` (réseau d'actionneurs). Ce sont des **exports numpy faits à la main** des poids Isaac Lab ; les checkpoints d'origine sont dans `../ext/isaaclab/Isaac-Velocity-Rough-*-v0`.
- Go1 maison : `results/rl/<run>/policy.npz` (voir `talos-rl-training`), exécuteur `quad.py`.

## Conventions (extraits vérifiés dans le code)
- Tous : consigne `cmd = [vx, vy, wz]`, contrôle 50 Hz (`CTRL_DT=0.02`), physique `PHYS_DT=0.005` (200 Hz) ; `upright` = -gravité projetée z.
- `unitree_mjlab` : ONNX, entrée `obs` (98) = gyro bassin, gravité projetée, cmd, phase de marche (période lue dans `deploy.yaml`, 0 si |cmd|<0,1), q - q0, dq, dernière action ; cible = `offset + scale*act` ; PD kp/kd du yaml, couple borné par `scale*kp/0.25` ; couples appliqués via `qfrc_applied`. `home_z` 0,78.
- `gr00t_wbc` : ONNX, entrée `input` = historique de 6 obs de 86 (cmd*cmd_scale, hauteur, rpy, gyro, gravité, q, dq, dernière action) ; 15 ddl (jambes+taille) pilotés, bras tenus à 0 par PD (100 / 0,5) ; Balance si |cmd| <= 0,05 sinon Walk. `home_z` 0,79.
- `holo_g1` : ONNX, entrée `actor_obs` (100 termes **triés par ordre alphabétique**), phase par pied de période 1 s, cible = `Q0 + 0,25*act`, PD aux gains de l'export, couples bornés `TAU`. `home_z` 0,793.
- `isaac_go1_rough` : obs 235 = vitesse linéaire repère tronc, gyro, gravité, cmd, q - q0, dq, dernière action, carte de hauteurs 17x11 (pas 0,1 m, `tronc_z - sol - 0,5` borné ±1, lancers `mj_ray` ; par défaut ne voit que les groupes 0 et 2 = sol, pas les troncs) ; action x 0,25 + pose de repos ; ordre des articulations Isaac `ISAAC_ORDER` != ordre MuJoCo (index `self.idx`). Réseau d'actionneurs 6->32->32->1 (softsign) appliqué comme couple ; `TALOS_ISAAC_PD=1` retombe sur un PD Kp 25 / Kd 0,5.
- Pièges déjà rencontrés : ordre des observations, ordre des articulations, pas de physique (5 ms, pas 2 ms), solveur de contact (`iterations` 10 / `ls_iterations` 20 pour les humanoïdes ; 30 itérations pour le Go1 CPU), friction pieds (0,6-0,8), pas d'auto-collision pour mjlab.

## Règles de chargement sûr (obligatoires)
- **Ne jamais exécuter de pickle ni de TorchScript venant d'une source non fiable** (`torch.load` sans `weights_only=True`, `torch.jit.load`, `pickle.load`, `joblib`). Le chargement exécute du code arbitraire.
- Préférer ONNX (`onnxruntime`, CPUExecutionProvider, comme `_sess`) ou `.npz` (`np.load` sans `allow_pickle`).
- Si seul un `.pt` existe : `torch.load(path, weights_only=True, map_location="cpu")`, ou lire l'archive zip comme tenseurs bruts SANS l'exécuter (méthode utilisée pour `go1_actuator_net.npz` d'après walk-these-ways) et exporter en `.npz`.
- *Walk These Ways* (`../ext/walk-these-ways`) : poids en pickle/TorchScript, volontairement non intégré ; ne pas charger ses `.pt` tels quels.
- Les dépôts propres de TALOS (`results/rl/*/params.pkl`, `checkpoint.pkl`) sont des pickles : ne les charger que s'ils viennent de nos propres runs.
- Ne pas redistribuer les poids tiers dans le dépôt (ils restent dans `../ext`).

## Crédits obligatoires (règlement : contenu tiers non crédité = disqualification)
Toute politique ou modèle ajouté doit apparaître dans `README.md` § « Sources, crédits et licences » avec dépôt, licence et copyright. Déjà crédités : Unitree `unitree_rl_mjlab` (Apache-2.0, © Unitree Robotics) ; NVIDIA GR00T-WholeBodyControl (code Apache-2.0, **poids sous NVIDIA Open Model License**) ; Unitree BSD-3 (`unitree_rl_gym`, `unitree_mujoco`, `unitree_sdk2_python`) ; MuJoCo Playground, Brax, JAX, MuJoCo / MJX (Apache-2.0) ; MuJoCo Menagerie (Go1, G1). **À vérifier/ajouter si absents** : NVIDIA Isaac Lab Go1 (poids rsl_rl, BSD-3), Amazon FAR Holosoma (Apache-2.0), réseau d'actionneurs Go1 de walk-these-ways (MIT) — au moment de la rédaction de ce skill, le README ne les listait pas (`grep -n "Holosoma\|Isaac" README.md` pour revérifier).

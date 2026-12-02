---
license: apache-2.0
tags:
  - reinforcement-learning
  - robotics
  - locomotion
  - mujoco
  - unitree-go1
library_name: numpy
---

# TALOS — politiques de marche Unitree Go1 pour terrain de front accidenté

Ces politiques ont été entraînées pour le projet **TALOS** : un robot de ravitaillement qui navigue sans GNSS. Le
projet a été présenté au hackathon *Humanoid Defense Robot*, Grand Palais, en 2026.

- Code : https://github.com/Erikur2023/TALOS (dossier `talos2/`).
- Entraînement : PPO massivement parallèle sur GPU (Brax + MuJoCo MJX), environnement `Go1JoystickRoughTerrain` de
  MuJoCo Playground 0.0.5.
- Terrain : heightfield « front ukrainien », avec buttes, labours, ornières, cratères et éboulis.
- Charge : 3 kg ; randomisation de domaine.

| Dossier | Entraînement |
|---|---|
| `go1_terrain_ua/` | curriculum sol plat (40 M pas) → terrain doux (40 M) → terrain complet (60 M), récompense remise en forme |
| `go1_sol_plat/` | sol plat seul, 40 M pas (référence) |

## Format

`policy.npz` contient la politique déterministe :
- normalisation des observations : `obs_mean`, `obs_std` ;
- MLP `W0..Wn` / `b0..bn`, activation swish ;
- sortie : `tanh` de la première moitié de la dernière couche.

Exécuteur numpy : `runner_mujoco_quad.py` (`NpPolicy`, `Go1Walker`).

- **Observation (48)** : vitesse locale, gyro, gravité, angles − pose de repos, vitesses articulaires, dernière action,
  consigne (vx, vy, wz).
- **Action** : pose de repos + 0,5 × action ; PD Kp 35 / Kd 0,5 ; commande 50 Hz, physique 250 Hz.
- **MuJoCo CPU** : 30 itérations de solveur.

## Résultats mesurés (MuJoCo CPU, 3 kg, consigne 0,5 m/s)

Pentes, 8 essais par pente :

| Politique | 0° | 10° | 15° | 20° | 25° |
|---|---|---|---|---|---|
| `go1_terrain_ua` | 0,47 m/s | 0,49 | 0,39 | 0,40, 0 chute | −0,13, 0 chute |
| `go1_sol_plat` | 0,50 | 0,37 | 8/8 chutes | 3/8 chutes | 8/8 chutes |

Missions complètes TALOS (16 graines, relief réel non atténué, recalage LiDAR, dépôt) :

| Politique | Réussites |
|---|---|
| `go1_terrain_ua` | **5/16** (11 chutes) |
| Références : G1 Unitree 12 ddl, G1 29 ddl Unitree officiel, NVIDIA GR00T WBC, NVIDIA Isaac Lab Go1 rough | 0/16 |

## Limites

- Résultats en simulation uniquement (transfert MJX → MuJoCo CPU vérifié) ; **non testé sur robot réel**.
- Les chutes restantes viennent de l'écart entre le terrain d'entraînement (20 m, pas de 8 cm) et celui des missions
  (300 m, pas de 1 m, 5 à 10 min de marche).

## Crédits

- MuJoCo Playground (Google DeepMind, Apache-2.0) : environnements, récompenses, randomisation, hyperparamètres PPO.
- Brax, JAX, MuJoCo / MJX (Apache-2.0).
- Modèle Unitree Go1 de MuJoCo Menagerie (BSD-3-Clause).

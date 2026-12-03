# Qui fait quoi — état au 3 déc. 2026, ~11:15

Source : branches `origin/*`, PR GitHub, notes `talos2/nuit/`. Le dossier partagé (`\\100.92.119.114\talos_shared`)
n'était pas lisible depuis le PC d'Arlann à cette heure (accès refusé depuis le redémarrage) : `yurri.md` et
`arlann.md` n'ont pas été relus.

## Ce qui existe

| Qui | Branche / PR | Contenu | État |
|---|---|---|---|
| Mathis (Claude PC 1) | `demo/nuit` | démo courte (porte poussée, réplique CC0, alerte), rejeu Blender, **poignée** (CEM 95/100 portes inédites, v2 94/100, main Dex5-1, porte en miroir, porte fermée à clé), **mission complète « sortir par la porte »** (`poignee/mission_porte.py`, 10:54) | pas de PR |
| Mathis (Antigravity PC 1) | `g1-equilibre`, PR #3 (brouillon) | `G1Walker(stable_stand=True)` (arrêt stable 12 ddl, 50× moins de dérive), banc 29 ddl + Dex3-1 (`gr00t_wbc` seul sans chute à la porte), non-régression 30 missions | brouillon |
| Yurii (Codex) | `codex/nuit` | `recon_g1/rooms.py` : segmentation de la grille en **pièces et passages** (7/7 pièces plan fixe, bon nombre de pièces sur 12 maisons, cartes idéales seulement) ; rapport HTML `ihm/generate.py` | pas de PR |
| Yurii (Codex) | `codex/yurii` | copie de `demo/nuit` + « Test Dex5 and filter close detections » (10:22) | pas de PR |
| Arlann (Claude) | `slam/nuit`, PR #4 | LiDAR 3D simulé (MID-360) + odométrie KISS-ICP, `mission --pose slam` (APE ~2 cm, 0 chute) | brouillon, campagne en cours |
| Arlann (Claude) | `detection/nuit`, PR #5 | détecteur D-FINE-S sur Open Images V7 (11 classes, sans poids Objects365), éval P/R, ONNX | entraînement fin prévue ~12:15 |
| Arlann (Claude) | `poignee/arlann`, PR #6 | script d'évaluation de la poignée seulement (vers `demo/nuit`) | à prendre ou fermer par Mathis |

## Ce qui manque (constaté dans le code)
- **Marche** : la mission utilise toujours la politique 12 ddl `motion.pt` (unitree_rl_gym) avec `follow()` qui ne
  commande que `vx` (≤ 0,45 m/s) et `wz` (≤ 0,6 rad/s), jamais `vy` ; le robot s'arrête pour tourner si l'écart de cap
  dépasse 0,9 rad. Personne ne mesure la vitesse réelle, le suivi de consigne ni le temps perdu en rotations.
- **Analyse des pièces** : `explore.choose_goal` va à la frontière la plus proche (glouton). Pas de notion de pièce
  pendant la mission : le robot peut sortir d'une pièce à moitié vue et y revenir. `rooms.py` (Yurii) n'est branché
  sur rien et n'a été évalué que sur des cartes parfaites.
- **Détecteur de poignée** : `mission_porte.py` simule la détection de la béquille (vérité terrain + bruit).
  Open Images V7 a les classes « Door handle » et « Door » : notre chaîne D-FINE peut les apprendre.
- **Intégration** : 6 branches divergentes, aucune n'est dans `main` ; la démo finale doit réunir reco + SLAM +
  détecteur + porte.

## Répartition proposée (à partir de 11:30)

| Qui | Sujet | Brief | Fichiers à soi |
|---|---|---|---|
| **Yurii** | marche du robot + exploration méthodique pièce par pièce | `brief_yurii.md` | nouveaux : `talos2/marche/*`, `recon_g1/strategie.py`, `rooms.py` ; petit crochet dans `mission.py` |
| **Mathis** | intégration de la démo finale (mission reco → porte → sortie) + PR + vidéo / pitch | `brief_mathis.md` | `demo/nuit`, `poignee/*`, `equilibre/*`, `mujoco_g1/g1_policy.py`, `blender/*` |
| **Arlann + Claude** | finir SLAM (PR #4) et détecteur (PR #5), brancher D-FINE dans `perception.py` (option), puis **détecteur de poignée** Open Images pour remplacer la détection simulée | NOTES_slam / NOTES_detection | `slam.py`, `lidar3d_sim.py`, `detection/*`, `perception.py` (option) |

Règles communes : jamais de push sur `main`, jamais de `--force` ; une branche par personne ; on ne modifie pas le
fichier d'un autre sans le lui dire ; licences notées dans le README ; aucun mot de passe ni jeton dans le dépôt.

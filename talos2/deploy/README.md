# TALOS sur Unitree Go2 EDU : procédure

Tout passe par les services officiels du Go2 (SDK `unitree_sdk2_python`, DDS CycloneDDS 0.10.2). Le même nœud de
navigation (`talos_go2_node.py`) tourne contre notre simulateur et contre le robot.

## 1. Installation (une fois, WSL Ubuntu ou PC Ubuntu de l'équipe)

```bash
bash deploy/setup_dds_wsl.sh      # venv ~/unitree_dds : Python 3.11, CycloneDDS 0.10.2 compilé, SDK Unitree, TALOS
```

## 2. Validation exigée par Innov8 (simulateur officiel `unitree_mujoco`)

```bash
bash deploy/run_dds_check.sh                       # Go2 officiel + notre contrôleur bas niveau, 25 s, scène Unitree
bash deploy/run_mission_dds.sh 105 2 1500          # mission TALOS complète : simulateur « services Go2 » + nœud
```
Résultats dans `results/dds/` (`mission_<graine>.json` = vérité terrain, `node_<graine>.log` = estimation).
Pour la démo avec fenêtre : `unitree_mujoco/simulate_python/unitree_mujoco.py` (config `ROBOT = "go2"`).

## 3. Jour J : vrai Go2 EDU

Réseau (README CMU `autonomy_stack_go2`, à vérifier sur place) : port Ethernet arrière du robot en 192.168.123.18,
PC en **192.168.123.100**, masque 255.255.255.0. Domaine DDS 0.

1. Vérifier les topics : `rt/sportmodestate` publié ? `rt/utlidar/cloud` publié, repère `utlidar_lidar` ou `odom` ?
   Le L1 se met en marche avec `rt/utlidar/switch` = "ON" (exemple SDK `go2_utlidar_switch.py`).
2. Robot debout en mode sport (télécommande ou appli). **Ne pas** passer en mode bas niveau pour TALOS : c'est le
   contrôleur Unitree qui marche, TALOS n'envoie que `Move(vx, 0, wz)`.
3. Fichier mission : carte a priori + départ + cap + but (à écrire ; aujourd'hui le nœud lit
   `results/dds/mission_<graine>_meta.json` produit par le simulateur).
4. Lancer, télécommande en main (l'arrêt d'urgence reste celui d'Unitree) :
   ```bash
   bash deploy/_py.sh deploy/talos_go2_node.py --domain 0 --net <interface> --auto-recovery --camera-every 5
   ```
   `--unitree-avoid` ajoute l'évitement d'obstacles d'Unitree sous notre planification.

## Ce qui diffère entre simulation et robot

| | Simulation (`sim_go2_mission.py`) | Robot réel |
|---|---|---|
| Marche | notre politique RL | contrôleur Unitree (propriétaire) |
| Odométrie `rt/sportmodestate` | vérité × (1 ± 3 %) + bruit (hypothèse) | estimateur Unitree |
| L1 | rayons MuJoCo, 2 160 pts / 0,1 s, bruit 2 cm (`--l1-noise`) | réel : plus bruité, obstacles < 0,3 m mal vus (CMU) |
| Auto-occultation pattes | absente | filtrée par une boîte (`SELF_BOX`) |

## Repli si le robot n'est pas un EDU

Sans SDK, passer par WebRTC (projet communautaire `go2_ros2_sdk`, non testé ici).

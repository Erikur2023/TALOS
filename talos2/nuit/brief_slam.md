# Brief : localisation sans la pose du simulateur (Claude, PC Arlann, branche `slam/nuit`)

## Pourquoi
Toutes les missions actuelles utilisent la pose exacte fournie par MuJoCo. C'est la première limite relevée par la
revue (cahier des charges, exigences ENF-10 et ENF-11). Sans localisation réaliste, les chiffres de reconnaissance ne
valent rien pour le robot réel.

## Objectif de la nuit
1. **LiDAR 3D simulé** (`recon_g1/lidar3d_sim.py`) : imiter le Livox MID-360 de la tête du G1 (360° horizontal,
   ~−7° à +52° vertical, motif non répétitif, ~10 Hz) avec `mujoco.mj_multiRay` depuis la tête, sol et murs inclus,
   robot exclu, bruit de distance (σ ≈ 2 cm) et pertes. Hypothèses marquées ASSUMPTION dans le code (champ exact du
   MID-360 non vérifié). Plus une IMU simulée (gyro + accéléro, bruit et biais).
2. **Odométrie LiDAR** (`recon_g1/slam.py`) : KISS-ICP (MIT, `pip install kiss-icp`, https://github.com/PRBonn/kiss-icp).
   Si KISS-ICP ne s'installe pas sous Windows, écrire une odométrie ICP point-plan simple en numpy/scipy et le noter.
   Pas de FAST-LIO2 (GPL-2.0).
3. **Mesure** : sur des missions enregistrées (plan fixe graines 0–5 et 3 maisons aléatoires), erreur de pose APE et
   dérive en % de la distance, contre la vérité terrain MuJoCo. Script reproductible, résultats en JSON.
4. **Branchement** : option `--pose slam` dans `mission.py` (la pose vraie reste le défaut) : carte d'occupation,
   exploration et placement des objets utilisent la pose estimée. Relancer le plan fixe graines 0–5 avec `--pose slam`
   et comparer au tableau du README (objets trouvés, faux positifs, erreur de position, chutes).

## Réussi si
- erreur de pose médiane mesurée et publiée, avec la commande ;
- `--pose slam` tourne de bout en bout sur 6 graines ; la perte de performance est mesurée honnêtement ;
- tests ajoutés (LiDAR simulé : nombre de points, robot exclu ; odométrie : erreur bornée sur un trajet court).

## Fichiers
À toi : `mission.py`, `explore.py`, `slam.py`, `lidar3d_sim.py`. Ne pas toucher `building.py`, `perception.py`,
`tracker.py`. Préparation du PC : `git clone https://github.com/Erikur2023/TALOS.git`, puis à la racine
`git clone https://github.com/unitreerobotics/unitree_rl_gym`, `pip install -r talos2/requirements.txt`,
`cd talos2`, `python -m talos2.recon_g1.fetch`, `python -m pytest -q`.

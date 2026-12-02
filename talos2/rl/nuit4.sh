#!/usr/bin/env bash
# Nuit 4 : v5 = 5 blocs de 200 M de pas (1 Md au total, ~5 h a ~58k pas/s), chaque bloc repris du precedent.
# Config du v4 (tuiles de mission, cout d'orientation relatif a la pente, episodes 50 s, sans poussees).
# Le terrain est retire a chaque bloc (graine differente) ; un policy.npz par bloc pour pouvoir choisir le meilleur.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
prev=go1_terrain_ua_v4
i=0
for c in a b c d e; do
  i=$((i+1))
  bash $R train.py --env Go1JoystickRoughTerrain --run go1_terrain_ua_v5$c --terrain mission --payload 3 --steps 200e6 --num-envs 8192 --evals 8 --seed $((10+i)) --episode-s 50 --slope-reward --restore $prev
  prev=go1_terrain_ua_v5$c
done
echo NUIT4_TERMINEE

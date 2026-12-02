#!/usr/bin/env bash
# Nuit 6 : politique Go1 AVEC scan de hauteurs (oracle + bruit 2 cm), depuis zero, 6 blocs de 250 M (1,5 Md de pas),
# tuiles de mission, cout d'orientation relatif a la pente, episodes 50 s. Un policy.npz par bloc.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
prev=""
for c in a b c d e f; do
  r=""; [ -n "$prev" ] && r="--restore $prev"
  bash $R train.py --env Go1JoystickRoughTerrain --run go1_hs_$c --terrain mission --payload 3 --steps 250e6 --num-envs 8192 --evals 8 --seed $((50+$(printf %d "'$c"))) --episode-s 50 --slope-reward --heightscan $r
  prev=go1_hs_$c
done
echo NUIT6_TERMINEE

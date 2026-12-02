#!/usr/bin/env bash
# Jour 7 : scan de hauteurs en REPRISE de v5e (chirurgie expand_obs.py : poids nuls sur les 45 nouvelles entrees),
# 8 blocs de 200 M. Reprise automatique depuis checkpoint.pkl si un bloc plante (CUDA_ERROR_ILLEGAL_ADDRESS la nuit 6).
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
D=/mnt/c/Users/fredb/Documents/Hackathon/talos2/results/rl
prev=go1_v5e_hs0
for c in a b c d e f g h; do
  run=go1_v5hs_$c
  src=$prev
  for try in 1 2 3; do
    bash $R train.py --env Go1JoystickRoughTerrain --run $run --terrain mission --payload 3 --steps 200e6 --num-envs 8192 --evals 8 --seed $((70+$(printf %d "'$c"))) --episode-s 50 --slope-reward --heightscan --restore $src
    [ -f $D/$run/policy.npz ] && break
    echo "BLOC $run PLANTE (essai $try)"; sleep 30
    [ -f $D/$run/checkpoint.pkl ] && src=$D/$run/checkpoint.pkl
  done
  prev=$run
done
echo NUIT7_TERMINEE

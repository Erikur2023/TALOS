#!/usr/bin/env bash
# Trot diagonal pour le Go2 (rl/trot_reward.py) : reprise de go2_hs_c (modele aligne Unitree, 9/16), 4 blocs de 200 M.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
D=/mnt/c/Users/fredb/Documents/Hackathon/talos2/results/rl
prev=go2_hs_c
for c in a b c d; do
  run=go2_trot_$c
  src=$prev
  for try in 1 2 3; do
    bash $R train.py --robot go2 --trot --env Go1JoystickRoughTerrain --run $run --terrain mission --payload 3 --steps 200e6 --num-envs 8192 --evals 8 --seed $((90+$(printf %d "'$c"))) --episode-s 50 --slope-reward --heightscan --restore $src
    [ -f $D/$run/policy.npz ] && break
    echo "BLOC $run PLANTE (essai $try)"; sleep 30
    [ -f $D/$run/checkpoint.pkl ] && src=$D/$run/checkpoint.pkl
  done
  prev=$run
done
echo NUIT10_TERMINEE

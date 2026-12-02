#!/usr/bin/env bash
# Jour 8 : Unitree Go2 (robot du hackathon). Modele rl/go2_model.py (parametres Menagerie Go2 au format Go1).
# Reprise de go1_v5hs_c (meilleure politique Go1 : 32/64 missions neuves), 4 blocs de 200 M sur tuiles de mission.
# Attend la fin du bloc go1_v5hs_g puis arrete nuit7 (blocs d-f en recul, le GPU sert au Go2).
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
D=/mnt/c/Users/fredb/Documents/Hackathon/talos2/results/rl
while [ ! -f $D/go1_v5hs_g/policy.npz ]; do sleep 30; done
pkill -f nuit7.sh; sleep 2; pkill -f "run go1_v5hs_h"; sleep 20
prev=go1_v5hs_c
for c in a b c d; do
  run=go2_hs_$c
  src=$prev
  for try in 1 2 3; do
    bash $R train.py --robot go2 --env Go1JoystickRoughTerrain --run $run --terrain mission --payload 3 --steps 200e6 --num-envs 8192 --evals 8 --seed $((80+$(printf %d "'$c"))) --episode-s 50 --slope-reward --heightscan --restore $src
    [ -f $D/$run/policy.npz ] && break
    echo "BLOC $run PLANTE (essai $try)"; sleep 30
    [ -f $D/$run/checkpoint.pkl ] && src=$D/$run/checkpoint.pkl
  done
  prev=$run
done
echo NUIT8_TERMINEE

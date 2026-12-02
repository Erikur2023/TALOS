#!/usr/bin/env bash
# Demarche bio (rl/trot_reward.py v2 : appui selon la vitesse, 4 pieds a l arret, trot seulement vite) depuis go2_hs_c.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
D=/mnt/c/Users/fredb/Documents/Hackathon/talos2/results/rl
export TROT_SCALE=0.5 TROT_AIR=0.2
prev=go2_hs_c
for c in a b c; do
  run=go2_bio_$c
  bash $R train.py --robot go2 --trot --env Go1JoystickRoughTerrain --run $run --terrain mission --payload 3 --steps 200e6 --num-envs 8192 --evals 8 --seed $((130+$(printf %d "'$c"))) --episode-s 50 --slope-reward --heightscan --restore $prev
  [ -f $D/$run/policy.npz ] || { echo "BLOC $run PLANTE"; break; }
  prev=$run
done
echo NUIT12_TERMINEE

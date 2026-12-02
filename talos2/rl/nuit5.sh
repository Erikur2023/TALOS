#!/usr/bin/env bash
# v6 : un seul facteur change par rapport a v5e = poussees aleatoires (--push 1.0). 2 blocs de 200 M.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
prev=go1_terrain_ua_v5e
for c in a b; do
  bash $R train.py --env Go1JoystickRoughTerrain --run go1_terrain_ua_v6$c --terrain mission --payload 3 --steps 200e6 --num-envs 8192 --evals 8 --seed $((30+$(printf %d "'$c"))) --episode-s 50 --slope-reward --push 1.0 --restore $prev
  prev=go1_terrain_ua_v6$c
done
echo NUIT5_TERMINEE

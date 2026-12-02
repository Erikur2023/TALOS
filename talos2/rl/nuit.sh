#!/usr/bin/env bash
# Nuit : prolonge les entrainements (points de reprise toutes les ~8 min), puis evaluation MJX.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
P=/mnt/c/Users/fredb/Documents/Hackathon/talos2/results/rl
bash $R train.py --env Go1JoystickRoughTerrain --run go1_terrain_ua_long --terrain ua --payload 3 --steps 150e6 --num-envs 8192 --evals 20 --seed 1 --restore go1_terrain_ua
bash $R train.py --env G1JoystickRoughTerrain --run g1_terrain_ua_long --terrain ua --payload 3 --steps 150e6 --evals 20 --seed 1 --restore g1_terrain_ua
bash $R evaluate.py
echo NUIT_TERMINEE

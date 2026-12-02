#!/usr/bin/env bash
# Nuit 2 : Go1 en episodes de 50 s (au lieu de 20 s), repris depuis go1_terrain_ua_long, puis evaluation.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
bash $R train.py --env Go1JoystickRoughTerrain --run go1_terrain_ua_v3 --terrain ua --payload 3 --steps 150e6 --num-envs 8192 --evals 20 --seed 2 --episode-s 50 --orientation -1.0 --push 1.5 --restore go1_terrain_ua_long
bash $R evaluate.py
echo NUIT2_TERMINEE

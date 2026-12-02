#!/usr/bin/env bash
# Nuit 3 : v4 = long + terrain tuiles de mission + cout d'orientation relatif a la pente. Attend la fin de nuit2.sh.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
L=/mnt/c/Users/fredb/Documents/Hackathon/talos2/results/rl/nuit2.log
while ! grep -q NUIT2_TERMINEE $L; do sleep 20; done
bash $R train.py --env Go1JoystickRoughTerrain --run go1_terrain_ua_v4 --terrain mission --payload 3 --steps 100e6 --num-envs 8192 --evals 10 --seed 3 --episode-s 50 --slope-reward --restore go1_terrain_ua_long
bash $R evaluate.py
echo NUIT3_TERMINEE

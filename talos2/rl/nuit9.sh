#!/usr/bin/env bash
# Relevage apres chute (Go1Getup, MuJoCo Playground) avec la charge de 3 kg : le vrai Go2 a le sien (AutoRecovery
# Unitree) ; en simulation, ce reflexe permet de reprendre la mission au lieu de l'echouer.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
bash $R train.py --env Go1Getup --run go1_getup --terrain default --payload 3 --steps 100e6 --num-envs 8192 --evals 6 --seed 91
echo NUIT9_TERMINEE

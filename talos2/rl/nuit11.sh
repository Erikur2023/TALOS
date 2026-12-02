#!/usr/bin/env bash
# Trot assoupli sur terrain de mission : reprise de go2_trot_c (trot parfait mais 0/64 missions, episodes plus courts que go2_hs_c).
# Poids trot 0,8 -> 0,3 et feet_air_time 0,6 -> 0,3 : la stabilite reprend le dessus, le rythme diagonal reste encourage.
R=/mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh
D=/mnt/c/Users/fredb/Documents/Hackathon/talos2/results/rl
export TROT_SCALE=0.3 TROT_AIR=0.3
prev=go2_trot_c
for c in a b c; do
  run=go2_trotr_$c
  bash $R train.py --robot go2 --trot --env Go1JoystickRoughTerrain --run $run --terrain mission --payload 3 --steps 200e6 --num-envs 8192 --evals 8 --seed $((110+$(printf %d "'$c"))) --episode-s 50 --slope-reward --heightscan --restore $prev
  [ -f $D/$run/policy.npz ] || { echo "BLOC $run PLANTE"; break; }
  prev=$run
done
echo NUIT11_TERMINEE

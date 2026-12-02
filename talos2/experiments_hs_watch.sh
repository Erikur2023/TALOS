#!/usr/bin/env bash
# Teste chaque bloc 'scan de hauteurs' sur 16 missions (LiDAR 3D, carte de hauteurs ORACLE), puis 64 missions sur le dernier.
cd /c/Users/fredb/Documents/Hackathon/talos2
mkdir -p results/hs
for c in a b c d e f; do
  while [ ! -f results/rl/go1_hs_$c/policy.npz ]; do sleep 30; done
  sleep 20
  python -m talos2.mujoco_g1.benchmark --robot go1 --mode lidar3d --policy results/rl/go1_hs_$c/policy.npz --seeds 100 116 --relief 1.0 --no-dr --procs 8 --out results/hs/bench16_$c > results/hs/bench16_$c.log 2>&1
done
python -m talos2.mujoco_g1.benchmark --robot go1 --mode lidar3d --policy results/rl/go1_hs_f/policy.npz --seeds 100 164 --relief 1.0 --no-dr --procs 12 --out results/hs/bench64_f > results/hs/bench64_f.log 2>&1
echo FIN > results/hs/done

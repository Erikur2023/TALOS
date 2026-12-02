#!/usr/bin/env bash
# Bench 16 missions (LiDAR 3D) du Go2 apres chaque bloc de rl/nuit8.sh
cd /c/Users/fredb/Documents/Hackathon/talos2
mkdir -p results/go2
for c in a b c d; do
  while [ ! -f results/rl/go2_hs_$c/policy.npz ]; do sleep 30; done
  sleep 20
  python -m talos2.mujoco_g1.benchmark --robot go2 --mode lidar3d --policy results/rl/go2_hs_$c/policy.npz --seeds 100 116 --relief 1.0 --no-dr --procs 8 --out results/go2/bench16_$c > results/go2/bench16_$c.log 2>&1
done
echo FIN > results/go2/done

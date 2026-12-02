#!/usr/bin/env bash
cd /c/Users/fredb/Documents/Hackathon/talos2
mkdir -p results/v5hs
for c in a b c d e f g h; do
  while [ ! -f results/rl/go1_v5hs_$c/policy.npz ]; do sleep 30; done
  sleep 20
  python -m talos2.mujoco_g1.benchmark --robot go1 --mode lidar3d --policy results/rl/go1_v5hs_$c/policy.npz --seeds 100 116 --relief 1.0 --no-dr --procs 8 --out results/v5hs/bench16_$c > results/v5hs/bench16_$c.log 2>&1
done
echo FIN > results/v5hs/done

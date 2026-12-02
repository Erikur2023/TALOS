#!/usr/bin/env bash
# Teste chaque bloc v5 sur 16 missions CPU des qu'il est fini, puis 64 missions sur le dernier.
cd /c/Users/fredb/Documents/Hackathon/talos2
mkdir -p results/v5
for c in a b c d e; do
  while [ ! -f results/rl/go1_terrain_ua_v5$c/policy.npz ]; do sleep 30; done
  sleep 20
  python -m talos2.mujoco_g1.benchmark --robot go1 --policy results/rl/go1_terrain_ua_v5$c/policy.npz --seeds 100 116 --relief 1.0 --no-dr --procs 6 --out results/v5/bench16_$c > results/v5/bench16_$c.log 2>&1
done
python -m talos2.mujoco_g1.benchmark --robot go1 --policy results/rl/go1_terrain_ua_v5e/policy.npz --seeds 100 164 --relief 1.0 --no-dr --procs 8 --out results/v5/bench64_e > results/v5/bench64_e.log 2>&1
echo FIN > results/v5/done

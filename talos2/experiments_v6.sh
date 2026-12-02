#!/usr/bin/env bash
cd /c/Users/fredb/Documents/Hackathon/talos2
mkdir -p results/v6
# validation sur graines neuves 164-227 (jamais vues)
for n in v5e long; do
  python -m talos2.mujoco_g1.benchmark --robot go1 --policy results/rl/go1_terrain_ua_$n/policy.npz --seeds 164 228 --relief 1.0 --no-dr --procs 8 --out results/v6/val_$n > results/v6/val_$n.log 2>&1
done
for c in a b; do
  while [ ! -f results/rl/go1_terrain_ua_v6$c/policy.npz ]; do sleep 30; done
  sleep 20
  python -m talos2.mujoco_g1.benchmark --robot go1 --policy results/rl/go1_terrain_ua_v6$c/policy.npz --seeds 100 164 --relief 1.0 --no-dr --procs 8 --out results/v6/bench64_$c > results/v6/bench64_$c.log 2>&1
done
echo FIN > results/v6/done

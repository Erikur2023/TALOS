#!/usr/bin/env bash
cd /c/Users/fredb/Documents/Hackathon/talos2; mkdir -p results/wz
for cap in 0.3 0.15; do
 TALOS_WZ_MAX=$cap python -m talos2.mujoco_g1.benchmark --robot go1 --policy results/rl/go1_terrain_ua_long/policy.npz --seeds 100 116 --relief 1.0 --no-dr --procs 6 --out results/wz/cap$cap > results/wz/cap$cap.log 2>&1
done
echo FIN > results/wz/done

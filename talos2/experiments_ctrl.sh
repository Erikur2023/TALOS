#!/usr/bin/env bash
cd /c/Users/fredb/Documents/Hackathon/talos2
while [ ! -f results/risk/done ]; do sleep 10; done
TALOS_RISK_K=0 python -m talos2.mujoco_g1.benchmark --robot go1 --policy results/rl/go1_terrain_ua_long/policy.npz --seeds 100 116 --relief 1.0 --no-dr --procs 6 --out results/risk/k0_control > results/risk/k0_control.log 2>&1
echo FIN > results/risk/done_ctrl

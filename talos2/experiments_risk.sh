#!/usr/bin/env bash
cd /c/Users/fredb/Documents/Hackathon/talos2
for cfg in "30 0.15" "60 0.10"; do set -- $cfg
  TALOS_RISK_K=$1 TALOS_RISK_REF=$2 python -m talos2.mujoco_g1.benchmark --robot go1 --policy results/rl/go1_terrain_ua_long/policy.npz --seeds 100 116 --relief 1.0 --no-dr --procs 6 --out results/risk/k$1_r$2 > results/risk/k$1_r$2.log 2>&1
done
echo FIN > results/risk/done

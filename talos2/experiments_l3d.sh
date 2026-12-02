#!/usr/bin/env bash
cd /c/Users/fredb/Documents/Hackathon/talos2
P=results/rl/go1_terrain_ua_v5e/policy.npz
python -m talos2.mujoco_g1.benchmark --robot go1 --mode lidar3d --policy $P --seeds 100 116 --relief 1.0 --no-dr --procs 8 --out results/v6/l3d_fix > results/v6/l3d_fix.log 2>&1 &
TALOS_GUARD=1 python -m talos2.mujoco_g1.benchmark --robot go1 --mode lidar3d --policy $P --seeds 100 116 --relief 1.0 --no-dr --procs 8 --out results/v6/l3d_fix_guard > results/v6/l3d_fix_guard.log 2>&1 &
wait
python - <<'PY'
import json
for n in ('l3d_fix','l3d_fix_guard'):
    j=json.load(open(f'results/v6/{n}/benchmark.json'))['with_map_matching']
    print(n, j['success'],'/',j['n'],'falls',j['falls'],j['statuses'],'prec',j.get('lidar3d_obst_precision'),'rec',j.get('lidar3d_obst_recall'),'t',j['time_median_s'])
PY

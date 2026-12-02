#!/usr/bin/env bash
# Evaluation d'une variante du laboratoire (Windows, Git Bash) : demarche a 0,2 / 0,6 / 1,0 m/s + 32 missions (164-195).
# Usage : bash rl/lab_eval.sh <run>   -> ajoute une ligne a results/lab/summary.tsv
cd /c/Users/fredb/Documents/Hackathon/talos2
run=$1; P=results/rl/$run/policy.npz
[ -f $P ] || { echo -e "$run\tPAS_DE_POLITIQUE" >> results/lab/summary.tsv; exit; }
g=""
for v in 0.2 1.0; do g="$g | $(VX=$v python experiments/gait_check.py $P go2 2>&1 | tail -1 | sed 's/^[^:]*: //')"; done
python -m talos2.mujoco_g1.benchmark --robot go2 --policy $P --mode lidar3d --relief 1.0 --seeds 164 196 --no-dr --out results/lab/$run > results/lab/$run.bench.log 2>&1
st=$(python -c "import json;d=json.load(open('results/lab/$run/benchmark.json'));import re;s=json.dumps(d);m=re.search(r'\"statuses\": (\{[^}]*\})',s);print(m.group(1) if m else '?')")
ep=$(python -c "import json;p=json.load(open('results/rl/$run/progress.json'));p=p[-1] if isinstance(p,list) else p;print(round(p.get('episode_length',0)))")
echo -e "$run\t$(cat results/rl/$run/lab.txt 2>/dev/null)\tep=$ep\t$st\t$g" >> results/lab/summary.tsv

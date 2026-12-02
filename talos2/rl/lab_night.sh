#!/usr/bin/env bash
# Balayage nocturne du laboratoire de recompenses (rl/reward_lab.py) : chaque variante = STEPS pas depuis BASE,
# entrainee sur GPU (WSL Ubuntu) ; l'evaluation (CPU, Windows) tourne pendant l'entrainement suivant, une a la fois.
# Usage (Git Bash) : bash rl/lab_night.sh "nom:LAB[:VAR=val VAR=val]" ...
# 01/12 : base go2_bio_a et TROT_V3=0 (la v3 en base donnait 2/48 contre 13/48) ; la v3 devient une piste (TROT_V3=1).
cd /c/Users/fredb/Documents/Hackathon/talos2
BASE=${BASE:-go2_bio_a}; STEPS=${STEPS:-100e6}; PFX=${PFX:-lab2}
for spec in "$@"; do
  name=${spec%%:*}; rest=${spec#*:}; lab=${rest%%:*}; extra=""; [ "$rest" != "$lab" ] && extra=${rest#*:}
  run=${PFX}_$name
  if [ ! -f results/rl/$run/policy.npz ]; then
    echo "$(date +%H:%M) train $run LAB=$lab $extra"
    powershell.exe -Command "wsl -d Ubuntu bash -c 'export TROT_SCALE=0.5 TROT_AIR=0.2 TROT_V3=0 LAB=$lab $extra; bash /mnt/c/Users/fredb/Documents/Hackathon/talos2/rl/run.sh train.py --robot go2 --trot --env Go1JoystickRoughTerrain --run $run --terrain mission --payload 3 --steps $STEPS --num-envs 8192 --evals 5 --seed 300 --episode-s 50 --slope-reward --heightscan --restore $BASE'" > results/lab/$run.train.log 2>&1
    echo "$lab $extra base=$BASE" > results/rl/$run/lab.txt 2>/dev/null
  fi
  ( until mkdir results/lab/.evallock 2>/dev/null; do sleep 20; done; bash rl/lab_eval.sh $run; rmdir results/lab/.evallock ) &
done
wait
echo "$(date +%H:%M) LAB_NIGHT_TERMINE"

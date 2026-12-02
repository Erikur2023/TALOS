#!/bin/bash
cd "$(dirname "$0")/.."
export DIAG_MAXT=120
run() { tag=$1; shift; env "$@" python experiments/isaac_diag_run.py --seeds 100 108 --tag $tag --procs 8 > experiments/out/$tag.txt 2>&1; head -1 experiments/out/$tag.txt; }
mkdir -p experiments/out
run base A=1
run pd TALOS_ISAAC_PD=1
run cg DIAG_SOLVER=CG
run newton100 DIAG_ITER=100 DIAG_LS=50
run dt002 DIAG_DT=0.002
run impratio10 DIAG_IMPRATIO=10
run pyramidal DIAG_CONE=pyramidal
run fric15 DIAG_FRIC=1.5
run fric05 DIAG_FRIC=0.5
run vx03 DIAG_VXCAP=0.3
run vx02 DIAG_VXCAP=0.2
run wz02 DIAG_WZCAP=0.2
run noyaw DIAG_NOCMDYAW=1
run flatscan DIAG_FLATSCAN=1
run scansign DIAG_SCANSIGN=1
run notree DIAG_NOTREE=1
run actlp05 DIAG_ACTLP=0.5
run lat1 DIAG_LAT=1
run solref DIAG_SOLREF=0.01

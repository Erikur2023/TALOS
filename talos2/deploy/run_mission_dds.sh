#!/usr/bin/env bash
# Mission TALOS complete sur DDS : simulateur Go2 (services du vrai robot) + noeud de navigation (identique au reel).
# Usage : bash deploy/run_mission_dds.sh [seed] [facteur_temps_reel] [duree_max_s] [politique.npz]
cd "$(dirname "$0")"
S=${1:-100}; RT=${2:-2}; T=${3:-1500}; P=${4:-../results/rl/go1_v5hs_c/policy.npz}; NZ=${5:-0.02}
export CYCLONEDDS_HOME=$HOME/cyclonedds/install LD_LIBRARY_PATH=$HOME/cyclonedds/install/lib
PY=$HOME/unitree_dds/bin/python
mkdir -p ../results/dds
rm -f ../results/dds/mission_${S}_meta.json
$PY sim_go2_mission.py --seed $S --rt $RT --max-time $T --policy $P --l1-noise $NZ --out ../results/dds/mission_${S}.json > ../results/dds/sim_${S}.log 2>&1 &
SIM=$!
while [ ! -f ../results/dds/mission_${S}_meta.json ]; do sleep 1; done
$PY talos_go2_node.py --seed $S --max-time $T --out ../results/dds/node_${S}.json > ../results/dds/node_${S}.log 2>&1 &
NODE=$!
wait $SIM
kill $NODE 2>/dev/null
grep -v multicast ../results/dds/sim_${S}.log | tail -3
grep -v multicast ../results/dds/node_${S}.log | tail -4

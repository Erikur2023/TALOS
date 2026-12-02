#!/usr/bin/env bash
# Validation sim2sim DDS : simulateur officiel unitree_mujoco (Go2) + notre controleur, en local (lo, domaine 1).
# Usage : bash deploy/run_dds_check.sh [policy.npz] [vx] [scene.xml|scene_terrain.xml] [duree_s]
cd "$(dirname "$0")"
P=${1:-../results/rl/go1_v5hs_c/policy.npz}; VX=${2:-0.5}; SC=${3:-scene.xml}; T=${4:-25}
export CYCLONEDDS_HOME=$HOME/cyclonedds/install LD_LIBRARY_PATH=$HOME/cyclonedds/install/lib
PY=$HOME/unitree_dds/bin/python
mkdir -p ../results/dds
$PY sim_unitree_mujoco_headless.py --scene $SC --duration $((T+5)) > ../results/dds/sim.log 2>&1 &
sleep 3
$PY go2_dds_controller.py --policy $P --vx $VX --duration $T --log ../results/dds/traj_$(basename $SC .xml)_vx$VX.txt
wait
cat ../results/dds/sim.log | tail -2

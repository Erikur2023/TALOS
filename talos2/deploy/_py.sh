#!/usr/bin/env bash
# Lance un script Python dans le venv DDS (WSL) : bash deploy/_py.sh <script> [args]
export CYCLONEDDS_HOME=$HOME/cyclonedds/install LD_LIBRARY_PATH=$HOME/cyclonedds/install/lib
cd "$(dirname "$0")/.."
exec $HOME/unitree_dds/bin/python "$@"

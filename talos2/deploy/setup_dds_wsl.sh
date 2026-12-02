#!/usr/bin/env bash
# Environnement DDS pour valider sur unitree_mujoco (exigence Innov8) : Python 3.11, CycloneDDS 0.10.2 (version des
# robots Unitree, compilee depuis github.com/eclipse-cyclonedds, EPL-2.0), unitree_sdk2_python (BSD-3, Unitree)
# installe depuis le depot local ../unitree_sdk2_python. Sans sudo : cmake vient de pip.
set -e
export PATH=$HOME/.local/bin:$PATH
cd ~
[ -d unitree_dds ] || uv venv -p 3.11 unitree_dds
uv pip install -p unitree_dds/bin/python cmake ninja
export PATH=$HOME/unitree_dds/bin:$PATH
if [ ! -f ~/cyclonedds/install/lib/libddsc.so ]; then
  [ -d cyclonedds ] || git clone --depth 1 -b releases/0.10.x https://github.com/eclipse-cyclonedds/cyclonedds
  cd cyclonedds && mkdir -p build install && cd build
  cmake .. -G Ninja -DCMAKE_INSTALL_PREFIX=$HOME/cyclonedds/install -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DENABLE_SSL=OFF -DENABLE_SECURITY=OFF
  cmake --build . --target install
  cd ~
fi
export CYCLONEDDS_HOME=$HOME/cyclonedds/install
uv pip install -p unitree_dds/bin/python cyclonedds==0.10.2 numpy scipy pillow opencv-python-headless mujoco pygame
uv pip install -p unitree_dds/bin/python -e /mnt/c/Users/fredb/Documents/Hackathon/unitree_sdk2_python --no-deps
LD_LIBRARY_PATH=$CYCLONEDDS_HOME/lib unitree_dds/bin/python -c "import cyclonedds, unitree_sdk2py; from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print('DDS OK')"
cd /mnt/c/Users/fredb/Documents/Hackathon/talos2/deploy && LD_LIBRARY_PATH=$CYCLONEDDS_HOME/lib ~/unitree_dds/bin/python -c "import sim_go2_mission, talos_go2_node; print('TALOS DDS imports OK')"

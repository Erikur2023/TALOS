"""unitree_mujoco (BSD-3, Unitree) sans fenetre : meme pont DDS (simulate_python/unitree_sdk2py_bridge.py) et meme
modele Go2 officiel (unitree_robots/go2), boucle physique temps reel. Sert a valider en batch le controleur
go2_dds_controller.py ; pour la demo avec fenetre, lancer simulate_python/unitree_mujoco.py tel quel.

Usage (WSL, venv ~/unitree_dds) : python sim_unitree_mujoco_headless.py --scene scene.xml --duration 30"""
import argparse, os, sys, time
import mujoco

UM = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unitree_mujoco"))
sys.path.insert(0, os.path.join(UM, "simulate_python"))
from unitree_sdk2py.core.channel import ChannelFactoryInitialize   # noqa: E402
from unitree_sdk2py_bridge import UnitreeSdk2Bridge                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--robot", default="go2")
ap.add_argument("--scene", default="scene.xml", help="scene.xml (plat) ou scene_terrain.xml")
ap.add_argument("--duration", type=float, default=30.0)
ap.add_argument("--dt", type=float, default=0.005)
a = ap.parse_args()

m = mujoco.MjModel.from_xml_path(os.path.join(UM, "unitree_robots", a.robot, a.scene))
d = mujoco.MjData(m)
m.opt.timestep = a.dt
ChannelFactoryInitialize(1, "lo")
bridge = UnitreeSdk2Bridge(m, d)
t0 = time.perf_counter(); n = 0
while time.perf_counter() - t0 < a.duration:
    mujoco.mj_step(m, d); n += 1
    time.sleep(max(0.0, t0 + n * a.dt - time.perf_counter()))
print("sim fin : %d pas, base x=%.2f y=%.2f z=%.2f" % (n, *d.qpos[:3]))
os._exit(0)

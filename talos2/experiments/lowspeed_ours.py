"""Notre Go1 : chute a basse consigne vx sur sol plat ? (meme test que lowspeed_flat.py pour l'Isaac Go1) [M]"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl"))
from eval_cpu import plane
from talos2.mujoco_g1 import quad

def run(policy, vx, wz=0.0, secs=12.0):
    s = quad.robot_spec(3.0); plane(s, 0.0); m = s.compile(); d = mujoco.MjData(m)
    W = quad.Go1Walker(m, policy); W.reset(d); d.qpos[2] = W.home_z + 0.05; mujoco.mj_forward(m, d)
    for _ in range(25): W.control_step(m, d, [0, 0, 0])
    x0 = d.qpos[0]
    for k in range(int(secs / quad.CTRL_DT)):
        W.control_step(m, d, [vx, 0, wz])
        if W.upright(d) < 0.3: return "F%.0f" % (k * quad.CTRL_DT)
    return "ok(%.2f)" % ((d.qpos[0] - x0) / secs)

if __name__ == "__main__":
    for pol in sys.argv[1:]:
        print(pol, flush=True)
        for vx in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
            print("  vx", vx, run(pol, vx), " wz0.5:", run(pol, vx, 0.5), flush=True)

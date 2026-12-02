"""Chute a basse consigne vx sur sol plat : un facteur a la fois. [M]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, mujoco
import isaac_terrain_test as T
from talos2.mujoco_g1 import ext_policies as E

def run(cmd, payload=3.0, pd=False, dt=None, fric=None, lp=None, settle=25, T_=10, solver=None, tmax_scale=1.0, kp=None):
    if pd: os.environ["TALOS_ISAAC_PD"] = "1"
    else: os.environ.pop("TALOS_ISAAC_PD", None)
    spec = E.isaac_go1_spec(payload)
    if dt: spec.option.timestep = dt
    if solver is not None: spec.option.solver = solver
    n = 61; xs = np.arange(n) - 30
    hf = spec.add_hfield(name="terrain", nrow=n, ncol=n, size=[30, 30, 1.0, 1.0]); hf.userdata = [0.0] * (n * n)
    spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain", group=2, friction=[fric or 0.9, 0.005, 0.0001])
    m = spec.compile(); d = mujoco.MjData(m); W = E.IsaacGo1Walker(m)
    if kp: W.kp = kp
    W.reset(d); d.qpos[:3] = [0, 0, W.home_z + 0.05]; d.qpos[3:7] = [1, 0, 0, 0]; mujoco.mj_forward(m, d)
    o = W._mlp
    st = {"a": np.zeros(12)}
    if lp:
        W._mlp = lambda x: st.__setitem__("a", lp * st["a"] + (1 - lp) * o(x)) or st["a"].copy()
    for _ in range(settle): W.control_step(m, d, [0, 0, 0])
    for k in range(int(T_ / 0.02)):
        W.control_step(m, d, cmd)
        if W.upright(d) < 0.5: return "F%.0f" % (k * .02)
    return "ok(%.2f)" % d.qvel[0]

if __name__ == "__main__":
    for v in (0.3, 0.2):
        c = [v, 0, 0]
        print("vx", v, "base", [run(c, settle=s) for s in (25, 50)], flush=True)
        print("  payload0", run(c, payload=0.0), "payload3", run(c), flush=True)
        print("  PD", run(c, pd=True), "dt0.002", run(c, dt=0.002), "fric1.5", run(c, fric=1.5), "fric0.5", run(c, fric=0.5), flush=True)
        print("  lp0.5", run(c, lp=0.5), "CG", run(c, solver=mujoco.mjtSolver.mjSOL_CG), flush=True)
        print("  payload0+PD", run(c, payload=0, pd=True), flush=True)

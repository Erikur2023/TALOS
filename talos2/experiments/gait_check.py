"""Mesure de la demarche (MuJoCo CPU) : quel pied touche le sol a chaque instant, a 0,6 m/s sur une mission.
Trot attendu : correlation des diagonales FR-RL et FL-RR proche de +1, avant-droit/avant-gauche proche de -1,
pieds au sol ~50-60 %. Usage : python experiments/gait_check.py results/rl/go2_trot_a/policy.npz [go2|go1]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from talos2.mujoco_g1.quad import QuadMission
from talos2.mujoco_g1.run import mujoco_params

pol = sys.argv[1]
VX = float(os.environ.get("VX", "0.6"))
model = sys.argv[2] if len(sys.argv) > 2 else "go2"
res = []
for seed in (101, 103, 105):
    M = QuadMission(seed, mujoco_params(plan_slope_max=0.35), model=model, policy_path=pol)
    m, d = M.m, M.d
    fg = [m.geom(n).id for n in ("FR", "FL", "RR", "RL")]
    C, x0 = [], d.qpos[:2].copy()
    for k in range(400):
        M.walker.control_step(m, d, [VX, 0, 0])
        g1, g2 = d.contact.geom1[:d.ncon], d.contact.geom2[:d.ncon]
        C.append([int(np.any((g1 == g) | (g2 == g))) for g in fg])
    C = np.array(C[100:])
    c = np.nan_to_num(np.corrcoef(C.T))
    v = np.hypot(*(d.qpos[:2] - x0)) / (400 * 0.02)
    res.append([c[0, 3], c[1, 2], c[0, 1], C.mean(), (C.sum(1) == 4).mean(), v])
r = np.mean(res, 0)
print("%s : diag FR-RL %.2f  FL-RR %.2f | FR-FL %.2f | pieds au sol %.0f %% | 4 au sol %.0f %% | vitesse %.2f m/s (consigne %.1f)"
      % (os.path.basename(os.path.dirname(pol)), r[0], r[1], r[2], 100 * r[3], 100 * r[4], r[5], VX))

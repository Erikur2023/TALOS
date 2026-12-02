"""Taux de relevage de la politique Go1Getup dans le simulateur de missions (MuJoCo CPU, relief de mission, charge 3 kg).
Pour chaque essai : robot pose a un point du parcours, orientation aleatoire (sur le dos, le flanc...), lache de 0,3 m,
puis QuadMission.recover(). Usage : python experiments/getup_eval.py --trials 40 [--model go1|go2]"""
import argparse, json, os, sys
import numpy as np
import mujoco
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from talos2.mujoco_g1.quad import QuadMission
from talos2.mujoco_g1.run import mujoco_params

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=40)
ap.add_argument("--model", default="go1")
a = ap.parse_args()
rng = np.random.default_rng(7)
res = []
for k in range(a.trials):
    seed = 100 + k % 8
    M = QuadMission(seed, mujoco_params(plan_slope_max=0.35), relief_scale=1.0, model=a.model)
    d = M.d
    w = M.w
    pt = w.start + (w.goal - w.start) * rng.uniform(0.05, 0.3)       # un point du debut de parcours
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    d.qpos[:2] = pt; d.qpos[2] = float(w.height_at(*pt)) + 0.5; d.qpos[3:7] = q; d.qvel[:] = 0
    mujoco.mj_forward(M.m, d)
    up0 = M.walker.upright(d)
    for _ in range(25):                                              # chute libre 0,5 s, moteurs a la pose courante
        d.ctrl[:] = d.qpos[7:19]
        mujoco.mj_step(M.m, d)
    ok, dur, _ = M.recover()
    gx, gy = w.grad_at(*d.qpos[:2])
    res.append({"seed": seed, "ok": bool(ok), "s": round(dur, 1), "upright0": round(float(up0), 2), "slope": round(float(np.hypot(gx, gy)), 3)})
    print(res[-1], flush=True)
ok = sum(r["ok"] for r in res)
out = {"model": a.model, "trials": len(res), "success": ok, "rate": round(ok / len(res), 3),
       "median_s": float(np.median([r["s"] for r in res if r["ok"]])) if ok else None, "runs": res}
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results", "getup"), exist_ok=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "getup", "eval_%s.json" % a.model), "w"), indent=1)
print("relevage : %d / %d (%.0f %%), duree mediane %s s" % (ok, len(res), 100 * out["rate"], out["median_s"]))

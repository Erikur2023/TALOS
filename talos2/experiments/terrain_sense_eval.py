"""Le robot sent-il la boue ? Missions en scene realiste, indices de TerrainSense compares a la verite (boue sous le
robot ou non, pente). Usage : python experiments/terrain_sense_eval.py --seeds 105 101 --seconds 200"""
import argparse, json, os, sys
os.environ.setdefault("TALOS_SCENE", "real"); os.environ.setdefault("TALOS_DECOR", "0")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from talos2.mujoco_g1 import run as R, quad
from talos2.mujoco_g1.lidar3d import attach_lidar3d

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[105, 101])
ap.add_argument("--seconds", type=float, default=200)
ap.add_argument("--robot", default="go2")
a = ap.parse_args()
rows = []
orig = quad.QuadMission.advance


def advance(self, vc, wc, t, dt=0.1):
    r = orig(self, vc, wc, t, dt)
    x, y, _ = self.pose
    s = self.sense_state
    rows.append([t, float(self.w.mud_at(x, y)), float(self.w.slope_at(x, y)), s["raw"]["slip"], s["raw"]["sink"],
                 s["raw"]["cot"], s["raw"]["shake"], s["v_factor"], vc])
    return r


quad.QuadMission.advance = advance
for seed in a.seeds:
    R.run(seed, robot=a.robot, relief_scale=1.0, max_time=a.seconds, **attach_lidar3d())
A = np.array(rows)
A = A[A[:, 0] > 5]                                     # sans la mise en route
res = {}
for name, sel in (("boue", A[:, 1] > 0.5), ("sol ferme", A[:, 1] < 0.5)):
    B = A[sel]
    if len(B):
        res[name] = {"n": int(len(B)), "glissement_m_s": round(float(np.median(B[:, 3])), 3), "enfoncement_m": round(float(np.median(B[:, 4])), 3),
                     "cout_transport": round(float(np.median(B[:, 5])), 2), "agitation_rad_s": round(float(np.median(B[:, 6])), 3),
                     "facteur_vitesse": round(float(np.median(B[:, 7])), 2)}
print(json.dumps(res, indent=1, ensure_ascii=False))
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results", "terrain"), exist_ok=True)
np.save(os.path.join(os.path.dirname(__file__), "..", "results", "terrain", "sense_log.npy"), A)
json.dump(res, open(os.path.join(os.path.dirname(__file__), "..", "results", "terrain", "sense_eval.json"), "w"), indent=1, ensure_ascii=False)

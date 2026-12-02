"""Journalisation riche de missions Go1 (sans modifier run.py / quad.py) : [M] mesures a ~5 Hz.
Principe : on remplace talos2.mujoco_g1.quad.QuadMission par une sous-classe dont advance() enregistre l'etat
(run() importe QuadMission a l'appel), et on injecte un nav_factory qui garde la reference du Navigator.
Meme configuration que benchmark.py : robot go1, relief 1.0, matching, delivery=True.

  python experiments/mission_logger.py --policy go1_terrain_ua --seeds 100 164 --procs 4
Sorties : experiments/data/missions/<politique>_<graine>.npz (+ summary.csv). Reprenable (saute les npz existants)."""
import argparse, csv, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
import numpy as np

OUT = os.path.join(HERE, "data", "missions")
FIELDS = ["t", "x", "y", "z", "yaw", "speed", "vlat", "yawrate", "vc", "wc", "upright", "slope_along", "slope_cross",
          "slope_mag", "mud", "tree_d", "slip", "replans", "recovery", "stuck_proxy", "dgoal", "arrived", "fell"]
LOG_EVERY = 2          # advance() a 10 Hz -> 5 Hz


def _low_priority():
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL
        else:
            os.nice(10)
    except Exception:
        pass


def run_logged(policy_dir, seed):
    import mujoco
    from talos2.mujoco_g1 import quad, run as R
    from talos2.navigator import Navigator
    os.environ["TALOS_GO1_POLICY"] = os.path.join(ROOT, "results", "rl", policy_dir, "policy.npz")
    rows, ctx = [], {"nav": None, "n": 0, "hist": []}
    Base = quad.QuadMission

    class LoggedMission(Base):
        def advance(self, vc, wc, t, dt=0.1):
            v_fwd, yr, fell = Base.advance(self, vc, wc, t, dt)
            ctx["n"] += 1
            if ctx["n"] % LOG_EVERY and not fell:
                return v_fwd, yr, fell
            w, d, nav = self.w, self.d, ctx["nav"]
            x, y, yaw = self.pose
            gx, gy = w.grad_at(x, y)
            sa, sc = gx * np.cos(yaw) + gy * np.sin(yaw), -gx * np.sin(yaw) + gy * np.cos(yaw)
            tr = w.trees
            td = float(np.min(np.hypot(tr[:, 0] - x, tr[:, 1] - y) - tr[:, 2])) if len(tr) else 99.0
            # glissement des pieds : vitesse horizontale des geoms de pied en contact avec le sol (hfield)
            sl, k, res = 0.0, 0, np.zeros(6)
            hf = mujoco.mjtGeom.mjGEOM_HFIELD
            for c in d.contact[:d.ncon]:
                g1, g2 = c.geom1, c.geom2
                if self.m.geom_type[g1] == hf and self.m.geom_type[g2] != hf:
                    gid = g2
                elif self.m.geom_type[g2] == hf and self.m.geom_type[g1] != hf:
                    gid = g1
                else:
                    continue
                mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_GEOM, gid, res, 0)
                sl += float(np.hypot(res[3], res[4])); k += 1
            slip = sl / k if k else 0.0
            dg = float(np.hypot(x - w.goal[0], y - w.goal[1]))
            ctx["hist"].append((t, dg))
            while ctx["hist"] and t - ctx["hist"][0][0] > 15.0:
                ctx["hist"].pop(0)
            stuck = float(ctx["hist"][0][1] - dg) if ctx["hist"] and t - ctx["hist"][0][0] >= 14.0 else np.nan
            recov = float(vc == -0.35 and wc == 0.0)
            rows.append([t, x, y, float(d.qpos[2]), yaw, v_fwd, self.v_lat, yr, vc, wc, self.walker.upright(d), sa, sc,
                         float(np.hypot(gx, gy)), float(w.mud_at(x, y)), td, slip, nav.replans if nav else 0, recov,
                         stuck, dg, float(bool(nav and nav.arrived)), float(fell)])
            return v_fwd, yr, fell

    def nav_factory(*a, **k):
        ctx["nav"] = Navigator(*a, **k)
        return ctx["nav"]

    quad.QuadMission = LoggedMission
    try:
        met = R.run(seed, relief_scale=1.0, delivery=True, robot="go1", nav_factory=nav_factory)["metrics"]
    finally:
        quad.QuadMission = Base
    arr = np.array(rows, float) if rows else np.zeros((0, len(FIELDS)))
    status = met["status"]
    if status in ("fall", "stuck"):
        cause = status
    elif met["success"]:
        cause = "arrived"
    elif status == "timeout":
        cause = "timeout"
    else:
        cause = "arrived_far" if status == "arrived_est" else status
    tend = float(arr[-1, 0]) if len(arr) else 0.0
    last10 = (arr[:, 0] >= tend - 10.0) if len(arr) else np.zeros(0, bool)
    meta = dict(met, policy=policy_dir, cause=cause, n_samples=len(arr))
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, "%s_%d.tmp.npz" % (policy_dir, seed))
    np.savez_compressed(tmp, series=arr, fields=np.array(FIELDS), last10s=last10, meta=json.dumps(meta, default=float))
    os.replace(tmp, os.path.join(OUT, "%s_%d.npz" % (policy_dir, seed)))
    return meta


def _job(a):
    _low_priority()
    pol, seed = a
    try:
        m = run_logged(pol, seed)
        return {"policy": pol, "seed": seed, "cause": m["cause"], "success": m["success"], "time_s": m["time_s"],
                "dist_true_m": m["dist_true_m"], "final_goal_error_m": m["final_goal_error_m"], "replans": m["replans"],
                "stuck_recoveries": m["stuck_recoveries"], "contacts": m["contacts"], "wall_s": m["wall_s"]}
    except Exception as e:
        return {"policy": pol, "seed": seed, "cause": "error: %r" % e, "success": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--seeds", nargs=2, type=int, default=[100, 164])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="n'executer que N missions (test)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(p, s) for p in a.policy for s in range(*a.seeds) if not os.path.exists(os.path.join(OUT, "%s_%d.npz" % (p, s)))]
    if a.limit:
        jobs = jobs[:a.limit]
    print("%d missions a faire" % len(jobs), flush=True)
    csvp = os.path.join(HERE, "data", "summary.csv")
    cols = ["policy", "seed", "cause", "success", "time_s", "dist_true_m", "final_goal_error_m", "replans",
            "stuck_recoveries", "contacts", "wall_s"]
    new = not os.path.exists(csvp)
    from multiprocessing import Pool
    with Pool(min(a.procs, 4)) as pool, open(csvp, "a", newline="") as f:
        wr = csv.DictWriter(f, cols, extrasaction="ignore")
        if new:
            wr.writeheader()
        for r in pool.imap_unordered(_job, jobs, chunksize=1):
            wr.writerow(r); f.flush()
            print(r, flush=True)


if __name__ == "__main__":
    main()

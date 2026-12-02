"""Diagnostic Isaac Go1 en mission : lance N graines avec un facteur modifie (variables DIAG_*), journalise la chute
(temps, distance, contacts, pente locale, vitesse). CPU uniquement.
  python experiments/isaac_diag_run.py --seeds 100 108 --tag base [--procs 6]
Facteurs : DIAG_SOLVER=Newton|CG|PGS  DIAG_ITER  DIAG_LS  DIAG_IMPRATIO  DIAG_CONE=elliptic|pyramidal  DIAG_DT (pas physique)
  DIAG_FRIC (friction pieds+sol)  DIAG_SOLREF  DIAG_VXCAP  DIAG_WZCAP  DIAG_NOCMDYAW  DIAG_SCANSIGN  DIAG_SCANZ (decalage)
  DIAG_FLATSCAN=1 (scan = valeur du plat : tronc au-dessus de 0,5 du sol suppose = hauteur de repos)
  DIAG_ACTLP=a (filtre passe-bas action)  DIAG_LAT=n (retard n pas de controle)  DIAG_NOTREE=1 (arbres sans collision)
  DIAG_MAXT (duree max, s)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from multiprocessing import Pool


def patch():
    import mujoco
    from talos2.mujoco_g1 import ext_policies as E, quad as Q, run as R
    env = os.environ
    f = lambda k, d=None: float(env[k]) if k in env else d
    orig_spec = E.isaac_go1_spec

    def spec_fn(payload):
        s = orig_spec(payload)
        if "DIAG_SOLVER" in env:
            s.option.solver = {"Newton": mujoco.mjtSolver.mjSOL_NEWTON, "CG": mujoco.mjtSolver.mjSOL_CG,
                               "PGS": mujoco.mjtSolver.mjSOL_PGS}[env["DIAG_SOLVER"]]
        if "DIAG_ITER" in env: s.option.iterations = int(env["DIAG_ITER"])
        if "DIAG_LS" in env: s.option.ls_iterations = int(env["DIAG_LS"])
        if "DIAG_IMPRATIO" in env: s.option.impratio = f("DIAG_IMPRATIO")
        if "DIAG_CONE" in env:
            s.option.cone = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC, "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[env["DIAG_CONE"]]
        if "DIAG_DT" in env: s.option.timestep = f("DIAG_DT")
        return s
    E.isaac_go1_spec = spec_fn
    E.REGISTRY["isaac_go1_rough"] = (spec_fn, E.IsaacGo1Walker)
    W = E.IsaacGo1Walker
    o_init, o_ctrl, o_scan, o_mlp = W.__init__, W.control_step, W._scan, W._mlp

    def init(self, m):
        o_init(self, m)
        self.lp = np.zeros(12); self.q_delay = []
        self.hz_rest = None
        if "DIAG_FL" in env: m.dof_frictionloss[6:18] = f("DIAG_FL")
        if "DIAG_ARM" in env: m.dof_armature[6:18] = f("DIAG_ARM")
        for gi in range(m.ngeom):
            if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_HFIELD:
                if "DIAG_FRIC" in env: m.geom_friction[gi, 0] = f("DIAG_FRIC")
                if "DIAG_SOLREF" in env: m.geom_solref[gi] = [f("DIAG_SOLREF"), 1.0]
            elif m.geom_group[gi] != 2 and m.geom_contype[gi] and m.geom_bodyid[gi] > 0 and m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_SPHERE:
                if "DIAG_FRIC" in env: m.geom_friction[gi, 0] = f("DIAG_FRIC")
            if "DIAG_NOTREE" in env and m.geom_group[gi] == 3:
                m.geom_contype[gi] = 0; m.geom_conaffinity[gi] = 0

    def scan(self, m, d):
        s = o_scan(self, m, d)
        if "DIAG_FLATSCAN" in env:
            s = np.full_like(s, 0.0)     # valeur du scan sur sol plat quand le tronc est a sa hauteur de repos (~ -0.2 : 0.3-0.5)
            s[:] = np.clip(self.flat_val, -1, 1)
        if "DIAG_SCANSIGN" in env: s = -s
        if "DIAG_SCANZ" in env: s = np.clip(s + f("DIAG_SCANZ"), -1, 1)
        return s
    W.flat_val = -0.23

    def ctrl(self, m, d, cmd):
        cmd = np.array(cmd, float)
        if "DIAG_VXCAP" in env: cmd[0] = np.clip(cmd[0], -f("DIAG_VXCAP"), f("DIAG_VXCAP"))
        if "DIAG_WZCAP" in env: cmd[2] = np.clip(cmd[2], -f("DIAG_WZCAP"), f("DIAG_WZCAP"))
        if "DIAG_NOCMDYAW" in env: cmd[2] = 0.0
        return o_ctrl(self, m, d, cmd)

    def mlp(self, x):
        a = o_mlp(self, x)
        if "DIAG_ACTLP" in env:
            al = f("DIAG_ACTLP"); self.lp = al * self.lp + (1 - al) * a; a = self.lp.copy()
        if "DIAG_LAT" in env:
            self.q_delay.append(a.copy()); n = int(env["DIAG_LAT"])
            a = self.q_delay.pop(0) if len(self.q_delay) > n else np.zeros(12)
        return a
    W.__init__, W.control_step, W._scan, W._mlp = init, ctrl, scan, mlp

    EM = Q.ExtMission
    o_adv = EM.advance

    def adv(self, vc, wc, t, dt=0.1):
        r = o_adv(self, vc, wc, t, dt)
        x, y, yaw = self.pose
        if r[2]:
            d = self.d; m = self.m
            cg = set()
            for c in d.contact[:d.ncon]:
                for g in (c.geom1, c.geom2):
                    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ("g%d_grp%d" % (g, m.geom_group[g]))
                    cg.add(n)
            gx, gy = self.w.grad_at(x, y)
            self.fall = {"t": t, "x": x, "y": y, "slope": float(np.hypot(gx, gy)), "vc": vc, "wc": wc, "v": r[0],
                         "upright": self.walker.upright(d), "z": float(d.qpos[2]),
                         "tree_contact": any(n.startswith("obst_") for n in cg), "contacts": sorted(cg)[:8],
                         "ncon": int(d.ncon), "since_tree_contact_s": t - self.last_contact_t}
        return r
    EM.advance = adv
    return R


def job(a):
    seed, = a
    R = patch()
    from talos2.mujoco_g1 import quad as Q
    holder = {}
    oi = Q.ExtMission.__init__

    def init(self, *aa, **kk):
        oi(self, *aa, **kk); holder["M"] = self
    Q.ExtMission.__init__ = init
    t0 = time.time()
    try:
        met = R.run(seed, robot="isaac_go1_rough", delivery=True, max_time=float(os.environ.get("DIAG_MAXT", 200)))["metrics"]
        M = holder["M"]
        out = {k: met[k] for k in ("seed", "success", "status", "time_s", "dist_true_m", "final_goal_error_m", "contacts", "replans", "stuck_recoveries")}
        out["fall"] = getattr(M, "fall", None)
    except Exception as e:
        out = {"seed": seed, "success": False, "status": "error: %r" % e, "time_s": 0, "dist_true_m": 0}
    out["wall"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[100, 108]); ap.add_argument("--tag", default="base")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    with Pool(a.procs) as p:
        rows = p.map(job, [(s,) for s in range(*a.seeds)], chunksize=1)
    n = len(rows); fall = sum(r["status"] == "fall" for r in rows); ok = sum(r["success"] for r in rows)
    ts = np.array([r["time_s"] for r in rows]); ds = np.array([r["dist_true_m"] for r in rows])
    envs = {k: v for k, v in os.environ.items() if k.startswith("DIAG_") or k.startswith("TALOS_")}
    summ = {"tag": a.tag, "env": envs, "n": n, "success": ok, "falls": fall, "t_med": float(np.median(ts)), "dist_med": float(np.median(ds)),
            "rows": rows}
    od = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(od, exist_ok=True)
    json.dump(summ, open(os.path.join(od, a.tag + ".json"), "w"), indent=1, default=float)
    print("%s: n=%d ok=%d falls=%d t_med=%.0fs dist_med=%.1fm" % (a.tag, n, ok, fall, summ["t_med"], summ["dist_med"]))
    for r in rows:
        fl = r.get("fall") or {}
        print("  seed %s %s t=%.0f d=%.0f wall=%s slope=%.2f tree=%s v=%.2f vc=%.2f wc=%.2f up=%.2f %s" % (
            r["seed"], r["status"], r["time_s"], r["dist_true_m"], r["wall"], fl.get("slope", -1), fl.get("tree_contact"),
            fl.get("v", 0), fl.get("vc", 0), fl.get("wc", 0), fl.get("upright", 0), fl.get("contacts", "")))

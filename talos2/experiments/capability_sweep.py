"""Balayage de capacites du Go1 (politiques RL) sous MuJoCo CPU : pente / devers / vx / wz / frottement / boue /
charge / marche / endurance.  Reprend le protocole de rl/eval_cpu.py:trial_go1 (bruit de lacet initial +-0.1 rad,
poussee laterale +-0.4 m/s a t=5 s).  Resultats bruts : experiments/data/capability/<policy>.csv (incremental, reprenable).

Usage : python experiments/capability_sweep.py --policies go1_terrain_ua go1_terrain_ua_v4 [--groups slope,cross,...]
        [--trials 6] [--workers 3] [--budget-s 540]   (arrete de soumettre de nouveaux essais apres budget-s secondes)
Hypotheses de modelisation [M] :
 - seuls les 4 pieds (sphere r=23 mm) collisionnent avec le monde (scene 'feetonly') : le tronc traverse les marches ;
   mu est applique aux pieds ET au sol (MuJoCo prend le max des deux) ;
 - 'boue' = sol mu 0.6 + solref mou sur pieds+sol : sol enfoncable, pas de fluide ;
 - la pente : plan incline de th autour de y (montee en +x), devers : rotation phi autour de l'axe x du plan.
"""
import os, sys, csv, time, zlib, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np, mujoco
from multiprocessing import Pool
from talos2.mujoco_g1 import quad

OUT = os.path.join(HERE, "data", "capability")
RL = quad.RESULTS_RL
FIELDS = ["policy", "group", "cell", "trial", "slope", "cross", "vx", "wz", "mu", "mud", "payload", "step_h", "secs",
          "fell", "t_fall", "speed", "vfwd", "lat", "yaw_rate", "path", "upright", "torque", "crossed"]
MUD = {0: (None, None), 1: (0.06, 1.0), 2: (0.12, 0.7)}   # niveau -> solref pieds


def Ry(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def build(c):
    s = quad.robot_spec(c["payload"])
    th, ph = np.radians(c["slope"]), np.radians(c["cross"])
    R = Ry(-th) @ Rx(ph)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten())
    mu = c["mu"]
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], quat=q, contype=1, conaffinity=1,
                         friction=[mu, 0.005, 0.0001])
    for g in s.geoms:
        if g.contype or g.conaffinity:
            g.friction[0] = mu
    sr = MUD[c["mud"]][0]
    if sr:
        for g in s.geoms:
            if g.name in ("FR", "FL", "RR", "RL") or (g.type == mujoco.mjtGeom.mjGEOM_PLANE and g.contype):
                g.solref = [sr, MUD[c["mud"]][1]]
    if c["step_h"] > 0:
        h = c["step_h"]
        s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.0, 1.5, h / 2], pos=[2.0 + 1.0, 0, h / 2],
                             contype=1, conaffinity=1, friction=[mu, 0.005, 0.0001])
    return s, R


def trial(args):
    pol, c, i = args
    t0 = time.time()
    rng = np.random.default_rng(zlib.crc32((c["cell"] + "|%d" % i).encode()))
    s, R = build(c)
    m = s.compile(); d = mujoco.MjData(m); W = quad.Go1Walker(m, os.path.join(RL, pol, "policy.npz")); W.reset(d)
    n_up = np.array([R[0, 2], R[1, 2], R[2, 2]]); hx = R[:, 0]; hy = R[:, 1]
    d.qpos[2] = W.home_z + 0.05 + (0.0)
    y0 = rng.uniform(-0.1, 0.1); d.qpos[3:7] = [np.cos(y0 / 2), 0, 0, np.sin(y0 / 2)]
    mujoco.mj_forward(m, d)
    for _ in range(25):
        W.control_step(m, d, [0, 0, 0])
    p0 = d.qpos[:3].copy();
    secs = c["secs"]; n = int(secs / quad.CTRL_DT); fell = False; tf = secs
    up_acc = tq = vf = path = yaw_acc = 0.0; k_done = 0
    feet = np.array([m.geom(n).id for n in ('FR', 'FL', 'RR', 'RL')]); prev_yaw = y0; prev_p = p0.copy()
    for k in range(n):
        if k == int(5 / quad.CTRL_DT) and c["group"] != "stamina":
            d.qvel[1] += rng.uniform(-0.4, 0.4)
        if c["group"] == "stamina" and k % int(30 / quad.CTRL_DT) == int(5 / quad.CTRL_DT):   # une poussee toutes les 30 s
            d.qvel[1] += rng.uniform(-0.4, 0.4)
        W.control_step(m, d, [c["vx"], 0, c["wz"]])
        bu = d.site_xmat[W.imu].reshape(3, 3)[:, 2]
        upr = float(bu @ n_up)
        up_acc += upr; tq += float(np.mean(np.abs(d.actuator_force))); k_done = k + 1
        hgt = float(n_up @ d.qpos[:3] - (d.geom_xpos[feet] @ n_up).min()) + 0.023   # tronc - pied le plus bas (gere marche/pente)
        qq = d.qpos[3:7]; yw = np.arctan2(2 * (qq[0] * qq[3] + qq[1] * qq[2]), 1 - 2 * (qq[2] ** 2 + qq[3] ** 2))
        yaw_acc += (yw - prev_yaw + np.pi) % (2 * np.pi) - np.pi; prev_yaw = yw
        vf += float(d.sensordata[W.s_lin]); path += float(np.linalg.norm(d.qpos[:2] - prev_p[:2])); prev_p = d.qpos[:3].copy()
        if upr < 0.3 or hgt < 0.12 or not np.isfinite(d.qpos).all():
            fell = True; tf = (k + 1) * quad.CTRL_DT; break
    T = max(k_done * quad.CTRL_DT, 1e-6); dp = d.qpos[:3] - p0
    row = dict(policy=pol, group=c["group"], cell=c["cell"], trial=i, slope=c["slope"], cross=c["cross"], vx=c["vx"],
               wz=c["wz"], mu=c["mu"], mud=c["mud"], payload=c["payload"], step_h=c["step_h"], secs=secs, fell=int(fell),
               t_fall=round(tf, 2), speed=round(float(dp @ hx) / T, 4), lat=round(float(dp @ hy) / T, 4),
               vfwd=round(vf / max(k_done, 1), 4), path=round(path, 3), yaw_rate=round(yaw_acc / T, 4), upright=round(up_acc / max(k_done, 1), 4), torque=round(tq / max(k_done, 1), 4),
               crossed=int(d.qpos[0] > 2.6 and not fell) if c["step_h"] > 0 else "")
    return row, time.time() - t0


def cell(group, secs=15.0, slope=0, cross=0, vx=0.5, wz=0.0, mu=0.8, mud=0, payload=3.0, step_h=0.0):
    c = dict(group=group, secs=secs, slope=slope, cross=cross, vx=vx, wz=wz, mu=mu, mud=mud, payload=payload, step_h=step_h)
    c["cell"] = "%s:s%g:c%g:vx%g:wz%g:mu%g:mud%d:p%g:h%g" % (group, slope, cross, vx, wz, mu, mud, payload, step_h)
    return c


def grid():
    G = {}
    G["slope"] = [cell("slope", slope=s) for s in range(-25, 26, 5)]
    G["cross"] = [cell("cross", cross=x) for x in (5, 10, 15, 20)]
    G["vx"] = [cell("vx", vx=v) for v in (0.2, 0.3, 0.4, 0.6, 0.7, 0.8)]
    G["wz"] = [cell("wz", wz=w) for w in (0.2, 0.4, 0.6, 0.8)] + [cell("wz", vx=0.0, wz=w) for w in (0.4, 0.8)]
    G["mu"] = [cell("mu", mu=m) for m in (0.2, 0.4, 0.7, 1.0)] + [cell("mu", mu=0.6, mud=k) for k in (1, 2)]
    G["payload"] = [cell("payload", payload=p) for p in (0.0, 6.0)]
    G["step"] = [cell("step", secs=14.0, step_h=h / 100) for h in (3, 4, 5, 6, 10, 15)]
    G["stamina"] = [cell("stamina", secs=120.0)]
    G["flat"] = [cell("slope", slope=0)]            # reference (== slope 0)
    # croisements utiles au planificateur (cartes 2D) : pente x devers a vx 0.5, pente x vx
    G["x_slope_cross"] = [cell("x_slope_cross", slope=s, cross=x) for s in (-15, -10, 10, 15) for x in (5, 10)]
    G["x_slope_vx"] = [cell("x_slope_vx", slope=s, vx=v) for s in (-10, 10) for v in (0.3, 0.7)]
    G["x_mu_slope"] = [cell("x_mu_slope", slope=s, mu=m) for s in (-15, -10, -5, 5, 10, 15) for m in (0.2, 0.3, 0.4, 0.6)]
    G["mu"] += [cell("mu", mu=m) for m in (0.1, 0.3, 0.6)]
    G["x_mu_cross"] = [cell("x_mu_cross", cross=x, mu=m) for x in (10, 20) for m in (0.2, 0.3, 0.4, 0.6)]
    G["x_mu_slope2"] = [cell("x_mu_slope2", slope=s, mu=m) for s in (-25, -20, 20, 25) for m in (0.4, 0.6)] + [cell("x_mu_slope2", slope=s, mu=0.1) for s in (-5, 5)]
    G["x_misc"] = [cell("x_misc", slope=s, payload=pl) for s in (-15, 15) for pl in (0.0, 6.0)] + [cell("x_misc", slope=s, vx=0.8) for s in (-15, 15)]         + [cell("x_misc", cross=10, wz=0.8), cell("x_misc", slope=10, cross=10, mu=0.4), cell("x_misc", slope=-10, cross=10, mu=0.4)]
    G["x_mud_slope"] = [cell("x_mud_slope", slope=s, mu=0.6, mud=k) for s in (-10, -5, 5, 10) for k in (1, 2)]
    G["x_wz_slope"] = [cell("x_wz_slope", slope=s, wz=w) for s in (-10, 10) for w in (0.2, 0.4)]
    G["x_vx_wz"] = [cell("x_vx_wz", vx=v, wz=w) for v in (0.2, 0.3) for w in (0.4, 0.8)] + [cell("x_vx_wz", vx=0.0, wz=0.2)]
    return G


ORDER = ["flat", "slope", "cross", "vx", "wz", "mu", "payload", "step", "x_slope_cross", "x_slope_vx", "x_mu_slope", "x_mud_slope", "x_mu_cross", "x_mu_slope2", "x_misc",
         "x_wz_slope", "x_vx_wz", "stamina"]


def done_keys(path):
    ks = set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            ks.add((r["cell"], int(r["trial"])))
    return ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--groups", default=",".join(ORDER))
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget-s", type=float, default=1e9)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    G = grid(); groups = [g for g in a.groups.split(",") if g]
    jobs = []
    for pol in a.policies:
        if not os.path.exists(os.path.join(RL, pol, "policy.npz")):
            print("pas de policy.npz pour", pol, flush=True); continue
        path = os.path.join(OUT, pol + ".csv"); dk = done_keys(path)
        for g in groups:
            for c in G[g]:
                nt = 3 if g == "stamina" else a.trials
                for i in range(nt):
                    if (c["cell"], i) not in dk:
                        jobs.append((pol, c, i))
    print("%d essais a faire" % len(jobs), flush=True)
    t0 = time.time(); nd = 0
    files = {}
    with Pool(a.workers) as pool:
        it = pool.imap(trial, jobs, chunksize=1)
        try:
            for row, dt in it:
                p = os.path.join(OUT, row["policy"] + ".csv"); new = not os.path.exists(p)
                with open(p, "a", newline="") as f:
                    w = csv.DictWriter(f, FIELDS)
                    if new: w.writeheader()
                    w.writerow(row)
                nd += 1
                print("%s %-48s #%d fell=%d v=%.2f (%.0fs)  [%d/%d]" % (row["policy"][-8:], row["cell"], row["trial"], row["fell"], row["speed"], dt, nd, len(jobs)), flush=True)
                if time.time() - t0 > a.budget_s:
                    print("budget atteint", flush=True); pool.terminate(); break
        except KeyboardInterrupt:
            pool.terminate()


if __name__ == "__main__":
    main()

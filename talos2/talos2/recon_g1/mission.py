"""Mission de reconnaissance de batiment : G1 (politique de marche Unitree) + exploration + YOLOX sur la camera tete.

  python -m talos2.recon_g1.mission --seeds 0 1 2            # sorties dans results/recon_g1/
  python -m talos2.recon_g1.mission --seeds 0 --detector yolox_m --tmax 900
  python -m talos2.recon_g1.mission --houses --seeds 0 1 2 --tmax 1500 --out results/recon_g1_maisons   # maisons aleatoires

Par graine : results/recon_g1/seed_<k>/camera_yolo.mp4 (camera + boites), carte.png (carte des detections),
detections.json (objets par piece, verdicts, metriques), images/ (meilleure vue de chaque objet confirme).
Avec --sorties-fouille (PLAN_EQUIPE_FOUILLE_MAISON.md, § 4.1-4.3), en plus : grille.npz (grille d'occupation 2D),
nuage_3d.npz (nuage LiDAR 3D accumule, voxels de 5 cm) et trajectoire.npz (poses estimee et vraie).
Resume multi-graines : results/recon_g1/resume.json et resume.md. Tout chiffre vient de ces fichiers.

Boucle : physique 500 Hz, politique 50 Hz (G1Walker), navigation 10 Hz, LiDAR 5 Hz, camera + YOLOX 2,5 Hz (temps
simule ; le temps de calcul n'est pas compte). Chute = pelvis < 0,45 m ou tronc incline de plus de 60 deg : la mission
s'arrete (pas de politique de relevage)."""
import argparse
import json
import os
import time

import cv2
import mujoco
import numpy as np

from ..mujoco_g1.g1_policy import G1Walker, SIM_DT, gravity_orientation
from . import explore as X
from .building import G_COL, G_VIS, build
from .perception import HeadCamera, YoloX, draw
from .tracker import MIN_HITS, Tracker, evaluate

NAV_DT = 0.1
STEPS = int(round(NAV_DT / SIM_DT))
LIDAR_EVERY, PLAN_EVERY, CAM_EVERY = 2, 10, 4      # en pas de navigation (0,2 s, 1 s, 0,4 s)
MAX_DEPTH = 5.5                                    # detections plus lointaines ignorees (position peu fiable)
NUAGE_EVERY = 5                                    # un scan LiDAR 3D sur 5 dans le nuage (2 Hz)
NUAGE_VOXEL = 0.05                                 # m, un point par voxel
NUAGE_MIN_R = 0.3                                  # m, points plus proches du capteur ignores
FIN_FOUILLE = {"exploration terminee (plus de cible atteignable)": "maison entierement fouillee",
               "temps max": "tmax", "chute": "chute", "robot enferme": "robot enferme"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def body_to_world(xy_world_true, true_pose, est_pose):
    """Reporte un point (x, y[, z]) vu depuis la pose vraie dans le repere de la pose estimee (--pose slam).
    La hauteur z, si presente, est conservee."""
    xt, yt, at = true_pose
    xe, ye, ae = est_pose
    p = np.asarray(xy_world_true, float)
    dx, dy = p[0] - xt, p[1] - yt
    c, s = np.cos(-at), np.sin(-at)
    bx, by = c * dx - s * dy, s * dx + c * dy
    c, s = np.cos(ae), np.sin(ae)
    out = p.copy()
    out[0], out[1] = xe + c * bx - s * by, ye + s * bx + c * by
    return out


def voxel_keys(pts, voxel=NUAGE_VOXEL):
    """Cle entiere unique par voxel (indices sur 21 bits chacun, +-52 km a 5 cm)."""
    ijk = np.floor(pts / voxel).astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


class VoxelCloud:
    """Nuage 3D accumule, un point (le premier recu) par voxel de NUAGE_VOXEL."""

    def __init__(self, voxel=NUAGE_VOXEL):
        self.voxel = voxel
        self.pts = np.zeros((0, 3), np.float32)
        self.keys = np.zeros(0, np.int64)
        self._pend = []
        self._n = 0

    def add(self, pts):
        if len(pts):
            self._pend.append(np.asarray(pts, np.float32))
            self._n += len(pts)
            if self._n > 300_000:
                self._flush()

    def _flush(self):
        if not self._pend:
            return
        new = np.concatenate(self._pend)
        self._pend, self._n = [], 0
        allp = np.concatenate([self.pts, new])
        allk = np.concatenate([self.keys, voxel_keys(new.astype(np.float64), self.voxel)])
        allk_u, i = np.unique(allk, return_index=True)    # garde la premiere occurrence (anciens points d'abord)
        self.pts, self.keys = allp[i], allk_u

    def points(self):
        self._flush()
        return self.pts


class Mission:
    def __init__(self, seed, detector="yolox_s", tmax=900.0, out_dir=None, video=True, plan=None, pose="vrai",
                 voxel=None, detect=True, sorties_fouille=False, strategie=None):
        """pose : "vrai" (pose du simulateur, defaut), "slam" (odometrie LiDAR KISS-ICP pour carte, exploration et
        placement des objets), "eval" (pose vraie pour tout, odometrie calculee en parallele pour la mesurer)."""
        assert pose in ("vrai", "slam", "eval")
        self.seed, self.tmax, self.pose_mode = seed, tmax, pose
        self.b = build(seed, plan)
        self.P = self.b.plan
        self.m = self.b.model
        self.d = mujoco.MjData(self.m)
        self.walker = G1Walker()
        x0, y0, yaw0 = self.b.start
        self.d.qpos[:3] = [x0, y0, 0.80]
        self.d.qpos[3:7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
        self.walker.reset(self.d)
        mujoco.mj_forward(self.m, self.d)
        for _ in range(int(1.0 / SIM_DT)):                 # 1 s pour se stabiliser
            self.walker.step(self.m, self.d, [0, 0, 0])
        self.map = X.GridMap(self.P.W, self.P.H)
        self.cam = HeadCamera(self.m)
        self.det = YoloX(detector) if detect else None
        self.detector = detector
        self.odo, self.lidar3d = None, None
        self.odo_log = {"t": [], "vrai": [], "estime": []}
        self.qpos_log = {"t": [], "qpos": [], "n_obj": []} if os.environ.get("TALOS_QPOS_LOG") == "1" else None
        self.sorties = sorties_fouille
        from .strategie import creer          # --strategie pieces (Mathis, recon_g1/strategie.py) ; None = d'origine
        self.strategie = creer(strategie)
        self.nuage = VoxelCloud() if sorties_fouille else None
        self.traj_log = {"t": [], "est": [], "vrai": []}
        if pose != "vrai" or sorties_fouille:
            from .lidar3d_sim import Lidar3D
            from .slam import VOXEL, LidarOdometry
            self.lidar3d = Lidar3D(self.m, seed=seed)
            if pose != "vrai":
                R0, p0 = self.lidar3d.sensor_pose(self.d)
                self.odo = LidarOdometry(R0, p0, voxel or VOXEL)
                self.odo.update(self.lidar3d.scan(self.m, self.d))
        self.tracker = Tracker(self.P.room_of)
        self.out = out_dir or os.path.join(ROOT, "results", "recon_g1", f"seed_{seed}")
        os.makedirs(os.path.join(self.out, "images"), exist_ok=True)
        self.writer = None
        if video:
            import imageio
            self.writer = imageio.get_writer(os.path.join(self.out, "camera_yolo.mp4"), fps=10, codec="libx264",
                                             quality=6, macro_block_size=8)
        self.env_geoms = np.array([self.m.geom_group[i] in (G_VIS, G_COL) for i in range(self.m.ngeom)])
        self.robot_body0 = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.best_img = {}

    @property
    def true_pose(self):
        return float(self.d.qpos[0]), float(self.d.qpos[1]), yaw_of(self.d.qpos[3:7])

    @property
    def pose(self):
        """Pose utilisee par la carte, l'exploration et le placement des objets."""
        if self.pose_mode == "slam":
            return self.odo.pose2d
        return self.true_pose

    def odometry_step(self, t):
        pts = self.lidar3d.scan(self.m, self.d)
        self.odo.update(pts)
        self.odo_log["t"].append(round(t, 2))
        self.odo_log["vrai"].append([round(v, 4) for v in self.true_pose])
        self.odo_log["estime"].append([round(v, 4) for v in self.odo.pose2d])
        return pts

    def add_to_cloud(self, pts):
        """Points capteur -> monde, avec la pose qui sert a la carte (estimee en --pose slam, vraie sinon)."""
        if pts is None:
            pts = self.lidar3d.scan(self.m, self.d)
        pts = pts[np.linalg.norm(pts, axis=1) >= NUAGE_MIN_R]
        if self.pose_mode == "slam":
            R, p = self.odo.T[:3, :3], self.odo.T[:3, 3]
        else:
            R, p = self.lidar3d.sensor_pose(self.d)
        self.nuage.add(pts @ R.T + p)

    def write_fouille(self):
        """grille.npz, nuage_3d.npz, trajectoire.npz (PLAN_EQUIPE_FOUILLE_MAISON.md, § 4.1-4.3)."""
        M = self.map
        tag = "slam" if self.pose_mode == "slam" else "vrai"
        np.savez_compressed(os.path.join(self.out, "grille.npz"), occupied=M.occupied(), seen=M.seen.copy(),
                            free=M.free(), resolution=float(X.RES), origine=np.asarray(X.ORIGIN, float), pose=tag)
        np.savez_compressed(os.path.join(self.out, "nuage_3d.npz"), points=self.nuage.points().astype(np.float32),
                            pose=tag)
        tl = self.traj_log
        np.savez_compressed(os.path.join(self.out, "trajectoire.npz"), t=np.asarray(tl["t"], float),
                            est=np.asarray(tl["est"], float).reshape(-1, 3),
                            vrai=np.asarray(tl["vrai"], float).reshape(-1, 3))
        if self.qpos_log is not None and self.qpos_log["qpos"]:      # rejeu : posture complete + noms des articulations
            m = self.m
            names = [m.joint(j).name for j in range(m.njnt)]
            adr = np.asarray(m.jnt_qposadr, int)
            np.savez_compressed(os.path.join(self.out, "qpos.npz"), t=np.asarray(self.qpos_log["t"], float),
                                qpos=np.stack(self.qpos_log["qpos"]), n_obj=np.asarray(self.qpos_log["n_obj"], int),
                                joint_names=np.asarray(names), joint_qposadr=adr)

    def fallen(self):
        g = gravity_orientation(self.d.qpos[3:7])
        return self.d.qpos[2] < 0.45 or g[2] > -0.5

    def touching(self):
        """Nom de la geometrie (mur, meuble) touchee par le robot, ou None."""
        for c in self.d.contact[:self.d.ncon]:
            a, b = self.env_geoms[c.geom1], self.env_geoms[c.geom2]
            if a != b:
                gid = c.geom1 if a else c.geom2
                return mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
        return None

    def perceive(self, t, frame):
        if self.det is None:
            return
        rgb, dep = self.cam.grab(self.d)
        dets = self.det(rgb)
        shown = []
        for (x0, y0, x1, y1, s, c) in dets:
            loc = self.cam.locate(self.d, dep, (x0, y0, x1, y1))
            if loc is not None and self.pose_mode == "slam":      # position vue depuis la pose estimee
                loc = (body_to_world(loc[0], self.true_pose, self.pose),) + tuple(loc[1:])
            tr = None
            if loc is not None and loc[1] <= MAX_DEPTH:
                tr = self.tracker.add(c, loc[0], s, loc[1], t, frame)
                if tr.best_frame == frame:
                    self.best_img[id(tr)] = (x0, y0, x1, y1, s, c, rgb)
            shown.append((x0, y0, x1, y1, s, c, tr))
        x, y, _ = self.pose
        img = draw(rgb, [(a, b_, c_, d_, s, c, (tr if tr is not None and tr.hits >= MIN_HITS else None))
                         for (a, b_, c_, d_, s, c, tr) in shown],
                   f"t={t:6.1f}s  {self.P.room_of(x, y)}  objets confirmes : {len(self.tracker.confirmed())}  [{self.detector}]")
        if self.writer is not None:
            self.writer.append_data(img)

    def run(self, verbose=True):
        m, d, M = self.m, self.d, self.map
        t, k, frame = 0.0, 0, 0
        state, goal, path, g = "GO", None, None, None
        spin_acc, spin_prev = 0.0, 0.0
        traj, events = [], []
        stuck_ref, stuck_t, n_stuck, backup_until = None, 0.0, 0, -1.0
        bumps, touching_prev = 0, None
        fell, end_reason = False, "temps max"
        n_goals = 0
        slam = self.pose_mode == "slam"
        x, y, yaw = self.pose
        M.scan(m, d, *self.true_pose, est=self.pose if slam else None)
        t_wall = time.time()
        while t < self.tmax:
            pts = None
            if self.odo is not None:                   # odometrie LiDAR a 10 Hz (une image par pas de navigation)
                pts = self.odometry_step(t)
            x, y, yaw = self.pose
            if self.sorties:
                if k % NUAGE_EVERY == 0:
                    self.add_to_cloud(pts)
                self.traj_log["t"].append(round(t, 2))
                self.traj_log["est"].append((x, y, yaw))
                self.traj_log["vrai"].append(self.true_pose)
            xt, yt, _ = self.true_pose
            if k % LIDAR_EVERY == 0:
                M.scan(m, d, *self.true_pose, est=(x, y, yaw) if slam else None)
            if k % CAM_EVERY == 0:
                self.perceive(t, frame)
                frame += 1
            if k % PLAN_EVERY == 0 or (state == "GO" and path is None):
                g = M.plan_graph((x, y))
                if g is None:
                    end_reason = "robot enferme"
                    break
                if state == "GO":
                    T = M.targets(g)
                    keep = goal is not None and T[tuple(X.to_cell(goal))]
                    if not keep:
                        ch = (self.strategie.choose_goal(M, g, (x, y)) if self.strategie is not None
                              else M.choose_goal(g, (x, y)))
                        if ch is None:
                            end_reason = "exploration terminee (plus de cible atteignable)"
                            break
                        goal = ch[0]
                        n_goals += 1
                        events.append({"t": round(t, 1), "evenement": "cible", "x": round(float(goal[0]), 2),
                                       "y": round(float(goal[1]), 2), "piece": self.P.room_of(*goal)})
                        stuck_ref, stuck_t = (x, y), t
                    path = M.path_to(g, goal)
            # --- commande ---
            if t < backup_until:
                vx, wz = -0.2, 0.0
            elif state == "SPIN":
                vx, wz = 0.0, 0.6
                dy = (yaw - spin_prev + np.pi) % (2 * np.pi) - np.pi
                spin_acc += abs(dy)
                spin_prev = yaw
                if spin_acc >= 2 * np.pi or (spin_acc > np.pi / 2 and k % 5 == 0
                                             and M.remaining_near(g, np.array([x, y]), 3.5) == 0):
                    M.block_around(np.array([x, y]), 1.5)
                    state, goal, path = "GO", None, None
                    events.append({"t": round(t, 1), "evenement": "tour termine", "tour_deg": round(np.degrees(spin_acc))})
                vx = 0.0 if state == "SPIN" else vx
            else:
                if path is None or len(path) < 2:
                    vx, wz = 0.0, 0.0
                    if goal is not None and np.hypot(goal[0] - x, goal[1] - y) < 0.4:
                        state, spin_acc, spin_prev = "SPIN", 0.0, yaw
                    elif goal is not None:          # cible non atteignable sur la carte gonflee
                        M.block_around(goal, 0.8)
                        goal = None
                else:
                    vx, wz = X.follow(path, x, y, yaw)
                    if np.hypot(goal[0] - x, goal[1] - y) < 0.4:
                        state, spin_acc, spin_prev = "SPIN", 0.0, yaw
                        vx, wz = 0.0, 0.0
                if state == "GO" and goal is not None and t - stuck_t > 6.0:
                    if np.hypot(x - stuck_ref[0], y - stuck_ref[1]) < 0.15:
                        n_stuck += 1
                        events.append({"t": round(t, 1), "evenement": "bloque", "x": round(x, 2), "y": round(y, 2)})
                        M.block_around(goal, 0.8)
                        goal, path = None, None
                        backup_until = t + 1.5
                    stuck_ref, stuck_t = (x, y), t
            # --- physique ---
            for _ in range(STEPS):
                self.walker.step(m, d, [vx, 0.0, wz])
            t += NAV_DT
            k += 1
            tc = self.touching()
            if tc and not touching_prev:
                bumps += 1
                events.append({"t": round(t, 1), "evenement": "contact", "avec": tc, "x": round(x, 2), "y": round(y, 2),
                               "etat": state})
            touching_prev = tc
            if k % 5 == 0:                             # trajectoire VRAIE (metriques : distance, pieces, couverture)
                traj.append((round(xt, 2), round(yt, 2)))
            if self.qpos_log is not None and k % 2 == 0:    # posture complete (rejeu video, TALOS_QPOS_LOG=1)
                self.qpos_log["t"].append(t)
                self.qpos_log["qpos"].append(self.d.qpos.astype(np.float32).copy())
                self.qpos_log["n_obj"].append(len(self.tracker.confirmed()))
            if self.fallen():
                fell, end_reason = True, "chute"
                events.append({"t": round(t, 1), "evenement": "chute", "x": round(x, 2), "y": round(y, 2)})
                break
            if verbose and k % 300 == 0:
                print(f"  t={t:5.0f}s  ({x:5.2f},{y:5.2f}) {self.P.room_of(x, y):16s} etat={state:4s} cibles={n_goals} "
                      f"objets={len(self.tracker.confirmed())}  [{time.time() - t_wall:.0f}s reel]", flush=True)
        if self.writer is not None:
            self.writer.close()
        return self.report(t, traj, events, fell, end_reason, bumps, n_stuck, n_goals, time.time() - t_wall)

    def report(self, t, traj, events, fell, end_reason, bumps, n_stuck, n_goals, wall_s):
        conf = self.tracker.confirmed()
        metrics, rows = evaluate(conf, self.b.objects)
        rooms_visited = sorted({self.P.room_of(x, y) for x, y in traj})
        cov = self.map.seen & self.map.free()
        inside = np.zeros_like(cov)
        ii, jj = np.nonzero(self.map.free())
        c = X.to_xy(np.c_[ii, jj])
        inb = (c[:, 0] > 0) & (c[:, 0] < self.P.W) & (c[:, 1] > 0) & (c[:, 1] < self.P.H)
        inside[ii[inb], jj[inb]] = True
        metrics.update({
            "graine": self.seed, "detecteur": self.detector, "duree_s": round(t, 1), "fin": end_reason,
            "chutes": int(fell), "contacts_murs_meubles": bumps, "blocages": n_stuck, "cibles_exploration": n_goals,
            "pieces_visitees": [r for r in rooms_visited if r in self.P.rooms],
            "pieces": len(self.P.rooms), "plan": self.P.name,
            "couverture_camera_sol": round(float((cov & inside).sum() / max(1, inside.sum())), 3),
            "distance_m": round(float(np.sum(np.hypot(*np.diff(np.array(traj), axis=0).T))) if len(traj) > 1 else 0.0, 1),
            "images_traitees": int(round(t / (CAM_EVERY * NAV_DT))), "temps_calcul_s": round(wall_s, 1),
            "pose": self.pose_mode,
        })
        if self.odo is not None and len(self.odo_log["vrai"]) > 1:
            from .slam import pose_errors
            metrics["odometrie"] = pose_errors(np.array(self.odo_log["vrai"]), np.array(self.odo_log["estime"]))
            metrics["odometrie"]["icp_ms_par_image"] = round(1000 * self.odo.t_icp / max(1, self.odo.n), 1)
        # images : meilleure vue de chaque objet confirme
        for i, tr in enumerate(conf):
            if id(tr) in self.best_img:
                x0, y0, x1, y1, s, cl, rgb = self.best_img[id(tr)]
                fn = f"{i:02d}_{tr.room.replace(' ', '_')}_{cl.replace(' ', '_')}.jpg"
                cv2.imwrite(os.path.join(self.out, "images", fn),
                            cv2.cvtColor(draw(rgb, [(x0, y0, x1, y1, s, cl, tr)], f"{cl} - {tr.room}"), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
                rows[i]["image"] = "images/" + fn
        by_room = {}
        for r in rows:
            by_room.setdefault(r["piece"], []).append(r)
        gt = [{"objet": o.model, "classe": o.cls, "piece": o.room, "x": round(float(o.xy[0]), 2), "y": round(float(o.xy[1]), 2),
               "type": "support" if o.ignore else ("leurre" if o.cls is None else "cible")} for o in self.b.objects]
        absorbed = [{"classe": a.cls, "absorbee_par": h.cls, "x": round(float(a.xy[0]), 2), "y": round(float(a.xy[1]), 2),
                     "images": a.hits} for a, h in getattr(self.tracker, "absorbed", [])]
        if self.strategie is not None:
            j = self.strategie.journal
            metrics["strategie"] = dict(nom=self.strategie.nom, choix=len(j),
                                        meme_piece=sum(e["choix"] == "meme piece" for e in j),
                                        piece_suivante=sum(e["choix"] == "piece suivante" for e in j),
                                        recoins=sum(e["choix"] == "recoin" for e in j))
        out = {"fin": FIN_FOUILLE.get(end_reason, end_reason), "metriques": metrics, "objets_par_piece": by_room, "hypotheses_absorbees": absorbed, "verite_terrain": gt, "evenements": events,
               "trajectoire": traj}
        if self.odo is not None:
            out["trajectoire_estimee"] = [e[:2] for e in self.odo_log["estime"][::5]]
        with open(os.path.join(self.out, "detections.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        self.plot(conf, rows, traj)
        if self.sorties:
            self.write_fouille()
        return out

    def plot(self, conf, rows, traj):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        M = self.map
        img = np.full(M.shape + (3,), 0.55)
        img[M.free()] = (0.93, 0.93, 0.93)
        img[M.free() & M.seen] = (0.80, 0.92, 0.80)
        img[M.occupied()] = (0.15, 0.15, 0.15)
        ext = [X.ORIGIN[0], X.ORIGIN[0] + M.shape[0] * X.RES, X.ORIGIN[1], X.ORIGIN[1] + M.shape[1] * X.RES]
        fig, ax = plt.subplots(figsize=(12, 9.5))
        ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", extent=ext)
        for name, (x0, y0, x1, y1) in self.P.rooms.items():
            ax.text((x0 + x1) / 2, y1 - 0.35 if name != "couloir" else (y0 + y1) / 2 + 0.55, name, ha="center",
                    fontsize=9, color="#335", style="italic")
        if traj:
            tj = np.array(traj)
            ax.plot(tj[:, 0], tj[:, 1], "-", color="#1f6fd1", lw=1.2, alpha=0.8, label="trajectoire G1")
        if self.odo is not None and self.odo_log["estime"]:
            te = np.array(self.odo_log["estime"])
            ax.plot(te[:, 0], te[:, 1], "--", color="#c51b8a", lw=1.0, alpha=0.8, label="trajectoire estimee (LiDAR)")
        for o in self.b.objects:
            col = "#888" if o.ignore else ("#b5651d" if o.cls is None else "#000")
            ax.add_patch(plt.Rectangle(o.xy - o.size[:2] / 2, *o.size[:2], fill=False, ec=col, lw=0.8, ls="--"))
        colors = {"vrai": "#1a9c3a", "faux positif": "#d62728", "doublon": "#ff9f1c", "support ignore": "#999"}
        for tr, r in zip(conf, rows):
            ax.plot(*tr.xy, "o", ms=8, color=colors[r["verdict"]], mec="k", mew=0.6)
            ax.annotate(tr.cls, tr.xy, xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=colors[r["verdict"]])
        for v, c in colors.items():
            ax.plot([], [], "o", color=c, mec="k", label=v)
        ax.plot([], [], "s", mfc="none", mec="k", ls="none", label="objet pose (verite terrain)")
        ax.set_xlim(-0.5, self.P.W + 0.5); ax.set_ylim(-0.5, self.P.H + 0.5); ax.set_aspect("equal")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=6, fontsize=8, frameon=False)
        ax.set_title(f"Carte des detections - graine {self.seed} - {self.detector} (vert clair : sol vu par la camera)")
        fig.tight_layout()
        fig.savefig(os.path.join(self.out, "carte.png"), dpi=110)
        plt.close(fig)


def summary(results, out_dir):
    keys = ["objets_poses", "objets_trouves", "faux_positifs", "doublons", "chutes", "contacts_murs_meubles", "blocages",
            "duree_s", "distance_m", "couverture_camera_sol"]
    tot = {k: sum(r["metriques"][k] for r in results) for k in ("objets_poses", "objets_trouves", "faux_positifs", "chutes")}
    s = {"graines": [r["metriques"]["graine"] for r in results], "total": tot,
         "rappel_global": round(tot["objets_trouves"] / max(1, tot["objets_poses"]), 3),
         "precision_globale": round(tot["objets_trouves"] / max(1, tot["objets_trouves"] + tot["faux_positifs"]), 3),
         "par_graine": [{k: r["metriques"][k] for k in keys + ["graine", "detecteur", "fin", "faux_positifs_causes"]}
                        for r in results]}
    with open(os.path.join(out_dir, "resume.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    houses = "--houses " if str(results[0]["metriques"].get("plan", "")).startswith("maison") else ""
    lines = ["# Reconnaissance de batiment G1 + YOLOX : resume", "",
             f"Commande : `python -m talos2.recon_g1.mission {houses}--seeds {' '.join(map(str, s['graines']))} "
             f"--detector {results[0]['metriques']['detecteur']}`", "",
             "| graine | plan | zones visitees | trouves / poses | faux positifs (classe, leurre, rien) | doublons | chutes | contacts | blocages | duree (s) | fin | sol vu |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        mm = r["metriques"]
        c = mm["faux_positifs_causes"]
        lines.append(f"| {mm['graine']} | {mm.get('plan', 'plan fixe')} | {len(mm['pieces_visitees'])} / {mm.get('pieces', 7)} | "
                     f"{mm['objets_trouves']} / {mm['objets_poses']} | {mm['faux_positifs']} "
                     f"({c['mauvaise classe']}, {c['leurre']}, {c['rien']}) | {mm['doublons']} | {mm['chutes']} | "
                     f"{mm['contacts_murs_meubles']} | {mm['blocages']} | {mm['duree_s']} | {mm['fin']} | "
                     f"{mm['couverture_camera_sol']:.0%} |")
    lines += ["", f"Total : {tot['objets_trouves']} / {tot['objets_poses']} objets trouves "
                  f"(rappel {s['rappel_global']:.0%}), {tot['faux_positifs']} faux positifs "
                  f"(precision {s['precision_globale']:.0%}), {tot['chutes']} chute(s)."]
    with open(os.path.join(out_dir, "resume.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--detector", default="yolox_s", choices=["yolox_s", "yolox_m", "yolox_tiny", "yolox_nano"])
    ap.add_argument("--tmax", type=float, default=900.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "recon_g1"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--houses", action="store_true", help="maisons aleatoires (housegen.random_plan(graine)) au lieu du plan fixe")
    ap.add_argument("--summarize", action="store_true", help="refaire seulement le resume depuis <out>/seed_*/detections.json")
    ap.add_argument("--pose", default="vrai", choices=["vrai", "slam", "eval"],
                    help="vrai : pose du simulateur (defaut) ; slam : odometrie LiDAR KISS-ICP (slam.py) ; "
                         "eval : pose vraie + odometrie mesuree en parallele")
    ap.add_argument("--strategie", default="proche", choices=["proche", "pieces"],
                    help="choix des cibles : proche (d'origine) ou pieces (finir la piece en cours, puis la suivante, "
                         "puis les recoins ; recon_g1/strategie.py)")
    ap.add_argument("--sorties-fouille", action="store_true",
                    help="ecrire aussi grille.npz, nuage_3d.npz, trajectoire.npz par graine (commande talos2.fouille)")
    a = ap.parse_args()
    if a.summarize:       # runs lances en parallele (une graine par processus) : on agrege leurs fichiers
        results = []
        for s in a.seeds:
            with open(os.path.join(a.out, f"{'maison' if a.houses else 'seed'}_{s}", "detections.json"), encoding="utf-8") as f:
                results.append(json.load(f))
        s = summary(results, a.out)
        print(json.dumps({k: s[k] for k in ("total", "rappel_global", "precision_globale")}, ensure_ascii=False))
        return
    results = []
    for s in a.seeds:
        print(f"== graine {s} ({a.detector})", flush=True)
        plan = None
        if a.houses:
            from .housegen import random_plan
            plan = random_plan(s)
        mis = Mission(s, a.detector, a.tmax, os.path.join(a.out, f"{'maison' if a.houses else 'seed'}_{s}"),
                      video=not a.no_video, plan=plan, pose=a.pose,
                      sorties_fouille=a.sorties_fouille, strategie=a.strategie)
        r = mis.run()
        mm = r["metriques"]
        print(f"   fin : {mm['fin']} a t={mm['duree_s']} s ; trouves {mm['objets_trouves']}/{mm['objets_poses']}, "
              f"faux positifs {mm['faux_positifs']}, chutes {mm['chutes']}, contacts {mm['contacts_murs_meubles']}", flush=True)
        results.append(r)
    s = summary(results, a.out)
    print(json.dumps({k: s[k] for k in ("total", "rappel_global", "precision_globale")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

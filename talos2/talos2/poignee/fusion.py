"""Démo fusionnée : reconnaissance (marche, carte LiDAR, YOLOX sur la caméra tête) + ouverture d'une porte fermée
à béquille (séquence entraînée, contrôle v2), dans un logement de deux pièces.

    python -m talos2.poignee.fusion --out results/poignee/fusion

Scénario : le G1 29 ddl à mains Dex3-1 part du salon, fait une ronde (carte LiDAR + détection d'objets), va se placer
devant la porte fermée (pêne engagé dans la gâche), l'ouvre à la main droite (paramètres entraînés, RobotV2), entre dans
la chambre et continue la reconnaissance. Jambes : GR00T-WholeBodyControl (Balance / Walk) ; aucune force appliquée,
gravité -9,81. Navigation par points de passage fixes (le plan de la ronde est donné, pas d'exploration autonome ici).
Sorties : fusion.mp4 (vue suivie + caméra tête avec détections), carte.png, rapport.json.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import mujoco
import numpy as np

from ..recon_g1 import explore as X
from ..recon_g1.building import CAM_FOVY, CAM_PITCH, CAM_POS, G_COL, G_VIS, _register
from ..recon_g1.fetch import MODELS
from ..recon_g1.perception import HeadCamera, YoloX, draw
from ..recon_g1.tracker import MIN_HITS, Tracker
from .controle_v2 import RobotV2
from .scene import Porte, build
from .sequence import STANDOFF_X, STANDOFF_Y, OPEN_OK_DEG, Params, episode

W, H = 9.0, 5.2
DOOR = dict(door_x=4.5, hinge_y=3.0)
OBJETS = [  # (modèle Poly Haven CC0, x, y, cap en degrés)
    ("Sofa_01", 1.6, 4.55, 180), ("potted_plant_01", 0.5, 0.5, 0), ("ArmChair_01", 2.6, 0.7, 90),
    ("GothicBed_01", 7.6, 3.9, 180), ("dining_table", 7.2, 1.0, 0), ("potted_plant_02", 8.5, 4.7, 0),
]


def room_of(x, y):
    return "salon" if x < DOOR["door_x"] else "chambre"


def maison(spec):
    """Murs du logement (groupe vu par le LiDAR), mobilier détectable, caméra tête, lumières."""
    for n in ("wall_l", "wall_r", "jamb_hinge", "jamb_strike", "door_panel"):
        spec.geom(n).group = G_VIS
    w = spec.worldbody
    wall = [0.88, 0.86, 0.82, 1]
    t, h = 0.06, 1.25
    for (cx, cy, sx, sy) in [(W / 2, -t, W / 2 + t, t), (W / 2, H + t, W / 2 + t, t), (-t, H / 2, t, H / 2),
                             (W + t, H / 2, t, H / 2)]:
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, h], pos=[cx, cy, h], rgba=wall, group=G_VIS)
    xc = DOOR["door_x"] + 0.02
    for (y0, y1) in [(0.0, 0.88), (4.26, H)]:          # cloison de part et d'autre du bâti de la porte
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, (y1 - y0) / 2, h], pos=[xc, (y0 + y1) / 2, h],
                   rgba=wall, group=G_VIS)
    spec.add_material(name="sol_bois", rgba=[0.62, 0.52, 0.40, 1])
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[W / 2, H / 2, 0.001], pos=[W / 2, H / 2, 0.001],
               material="sol_bois", contype=0, conaffinity=0)
    cache = {}
    for mid, x, y, yaw in OBJETS:
        parts, lo, hi = _register(spec, mid, cache)
        e = np.radians(yaw)
        for mname, mat in parts:
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, pos=[x, y, 0], euler=[0, 0, e],
                       material=mat, group=G_VIS, contype=0, conaffinity=0)
        c, s = abs(np.cos(e)), abs(np.sin(e))
        ext = hi - lo
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(ext[0] * c + ext[1] * s) / 2, (ext[0] * s + ext[1] * c) / 2,
                   (hi[2] - lo[2]) / 2], pos=[x, y, (hi[2] + lo[2]) / 2], group=G_COL, rgba=[1, 0, 0, 0])
    cp, sp = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
    spec.body("pelvis").add_camera(name="recon_cam", pos=list(CAM_POS), xyaxes=[0, -1, 0, sp, 0, cp], fovy=CAM_FOVY)
    for (x, y) in [(2.2, 2.6), (6.8, 2.6)]:
        w.add_light(pos=[x, y, 2.4], dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.48], castshadow=False)
    w.add_light(pos=[W / 2, H / 2, 8], dir=[0.2, 0.1, -1], diffuse=[0.35, 0.35, 0.33], castshadow=True)


def yaw_of(q):
    w_, x, y, z = q
    return float(np.arctan2(2 * (w_ * z + x * y), 1 - 2 * (y * y + z * z)))


class Demo:
    def __init__(self, out, detector="yolox_s"):
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.porte = Porte(**DOOR)
        self.m, self.info = build(self.porte, visuel=True, decor=maison)
        self.d = mujoco.MjData(self.m)
        self.R = RobotV2(self.m)
        self.prm = Params(**json.load(open(os.path.join("results", "poignee", "entrainement", "params_best.json"),
                                           encoding="utf-8"))["params"])
        self.R.reset(self.m, self.d, xy=(1.0, 2.0), yaw=0.0)
        self.map = X.GridMap(W, H)
        self.cam = HeadCamera(self.m)
        self.det = YoloX(detector, threads=2)
        self.tracker = Tracker(room_of)
        self.rend = mujoco.Renderer(self.m, 480, 640)
        self.vcam = mujoco.MjvCamera()
        self.vcam.distance, self.vcam.elevation = 3.2, -28
        self.frames, self.k, self.t = [], 0, 0.0
        self.last_img = np.zeros((480, 640, 3), np.uint8)
        self.events = []
        self.phase = "ronde salon"

    # ------------------------------------------------------------- un pas de commande (50 Hz) déjà joué
    def tick(self, label=None):
        d, k = self.d, self.k
        x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), yaw_of(d.qpos[3:7])
        if k % 10 == 0:
            self.map.scan(self.m, d, x, y, yaw)
        if k % 20 == 0:
            rgb, dep = self.cam.grab(d)
            shown = []
            for (x0, y0, x1, y1, s, c) in self.det(rgb):
                loc = self.cam.locate(d, dep, (x0, y0, x1, y1))
                tr = self.tracker.add(c, loc[0], s, loc[1], self.t, k) if loc is not None and loc[1] < 5.5 else None
                shown.append((x0, y0, x1, y1, s, c, tr if tr is not None and tr.hits >= MIN_HITS else None))
            self.last_img = draw(rgb, shown, f"camera tete  YOLOX  objets confirmes : {len(self.tracker.confirmed())}")
        if k % 4 == 0:
            self.vcam.lookat[:] = [x, y, 0.8]
            self.vcam.azimuth = np.degrees(yaw) + 200
            self.rend.update_scene(d, self.vcam)
            img = self.rend.render().copy()
            da = np.degrees(d.qpos[self.info["door_q"]])
            ha = np.degrees(d.qpos[self.info["handle_q"]])
            txt = f"t={self.t:5.1f}s  {label or self.phase}  {room_of(x, y)}  bequille {ha:4.0f} deg  porte {da:4.0f} deg"
            cv2.rectangle(img, (0, 0), (640, 30), (20, 20, 20), -1)
            cv2.putText(img, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            self.frames.append(np.hstack([img, self.last_img]))
        self.k += 1
        self.t += 0.02

    def stand(self, sec):
        self.R.cmd[:] = 0
        for _ in range(int(sec / 0.02)):
            self.R.step(self.m, self.d)
            self.tick()
            if self.R.fallen(self.d):
                raise RuntimeError("chute")

    def goto(self, gx, gy, gyaw=None, tol=0.08, tmax=40.0, fin=False):
        """Suivi de point : tourner vers le but, marcher ; fin=True : approche lente omnidirectionnelle précise."""
        d, R = self.d, self.R
        for _ in range(int(tmax / 0.02)):
            x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), yaw_of(d.qpos[3:7])
            dx, dy = gx - x, gy - y
            dist = np.hypot(dx, dy)
            ex, ey = np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy
            tyaw = gyaw if (gyaw is not None and (fin or dist < 0.3)) else np.arctan2(dy, dx)
            eyaw = (tyaw - yaw + np.pi) % (2 * np.pi) - np.pi
            if dist < tol and (gyaw is None or abs(eyaw) < np.radians(3)):
                break
            if fin:
                cmd = [np.clip(1.2 * ex, -0.15, 0.15), np.clip(1.2 * ey, -0.12, 0.12), np.clip(1.5 * eyaw, -0.3, 0.3)]
                if np.hypot(*cmd[:2]) < 0.06 and abs(cmd[2]) < 0.06:   # sous le seuil de la marche : petite poussée
                    sc = 0.06 / max(np.hypot(*cmd[:2]), 1e-6)
                    cmd[0], cmd[1] = cmd[0] * sc, cmd[1] * sc
            elif abs(eyaw) > 0.5:
                cmd = [0.0, 0.0, np.clip(1.5 * eyaw, -0.6, 0.6)]
            else:
                cmd = [np.clip(0.8 * dist, 0.1, 0.45), 0.0, np.clip(1.5 * eyaw, -0.5, 0.5)]
            R.cmd[:] = cmd
            R.step(self.m, d)
            self.tick()
            if R.fallen(d):
                raise RuntimeError("chute")
        R.cmd[:] = 0

    def run(self):
        p, prm = self.porte, self.prm
        res = dict(scenario="ronde salon -> ouverture porte fermee (v2) -> ronde chambre")
        try:
            self.stand(1.0)
            for wp in [(2.6, 2.0), (2.6, 3.6), (1.4, 3.6), (2.0, 2.4)]:
                self.goto(*wp)
            self.phase = "approche porte"
            y_grip = p.hinge_y - p.width + 0.065 + prm.gy
            sx, sy = p.door_x - STANDOFF_X + prm.stand_x, y_grip + STANDOFF_Y + prm.stand_y
            self.goto(sx - 0.4, sy)
            self.goto(sx, sy, gyaw=0.0, tol=0.025, tmax=25, fin=True)
            self.stand(1.0)
            res["erreur_placement_cm"] = round(100 * float(np.hypot(self.d.qpos[0] - sx, self.d.qpos[1] - sy)), 1)
            res["erreur_cap_deg"] = round(float(np.degrees(yaw_of(self.d.qpos[3:7]))), 1)
            self.phase = "ouverture porte (v2)"
            r = episode(p, prm, etat=(self.m, self.info, self.d, self.R), hook=lambda t, ph: self.tick(f"porte : {ph}"))
            res["porte"] = {k: r[k] for k in ("success", "fell", "max_handle_deg", "max_door_deg", "unlatched")}
            if r["fell"]:
                raise RuntimeError("chute")
            self.R.set_right_arm(np.array([0.05, -0.15, 0.0, 1.3, 0, 0, 0]))
            self.R.grip = 0.0
            self.phase = "passage de la porte"
            mid = p.hinge_y - p.width / 2
            self.goto(p.door_x - 0.3, mid, gyaw=0.0, tol=0.08, fin=True, tmax=15)
            for wp in [(p.door_x + 0.9, mid), (6.6, 2.4)]:
                self.goto(*wp)
            self.phase = "ronde chambre"
            for wp in [(6.6, 1.9), (7.6, 2.6), (6.2, 3.2)]:
                self.goto(*wp)
            self.stand(1.0)
            res["fin"] = "mission terminee"
        except RuntimeError as e:
            res["fin"] = str(e)
        x, y = float(self.d.qpos[0]), float(self.d.qpos[1])
        res["position_finale"] = [round(x, 2), round(y, 2), room_of(x, y)]
        res["duree_s"] = round(self.t, 1)
        conf = self.tracker.confirmed()
        res["objets_confirmes"] = [dict(classe=tr.cls, piece=room_of(*tr.xy[:2]), xy=np.round(tr.xy[:2], 2).tolist())
                                   for tr in conf] if conf and hasattr(conf[0], "xy") else [str(c) for c in conf]
        res["verite_terrain"] = [dict(modele=m_, classe=MODELS.get(m_), piece=room_of(x_, y_)) for (m_, x_, y_, _) in OBJETS]
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "poignee", "fusion"))
    a = ap.parse_args()
    demo = Demo(a.out)
    res = demo.run()
    import imageio
    imageio.mimsave(os.path.join(a.out, "fusion.mp4"), demo.frames, fps=12, codec="libx264", quality=7, macro_block_size=8)
    occ = demo.map.occupied().T[::-1]
    seen = demo.map.seen.T[::-1]
    img = np.full(occ.shape + (3,), 235, np.uint8)
    img[seen] = (200, 225, 200)
    img[occ] = (40, 40, 40)
    cv2.imwrite(os.path.join(a.out, "carte.png"), cv2.resize(img, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))
    json.dump(res, open(os.path.join(a.out, "rapport.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

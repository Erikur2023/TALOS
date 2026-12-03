"""Démo enchaînée « porte suspecte » en un seul plan : le robot fait les gestes qui tuent, l'homme garde les décisions.

    python -m talos2.poignee.demo_porte_suspecte --out results/poignee/demo_porte_suspecte --graine 0

Logement de 2 pièces (fusion.py). Le G1 29 ddl, outil sur mesure au poignet droit (le G1 réel n'a pas de mains) :
 1. ronde du salon (carte LiDAR, détection d'objets) ;
 2. porte fermée de la chambre = SUSPECTE ; arrêt à ~1,2 m ; béquille mesurée par la caméra de profondeur + LiDAR ;
 3. RADAR à travers la porte (MODÈLE statistique annoncé, radar_mur.py) ; PHOTOS rapprochées enregistrées ;
 4. FEU VERT de l'opérateur (simulé, annoncé à l'écran) ;
 5. pose du crochet avec l'outil (force sur la béquille mesurée), lâcher, recul à l'abri, corde à la cheville,
    traction en s'éloignant ; la porte (à tirer, sans ferme-porte : porte intérieure) s'ouvre à distance ;
 6. attente, entrée dans la chambre : mannequin + réplique de fusil ; détection D-FINE-S (Arlann, Open Images,
    niveaux d'alerte validés) -> alerte ;
 7. sorties : demo.mp4, carte.png, photo_porte.png, rapport.json.
Navigation par points de passage donnés (plan de ronde fixé) ; la porte, la béquille et la commande d'ouverture
viennent des capteurs ; la vérité du simulateur ne sert qu'au rapport et au modèle de radar.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import mujoco
import numpy as np

from ..recon_g1 import explore as X
from ..recon_g1.building import G_COL, G_VIS, _register
from ..recon_g1.perception import HeadCamera, YoloX
from ..recon_g1.radar_mur import Personne, RadarMur
from ..recon_g1.tracker import Tracker
from .fusion import DOOR, MARGE_NAV, Demo, maison, room_of, yaw_of
from .outil import RobotOutil, scene_kw
from .perception_porte import Perception
from .scene import Porte, build
from .sequence import _frame_percu
from .sequence_crochet import ParamsCrochet, arret_crochet, episode_crochet

MANNEQUIN_XY = (6.7, 4.3)
ARME_XY = (6.3, 1.4)
DFINE = r"C:\talos_shared\nuit\detection\dfine_s_talos_oi11.onnx"
DFINE_SHA = "e9ac8d046f348e429b0595d19a99d3c37749975f886b69d1407ba8d73b475219"
CLASSES_OI11 = ["Handgun", "Rifle", "Shotgun", "Weapon", "Knife", "Person", "Helmet", "Backpack", "Suitcase",
                "Mobile phone", "Laptop"]
PARAMS = os.path.join("results", "poignee", "reglage_crochet", "params_best.json")


def decor_chambre(spec):
    maison(spec)
    w = spec.worldbody
    peau, habit, pant = [0.82, 0.68, 0.55, 1], [0.25, 0.32, 0.28, 1], [0.2, 0.2, 0.24, 1]
    x, y = MANNEQUIN_XY
    kw = dict(type=mujoco.mjtGeom.mjGEOM_CAPSULE, group=G_VIS, contype=0, conaffinity=0)
    for dy in (-0.1, 0.1):
        w.add_geom(fromto=[x, y + dy, 0.08, x, y + dy, 0.85], size=[0.065, 0, 0], rgba=pant, **kw)
        w.add_geom(fromto=[x, y + 1.9 * dy, 1.42, x + 0.05, y + 2.4 * dy, 0.95], size=[0.045, 0, 0], rgba=habit, **kw)
    w.add_geom(fromto=[x, y, 0.95, x, y, 1.40], size=[0.16, 0, 0], rgba=habit, **kw)
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[x, y, 1.62], size=[0.11, 0, 0], rgba=peau, group=G_VIS,
               contype=0, conaffinity=0)
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, y, 0.85], size=[0.12, 0.2, 0.85], group=G_COL,
               rgba=[1, 0, 0, 0])
    parts, lo, hi = _register(spec, "replique_fusil", {})
    for mname, mat in parts:
        w.add_geom(name=f"replique_{mname}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                   pos=[ARME_XY[0], ARME_XY[1], 0.0], euler=[0, 0, 0.6], material=mat, group=G_VIS, contype=0,
                   conaffinity=0)


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class DemoCrochet(Demo):
    def __init__(self, out, graine=0, detector="yolox_s"):
        X.ROBOT_R = MARGE_NAV
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.main = "outil"
        self.porte = Porte(**DOOR)
        self.porte.sens = "tirer"
        self.porte.closer_k = 0.0                      # porte intérieure : pas de ferme-porte
        self.m, self.info = build(self.porte, visuel=True, decor=decor_chambre, **scene_kw("cheville", False, "n"))
        self.d = mujoco.MjData(self.m)
        self.R = RobotOutil(self.m)
        prm = json.load(open(PARAMS, encoding="utf-8"))["params"] if os.path.exists(PARAMS) else {}
        prm["rapide"] = False
        self.prm_c = ParamsCrochet(**prm)
        self.R.reset(self.m, self.d, xy=(1.0, 2.0), yaw=0.0)
        self.map = X.GridMap(9.0, 5.2)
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
        m = self.m
        self.robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == m.body("pelvis").id}
        self.main_droite = {b for b in self.robot_bodies if m.body(b).name.startswith(("right_hand", "right_wrist"))}
        self.chocs = {}
        self.rng = np.random.default_rng(graine)
        self.perc = Perception(self.m, cam="recon_cam")
        self.radar = RadarMur(self.m, np.random.default_rng(1000 + graine), exclure_corps=m.body("pelvis").id)
        self.personnes = [Personne(np.array([MANNEQUIN_XY[0], MANNEQUIN_XY[1], 1.2]), "respiration", "mannequin")]
        self.dfine = None
        if os.path.exists(DFINE) and _sha(DFINE) == DFINE_SHA:      # poids vérifiés (SHA-256 publié par Arlann)
            from ..detection.evaluate import DFineOnnx
            self.dfine = DFineOnnx(DFINE, providers=["CPUExecutionProvider"])
        self.alertes = []
        self.bandeau = ""

    def tick(self, label=None):
        super().tick(label)
        if self.dfine is not None and self.k % 20 == 0 and room_of(*self.d.qpos[:2]) == "chambre":
            rgb, dep = self.cam.grab(self.d)
            for (x0, y0, x1, y1, s, c) in self.dfine(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), score=0.5):
                from ..detection.alerte import niveau
                cl = CLASSES_OI11[c] if 0 <= c < len(CLASSES_OI11) else str(c)
                nv = niveau(cl, s)
                if nv in ("alerte", "a_verifier"):
                    loc = self.cam.locate(self.d, dep, (x0, y0, x1, y1))
                    self.alertes.append(dict(t=round(self.t, 1), classe=cl, score=round(s, 2), niveau=nv,
                                             xy=None if loc is None else np.round(loc[0][:2], 2).tolist()))
                    self.bandeau = f"ALERTE : {cl} ({s:.2f})" if nv == "alerte" else f"a verifier : {cl} ({s:.2f})"
        if self.bandeau and self.frames:
            img = self.frames[-1]
            cv2.rectangle(img, (0, 450), (img.shape[1], 480), (30, 30, 160), -1)
            cv2.putText(img, self.bandeau, (10, 471), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    def attendre(self, sec, label):
        self.R.cmd[:] = 0
        for _ in range(int(sec / 0.02)):
            self.R.step(self.m, self.d)
            self.tick(label)
            if self.R.fallen(self.d):
                raise RuntimeError("chute")

    def run(self):
        p, d = self.porte, self.d
        res = dict(scenario="ronde salon -> porte suspecte (radar, photos, feu vert, crochet, traction a l'abri) "
                            "-> chambre (mannequin, replique d'arme)", params_crochet=self.prm_c.__dict__)
        try:
            self.stand(1.0)
            for wp in [(2.6, 2.0), (2.6, 3.4), (1.4, 3.2), (2.0, 2.4)]:
                self.nav(*wp)
            # --- porte fermée : suspecte. Point d'approche du plan, ~1,2 m devant la porte
            self.phase = "porte fermee = SUSPECTE : approche"
            y_axe = p.hinge_y - p.width + 0.065
            sx, sy = p.door_x - 1.25, y_axe + self.prm_c.gy + self.prm_c.stand_y
            self.nav(sx - 0.3, sy)
            self.goto(sx, sy, gyaw=0.0, tol=0.08, tmax=25, fin=True)
            det = self.mesurer(6)
            if det is None:
                raise RuntimeError("poignee non vue par les capteurs")
            # --- radar à travers la porte (modèle), photos, feu vert
            self.attendre(0.5, "radar : mesure (modele)")
            tete = d.xpos[self.m.body("pelvis").id] + np.array([0, 0, 0.5])
            dets = self.radar.mesure(d, tete, yaw_of(d.qpos[3:7]), self.personnes)
            txt = RadarMur.texte(dets)
            res["radar"] = dict(texte=txt, detections=[x.__dict__ for x in dets], modele="statistique (radar_mur.py)")
            self.events.append(dict(t=round(self.t, 1), evenement=txt))
            self.attendre(2.5, txt + " (MODELE)")
            rgb, _ = self.cam.grab(d)
            cv2.imwrite(os.path.join(self.out, "photo_porte.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            self.attendre(1.0, "photos de la porte envoyees a l'equipe")
            self.attendre(2.0, "attente du FEU VERT de l'operateur (simule)")
            self.events.append(dict(t=round(self.t, 1), evenement="feu vert operateur (simule)"))
            # --- point d'arrêt calculé depuis la béquille PERÇUE
            sg = 1.0 if det["cote"] == "droite" else -1.0
            org, Rh, _ = _frame_percu(det, 0.0, 0.0)
            ax, ay, ayaw = arret_crochet(self.prm_c, org, Rh, sg)
            self.phase = "approche fine (capteurs)"
            self.goto(ax, ay, gyaw=ayaw, tol=0.025, tmax=25, fin=True)
            det = self.mesurer(3, garder=det)
            org_v, _, _ = __import__("talos2.poignee.sequence", fromlist=["_handle_frame"])._handle_frame(
                self.m, d, p, handle_angle=0.0)
            res["detection_poignee"] = dict(cote=det["cote"], erreur_axe_cm=round(100 * float(np.linalg.norm(
                det["axe"] + det["normale"] * det["avance"] - org_v)), 1))                     # rapport seulement
            # --- crochet : pose, lâcher, recul à l'abri, traction
            pt = org + Rh @ np.array([0.0, sg * self.prm_c.gy, 0.0])
            abri = (p.door_x - self.prm_c.dist_traction, float(pt[1]))
            r = episode_crochet(p, self.prm_c, percu=det, etat=(self.m, self.info, d, self.R), abri=abri,
                                hook=lambda t, ph, m, dd: self.tick(f"porte suspecte : {ph}"))
            res["crochet"] = {k: r[k] for k in ("succes", "pose_ok", "f_pose_max_N", "bequille_pendant_pose_deg",
                                                "max_handle_deg", "max_door_deg", "tension_max_N",
                                                "robot_porte_quand_elle_bouge_m", "fell", "phase_fin")}
            if r["fell"]:
                raise RuntimeError("chute")
            if not r["succes"]:
                raise RuntimeError(f"porte non ouverte ({r['phase_fin']})")
            self.attendre(3.0, "porte ouverte a distance : attente avant d'approcher")
            # --- entrée dans la chambre (passage par le milieu de l'ouverture), ronde, détection d'armes
            self.R.c = dict(self.R.c)
            self.R.c["height_cmd"] = 0.74
            self.phase = "entree dans la chambre"
            ymid = float(p.hinge_y - p.width / 2 - 0.08)
            self.goto(p.door_x - 0.7, ymid, gyaw=0.0, tol=0.1, tmax=25)
            self.goto(p.door_x + 0.8, ymid, gyaw=0.0, tol=0.15, tmax=20)
            self.phase = "ronde chambre"
            for wp in [(6.0, 2.0), (6.2, 3.2), (7.6, 2.3), (6.4, 2.6)]:
                self.nav(*wp)
            self.stand(1.0)
            res["fin"] = "mission terminee"
        except RuntimeError as e:
            res["fin"] = str(e)
        x, y = float(d.qpos[0]), float(d.qpos[1])
        res["position_finale"] = [round(x, 2), round(y, 2), room_of(x, y)]
        res["duree_s"] = round(self.t, 1)
        res["alertes"] = self.alertes
        res["alertes_resume"] = sorted({(a["classe"], a["niveau"]) for a in self.alertes})
        res["evenements"] = self.events
        res["detecteur_armes"] = "D-FINE-S OI11 (Arlann), SHA-256 verifie" if self.dfine else "absent"
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "poignee", "demo_porte_suspecte"))
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()
    demo = DemoCrochet(a.out, a.graine)
    res = demo.run()
    import imageio
    imageio.mimsave(os.path.join(a.out, "demo.mp4"), demo.frames, fps=12, codec="libx264", quality=7, macro_block_size=8)
    occ = demo.map.occupied().T[::-1]
    seen = demo.map.seen.T[::-1]
    img = np.full(occ.shape + (3,), 235, np.uint8)
    img[seen] = (200, 225, 200)
    img[occ] = (40, 40, 40)
    cv2.imwrite(os.path.join(a.out, "carte.png"), cv2.resize(img, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))
    json.dump(res, open(os.path.join(a.out, "rapport.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=str)
    print(json.dumps({k: res[k] for k in ("fin", "radar", "crochet", "alertes_resume", "duree_s") if k in res},
                     indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

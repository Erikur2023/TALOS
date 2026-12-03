"""Mission complète « sortir par la porte » : le G1 (main droite Dex5-1) part à 2,5–4 m de la porte, tourné au hasard,
cherche la porte, la repère, s'en approche, choisit le geste selon la béquille, ouvre, passe et sort du périmètre.

    python -m talos2.poignee.mission_porte --graine 3 --video results/poignee/mission/m3.mp4

Étapes : recherche (rotation sur place) -> détection béquille -> marche vers le point d'arrêt -> approche fine ->
ouverture (séquence entraînée du mode choisi) -> passage (main en appui, puis corps) -> sortie (pelvis à plus de
SORTIE_M au-delà du plan de la porte). Porte fermée à clé : le robot la repère (porte immobile malgré la poussée),
lâche, recule et le signale. Chute = échec.

HONNÊTETÉ : la détection de la béquille est SIMULÉE à partir de la vérité terrain (béquille dans le champ de la caméra
tête, non masquée, à moins de 5 m), avec un bruit de position (2 cm + 1 % de la distance) et d'orientation de porte (3°).
Il n'existe pas encore de détecteur de poignée entraîné (COCO n'a pas de classe poignée). Annoncé dans la vidéo.
Physique : gravité -9,81, aucune force appliquée, jambes GR00T-WholeBodyControl, contrôle bras v2/v3.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import mujoco
import numpy as np

from .dex5 import SCENE_KW
from .entrainement_dex5 import RobotDex5V3
from .scene import Porte, build
from .sequence import CROISE_Y, STANDOFF_X, STANDOFF_Y, Params, episode

SORTIE_M = 1.6           # périmètre : sortie validée quand le bassin est 1,6 m au-delà du plan de la porte
PORTEE_DET = 5.0
MODES = {  # mode -> fichier de paramètres (le premier qui existe)
    "pousser_droite": ["results/poignee/entrainement_dex5/params_best.json"],
    "pousser_gauche_croise": ["results/poignee/essai_croise/params_best.json",
                              "results/poignee/entrainement_dex5/params_best.json"],
}


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def charger(mode):
    for f in MODES[mode]:
        if os.path.exists(f):
            return Params(**json.load(open(f, encoding="utf-8"))["params"]), f
    raise FileNotFoundError(mode)


def _tete(spec):
    c, s_ = np.cos(np.radians(25)), np.sin(np.radians(25))
    spec.body("pelvis").add_camera(name="tete", pos=[0.08, 0.0, 0.44], xyaxes=[0, -1, 0, s_, 0, c], fovy=75)
    # mur de part et d'autre du bâti (le robot doit trouver l'ouverture), sol marqué du périmètre
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.005, 2.5, 0.002], pos=[0.0, 0.0, 0.002],
                            rgba=[0.9, 0.2, 0.1, 1], contype=0, conaffinity=0)


class Mission:
    def __init__(self, graine, video=None, porte=None):
        rng = np.random.default_rng(graine)
        self.rng = rng
        self.p = porte or Porte.tirer_varie(rng)
        self.p.door_x = 0.5
        self.m, self.info = build(self.p, visuel=True, decor=_tete, **SCENE_KW)
        self.d = mujoco.MjData(self.m)
        self.R = RobotDex5V3(self.m)
        dist = rng.uniform(2.5, 4.0)
        yc = self.p.hinge_y - self.p.width / 2
        self.R.reset(self.m, self.d, xy=(self.p.door_x - dist, yc + rng.uniform(-1.0, 1.0)),
                     yaw=float(rng.uniform(-np.pi, np.pi)))
        self.t, self.k = 0.0, 0
        self.etape = "recherche"
        self.frames = None
        if video:                        # écriture au fil de l'eau (pas d'images gardées en mémoire)
            import imageio
            os.makedirs(os.path.dirname(video) or ".", exist_ok=True)
            self.frames = imageio.get_writer(video, fps=25, codec="libx264", quality=7, macro_block_size=2)
        self.video = video
        self.journal = []
        self.det = None
        if video:
            self.rend = mujoco.Renderer(self.m, 320, 426)
            self.top, self.suivi = mujoco.MjvCamera(), mujoco.MjvCamera()
            self.top.lookat[:] = [self.p.door_x - 1.0, yc, 0.0]
            self.top.distance, self.top.elevation, self.top.azimuth = 7.0, -89, 90
            self.suivi.distance, self.suivi.elevation = 2.4, -22

    # ------------------------------------------------------------------ perception (simulée, voir en-tête)
    def detecter(self):
        m, d = self.m, self.d
        cid = m.camera("tete").id
        p0 = d.cam_xpos[cid]
        Rc = d.cam_xmat[cid].reshape(3, 3)
        g = d.xpos[m.body("handle").id]
        v = g - p0
        dist = float(np.linalg.norm(v))
        pc = v @ Rc
        if pc[2] > -0.05 or dist > PORTEE_DET:
            return None
        f = 0.5 / np.tan(np.radians(75) / 2)
        if abs(pc[0] / -pc[2]) > f * 426 / 320 or abs(pc[1] / -pc[2]) > f:
            return None
        gid = np.zeros(1, np.int32)
        gg = np.ones(6, np.uint8)
        gg[3] = 0
        hit = mujoco.mj_ray(m, d, p0, v / dist, gg, 1, m.body("pelvis").id, gid)
        if 0 <= hit < dist - 0.10:
            b = m.geom_bodyid[gid[0]]
            if m.body(b).name not in ("handle", "door_leaf"):
                return None
        bruit = self.rng.normal(0, 0.02 + 0.01 * dist, 3)
        return dict(pos=g + bruit, normale_deg=float(self.rng.normal(0, 3.0)), dist=dist)

    # ------------------------------------------------------------------ boucle et rendu
    def tick(self, label=None):
        if self.frames is not None and self.k % 2 == 0:
            d, rend = self.d, self.rend
            ims = []
            rend.update_scene(d, self.top); ims.append(rend.render().copy())
            rend.update_scene(d, "tete"); ims.append(rend.render().copy())
            self.suivi.lookat[:] = [d.qpos[0], d.qpos[1], 0.9]
            self.suivi.azimuth = np.degrees(yaw_of(d.qpos[3:7])) + 35
            rend.update_scene(d, self.suivi); ims.append(rend.render().copy())
            img = np.hstack(ims)
            dq = np.degrees(d.qpos[self.info["door_q"]])
            hq = np.degrees(d.qpos[self.info["handle_q"]])
            txt = f"t={self.t:5.1f}s  {label or self.etape}  bequille {hq:3.0f}  porte {dq:3.0f} deg"
            cv2.rectangle(img, (0, 0), (img.shape[1], 24), (20, 20, 20), -1)
            cv2.putText(img, txt, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            sub = (f"porte: {self.p.cote}, beq. {self.p.lever_shape}, frott. {self.p.lever_friction:.2f}"
                   f"{', A CLE' if self.p.a_cle else ''}   detection poignee SIMULEE (verite terrain + bruit)")
            cv2.putText(img, sub, (8, 312), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
            self.frames.append_data(img)
        self.k += 1
        self.t += 0.02

    def pas(self, cmd, label=None):
        self.R.cmd[:] = cmd
        self.R.step(self.m, self.d)
        self.tick(label)
        if self.R.fallen(self.d):
            raise RuntimeError("chute")

    def aller(self, gx, gy, gyaw, tol=0.03, tmax=30.0, fin=False):
        d = self.d
        for _ in range(int(tmax / 0.02)):
            x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), yaw_of(d.qpos[3:7])
            dx, dy = gx - x, gy - y
            dist = np.hypot(dx, dy)
            ex, ey = np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy
            tyaw = gyaw if (fin or dist < 0.4) else np.arctan2(dy, dx)
            eyaw = (tyaw - yaw + np.pi) % (2 * np.pi) - np.pi
            if dist < tol and abs(eyaw) < np.radians(3):
                break
            if fin or dist < 0.4:
                cmd = [np.clip(1.2 * ex, -0.15, 0.15), np.clip(1.2 * ey, -0.12, 0.12), np.clip(1.5 * eyaw, -0.3, 0.3)]
                n = np.hypot(cmd[0], cmd[1])
                if 0 < n < 0.06 and abs(cmd[2]) < 0.06:
                    cmd[0], cmd[1] = cmd[0] * 0.06 / n, cmd[1] * 0.06 / n
            elif abs(eyaw) > 0.5:
                cmd = [0.0, 0.0, np.clip(1.5 * eyaw, -0.6, 0.6)]
            else:
                cmd = [np.clip(0.8 * dist, 0.15, 0.45), 0.0, np.clip(1.5 * eyaw, -0.5, 0.5)]
            self.pas(cmd)
        self.R.cmd[:] = 0

    def run(self):
        p, d, R = self.p, self.d, self.R
        res = dict(porte=dict(cote=p.cote, a_cle=p.a_cle, forme=p.lever_shape, frottement=round(p.lever_friction, 2),
                              ressort_bequille=round(p.handle_k, 2), ferme_porte=round(p.closer_k, 2)))
        try:
            for _ in range(50):
                self.pas([0, 0, 0], "debout")
            # 1. recherche : tourner sur place jusqu'à voir la béquille (au plus 1,5 tour)
            dets = []
            for _ in range(int(14 / 0.02)):
                det = self.detecter() if self.k % 10 == 0 else None
                if det is not None:
                    dets.append(det)
                    if len(dets) >= 3:
                        break
                self.pas([0, 0, 0.45], "recherche de la porte")
            if not dets:
                res["fin"] = "porte non trouvee"
                return res
            pos = np.mean([x["pos"] for x in dets], 0)
            res["detection"] = dict(apres_s=round(self.t, 1), erreur_cm=round(100 * float(np.linalg.norm(
                pos - d.xpos[self.m.body("handle").id])), 1), distance_m=round(dets[-1]["dist"], 2))
            # 2. choix du mode : béquille côté droit de la porte -> main droite ; côté gauche -> main droite croisée
            mode = "pousser_droite" if p.cote == "droite" else "pousser_gauche_croise"
            prm, src = charger(mode)
            res["mode"], res["parametres"] = mode, src
            # 3. point d'arrêt calculé depuis la béquille détectée (pas depuis la vérité terrain)
            sg = 1.0 if p.cote == "droite" else -1.0
            y_grip = pos[1] + sg * (prm.gy + 0.0)
            off = STANDOFF_Y if sg > 0 else -CROISE_Y
            sx, sy = p.door_x - STANDOFF_X + prm.stand_x, y_grip + off + prm.stand_y
            self.etape = "marche vers la porte"
            self.aller(sx - 0.5, sy, 0.0, tol=0.15)
            self.etape = "approche fine"
            self.aller(sx, sy, 0.0, tol=0.025, fin=True, tmax=20)
            res["placement_cm"] = round(100 * float(np.hypot(d.qpos[0] - sx, d.qpos[1] - sy)), 1)
            # 4. ouverture
            r = episode(p, prm, etat=(self.m, self.info, d, R), hook=lambda t, ph: self.tick(f"ouverture : {ph}"),
                        release=False, detecte_cle=True)
            res["ouverture"] = {k: r[k] for k in ("success", "fell", "max_handle_deg", "max_door_deg", "abandon")}
            if r["fell"]:
                raise RuntimeError("chute")
            if r["abandon"]:
                for _ in range(int(2.0 / 0.02)):
                    self.pas([-0.15, 0, 0], "fermee a cle : recul")
                res["fin"] = "porte fermee a cle : abandon signale"
                return res
            # 5. passage : main en appui, doigts ouverts, bras baissé une fois dans l'embrasure
            q_arm = R.arm_tgt[7:].copy()
            down = np.array([0.05, -0.15, 0.0, 1.3, 0, 0, 0])
            mid = p.hinge_y - p.width / 2
            g0 = R.grip
            for i in range(int(25 / 0.02)):
                x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), yaw_of(d.qpos[3:7])
                R.grip = g0 * max(0.0, 1 - i / 50)
                a = np.clip((x - (p.door_x - 0.15)) / 0.5, 0, 1)
                R.set_right_arm(q_arm * (1 - a) + down * a)
                ty = mid
                e = (np.arctan2(ty - y, 0.8) - yaw + np.pi) % (2 * np.pi) - np.pi
                self.pas([0.3, np.clip(1.0 * (ty - y), -0.1, 0.1), np.clip(1.5 * e, -0.4, 0.4)],
                         "passage" if x < p.door_x + 0.3 else "sortie du perimetre")
                if x > p.door_x + SORTIE_M:
                    break
            out = float(d.qpos[0]) > p.door_x + SORTIE_M
            res["fin"] = "sorti du perimetre" if out else "bloque dans le passage"
            res["succes"] = bool(out)
        except RuntimeError as e:
            res["fin"] = str(e)
        finally:
            res["duree_s"] = round(self.t, 1)
            res.setdefault("succes", False)
            if self.frames is not None:
                self.frames.close()
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--a-cle", action="store_true")
    ap.add_argument("--cote", default=None)
    a = ap.parse_args()
    p = Porte.tirer_varie(np.random.default_rng(a.graine))
    p.a_cle = a.a_cle
    if a.cote:
        p.cote = a.cote
    r = Mission(a.graine, a.video, porte=p).run()
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

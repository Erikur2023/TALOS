"""Mission complète « sortir par la porte » : le G1 (main droite Dex5-1) part à 2,5–4 m de la porte, tourné au hasard,
cherche la porte, la repère, s'en approche, choisit le geste selon la béquille, ouvre, passe et sort du périmètre.

    python -m talos2.poignee.mission_porte --graine 3 --video results/poignee/mission/m3.mp4

Étapes : recherche (rotation sur place) -> détection béquille -> marche vers le point d'arrêt -> approche fine ->
ouverture (séquence entraînée du mode choisi) -> passage (main en appui, puis corps) -> sortie (pelvis à plus de
SORTIE_M au-delà du plan de la porte). Porte fermée à clé : le robot la repère (porte immobile malgré la poussée),
lâche, recule et le signale. Chute = échec.

Perception : capteurs du robot seulement (perception_porte.py) : caméra de profondeur de la tête (bruit 0,5 %, filtre
médian) et LiDAR sur la tête. Plan de porte (RANSAC), béquille = relief devant le vantail à hauteur de main, côté et
charnière par les montants. Côté de la béquille, point d'arrêt, repère de prise, angle de porte pendant la poussée
(paume autour de la charnière perçue) et passage viennent de cette détection. La vérité terrain n'est lue que pour
le rapport (erreur de détection, sortie réelle). Pose du robot : estimation d'état (ici l'état du simulateur, comme
l'odométrie jambes + centrale inertielle du G1).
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
from .perception_porte import Perception
from .sequence import (CROISE_Y, R_TOP, STANDOFF_X, STANDOFF_Y, Params, _charniere_percu, _frame_percu, _handle_frame,
                       episode, roty, rotz)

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
        self.perc = Perception(self.m, cam="tete")
        self.n_essais = 0
        self.meilleur_plan = None

    # ------------------------------------------------------------------ perception : capteurs du robot seulement
    def detecter(self):
        """Une mesure caméra profondeur + LiDAR (perception_porte.py) -> détection en repère monde, ou None."""
        det = self.perc.detecter(self.d, self.rng)
        self.n_essais += 1
        if det is None:
            pl = self.perc.plan_monde()
            if pl is not None and (self.meilleur_plan is None or pl[2] > self.meilleur_plan[2]):
                self.meilleur_plan = pl
            return None
        w = Perception.vers_monde(det)
        w["dist"] = float(np.hypot(*det["axe"][:2]))
        return w

    def mesurer(self, n=4, label=None, garder=None):
        """Robot immobile : n mesures (une toutes les 0,1 s), fusion robuste (médiane). `garder` : détection
        précédente, dont on reprend la charnière si le montant côté gonds sort du champ de près."""
        dets = []
        for i in range(n * 5):
            self.pas([0, 0, 0], label or "mesure camera + LiDAR")
            if i % 5 == 4:
                x = self.detecter()
                if x is not None:
                    dets.append(x)
        if not dets:
            return garder
        cote = max(("droite", "gauche"), key=lambda c: sum(x["cote"] == c for x in dets))
        dets = [x for x in dets if x["cote"] == cote]
        nrm = np.median([x["normale"] for x in dets], 0)
        nrm[2] = 0
        nrm /= np.linalg.norm(nrm)
        chs = [x["charniere"] for x in dets if x["charniere"] is not None]
        ch = np.median(chs, 0) if chs else (garder["charniere"] if garder and garder["cote"] == cote else None)
        return dict(axe=np.median([x["axe"] for x in dets], 0), normale=nrm, cote=cote, charniere=ch,
                    avance=float(np.median([x["avance"] for x in dets])), dist=float(np.median([x["dist"] for x in dets])),
                    n=len(dets))

    @staticmethod
    def repere(det):
        """Repère de la porte perçue : f = vers l'ouverture (on pousse), y = le long de la porte."""
        n = det["normale"]
        return -n, np.array([n[1], -n[0], 0.0])

    def arret(self, det, prm):
        """Point d'arrêt du bassin et cap, depuis la béquille perçue (même géométrie que sequence.episode)."""
        f, yv = self.repere(det)
        sg = 1.0 if det["cote"] == "droite" else -1.0
        lat = sg * prm.gy + (STANDOFF_Y if sg > 0 else -CROISE_Y) + prm.stand_y
        face = det["axe"].copy()
        pt = face - f * (STANDOFF_X - prm.stand_x) + yv * lat
        return pt[:2], float(np.arctan2(f[1], f[0]))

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
                   f"{', A CLE' if self.p.a_cle else ''}   detection: camera profondeur + LiDAR (capteurs)")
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

    def elargir(self, det, prm, ang_but=np.radians(65), tmax=6.0):
        """Après le déverrouillage : la main garde la béquille et pousse le vantail le long de l'arc PERÇU (charnière
        perçue) jusqu'à ~65°, le robot avançant doucement. Angle de porte estimé par la paume autour de la charnière."""
        m, d, R = self.m, self.d, self.R
        sg = 1.0 if det["cote"] == "droite" else -1.0
        Rg = R_TOP @ roty(prm.pitch) @ rotz(prm.yaw)
        g = np.array([prm.gx, sg * prm.gy, prm.gz - prm.press_over])
        ch = _charniere_percu(det)
        o0, R0, _ = _frame_percu(det, prm.press, 0.0)
        v0 = (o0 + R0 @ g)[:2] - ch[:2]
        a0 = np.arctan2(v0[1], v0[0])
        ang = 0.0
        for i in range(int(tmax / 0.02)):
            v = d.site_xpos[R.palm][:2] - ch[:2]
            ang = float((sg * (np.arctan2(v[1], v[0]) - a0) + np.pi) % (2 * np.pi) - np.pi)
            if ang > ang_but:
                break
            org, Rh, _ = _frame_percu(det, prm.press, min(ang + 0.30, ang_but + 0.1))
            q, _ = R.ik(m, d, org + Rh @ g, Rh @ Rg, w_rot=prm.w_rot)
            R.set_right_arm(q)
            R.grip = prm.grip
            self.pas([0.10 if i > 10 else 0.0, 0.0, 0.0], "elargir : la main pousse le vantail")
        return float(np.degrees(ang))

    def run(self):
        p, d, R = self.p, self.d, self.R
        res = dict(porte=dict(cote=p.cote, a_cle=p.a_cle, forme=p.lever_shape, frottement=round(p.lever_friction, 2),
                              ressort_bequille=round(p.handle_k, 2), ferme_porte=round(p.closer_k, 2)))
        try:
            for _ in range(50):
                self.pas([0, 0, 0], "debout")
            # 1. recherche : tourner sur place en mesurant (caméra profondeur + LiDAR) toutes les 0,3 s. Rien de vu
            #    après un tour : marcher vers le plus grand plan vu au LiDAR (mur / porte) et recommencer.
            det = None
            for essai in range(3):
                for i in range(int(16 / 0.02)):
                    self.pas([0, 0, 0.40], "recherche : camera + LiDAR")
                    if i % 15 == 14 and self.detecter() is not None:
                        break
                else:
                    pl = self.meilleur_plan
                    if pl is None:
                        break
                    c, nrm, _ = pl
                    nrm = nrm / np.linalg.norm(nrm)
                    but = c + nrm * 1.6
                    self.etape = "rien de net : vers le plan vu au LiDAR"
                    self.aller(but[0], but[1], float(np.arctan2(-nrm[1], -nrm[0])), tol=0.2, tmax=15)
                    self.meilleur_plan = None
                    continue
                det = self.mesurer(4, "porte reperee : mesure")
                if det is not None:
                    break
            if det is None:
                res["fin"] = "porte non trouvee"
                return res
            res["detection"] = dict(apres_s=round(self.t, 1), distance_m=round(det["dist"], 2), cote_vu=det["cote"],
                                    mesures=det["n"])
            # 2. choix du mode sur le côté VU de la béquille
            mode = "pousser_droite" if det["cote"] == "droite" else "pousser_gauche_croise"
            prm, src = charger(mode)
            res["mode"], res["parametres"] = mode, src
            # 3. marche vers un point 0,5 m avant l'arrêt, nouvelle mesure de près, approche fine, dernière mesure
            (sx, sy), syaw = self.arret(det, prm)
            f, _ = self.repere(det)
            self.etape = "marche vers la porte"
            self.aller(sx - 0.5 * f[0], sy - 0.5 * f[1], syaw, tol=0.12)
            det = self.mesurer(4, "de pres : nouvelle mesure", garder=det)
            (sx, sy), syaw = self.arret(det, prm)
            self.etape = "approche fine"
            self.aller(sx, sy, syaw, tol=0.025, fin=True, tmax=20)
            det = self.mesurer(3, "a l'arret : mesure finale", garder=det)
            res["placement_cm"] = round(100 * float(np.hypot(d.qpos[0] - sx, d.qpos[1] - sy)), 1)
            # erreur de perception (évaluation seulement : la vérité n'est lue que pour le rapport)
            org_v, _, _ = _handle_frame(self.m, d, p, handle_angle=0.0)
            org_p = det["axe"] + det["normale"] * det["avance"]
            res["detection"].update(erreur_axe_cm=round(100 * float(np.linalg.norm(org_p - org_v)), 1),
                                    cote_juste=det["cote"] == p.cote, essais_capteurs=self.n_essais)
            # 4. ouverture : commande calculée sur la détection capteurs (percu), jamais sur la vérité terrain
            r = episode(p, prm, etat=(self.m, self.info, d, R), hook=lambda t, ph: self.tick(f"ouverture : {ph}"),
                        release=False, detecte_cle=True, percu=det)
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
            # milieu de l'ouverture et plan de la porte : perçus (axe de béquille, charnière)
            f, yv = self.repere(det)
            ch = _charniere_percu(det)
            mid = 0.5 * (det["axe"][:2] + ch[:2])
            face = det["axe"][:2]
            cap = float(np.arctan2(f[1], f[0]))
            g0 = R.grip
            for i in range(int(25 / 0.02)):
                pos, yaw = d.qpos[:2].copy(), yaw_of(d.qpos[3:7])
                prog = float((pos - face) @ f[:2])                 # avancée au-delà du plan de la porte
                lat = float((mid - pos) @ yv[:2])                  # écart au milieu de l'ouverture
                R.grip = g0 * max(0.0, 1 - i / 50)
                a = np.clip((prog + 0.15) / 0.5, 0, 1)
                R.set_right_arm(q_arm * (1 - a) + down * a)
                e = (cap + np.arctan2(lat, 0.8) - yaw + np.pi) % (2 * np.pi) - np.pi
                self.pas([0.3, np.clip(1.0 * lat, -0.1, 0.1), np.clip(1.5 * e, -0.4, 0.4)],
                         "passage" if prog < 0.3 else "sortie du perimetre")
                if prog > SORTIE_M:
                    break
            out = float(d.qpos[0]) > p.door_x + SORTIE_M     # jugé sur la vraie porte (rapport seulement)
            res["fin"] = "sorti du perimetre" if out else "bloque dans le passage"
            res["succes"] = bool(out)
        except RuntimeError as e:
            res["fin"] = str(e)
        finally:
            res["duree_s"] = round(self.t, 1)
            res.setdefault("succes", False)
            if self.frames is not None:
                self.frames.close()
            self.perc.close()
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

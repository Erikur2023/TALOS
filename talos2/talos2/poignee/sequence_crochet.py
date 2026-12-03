"""Ouverture d'une porte suspecte À TIRER à distance : le G1 pose un crochet sur la béquille avec son outil, recule
à l'abri en laissant filer la corde, puis tire en s'éloignant (corde à la cheville) et lâche dès que la porte a bougé.

Phases (pas de commande à 50 Hz) :
 debout -> approche (crochet 8 cm au-dessus du point de pose) -> descente lente (1,5 cm/s) arrêtée au premier contact
 crochet-béquille -> verrou ouvert (crochet lâché) -> retrait du bras -> demi-tour et marche jusqu'au point de
 traction (bobine libre) -> bobine bloquée, traction en marchant (arrêt + corde relâchée si tension > SEUIL ou
 course > COURSE) -> attente.
Mesures : crochet resté sur la béquille, force de contact maximale crochet-béquille pendant la pose et déplacement de
la béquille pendant la pose (perturbation), béquille / porte maximales, distance du robot à la porte quand elle
bouge, chute.
Repère de la béquille : vérité du simulateur (`_handle_frame`) ou détection capteurs (`percu`, perception_porte).
Physique : gravité -9,81, aucune force appliquée ; jambes GR00T-WBC ; bras PD + IK.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .outil import RobotOutil, SCENE_KW
from .scene import Porte, build
from .sequence import R_TOP, _frame_percu, _handle_frame


@dataclass
class ParamsCrochet:
    gy: float = 0.08           # point de pose le long de la béquille depuis son axe (m)
    stand_x: float = 0.44      # distance bassin -> face de la porte à la pose (m)
    stand_y: float = 0.16      # décalage latéral bassin -> point de pose (m), côté gauche du robot
    pre_h: float = 0.08        # hauteur d'approche au-dessus du point de pose (m)
    v_desc: float = 0.015      # vitesse de descente (m/s)
    dist_traction: float = 2.2  # point de traction : distance devant la porte (m)
    course: float = 1.0        # m de traction au plus
    seuil: float = 180.0       # N : tension qui arrête la traction
    v_traction: float = 0.25   # m/s (marche GR00T, dos à la porte)


def _contact_crochet_bequille(m, d, crochet_b, handle_b):
    f, n = 0.0, 0
    fr = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if {b1, b2} == {crochet_b, handle_b}:
            mujoco.mj_contactForce(m, d, i, fr)
            f += abs(fr[0])
            n += 1
    return f, n


def _yaw(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def episode_crochet(porte: Porte, prm: ParamsCrochet = ParamsCrochet(), seed=0, video=None, cam_w=640, cam_h=480,
                    percu=None, hook=None):
    assert porte.sens == "tirer", "le crochet est pour les portes à tirer (les portes à pousser sont signalées)"
    rng = np.random.default_rng(seed)
    m, info = build(porte, visuel=video is not None, **SCENE_KW)
    d = mujoco.MjData(m)
    R = RobotOutil(m)
    sg = 1.0 if porte.cote == "droite" else -1.0
    hq, dq = info["handle_q"], info["door_q"]
    crochet_b, handle_b = m.body("crochet").id, m.body("handle").id

    def repere(angle=0.0):
        if percu is not None:
            org, Rh, _ = _frame_percu(percu, angle, 0.0)
        else:
            org, Rh, _ = _handle_frame(m, d, porte, handle_angle=angle)
        return org, Rh

    # placement initial devant la porte (fin de la navigation) + bruit 2 cm
    mujoco.mj_forward(m, d)
    org0, Rh0 = repere()
    pt0 = org0 + Rh0 @ np.array([0.0, sg * prm.gy, 0.0])
    xy = (porte.door_x - prm.stand_x + rng.normal(0, 0.02), pt0[1] + prm.stand_y + rng.normal(0, 0.02))
    R.reset(m, d, xy=xy, yaw=float(rng.normal(0, 0.02)))

    res = dict(fell=False, pose_ok=False, crochet_sur_bequille=False, f_pose_max_N=0.0, bequille_pendant_pose_deg=0.0,
               max_handle_deg=0.0, max_door_deg=0.0, deverrouille=False, tension_max_N=0.0,
               robot_porte_quand_elle_bouge_m=None, phase_fin=None, t=0.0)
    frames = []
    rend = cam = None
    if video is not None:
        rend = mujoco.Renderer(m, cam_h, cam_w)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [porte.door_x - 1.0, pt0[1], 0.8]
        cam.distance, cam.azimuth, cam.elevation = 3.6, 25, -22

    t = [0.0]

    def pas(label):
        R.step(m, d)
        t[0] += 0.02
        res["max_handle_deg"] = max(res["max_handle_deg"], float(np.degrees(d.qpos[hq])))
        da = float(np.degrees(d.qpos[dq]))
        res["max_door_deg"] = max(res["max_door_deg"], da)
        if da > 2.0 and res["robot_porte_quand_elle_bouge_m"] is None:
            res["robot_porte_quand_elle_bouge_m"] = round(float(np.hypot(d.qpos[0] - porte.door_x, d.qpos[1] - pt0[1])), 2)
        if res["max_handle_deg"] >= np.degrees(porte.angle_deverrouillage):
            res["deverrouille"] = True
        if hook is not None:
            hook(t[0], label, m, d)
        if rend is not None and int(round(t[0] / 0.02)) % 2 == 0:
            rend.update_scene(d, cam)
            frames.append(rend.render().copy())
        if R.fallen(d):
            res["fell"] = True
            raise StopIteration(label)

    def bras_vers(p_cible, R_cible, duree, label):
        p0 = d.site_xpos[R.palm].copy()
        n = max(1, int(duree / 0.02))
        for k in range(n):
            s = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / n)
            q, err = R.ik(m, d, p0 * (1 - s) + p_cible * s, R_cible, w_rot=0.5)
            R.set_right_arm(q)
            pas(label)
        return err

    try:
        R.cmd[:] = 0
        for _ in range(50):
            pas("debout")
        # --- pose du crochet
        org, Rh = repere()
        point = org + Rh @ np.array([0.0, sg * prm.gy, 0.0])
        R_site = Rh @ R_TOP                              # site = repère béquille @ R_TOP  <=>  crochet = repère béquille
        pre = point + Rh @ np.array([0.0, 0.0, prm.pre_h])
        res["ik_err_approche"] = round(float(bras_vers(pre, R_site, 1.6, "approche")), 3)
        h_avant = float(d.qpos[hq])
        z = prm.pre_h
        while z > -0.03:                                  # descente lente jusqu'au premier contact
            z -= prm.v_desc * 0.02
            q, _ = R.ik(m, d, point + Rh @ np.array([0.0, 0.0, z]), R_site, w_rot=0.5)
            R.set_right_arm(q)
            pas("descente")
            f, n = _contact_crochet_bequille(m, d, crochet_b, handle_b)
            res["f_pose_max_N"] = max(res["f_pose_max_N"], f)
            res["bequille_pendant_pose_deg"] = max(res["bequille_pendant_pose_deg"],
                                                   abs(float(np.degrees(d.qpos[hq] - h_avant))))
            if n > 0:
                break
        res["contact_a_dz_cm"] = round(100 * z, 1)
        R.grip = 0.0                                      # verrou ouvert : crochet lâché
        for _ in range(25):
            pas("lacher")
            f, _ = _contact_crochet_bequille(m, d, crochet_b, handle_b)
            res["f_pose_max_N"] = max(res["f_pose_max_N"], f)
            res["bequille_pendant_pose_deg"] = max(res["bequille_pendant_pose_deg"],
                                                   abs(float(np.degrees(d.qpos[hq] - h_avant))))
        p = d.site_xpos[R.palm].copy()
        bras_vers(p + Rh @ np.array([-0.12, 0.0, 0.10]), R_site, 0.8, "retrait du bras")
        R.set_right_arm(np.array([0.05, -0.15, 0.0, 1.3, 0.0, 0.0, 0.0]))
        for _ in range(25):
            pas("retrait du bras")
        cpos = d.qpos[R.crochet_q:R.crochet_q + 3]
        res["crochet_sur_bequille"] = bool(np.linalg.norm(cpos - point) < 0.05 and cpos[2] > point[2] - 0.06)
        res["pose_ok"] = res["crochet_sur_bequille"]
        if not res["pose_ok"]:
            res["phase_fin"] = "crochet tombe"
            raise StopIteration("crochet")
        # --- recul à l'abri (bobine libre) : demi-tour puis marche jusqu'au point de traction
        R.bobine_libre(m)
        but = np.array([porte.door_x - prm.dist_traction, pt0[1]])
        for _ in range(int(25 / 0.02)):
            x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), _yaw(d.qpos[3:7])
            dxy = but - [x, y]
            dist = float(np.hypot(*dxy))
            cap = np.pi                                   # dos à la porte
            e_cap = (cap - yaw + np.pi) % (2 * np.pi) - np.pi
            if abs(e_cap) > 0.3:
                R.cmd[:] = [0.0, 0.0, np.clip(1.5 * e_cap, -0.6, 0.6)]
            elif dist > 0.08:
                ex, ey = np.cos(yaw) * dxy[0] + np.sin(yaw) * dxy[1], -np.sin(yaw) * dxy[0] + np.cos(yaw) * dxy[1]
                R.cmd[:] = [np.clip(1.0 * ex, -0.3, 0.35), np.clip(1.0 * ey, -0.15, 0.15), np.clip(1.5 * e_cap, -0.4, 0.4)]
            else:
                break
            pas("recul a l'abri")
        R.cmd[:] = 0
        for _ in range(25):
            pas("a l'abri")
        # --- traction
        R.bobine_bloquee(m, d)
        dep = d.qpos[:2].copy()
        lache = False
        for _ in range(int(8 / 0.02)):
            f = R.tension_corde(m, d)
            res["tension_max_N"] = max(res["tension_max_N"], f)
            if not lache and (np.hypot(*(d.qpos[:2] - dep)) > prm.course or f > prm.seuil):
                lache = True
                R.bobine_libre(m)
            R.cmd[:] = [prm.v_traction if not lache else 0.0, 0.0, 0.0]
            pas("traction" if not lache else "attente")
        R.cmd[:] = 0
        for _ in range(50):
            pas("attente")
        res["phase_fin"] = "termine"
    except StopIteration as e:
        if res["phase_fin"] is None:
            res["phase_fin"] = f"arret : {e}"
    res["t"] = round(t[0], 1)
    res["succes"] = bool(res["pose_ok"] and res["deverrouille"] and res["max_door_deg"] >= 15.0 and not res["fell"])
    for k in ("f_pose_max_N", "bequille_pendant_pose_deg", "max_handle_deg", "max_door_deg", "tension_max_N"):
        res[k] = round(float(res[k]), 1)
    if video is not None and frames:
        import imageio
        imageio.mimwrite(video, frames, fps=25, quality=8, macro_block_size=1)
    return res

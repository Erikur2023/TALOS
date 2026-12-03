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

from .outil import RobotOutil, scene_kw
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
    attache: str = "cheville"  # où la corde est attachée sur le robot : cheville, outil (bras), ceinture
    renvoi: bool = False       # poulie de renvoi au sol au pied de la porte (la corde arrive d'en bas sur la béquille)
    renvoi_dx: float = 0.30    # renvoi : distance devant la porte, côté robot (m)
    accroupi: float = 0.74     # consigne de hauteur du bassin pendant la traction (0,74 debout ; 0,55 accroupi)
    forme: str = "n"           # crochet : "n" (posé par-dessus) ou "C" (captif, enfilé horizontalement)
    v_enfile: float = 0.02     # vitesse d'enfilage du crochet en C (m/s)
    rapide: bool = False       # réglage : crochet déjà posé au repos sur la béquille, robot déjà au point de traction
    genou: bool = False        # à l'abri : se met À GENOUX (GR00T coupé), puis tire en se penchant en arrière
    penche_h: float = 0.45     # ouverture des hanches pour se pencher (rad)
    ga_h: float = -1.40        # mise à genoux, étape 1 (pointe des pieds) : hanche, genou, cheville (rad), durée (s)
    ga_k: float = 2.60
    ga_a: float = 0.40
    ga_t: float = 2.5
    gb_h: float = -0.25        # étape 2 (genoux au sol, buste redressé)
    gb_k: float = 1.75
    gb_a: float = 0.45
    gb_t: float = 2.5
    accroupi_g: float = 0.55   # hauteur GR00T avant de couper (m)
    t_penche: float = 2.5      # durée du penché (s)
    dur: bool = False          # traction « en dur » : GR00T coupé, pieds plantés, le robot s'assoit en arrière (poids)
    t_dur: float = 3.0         # durée de la descente en posture de traction (s)
    bras_dos: bool = False     # avec bras_tendu : reste DOS à la porte, bras tendu vers l'arrière, avance (comme un
                               # homme qui tire une charge) ; face à la porte, le robot n'arrive pas à reculer
    bras_tendu: bool = False   # corde au bras : à l'abri, se tourne face à la porte, tend le bras DANS L'AXE de la
                               # corde (la tension passe le long du bras, pas par les couples) et recule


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


def arret_crochet(prm: ParamsCrochet, org, Rh, sg):
    """Point d'arrêt du bassin (x, y) et cap pour poser le crochet, depuis le repère de la béquille (perçu ou vrai)."""
    pt = org + Rh @ np.array([0.0, sg * prm.gy, 0.0])
    f = Rh[:, 0]                                       # normale de la porte, vers l'ouverture (côté porte)
    yv = Rh[:, 1]
    p = pt - f * prm.stand_x + yv * prm.stand_y
    return float(p[0]), float(p[1]), float(np.arctan2(f[1], f[0]))


def episode_crochet(porte: Porte, prm: ParamsCrochet = ParamsCrochet(), seed=0, video=None, cam_w=640, cam_h=480,
                    percu=None, hook=None, etat=None, abri=None):
    """etat = (m, info, d, R) : scène existante, robot déjà au point d'arrêt (démo enchaînée) ; abri = (x, y) du point
    de traction (défaut : dist_traction devant la porte, en face du point de pose)."""
    assert porte.sens == "tirer", "le crochet est pour les portes à tirer (les portes à pousser sont signalées)"
    rng = np.random.default_rng(seed)
    if etat is None:
        m, info = build(porte, visuel=video is not None, **scene_kw(prm.attache, prm.renvoi, prm.forme))
        d = mujoco.MjData(m)
        R = RobotOutil(m)
    else:
        m, info, d, R = etat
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
    if etat is not None:
        pass                       # robot déjà placé par la démo (navigation + approche fine)
    elif prm.rapide:              # départ à l'abri, dos à la porte (la pose est mesurée à part)
        xy = (porte.door_x - prm.dist_traction + rng.normal(0, 0.03), pt0[1] + rng.normal(0, 0.03))
        R.reset(m, d, xy=xy, yaw=float(np.pi + rng.normal(0, 0.03)))
        R.grip = 0.0
        d.eq_active[R.eq_prise] = 0
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rh0.reshape(9))
        cq = R.crochet_q
        d.qpos[cq:cq + 3] = pt0 + Rh0 @ np.array([0.0, 0.0, 0.003])
        d.qpos[cq + 3:cq + 7] = q
        mujoco.mj_forward(m, d)
    else:
        R.reset(m, d, xy=xy, yaw=float(rng.normal(0, 0.02)))
    if prm.renvoi:          # renvoi posé au pied de la porte, devant le point de pose (hypothèse : posé avec le crochet)
        m.body_pos[m.body("renvoi").id] = [porte.door_x - prm.renvoi_dx, pt0[1], 0.04]
        mujoco.mj_forward(m, d)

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
        if prm.rapide:
            cpos = d.qpos[R.crochet_q:R.crochet_q + 3]
            res["pose_ok"] = res["crochet_sur_bequille"] = bool(np.linalg.norm(cpos - pt0) < 0.05)
            if not res["pose_ok"]:
                res["phase_fin"] = "crochet tombe (depart rapide)"
                raise StopIteration("crochet")
            raise _Traction()
        # --- pose du crochet
        org, Rh = repere()
        point = org + Rh @ np.array([0.0, sg * prm.gy, 0.0])
        R_site = Rh @ R_TOP                              # site = repère béquille @ R_TOP  <=>  crochet = repère béquille
        if prm.forme == "C":          # crochet captif : approche côté robot à hauteur de béquille, enfilage horizontal
            dir_pose, avant = np.array([1.0, 0.0, 0.0]), 0.09
        else:                         # crochet en n : approche au-dessus, descente
            dir_pose, avant = np.array([0.0, 0.0, -1.0]), prm.pre_h
        pre = point - Rh @ (dir_pose * avant)
        res["ik_err_approche"] = round(float(bras_vers(pre, R_site, 1.6, "approche")), 3)
        h_avant = float(d.qpos[hq])
        z = avant
        v = prm.v_enfile if prm.forme == "C" else prm.v_desc
        while z > -0.03:                                  # avance lente jusqu'au premier contact
            z -= v * 0.02
            q, _ = R.ik(m, d, point - Rh @ (dir_pose * z), R_site, w_rot=0.5)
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
        # retrait : d'abord loin du crochet (25 cm vers soi, 5 cm plus haut), puis sur le côté, ENSUITE bras baissé
        # (baisser le bras directement balayait le crochet avec l'avant-bras : 15 poses ratées sur 50)
        p = d.site_xpos[R.palm].copy()
        bras_vers(p + Rh @ np.array([-0.25, 0.0, 0.05]), R_site, 1.2, "retrait du bras")
        bras_vers(p + Rh @ np.array([-0.30, -sg * 0.20, -0.10]), R_site, 1.0, "retrait du bras")
        q0 = R.arm_tgt[7:].copy()
        bas = np.array([0.05, -0.15, 0.0, 1.3, 0.0, 0.0, 0.0])
        for k in range(50):
            R.set_right_arm(q0 + (bas - q0) * (k + 1) / 50)
            pas("retrait du bras")
        cpos = d.qpos[R.crochet_q:R.crochet_q + 3]
        res["crochet_sur_bequille"] = bool(np.linalg.norm(cpos - point) < 0.05 and cpos[2] > point[2] - 0.06)
        res["pose_ok"] = res["crochet_sur_bequille"]
        if not res["pose_ok"]:
            res["phase_fin"] = "crochet tombe"
            raise StopIteration("crochet")
        raise _Traction()
    except _Traction:
        pass
    except StopIteration as e:
        if res["phase_fin"] is None:
            res["phase_fin"] = f"arret : {e}"
        return _fin(res, frames, video, t[0])
    try:
        # --- recul à l'abri (bobine libre) : demi-tour puis marche jusqu'au point de traction
        R.bobine_libre(m)
        but = np.array([porte.door_x - prm.dist_traction, pt0[1]]) if abri is None else np.asarray(abri, float)
        if prm.rapide:
            but = d.qpos[:2].copy()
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
        if prm.bras_tendu:            # face à la porte (ou dos), bras tendu vers le point d'où vient la corde
            for _ in range(0 if prm.bras_dos else int(6 / 0.02)):
                yaw = _yaw(d.qpos[3:7])
                e = (0.0 - yaw + np.pi) % (2 * np.pi) - np.pi
                if abs(e) < 0.05:
                    break
                R.cmd[:] = [0.0, 0.0, np.clip(1.5 * e, -0.6, 0.6)]
                pas("demi-tour face a la porte")
            R.cmd[:] = 0
            cible = (m.body_pos[m.body("renvoi").id] if prm.renvoi else d.qpos[R.crochet_q:R.crochet_q + 3]).copy()
            epaule = d.xpos[m.body("right_shoulder_pitch_link").id]
            u = (cible - epaule) / np.linalg.norm(cible - epaule)
            for _ in range(40):
                q, _ = R.ik(m, d, epaule + 0.52 * u, d.site_xmat[R.palm].reshape(3, 3), w_rot=0.0)
                R.set_right_arm(q)
                pas("bras tendu vers la corde")
        # --- traction (accroupi si demandé : centre de gravité plus bas, silhouette plus basse derrière l'abri)
        if prm.accroupi < 0.74:
            R.c = dict(R.c)
            R.c["height_cmd"] = prm.accroupi
            for _ in range(50):
                pas("accroupi")
        R.bobine_bloquee(m, d)
        if prm.genou:                 # à genoux : accroupi (GR00T), genoux au sol (GR00T coupé), penché en arrière
            def bras():
                cible = (m.body_pos[m.body("renvoi").id] if prm.renvoi else d.qpos[R.crochet_q:R.crochet_q + 3])
                epaule = d.xpos[m.body("right_shoulder_pitch_link").id]
                u = (cible - epaule) / np.linalg.norm(cible - epaule)
                qb, _ = R.ik(m, d, epaule + 0.50 * u, d.site_xmat[R.palm].reshape(3, 3), w_rot=0.0)
                R.set_right_arm(qb)
            R.bobine_libre(m)
            R.c = dict(R.c)
            R.c["height_cmd"] = prm.accroupi_g
            for _ in range(75):
                R.cmd[:] = 0
                pas("s'accroupit")
            q15 = d.qpos[R.qadr[:15]].copy()
            R.a_genoux = True
            # 1) pointe des pieds, genoux vers l'avant et vers le sol, buste penché en avant (comme un humain)
            qa = R.posture_genoux(q15, 1.0, hanche=prm.ga_h, genou=prm.ga_k, cheville=prm.ga_a)
            na = max(1, int(prm.ga_t / 0.02))
            for k in range(na):
                R.dur = q15 + (qa - q15) * (k + 1) / na
                pas("se met a genoux")
            # 2) genoux au sol : redresse le buste
            qb = R.posture_genoux(q15, 1.0, hanche=prm.gb_h, genou=prm.gb_k, cheville=prm.gb_a)
            nb = max(1, int(prm.gb_t / 0.02))
            for k in range(nb):
                R.dur = qa + (qb - qa) * (k + 1) / nb
                pas("se met a genoux")
            qg = R.dur.copy()
            for _ in range(50):
                bras()
                pas("a genoux")
            R.bobine_bloquee(m, d)
            n = int(prm.t_penche / 0.02)
            for k in range(n):
                R.dur = R.penche(qg, (k + 1) / n, prm.penche_h)
                bras()
                f = R.tension_corde(m, d)
                res["tension_max_N"] = max(res["tension_max_N"], f)
                if f > prm.seuil:
                    break
                pas("tire a genoux (penche en arriere)")
            for _ in range(25):
                bras()
                pas("tire a genoux (penche en arriere)")
            R.bobine_libre(m)
            qp = R.dur.copy()
            for k in range(50):
                R.dur = qp + (qg - qp) * (k + 1) / 50
                pas("se redresse (a genoux)")
            for _ in range(75):
                pas("attente a genoux")
            raise _Traction()
        if prm.dur:                   # traction en dur : on coupe GR00T, posture « assis en arrière »
            q15 = d.qpos[R.qadr[:15]].copy()
            n = int(prm.t_dur / 0.02)
            for k in range(n):
                R.cmd[:] = 0
                R.dur = R.posture_traction(q15, (k + 1) / n)
                if prm.bras_tendu:
                    cible = (m.body_pos[m.body("renvoi").id] if prm.renvoi else d.qpos[R.crochet_q:R.crochet_q + 3])
                    epaule = d.xpos[m.body("right_shoulder_pitch_link").id]
                    u = (cible - epaule) / np.linalg.norm(cible - epaule)
                    qb, _ = R.ik(m, d, epaule + 0.50 * u, d.site_xmat[R.palm].reshape(3, 3), w_rot=0.0)
                    R.set_right_arm(qb)
                f = R.tension_corde(m, d)
                res["tension_max_N"] = max(res["tension_max_N"], f)
                if f > prm.seuil:
                    break
                pas("traction (en dur)")
            for _ in range(25):
                pas("traction (en dur)")
            R.bobine_libre(m)
            for k in range(n):                     # retour lent debout, puis GR00T réactivé
                R.dur = R.posture_traction(q15, 1.0 - (k + 1) / n)
                pas("retour debout")
            R.dur = None
            for _ in range(50):
                pas("attente")
            raise _Traction()
        dep = d.qpos[:2].copy()
        lache, t_lache = False, None
        for _ in range(int(8 / 0.02)):
            f = R.tension_corde(m, d)
            res["tension_max_N"] = max(res["tension_max_N"], f)
            if not lache and (np.hypot(*(d.qpos[:2] - dep)) > prm.course or f > prm.seuil):
                lache, t_lache = True, t[0]            # corde lâchée, le robot continue de marcher 1 s
                R.bobine_libre(m)
            if prm.bras_tendu:            # bras réaligné EN PERMANENCE sur la corde : la tension passe dans l'axe du bras
                cible = (m.body_pos[m.body("renvoi").id] if prm.renvoi else d.qpos[R.crochet_q:R.crochet_q + 3])
                epaule = d.xpos[m.body("right_shoulder_pitch_link").id]
                u = (cible - epaule) / np.linalg.norm(cible - epaule)
                qb, _ = R.ik(m, d, epaule + 0.50 * u, d.site_xmat[R.palm].reshape(3, 3), w_rot=0.0)
                R.set_right_arm(qb)
            v = -prm.v_traction * 0.8 if (prm.bras_tendu and not prm.bras_dos) else prm.v_traction
            marche = (not lache) or (t[0] - t_lache < 1.0)
            R.cmd[:] = [v * (1.0 if not lache else 0.6) if marche else 0.0, 0.0, 0.0]
            pas("traction" if not lache else "attente")
        R.cmd[:] = 0
        for _ in range(50):
            pas("attente")
        res["phase_fin"] = "termine"
    except _Traction:
        res["phase_fin"] = "termine (traction en dur)"
    except StopIteration as e:
        if res["phase_fin"] is None:
            res["phase_fin"] = f"arret : {e}"
    return _fin(res, frames, video, t[0])


class _Traction(Exception):
    pass


def _fin(res, frames, video, t=0.0):
    res["t"] = round(t, 1)
    res["succes"] = bool(res["pose_ok"] and res["deverrouille"] and res["max_door_deg"] >= 15.0 and not res["fell"])
    for k in ("f_pose_max_N", "bequille_pendant_pose_deg", "max_handle_deg", "max_door_deg", "tension_max_N"):
        res[k] = round(float(res[k]), 1)
    if video is not None and frames:
        import imageio
        imageio.mimwrite(video, frames, fps=25, quality=8, macro_block_size=1)
    return res

"""[VARIANTE ENROULEUR SIMULÉ PHYSIQUEMENT, voir enrouleur_physique.py : corde en segments avec contacts, treuil à force
limitée, boîtiers solides, verrou qui ne se ferme que crochet dans l'outil] Ouverture d'une porte suspecte À TIRER à distance : le G1 pose un crochet sur la béquille avec son outil, recule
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

import dataclasses

import mujoco
import numpy as np

from .enrouleur_physique import RobotPhysique as RobotOutil, scene_kw_physique as scene_kw, BRAS_REPOS, SEG, MOU_RECUL
from .enrouleur_physique import F_TRACTION

V_MARCHE = float(__import__("os").environ.get("ENR_V_MARCHE", 0.25))
SIGNE_LAT = float(__import__("os").environ.get("ENR_SIGNE_LAT", 1.0))
V_LAT = float(__import__("os").environ.get("ENR_V_LAT", 0.25))
K_CAP = float(__import__("os").environ.get("ENR_K_CAP", 1.5))
W_CAP = float(__import__("os").environ.get("ENR_W_CAP", 0.3))
ALIGNER = bool(int(__import__("os").environ.get("ENR_ALIGNER", 0)))
GY_MARGE = float(__import__("os").environ.get("ENR_GY_MARGE", 0.03))   # m, du point de pose au bout de la béquille
FACE = int(__import__("os").environ.get("ENR_FACE", 2))   # 1 : tire en reculant face à la porte ; 2 : recule face
# à la porte jusqu'au point de traction, demi-tour LÀ (corde loin des jambes), puis tire dos à la porte
F_CIBLE = float(__import__("os").environ.get("ENR_F_CIBLE", 80.0))   # N, tension visée en marchant
DECALAGE_RACINE = float(__import__("os").environ.get("ENR_DEC", 0.25))   # m, cheville vers la racine de la béquille

import os as _os
BRAS_PRET = np.array([float(v) for v in _os.environ.get("BRAS_PRET", "0.05,-0.3,0,1.3,0,0,0").split(",")])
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
    hq, dq, lq = info["handle_q"], info["door_q"], info["latch_q"]
    crochet_b, handle_b = m.body("crochet").id, m.body("handle").id

    def repere(angle=0.0):
        if percu is not None:
            org, Rh, _ = _frame_percu(percu, angle, 0.0)
        else:
            org, Rh, _ = _handle_frame(m, d, porte, handle_angle=angle)
        return org, Rh

    # point de pose : au moins GY_MARGE du bout de la béquille (longueur mesurée comme le reste de sa géométrie) ;
    # à 8,4 cm fixes, le crochet était posé presque au bout des béquilles courtes (9-10 cm) et en glissait
    if GY_MARGE > 0:
        prm = dataclasses.replace(prm, gy=float(np.clip(porte.lever_len - GY_MARGE, 0.04, prm.gy)))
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

    res = dict(bequille_abaissee_sans_contact_s=0.0, fell=False, pose_ok=False, crochet_sur_bequille=False, f_pose_max_N=0.0, bequille_pendant_pose_deg=0.0,
               max_handle_deg=0.0, max_door_deg=0.0, deverrouille=False, bequille_au_dela_du_seuil=False, tension_max_N=0.0,
               robot_porte_quand_elle_bouge_m=None, phase_fin=None, t=0.0)
    frames = []
    rend = cam = None
    if video is not None:
        rend = mujoco.Renderer(m, cam_h, cam_w)
        # sol sans reflet : le reflet de la corde « sous » le sol faisait croire qu'elle le traversait
        mf = m.geom_matid[m.geom("floor").id]
        if mf >= 0:
            m.mat_reflectance[mf] = 0.0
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
            res["bequille_au_dela_du_seuil"] = True
        # déverrouillée = PÊNE rentré (position mesurée), ou porte qui bouge. L'angle de la béquille ne suffit pas :
        # pêne pressé contre la gâche par la traction, la liaison béquille-pêne (souple) laisse la béquille dépasser
        # le seuil alors que le pêne reste coincé (40000031 : béquille 23° pour un seuil de 14,6°, pêne 8 mm au lieu
        # de 11,8)
        if -d.qpos[lq] >= porte.latch_prot - 0.003 or da > 2.0:
            res["deverrouille"] = True
        # contrôle anti-triche : la béquille ne doit s'abaisser que si quelque chose la touche (crochet ou corde)
        if d.qpos[hq] > np.radians(2.0) and d.qvel[m.joint("handle_hinge").dofadr[0]] > 0.05:   # elle s'abaisse
            touche = False
            for i in range(d.ncon):
                c = d.contact[i]
                if handle_b in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                    touche = True
                    break
            if not touche:
                res["bequille_abaissee_sans_contact_s"] = round(res.get("bequille_abaissee_sans_contact_s", 0.0) + 0.02, 2)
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
        # bras d'abord levé devant le robot (espace articulaire) : depuis le repos écarté du boîtier, l'IK directe
        # tombait dans un minimum local (9 cm d'erreur, graines 40000010 et 40000020)
        q0 = R.arm_tgt[7:].copy()
        for k in range(40):
            R.set_right_arm(q0 + (BRAS_PRET - q0) * (k + 1) / 40)
            pas("approche")
        err = bras_vers(pre, R_site, 1.6, "approche")
        for _ in range(50):                               # depuis le repos (bras écarté du boîtier) : on laisse
            if err < 0.01:                                # le bras finir de converger avant de descendre
                break
            q, err = R.ik(m, d, pre, R_site, w_rot=0.5)
            R.set_right_arm(q)
            pas("approche")
        res["ik_err_approche"] = round(float(err), 3)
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
        R.mou_libre = MOU_RECUL                           # la corde file librement une fois le crochet posé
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
        for k in range(50):
            R.set_right_arm(q0 + (BRAS_REPOS - q0) * (k + 1) / 50)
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
        R.enrouleur("tendu")
        # abri décalé pour que la cheville DROITE (treuil-bloqueur, dos à la porte) soit dans l'axe du crochet :
        # une traction en biais fait glisser le crochet de côté sur la béquille
        but = np.array([porte.door_x - prm.dist_traction, pt0[1] + (0.12 if FACE == 1 else -0.12)]) if abri is None else np.asarray(abri, float)
        if prm.rapide:
            but = d.qpos[:2].copy()
        demi_tour_fait = bool(prm.rapide) or FACE == 1     # FACE : recule face à la porte, sans demi-tour
        R.enrouleur("libre")       # roue libre pendant le demi-tour : en « tendu », le treuil reprenait le mou pendant
                                   # que le robot tournait sur place et la corde, trop courte, arrachait le crochet
        if FACE == 2 and not prm.rapide:                  # recul face à la porte jusqu'au point de traction
            for _ in range(int(15 / 0.02)):
                x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), _yaw(d.qpos[3:7])
                dxy = but - [x, y]
                if float(np.hypot(*dxy)) < 0.08:
                    break
                e0 = (0.0 - yaw + np.pi) % (2 * np.pi) - np.pi
                ex, ey = np.cos(yaw) * dxy[0] + np.sin(yaw) * dxy[1], -np.sin(yaw) * dxy[0] + np.cos(yaw) * dxy[1]
                R.cmd[:] = [np.clip(1.0 * ex, -0.3, 0.3), np.clip(1.0 * ey, -0.15, 0.15), np.clip(1.5 * e0, -0.4, 0.4)]
                pas("recul face a la porte")
            R.cmd[:] = 0
        for _ in range(int(25 / 0.02)):
            x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), _yaw(d.qpos[3:7])
            dxy = but - [x, y]
            dist = float(np.hypot(*dxy))
            cap = 0.0 if FACE == 1 else np.pi                  # face à la porte (FACE) ou dos à la porte
            e_cap = (cap - yaw + np.pi) % (2 * np.pi) - np.pi
            e_gauche = (cap - yaw) % (2 * np.pi)          # reste à tourner par la gauche
            if not demi_tour_fait and 0.3 < e_gauche < 2 * np.pi - 0.3:
                # demi-tour TOUJOURS par la gauche : la cheville droite (sortie de la corde) passe côté porte. Par la
                # droite (le sens le plus court selon le bruit du cap), la corde passait entre les jambes et
                # s'enfonçait jusqu'à 3,8 cm dans la jambe pendant la traction (12 demi-tours sur 14)
                R.cmd[:] = [0.0, 0.0, np.clip(1.5 * e_gauche, 0.15, 0.6)]
            elif abs(e_cap) > 0.3:
                demi_tour_fait = True
                R.enrouleur("tendu")
                R.cmd[:] = [0.0, 0.0, np.clip(1.5 * e_cap, -0.6, 0.6)]
            elif dist > 0.08:
                demi_tour_fait = True
                R.enrouleur("tendu")
                ex, ey = np.cos(yaw) * dxy[0] + np.sin(yaw) * dxy[1], -np.sin(yaw) * dxy[0] + np.cos(yaw) * dxy[1]
                R.cmd[:] = [np.clip(1.0 * ex, -0.3, 0.35), np.clip(1.0 * ey, -0.15, 0.15), np.clip(1.5 * e_cap, -0.4, 0.4)]
            else:
                break
            pas("recul a l'abri")
        R.cmd[:] = 0
        if R.mode != "tendu":      # recul face à la porte : la bobine reprend le mou avant que le bloqueur se ferme
            R.enrouleur("tendu")   # (sinon le bloqueur se fermait sur 40 cm de mou et la traction partait d'un à-coup)
            for _ in range(int(3.0 / 0.02)):
                pas("reprise du mou")
        for _ in range(25):
            pas("a l'abri")
        if prm.bras_tendu:            # face à la porte, bras tendu vers le point d'où vient la corde
            for _ in range(int(6 / 0.02)):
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
        # --- traction : le treuil-bloqueur de la cheville bloque la corde et le ROBOT tire en marchant (dos à la
        # porte, vers l'avant). Avant : le treuil enroulait la corde, robot immobile (la corde bougeait seule).
        # Plus la corde est tendue, plus il ralentit (il s'arrête à F_TRACTION, où le bloqueur patine)
        R.enrouleur("bloque")
        ouvert_t, x0 = None, d.qpos[:2].copy()
        # guidage latéral : la cheville qui tire reste dans l'axe du crochet, décalée vers la RACINE de la béquille
        # (sinon la traction en biais fait glisser le crochet vers le bout de la béquille, d'où il tombe)
        s_tr, cb_ = R.sortie_site["treuil"], m.body("crochet").id
        y_racine = float(d.xpos[handle_b][1])
        cote_racine = float(np.sign(y_racine - d.xpos[cb_][1])) or 1.0
        for _ in range(int(14 / 0.02)):
            f = R.tension_corde(m, d)
            res["tension_max_N"] = max(res["tension_max_N"], f)
            if ouvert_t is None and np.degrees(d.qpos[dq]) > 25.0:
                ouvert_t = t[0]
            if ouvert_t is not None and t[0] - ouvert_t > 0.6:
                break
            yaw = _yaw(d.qpos[3:7])
            e_cap = ((0.0 if FACE == 1 else np.pi) - yaw + np.pi) % (2 * np.pi) - np.pi
            v = V_MARCHE * float(np.clip((F_CIBLE - f) / 30.0, 0.0, 1.0))     # s'arrête à la tension visée
            ey_w = float(d.xpos[cb_][1]) + cote_racine * DECALAGE_RACINE - float(d.site_xpos[s_tr][1])
            v_lat = float(np.clip(SIGNE_LAT * 1.5 * (np.cos(yaw) * ey_w), -V_LAT, V_LAT))   # y monde -> y robot (cap ~ pi)
            if ALIGNER:          # on n'avance que bien aligné (cap et cheville dans l'axe voulu)
                v *= float(np.clip(1.0 - abs(ey_w) / 0.20, 0.0, 1.0) * np.clip(1.0 - abs(e_cap) / 0.5, 0.0, 1.0))
            R.cmd[:] = [-v if FACE == 1 else v, v_lat, np.clip(K_CAP * e_cap, -W_CAP, W_CAP)]
            pas("traction en marchant")
        R.cmd[:] = 0
        res["marche_traction_m"] = round(float(np.linalg.norm(d.qpos[:2] - x0)), 2)
        for _ in range(25):
            pas("arret")
        # --- récupération : la gaine s'ouvre, l'enrouleur du bassin ramène le crochet (corde physique) jusqu'à
        # son boîtier ; le bras va chercher le crochet ; le verrou ne se ferme que si le crochet est dans l'outil
        cb = m.body("crochet").id
        # porte ouverte : le treuil passe en roue libre et le crochet RESTE sur la béquille. Le « décrochage » par un
        # coup du treuil (version précédente) ne marchait qu'en traversant le cou de la béquille (1,3 cm) : une fois
        # la porte ouverte, la corde tire le crochet vers la racine, jamais vers le bout ; cou rigide -> crochet
        # toujours accroché, et le rembobinage tirait le robot (chute) ou refermait la porte
        res["crochet_laisse_sur_porte"] = ouvert_t is not None
        if ouvert_t is not None:
            R.enrouleur("libre")
            for _ in range(int(4.0 / 0.02)):
                R.cmd[:] = 0
                pas("porte ouverte, corde en roue libre")
            res["porte_finale_deg"] = round(float(np.degrees(d.qpos[dq])), 1)
            res["phase_fin"] = "termine"
            raise StopIteration("porte ouverte")
        R.ouvrir_renvoi(m, d)
        R.enrouleur("rembobinage")
        oe, s_enr = m.site("oeillet").id, R.sortie_site["enrouleur"]
        for _ in range(int(30 / 0.02)):
            R.cmd[:] = 0
            pas("recuperation du crochet")
            if R.coupee or (R.k == 1 and R.L <= R.L_MIN + 1e-6):
                break
        # tout enroulé : il reste le premier segment (8 cm) entre l'œillet et la sortie du boîtier
        res["crochet_a_l_enrouleur"] = bool(not R.coupee and R.k == 1
                                            and np.linalg.norm(d.site_xpos[oe] - d.site_xpos[s_enr]) < SEG + 0.04)
        res["corde_coupee"] = bool(R.coupee)
        res["journal_enrouleur"] = list(R.journal)
        res["crochet_en_main"] = False
        if res["crochet_a_l_enrouleur"]:
            for k in range(int(4.0 / 0.02)):
                R.cmd[:] = 0
                p_c, R_c = R.cible_prise(m, d)
                q, _ = R.ik(m, d, p_c, R_c, w_rot=0.5)
                R.set_right_arm(q)
                pas("reprise du crochet au boitier")
                if R.reprendre_crochet(m, d):
                    res["crochet_en_main"] = True
                    break
            dp, da = R.ecart_prise(m, d)
            res["ecart_prise_cm"], res["ecart_prise_deg"] = round(100 * dp, 1), round(da, 1)
            if res["crochet_en_main"]:
                R.enrouleur("tendu")
            q0 = R.arm_tgt[7:].copy()
            for k in range(50):
                R.cmd[:] = 0
                R.set_right_arm(q0 + (BRAS_REPOS - q0) * (k + 1) / 50)
                pas("crochet repris en main" if res["crochet_en_main"] else "bras au repos")
        res["crochet_en_main"] = bool(res["crochet_en_main"] and d.eq_active[R.eq_prise]
                                      and np.linalg.norm(d.xpos[cb] - d.site_xpos[R.palm]) < 0.03)
        res["crochet_a_l_outil"] = res["crochet_recupere"] = res["crochet_en_main"]
        for _ in range(50):
            R.cmd[:] = 0
            pas("crochet range")
        res["porte_finale_deg"] = round(float(np.degrees(d.qpos[dq])), 1)
        res["phase_fin"] = "termine"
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

"""Séquence « en dur » paramétrée d'ouverture de porte à béquille, et un épisode complet -> métriques.

Phases (cibles cartésiennes du site « palm » de la main droite, exprimées dans le repère de la béquille / de la porte
tels qu'ils seraient estimés par la perception ; ici lus dans la simulation) :
 0. stabilisation debout, bras le long du corps ;
 1. pré-saisie : paume au-dessus de la béquille, paume vers le bas, doigts vers la porte ;
 2. descente sur la béquille (point de prise = paramètre) ;
 3. fermeture des doigts Dex3-1 ;
 4. abaisser : la cible suit l'arc de la béquille jusqu'à l'angle `press` ;
 5. pousser : béquille tenue abaissée, la cible suit l'arc d'ouverture de la porte avec une avance `lead`,
    le robot avance à `vx` (politique GR00T Walk) ;
 6. lâcher : doigts ouverts, bras ramené.
Succès : porte ouverte d'au moins 30° (passage d'environ 0,4 m), sans chute.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict, fields

import mujoco
import numpy as np

from .controle import Robot
from .scene import Porte, build, THICK

OPEN_OK_DEG = 30.0
BLOQUE_S = 1.5        # poussée sans que la porte bouge (< 2°) pendant 1,5 s après déverrouillage tenté : fermée à clé
STANDOFF_X = 0.40     # distance nominale pelvis -> face de la porte (m)
STANDOFF_Y = 0.16     # décalage latéral nominal pelvis -> point de prise (m) (épaule droite devant la béquille)
CROISE_Y = 0.20       # béquille à gauche, main droite croisée : béquille 20 cm à gauche du bassin (test_main.py)

# Paume vers le bas, doigts vers +x (porte), axe index-majeur le long de la béquille (+y)
R_TOP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def rotx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass
class Params:
    """Paramètres de la séquence (ceux que l'entraînement optimise)."""
    stand_x: float = 0.0       # décalage du robot / position nominale (m) (> 0 : plus près de la porte)
    stand_y: float = 0.0       # décalage latéral du robot / position nominale (m)
    gx: float = 0.0            # point de prise dans le repère béquille : vers la porte (m)
    gy: float = 0.06           # le long de la béquille depuis l'axe (m)
    gz: float = 0.0            # au-dessus de l'axe de la béquille (m)
    pitch: float = 0.0         # inclinaison de la main (rad, autour de y)
    yaw: float = 0.0           # lacet de la main (rad)
    pre_h: float = 0.07        # hauteur de la pré-saisie au-dessus du point de prise (m)
    pre_dx: float = -0.03      # recul de la pré-saisie côté robot (m)
    pre_grip: float = 0.5      # doigts pré-courbés en crochet pendant l'approche (0..1)
    t_reach: float = 1.5
    t_desc: float = 0.8
    t_close: float = 0.6
    grip: float = 0.85         # fermeture des doigts (0..1)
    press: float = 0.75        # angle de béquille visé (rad)
    press_over: float = 0.02   # enfoncement de la cible sous la béquille (m), pour appuyer
    t_press: float = 1.2
    lead: float = 0.20         # avance de la cible sur l'angle de porte pendant la poussée (rad)
    vx: float = 0.15           # vitesse de marche pendant la poussée (m/s)
    t_push: float = 4.0
    w_rot: float = 0.35        # poids de l'orientation dans l'IK
    ky: float = 0.0            # pas de côté pendant la poussée : vy = ky x dérive latérale de la cible de main (0 = v1)

    @staticmethod
    def bornes():
        return dict(stand_x=(-0.08, 0.10), stand_y=(-0.12, 0.12), gx=(-0.03, 0.03), gy=(0.02, 0.10),
                    gz=(-0.03, 0.04), pitch=(-0.5, 0.5), yaw=(-0.5, 0.5), pre_h=(0.03, 0.12), pre_dx=(-0.08, 0.02), pre_grip=(0.0, 0.8), t_reach=(0.8, 2.5),
                    t_desc=(0.4, 1.5), t_close=(0.3, 1.0), grip=(0.4, 1.0), press=(0.5, 0.9),
                    press_over=(0.0, 0.05), t_press=(0.5, 2.0), lead=(0.05, 0.5), vx=(0.0, 0.3),
                    t_push=(2.0, 5.0), w_rot=(0.1, 0.6), ky=(0.0, 1.5))

    def vec(self):
        return np.array([getattr(self, f.name) for f in fields(self)])

    @staticmethod
    def from_vec(v):
        b = Params.bornes()
        kw = {}
        for f, x in zip(fields(Params), v):
            lo, hi = b[f.name]
            kw[f.name] = float(np.clip(x, lo, hi))
        return Params(**kw)

    def dict(self):
        return asdict(self)


def _handle_frame(m, d, porte, handle_angle=None):
    """Repère de la béquille (origine sur l'axe, x = normale porte vers l'ouverture, y = le long de la béquille au
    repos, z = haut), à l'angle de porte courant et à l'angle de béquille donné (None : angle courant)."""
    hb = m.body("handle").id
    door = m.body("door_leaf").id
    Rd = d.xmat[door].reshape(3, 3)
    org = d.xpos[hb] + Rd @ np.array([-porte.lever_gap, 0.0, 0.0])   # milieu de la barre en x
    a = d.qpos[m.joint("handle_hinge").qposadr[0]] if handle_angle is None else handle_angle
    sg = 1.0 if porte.cote == "droite" else -1.0
    R = Rd @ rotx(-sg * a)       # béquille abaissée : rotation autour de -x (+x pour une porte en miroir)
    return org, R, Rd


def _charniere_percu(percu):
    """Charnière perçue (montant côté gonds) ; à défaut, largeur de porte typique 0,80 m dans le sens de la barre."""
    if percu.get("charniere") is not None:
        ch = np.array(percu["charniere"], float)
    else:
        n = np.asarray(percu["normale"], float)
        sg = 1.0 if percu["cote"] == "droite" else -1.0
        ch = np.asarray(percu["axe"], float) + sg * 0.80 * np.array([n[1], -n[0], 0.0])
    ch = ch.copy()
    ch[2] = percu["axe"][2]
    return ch


def _frame_percu(percu, handle_angle, ang_porte):
    """Comme _handle_frame, mais construit UNIQUEMENT à partir de la perception (caméra profondeur + LiDAR,
    perception_porte.py) : axe de béquille, normale, charnière estimée, avancée de la barre. L'angle de porte
    `ang_porte` est celui que le robot estime (rotation de sa paume autour de la charnière perçue)."""
    sg = 1.0 if percu["cote"] == "droite" else -1.0
    n = np.asarray(percu["normale"], float)
    x = -n                                   # vers l'ouverture (on pousse)
    y = np.array([-x[1], x[0], 0.0])
    Rd0 = np.column_stack([x, y, [0.0, 0.0, 1.0]])
    Rz = rotz(sg * ang_porte)
    org0 = np.asarray(percu["axe"], float) + n * percu["avance"]
    ch = _charniere_percu(percu)
    org = ch + Rz @ (org0 - ch)
    return org, Rz @ Rd0 @ rotx(-sg * handle_angle), Rz @ Rd0


def episode(porte: Porte, prm: Params, video=None, cam_w=640, cam_h=480, fps=25, seed=0, trace=False, gros_plan=False, robot_cls=None,
            etat=None, hook=None, release=True, scene_kw=None, detecte_cle=False, main="droite", aide=False, pm=None,
            passage=False, percu=None):
    """Joue la séquence sur une porte. Retourne un dict de métriques (et écrit une vidéo si `video`).
    Nouveaux modes (modes.py) : porte à tirer (porte.sens = "tirer"), main="gauche", aide=True (main libre sur le
    vantail), passage=True (franchir la porte après la poussée) ; pm : modes.ParamsModes. Sans eux : séquence
    d'origine, inchangée.
    percu : détection capteurs (perception_porte : Perception.vers_monde + "avance") ; si donnée, béquille,
    charnière et angle de porte utilisés par la commande viennent UNIQUEMENT des capteurs du robot."""
    if getattr(porte, "sens", "pousser") != "pousser" or main != "droite" or aide or passage:
        from .modes import episode_modes
        return episode_modes(porte, prm, pm=pm, main=main, aide=aide, passage=passage, video=video, cam_w=cam_w,
                             cam_h=cam_h, fps=fps, seed=seed, trace=trace, robot_cls=robot_cls, etat=etat, hook=hook,
                             release=release, scene_kw=scene_kw, detecte_cle=detecte_cle)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    if etat is None:
        m, info = build(porte, visuel=video is not None, **(scene_kw or {}))
        d = mujoco.MjData(m)
        R = (robot_cls or Robot)(m)
    else:                        # démo fusionnée : robot déjà devant la porte (m, info, d, R), pas de remise à zéro
        m, info, d, R = etat
    # Position d'arrêt devant la porte, relative à la béquille (fin de la navigation) + bruit de placement 2 cm
    sg = 1.0 if porte.cote == "droite" else -1.0
    if percu is not None:
        sg = 1.0 if percu["cote"] == "droite" else -1.0
    if sg > 0:
        y_grip = porte.hinge_y - porte.width + 0.065 + prm.gy
        off_y = STANDOFF_Y
    else:                        # porte en miroir : béquille au bord gauche, barre vers la droite ; main droite croisée
        y_grip = porte.hinge_y - 0.065 - prm.gy
        off_y = -CROISE_Y
    xy = (porte.door_x - STANDOFF_X + prm.stand_x + rng.normal(0, 0.02),
          y_grip + off_y + prm.stand_y + rng.normal(0, 0.02))
    if etat is None:
        R.reset(m, d, xy=xy, yaw=float(rng.normal(0, 0.02)))
    hq, dq_, lq = info["handle_q"], info["door_q"], info["latch_q"]

    rend = None
    frames = []
    if video is not None:
        rend = mujoco.Renderer(m, cam_h, cam_w)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [porte.door_x - 0.1, porte.hinge_y - porte.width * 0.6, 0.9]
        cam.distance, cam.azimuth, cam.elevation = 2.0, 50, -15
        if gros_plan:
            cam.lookat[:] = [porte.door_x - 0.06, porte.hinge_y - porte.width + 0.12, porte.handle_h]
            cam.distance, cam.azimuth, cam.elevation = 0.55, 300, -25
        opt = mujoco.MjvOption()

    phases = [("stand", 1.0), ("reach", prm.t_reach), ("desc", prm.t_desc), ("close", prm.t_close),
              ("press", prm.t_press), ("push", prm.t_push), ("release", 1.0)]
    if not release:              # démo fusionnée : la main reste sur la porte, le passage gère le lâcher en marchant
        phases = phases[:-1]
    T = sum(p[1] for p in phases)
    n = int(round(T / 0.02))
    bounds = np.cumsum([0] + [p[1] for p in phases])
    Rg = R_TOP @ roty(prm.pitch) @ rotz(prm.yaw)          # orientation de prise dans le repère béquille
    g_local = np.array([prm.gx, sg * prm.gy, prm.gz])
    res = dict(fell=False, max_handle_deg=0.0, max_door_deg=0.0, unlatched=False, max_tilt_deg=0.0,
               ik_err_max=0.0, t_unlatch=None)
    palm_start = None
    q_arm_start = None
    log = []
    paume0 = {}

    def hf(handle_angle):
        if percu is not None:
            return _frame_percu(percu, handle_angle, 0.0)
        return _handle_frame(m, d, porte, handle_angle=handle_angle)

    def ang_porte():
        """Angle de porte vu par le robot : rotation de sa paume (cinématique) autour de la charnière perçue."""
        if percu is None:
            return float(d.qpos[dq_])
        ch = _charniere_percu(percu)
        v = d.site_xpos[R.palm][:2] - ch[:2]
        if "p" not in paume0:
            paume0["p"] = float(np.arctan2(v[1], v[0]))
        a_ = sg * (float(np.arctan2(v[1], v[0])) - paume0["p"])
        return float((a_ + np.pi) % (2 * np.pi) - np.pi)
    for k in range(n):
        t = k * 0.02
        ph = int(np.searchsorted(bounds, t, side="right") - 1)
        ph = min(ph, len(phases) - 1)
        name = phases[ph][0]
        a = (t - bounds[ph]) / phases[ph][1]
        s = 0.5 - 0.5 * np.cos(np.pi * min(max(a, 0.0), 1.0))   # rampe douce
        R.cmd[:] = 0.0
        target = None
        if name == "stand":
            R.grip = 0.0
        elif name in ("reach", "desc", "close", "press"):
            org, Rh, _ = hf(0.0)
            p_grip = org + Rh @ g_local
            if name == "reach":
                R.grip = prm.pre_grip * s
                if palm_start is None:
                    palm_start = d.site_xpos[R.palm].copy()
                    q_arm_start = d.qpos[R.arm_r_q].copy()
                p_pre = p_grip + np.array([prm.pre_dx, 0.0, prm.pre_h])
                # trajectoire : d'abord avancer sous / devant, puis monter au-dessus
                target = (palm_start * (1 - s) + p_pre * s, Rh @ Rg)
            elif name == "desc":
                R.grip = prm.pre_grip
                p_pre = p_grip + np.array([prm.pre_dx, 0.0, prm.pre_h])
                target = (p_pre * (1 - s) + p_grip * s, Rh @ Rg)
            elif name == "close":
                R.grip = prm.pre_grip + (prm.grip - prm.pre_grip) * s
                target = (p_grip, Rh @ Rg)
            else:   # press : la cible tourne avec la béquille
                R.grip = prm.grip
                org, Rh2, _ = hf(prm.press * s)
                target = (org + Rh2 @ (g_local - np.array([0, 0, prm.press_over * s])), Rh2 @ Rg)
        elif name == "push" and res.get("abandon"):
            R.grip = 0.0                 # porte jugée fermée à clé : on lâche, on reste sur place
            R.cmd[:] = 0.0
            R.set_right_arm(R.arm_tgt[7:] * 0.97 + 0.03 * np.array([0.05, -0.15, 0.0, 1.3, 0, 0, 0]))
        elif name == "push":
            R.grip = prm.grip
            ang_vu = ang_porte()
            if detecte_cle and a * phases[ph][1] > BLOQUE_S and np.degrees(ang_vu) < 2.0:
                res["abandon"] = "fermee a cle"   # mesuré par le robot : angle de porte (le robot sent la porte bouger)
            R.cmd[0] = prm.vx * min(1.0, a * 3)
            # repère porte à angle (courant + avance), béquille tenue à `press`
            ang = ang_vu + prm.lead * min(1.0, a * 4)
            if percu is not None:
                org, Rh2, _ = _frame_percu(percu, prm.press, ang)
                target = (org + Rh2 @ (g_local - np.array([0, 0, prm.press_over])), Rh2 @ Rg)
            else:
                door = m.body("door_leaf").id
                hinge = d.xpos[door]
                Rz = rotz(sg * (ang - d.qpos[dq_]))
                org, Rh2, _ = _handle_frame(m, d, porte, handle_angle=prm.press)
                p = hinge + Rz @ (org + Rh2 @ (g_local - np.array([0, 0, prm.press_over])) - hinge)
                target = (p, Rz @ Rh2 @ Rg)
            if prm.ky > 0.0:
                # la béquille part vers les gonds quand la porte s'ouvre : le robot suit par un pas de côté
                Rp = d.xmat[m.body("pelvis").id].reshape(3, 3)
                ylat = float(Rp[:2, 1] @ (target[0][:2] - d.qpos[:2]))
                if "y0" not in paume0:
                    paume0["y0"] = ylat
                R.cmd[1] = float(np.clip(prm.ky * (ylat - paume0["y0"]), -0.2, 0.2))
        else:   # release
            R.grip = prm.grip * (1 - s)
            if a > 0.4:
                R.set_right_arm(R.arm_tgt[7:] * 0.97 + 0.03 * np.array([0.05, -0.15, 0.0, 1.3, 0, 0, 0]))
        if target is not None:
            q, err = R.ik(m, d, target[0], target[1], w_rot=prm.w_rot)
            R.set_right_arm(q)
            if name in ("press", "push"):
                res["ik_err_max"] = max(res["ik_err_max"], err)
        R.step(m, d)
        if hook is not None:
            hook(t, name)
        ha = float(np.degrees(d.qpos[hq]))
        da = float(np.degrees(d.qpos[dq_]))
        res["max_handle_deg"] = max(res["max_handle_deg"], ha)
        res["max_door_deg"] = max(res["max_door_deg"], da)
        if da > 2.0 and not res["unlatched"]:
            res["unlatched"] = True
            res["t_unlatch"] = round(t, 2)
        res["max_tilt_deg"] = max(res["max_tilt_deg"], R.tilt_deg(d))
        if trace and k % 5 == 0:
            log.append((round(t, 2), name, round(ha, 1), round(da, 1), round(1000 * d.qpos[lq], 1),
                        np.round(d.site_xpos[R.palm] - (target[0] if target is not None else 0), 3).tolist()))
        if R.fallen(d):
            res["fell"] = True
            break
        if rend is not None and k % max(1, int(round(50 / fps))) == 0:
            rend.update_scene(d, cam, opt)
            frames.append(rend.render().copy())
    res["final_door_deg"] = round(float(np.degrees(d.qpos[dq_])), 1)
    res["success"] = bool(not res["fell"] and res["max_door_deg"] >= OPEN_OK_DEG)
    res["abandon"] = res.get("abandon")
    res["max_handle_deg"] = round(res["max_handle_deg"], 1)
    res["max_door_deg"] = round(res["max_door_deg"], 1)
    res["max_tilt_deg"] = round(res["max_tilt_deg"], 1)
    res["ik_err_max"] = round(res["ik_err_max"], 3)
    res["handle_unlock_deg"] = round(float(np.degrees(porte.angle_deverrouillage)), 1)
    res["sim_s"] = round(n * 0.02, 1)
    res["wall_s"] = round(time.time() - t0, 1)
    if trace:
        res["trace"] = log
    if isinstance(video, list):
        video.extend(frames)
    elif video is not None and frames:
        import imageio
        imageio.mimwrite(video, frames, fps=fps, quality=8, macro_block_size=1)
    return res


def score(res):
    """Récompense pour l'optimisation : ouverture de porte, béquille, pénalité de chute."""
    if res["fell"]:
        return -50.0 + 0.2 * res["max_handle_deg"]
    return min(res["max_door_deg"], 60.0) + 0.3 * min(res["max_handle_deg"], 45.0) + (20.0 if res["success"] else 0.0) \
        - 0.2 * max(0.0, res["max_tilt_deg"] - 15.0)

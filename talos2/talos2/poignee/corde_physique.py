"""Corde PHYSIQUE pour la traction à distance au crochet : remplace le tendon (trait droit sans matière, qui traversait
le robot et le sol) par une vraie corde de longueur fixe faite de segments rigides articulés.

Modèle : N segments capsule (8 cm, rayon 4 mm, 4 g chacun, soit 50 g/m : cordelette de démineur), chacun corps
libre, reliés bout à bout par des liaisons ponctuelles (equality « connect ») ; le premier à l'œillet du crochet, le
dernier à la cheville gauche du robot. Les segments ont des contacts avec le sol, la porte et le corps du robot :
la corde traîne au sol, ne traverse rien, et se tend d'elle-même quand le robot s'éloigne à plus que sa longueur.
« Bobine bloquée » n'a donc plus rien à faire (la longueur est fixe) ; « bobine libre » APRÈS la traction = la corde
est lâchée (liaison à la cheville désactivée). La tension est la force de la liaison à la cheville.
Hypothèses : longueur choisie pour se tendre au point de traction (`LONGUEUR`), masse et rayon de la corde.

    python -m talos2.poignee.corde_physique --graine 40000000 --out results/poignee/corde_physique
"""
from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

from . import outil as O
from . import sequence_crochet as SC

SEG = 0.08            # longueur d'un segment (m)
RAYON = 0.004
MASSE = 0.004         # 4 g / 8 cm = 50 g/m : cordelette de démineur (une chaîne trop lourde arrachait le crochet)
LONGUEUR = 1.85       # m : tendue au point de traction (dist_traction ~1,5 m, béquille ~0,95 m au-dessus de la cheville)
N = int(round(LONGUEUR / SEG))


def _connect(s, b1, b2, anchor, name):
    eq = s.add_equality(name=name, type=mujoco.mjtEq.mjEQ_CONNECT, name1=b1, name2=b2,
                        objtype=mujoco.mjtObj.mjOBJ_BODY)
    data = np.zeros(mujoco.mjNEQDATA)          # 11 (MuJoCo 3) ou 12 (MuJoCo 4)
    data[0:3] = anchor
    eq.data = list(data)
    eq.solref = [-100000.0, -300.0]          # raideur ABSOLUE (N/m) : sinon la corde légère s'étirait comme un élastique
    return eq


def robot_spec_corde(attache="cheville", renvoi=False, forme="n"):
    s = O.robot_spec(attache, renvoi, forme)
    t = s.tendon("corde")                    # le tendon reste pour la mesure de longueur, sans limite ni dessin
    t.range = [0.0, 1000.0]
    t.rgba = [0, 0, 0, 0]
    oeil = s.site("oeillet").pos
    corps, pos = O.ATTACHES[attache]
    jaune = [0.85, 0.62, 0.12, 1]
    for i in range(N):
        b = s.worldbody.add_body(name=f"corde_{i}", pos=[0.3 + i * SEG, 2.0, 0.02])
        b.add_freejoint(name=f"corde_{i}_libre")
        b.add_geom(name=f"corde_{i}_g", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-SEG / 2, 0, 0, SEG / 2, 0, 0],
                   size=[RAYON, 0, 0], mass=MASSE, rgba=jaune, friction=[0.8, 0.005, 0.0001], condim=3)
        if i:
            _connect(s, f"corde_{i - 1}", f"corde_{i}", [SEG / 2, 0, 0], f"corde_eq_{i}")
            s.add_exclude(bodyname1=f"corde_{i - 1}", bodyname2=f"corde_{i}")
    _connect(s, "crochet", "corde_0", list(oeil), "corde_eq_crochet")
    e = _connect(s, corps, f"corde_{N - 1}", list(np.asarray(pos)), "corde_eq_cheville")
    e.solref = [-float(os.environ.get("CORDE_K_CHEVILLE", "100000")), -400.0]      # sangle amortisseuse à la cheville : évite l'à-coup qui faisait tomber le robot
    s.add_exclude(bodyname1="crochet", bodyname2="corde_0")
    s.add_exclude(bodyname1=corps, bodyname2=f"corde_{N - 1}")
    return s


def _poser_corde(m, d, a, b):
    """Pose initiale : de l'œillet a, descente au sol, boucle couchée au sol sur le côté, remontée à la cheville b."""
    sol = 0.012
    a, b = np.asarray(a, float), np.asarray(b, float)
    pa, pb = np.array([a[0], a[1] + 0.25, sol]), np.array([b[0], b[1] + 0.25, sol])
    reste = LONGUEUR - (np.linalg.norm(pa - a) + np.linalg.norm(pb - b))
    base = np.linalg.norm(pb - pa)
    ext = max(0.0, (reste - base) / 2)                       # boucle : on s'écarte de ext puis on revient
    pc, pd = pa + [0, ext, 0], pb + [0, ext, 0]
    pts = np.array([a, pa, pc, pd, pb, b])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    for i in range(N):
        s0, s1 = i * SEG * L[-1] / LONGUEUR, (i + 1) * SEG * L[-1] / LONGUEUR
        p0 = np.array([np.interp(s0, L, pts[:, k]) for k in range(3)])
        p1 = np.array([np.interp(s1, L, pts[:, k]) for k in range(3)])
        u = p1 - p0
        u = u / (np.linalg.norm(u) + 1e-9)
        q = np.zeros(4)
        mujoco.mju_quatZ2Vec(q, u)                            # z -> u, puis z -> x du segment
        qx = np.zeros(4)
        mujoco.mju_mulQuat(qx, q, np.array([np.cos(-np.pi / 4), 0, np.sin(-np.pi / 4), 0]))
        j = m.joint(f"corde_{i}_libre")
        d.qpos[j.qposadr[0]:j.qposadr[0] + 3] = (p0 + p1) / 2
        d.qpos[j.qposadr[0] + 3:j.qposadr[0] + 7] = qx
        d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
    mujoco.mj_forward(m, d)


class RobotCorde(O.RobotOutil):
    def __init__(self, m):
        super().__init__(m)
        self.eq_cheville = m.equality("corde_eq_cheville").id
        for i in range(N):                                     # amortissement et inertie ajoutée : chaîne stable
            a = m.joint(f"corde_{i}_libre").dofadr[0]
            m.dof_damping[a:a + 6] = 0.002
            m.dof_armature[a:a + 6] = 0.001
        self.tire = False
        # points d'attache côté corps 2 (le compilateur les déduit de la pose de départ du modèle : on les impose)
        for i in range(1, N):
            m.eq_data[m.equality(f"corde_eq_{i}").id, 3:6] = [-SEG / 2, 0, 0]
        m.eq_data[m.equality("corde_eq_crochet").id, 3:6] = [-SEG / 2, 0, 0]
        m.eq_data[self.eq_cheville, 3:6] = [SEG / 2, 0, 0]

    def reset(self, m, d, xy=(0.0, 0.0), yaw=0.0):
        super().reset(m, d, xy, yaw)
        self.tire = False
        d.eq_active[self.eq_cheville] = 1
        corps, pos = O.ATTACHES["cheville"]
        a = d.site_xpos[m.site("oeillet").id].copy()
        b = d.xpos[m.body(corps).id] + d.xmat[m.body(corps).id].reshape(3, 3) @ np.asarray(pos)
        _poser_corde(m, d, a, b)

    def bobine_libre(self, m):
        if self.tire:                                          # après la traction : la corde est lâchée
            self._lacher = True

    def bobine_bloquee(self, m, d, mou=0.005):
        self.tire = True                                       # longueur fixe : rien à bloquer

    def step(self, m, d):
        if getattr(self, "_lacher", False):
            d.eq_active[self.eq_cheville] = 0
            self._lacher = False
        super().step(m, d)

    def tension_corde(self, m, d):
        f = 0.0
        for i in range(d.nefc):
            if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[i] == self.eq_cheville:
                f += d.efc_force[i] ** 2
        return float(np.sqrt(f))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=40_000_000)
    ap.add_argument("--params", default=None, help="params_best.json (défaut : réglage c1.4 / s180)")
    ap.add_argument("--out", default=os.path.join("results", "poignee", "corde_physique"))
    ap.add_argument("--course", type=float, default=None)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args(argv)
    prm = dict(gy=0.08394668649280733, stand_x=0.44, stand_y=0.16, pre_h=0.08, v_desc=0.015,
               dist_traction=1.5098331661278452, course=1.4, seuil=180.0, v_traction=0.25631975955689884)
    if a.params:
        prm = json.load(open(a.params, encoding="utf-8"))["params"]
    prm["rapide"] = False
    if a.course:
        prm["course"] = a.course
    SC.scene_kw = lambda attache="cheville", renvoi=False, forme="n": dict(
        robot_spec=lambda: robot_spec_corde(attache, renvoi, forme), palm_pos=O.PALM_POS)
    SC.RobotOutil = RobotCorde
    p = SC.Porte.tirer_varie(np.random.default_rng(a.graine))
    p.sens, p.cote, p.a_cle, p.closer_k = "tirer", "droite", False, 0.0
    os.makedirs(a.out, exist_ok=True)
    known = set(SC.ParamsCrochet.__dataclass_fields__)
    r = SC.episode_crochet(p, SC.ParamsCrochet(**{k: v for k, v in prm.items() if k in known}), seed=a.graine,
                           video=None if a.no_video else os.path.join(a.out, f"corde_{a.graine}.mp4"), cam_w=960, cam_h=540)
    r = {k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in r.items()}
    json.dump(r, open(os.path.join(a.out, f"corde_{a.graine}.json"), "w", encoding="utf-8"), ensure_ascii=False,
              indent=1, default=str)
    print(json.dumps(r, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

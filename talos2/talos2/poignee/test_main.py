"""Test sans entraînement : quelle main pour une béquille placée sur le bord GAUCHE de la porte (barre vers la droite) ?

A : main droite, bras croisé devant le buste.   B : main gauche, du même côté que la béquille.
Référence : main droite sur une béquille à droite (cas actuel, qui marche en simulation).

Robot figé debout (bassin fixe, pose GR00T par défaut), porte à 0,40 m. Pour chaque cas, on balaie le décalage latéral
de la béquille par rapport au bassin, du côté où elle est (0,05..0,40 m : le robot reste devant la porte) et le lacet de la main (-60..+60°) et on garde la meilleure configuration. Sur la trajectoire
d'appui (béquille 0 -> 35°) on mesure :
- atteinte : erreur de position de la cinématique inverse (moindres carrés amortis, mêmes butées -10° que la v2) ;
- marge minimale aux butées du bras (°) ;
- force verticale vers le bas disponible au point de prise (N) : max F tel que |J^T F + biais| <= couples constructeur ;
- force de poussée horizontale vers la porte disponible (N), même calcul.
Main droite : Dex5-1 (dex5.py). Main gauche : même point de prise en miroir (la Dex5 gauche a la même géométrie).
    python -m talos2.poignee.test_main
"""
import json
import os

import mujoco
import numpy as np

from .controle import JOINTS29, ARM_TAU
from .dex5 import RobotDex5 as Robot
from .dex5 import PALM_POS, SCENE_KW
from .scene import Porte, build
from .sequence import R_TOP, rotx, rotz

DOOR_X = 0.40
H = 1.00
MARGE = np.radians(10)


def chaine(m, cote):
    names = JOINTS29[15:22] if cote == "gauche" else JOINTS29[22:29]
    j = [m.joint(n) for n in names]
    return (np.array([x.qposadr[0] for x in j]), np.array([x.dofadr[0] for x in j]),
            np.array([m.jnt_range[x.id] for x in j]), names)


def ik(m, d, qa, da, rng, site, pos, rot, iters=60):
    dk = mujoco.MjData(m)
    dk.qpos[:] = d.qpos
    lo, hi = rng[:, 0] + MARGE, rng[:, 1] - MARGE
    q = np.clip(d.qpos[qa].copy(), lo, hi)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    qt, qc, qe = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(qt, rot.reshape(9))
    for _ in range(iters):
        dk.qpos[qa] = q
        mujoco.mj_kinematics(m, dk)
        mujoco.mj_comPos(m, dk)
        ep = pos - dk.site_xpos[site]
        mujoco.mju_mat2Quat(qc, dk.site_xmat[site])
        mujoco.mju_negQuat(qe, qc)
        mujoco.mju_mulQuat(qe, qt, qe)
        er = np.zeros(3)
        mujoco.mju_quat2Vel(er, qe, 1.0)
        mujoco.mj_jacSite(m, dk, jp, jr, site)
        J = np.vstack([jp[:, da], 0.3 * jr[:, da]])
        e = np.concatenate([ep, 0.3 * er])
        q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 0.02 * np.eye(6), e), -0.2, 0.2), lo, hi)
    dk.qpos[qa] = q
    mujoco.mj_forward(m, dk)
    mujoco.mj_jacSite(m, dk, jp, jr, site)
    return q, float(np.linalg.norm(pos - dk.site_xpos[site])), jp[:, da].copy(), dk.qfrc_bias[da].copy()


def force_max(Jp, bias, tau, u):
    """Plus grande force F (N) le long de u telle que |J^T (F u) + biais| <= tau, articulation par articulation."""
    a = Jp.T @ u
    lim = []
    for ai, bi, ti in zip(a, bias, tau):
        if abs(ai) < 1e-6:
            continue
        lim.append(max(0.0, (ti - bi) / ai) if ai > 0 else max(0.0, (-ti - bi) / ai))
    return float(min(lim)) if lim else 0.0


def cas(m, d, cote, poignee):
    """cote : main utilisée ; poignee : bord de la porte où est la béquille."""
    qa, da, rng, names = chaine(m, cote)
    site = m.site("palm" if cote == "droite" else "palm_g").id
    tau = ARM_TAU[:7]
    sgn = 1.0 if poignee == "droite" else -1.0     # béquille droite : barre vers +y (gauche du robot)
    best = None
    # le robot reste devant la porte : la béquille est du côté de son bord (0,05 à 0,40 m sur le côté du bassin)
    cote_poignee = -1.0 if poignee == "droite" else 1.0
    for h in np.arange(0.05, 0.41, 0.05):
        y_robot = -cote_poignee * h
        for yaw in np.radians(np.arange(-60, 61, 15)):  # noqa
            res = []
            ok = True
            for a in np.radians([0, 12, 24, 35]):
                axis = np.array([DOOR_X - 0.06, -y_robot, H])
                Rh = rotx(-sgn * a)
                grip = axis + Rh @ np.array([0.0, sgn * 0.07, 0.0])
                Rbase = R_TOP if cote == "droite" else rotx(np.pi) @ R_TOP   # paume vers le bas (main gauche en miroir)
                rot = Rh @ Rbase @ rotz(yaw)
                q, err, Jp, bias = ik(m, d, qa, da, rng, site, grip, rot)
                marge = float(np.degrees(np.min(np.minimum(q - rng[:, 0], rng[:, 1] - q))))
                fdown = force_max(Jp, bias, tau, np.array([0, 0, -1.0]))
                fpush = force_max(Jp, bias, tau, np.array([1.0, 0, 0]))
                res.append((err, marge, fdown, fpush))
                if err > 0.02:
                    ok = False
            r = np.array(res)
            score = (ok, r[:, 2].min() + 0.5 * r[:, 3].min() + 2 * r[:, 1].min())
            if best is None or score > best[0]:
                best = (score, dict(main=cote, poignee=poignee, decalage_lateral_poignee_m=round(float(h), 2),
                                    lacet_main_deg=round(float(np.degrees(yaw))), atteinte=bool(ok),
                                    erreur_max_cm=round(100 * r[:, 0].max(), 1), marge_butee_min_deg=round(r[:, 1].min(), 1),
                                    force_bas_min_N=round(r[:, 2].min(), 1), poussee_min_N=round(r[:, 3].min(), 1)))
    return best[1]


def main():
    def ajout(spec):
        p = list(PALM_POS)
        p[1] = -p[1]
        spec.body("left_wrist_yaw_link").add_site(name="palm_g", pos=p, size=[0.008, 0, 0])
    m, _ = build(Porte(door_x=5.0), decor=ajout, **SCENE_KW)      # porte loin : on teste le bras seul
    d = mujoco.MjData(m)
    R = Robot(m)
    R.reset(m, d)
    d.qpos[2] = 0.79
    mujoco.mj_forward(m, d)
    out = [cas(m, d, "droite", "droite"), cas(m, d, "droite", "gauche"), cas(m, d, "gauche", "gauche")]
    lab = ["référence : main droite, béquille à droite", "A : main droite croisée, béquille à gauche",
           "B : main gauche, béquille à gauche"]
    for l, o in zip(lab, out):
        o["cas"] = l
        print(json.dumps(o, ensure_ascii=False))
    os.makedirs(os.path.join("results", "poignee"), exist_ok=True)
    json.dump(out, open(os.path.join("results", "poignee", "test_main.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)


if __name__ == "__main__":
    main()

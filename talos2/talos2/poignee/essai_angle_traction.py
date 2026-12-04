"""Contrôle : la béquille ne s'abaisse-t-elle que si on tire le crochet VERS LE BAS ?

Crochet posé sur la béquille (point de pose de la démo), robot retiré de la scène ; force appliquée à l'œillet, vers
le robot, à 0, 35 ou 60 deg sous l'horizontale, rampe 0 -> 60 N en 2 s (porte sans ferme-porte). Dans l'épisode, la
corde part de la cheville (7 cm du sol) vers une béquille à ~1 m de haut et ~1,45 m : ~33 deg sous l'horizontale.

    python -m talos2.poignee.essai_angle_traction --out results/poignee/enrouleur_physique/angle_traction.json
"""
import argparse
import json
import os
from multiprocessing import Pool

import mujoco
import numpy as np

from . import outil as O
from .enrouleur_physique import PRM
from .scene import Porte, build
from .sequence import _handle_frame

def essai(args):
    g, angle_deg, Fmax = args
    p = Porte.tirer_varie(np.random.default_rng(g)); p.sens, p.cote, p.a_cle, p.closer_k = "tirer", "droite", False, 0.0
    m, info = build(p, visuel=False, **O.scene_kw("cheville", False, "n"))
    d = mujoco.MjData(m)
    m.eq_active0[m.equality("prise_crochet").id] = 0
    mujoco.mj_resetData(m, d)
    d.qpos[2] = -3.0
    mujoco.mj_forward(m, d)
    org, Rh, _ = _handle_frame(m, d, p, handle_angle=0.0)
    pt = org + Rh @ np.array([0.0, PRM["gy"], 0.003])
    cq = m.joint("crochet_libre").qposadr[0]; cdof = m.joint("crochet_libre").dofadr[0]
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Rh.reshape(9))
    d.qpos[cq:cq+3] = pt; d.qpos[cq+3:cq+7] = q
    robot_dofs = [i for i in range(m.nv) if m.jnt_bodyid[m.dof_jntid[i]] not in info["door_bodies"] and i not in range(cdof, cdof+6)]
    cb = m.body("crochet").id; oe = m.site("oeillet").id
    hq, dq = info["handle_q"], info["door_q"]
    u = np.array([-np.cos(np.radians(angle_deg)), 0.0, -np.sin(np.radians(angle_deg))])   # vers le robot (-x), vers le bas
    T = 3.0; hmax = dmax = 0.0; tombe = False
    for k in range(int(T / m.opt.timestep)):
        t = k * m.opt.timestep
        d.qpos[:7] = [0, 0, -3.0, 1, 0, 0, 0]; d.qvel[robot_dofs] = 0
        F = 0.0 if t < 0.5 else Fmax * min(1.0, (t - 0.5) / 2.0)        # rampe 0 -> Fmax en 2 s
        d.qfrc_applied[:] = 0
        mujoco.mj_applyFT(m, d, F * u, np.zeros(3), d.site_xpos[oe], cb, d.qfrc_applied)
        mujoco.mj_step(m, d)
        hmax = max(hmax, np.degrees(d.qpos[hq])); dmax = max(dmax, np.degrees(d.qpos[dq]))
        if np.linalg.norm(d.xpos[cb] - pt) > 0.15: tombe = True; break
    return dict(graine=g, angle_sous_horizontale_deg=angle_deg, bequille_max_deg=round(float(hmax), 1),
                seuil_deverrouillage_deg=round(float(np.degrees(p.angle_deverrouillage)), 1),
                porte_max_deg=round(float(dmax), 1), crochet_tombe=bool(tombe))

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine0", type=int, default=40_000_010)
    ap.add_argument("--portes", type=int, default=15)
    ap.add_argument("--force", type=float, default=60.0)
    ap.add_argument("--out", default=os.path.join("results", "poignee", "enrouleur_physique", "angle_traction.json"))
    a = ap.parse_args(argv)
    jobs = [(g, ang, a.force) for g in range(a.graine0, a.graine0 + a.portes) for ang in (0, 35, 60)]
    with Pool(min(15, len(jobs))) as P:
        rows = P.map(essai, jobs)
    resume = {}
    for ang in (0, 35, 60):
        r = [x for x in rows if x["angle_sous_horizontale_deg"] == ang]
        resume[f"{ang}_deg"] = dict(bequille_max_mediane_deg=float(np.median([x["bequille_max_deg"] for x in r])),
                                    au_dela_du_seuil=int(sum(x["bequille_max_deg"] >= x["seuil_deverrouillage_deg"] for x in r)),
                                    portes=len(r))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(force_N=a.force, resume=resume, par_essai=rows), open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(resume))


if __name__ == "__main__":
    main()

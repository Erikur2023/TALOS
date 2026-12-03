"""Évaluation finale CPU sur les 50 portes jamais vues (séquence COMPLÈTE : pose + recul + traction RL)
et génération des courbes d'apprentissage + 3 vidéos demandées (ronde réussie, carrée réussie, un échec).

Usage :
    python -m talos2.poignee.rl_traction.eval_finale --ckpt C:\\talos_shared\\nuit\\poignee\\rl_traction\\best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import mujoco

from ..outil import PALM_POS, robot_spec
from ..scene import Porte, build
from ..sequence import _handle_frame
from ..sequence_crochet import ParamsCrochet, episode_crochet
from .env_cpu_traction import GY_POSE, RobotTractionRL, charger_politique

SHARE_DIR = r"C:\talos_shared\nuit\poignee\rl_traction"
SEED0 = 40_000_000


def _params_complet(renvoi_dx: float = 0.65, dist_traction: float = 1.5) -> ParamsCrochet:
    return ParamsCrochet(
        gy=GY_POSE,
        dist_traction=dist_traction,
        course=99.0,
        seuil=999.0,
        attache="outil",
        renvoi=True,
        renvoi_dx=renvoi_dx,
        forme="n_avant",
        rapide=False,
    )


def _run_complete_door(ckpt_path: str, g: int, video: str | None = None) -> dict:
    pol = charger_politique(ckpt_path, device="cpu")
    p = Porte.tirer_varie(np.random.default_rng(g))
    p.sens, p.cote, p.a_cle = "tirer", "droite", False
    prm = _params_complet()

    m, info = build(
        p,
        visuel=(video is not None),
        robot_spec=lambda: robot_spec(prm.attache, prm.renvoi, prm.forme),
        palm_pos=PALM_POS,
    )
    d = mujoco.MjData(m)
    R = RobotTractionRL(m, policy=pol)
    mujoco.mj_forward(m, d)
    org0, Rh0, _ = _handle_frame(m, d, p, handle_angle=0.0)
    pt0 = org0 + Rh0 @ np.array([0.0, prm.gy, 0.0])
    rng = np.random.default_rng(g)
    xy = (p.door_x - prm.stand_x + rng.normal(0, 0.02), pt0[1] + prm.stand_y + rng.normal(0, 0.02))
    R.reset(m, d, xy=xy, yaw=float(rng.normal(0, 0.02)))

    try:
        r = episode_crochet(p, prm, seed=g, video=video, etat=(m, info, d, R))
    except Exception as e:
        r = dict(err=repr(e), succes=False, pose_ok=False, fell=False)
    r.update(
        graine=g,
        forme=p.lever_shape,
        ferme_porte=round(p.closer_k, 2),
        deverrouillage_deg=round(float(np.degrees(p.angle_deverrouillage)), 1),
    )
    return r


def _job(args):
    ckpt_path, g = args
    return _run_complete_door(ckpt_path, g, video=None)


def tracer_courbes(journal_path: str, out_png: str):
    if not os.path.exists(journal_path):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(l) for l in open(journal_path, encoding="utf-8") if l.strip().startswith("{")]
    if not rows:
        return
    steps = [r["steps"] / 1e6 for r in rows]
    rew = [r["rew"] for r in rows]
    succ = [r["succes"] * 100.0 for r in rows]
    chutes = [r["chutes"] * 100.0 for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(steps, rew, color="#2563eb", lw=1.8)
    axes[0].set_title("Récompense moyenne (GPU)")
    axes[0].set_xlabel("Pas d'entraînement (M)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, succ, color="#16a34a", lw=1.8)
    axes[1].axhline(50.0, color="#6b7280", ls="--", lw=1.0, label="Réf. cheville (50 %)")
    axes[1].set_title("Réussite traction (%)")
    axes[1].set_xlabel("Pas d'entraînement (M)")
    axes[1].set_ylim(-2, 102)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].plot(steps, chutes, color="#dc2626", lw=1.8)
    axes[2].set_title("Taux de chutes (%)")
    axes[2].set_xlabel("Pas d'entraînement (M)")
    axes[2].set_ylim(-2, 102)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(SHARE_DIR, "best.pt"))
    ap.add_argument("--portes", type=int, default=50)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--out", default=SHARE_DIR)
    ap.add_argument("--videos", action="store_true", default=True)
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = pool.map(_job, [(a.ckpt, SEED0 + i) for i in range(a.portes)], chunksize=1)

    n = len(rows)
    ok_pose = [r for r in rows if r.get("pose_ok")]
    ouv = [r for r in rows if r.get("succes")]
    res = dict(
        portes=n,
        reussite=round(len(ouv) / n, 3),
        pose_reussie=round(len(ok_pose) / n, 3),
        deverrouillees=round(sum(bool(r.get("deverrouille")) for r in rows) / n, 3),
        chutes=int(sum(bool(r.get("fell")) for r in rows)),
        tension_mediane_N=round(float(np.median([r.get("tension_max_N", 0) for r in rows])), 1),
        tension_max_N=max((r.get("tension_max_N", 0) for r in rows), default=0),
        porte_mediane_si_reussite_deg=round(float(np.median([r["max_door_deg"] for r in ouv])), 1) if ouv else None,
        echecs={},
        duree_min=round((time.time() - t0) / 60.0, 2),
        ckpt=a.ckpt,
        par_porte=rows,
    )
    for r in rows:
        if not r.get("succes"):
            cause = (
                "erreur" if r.get("err")
                else "chute" if r.get("fell")
                else "crochet non pose" if not r.get("pose_ok")
                else "porte verrouillee" if not r.get("deverrouille")
                else "porte pas assez ouverte"
            )
            res["echecs"][cause] = res["echecs"].get(cause, 0) + 1

    eval_json = os.path.join(a.out, "evaluation_50_portes.json")
    with open(eval_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "par_porte"}, ensure_ascii=False), flush=True)

    tracer_courbes(os.path.join(a.out, "journal.jsonl"), os.path.join(a.out, "courbes.png"))

    if a.videos:
        ronde_ok = next((r for r in rows if r.get("succes") and r.get("forme") == "rond"), None)
        carre_ok = next((r for r in rows if r.get("succes") and r.get("forme") == "carre"), None)
        echec = next((r for r in rows if not r.get("succes")), None)
        for tag, row in (("reussite_ronde", ronde_ok), ("reussite_carree", carre_ok), ("echec", echec)):
            if row is not None:
                vpath = os.path.join(a.out, f"final_{tag}_{row['graine']}.mp4")
                print(f"[video] rendu {vpath}...", flush=True)
                _run_complete_door(a.ckpt, int(row["graine"]), video=vpath)


if __name__ == "__main__":
    main()

"""Validation MuJoCo CPU contre MuJoCo Warp (GPU) : mêmes paramètres, mêmes portes, mêmes graines.

CPU : sequence.episode avec robot_cls = entrainement_dex5.RobotDex5V3, scene_kw = dex5.SCENE_KW (= entrainement_dex5._job).
GPU : env_warp.EnvWarp. Portes : Porte.tirer_varie(default_rng(graine_porte)), graines 0..n-1 (épisode : même graine).

    python -m talos2.poignee.gpu.validation --cpu --procs 2      # référence CPU -> results/poignee/gpu/valid_cpu.json
    python -m talos2.poignee.gpu.validation --gpu                 # GPU -> valid_gpu.json, puis comparaison
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

OUT = os.path.join("results", "poignee", "gpu")
PARAMS = os.path.join("results", "poignee", "entrainement_dex5", "params_best.json")


def _u(path):
    from .. import entrainement as E
    from ..sequence import Params
    return E.to_u(Params(**json.load(open(path, encoding="utf-8"))["params"]))


def _sans_multiccd(spec):
    import mujoco
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD


def _cpu_job(args):
    i, path, mode = args
    from .. import entrainement_dex5 as D
    t = time.time()
    if mode == "ref":
        s, r = D._job((_u(path), i, i))
    else:   # diagnostics : contacts maillage à 1 point (comme MuJoCo Warp 3.12) ou état initial arrondi en float32
        from .. import entrainement as E
        from .. import entrainement_v3 as V3
        from ..dex5 import SCENE_KW
        from ..scene import Porte
        from ..sequence import episode
        box = {}

        class R(D.RobotDex5V3):
            def __init__(self, m):
                super().__init__(m)
                box["r"] = self

            def reset(self, m, d, **kw):
                super().reset(m, d, **kw)
                if mode == "float32":          # perturbation ~1e-8 de l'état initial, physique CPU inchangée
                    import mujoco
                    d.qpos[:] = d.qpos.astype(np.float32)
                    mujoco.mj_forward(m, d)
        kw = dict(SCENE_KW, decor=_sans_multiccd) if mode == "sans_multiccd" else SCENE_KW
        r = episode(Porte.tirer_varie(np.random.default_rng(i)), E.to_params(_u(path)), seed=i, robot_cls=R,
                    scene_kw=kw)
        rob = box["r"]
        r = dict(r, marge_min_deg=float(np.degrees(rob.marge_min).min()), vit_frac_max=float(rob.vit_frac.max()))
        s = V3.score_v3(r, rob)
    r = {k: v for k, v in r.items() if k != "trace"}
    return dict(i=i, score=s, wall=time.time() - t, **r)


def comparer(cpu, gpu):
    lignes, acc, dd, dh = [], 0, [], []
    for c, g in zip(cpu, gpu):
        ok = c["success"] == g["success"]
        acc += ok
        dd.append(abs(c["max_door_deg"] - g["max_door_deg"]))
        dh.append(abs(c["max_handle_deg"] - g["max_handle_deg"]))
        lignes.append(f"| {c['i']} | {'oui' if c['success'] else 'non'} | {'oui' if g['success'] else 'non'} | "
                      f"{c['max_door_deg']:.1f} | {g['max_door_deg']:.1f} | {c['max_handle_deg']:.1f} | "
                      f"{g['max_handle_deg']:.1f} | {c['fell']}/{g['fell']} | {c['score']:.1f} | {g['score']:.1f} |")
    n = len(cpu)
    resume = dict(n=n, accord_succes=acc, desaccords=n - acc, succes_cpu=sum(c["success"] for c in cpu),
                  succes_gpu=sum(g["success"] for g in gpu), porte_ecart_max=max(dd), porte_ecart_median=float(np.median(dd)),
                  bequille_ecart_max=max(dh), bequille_ecart_median=float(np.median(dh)),
                  score_moy_cpu=float(np.mean([c["score"] for c in cpu])),
                  score_moy_gpu=float(np.mean([g["score"] for g in gpu])))
    tab = ["| porte | succès CPU | succès GPU | porte CPU (°) | porte GPU (°) | béquille CPU (°) | béquille GPU (°) | "
           "chute CPU/GPU | score CPU | score GPU |", "|" + "---|" * 10] + lignes
    return resume, "\n".join(tab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--params", default=PARAMS)
    ap.add_argument("--sans-multiccd", action="store_true", help="référence CPU sans MULTICCD (diagnostic)")
    ap.add_argument("--float32", action="store_true", help="CPU, état initial arrondi en float32, contre CPU de référence")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fc, fg = os.path.join(a.out, "valid_cpu.json"), os.path.join(a.out, "valid_gpu.json")
    fp = os.path.join(a.out, "valid_params.json")      # copie figée (l'entraînement CPU réécrit params_best.json)
    mode = "sans_multiccd" if a.sans_multiccd else ("float32" if a.float32 else "ref")
    if mode != "ref":
        fc = os.path.join(a.out, f"valid_cpu_{mode}.json")
    if a.float32:                # comparaison CPU (perturbé) contre CPU de référence
        fg = os.path.join(a.out, "valid_cpu.json")
    if a.cpu:
        import shutil
        if mode == "ref":
            shutil.copy(a.params, fp)
        t = time.time()
        with mp.Pool(a.procs) as pool:
            cpu = pool.map(_cpu_job, [(i, fp, mode) for i in range(a.n)], chunksize=1)
        json.dump(dict(episodes=cpu, wall_s=time.time() - t, procs=a.procs), open(fc, "w", encoding="utf-8"), indent=1)
        print(f"CPU : {a.n} épisodes en {time.time() - t:.0f} s ({a.procs} processus)", flush=True)
    if a.gpu:
        import torch
        torch.set_num_threads(1)
        from .. import entrainement as E
        from ..scene import Porte
        from .env_warp import EnvWarp
        env = EnvWarp(a.n)
        prm = E.to_params(_u(fp))
        portes = [Porte.tirer_varie(np.random.default_rng(i)) for i in range(a.n)]
        env.jouer(portes, [prm] * a.n, list(range(a.n)))          # 1er passage : compilation / capture du graphe
        t = time.time()
        out = env.jouer(portes, [prm] * a.n, list(range(a.n)))
        gpu = [dict(i=i, score=s, **r) for i, (s, r) in enumerate(out)]
        json.dump(dict(episodes=gpu, wall_s=time.time() - t, max_nacon=env.max_nacon, naconmax=env.naconmax),
                  open(fg, "w", encoding="utf-8"), indent=1)
        print(f"GPU : {a.n} épisodes en {time.time() - t:.0f} s ; contacts max {env.max_nacon}/{env.naconmax}", flush=True)
    if os.path.exists(fc) and os.path.exists(fg):
        cpu = json.load(open(fc, encoding="utf-8"))["episodes"]
        gpu = json.load(open(fg, encoding="utf-8"))["episodes"]
        resume, tab = comparer(cpu, gpu)
        print(json.dumps(resume, indent=1))
        print(tab)
        suf = "" if mode == "ref" else "_" + mode
        json.dump(resume, open(os.path.join(a.out, f"validation{suf}.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(a.out, f"validation{suf}.md"), "w", encoding="utf-8").write(tab + "\n")


if __name__ == "__main__":
    main()

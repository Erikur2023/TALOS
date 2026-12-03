"""Débit du GPU (épisodes / minute) selon le nombre de mondes, portes variées, paramètres de validation.

    python -m talos2.poignee.gpu.debit --n 64 256 512
"""
import argparse
import json
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[64, 256, 512])
    ap.add_argument("--out", default=os.path.join("results", "poignee", "gpu", "debit.json"))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from .. import entrainement as E
    from ..scene import Porte
    from .env_warp import EnvWarp
    from .validation import _u
    prm = E.to_params(_u(os.path.join("results", "poignee", "gpu", "valid_params.json")))
    res = []
    for n in a.n:
        env = EnvWarp(n)
        portes = [Porte.tirer_varie(np.random.default_rng(10_000 + i)) for i in range(n)]
        env.jouer(portes[:1] * n, [prm] * n, [0] * n)              # chauffe : compilation, capture du graphe
        t = time.time()
        out = env.jouer(portes, [prm] * n, list(range(n)))
        dt = time.time() - t
        r = dict(n=n, s=round(dt, 1), ep_par_min=round(n / dt * 60, 1), contacts_max=env.max_nacon,
                 naconmax=env.naconmax, succes=float(np.mean([o[1]["success"] for o in out])),
                 mem_gpu_mo=round(torch.cuda.max_memory_allocated() / 2**20))
        print(json.dumps(r), flush=True)
        res.append(r)
        del env
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

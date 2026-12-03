"""Suivi toutes les 10 minutes de l'entraînement RL traction au bras (demandé par Mathis).

Charge `latest.pt`, joue la porte fixe graine 40 000 001 (`rapide=True`) dans MuJoCo CPU
et écrit :
- `C:\\talos_shared\\nuit\\poignee\\rl_traction\\video_HHMM.mp4` (caméra azimut 25, élévation -22) ;
- une ligne dans `C:\\talos_shared\\nuit\\poignee\\rl_traction\\suivi.md` :
  heure, pas d'entraînement, récompense moyenne, réussite / chutes sur 8 portes de contrôle, tension max.

Usage :
    python -m talos2.poignee.rl_traction.suivi_video
"""
from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing as mp
import os
import time

import numpy as np

from ..scene import Porte
from .env_cpu_traction import charger_politique, jouer_episode_cpu

SHARE_DIR = r"C:\talos_shared\nuit\poignee\rl_traction"
VIDEO_SEED = 40_000_001
CONTROL_SEEDS = [40_000_000 + i for i in range(8)]


def _eval_one(args):
    ckpt_path, seed = args
    pol = charger_politique(ckpt_path, device="cpu")
    p = Porte.tirer_varie(np.random.default_rng(seed))
    p.sens, p.cote, p.a_cle = "tirer", "droite", False
    return jouer_episode_cpu(p, pol, seed=seed)


def executer_point_suivi(share_dir: str, pool: mp.Pool | None = None):
    ckpt = os.path.join(share_dir, "latest.pt")
    etat_path = os.path.join(share_dir, "etat.json")
    suivi_md = os.path.join(share_dir, "suivi.md")
    if not os.path.exists(ckpt) or not os.path.exists(etat_path):
        return False

    # Lecture robuste (évite une collision transitoire)
    for _ in range(5):
        try:
            etat = json.load(open(etat_path, encoding="utf-8"))
            pol = charger_politique(ckpt, device="cpu")
            break
        except Exception:
            time.sleep(1.0)
    else:
        return False

    now = datetime.datetime.now()
    hhmm = now.strftime("%H%M")
    heure = now.strftime("%H:%M")
    steps = int(etat.get("total_steps", 0))
    rew_moy = float(etat.get("last", {}).get("rew", 0.0))

    # 1. Vidéo sur la porte fixe 40_000_001
    vid_path = os.path.join(share_dir, f"video_{hhmm}.mp4")
    p_vid = Porte.tirer_varie(np.random.default_rng(VIDEO_SEED))
    p_vid.sens, p_vid.cote, p_vid.a_cle = "tirer", "droite", False
    r_vid = jouer_episode_cpu(p_vid, pol, seed=VIDEO_SEED, video=vid_path)

    # 2. Évaluation sur les 8 portes de contrôle (MuJoCo CPU)
    jobs = [(ckpt, s) for s in CONTROL_SEEDS]
    if pool is not None:
        rows = pool.map(_eval_one, jobs)
    else:
        rows = [_eval_one(j) for j in jobs]

    succ = sum(bool(r["succes"]) for r in rows)
    chutes = sum(bool(r["fell"]) for r in rows)
    t_max = max(float(r["tension_max_N"]) for r in rows)

    if not os.path.exists(suivi_md):
        with open(suivi_md, "w", encoding="utf-8") as f:
            f.write("| heure | pas | récompense moy. (GPU) | réussite /8 (CPU) | chutes /8 (CPU) | tension max (N) | vidéo 40000001 |\n")
            f.write("|---|---|---|---|---|---|---|\n")

    vid_note = f"`video_{hhmm}.mp4` ({r_vid['max_door_deg']}°, {'OK' if r_vid['succes'] else 'échec'})"
    ligne = f"| {heure} | {steps:,} | {rew_moy:.1f} | {succ}/8 | {chutes}/8 | {t_max:.1f} | {vid_note} |\n"
    with open(suivi_md, "a", encoding="utf-8") as f:
        f.write(ligne)
    print(f"[suivi {heure}] steps={steps:,} rew={rew_moy:.1f} ctrl={succ}/8 chutes={chutes}/8 Tmax={t_max:.1f}N -> {vid_path}", flush=True)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", default=SHARE_DIR)
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(a.share, exist_ok=True)
    ckpt = os.path.join(a.share, "latest.pt")
    while not os.path.exists(ckpt):
        print("[suivi] attente de latest.pt...", flush=True)
        time.sleep(10)

    with mp.Pool(4) as pool:
        if a.once:
            executer_point_suivi(a.share, pool=pool)
            return
        last_mtime = 0.0
        while True:
            t_start = time.time()
            mt = os.path.getmtime(ckpt) if os.path.exists(ckpt) else 0.0
            if mt > last_mtime:
                executer_point_suivi(a.share, pool=pool)
                last_mtime = mt
            elif time.time() - mt > 1800:
                print("[suivi] plus de mise à jour depuis 30 min, arrêt.", flush=True)
                break
            elapsed = time.time() - t_start
            time.sleep(max(10.0, a.interval - elapsed))


if __name__ == "__main__":
    main()

"""Toutes les 10 min : une mission complète filmée (3 vues) sur une porte variée nouvelle, en alternant béquille à
droite, béquille à gauche et porte fermée à clé, avec les meilleurs paramètres du moment. Résumé dans
results/poignee/suivi_mission/suivi.md, vidéos copiées dans talos_shared\\nuit\\poignee\\mission\\.
Une ligne « VIDEO <chemin> | <résumé> » est imprimée à chaque point (lue par le superviseur pour l'envoyer).
"""
import json
import os
import shutil
import time

import numpy as np

from .mission_porte import Mission
from .scene import Porte

OUT = os.path.join("results", "poignee", "suivi_mission")
SHARE = r"C:\talos_shared\nuit\poignee\mission"


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SHARE, exist_ok=True)
    md = os.path.join(OUT, "suivi.md")
    if not os.path.exists(md):
        open(md, "w", encoding="utf-8").write("| heure | n | porte | résultat | détail |\n|---|---|---|---|---|\n")
    n = 0
    while n < 200:
        t0 = time.time()
        g = 30_000_000 + n
        p = Porte.tirer_varie(np.random.default_rng(g))
        p.cote = ("droite", "gauche", "droite")[n % 3]
        p.a_cle = n % 3 == 2
        vid = os.path.join(OUT, f"mission_{n:03d}.mp4")
        try:
            r = Mission(g, vid, porte=p).run()
        except Exception as e:      # un point de suivi raté ne doit pas arrêter le suivi
            r = dict(fin=f"erreur {e}", succes=False)
        porte = f"béquille {p.cote} {p.lever_shape} frott {p.lever_friction:.2f}{' À CLÉ' if p.a_cle else ''}"
        det = r.get("ouverture", {})
        resu = r.get("fin", "?")
        row = (f"| {time.strftime('%H:%M')} | {n} | {porte} | {resu} | béquille {det.get('max_handle_deg', '-')}°, "
               f"porte {det.get('max_door_deg', '-')}°, {r.get('duree_s', '-')} s |\n")
        open(md, "a", encoding="utf-8").write(row)
        json.dump(r, open(os.path.join(OUT, f"mission_{n:03d}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        for f in (md, vid):
            if os.path.exists(f):
                shutil.copy(f, SHARE)
        print(f"VIDEO {os.path.abspath(vid)} | {porte} -> {resu}", flush=True)
        n += 1
        time.sleep(max(0.0, 600 - (time.time() - t0)))


if __name__ == "__main__":
    main()

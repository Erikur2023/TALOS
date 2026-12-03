"""Vidéo d'une porte de l'évaluation Dex5-1 (main à plat + suivi de l'arc), vue large et gros plan côte à côte.
    python -m talos2.poignee.video_dex5_plat --graine 10000081 --out results/poignee/video_plat_10000081.mp4
"""
import argparse
import json

import cv2
import imageio
import numpy as np

from .dex5 import SCENE_KW
from .entrainement_dex5 import RobotDex5V3
from . import sequence as S
from .scene import Porte
from .sequence import Params, episode

PARAMS = "results/poignee/entrainement_dex5_plat/params_best.json"
S.OPEN_OK_DEG = 60.0          # réussite = porte >= 60° (assez pour passer), comme l'évaluation Dex5-1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prm = Params(**json.load(open(PARAMS, encoding="utf-8"))["params"])
    porte = Porte.tirer_varie(np.random.default_rng(a.graine))
    kw = dict(seed=a.graine, robot_cls=RobotDex5V3, scene_kw=SCENE_KW, plat=True, suivi_arc=True, fps=25)
    large, proche = [], []
    r = episode(porte, prm, video=large, **kw)
    episode(porte, prm, video=proche, gros_plan=True, **kw)
    txt = (f"G1 + main Dex5-1 | porte {a.graine} : bequille {porte.lever_shape}, frottement {porte.lever_friction:.2f}, "
           f"ferme-porte {porte.closer_k:.1f} | ouverture max {r['max_door_deg']:.0f} deg | "
           f"{'REUSSI' if r['success'] else 'ECHEC'} (seuil 60 deg)")
    w = imageio.get_writer(a.out, fps=25, codec="libx264", quality=8, macro_block_size=2)
    for f1, f2 in zip(large, proche):
        img = np.hstack([f1, f2])
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (20, 20, 20), -1)
        cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        w.append_data(img)
    w.close()
    print(json.dumps({k: r[k] for k in ("success", "max_door_deg", "max_handle_deg", "fell")}), a.out)


if __name__ == "__main__":
    main()

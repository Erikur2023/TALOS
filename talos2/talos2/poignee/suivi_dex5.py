r"""Suivi de l'entraînement Dex5 toutes les 10 min : meilleurs paramètres du moment joués sur 10 portes jamais vues
(graines 10 000 000+), marges aux butées du bras, vidéo gros plan sur la porte par défaut.
Écrit results/poignee/suivi_dex5/suivi.md (+ gen_XX.mp4) et copie dans talos_shared\nuit\poignee\dex5_suivi\.
S'arrête quand le journal d'entraînement ne bouge plus depuis 15 min."""
import json, multiprocessing as mp, os, shutil, time

import cv2
import mujoco
import numpy as np

from .entrainement_dex5 import RobotDex5V3
from .dex5 import SCENE_KW
from .scene import Porte, build
from .sequence import STANDOFF_X, STANDOFF_Y, Params, episode

LOG = os.path.join("results", "poignee", "entrainement_dex5_log.txt")
BEST = os.path.join("results", "poignee", "entrainement_dex5", "params_best.json")
OUT = os.path.join("results", "poignee", "suivi_dex5")
SHARE = r"C:\talos_shared\nuit\poignee\dex5_suivi"


def job(a):
    p, s = a
    box = {}

    class R(RobotDex5V3):
        def __init__(self, m):
            super().__init__(m)
            box["r"] = self
    try:
        r = episode(Porte.tirer_varie(np.random.default_rng(s)), Params(**p), seed=s, robot_cls=R, scene_kw=SCENE_KW)
        return bool(r["success"]), bool(r["fell"]), float(np.degrees(box["r"].marge_min).min()), float(box["r"].vit_frac.max())
    except Exception:
        return False, True, 0.0, 9.0


def _camera_tete(spec):
    c, s_ = np.cos(np.radians(30)), np.sin(np.radians(30))      # tête du G1, inclinée de 30° vers le bas
    spec.body("pelvis").add_camera(name="tete", pos=[0.08, 0.0, 0.44], xyaxes=[0, -1, 0, s_, 0, c], fovy=90)


def video3(porte, prm, path, titre):
    """Vidéo trois vues côte à côte : dessus, caméra tête du robot, vue qui suit le robot."""
    m, info = build(porte, visuel=True, decor=_camera_tete, **SCENE_KW)
    d = mujoco.MjData(m)
    R = RobotDex5V3(m)
    y_grip = porte.hinge_y - porte.width + 0.065 + prm.gy
    R.reset(m, d, xy=(porte.door_x - STANDOFF_X + prm.stand_x, y_grip + STANDOFF_Y + prm.stand_y))
    W_, H_ = 426, 320
    rend = mujoco.Renderer(m, H_, W_)
    top, suivi = mujoco.MjvCamera(), mujoco.MjvCamera()
    top.lookat[:] = [porte.door_x, porte.hinge_y - porte.width / 2, 0.0]
    top.distance, top.elevation, top.azimuth = 3.0, -89, 90
    suivi.distance, suivi.elevation, suivi.azimuth = 2.0, -25, 35
    frames = []
    hq, dq = info["handle_q"], info["door_q"]

    def hook(t, ph):
        if int(round(t / 0.02)) % 2:
            return
        ims = []
        rend.update_scene(d, top); ims.append(rend.render().copy())
        rend.update_scene(d, "tete"); ims.append(rend.render().copy())
        suivi.lookat[:] = [d.qpos[0], d.qpos[1], 0.9]
        rend.update_scene(d, suivi); ims.append(rend.render().copy())
        img = np.hstack(ims)
        txt = (f"{titre}  t={t:4.1f}s  {ph}  bequille {np.degrees(d.qpos[hq]):3.0f} deg  porte {np.degrees(d.qpos[dq]):3.0f} deg")
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (20, 20, 20), -1)
        cv2.putText(img, txt, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for k, lab in enumerate(("dessus", "camera tete", "suivi robot")):
            cv2.putText(img, lab, (k * W_ + 8, H_ - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        frames.append(img)
    r = episode(porte, prm, etat=(m, info, d, R), hook=hook)
    import imageio
    imageio.mimsave(path, frames, fps=25, codec="libx264", quality=7, macro_block_size=2)
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SHARE, exist_ok=True)
    md = os.path.join(OUT, "suivi.md")
    if not os.path.exists(md):
        open(md, "w", encoding="utf-8").write("| heure | génération | réussite pop. (entr.) | portes inédites /10 | chutes | marge butée min (°) | vitesse max (% constr.) |\n|---|---|---|---|---|---|---|\n")
    pool = mp.Pool(4)
    last_gen = -1
    while True:
        if time.time() - os.path.getmtime(LOG) > 900:
            break
        lines = [json.loads(l) for l in open(LOG, encoding="utf-8") if l.startswith("{")]
        if lines and os.path.exists(BEST) and lines[-1]["gen"] != last_gen:
            g = lines[-1]
            last_gen = g["gen"]
            p = json.load(open(BEST, encoding="utf-8"))["params"]
            R = pool.map(job, [(p, 10_000_000 + i) for i in range(10)])
            ok = sum(r[0] for r in R); fall = sum(r[1] for r in R)
            marge = min(r[2] for r in R); vit = max(r[3] for r in R)
            vid = os.path.join(OUT, f"gen_{last_gen:02d}.mp4")
            pv = Porte.tirer_varie(np.random.default_rng(20_000_000 + last_gen))     # une porte variée différente à chaque point
            rv = video3(pv, Params(**p), vid, f"gen {last_gen}  beq. {pv.lever_shape}  frott. {pv.lever_friction:.2f}")
            open(os.path.join(OUT, "dernier.txt"), "w").write(f"{vid}|{pv.lever_shape}|{pv.lever_friction:.2f}|{pv.handle_k:.1f}|{pv.closer_k:.1f}|{rv['success']}|{rv['max_door_deg']}")
            row = f"| {time.strftime('%H:%M')} | {last_gen} | {g['succes_pop']:.0%} | {ok}/10 | {fall} | {marge:.1f} | {100*vit:.0f} % |\n"
            open(md, "a", encoding="utf-8").write(row)
            print(row.strip(), flush=True)
            for f in (md, vid):
                shutil.copy(f, SHARE)
        time.sleep(600)
    pool.close()


if __name__ == "__main__":
    main()

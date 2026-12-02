"""Face avant de chaque modele. Par defaut -y : les glTF Poly Haven regardent vers +Z, devenu -y apres la conversion
Z-haut de fetch_assets (verifie sur rendu : canape, ordinateur, micro-ondes). Controle par YOLOX-S : on rend le modele
seul depuis ses 4 cotes (+x, -x, +y, -y de son repere) ; un autre cote ne remplace -y que s'il est reconnu nettement
mieux (score > celui de -y et du cote oppose de plus de 0,2). Sert au generateur de maisons pour tourner un televiseur ou un canape vers la piece et non vers le mur.

  python -m talos2.recon_g1.fronts          # -> assets/recon/fronts.json (cache)"""
import json
import os

import mujoco
import numpy as np

from .fetch import ASSETS, MODELS

PATH = os.path.join(ASSETS, "fronts.json")
DIRS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
KNOWN = {"wall_clock": "-y"}          # cadran vu par l'avant (verifie sur rendu)


def compute(verbose=True):
    from .building import _register
    from .perception import YoloX
    det = YoloX("yolox_s", score_thr=0.05)
    out = {}
    for mid, cls in MODELS.items():
        if cls is None or mid in KNOWN:
            out[mid] = {"face": KNOWN.get(mid, "-y"), "scores": None}
            continue
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
        spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
        spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], castshadow=False)
        spec.add_material(name="fl", rgba=[0.5, 0.46, 0.4, 1])
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], material="fl")
        parts, lo, hi = _register(spec, mid, {})
        for mname, mat in parts:
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, material=mat)
        m = spec.compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat = [0, 0, (hi[2] - lo[2]) / 2]
        cam.distance, cam.elevation = 1.6 + 1.2 * float(max(hi - lo)), -20
        scores = {}
        for k, (dx, dy) in DIRS.items():
            cam.azimuth = float(np.degrees(np.arctan2(dy, dx))) + 180.0     # camera placee du cote k, regard vers le modele
            r.update_scene(d, cam)
            dets = [s for (*_, s, c) in det(r.render()) if c == cls]
            scores[k] = round(max(dets), 3) if dets else 0.0
        r.close()
        opp = {"+x": "-x", "-x": "+x", "+y": "-y", "-y": "+y"}
        face = "-y"
        for k in DIRS:
            if scores[k] - scores["-y"] > 0.2 and scores[k] - scores[opp[k]] > 0.2 and scores[k] > scores.get(face, 0):
                face = k
        out[mid] = {"face": face, "scores": scores}
        if verbose:
            print(f"{mid:28s} {cls:13s} face {face}  {scores}", flush=True)
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


def load():
    if not os.path.exists(PATH):
        return compute(verbose=False)
    with open(PATH, encoding="utf-8") as f:
        return json.load(f)


def face_vec(mid, cache={}):
    """Direction (repere du modele) de la face avant."""
    if not cache:
        cache.update(load())
    return np.array(DIRS[cache.get(mid, {"face": "-y"})["face"]])


if __name__ == "__main__":
    compute()

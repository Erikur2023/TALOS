"""Évaluation du détecteur sur des images rendues de nos maisons MuJoCo (caméra tête du G1, rendu « sim »).

    python -m talos2.detection.render_eval --onnx <modele.onnx> --seeds 1 2 3 4 5 --out results/detection/rendus.json

Pour chaque graine du plan fixe (et --houses : maisons aléatoires), le robot est posé (cinématiquement, pas de
mission) à 1,5–3 m de chaque objet d'intérêt, tourné vers lui, si la ligne de vue est dégagée ; boîte vraie = projection
de la boîte englobante 3D de l'objet. Plus 8 vues par pièce depuis son centre (fausses alertes).

Mesures : rappel des classes présentes dans nos maisons (Suitcase, Laptop), et **fausses alertes « arme »**
(Handgun, Rifle, Shotgun, Weapon, Knife) par image — en particulier sur les leurres militaires (caisse, boîte de
munitions), qui ne doivent pas déclencher d'alerte P1. Nos maisons ne contiennent pas d'arme : le rappel armes se mesure
sur Open Images (evaluate.py) et, au matin, sur la réplique de la démo (branche demo/nuit).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .openimages_subset import CLASSES

COCO_TO_OURS = {"suitcase": "Suitcase", "laptop": "Laptop"}
DECOYS = {"old_military_crate", "ammo_box"}
WEAPONS = {"Handgun", "Rifle", "Shotgun", "Weapon", "Knife"}


def place(d, x, y, yaw):
    d.qpos[:3] = [x, y, 0.78]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[:] = 0


def project(m, d, cam_id, pts, w, h):
    """Points monde (N, 3) -> pixels (N, 2) et profondeur (N,) pour la caméra MuJoCo cam_id."""
    p, R = d.cam_xpos[cam_id], d.cam_xmat[cam_id].reshape(3, 3)
    c = (pts - p) @ R                         # repère caméra MuJoCo : x droite, y haut, -z devant
    f = 0.5 * h / np.tan(np.deg2rad(m.cam_fovy[cam_id]) / 2)
    z = -c[:, 2]
    u = w / 2 + f * c[:, 0] / np.maximum(z, 1e-6)
    v = h / 2 - f * c[:, 1] / np.maximum(z, 1e-6)
    return np.c_[u, v], z


def gt_box(m, d, cam_id, o, w, h):
    sx, sy, sz = o.size
    yaw = getattr(o, "yaw", 0.0) or 0.0
    cs, sn = np.cos(yaw), np.sin(yaw)
    corners = []
    for ax in (-0.5, 0.5):
        for ay in (-0.5, 0.5):
            for az in (0.0, 1.0):
                lx, ly = ax * sx, ay * sy
                corners.append([o.xy[0] + cs * lx - sn * ly, o.xy[1] + sn * lx + cs * ly, o.z0 + az * sz])
    uv, z = project(m, d, cam_id, np.array(corners), w, h)
    if np.any(z <= 0.1):
        return None
    x0, y0 = np.clip(uv.min(0), 0, [w, h])
    x1, y1 = np.clip(uv.max(0), 0, [w, h])
    if (x1 - x0) * (y1 - y0) < 150:
        return None
    return (float(x0), float(y0), float(x1), float(y1))


def visible(m, d, cam_id, o, geom_groups):
    """Ligne de vue caméra -> centre de l'objet non masquée par un mur ou un autre meuble."""
    p = d.cam_xpos[cam_id].copy()
    c = np.array([o.xy[0], o.xy[1], o.z0 + o.size[2] / 2])
    v = c - p
    dist = np.linalg.norm(v)
    gid = np.zeros(1, np.int32)
    hit = mujoco.mj_ray(m, d, p, v / dist, geom_groups, 1, -1, gid)
    if hit < 0 or hit >= dist - 0.25:
        return True
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(gid[0])) or ""
    return o.name in name or o.model in name


def views(b, rng):
    """(x, y, cap, objet visé ou None) : vues orientées vers chaque objet d'intérêt + 8 vues par pièce."""
    out = []
    for o in b.objects:
        if o.ignore or not (o.cls in COCO_TO_OURS or o.model in DECOYS):
            continue
        n = 0
        for _ in range(30):                       # jusqu'à 3 vues par objet, depuis sa pièce
            r, a = rng.uniform(1.5, 3.0), rng.uniform(-np.pi, np.pi)
            x, y = o.xy[0] + r * np.cos(a), o.xy[1] + r * np.sin(a)
            if b.plan.room_of(x, y) != o.room:
                continue
            out.append((x, y, float(np.arctan2(o.xy[1] - y, o.xy[0] - x)), o))
            n += 1
            if n == 3:
                break
    for name, (x0, y0, x1, y1) in b.plan.rooms.items():
        for k in range(8):
            out.append(((x0 + x1) / 2, (y0 + y1) / 2, k * np.pi / 4, None))
    return out


def run(model, seeds, houses=False, score=0.5, save_dir: Path | None = None):
    from ..recon_g1.building import G_COL, G_VIS, build
    from ..recon_g1.perception import HeadCamera
    stats = {"images": 0, "fausses_alertes_arme": 0, "images_avec_fausse_alerte_arme": 0,
             "fausses_alertes_arme_sur_leurres": 0, "vues_leurres": 0, "par_classe": defaultdict(lambda: [0, 0])}
    detail = []
    gg = np.zeros(6, np.uint8)
    gg[[G_VIS, G_COL]] = 1
    for s in seeds:
        plan = None
        if houses:
            from ..recon_g1.housegen import random_plan
            plan = random_plan(s)
        b = build(s, plan)
        m, d = b.model, mujoco.MjData(b.model)
        cam = HeadCamera(m)
        rng = np.random.default_rng(1000 + s)
        for k, (x, y, yaw, o) in enumerate(views(b, rng)):
            place(d, x, y, yaw)
            mujoco.mj_forward(m, d)
            rgb, _ = cam.grab(d)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            dets = [dd for dd in model(bgr, score=score)]
            stats["images"] += 1
            weapons = [dd for dd in dets if CLASSES[dd[5]] in WEAPONS]
            stats["fausses_alertes_arme"] += len(weapons)
            stats["images_avec_fausse_alerte_arme"] += bool(weapons)
            row = {"graine": s, "vue": k, "pose": [round(x, 2), round(y, 2), round(yaw, 2)],
                   "detections": [(CLASSES[dd[5]], round(dd[4], 2)) for dd in dets]}
            if o is not None and visible(m, d, cam.cam_id, o, gg):
                box = gt_box(m, d, cam.cam_id, o, cam.w, cam.h)
                row["objet"] = o.model
                if o.model in DECOYS:
                    stats["vues_leurres"] += 1
                    stats["fausses_alertes_arme_sur_leurres"] += len(weapons)
                elif box is not None:
                    from .evaluate import iou
                    want = CLASSES.index(COCO_TO_OURS[o.cls])
                    found = any(dd[5] == want and iou(dd[:4], box) >= 0.3 for dd in dets)
                    stats["par_classe"][CLASSES[want]][0] += found
                    stats["par_classe"][CLASSES[want]][1] += 1
                    row["trouve"] = found
                if save_dir is not None and box is not None:
                    img = bgr.copy()
                    cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 1)
                    for x0, y0, x1, y1, sc, c in dets:
                        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 2)
                        cv2.putText(img, f"{CLASSES[c]} {sc:.2f}", (int(x0), max(12, int(y0) - 3)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                    save_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_dir / f"g{s}_{k:03d}_{o.model}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            detail.append(row)
    stats["par_classe"] = {k: {"trouves": v[0], "vues": v[1], "rappel": round(v[0] / max(1, v[1]), 3)}
                           for k, v in stats["par_classe"].items()}
    stats["fausses_alertes_arme_par_image"] = round(stats["fausses_alertes_arme"] / max(1, stats["images"]), 4)
    return stats, detail


def main(argv=None):
    from .evaluate import DFineOnnx, sha256
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--houses", action="store_true")
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--save", type=Path, default=None, help="dossier d'images annotées (hors git conseillé)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    stats, detail = run(DFineOnnx(a.onnx), a.seeds, a.houses, a.score, a.save)
    stats.update({"onnx_sha256": sha256(a.onnx), "graines": a.seeds, "maisons_aleatoires": a.houses,
                  "seuil_score": a.score})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"resume": stats, "vues": detail}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

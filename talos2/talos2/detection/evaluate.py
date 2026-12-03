"""Évalue un détecteur D-FINE exporté en ONNX : précision / rappel par classe et mAP COCO.

    python -m talos2.detection.evaluate --onnx ../data/dfine_runs/s_talos/dfine_s_talos.onnx \
        --ann ../data/openimages/test.json --img ../data/openimages/images --score 0.5 --out results/detection/eval_test.json

Appariement : glouton par score décroissant, même classe, IoU >= 0,5 ; les boîtes « groupe » (iscrowd) d'Open Images
ne comptent ni comme vrai ni comme faux positif (une détection qui les recouvre à IoU >= 0,5 est ignorée).
Attention : Open Images n'annote pas toutes les classes dans toutes les images (annotations vérifiées par image) ;
une partie des « faux positifs » peut être un objet réel non annoté. Le mAP COCO (faster-coco-eval, Apache-2.0) est
donné en complément.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .openimages_subset import CLASSES

SIZE = 640


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class DFineOnnx:
    """Sortie : liste de (x0, y0, x1, y1, score, classe) en pixels de l'image d'origine."""

    def __init__(self, path: Path, providers=None):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=providers or ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]

    def __call__(self, bgr: np.ndarray, score: float = 0.3):
        h, w = bgr.shape[:2]
        x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE)).astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
        labels, boxes, scores = self.sess.run(None, {self.inputs[0]: x,
                                                     self.inputs[1]: np.array([[w, h]], dtype=np.int64)})
        keep = scores[0] >= score
        return [(*b, float(s), int(c)) for b, s, c in zip(boxes[0][keep].tolist(), scores[0][keep], labels[0][keep])]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(dets, gts, crowd, thr=0.5):
    """dets : [(box, score, cls)] ; gts / crowd : [(box, cls)]. Retourne (tp, fp, fn) par classe."""
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    used = [False] * len(gts)
    for box, s, c in sorted(dets, key=lambda d: -d[1]):
        best, bj = thr, -1
        for j, (g, gc) in enumerate(gts):
            if gc == c and not used[j]:
                v = iou(box, g)
                if v >= best:
                    best, bj = v, j
        if bj >= 0:
            used[bj] = True
            tp[c] += 1
        elif any(gc == c and iou(box, g) >= thr for g, gc in crowd):
            continue
        else:
            fp[c] += 1
    for j, (g, gc) in enumerate(gts):
        if not used[j]:
            fn[gc] += 1
    return tp, fp, fn


def evaluate(model, ann: Path, img_dir: Path, score: float, limit: int | None = None):
    coco = json.loads(ann.read_text())
    names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])] or CLASSES
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    TP, FP, FN = defaultdict(int), defaultdict(int), defaultdict(int)
    coco_dets, lat = [], []
    images = coco["images"][:limit] if limit else coco["images"]
    for im in images:
        bgr = cv2.imread(str(img_dir / im["file_name"]))
        t0 = time.perf_counter()
        dets = model(bgr, score=0.01)
        lat.append(time.perf_counter() - t0)
        for x0, y0, x1, y1, s, c in dets:
            coco_dets.append({"image_id": im["id"], "category_id": c, "bbox": [x0, y0, x1 - x0, y1 - y0], "score": s})
        anns = by_img[im["id"]]
        gts = [((a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]), a["category_id"])
               for a in anns if not a.get("iscrowd")]
        crowd = [((a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]), a["category_id"])
                 for a in anns if a.get("iscrowd")]
        tp, fp, fn = match([((d[0], d[1], d[2], d[3]), d[4], d[5]) for d in dets if d[4] >= score], gts, crowd)
        for k in range(len(names)):
            TP[k] += tp[k]; FP[k] += fp[k]; FN[k] += fn[k]
    per = {}
    for k, name in enumerate(names):
        p = TP[k] / max(1, TP[k] + FP[k])
        r = TP[k] / max(1, TP[k] + FN[k])
        per[name] = {"precision": round(p, 3), "rappel": round(r, 3), "vrais": TP[k], "faux_positifs": FP[k],
                     "manques": FN[k], "objets": TP[k] + FN[k]}
    out = {"images": len(images), "seuil_score": score, "iou": 0.5, "par_classe": per,
           "latence_ms_mediane": round(1000 * float(np.median(lat)), 1)}
    try:
        from faster_coco_eval import COCO, COCOeval_faster
        gt = COCO(str(ann))
        if limit:
            gt.dataset["images"] = images
            gt.createIndex()
        dt = gt.loadRes(coco_dets) if coco_dets else None
        if dt is not None:
            E = COCOeval_faster(gt, dt, "bbox", print_function=lambda *a, **k: None)
            E.params.imgIds = [im["id"] for im in images]
            E.evaluate(); E.accumulate(); E.summarize()
            out["coco_mAP_50_95"] = round(float(E.stats[0]), 3)
            out["coco_mAP_50"] = round(float(E.stats[1]), 3)
    except Exception as e:  # le tableau P/R reste valable sans le mAP
        out["coco_erreur"] = repr(e)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--ann", type=Path, required=True)
    ap.add_argument("--img", type=Path, required=True)
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = evaluate(DFineOnnx(a.onnx), a.ann, a.img, a.score, a.limit)
    res.update({"onnx": str(a.onnx.name), "onnx_sha256": sha256(a.onnx), "annotations": str(a.ann.name)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "par_classe"}, ensure_ascii=False))
    for k, v in res["par_classe"].items():
        print(f"{k:14s} P={v['precision']:.2f} R={v['rappel']:.2f} ({v['objets']} objets)")


if __name__ == "__main__":
    main()

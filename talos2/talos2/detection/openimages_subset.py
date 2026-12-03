"""Télécharge un sous-ensemble d'Open Images V7 (boîtes englobantes) et l'écrit au format COCO.

Licences (lues le 2026-12-03, https://storage.googleapis.com/openimages/web/factsfigures_v7.html) :
annotations CC BY 4.0 (Google LLC) ; images listées par Open Images comme CC BY 2.0 (auteur dans le manifeste).

    python -m talos2.detection.openimages_subset --out ../data/openimages --train-cap 3000 --eval-cap 600

Reproductible : la sélection des images est déterministe (tri par ImageID haché avec --seed).
Sorties : images redimensionnées (côté max 800 px), ``{split}.json`` (COCO), ``manifest_{split}.csv``
(ImageID, licence, auteur, URL d'origine) pour les crédits. Les fichiers restent hors git.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["Handgun", "Rifle", "Shotgun", "Weapon", "Knife", "Person", "Helmet", "Backpack",
           "Suitcase", "Mobile phone", "Laptop"]

GCS = "https://storage.googleapis.com/openimages"
META = {
    "classes": f"{GCS}/v7/oidv7-class-descriptions-boxable.csv",
    "train_boxes": f"{GCS}/v6/oidv6-train-annotations-bbox.csv",
    "validation_boxes": f"{GCS}/v5/validation-annotations-bbox.csv",
    "test_boxes": f"{GCS}/v5/test-annotations-bbox.csv",
    "train_info": f"{GCS}/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation_info": f"{GCS}/2018_04/validation/validation-images-with-rotation.csv",
    "test_info": f"{GCS}/2018_04/test/test-images-with-rotation.csv",
}
IMG_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
MAX_SIDE = 800


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"téléchargement {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    return dest


def select(boxes_csv: Path, mids: dict[str, int], cap: int, seed: int):
    """Retourne {image_id: [(cat, xmin, ymin, xmax, ymax, flags)]} limité à ``cap`` images par classe."""
    per_image: dict[str, list] = defaultdict(list)
    with open(boxes_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = mids.get(row["LabelName"])
            if cat is None:
                continue
            per_image[row["ImageID"]].append((cat, float(row["XMin"]), float(row["YMin"]), float(row["XMax"]),
                                              float(row["YMax"]), int(row["IsGroupOf"]), int(row["IsDepiction"])))

    def key(i: str) -> str:
        return hashlib.sha1(f"{seed}:{i}".encode()).hexdigest()

    # Classes rares d'abord : une image qui contient une arme est gardée avant de remplir « Person ».
    counts = defaultdict(int)
    for anns in per_image.values():
        for c in {a[0] for a in anns}:
            counts[c] += 1
    chosen: set[str] = set()
    taken = defaultdict(int)
    for cat in sorted(counts, key=counts.get):
        imgs = sorted((i for i, a in per_image.items() if any(x[0] == cat for x in a)), key=key)
        for i in imgs:
            if taken[cat] >= cap:
                break
            if i in chosen:
                taken[cat] += 1
                continue
            chosen.add(i)
            for c in {a[0] for a in per_image[i]}:
                taken[c] += 1
    log(f"{boxes_csv.name}: {len(chosen)} images ; images disponibles par classe {dict(counts)}")
    return {i: per_image[i] for i in sorted(chosen)}


def read_info(info_csv: Path, wanted: set[str]) -> dict[str, dict]:
    out = {}
    with open(info_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["ImageID"] in wanted:
                out[row["ImageID"]] = row
    return out


def download_image(split: str, image_id: str, dest: Path) -> tuple[int, int] | None:
    if dest.exists():
        im = cv2.imread(str(dest))
        if im is not None:
            return im.shape[1], im.shape[0]
    for attempt in range(3):
        try:
            with urllib.request.urlopen(IMG_URL.format(split=split, image_id=image_id), timeout=60) as r:
                data = r.read()
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                return None
            h, w = im.shape[:2]
            s = MAX_SIDE / max(h, w)
            if s < 1:
                im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dest), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            return im.shape[1], im.shape[0]
        except Exception:  # réseau : on réessaie
            time.sleep(1 + attempt)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("../data/openimages"))
    ap.add_argument("--train-cap", type=int, default=3000)
    ap.add_argument("--eval-cap", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--splits", default="validation,test,train")
    ap.add_argument("--classes", default=",".join(CLASSES), help="noms Open Images séparés par des virgules")
    ap.add_argument("--meta", type=Path, default=None, help="dossier des CSV Open Images déjà téléchargés (défaut <out>/meta)")
    a = ap.parse_args(argv)
    classes = [c.strip() for c in a.classes.split(",") if c.strip()]
    meta = a.meta or a.out / "meta"
    meta.mkdir(parents=True, exist_ok=True)

    names = {}
    with open(fetch(META["classes"], meta / "classes.csv"), newline="", encoding="utf-8") as f:
        for mid, name in csv.reader(f):
            names[name] = mid
    mids = {names[c]: k for k, c in enumerate(classes)}

    for split in a.splits.split(","):
        boxes = fetch(META[f"{split}_boxes"], meta / f"{split}_boxes.csv")
        info_csv = fetch(META[f"{split}_info"], meta / f"{split}_info.csv")
        sel = select(boxes, mids, a.train_cap if split == "train" else a.eval_cap, a.seed)
        info = read_info(info_csv, set(sel))
        img_dir = a.out / "images" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        sizes: dict[str, tuple[int, int]] = {}
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(download_image, split, i, img_dir / f"{i}.jpg"): i for i in sel}
            for n, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                if r:
                    sizes[futs[fu]] = r
                if n % 500 == 0:
                    log(f"{split}: {n}/{len(sel)} images ({n / (time.time() - t0):.1f}/s)")
        coco = {"images": [], "annotations": [],
                "categories": [{"id": k, "name": c} for k, c in enumerate(classes)],
                "info": {"description": "Open Images V7 subset (TALOS)", "license": "annotations CC BY 4.0; images CC BY 2.0"}}
        aid = 0
        with open(a.out / f"manifest_{split}.csv", "w", newline="", encoding="utf-8") as mf:
            w = csv.writer(mf)
            w.writerow(["ImageID", "License", "Author", "AuthorProfileURL", "OriginalLandingURL"])
            for iid, (wd, ht) in sorted(sizes.items()):
                inf = info.get(iid, {})
                w.writerow([iid, inf.get("License", ""), inf.get("Author", ""), inf.get("AuthorProfileURL", ""),
                            inf.get("OriginalLandingURL", "")])
                img_id = len(coco["images"])
                coco["images"].append({"id": img_id, "file_name": f"{split}/{iid}.jpg", "width": wd, "height": ht})
                for cat, x0, y0, x1, y1, grp, dep in sel[iid]:
                    bw, bh = (x1 - x0) * wd, (y1 - y0) * ht
                    coco["annotations"].append({"id": aid, "image_id": img_id, "category_id": cat,
                                                "bbox": [x0 * wd, y0 * ht, bw, bh], "area": bw * bh,
                                                "iscrowd": grp, "is_depiction": dep})
                    aid += 1
        (a.out / f"{split}.json").write_text(json.dumps(coco))
        per_cls = defaultdict(int)
        for an in coco["annotations"]:
            per_cls[classes[an["category_id"]]] += 1
        log(f"{split}: {len(coco['images'])} images, {aid} boîtes, par classe {dict(per_cls)}, "
            f"{len(sel) - len(sizes)} échecs")
    return 0


if __name__ == "__main__":
    sys.exit(main())

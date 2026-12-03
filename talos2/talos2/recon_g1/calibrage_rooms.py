"""Calibre la largeur de passage hors ligne sur des captures LiDAR disjointes.

Le plan est utilise exclusivement pour l'evaluation ; la segmentation ne voit
que les cellules libres. Le choix n'est pas applique automatiquement.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .building import FIXED
from .eval_lidar_rooms import evaluate_snapshot
from .explore import GridMap


def evaluate_files(folder, width):
    paths = sorted(folder.glob("carte_*.npz"))
    if not paths:
        raise ValueError(f"aucune carte dans {folder}")
    fence = GridMap(FIXED.W, FIXED.H).fence
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            free, seen = data["free"].copy(), data["seen"].copy()
        if free.shape != fence.shape or seen.shape != fence.shape:
            raise ValueError(f"dimensions inattendues : {path}")
        grid = SimpleNamespace(shape=free.shape, free=lambda: free, fence=fence, seen=seen)
        _, stats = evaluate_snapshot(grid, FIXED, doorway_width=width)
        stats["file"] = path.name
        rows.append(stats)
    return rows


def score(rows):
    # ASSUMPTION : 2 points de penalite par region de trop ou manquante.
    # Ce score guide une exploration de parametres ; il ne valide pas les portes.
    return float(np.mean([r["matched_fraction_known_free"] - .02 * abs(
        r["segmented_regions"] - r["reference_rooms_with_known_free"]) for r in rows]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/recon_g1_pieces/calibrage.json"))
    a = p.parse_args()
    if a.train.resolve() == a.validation.resolve():
        p.error("les dossiers d'entrainement et de validation doivent etre differents")
    widths = [1.0, 1.2, 1.4, 1.6, 1.8]
    training = {}
    for width in widths:
        rows = evaluate_files(a.train, width)
        training[str(width)] = {"score": score(rows), "snapshots": rows}
        print(f"entrainement largeur={width}: score={score(rows):.4f}", flush=True)
    chosen = max(widths, key=lambda w: training[str(w)]["score"])
    validation = {}
    for width in sorted({1.4, chosen}):
        rows = evaluate_files(a.validation, width)
        validation[str(width)] = {"score": score(rows), "snapshots": rows}
        print(f"validation largeur={width}: score={score(rows):.4f}", flush=True)
    output = {"widths_m": widths, "train_directory": str(a.train), "validation_directory": str(a.validation),
              "objective": "mean(matched_fraction - 0.02 * absolute_region_count_error)",
              "training": training, "selected_width_m": chosen, "validation": validation,
              "limitations": "Plan fixe, cartes partielles, pose vraie. Ne valide ni portes ni stabilite temporelle."}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

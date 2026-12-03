"""Evaluation sur cartes ideales des plans (sans mobilier ni exploration partielle).

python -m talos2.recon_g1.eval_rooms --out results/rooms
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .building import FIXED, WALL_T, _wall_segments
from . import housegen
from unittest.mock import patch
from .rooms import segment_free


def evaluate(plan, resolution=.1):
    origin = np.array([-1., -1.])
    shape = (round((plan.W + 2) / resolution), round((plan.H + 2) / resolution))
    x, y = np.meshgrid(origin[0] + (np.arange(shape[0]) + .5) * resolution,
                       origin[1] + (np.arange(shape[1]) + .5) * resolution, indexing='ij')
    free = (x > 0) & (x < plan.W) & (y > 0) & (y < plan.H)
    for x0, y0, x1, y1, doors in plan.walls:
        for center, half, direction in _wall_segments(x0, y0, x1, y1, doors):
            along = (x - center[0]) * direction[0] + (y - center[1]) * direction[1]
            across = (x - center[0]) * -direction[1] + (y - center[1]) * direction[0]
            free &= ~((abs(along) <= half) & (abs(across) <= WALL_T / 2))
    truth = np.zeros(shape, int)
    for i, rect in enumerate(plan.rooms.values(), 1):
        x0, y0, x1, y1 = rect
        truth[(x >= x0) & (x < x1) & (y >= y0) & (y < y1) & free] = i
    result = segment_free(free, resolution, origin)
    matrix = np.zeros((len(plan.rooms), len(result.rooms)), int)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            matrix[i, j] = np.count_nonzero((truth == i + 1) & (result.labels == j + 1))
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    valid = np.count_nonzero(truth)
    return result, {'reference_rooms': len(plan.rooms), 'detected_rooms': len(result.rooms),
                    'detected_doors': len(result.doors), 'matched_area_fraction': float(matrix[rows, cols].sum() / valid) if valid else 0,
                    'evaluated_free_cells': int(valid)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/rooms'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    results = {}
    # Le mobilier ne figure pas sur ces cartes ideales. Evite de telecharger
    # des modeles 3D : la geometrie de random_plan reste inchangee.
    with patch.object(housegen, '_furnish'):
        plans = [(f'maison_{i:02}', housegen.random_plan(i)) for i in range(12)]
    for name, plan in [('fixe', FIXED)] + plans:
        segmentation, stats = evaluate(plan)
        results[name] = stats
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(np.ma.masked_equal(segmentation.labels.T, 0), origin='lower', interpolation='nearest', cmap='nipy_spectral')
        ax.set_title(f"{name} : {stats['detected_rooms']} pièces / {stats['reference_rooms']} référence")
        fig.tight_layout()
        fig.savefig(args.out / f'{name}.png', dpi=120)
        plt.close(fig)
    (args.out / 'evaluation.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()

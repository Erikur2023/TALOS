"""Construit les pieces et la carte 2D a partir des sorties de mission.

python -m talos2.recon_g1.pieces DOSSIER/seed_N
Les noms semantiques du plan ne servent jamais a attribuer une detection.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from .rooms import segment_grid


def load_grid(path):
    with np.load(path, allow_pickle=False) as data:
        free = np.asarray(data['free'], dtype=bool)
        occupied = np.asarray(data['occupied'], dtype=bool)
        seen = np.asarray(data['seen'], dtype=bool)
        resolution = float(np.asarray(data['resolution']).item())
        origin = np.asarray(data['origine'], dtype=float)
        pose = str(np.asarray(data['pose']).item())
        reference = np.asarray(data['reference_libre'], dtype=bool) if 'reference_libre' in data else None
    if (free.ndim != 2 or not free.size or occupied.shape != free.shape or seen.shape != free.shape
            or not np.isfinite(resolution) or resolution <= 0 or origin.shape != (2,)
            or not np.all(np.isfinite(origin)) or pose not in ('slam', 'vrai')
            or np.any(free & occupied) or (reference is not None and reference.shape != free.shape)):
        raise ValueError('grille.npz : dimensions, repere ou masques invalides')
    return SimpleNamespace(free=lambda: free, occupied=occupied, seen=seen,
                           resolution=resolution, origin=origin, pose=pose, reference_libre=reference)


def merge_small(labels, resolution, min_area=2.0):
    """Fusionne un fragment avec son voisin de plus longue frontiere libre.

    Les composantes sans voisin restent distinctes : aucune traversée d'inconnu
    ou de mur. La limite de 2 m² peut aussi fusionner une vraie petite piece.
    """
    labels = labels.copy()
    while True:
        ids, counts = np.unique(labels[labels > 0], return_counts=True)
        small = sorted((int(count), int(label)) for label, count in zip(ids, counts)
                       if count * resolution ** 2 < min_area)
        changed = False
        for _, label in small:
            mask = labels == label
            if not np.any(mask):
                continue
            neighbors = []
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = np.nonzero(mask)
                x, y = x + dx, y + dy
                valid = (x >= 0) & (x < labels.shape[0]) & (y >= 0) & (y < labels.shape[1])
                neighbors.extend(labels[x[valid], y[valid]].tolist())
            choices = np.asarray([n for n in neighbors if n > 0 and n != label], dtype=int)
            if choices.size:
                neighbors_id, border = np.unique(choices, return_counts=True)
                labels[mask] = int(neighbors_id[np.argmax(border)])
                changed = True
                break
        if not changed:
            break
    result = np.zeros_like(labels)
    for new_id, old_id in enumerate(np.unique(labels[labels > 0]), 1):
        result[labels == old_id] = new_id
    return result


def nearest_room(labels, point, origin, resolution, max_distance=.3):
    try:
        xy = np.asarray(point, dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            return None
        cell = np.floor((xy - origin) / resolution).astype(int)
    except (ValueError, TypeError, OverflowError):
        return None
    if np.all(cell >= 0) and np.all(cell < labels.shape) and labels[tuple(cell)] > 0:
        return int(labels[tuple(cell)])
    # Une detection situee sur un obstacle peut etre affectee au bord libre
    # proche ; une egalite entre pieces reste indeterminee.
    cells = np.argwhere(labels > 0)
    if not len(cells):
        return None
    centers = origin + (cells + .5) * resolution
    distances = np.linalg.norm(centers - xy, axis=1)
    minimum = float(distances.min())
    if minimum > max_distance:
        return None
    nearest = np.unique(labels[tuple(cells[np.isclose(distances, minimum, atol=1e-8)].T)])
    return int(nearest[0]) if len(nearest) == 1 else None


def omit_small_isolates(labels, resolution, origin, min_area=2.0):
    """Ne compte pas comme pieces les fragments trop petits et sans voisin.

    Leurs cellules sont marquees indeterminees et leurs surfaces enregistrees.
    Ce filtre peut omettre de vraies petites pieces ; il est explicite.
    """
    result = labels.copy()
    omitted = []
    for label in np.unique(labels[labels > 0]):
        cells = np.argwhere(labels == label)
        area = len(cells) * resolution ** 2
        if area < min_area:
            center = origin + (cells.mean(axis=0) + .5) * resolution
            omitted.append({'surface_m2': round(float(area), 3), 'centre': center.tolist()})
            result[labels == label] = 0
    remapped = np.zeros_like(labels)
    for new_id, old_id in enumerate(np.unique(result[result > 0]), 1):
        remapped[result == old_id] = new_id
    return remapped, omitted


def extract_objects(detections):
    objects = []
    for group in detections.get('objets_par_piece', {}).values():
        if isinstance(group, list):
            objects.extend(obj for obj in group if isinstance(obj, dict))
    return objects


def describe(labels, grid, objects):
    res, origin = grid.resolution, grid.origin
    regions = []
    for label in np.unique(labels[labels > 0]):
        cells = np.argwhere(labels == label)
        lo = origin + cells.min(axis=0) * res
        hi = origin + (cells.max(axis=0) + 1) * res
        center = origin + (cells.mean(axis=0) + .5) * res
        regions.append({'id': int(label), 'nom': f'pièce {label}', 'surface_m2': round(float(len(cells)*res**2), 3),
                        'centre': center.tolist(), 'boite': [*lo.tolist(), *hi.tolist()], 'objets': [],
                        'vue_pct': round(float(100 * grid.seen[labels == label].mean()), 1),
                        'detections_sans_image': []})
    by_id = {r['id']: r for r in regions}
    unassigned = []
    for obj in objects:
        label = nearest_room(labels, (obj.get('x'), obj.get('y')), origin, res)
        if label is None:
            unassigned.append(obj)
        elif obj.get('image'):
            by_id[label]['objets'].append(obj['image'])
        else:
            by_id[label]['detections_sans_image'].append(obj)
    # Les passages sont des interfaces connexes entre regions apres fusion.
    pairs = {}
    for dx, dy in ((1, 0), (0, 1)):
        left = labels[:labels.shape[0]-dx or None, :labels.shape[1]-dy or None]
        right = labels[dx:, dy:]
        x, y = np.nonzero((left > 0) & (right > 0) & (left != right))
        for i, j in zip(x, y):
            pair = tuple(sorted((int(left[i, j]), int(right[i, j]))))
            pairs.setdefault(pair, []).append((int(i), int(j)))
    passages = []
    for pair, points in sorted(pairs.items()):
        mask = np.zeros(labels.shape, bool)
        for p in points: mask[p] = True
        groups, n = ndimage.label(mask, ndimage.generate_binary_structure(2, 2))
        for i in range(1, n + 1):
            cells = np.argwhere(groups == i)
            center = origin + (cells.mean(axis=0) + .5) * res
            passages.append({'entre': list(pair), 'centre': center.tolist(), 'largeur_m': round(len(cells)*res, 3)})
    # Une surface seule ne suffit pas : la carte LiDAR peut voir hors maison.
    # Le masque de reference optionnel ne sert qu'a la mesure du rapport.
    reference = getattr(grid, 'reference_libre', None)
    seen_area = float(np.count_nonzero(grid.seen & grid.free()) * res**2)
    coverage = (round(100 * np.count_nonzero(grid.seen & reference) / reference.sum(), 1)
                if reference is not None and reference.any() else None)
    return {'pieces': regions, 'passages': passages, 'couverture_pct': coverage,
            'couverture_sol_connu_pct': round(100 * seen_area / (grid.free().sum()*res**2), 1)
            if grid.free().any() else None,
            'objets_non_attribues': unassigned,
            'methode': 'rooms.segment_grid largeur 1,2 m ; fusion fragments adjacents < 2 m² ; '
                       'fragments isolés < 2 m² non comptés ; '
                       'affectation bord libre ≤ 0,3 m si non ambiguë',
            'limites': ['comptage des scans absent du format : aucun filtrage par nombre de scans',
                        'attribution près du bord sans garantie de visibilité à travers les obstacles',
                        'masque libre de référence absent' if reference is None else 'masque libre de référence utilisé pour la couverture seulement']}


def draw_map(output, labels, grid, description, detections, trajectory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    extent = [grid.origin[0], grid.origin[0] + labels.shape[0]*grid.resolution,
              grid.origin[1], grid.origin[1] + labels.shape[1]*grid.resolution]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(np.ma.masked_equal(labels.T, 0), origin='lower', extent=extent, interpolation='nearest', cmap='tab20')
    ax.imshow(np.ma.masked_where(~grid.occupied.T, grid.occupied.T), origin='lower', extent=extent, cmap='Greys', alpha=.65)
    for region in description['pieces']:
        ax.text(*region['centre'], str(region['id']), ha='center', va='center', weight='bold', color='black',
                bbox={'facecolor':'white', 'alpha':.7, 'edgecolor':'none'})
    for door in description['passages']:
        ax.plot(*door['centre'], 'kx', ms=6)
    if len(trajectory):
        ax.plot(trajectory[:, 0], trajectory[:, 1], '-', color='#1763c0', lw=1.2, label='trajectoire')
    points = []
    for obj in detections:
        try:
            xy = np.asarray([obj.get('x'), obj.get('y')], float)
            if np.all(np.isfinite(xy)): points.append(xy)
        except (TypeError, ValueError):
            pass
    if points:
        pts = np.asarray(points)
        ax.scatter(pts[:, 0], pts[:, 1], s=20, c='#c03c22', label='objets')
    ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title('Pièces estimées, passages candidats et objets')
    if len(trajectory) or points: ax.legend(loc='best')
    fig.tight_layout(); fig.savefig(output, dpi=120); plt.close(fig)


def process(folder):
    folder = Path(folder)
    grid = load_grid(folder / 'grille.npz')
    data = json.loads((folder / 'detections.json').read_text(encoding='utf-8'))
    seg = segment_grid(grid, resolution=grid.resolution, origin=grid.origin, doorway_width=1.2)
    labels = merge_small(seg.labels, grid.resolution)
    labels, omitted = omit_small_isolates(labels, grid.resolution, grid.origin)
    objects = extract_objects(data)
    description = describe(labels, grid, objects)
    description['fragments_isoles_non_comptes'] = omitted
    description['limites'].append('fragments isolés de moins de 2 m² non comptés : de petites pièces réelles peuvent être omises')
    trajectory = []
    traj_path = folder / 'trajectoire.npz'
    if traj_path.exists():
        with np.load(traj_path, allow_pickle=False) as t:
            trajectory = np.asarray(t['est'], float)
    elif grid.pose == 'slam':
        trajectory = np.asarray(data.get('trajectoire_estimee', []), float)
    else:
        trajectory = np.asarray(data.get('trajectoire', []), float)
    if trajectory.ndim != 2 or trajectory.shape[1] < 2:
        trajectory = np.empty((0, 2))
    (folder / 'pieces.json').write_text(json.dumps(description, ensure_ascii=False, indent=2), encoding='utf-8')
    draw_map(folder / 'pieces.png', labels, grid, description, objects, trajectory)
    return description


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mission', type=Path)
    args = parser.parse_args()
    result = process(args.mission)
    print(f"{len(result['pieces'])} pièces, {len(result['passages'])} passages candidats")


if __name__ == '__main__':
    main()

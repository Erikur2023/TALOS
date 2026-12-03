"""Segmentation explicable d'une grille d'occupation en pieces et passages.

Les axes de la grille suivent GridMap : premier indice x, second indice y.
Les zones inconnues sont traitees comme obstacles, jamais comme sol libre.
"""
from dataclasses import dataclass
import heapq
import numpy as np
from scipy import ndimage


@dataclass
class Segmentation:
    labels: np.ndarray
    rooms: list
    doors: list


def segment_free(free, resolution=0.1, origin=(-1.0, -1.0), doorway_width=1.4):
    """Segmente un masque libre avec erosion des passages puis propagation geodesique.

    Les pieces qui ne possedent pas de noyau apres erosion restent segmentees par
    composante. Une largeur seuil ne garantit pas la detection de toutes les portes.
    """
    free = np.asarray(free, dtype=bool)
    if free.ndim != 2 or resolution <= 0 or doorway_width <= 0:
        raise ValueError('grille 2D et dimensions positives requises')
    padded = np.pad(free, 1, constant_values=False)
    distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1] * resolution
    core = free & (distance > doorway_width / 2)
    structure = ndimage.generate_binary_structure(2, 1)
    seeds, count = ndimage.label(core, structure)
    components, ncomponents = ndimage.label(free, structure)
    # Conserver aussi les couloirs et petites zones sans noyau.
    for component in range(1, ncomponents + 1):
        mask = components == component
        if not np.any(seeds[mask]):
            count += 1
            seeds[mask] = count
    labels = seeds.copy()
    costs = np.full(free.shape, np.inf)
    costs[seeds > 0] = 0
    queue = [(0.0, int(seeds[x, y]), int(x), int(y)) for x, y in np.argwhere(seeds > 0)]
    heapq.heapify(queue)
    while queue:
        cost, label, x, y = heapq.heappop(queue)
        if cost != costs[x, y] or label != labels[x, y]:
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = x + dx, y + dy
            if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] and free[a, b]:
                new = cost + 1
                if new < costs[a, b]:
                    costs[a, b], labels[a, b] = new, label
                    heapq.heappush(queue, (new, label, a, b))
    rooms = []
    for label in range(1, count + 1):
        coords = np.argwhere(labels == label)
        center = np.asarray(origin) + (coords.mean(axis=0) + .5) * resolution
        rooms.append({'id': label, 'area_m2': float(len(coords) * resolution ** 2),
                      'center_m': center.tolist()})
    # Les interfaces connexes entre deux etiquettes sont des passages candidats.
    pairs = {}
    for dx, dy in ((1, 0), (0, 1)):
        for x, y in np.argwhere((labels > 0) & (distance <= doorway_width / 2 + resolution)):
            a, b = x + dx, y + dy
            if a >= free.shape[0] or b >= free.shape[1]:
                continue
            p, q = int(labels[x, y]), int(labels[a, b])
            if q > 0 and p != q:
                pairs.setdefault(tuple(sorted((p, q))), set()).add((int(x), int(y)))
    doors = []
    for pair, points in sorted(pairs.items()):
        mask = np.zeros(free.shape, bool)
        for point in points:
            mask[point] = True
        groups, n = ndimage.label(mask, ndimage.generate_binary_structure(2, 2))
        for g in range(1, n + 1):
            coords = np.argwhere(groups == g)
            center = np.asarray(origin) + (coords.mean(axis=0) + .5) * resolution
            doors.append({'rooms': list(pair), 'center_m': center.tolist(),
                          'width_m': float(2 * np.max(distance[groups == g]))})
    return Segmentation(labels, rooms, doors)


def segment_grid(grid, resolution=0.1, origin=(-1.0, -1.0), doorway_width=1.4):
    """Accepte GridMap sans importer MuJoCo ; seules ses cellules libres sont utilisees."""
    return segment_free(grid.free(), resolution, origin, doorway_width)

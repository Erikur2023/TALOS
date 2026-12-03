"""Carte d'occupation LiDAR, couverture camera et exploration par frontieres (pas de plan du batiment).

LiDAR : 5 nappes horizontales (0,2 a 1,3 m du sol, 360 rayons, 8 m) tirees avec mj_multiRay depuis le pelvis, sur les
groupes des murs, du mobilier et de ses boites de collision (le robot n'est dans aucun des deux). ASSUMPTION : imite le Livox MID-360 de la
tete du G1 par quelques nappes ; pose = pose vraie du simulateur par defaut, ou pose estimee par l'odometrie LiDAR
(slam.py, option --pose slam de mission.py) : les mesures sont alors reportees dans la carte a la pose estimee.

Emprise : seul le contour exterieur du batiment est donne (pas le plan interieur) ; cibles et chemins y restent.
Exploration : une cellule libre atteignable est une cible si elle borde l'inconnu (frontiere LiDAR) ou si la camera
ne l'a pas encore vue (couverture : cellules traversees par les rayons LiDAR dans le champ horizontal de la camera,
a moins de SEEN_RANGE). On va vers le groupe de cibles le plus proche (Dijkstra sur la carte gonflee, scipy), puis
on tourne sur place pour regarder autour tant qu'il reste des cibles proches. Fin : plus de cible atteignable."""
import mujoco
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .building import CAM_FOVY, CAM_H, CAM_W, G_COL, G_VIS

RES = 0.1
ORIGIN = np.array([-1.0, -1.0])
LAYERS = (0.2, 0.45, 0.7, 0.95, 1.3)
N_RAYS, RANGE = 360, 8.0
ROBOT_R = 0.42                     # gonflage des obstacles (demi-largeur G1 + marge)
SEEN_RANGE = 4.0                   # au-dela, YOLOX rate les petits objets (mesure sur les rendus de test)
HFOV = 2 * np.arctan(np.tan(np.deg2rad(CAM_FOVY) / 2) * CAM_W / CAM_H)


def to_cell(xy):
    ij = np.floor((np.asarray(xy) - ORIGIN) / RES).astype(int)
    return ij


def to_xy(ij):
    return ORIGIN + (np.asarray(ij) + 0.5) * RES


class GridMap:
    def __init__(self, W, H):
        """Grille couvrant l'emprise W x H du batiment + 1 m de marge (18 x 14 m pour le plan fixe)."""
        self.shape = SHAPE = (int(round((W + 2.0) / RES)), int(round((H + 2.0) / RES)))
        self.hits = np.zeros(self.shape, np.int32)
        self.passes = np.zeros(self.shape, np.int32)
        self.seen = np.zeros(self.shape, bool)
        self.blocked = np.zeros(self.shape, bool)        # zones de cibles abandonnees (robot bloque)
        # emprise de la mission : contour exterieur du batiment (connu de l'exterieur : vue aerienne, cadastre).
        # Seul ce contour est donne au robot ; ni les murs interieurs, ni les pieces, ni les objets.
        ii, jj = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij")
        c = to_xy(np.stack([ii, jj], -1))
        self.fence = (c[..., 0] > 0.05) & (c[..., 0] < W - 0.05) & (c[..., 1] > 0.05) & (c[..., 1] < H - 0.05)
        self.ang = np.linspace(-np.pi, np.pi, N_RAYS, endpoint=False)
        self.gg = np.zeros(6, np.uint8)
        self.gg[G_VIS] = 1
        self.gg[G_COL] = 1             # boites de collision du mobilier : le capteur voit ce que la physique bloque
        self.gid = np.zeros(N_RAYS, np.int32)
        self.dist = np.zeros(N_RAYS)
        self.steps = np.arange(0.0, RANGE, RES / 2)

    def _inside(self, ij):
        return (ij[..., 0] >= 0) & (ij[..., 0] < self.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < self.shape[1])

    def scan(self, m, d, x, y, yaw, est=None):
        """Integre un tour LiDAR (toutes les nappes) et la couverture camera.

        x, y, yaw : pose vraie du capteur (les rayons partent de la ou est le robot dans la simulation).
        est : pose estimee (x, y, cap) a laquelle les mesures sont reportees dans la carte (--pose slam) ;
        None = pose vraie (comportement d'origine)."""
        vec = np.c_[np.cos(yaw + self.ang), np.sin(yaw + self.ang), np.zeros(N_RAYS)].ravel()
        cam_mask = np.abs(self.ang) < HFOV / 2
        ox, oy = x, y
        if est is not None:
            x, y, yaw = est
        for z in LAYERS:
            mujoco.mj_multiRay(m, d, np.array([ox, oy, z]), vec, self.gg, 1, -1, self.gid, self.dist, None, N_RAYS, RANGE)
            r = np.where(self.dist < 0, RANGE, np.minimum(self.dist, RANGE))
            ca, sa = np.cos(yaw + self.ang), np.sin(yaw + self.ang)
            t = self.steps[None, :]
            free = t < (r[:, None] - RES * 0.7)
            px = x + ca[:, None] * t
            py = y + sa[:, None] * t
            ij = to_cell(np.stack([px, py], -1))
            ok = free & self._inside(ij)
            flat = np.unique(np.ravel_multi_index((ij[ok][:, 0], ij[ok][:, 1]), self.shape))
            self.passes.ravel()[flat] += 1
            hit = r < RANGE
            hij = to_cell(np.c_[x + ca * (r + 0.03), y + sa * (r + 0.03)])
            okh = hit & self._inside(hij)
            np.add.at(self.hits, (hij[okh, 0], hij[okh, 1]), 1)
            if abs(z - 0.45) < 1e-6:                 # couverture camera (nappe basse : voit le mobilier)
                vis = (free | (t < r[:, None] + RES)) & (t < SEEN_RANGE) & cam_mask[:, None] & self._inside(ij)
                self.seen[ij[vis][:, 0], ij[vis][:, 1]] = True

    # --- etats derives ---
    def occupied(self):
        return (self.hits > 0) & (self.hits >= 0.25 * self.passes)

    def known(self):
        return (self.hits + self.passes) > 0

    def free(self):
        return self.known() & ~self.occupied()

    def clearance(self):
        occ = self.occupied()
        return ndimage.distance_transform_edt(~occ) * RES

    def plan_graph(self, start_xy):
        """Distances (m, ponderees par la proximite des obstacles) et predecesseurs depuis start_xy."""
        clear = self.clearance()
        trav = self.free() & (clear > ROBOT_R) & self.fence
        s = to_cell(start_xy)
        if not self._inside(s) or not trav[tuple(s)]:      # robot colle a un obstacle : partir de la cellule libre proche
            cand = np.argwhere(trav)
            if len(cand) == 0:
                return None
            s = cand[np.argmin(np.sum((cand - s) ** 2, 1))]
        cost = 1.0 + 2.0 * np.clip((0.9 - clear) / 0.55, 0, 1)
        idx = np.full(self.shape, -1, np.int64)
        cells = np.argwhere(trav)
        idx[trav] = np.arange(len(cells))
        rows, cols, w = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            a = cells
            b = a + [di, dj]
            ok = self._inside(b)
            a, b = a[ok], b[ok]
            ok = trav[b[:, 0], b[:, 1]]
            if di and dj:            # diagonale : pas de coin coupe
                ok &= trav[a[:, 0] + di, a[:, 1]] & trav[a[:, 0], a[:, 1] + dj]
            a, b = a[ok], b[ok]
            L = RES * np.hypot(di, dj)
            ww = L * 0.5 * (cost[a[:, 0], a[:, 1]] + cost[b[:, 0], b[:, 1]])
            ia, ib = idx[a[:, 0], a[:, 1]], idx[b[:, 0], b[:, 1]]
            rows += [ia, ib]; cols += [ib, ia]; w += [ww, ww]
        n = len(cells)
        G = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        dist, pred = dijkstra(G, indices=int(idx[tuple(s)]), return_predecessors=True)
        D = np.full(self.shape, np.inf)
        D[trav] = dist
        return {"D": D, "pred": pred, "idx": idx, "cells": cells, "trav": trav}

    def targets(self, g):
        """Cellules atteignables a moins de 0,6 m d'une frontiere LiDAR ou d'une cellule libre non vue par la camera."""
        reach = np.isfinite(g["D"])
        frontier = ndimage.binary_dilation(~self.known(), structure=np.ones((3, 3))) & self.free()
        want = (frontier | (self.free() & ~self.seen)) & ~self.blocked & self.fence
        return reach & ndimage.binary_dilation(want, iterations=6) & ~self.blocked

    def choose_goal(self, g, robot_xy, min_cells=15):
        T = self.targets(g)
        lab, n = ndimage.label(T, structure=np.ones((3, 3)))
        best = None
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            if len(cells) < min_cells:
                continue
            c = cells.mean(0)
            dd = g["D"][cells[:, 0], cells[:, 1]]
            score = dd + RES * np.hypot(*(cells - c).T)
            j = int(np.argmin(score))
            if best is None or score[j] < best[0]:
                best = (float(score[j]), cells[j], len(cells))
        if best is None:
            return None
        return to_xy(best[1]), best[2]

    def path_to(self, g, goal_xy):
        gi = to_cell(goal_xy)
        if not g["trav"][tuple(gi)]:
            return None
        k = int(g["idx"][tuple(gi)])
        out = []
        while k >= 0:
            out.append(to_xy(g["cells"][k]))
            k = int(g["pred"][k])
        return np.array(out[::-1])

    def remaining_near(self, g, xy, radius):
        """Nombre de cellules cibles a moins de radius (decide la fin d'un tour sur place)."""
        T = self.targets(g)
        cells = np.argwhere(T)
        if len(cells) == 0:
            return 0
        return int(np.sum(np.hypot(*(to_xy(cells) - xy).T) < radius))

    def block_around(self, xy, radius=0.6):
        """Abandonne les cibles autour de xy (deja regardees au mieux, ou inaccessibles)."""
        ii, jj = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij")
        c = to_xy(np.stack([ii, jj], -1))
        self.blocked |= np.hypot(c[..., 0] - xy[0], c[..., 1] - xy[1]) < radius


def follow(path, x, y, yaw, lookahead=0.5, v_max=0.45, w_max=0.6):
    """Poursuite pure sur la polyligne : retourne (vx, wz)."""
    d = np.hypot(path[:, 0] - x, path[:, 1] - y)
    i = int(np.argmin(d))
    j = i
    while j < len(path) - 1 and np.hypot(path[j, 0] - x, path[j, 1] - y) < lookahead:
        j += 1
    tx, ty = path[j]
    e = (np.arctan2(ty - y, tx - x) - yaw + np.pi) % (2 * np.pi) - np.pi
    wz = float(np.clip(1.8 * e, -w_max, w_max))
    vx = 0.0 if abs(e) > 0.9 else float(v_max * np.cos(e) ** 2)
    return vx, wz

"""Carte LiDAR 3D dense pour l'IHM : vrais rayons tires dans la scene MuJoCo (sol, troncs, couronnes, rochers, decor).

Capteur : modele inspire du LiDAR Unitree L1 du Go2 (360 deg en azimut, 90 deg en vertical), ici 360 x 40 rayons
par balayage, portee 25 m, bruit 2 cm, 2 % de pertes (ASSUMPTION : cadence et resolution du L1 a verifier ; le
vrai L1 donne ~21 600 points/s, on tire ~14 400 rayons par balayage pour une carte lisible).

Les points sont places dans le repere ESTIME du robot (filtre particulaire) : comme sur le vrai robot, la carte
accumulee montre les erreurs de localisation (dedoublement des troncs si la position derive).
Chaque point est range dans une grille de 8 cm (un point par cellule) ; on garde la hauteur au-dessus du sol pour
la couleur. La verite de terrain (quel geom a ete touche) ne sert qu'a la couleur « sol / non sol »."""
import numpy as np
import mujoco

VOX = 0.08


class LidarMap:
    def __init__(self, n_az=360, n_el=40, el_min=-55.0, el_max=35.0, max_range=25.0, sigma=0.02, dropout=0.02,
                 mount_h=0.28, groups=(2, 3, 4)):
        az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
        el = np.radians(np.linspace(el_min, el_max, n_el))
        A, E = np.meshgrid(az, el)
        self.az, self.el = A.ravel(), E.ravel()
        self.n = self.az.size
        self.max_range, self.sigma, self.dropout, self.mount_h = max_range, sigma, dropout, mount_h
        self.gg = np.zeros(6, np.uint8)
        for g in groups:
            self.gg[g] = 1
        self.gid = np.zeros(self.n, np.int32)
        self.dist = np.zeros(self.n)
        self.seen = set()
        self.k = 0

    def scan(self, M, est, origin_xy, rng, data=None):
        """M : QuadMission ; est : (x, y, yaw) estime dans la tuile ; origin_xy : (x0, y0) de la tuile (repere global).
        Retourne la liste des nouveaux points [x, y, z, hauteur_sol, sol(0/1)] en repere global estime."""
        m, d = M.m, (data if data is not None else M.d)
        x, y, yaw = M.pose
        z = float(M.d.qpos[2]) + self.mount_h
        self.k += 1
        az = self.az + yaw + (self.k % 4) * (np.pi / 720)          # decalage d'un quart de pas a chaque balayage
        vec = np.c_[np.cos(self.el) * np.cos(az), np.cos(self.el) * np.sin(az), np.sin(self.el)]
        mujoco.mj_multiRay(m, d, np.array([x, y, z]), vec.ravel(), self.gg, 1, -1, self.gid, self.dist, None,
                           self.n, self.max_range)
        r = self.dist.copy()
        ok = (r > 0.3) & (rng.random(self.n) > self.dropout)
        if not ok.any():
            return []
        r = r[ok] + rng.normal(0, self.sigma, ok.sum())
        v = vec[ok]
        px, py, pz = x + v[:, 0] * r, y + v[:, 1] * r, z + v[:, 2] * r
        ground = (self.gid[ok] == m.geom("terrain").id).astype(np.int8)
        ex, ey, eyaw = est                                          # repere estime : rotation + translation
        c, s = np.cos(eyaw - yaw), np.sin(eyaw - yaw)
        dx, dy = px - x, py - y
        gx = ex + c * dx - s * dy + origin_xy[0]
        gy = ey + s * dx + c * dy + origin_xy[1]
        # un point par cellule de 8 cm (deja vue -> ignore), cles entieres vectorisees
        K = np.floor(np.c_[gx, gy, pz] / VOX).astype(np.int64)
        key = (K[:, 0] * 4_000_003 + K[:, 1]) * 100_003 + K[:, 2]
        key, first = np.unique(key, return_index=True)
        new = np.array([k not in self.seen for k in key.tolist()], bool)
        idx = first[new]
        self.seen.update(key[new].tolist())
        if not len(idx):
            return []
        hg = pz[idx] - np.asarray(_heights(M.w, px[idx], py[idx]))
        return np.round(np.c_[gx[idx], gy[idx], pz[idx], hg, ground[idx]], 2).tolist()


def _heights(w, xs, ys):
    try:                                                        # height_at vectorise si possible
        h = np.asarray(w.height_at(xs, ys), float)
        if h.shape == np.shape(xs):
            return h
    except Exception:
        pass
    return [float(w.height_at(a, b)) for a, b in zip(xs, ys)]


class LidarWorker:
    """Balayages en tache de fond, sur une copie MjData du monde (le robot est exclu des rayons par groupe de geoms,
    seuls ses pose et cap comptent) : la simulation n'attend jamais la carte (~1 s par balayage en scene presentation)."""
    def __init__(self, lmap, sink, lock):
        import threading
        self.lmap, self.sink, self.lock = lmap, sink, lock
        self.M = None
        self.est = None
        self.origin = (0.0, 0.0)
        self.stop = False
        self.rng = np.random.default_rng(7)
        threading.Thread(target=self._loop, daemon=True).start()

    def set_scene(self, M, origin_xy):
        d2 = mujoco.MjData(M.m)
        d2.qpos[:] = M.d.qpos
        mujoco.mj_forward(M.m, d2)
        self.d2, self.origin, self.M = d2, origin_xy, M

    def _loop(self):
        import time
        while not self.stop:
            M, est = self.M, self.est
            if M is None or est is None:
                time.sleep(0.2); continue
            try:
                pts = self.lmap.scan(M, est, self.origin, self.rng, data=self.d2)
                with self.lock:
                    self.sink.extend(pts)
            except Exception:
                time.sleep(1.0)
            time.sleep(0.05)

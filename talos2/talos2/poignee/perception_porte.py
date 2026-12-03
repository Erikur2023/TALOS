"""Perception de la porte par les capteurs du robot seulement (aucune position lue dans le simulateur).

Capteurs : caméra de profondeur de la tête (rendu profondeur MuJoCo, comme une D435) et LiDAR (rayons mj_multiRay
depuis le dessus de la tête, nappe horizontale). Tout est exprimé dans le repère du bassin du robot
(extrinsèques caméra / LiDAR connus par la cinématique du robot) ; la conversion vers le monde, quand elle sert
(cinématique inverse), utilise la même pose aller et retour et n'apporte donc aucune information sur la porte.

Algorithme (classique, sans apprentissage) :
1. Nuage de points profondeur (< 4 m), passé dans le repère bassin.
2. Plan de la porte / du mur : droite horizontale ajustée par RANSAC sur les impacts LiDAR (nappe 1,0 m) devant le
   robot, affinée par les points profondeur ; normale orientée vers le robot.
3. Béquille : points entre 2,5 et 9 cm devant le plan, à 0,75–1,25 m de haut ; plus grand amas allongé
   horizontalement (7–20 cm). Extrémité « axe » = bout de l'amas le plus proche du plan (col + rosace) ;
   direction axe -> bout = sens de la barre (vers les gonds).
4. Montants : bandes verticales de points 2–6 cm devant le plan entre 1,3 et 1,9 m de haut ; celui du côté où pointe
   la barre = montant côté gonds -> charnière estimée.
Sortie : axe de béquille, direction de barre, normale, côté de la béquille, charnière estimée, nombre de points.
"""
from __future__ import annotations

import cv2
import mujoco
import numpy as np
from scipy import ndimage


def _pose_bassin(m, d):
    """Repère « bassin redressé » : origine au bassin, axe z vertical, x = cap du robot. Seules l'inclinaison
    (roulis / tangage, mesurés par la centrale inertielle) et la cinématique servent à y exprimer les capteurs."""
    b = m.body("pelvis").id
    Rb = d.xmat[b].reshape(3, 3)
    yaw = np.arctan2(Rb[1, 0], Rb[0, 0])
    c, s_ = np.cos(yaw), np.sin(yaw)
    return d.xpos[b].copy(), np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


class Perception:
    def __init__(self, m, cam="tete", w=640, h=480):
        self.m, self.cam = m, cam
        self.cid = m.camera(cam).id
        self.w, self.h = w, h
        self.rd = mujoco.Renderer(m, h, w)
        self.rd.enable_depth_rendering()
        fov = np.radians(m.cam_fovy[self.cid])
        self.f = (h / 2) / np.tan(fov / 2)
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        self.rx = (uu - w / 2 + 0.5) / self.f
        self.ry = -(vv - h / 2 + 0.5) / self.f
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 1
        self.opt.geomgroup[3] = 0            # semelles de collision invisibles
        self.opt.geomgroup[4] = 0            # sites
        n = 181
        self.ang = np.radians(np.linspace(-70, 70, n))
        self.n = n
        self.gid = np.zeros(n, np.int32)
        self.dist = np.zeros(n)
        self.pelvis = m.body("pelvis").id

    # ---------------------------------------------------------------- capteurs bruts -> repère bassin
    def nuage(self, d, rng=None):
        self.rd.update_scene(d, self.cid, scene_option=self.opt)
        z = self.rd.render().astype(np.float32)
        ok = (z > 0.15) & (z < 4.0)
        if rng is not None:                   # bruit capteur : 0,5 % de la distance (ordre de grandeur D435 à 2 m)
            z = (z * (1 + rng.normal(0, 0.005, z.shape))).astype(np.float32)
        z = cv2.medianBlur(z, 5)              # filtre médian 5x5 (comme le filtre spatial du SDK RealSense)
        pc = np.stack([self.rx * z, self.ry * z, -z], -1)[ok]          # repère caméra (x droite, y haut, -z avant)
        Rc = d.cam_xmat[self.cid].reshape(3, 3)
        pw = pc @ Rc.T + d.cam_xpos[self.cid]
        p0, Rb = _pose_bassin(self.m, d)
        return (pw - p0) @ Rb

    def lidar(self, d, hauteur, rng=None):
        p0, Rb = _pose_bassin(self.m, d)
        yaw = np.arctan2(Rb[1, 0], Rb[0, 0])
        bb = self.m.body("pelvis").id
        org = p0 + d.xmat[bb].reshape(3, 3) @ np.array([0.0, 0.0, 0.62])   # LiDAR sur la tête (Mid-360 du G1)
        vec = np.c_[np.cos(yaw + self.ang), np.sin(yaw + self.ang), np.zeros(self.n)].ravel()
        mujoco.mj_multiRay(self.m, d, org, vec, None, 1, self.pelvis, self.gid, self.dist, None, self.n, 6.0)
        ok = (self.dist > 0) & (self.dist < 6.0)
        r = self.dist[ok] * (1 + (rng.normal(0, 0.003, ok.sum()) if rng is not None else 0))
        pts = org + np.c_[np.cos(yaw + self.ang[ok]), np.sin(yaw + self.ang[ok]), np.zeros(ok.sum())] * r[:, None]
        return (pts - p0) @ Rb

    # ---------------------------------------------------------------- détection
    @staticmethod
    def _ransac_droite(P, rng, it=200, tol=0.015):
        best, bi = None, 0
        if len(P) < 10:
            return None
        for _ in range(it):
            a, b = P[rng.choice(len(P), 2, replace=False)]
            t = b - a
            if np.linalg.norm(t) < 0.2:
                continue
            t /= np.linalg.norm(t)
            nrm = np.array([-t[1], t[0]])
            inl = np.abs((P - a) @ nrm) < tol
            if inl.sum() > bi:
                bi, best = inl.sum(), inl
        if best is None:
            return None
        Q = P[best]
        c = Q.mean(0)
        u, s, vt = np.linalg.svd(Q - c)
        t = vt[0]
        nrm = np.array([-t[1], t[0]])
        if nrm @ (-c) < 0:                    # normale vers le robot (origine du repère bassin)
            nrm = -nrm
        return c, nrm, int(bi)

    def detecter(self, d, rng):
        """Retourne un dict (repère bassin) ou None si aucune béquille n'est vue."""
        self.plan = None
        L = self.lidar(d, 1.0, rng)
        L = L[(L[:, 0] > 0.30)]               # devant le robot (exclut ses propres bras)
        pl = self._ransac_droite(L[:, :2], rng)
        if pl is None:
            self.echec = "plan"; return None
        c, nrm, nin = pl
        self.plan = (c.copy(), nrm.copy(), nin, _pose_bassin(self.m, d))   # plan vu au LiDAR (sert à s'approcher)
        P = self.nuage(d, rng)
        if len(P) < 50:
            self.echec = "nuage"; return None
        p0, Rb = _pose_bassin(self.m, d)
        z_monde = P[:, 2] + p0[2]             # hauteur au-dessus du sol (repère redressé)
        off = (P[:, :2] - c) @ nrm            # distance devant le plan, vers le robot
        # affinage du plan par les points profondeur proches du plan LiDAR
        near = np.abs(off) < 0.02
        if near.sum() > 100:
            c = c + nrm * float(np.median(off[near]))
            off = (P[:, :2] - c) @ nrm
        t = np.array([nrm[1], -nrm[0]])       # le long du mur, vers la gauche du robot (nrm pointe vers lui)
        s_all = (P[:, :2] - c) @ t
        # fond local : pour chaque tranche de 2 cm le long du mur, avancée médiane des points hors de la hauteur de
        # béquille (vantail, montants, mur) ; la béquille = ce qui dépasse de ce fond à hauteur de main
        bins = np.floor(s_all / 0.02).astype(int)
        hors = ((z_monde > 0.35) & (z_monde < 0.70)) | ((z_monde > 1.35) & (z_monde < 1.75))
        hors &= np.abs(off) < 0.15
        fond = {}
        for bi in np.unique(bins[hors]):
            fond[bi] = float(np.median(off[hors & (bins == bi)]))
        bg = np.array([fond.get(bi, np.nan) for bi in bins])
        prot = off - bg
        cand = (prot > 0.025) & (prot < 0.10) & (z_monde > 0.75) & (z_monde < 1.25)
        self.dbg = dict(n_cand=int(cand.sum()))
        if cand.sum() < 8:
            self.echec = "candidats"; return None
        s = s_all[cand]
        zc = z_monde[cand]
        # grille 2 cm (le long du mur x hauteur), cellules avec >= 3 points, composantes connexes
        i0, j0 = np.floor(s / 0.02).astype(int), np.floor((zc - 0.75) / 0.02).astype(int)
        i0 -= i0.min()
        G = np.zeros((i0.max() + 1, 26), int)
        np.add.at(G, (i0, np.clip(j0, 0, 25)), 1)
        lab, nlab = ndimage.label(G >= 3, structure=np.ones((3, 3)))
        best = None
        for k in range(1, nlab + 1):
            ii, jj = np.where(lab == k)
            larg, haut = (ii.max() - ii.min() + 1) * 0.02, (jj.max() - jj.min() + 1) * 0.02
            if 0.06 <= larg <= 0.22 and haut <= 0.08:
                n = G[lab == k].sum()
                if best is None or n > best[0]:
                    best = (n, k)
        self.dbg.update(n_amas=nlab, retenu=None if best is None else int(best[0]))
        if best is None:
            self.echec = "amas"; return None
        g = np.where(lab[i0, np.clip(j0, 0, 25)] == best[1])[0]
        sg = s[g]
        long_ = float(sg.max() - sg.min())
        s_mil = float(np.median(sg))
        z_beq = float(np.median(zc[g]))
        # avancée de l'axe de la barre devant le vantail : face avant vue - rayon (épaisseur verticale vue / 2)
        rayon = float(np.clip(0.5 * (np.percentile(zc[g], 95) - np.percentile(zc[g], 5)), 0.006, 0.02))
        avance = float(np.median(prot[cand][g])) - rayon
        # montants : en partant de la béquille, premier saut du fond (> +2 cm, vantail -> montant) de chaque côté
        ks = np.array(sorted(fond))
        ss = ks * 0.02 + 0.01
        ff = np.array([fond[k] for k in ks])
        f0 = float(np.median(ff[np.abs(ss - s_mil) < 0.05])) if np.any(np.abs(ss - s_mil) < 0.05) else 0.0
        saut = {}
        for sgn in (1, -1):
            dd = (ss - s_mil) * sgn
            m_ = (dd > 0.03) & (dd < 1.10) & (ff - f0 > 0.02)
            if m_.any():
                saut[sgn] = float(dd[m_].min())
        # côté gâche : montant proche (< 0,25 m) ; côté gonds : l'autre (barre tournée vers les gonds)
        if 1 in saut and -1 in saut:
            sens = 1.0 if saut[1] > saut[-1] else -1.0
        elif saut:
            k_, v_ = next(iter(saut.items()))
            sens = float(k_) if v_ > 0.4 else float(-k_)
        else:
            self.echec = "montants"; return None
        s_axe = float(sg.min() if sens > 0 else sg.max())       # l'axe est au bout côté gâche
        axe = c + t * s_axe + nrm * f0
        charn = c + t * (s_mil + sens * saut[sens]) if sens in saut else None
        return dict(axe=axe, z=z_beq, normale=nrm, le_long=t, sens=float(sens),
                    cote="droite" if sens > 0 else "gauche",        # barre vers la gauche -> béquille au bord droit
                    charniere=charn, avance=avance, longueur=long_, n_points=int(len(g)), n_lidar=nin, bassin=(p0, Rb))

    @staticmethod
    def vers_monde(det):
        """Repère bassin -> monde avec la pose du bassin AU MOMENT de la mesure (pas d'information supplémentaire)."""
        p0, Rb = det["bassin"]
        a = np.array([det["axe"][0], det["axe"][1], 0.0])
        axe = p0 + Rb @ a
        axe[2] = det["z"]
        n = Rb @ np.array([det["normale"][0], det["normale"][1], 0.0])
        n[2] = 0
        n /= np.linalg.norm(n)
        ch = None
        if det["charniere"] is not None:
            ch = p0 + Rb @ np.array([det["charniere"][0], det["charniere"][1], 0.0])
            ch[2] = 0.0
        return dict(axe=axe, normale=n, sens=det["sens"], cote=det["cote"], charniere=ch, avance=det["avance"])

    def plan_monde(self):
        """Dernier plan LiDAR (mur / porte) en repère monde : (point, normale vers le robot, nb d'impacts) ou None."""
        if getattr(self, "plan", None) is None:
            return None
        c, nrm, nin, (p0, Rb) = self.plan
        return p0 + Rb @ np.array([c[0], c[1], 0.0]), Rb @ np.array([nrm[0], nrm[1], 0.0]), nin

    def close(self):
        self.rd.close()

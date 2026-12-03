"""Stratégie de fouille « pièce par pièce » (option de mission --strategie pieces).

La stratégie d'origine (`GridMap.choose_goal`, « proche ») va toujours à la cible la plus proche : le robot peut
quitter une pièce à moitié vue pour une zone inconnue juste derrière une porte, puis revenir (allers-retours).

Ici, à chaque choix de cible :
1. on découpe la carte connue en pièces (`rooms.segment_free`, Yurii : transformée de distance, passages <= 1,2 m) ;
2. parmi les cibles d'exploration habituelles (`GridMap.targets` : frontières LiDAR + sol libre pas encore vu par la
   caméra), on prend d'abord celles de la PIÈCE OÙ EST LE ROBOT (la plus proche en distance de chemin) : il finit sa
   pièce avant d'en sortir ;
3. s'il n'y en a plus, il va vers la cible la plus proche ailleurs (pièce suivante la plus proche, par les passages) ;
4. quand il n'y a plus de grande cible, un DERNIER PASSAGE accepte les petites zones (recoins, >= 4 cases de 10 cm)
   que la stratégie d'origine ignore (seuil 15 cases) ; ensuite seulement la fouille est finie.
Seule la carte construite par le robot est utilisée (aucune information du simulateur).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .explore import ORIGIN, RES, to_cell, to_xy
from .rooms import segment_free


class StrategiePieces:
    nom = "pieces"

    def __init__(self, largeur_porte=1.2, min_cells=15, min_cells_recoins=4, min_cells_seconde=30):
        self.largeur_porte = largeur_porte
        self.min_cells = min_cells
        self.min_cells_recoins = min_cells_recoins
        self.min_cells_seconde = min_cells_seconde
        self.deja_reprises = []    # centres des zones déjà reprises une fois (seconde chance)
        self.journal = []          # un élément par choix de cible (lu par la mission pour le rapport)

    def _piece_du_robot(self, labels, robot_xy):
        ij = to_cell(np.asarray(robot_xy, float))
        i, j = int(np.clip(ij[0], 0, labels.shape[0] - 1)), int(np.clip(ij[1], 0, labels.shape[1] - 1))
        if labels[i, j] > 0:
            return int(labels[i, j])
        cand = np.argwhere(labels > 0)                       # robot dans un passage : pièce la plus proche (< 1 m)
        if len(cand) == 0:
            return 0
        k = int(np.argmin(np.sum((cand - [i, j]) ** 2, 1)))
        return int(labels[tuple(cand[k])]) if np.hypot(*(cand[k] - [i, j])) * RES < 1.0 else 0

    def choose_goal(self, M, g, robot_xy):
        """Même contrat que GridMap.choose_goal : ((x, y), nb de cases de la cible) ou None si tout est fouillé."""
        T = M.targets(g)
        lab, n = ndimage.label(T, structure=np.ones((3, 3)))
        seg = segment_free(M.free(), RES, ORIGIN, self.largeur_porte)
        L = seg.labels
        libre = M.free()
        frontiere = ndimage.binary_dilation(~M.known(), structure=np.ones((3, 3))) & libre
        want = (frontiere | (libre & ~M.seen)) & ~M.blocked & M.fence          # comme GridMap.targets
        ici = self._piece_du_robot(L, robot_xy)
        grappes = []
        for k in range(1, n + 1):
            cells = np.argwhere(lab == k)
            if len(cells) < self.min_cells:
                continue
            c = cells.mean(0)
            score = g["D"][cells[:, 0], cells[:, 1]] + RES * np.hypot(*(cells - c).T)
            j = int(np.argmin(score))
            # pièce de ce qu'il reste À VOIR (pas de la zone de cible, élargie de 0,6 m, qui déborde par les portes)
            zone = np.zeros(T.shape, bool)
            zone[cells[:, 0], cells[:, 1]] = True
            avoir = want & ndimage.binary_dilation(zone, iterations=7)
            lp = L[avoir] if avoir.any() else L[cells[:, 0], cells[:, 1]]
            lp = lp[lp > 0]
            piece = int(np.bincount(lp).argmax()) if len(lp) else 0
            grappes.append((float(score[j]), cells[j], len(cells), piece))
        if not grappes:
            ch = M.choose_goal(g, robot_xy, min_cells=self.min_cells_recoins)     # dernier passage : les recoins
            if ch is None and self._seconde_chance(M):
                ch = M.choose_goal(g, robot_xy, min_cells=self.min_cells_recoins)
                self.journal.append(dict(piece_robot=ici, choix="seconde chance" if ch else "fin", n_pieces=len(seg.rooms)))
                return ch
            self.journal.append(dict(piece_robot=ici, choix="recoin" if ch else "fin", n_pieces=len(seg.rooms)))
            return ch
        meme = [gr for gr in grappes if ici > 0 and gr[3] == ici]
        choix = min(meme or grappes, key=lambda gr: gr[0])
        self.journal.append(dict(piece_robot=ici, piece_cible=choix[3], choix="meme piece" if meme else "piece suivante",
                                 n_pieces=len(seg.rooms), n_cibles=len(grappes)))
        return to_xy(choix[1]), choix[2]


def _cle(c):
    return np.asarray(c, float)


StrategiePieces._cle = staticmethod(_cle)


def _seconde_chance(self, M) -> bool:
    """Après un tour sur place, la mission « bloque » les cibles à 1,5 m autour, même si la caméra ne les a pas vues
    (masquées par un meuble). Quand plus rien n'est à voir, on débloque UNE FOIS chaque grande zone de sol libre
    jamais vue (>= 0,3 m²) ; elle redevient une cible. Chaque zone n'est reprise qu'une fois : la fouille finit."""
    oubli = M.free() & ~M.seen & M.fence & M.blocked
    lab, n = ndimage.label(oubli, structure=np.ones((3, 3)))
    rendu = False
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        if len(cells) < self.min_cells_seconde:
            continue
        c = cells.mean(0)
        if any(np.hypot(*(c - d)) * RES < 1.0 for d in self.deja_reprises):
            continue
        self.deja_reprises.append(c)
        zone = lab == k
        M.blocked &= ~ndimage.binary_dilation(zone, iterations=8)
        rendu = True
    return rendu


StrategiePieces._seconde_chance = _seconde_chance


def creer(nom: str | None):
    """None ou "proche" : stratégie d'origine (la mission appelle GridMap.choose_goal) ; "pieces" : StrategiePieces."""
    if nom in (None, "proche"):
        return None
    if nom == "pieces":
        return StrategiePieces()
    raise ValueError(f"strategie inconnue : {nom}")

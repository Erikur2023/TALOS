"""Fusion des detections en objets (carte des detections) et evaluation contre la verite terrain.

Une detection (classe, position monde estimee) rejoint l'objet de meme classe le plus proche a moins de GATE(classe),
sinon cree un objet. Un objet est confirme apres MIN_HITS images de score moyen >= MIN_SCORE, puis les hypotheses de
classes differentes au meme endroit 3D sont fusionnees (la classe la mieux etayee l'emporte, voir confirmed()). Evaluation (verite terrain lue ici seulement) :
appariement glouton par distance entre objets confirmes et objets poses de meme classe, a moins de
0,5 x plus grande dimension au sol + 0,5 m. Les objets confirmes restants sont classes :
- doublon : meme classe qu'un objet pose deja trouve, dans son rayon (ex. 4 bouteilles d'un meme lot) ;
- support ignore : 'dining table'/'bench' sur un support procedural (plan de travail, bureau, chevet), ni vrai ni faux ;
- faux positif, avec sa cause : mauvaise classe sur un objet reel, leurre (caisse militaire, boite de munitions),
  ou rien a cet endroit."""
from dataclasses import dataclass, field

import numpy as np

from .building import room_of as fixed_room_of

BIG = {"bed", "couch", "dining table", "bench"}
MIN_HITS = 5            # images minimum pour confirmer un objet (regle sur la graine 0)
MIN_SCORE = 0.45        # score moyen minimum
FUSE_DIST = 0.45        # m (3D) : deux classes a cet ecart = un meme objet physique
FUSE_RATIO = 2.0        # la classe la mieux etayee (somme des scores) absorbe une autre si elle pese 2 fois plus
SUPPORT_OK = {"dining table", "bench"}


def gate(cls):
    return 1.2 if cls in BIG else 0.6


@dataclass
class Track:
    cls: str
    xy: np.ndarray
    z: float
    hits: int = 1
    score_sum: float = 0.0
    best_score: float = 0.0
    best_frame: int = -1
    first_t: float = 0.0
    depths: list = field(default_factory=list)
    room_fn: object = None

    @property
    def room(self):
        return (self.room_fn or fixed_room_of)(*self.xy)


class Tracker:
    def __init__(self, room_fn=None):
        self.tracks = []
        self.room_fn = room_fn          # piece d'un point (plan du batiment, pour le rapport uniquement)

    def add(self, cls, p, score, depth, t, frame):
        best, bd = None, np.inf
        for tr in self.tracks:
            if tr.cls == cls:
                dd = float(np.hypot(*(tr.xy - p[:2])))
                if dd < gate(cls) and dd < bd:
                    best, bd = tr, dd
        if best is None:
            best = Track(cls, np.array(p[:2], float), float(p[2]), hits=0, first_t=t, room_fn=self.room_fn)
            self.tracks.append(best)
        w0, w1 = best.score_sum, score
        best.xy = (best.xy * w0 + np.asarray(p[:2]) * w1) / (w0 + w1)
        best.z = (best.z * w0 + float(p[2]) * w1) / (w0 + w1)
        best.hits += 1
        best.score_sum += score
        best.depths.append(depth)
        if score > best.best_score:
            best.best_score, best.best_frame = score, frame
        return best

    def candidates(self):
        return [t for t in self.tracks if t.hits >= MIN_HITS and t.score_sum / t.hits >= MIN_SCORE]

    def confirmed(self):
        """Objets confirmes apres fusion multi-vues des classes : au meme endroit 3D, une hypothese de classe faible
        (ex. 'vase' sur le pot d'une plante, 'chair' sur un canape) est absorbee par la classe dominante."""
        cand = sorted(self.candidates(), key=lambda t: -t.score_sum)
        kept = []
        self.absorbed = []
        for t in cand:
            host = next((k for k in kept if np.linalg.norm([*(k.xy - t.xy), k.z - t.z]) < FUSE_DIST
                         and k.score_sum >= FUSE_RATIO * t.score_sum), None)
            if host is None:
                kept.append(t)
            else:
                self.absorbed.append((t, host))
        return kept


def evaluate(tracks, gt_objects):
    """Retourne (dict de metriques, liste d'objets confirmes annotes)."""
    targets = [o for o in gt_objects if o.cls is not None and not o.ignore]
    radius = {id(o): 0.5 * float(max(o.size[0], o.size[1])) + 0.5 for o in gt_objects}
    pairs = []
    for ti, t in enumerate(tracks):
        for o in targets:
            dd = float(np.hypot(*(t.xy - o.xy)))
            if t.cls == o.cls and dd <= radius[id(o)]:
                pairs.append((dd, ti, o))
    pairs.sort(key=lambda p: p[0])
    used_t, found = set(), {}
    for dd, ti, o in pairs:
        if ti in used_t or id(o) in found:
            continue
        used_t.add(ti)
        found[id(o)] = (ti, dd)
    rows = []
    n_fp, causes = 0, {"mauvaise classe": 0, "leurre": 0, "rien": 0}
    n_dup = n_sup = 0
    for ti, t in enumerate(tracks):
        row = {"classe": t.cls, "x": round(float(t.xy[0]), 2), "y": round(float(t.xy[1]), 2), "piece": t.room,
               "images": t.hits, "score_moyen": round(t.score_sum / t.hits, 2)}
        if ti in used_t:
            o = next(o for o in targets if id(o) in found and found[id(o)][0] == ti)
            row.update(verdict="vrai", objet=o.model, erreur_m=round(found[id(o)][1], 2))
        else:
            near = [o for o in gt_objects if float(np.hypot(*(t.xy - o.xy))) <= radius[id(o)]]
            if any(o.cls == t.cls and id(o) in found for o in near):
                n_dup += 1
                row.update(verdict="doublon")
            elif t.cls in SUPPORT_OK and any(o.ignore for o in near):
                n_sup += 1
                row.update(verdict="support ignore")
            else:
                n_fp += 1
                if any(o.cls is not None for o in near):
                    cause = "mauvaise classe"
                elif any(o.cls is None and not o.ignore for o in near):
                    cause = "leurre"
                else:
                    cause = "rien"
                causes[cause] += 1
                row.update(verdict="faux positif", cause=cause,
                           pres_de=",".join(o.model for o in near) or "-")
        rows.append(row)
    per_room = {}
    for o in targets:
        r = per_room.setdefault(o.room, {"poses": 0, "trouves": 0, "manques": []})
        r["poses"] += 1
        if id(o) in found:
            r["trouves"] += 1
        else:
            r["manques"].append(f"{o.cls} ({o.model})")
    err = [found[k][1] for k in found]
    metrics = {
        "objets_poses": len(targets), "objets_trouves": len(found),
        "rappel": round(len(found) / max(1, len(targets)), 3),
        "faux_positifs": n_fp, "faux_positifs_causes": causes, "doublons": n_dup, "supports_ignores": n_sup,
        "precision": round(len(found) / max(1, len(found) + n_fp), 3),
        "erreur_position_mediane_m": round(float(np.median(err)), 2) if err else None,
        "par_piece": per_room,
    }
    return metrics, rows

"""Détection apprise de portes et de poignées sur l'image couleur (D-FINE-S, Open Images « Door » / « Door handle »).

Interface demandée par le PC 1 (boîte aux lettres, 3/12 après-midi) :

    from talos2.detection.porte import detecter_poignees
    boites = detecter_poignees(rgb)   # rgb : HxWx3 uint8 (caméra tête « tete », 640x480)
    # -> [{"boite": (x0, y0, x1, y1), "classe": "door" | "door_handle", "score": float}, ...]

Rôle : trouver la porte DE LOIN et donner une zone de recherche ; la mesure fine de la béquille reste la géométrie
(``poignee/perception_porte.py``, caméra de profondeur + LiDAR). Mesures (``nuit/NOTES_detection.md``) :
- porte : fiable de 1 à 3 m sur la scène de porte simulée (58/60 au-delà de 1 m) ;
- poignée : faible (rien au-delà de 1,5 m sur l'image entière) ; on la recherche donc une 2e fois dans un recadrage
  agrandi de la porte (zone de 0,6 à 1,4 m de haut environ), ce qui la rend plus grosse pour le réseau.
Limites : appris sur photos réelles (écart avec le rendu MuJoCo) ; ne jamais l'appliquer sur une vue où le robot
apparaît (il prend la tête et les bras du G1 pour des poignées).

Modèle : ``TALOS_PORTE_ONNX`` sinon ``~/Documents/TALOS/data/modeles/dfine_s_porte_oi2.onnx`` sinon le partage
``\\\\100.92.119.114\\talos_shared\\nuit\\detection\\``. SHA-256 attendu : ``SHA256``.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

SHA256 = "ba3b00120dc80dd02d349b95b26a0f171e7984d8885e19bceb3e6f9d73093054"
NOMS = {0: "door_handle", 1: "door"}          # ordre des catégories de ../data/openimages_porte/train.json
SEUIL_PORTE = 0.5
SEUIL_POIGNEE = 0.3
# Recadrage dans la boîte de porte (fractions de sa hauteur, depuis le haut) : une béquille est à 0,75–1,25 m
# sur une porte de ~2 m, soit ~35–65 % depuis le haut ; marge pour les portes coupées par le cadre de l'image.
ZONE_H = (0.25, 0.80)

_CANDIDATS = [
    os.environ.get("TALOS_PORTE_ONNX", ""),
    str(Path.home() / "Documents" / "TALOS" / "data" / "modeles" / "dfine_s_porte_oi2.onnx"),
    r"\\100.92.119.114\talos_shared\nuit\detection\dfine_s_porte_oi2.onnx",
]
_modele = None


def _charger():
    global _modele
    if _modele is None:
        from .evaluate import DFineOnnx
        chemin = next((c for c in _CANDIDATS if c and os.path.exists(c)), None)
        if chemin is None:
            raise FileNotFoundError("modèle porte introuvable ; définir TALOS_PORTE_ONNX (" + " | ".join(_CANDIDATS[1:]) + ")")
        _modele = DFineOnnx(Path(chemin), providers=["CPUExecutionProvider"])
    return _modele


def _nms(boites, seuil=0.5):
    from .evaluate import iou
    garde = []
    for b in sorted(boites, key=lambda b: -b["score"]):
        if all(g["classe"] != b["classe"] or iou(g["boite"], b["boite"]) < seuil for g in garde):
            garde.append(b)
    return garde


def detecter_poignees(rgb: np.ndarray, seuil_porte: float = SEUIL_PORTE, seuil_poignee: float = SEUIL_POIGNEE,
                      recadrer: bool = True) -> list[dict]:
    """Portes et poignées dans une image RGB uint8. Boîtes en pixels de l'image d'entrée, triées par score."""
    model = _charger()
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    out = []
    for x0, y0, x1, y1, s, c in model(bgr, score=min(seuil_porte, seuil_poignee)):
        classe = NOMS.get(c)
        if classe and s >= (seuil_porte if classe == "door" else seuil_poignee):
            out.append({"boite": (x0, y0, x1, y1), "classe": classe, "score": float(s)})
    if recadrer:
        for p in [b for b in out if b["classe"] == "door"]:
            x0, y0, x1, y1 = p["boite"]
            hh = y1 - y0
            cx0, cx1 = int(max(0, x0 - 0.05 * (x1 - x0))), int(min(w, x1 + 0.05 * (x1 - x0)))
            cy0, cy1 = int(max(0, y0 + ZONE_H[0] * hh)), int(min(h, y0 + ZONE_H[1] * hh))
            if cx1 - cx0 < 16 or cy1 - cy0 < 16:
                continue
            crop = bgr[cy0:cy1, cx0:cx1]
            for a0, b0, a1, b1, s, c in model(crop, score=seuil_poignee):
                if NOMS.get(c) == "door_handle":
                    out.append({"boite": (a0 + cx0, b0 + cy0, a1 + cx0, b1 + cy0), "classe": "door_handle",
                                "score": float(s)})
    return _nms(out)

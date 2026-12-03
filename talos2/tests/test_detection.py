"""detection/nuit (Claude, PC Arlann) : appariement des boites pour precision / rappel par classe."""
from talos2.detection.evaluate import iou, match
from talos2.detection.openimages_subset import CLASSES


def test_classes_fixed_order():
    assert CLASSES[:3] == ["Handgun", "Rifle", "Shotgun"] and len(CLASSES) == 11


def test_iou_and_greedy_matching():
    assert abs(iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-9
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    gts = [((0, 0, 10, 10), 1), ((50, 50, 60, 60), 1)]
    crowd = [((100, 100, 200, 200), 5)]
    dets = [((0, 0, 10, 11), 0.9, 1),        # vrai
            ((1, 1, 10, 10), 0.8, 1),        # doublon -> faux positif
            ((100, 100, 199, 200), 0.7, 5),  # sur une boite groupe -> ignore
            ((50, 50, 60, 60), 0.6, 2)]      # mauvaise classe -> faux positif (classe 2), manque (classe 1)
    tp, fp, fn = match(dets, gts, crowd)
    assert tp[1] == 1 and fp[1] == 1 and fn[1] == 1 and fp[2] == 1 and fp[5] == 0


def test_niveau_alerte():
    from talos2.detection.alerte import niveau
    assert niveau("Handgun", 0.65) == "alerte"
    assert niveau("Weapon", 0.55) == "a_verifier"
    assert niveau("Knife", 0.75) == "a_verifier"
    assert niveau("Knife", 0.85) == "alerte"
    assert niveau("Laptop", 0.9) == "objet"
    assert niveau("Rifle", 0.3) == "ignore"


def test_detecter_poignees_interface():
    import os
    import numpy as np
    import pytest
    from talos2.detection import porte
    if not any(c and os.path.exists(c) for c in porte._CANDIDATS):
        pytest.skip("modèle porte absent")
    rgb = np.full((480, 640, 3), 128, np.uint8)
    out = porte.detecter_poignees(rgb)
    assert isinstance(out, list)
    for b in out:
        assert b["classe"] in ("door", "door_handle") and len(b["boite"]) == 4 and 0 <= b["score"] <= 1

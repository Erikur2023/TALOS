import os

import cv2
import numpy as np

from talos2.carte3d import carte3d, lire_ply


def _piece_factice(dossier, pose="slam"):
    """Pièce 4 x 3 m, murs de 2,5 m, sol et plafond : un point tous les 5 cm."""
    g = np.arange(0, 4.0, 0.05)
    h = np.arange(0, 3.0, 0.05)
    zz = np.arange(0, 2.5, 0.05)
    sol = np.array([(x, y, 0.0) for x in g for y in h])
    plafond = sol + [0, 0, 2.5]
    murs = np.array([(x, y, z) for z in zz for x in g for y in (0.0, 2.95)] +
                    [(x, y, z) for z in zz for y in h for x in (0.0, 3.95)])
    pts = np.vstack([sol, plafond, murs]).astype(np.float32)
    os.makedirs(dossier, exist_ok=True)
    np.savez_compressed(os.path.join(dossier, "nuage_3d.npz"), points=pts, pose=pose)
    return pts


def test_carte3d_ecrit_ply_et_image(tmp_path):
    d = str(tmp_path / "seed_0")
    pts = _piece_factice(d)
    info = carte3d(d)
    assert info["n_points"] == len(pts) and info["pose"] == "slam"
    p, rgb = lire_ply(os.path.join(d, "carte_3d.ply"))
    assert p.shape == pts.shape and rgb.shape == (len(pts), 3)
    np.testing.assert_allclose(p, pts, atol=1e-6)
    img = cv2.imread(os.path.join(d, "carte_3d.png"))
    assert img is not None and img.shape == (900, 1400, 3)
    assert (img[40:, :] < 245).any(axis=2).mean() > 0.05       # la pièce est bien dessinée (pas une image vide)
    np.testing.assert_allclose(info["emprise_m"], [3.95, 2.95, 2.5], atol=1e-3)


def test_carte3d_nuage_vide(tmp_path):
    d = str(tmp_path / "vide")
    os.makedirs(d)
    np.savez_compressed(os.path.join(d, "nuage_3d.npz"), points=np.zeros((0, 3), np.float32), pose="slam")
    info = carte3d(d)
    assert info["n_points"] == 0
    assert os.path.exists(os.path.join(d, "carte_3d.png"))

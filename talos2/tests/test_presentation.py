"""Rendus de présentation (talos2/presentation) : géométrie de projection, puis rendus réels si les modèles sont là."""
import os
import subprocess
import sys

import numpy as np
import pytest

from talos2.mujoco_g1.g1_policy import G1_XML
from talos2.presentation import cine as C

RACINE = C.RACINE
HAVE_G1 = os.path.exists(G1_XML)
FOUILLE_2 = os.path.join(RACINE, "results", "fouille", "maison_2", "maison_2")


def test_projection_centre_et_cote():
    pose = dict(pos=np.zeros(3), fwd=np.array([1.0, 0, 0]), up=np.array([0, 0, 1.0]), fovy=40.0)
    u, v, z = C.project(np.array([[5.0, 0, 0], [5.0, 0, 1.0], [-1.0, 0, 0]]), pose)
    assert abs(u[0] - C.W / 2) < 1e-6 and abs(v[0] - C.H / 2) < 1e-6 and z[0] == 5.0
    assert v[1] < C.H / 2                       # un point plus haut monte dans l'image
    assert z[2] < 0                             # derrière la caméra : rejeté par les appelants (z > 0.2)


def test_grade_garde_la_taille_et_la_plage():
    rgb = np.random.default_rng(0).random((C.H, C.W, 3)).astype(np.float32)
    out = C.grade(rgb, np.full((C.H, C.W), 3.0, np.float32), focus=3.0, dof=0.3)
    assert out.shape == rgb.shape and out.min() >= 0 and out.max() <= 1


def _run(args, tmp):
    r = subprocess.run([sys.executable, "-m", *args, "--out", str(tmp)], cwd=RACINE, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_G1, reason="unitree_rl_gym absent (voir README)")
def test_plan_couloir_rendu(tmp_path):
    _run(["talos2.presentation.plans", "--plans", "couloir", "--ss", "1"], tmp_path)
    from PIL import Image
    im = Image.open(tmp_path / "test_couloir.jpg")
    assert im.size == (C.W, C.H)
    assert np.asarray(im).mean() > 5            # pas une image noire


@pytest.mark.slow
@pytest.mark.skipif(not os.path.exists(os.path.join(FOUILLE_2, "pieces.json")),
                    reason="fouille maison 2 absente (python -m talos2.fouille --maison 2 --out results/fouille/maison_2)")
def test_carte_tactique_chiffres(tmp_path):
    import json
    _run(["talos2.presentation.carte_tactique", "--dry"], tmp_path)
    c = json.loads((tmp_path / "carte_tactique_chiffres.json").read_text())
    assert c["sur_expose_m"] <= c["court_expose_m"]      # l'itinéraire recommandé n'est jamais plus exposé

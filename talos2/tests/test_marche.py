"""Controles du banc : provenance de la politique et simulation physique courte."""
from pathlib import Path

import numpy as np
import pytest

from talos2.marche import banc
from talos2.marche.optimisation import candidate_follow, path_points


def test_refuse_unverified_torchscript(tmp_path):
    fake = tmp_path / "modele.pt"
    fake.write_bytes(b"not a trusted model")
    with pytest.raises(ValueError, match="Empreinte"):
        banc.verify_policy(fake)


def test_scene_gravity_and_corridor_walls():
    if not Path(banc.G1_XML).exists():
        pytest.skip("modele Unitree absent")
    flat = banc.build_scene("flat")
    corridor = banc.build_scene("corridor")
    assert np.allclose(flat.opt.gravity, [0, 0, -9.81])
    assert corridor.ngeom > flat.ngeom


def test_flat_g1_moves_without_falling():
    if not Path(banc.POLICY).exists() or not Path(banc.G1_XML).exists():
        pytest.skip("modele Unitree absent")
    result = banc.measure(banc.build_scene("flat"), (.3, 0., 0.), 0, 2., "flat")
    assert not result["fallen"]
    assert .1 < result["mean_body_vx_m_s"] < .5
    assert result["wall_contacts"] == 0


def test_experimental_follower_is_bounded_and_moves_into_turn():
    path = np.array([[0., 0.], [1., 1.]])
    vx, wz = candidate_follow(path, 0., 0., 0., vmax=.45, gain=1.8, power=1.)
    assert 0 < vx <= .45
    assert 0 < wz <= .6
    assert np.allclose(path_points()[0], [.9, 6.])

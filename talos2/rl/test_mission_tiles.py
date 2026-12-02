import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import mission_tiles as M
import terrain as T
from talos2.world import World


def test_shape_dtype_start_flat():
    h = M.make_from_missions(0, n_tiles=6)
    assert h.shape == T.make(0).shape == (256, 256) and h.dtype == np.float64
    assert np.isfinite(h).all() and abs(h[128, 128]) < 1e-2
    assert abs(h[126:130, 126:130]).max() < 1e-2


def test_to_hfield_compatible():
    d, zs, lo = T.to_hfield(M.make_from_missions(1, n_tiles=6))
    assert d.shape == (256, 256) and 0 <= d.min() and d.max() <= 1 and zs > 0


def test_friction_output():
    h, mu = M.make_from_missions(2, n_tiles=6, return_friction=True)
    assert mu.shape == h.shape and mu.min() >= 0.4 - 1e-6 and mu.max() <= 1.0


def test_eval_seeds_rejected():
    with pytest.raises(ValueError):
        M.make_from_missions(0, seeds=[100, 205])
    assert not set(M.DEFAULT_SEEDS) & set(M.EVAL_SEEDS)


def test_slope_stats_vs_world():
    hs = np.concatenate([M.slopes_deg(M.make_from_missions(s, n_tiles=8, rough=0)).ravel() for s in range(6)])
    ws = np.concatenate([np.degrees(np.arctan(World(seed=s).slope[5:-5, 5:-5])).ravel() for s in (200, 201, 202)])
    # relief de mission : doux ; tuiles (taper aux bords) ne depassent pas la distribution du World
    assert np.percentile(hs, 99) <= np.percentile(ws, 99.9) * 1.5
    assert np.median(hs) <= np.median(ws) * 1.5

import re
import numpy as np
from talos2.mujoco_g1 import quad


def test_grid_matches_training():
    src = open("rl/heightscan.py", encoding="utf-8").read()
    xs = eval(re.search(r"^XS = (.*)$", src, re.M).group(1), {"np": np})
    ys = eval(re.search(r"^YS = (.*)$", src, re.M).group(1), {"np": np})
    assert np.allclose(xs, quad.HS_XS) and np.allclose(ys, quad.HS_YS)
    assert float(re.search(r"^CLIP = (.*)$", src, re.M).group(1)) == quad.HS_CLIP

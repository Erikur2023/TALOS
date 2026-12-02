import numpy as np, pytest
pytest.importorskip("jax")
pytest.importorskip("brax")
from brax.training.acme import running_statistics as rs
import expand_obs as E


def test_expand_keeps_function():
    rng = np.random.default_rng(0)
    norm = rs.RunningStatisticsState(mean={"state": np.zeros(4, np.float32)}, std={"state": np.ones(4, np.float32)},
                                     count=np.float32(10), summed_variance={"state": np.full(4, 10, np.float32)})
    net = lambda i: {"params": {"hidden_0": {"kernel": rng.normal(size=(i, 3)).astype(np.float32), "bias": np.zeros(3, np.float32)}}}
    p = (norm, net(4), net(4))
    q = E.expand(p, 2)
    assert q[0].mean["state"].shape == (6,) and q[1]["params"]["hidden_0"]["kernel"].shape == (6, 3)
    x = rng.normal(size=4)
    xe = np.r_[x, 5.0, -3.0]
    assert np.allclose(x @ p[1]["params"]["hidden_0"]["kernel"], xe @ q[1]["params"]["hidden_0"]["kernel"])
    assert np.allclose(np.sqrt(q[0].summed_variance["state"][4:] / 10), 0.07)

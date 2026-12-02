import numpy as np, pytest
pytest.importorskip("jax")
import mujoco
import heightscan as H


def _model(slope=0.1):
    xml = """<mujoco><asset><hfield name="h" nrow="64" ncol="64" size="10 10 1 0.1"/></asset>
    <worldbody><geom type="hfield" hfield="h" pos="0 0 -0.5"/></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    c = (np.arange(64) + 0.5) / 64 * 20 - 10 + 10 / 64
    X, _ = np.meshgrid(np.linspace(-10, 10, 64), np.linspace(-10, 10, 64))
    h = slope * X
    d = (h - h.min()) / (h.max() - h.min())
    m.hfield_data[:] = d.ravel(); m.hfield_size[0][2] = h.max() - h.min(); m.geom_pos[0][2] = h.min()
    return m


def test_height_fn_matches_plane():
    m = _model(0.1); f = H.make_height_fn(m)
    for x, y in [(0.0, 0.0), (3.2, -4.1), (-5.0, 7.0)]:
        assert abs(float(f(x, y)) - 0.1 * x) < 0.01


def test_scan_slope_and_yaw():
    m = _model(0.1); f = H.make_height_fn(m)
    s = np.asarray(H.scan(f, np.array([1.0, 2.0]), 0.0)).reshape(len(H.XS), len(H.YS))
    assert abs(s[-1, 2] - 0.1 * 1.2) < 0.01 and abs(s[0, 2] + 0.04) < 0.01
    s90 = np.asarray(H.scan(f, np.array([1.0, 2.0]), np.pi / 2)).reshape(len(H.XS), len(H.YS))
    assert np.abs(s90[-1, 2]) < 0.01                      # cap vers +y : plan plat dans cette direction
    assert abs(s90[4, 0] - 0.1 * 0.4) < 0.01              # y du repere corps negatif -> x monde positif

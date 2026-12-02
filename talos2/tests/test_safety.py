import numpy as np
from talos2.mujoco_g1.safety import FallGuard, tilt_from_gravity, roughness_speed_factor


def test_tilt():
    assert tilt_from_gravity([0, 0, -1]) < 1e-6
    assert abs(tilt_from_gravity([np.sin(0.3), 0, -np.cos(0.3)]) - 0.3) < 1e-6


def test_guard_stop_and_hold():
    g = FallGuard(hold_s=1.0)
    assert g.update(0.0, 0.05) == 1.0
    assert g.update(0.02, 0.5) == 0.0          # inclinaison > seuil
    assert g.update(0.5, 0.0) == 0.0           # maintien
    assert g.update(1.2, 0.0) == 1.0           # relache
    assert g.triggers == 1


def test_guard_rate_and_ramp():
    g = FallGuard()
    g.update(0.0, 0.0)
    assert g.update(0.02, 0.1) == 0.0          # 5 rad/s
    g2 = FallGuard(); g2.update(0.0, 0.3)
    assert 0.0 < g2.update(1.0, 0.3) < 1.0


def test_roughness():
    assert roughness_speed_factor(None) == 1.0
    assert roughness_speed_factor(0.0) == 1.0
    assert roughness_speed_factor(1.0) == 0.5

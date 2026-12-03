"""Tests unitaires et physiques de non-regression pour G1Walker et talos2.equilibre."""
import numpy as np
import mujoco
import pytest

from talos2.mujoco_g1.g1_policy import G1Walker, SIM_DT
from talos2.equilibre.models import (
    build_12dof_model,
    build_29h_model,
    build_door_bench_model,
    fell_check,
    foot_geom_sets,
    sample_contacts_and_fn,
)
from talos2.equilibre.policies_29h import G129HandRunner, available_29h_policies


def _run_stand_12dof(deg, stable_stand, duration_s=10.0):
    m = build_12dof_model(deg=deg, sole="spheres")
    assert np.allclose(m.opt.gravity, [0.0, 0.0, -9.81])
    d = mujoco.MjData(m)
    w = G1Walker(stable_stand=stable_stand)
    w.reset(d)
    d.qpos[:3] = [0.0, 0.0, 0.80]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    d.xfrc_applied[:] = 0.0
    mujoco.mj_forward(m, d)
    left_g, right_g, floor_id = foot_geom_sets(m)
    mg = float(m.body_mass.sum()) * 9.81
    cf = np.zeros(6)

    for _ in range(500):  # 1.0 s stabilisation
        w.step(m, d, [0.0, 0.0, 0.0])

    p0 = d.qpos[:2].copy()
    fn_hist = []
    n_steps = int(round(duration_s / SIM_DT))
    for k in range(n_steps):
        assert np.allclose(d.xfrc_applied, 0.0)
        w.step(m, d, [0.0, 0.0, 0.0])
        if (k + 1) % 10 == 0:
            _, _, fz = sample_contacts_and_fn(m, d, left_g, right_g, floor_id, cf)
            fn_hist.append(fz / mg)
            fell, _ = fell_check(d, deg)
            assert not fell
    drift = float(np.hypot(*(d.qpos[:2] - p0))) / duration_s
    return drift, float(np.mean(fn_hist))


@pytest.mark.parametrize("deg", [0.0, 5.0])
def test_g1_12dof_stable_stand_no_drift(deg):
    drift, fn_ratio = _run_stand_12dof(deg=deg, stable_stand=True, duration_s=8.0)
    assert drift < 0.01, f"Derive trop forte a {deg}deg: {drift:.4f} m/s"
    assert abs(fn_ratio - 1.0) < 0.05, f"FN/(mg) anormal: {fn_ratio:.4f}"


def test_g1_12dof_wake_walk_and_restop():
    m = build_12dof_model(deg=0.0, sole="spheres")
    d = mujoco.MjData(m)
    w = G1Walker(stable_stand=True)
    w.reset(d)
    d.qpos[:3] = [0.0, 0.0, 0.80]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    for _ in range(250):
        w.step(m, d, [0.0, 0.0, 0.0])
    x0 = float(d.qpos[0])
    for _ in range(1500):  # 3.0 s marche
        w.step(m, d, [0.45, 0.0, 0.0])
        assert not fell_check(d, 0.0)[0]
    assert float(d.qpos[0]) - x0 > 0.8
    for _ in range(1500):  # 3.0 s arret
        w.step(m, d, [0.0, 0.0, 0.0])
        assert not fell_check(d, 0.0)[0]
    x_stop = float(d.qpos[0])
    for _ in range(1000):  # 2.0 s immobile ensuite
        w.step(m, d, [0.0, 0.0, 0.0])
    assert abs(float(d.qpos[0]) - x_stop) < 0.03


def test_29h_and_door_model_compile():
    m29 = build_29h_model(deg=5.0, sole="capsules", payload_kg=2.0)
    assert m29.njnt >= 44
    assert np.allclose(m29.opt.gravity, [0.0, 0.0, -9.81])
    md = build_door_bench_model(sole="capsules")
    assert md.joint("door_hinge").axis[2] == pytest.approx(-1.0)
    assert md.joint("handle_hinge").id >= 0
    assert md.joint("latch_slide").id >= 0


@pytest.mark.skipif("gr00t_wbc" not in available_29h_policies(), reason="Politiques 29 ddl externes absentes")
def test_29h_gr00t_wbc_capsule_balance_and_payload():
    m = build_29h_model(deg=0.0, sole="capsules", payload_kg=2.0)
    d = mujoco.MjData(m)
    r = G129HandRunner(m, "gr00t_wbc", arm_override="arms_down", fingers="open")
    r.reset(d)
    mujoco.mj_forward(m, d)
    left_g, right_g, floor_id = foot_geom_sets(m)
    mg = float(m.body_mass.sum()) * 9.81
    cf = np.zeros(6)
    for _ in range(50):
        r.control_step(m, d, [0.0, 0.0, 0.0])
    p0 = d.qpos[:2].copy()
    fn = []
    for _ in range(150):  # 3.0 s a 50 Hz
        r.control_step(m, d, [0.0, 0.0, 0.0])
        _, _, fz = sample_contacts_and_fn(m, d, left_g, right_g, floor_id, cf)
        fn.append(fz / mg)
        assert not fell_check(d, 0.0)[0]
    drift = float(np.hypot(*(d.qpos[:2] - p0))) / 3.0
    assert drift < 0.02
    assert abs(float(np.mean(fn)) - 1.0) < 0.05

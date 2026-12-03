"""Mécanique de la porte à béquille : verrouillée béquille au repos, s'ouvre béquille abaissée."""
import mujoco
import numpy as np
import pytest

from talos2.poignee.scene import Porte, build


def _push_door(porte, handle_angle, torque=25.0, t=1.5):
    m, info = build(porte)
    d = mujoco.MjData(m)
    d.qpos[2] = -3.0          # robot sous le sol, hors de la scène (on teste la porte seule)
    hd = m.joint("handle_hinge").dofadr[0]
    dd = m.joint("door_hinge").dofadr[0]
    robot_dofs = [i for i in range(m.nv) if m.jnt_bodyid[m.dof_jntid[i]] not in info["door_bodies"]]
    for _ in range(int(t / m.opt.timestep)):
        d.qpos[:7] = [0, 0, -3.0, 1, 0, 0, 0]
        d.qvel[robot_dofs] = 0
        # béquille tenue à l'angle voulu par un couple PD (main simulée), porte poussée par un couple constant
        d.qfrc_applied[hd] = 40.0 * (handle_angle - d.qpos[info["handle_q"]]) - 0.5 * d.qvel[hd]
        d.qfrc_applied[dd] = torque
        mujoco.mj_step(m, d)
    return float(np.degrees(d.qpos[info["door_q"]])), float(d.qpos[info["latch_q"]])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_porte_verrouillee_bequille_au_repos(seed):
    porte = Porte.tirer(np.random.default_rng(seed))
    ang, _ = _push_door(porte, 0.0)
    assert ang < 2.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_porte_s_ouvre_bequille_abaissee(seed):
    porte = Porte.tirer(np.random.default_rng(seed))
    ang, latch = _push_door(porte, porte.angle_deverrouillage + 0.15)
    assert latch < -porte.latch_prot
    assert ang > 20.0


@pytest.mark.parametrize("seed", [0, 3])
def test_porte_reste_verrouillee_sous_le_seuil(seed):
    porte = Porte.tirer(np.random.default_rng(seed))
    ang, _ = _push_door(porte, porte.angle_deverrouillage - 0.08)
    assert ang < 2.0

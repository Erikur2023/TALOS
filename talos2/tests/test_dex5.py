import mujoco
import numpy as np
import pytest
from talos2.poignee.dex5 import PREFIX, TAU_DOIGT, RobotDex5, SCENE_KW, robot_spec
from talos2.poignee.scene import Porte, build


def test_dex5_compiles_and_limits_actuators():
    m = robot_spec().compile()
    ids = [i for i in range(m.nu) if m.actuator(i).name.startswith(PREFIX)]
    assert len(ids) == 20
    assert np.all(m.actuator_forcelimited[ids])
    np.testing.assert_allclose(m.actuator_forcerange[ids], np.tile([-TAU_DOIGT, TAU_DOIGT], (20, 1)))


def test_grip_closes_index_and_balance_stands():
    m, _ = build(Porte(door_x=5), **SCENE_KW)
    d = mujoco.MjData(m)
    robot = RobotDex5(m)
    robot.reset(m, d)
    for _ in range(100):
        robot.step(m, d)
    palm = m.body(PREFIX + 'base_link00').id
    tip = m.body(PREFIX + 'Link_24R').id
    initial = np.linalg.norm(d.xpos[tip] - d.xpos[palm])
    robot.grip = 1
    for _ in range(150):
        robot.step(m, d)
        assert not robot.fallen(d)
    final = np.linalg.norm(d.xpos[tip] - d.xpos[palm])
    assert final < initial

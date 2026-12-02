"""Verifie le modele Go2 charge dans l'env Playground (rl/go2_model.py)."""
import go2_model
go2_model.main()
go2_model.use_go2()
from mujoco_playground import registry
m = registry.load("Go1JoystickRoughTerrain").mj_model
print("knee frc", m.actuator_forcerange[2], "hip frc", m.actuator_forcerange[1], "friclos", m.dof_frictionloss[6:9],
      "foot", m.geom("FR").size[0], "mass", round(float(sum(m.body_mass)), 2))

"""Constructeurs de scenes MuJoCo (MjSpec) et capteurs de contact/chute pour l'equilibre du G1.

Conforme a .agents/rules/humanoid_physics_and_rl.md :
- Gravite terrestre -9,81 m/s^2 active a tout moment.
- Semelles capsules 18,6 x 5,4 cm (7 capsules par pied, reprises de unitree_rl_mjlab) en option / par defaut sur 29 ddl.
- Mesure exacte de la reaction normale au sol F_N / (m * g) via mj_contactForce.
"""
import os
import mujoco
import numpy as np

from ..mujoco_g1.g1_policy import G1_XML, gravity_orientation

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
G1_29H_XML = os.path.join(
    REPO_ROOT, "unitree_rl_gym", "resources", "robots", "g1_description", "g1_29dof_with_hand.xml"
)

# 7 capsules par pied (18,6 x 5,4 cm, unitree_rl_mjlab Apache-2.0)
CAPSULE_SOLES = {
    "left_ankle_roll_link": [
        ("left_foot1_collision", [0.075, -0.0265, -0.025], [0.7071067811865476, -0.01413930804485161, 0.7069654022425799, 0.0], [0.01, 0.025005, 0.0]),
        ("left_foot2_collision", [0.0395, -0.018, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.0835, 0.0]),
        ("left_foot3_collision", [0.039, -0.01, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.091, 0.0]),
        ("left_foot4_collision", [0.039, 0.0, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.093, 0.0]),
        ("left_foot5_collision", [0.039, 0.01, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.091, 0.0]),
        ("left_foot6_collision", [0.0395, 0.018, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.0835, 0.0]),
        ("left_foot7_collision", [0.075, 0.026, -0.025], [0.7071067811865476, 0.0, 0.7071067811865476, 0.0], [0.01, 0.025, 0.0]),
    ],
    "right_ankle_roll_link": [
        ("right_foot1_collision", [0.075, -0.026, -0.025], [0.7071067811865476, 0.0, 0.7071067811865476, 0.0], [0.01, 0.025, 0.0]),
        ("right_foot2_collision", [0.0395, -0.018, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.0835, 0.0]),
        ("right_foot3_collision", [0.039, -0.01, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.091, 0.0]),
        ("right_foot4_collision", [0.039, 0.0, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.093, 0.0]),
        ("right_foot5_collision", [0.039, 0.01, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.091, 0.0]),
        ("right_foot6_collision", [0.0395, 0.018, -0.025], [0.7071067811865476, 0.0, -0.7071067811865476, 0.0], [0.01, 0.0835, 0.0]),
        ("right_foot7_collision", [0.075, 0.026, -0.025], [0.7071067811865476, 0.0, 0.7071067811865476, 0.0], [0.01, 0.025, 0.0]),
    ],
}


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def yaw_quat(yaw):
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def proj_gravity(quat):
    """Vecteur gravite normalise dans le repere corps (R^T * [0, 0, -1])."""
    return gravity_orientation(quat)


def plane_z(x, deg):
    return float(np.tan(np.radians(deg)) * x)


def fell_check(d, deg=0.0):
    g = gravity_orientation(d.qpos[3:7])
    z_rel = float(d.qpos[2]) - plane_z(d.qpos[0], deg)
    tilt = float(np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0))))
    return (z_rel < 0.45 or float(g[2]) > -0.5), tilt


def add_incline_floor(spec, deg=0.0, friction=(0.8, 0.005, 0.0001)):
    for g in list(spec.geoms):
        if g.name == "floor":
            spec.delete(g)
    th = np.radians(deg)
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        quat=[np.cos(-th / 2), 0.0, np.sin(-th / 2), 0.0],
        contype=1,
        conaffinity=1,
        friction=list(friction),
    )


def replace_spheres_with_capsules(spec):
    for bname, caps in CAPSULE_SOLES.items():
        b = spec.body(bname)
        for g in list(b.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_SPHERE and abs(g.size[0] - 0.005) < 1e-4:
                spec.delete(g)
        for cname, pos, quat, size in caps:
            b.add_geom(
                name=cname,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=pos,
                quat=quat,
                size=size,
                contype=1,
                conaffinity=1,
                condim=3,
                priority=1,
                friction=[0.8, 0.005, 0.0001],
            )


def add_hand_payload_12dof(spec, mass_kg, pose="neutral"):
    if mass_kg <= 0:
        return
    positions = {
        "neutral": ([0.115774, 0.148678, 0.0952374], [0.115774, -0.148668, 0.0952374]),
        "arms_down": ([0.00, 0.16, -0.06], [0.00, -0.16, -0.06]),
        "arms_forward": ([0.42, 0.14, 0.22], [0.42, -0.14, 0.22]),
    }[pose]
    pelvis = spec.body("pelvis")
    m_each = float(mass_kg) / 2.0
    for side, pos in zip(("L", "R"), positions):
        pelvis.add_body(name=f"hand_payload_{side}", pos=pos, mass=m_each, inertia=[1e-4, 1e-4, 1e-4], explicitinertial=True)


def add_hand_payload_29h(spec, mass_kg, split="both"):
    if mass_kg <= 0:
        return
    targets = [("right_wrist_yaw_link", mass_kg)] if split == "right" else [
        ("left_wrist_yaw_link", mass_kg / 2.0),
        ("right_wrist_yaw_link", mass_kg / 2.0),
    ]
    for k, (bname, mk) in enumerate(targets):
        spec.body(bname).add_body(
            name=f"hand_payload_{k}", pos=[0.08, 0.0, 0.0], mass=float(mk), inertia=[1e-4, 1e-4, 1e-4], explicitinertial=True
        )


def _assert_gravity(m):
    if not np.allclose(m.opt.gravity, [0, 0, -9.81]):
        raise AssertionError(f"Gravite invalide: {m.opt.gravity}")


def build_12dof_model(deg=0.0, payload_kg=0.0, pose="neutral", sole="spheres", dt=0.002):
    s = mujoco.MjSpec.from_file(G1_XML)
    add_incline_floor(s, deg)
    if sole == "capsules":
        replace_spheres_with_capsules(s)
    if payload_kg > 0:
        add_hand_payload_12dof(s, payload_kg, pose=pose)
    s.option.timestep = dt
    m = s.compile()
    _assert_gravity(m)
    return m


def build_29h_model(deg=0.0, sole="capsules", payload_kg=0.0, split="both", dt=0.002):
    s = mujoco.MjSpec.from_file(G1_29H_XML)
    add_incline_floor(s, deg)
    if sole == "capsules":
        replace_spheres_with_capsules(s)
    if payload_kg > 0:
        add_hand_payload_29h(s, payload_kg, split=split)
    s.option.timestep = dt
    m = s.compile()
    _assert_gravity(m)
    return m


def build_door_bench_model(
    sole="capsules", door_x=0.42, door_y=-0.55, door_yaw_deg=0.0,
    handle_stiffness=2.5, door_mass=5.0, door_damping=0.6, dt=0.002,
):
    """Porte legere articulee + bequille a ressort + pene mecanique devant le G1 29 ddl."""
    s = mujoco.MjSpec.from_file(G1_29H_XML)
    add_incline_floor(s, 0.0)
    if sole == "capsules":
        replace_spheres_with_capsules(s)

    euler_d = [0.0, 0.0, float(np.radians(door_yaw_deg))]
    frame = s.worldbody.add_body(name="door_frame", pos=[door_x, door_y, 0.0], euler=euler_d)
    frame.add_geom(
        name="strike_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.015, 0.15],
        pos=[0.025, 0.82, 0.95], contype=1, conaffinity=1,
    )
    door = s.worldbody.add_body(name="door_leaf", pos=[door_x, door_y, 0.0], euler=euler_d)
    door.add_joint(
        name="door_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, -1],
        range=[-0.05, 1.57], damping=float(door_damping), frictionloss=0.1,
    )
    door.add_geom(
        name="door_panel", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.40, 1.0],
        pos=[0.0, 0.40, 1.015], mass=float(door_mass), contype=1, conaffinity=1,
    )
    handle = door.add_body(name="door_handle", pos=[-0.05, 0.42, 0.96])
    handle.add_joint(
        name="handle_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0],
        range=[-0.05, 0.95], stiffness=float(handle_stiffness), damping=0.2, frictionloss=0.05,
    )
    handle.add_geom(
        name="handle_stem", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.012, 0.025, 0],
        pos=[0.025, 0, 0], euler=[0, np.pi / 2, 0], mass=0.1,
    )
    handle.add_geom(
        name="handle_lever", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.014, 0.065, 0],
        pos=[-0.01, -0.06, 0], euler=[np.pi / 2, 0, 0], mass=0.15, friction=[1.0, 0.005, 0.0001],
    )
    latch = door.add_body(name="door_latch", pos=[0.0, 0.80, 0.95])
    latch.add_joint(
        name="latch_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0],
        range=[-0.04, 0.025], stiffness=10.0, damping=0.2,
    )
    latch.add_geom(
        name="latch_bolt", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.018, 0.012],
        pos=[0, 0.012, 0], mass=0.05,
    )
    eq = s.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="latch_slide", name2="handle_hinge")
    eq.data[:5] = [0.0, -0.05, 0.0, 0.0, 0.0]

    s.option.timestep = dt
    m = s.compile()
    _assert_gravity(m)
    return m


def foot_geom_sets(m):
    left_id = m.body("left_ankle_roll_link").id
    right_id = m.body("right_ankle_roll_link").id
    left_g = {g for g in range(m.ngeom) if m.geom_bodyid[g] == left_id and (m.geom_contype[g] or m.geom_conaffinity[g])}
    right_g = {g for g in range(m.ngeom) if m.geom_bodyid[g] == right_id and (m.geom_contype[g] or m.geom_conaffinity[g])}
    floor_id = m.geom("floor").id
    return left_g, right_g, floor_id


def sample_contacts_and_fn(m, d, left_g, right_g, floor_id, cf):
    lc = False
    rc = False
    fz = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 == floor_id or c.geom2 == floor_id:
            other = c.geom2 if c.geom1 == floor_id else c.geom1
            if other in left_g:
                lc = True
            elif other in right_g:
                rc = True
            mujoco.mj_contactForce(m, d, i, cf)
            fw = c.frame.reshape(3, 3).T @ cf[:3]
            fz += fw[2] if c.geom1 == floor_id else -fw[2]
    return lc, rc, float(fz)

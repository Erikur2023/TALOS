"""Banc de reference MuJoCo pour la politique G1 12 ddl.

Exemple : python -m talos2.marche.banc --seeds 0 1 2 --duration 8
Les vitesses sont des moyennes dans le repere du corps. Les scenes sont
deterministes a graine fixee et ne contiennent ni meuble ni force externe.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import mujoco
import numpy as np

from ..mujoco_g1.g1_policy import G1_XML, POLICY, G1Walker, SIM_DT, gravity_orientation
from ..recon_g1.building import WALLS, WALL_T, WALL_H, _wall_segments


COMMANDS = [(v, 0., 0.) for v in (.2, .3, .4, .5, .6, .7, .8)] + [
    (0., v, 0.) for v in (-.3, .3)] + [(0., 0., w) for w in (-1., -.6, .6, 1.)] + [
    (.3, 0., -.6), (.3, 0., .6), (.3, -.3, 0.), (.3, .3, 0.)]
POLICY_SHA256 = "cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d"


def verify_policy(path=POLICY):
    """Refuser tout TorchScript autre que le fichier Unitree verifie pour ce banc."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != POLICY_SHA256:
        raise ValueError(f"Empreinte de politique inattendue : {digest}")
    return digest


def build_scene(scene):
    if scene not in ("flat", "corridor"):
        raise ValueError(scene)
    spec = mujoco.MjSpec.from_file(G1_XML)
    spec.option.timestep = SIM_DT
    spec.option.gravity = [0., 0., -9.81]
    spec.worldbody.add_geom(name="bench_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[40., 40., .1])
    if scene == "corridor":
        for i, (x0, y0, x1, y1, doors) in enumerate(WALLS):
            for j, (center, half, direction) in enumerate(_wall_segments(x0, y0, x1, y1, doors)):
                spec.worldbody.add_geom(name=f"bench_wall_{i}_{j}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[*center, WALL_H / 2], size=[half + WALL_T / 2, WALL_T / 2, WALL_H / 2],
                    euler=[0., 0., float(np.arctan2(direction[1], direction[0]))], group=2)
    return spec.compile()


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def measure(model, cmd, seed, duration, scene):
    if not np.isfinite(duration) or duration <= 0 or round(duration / SIM_DT) < 1:
        raise ValueError("duree trop courte ou non finie")
    verify_policy()
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(model)
    # ASSUMPTION: petites variations initiales ; la graine 0 correspond au depart nominal.
    offset = np.zeros(3) if seed == 0 else rng.uniform([-.03, -.03, -.02], [.03, .03, .02])
    x, y = (0.9, 6.) if scene == "corridor" else (0., 0.)
    d.qpos[:3] = [x + offset[0], y + offset[1], .8]
    d.qpos[3:7] = [np.cos(offset[2] / 2), 0., 0., np.sin(offset[2] / 2)]
    walker = G1Walker()
    walker.reset(d)
    mujoco.mj_forward(model, d)
    wall_ids = {i for i in range(model.ngeom)
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("bench_wall_")}
    def fallen():
        return bool(d.qpos[2] < .45 or gravity_orientation(d.qpos[3:7])[2] > -.5)
    # La stabilisation fait partie du run : toute chute est un echec.
    for _ in range(round(1 / SIM_DT)):
        walker.step(model, d, [0., 0., 0.])
        if fallen():
            return {"seed": seed, "scene": scene, "command": list(cmd), "fallen": True,
                    "failure_phase": "stabilisation", "duration_s": 0.}
    start = d.qpos[:2].copy()
    start_yaw = previous_yaw = yaw_of(d.qpos[3:7])
    yaw_total = 0.
    body_delta = np.zeros(2)
    previous_xy = start.copy()
    contacts = 0
    in_contact = False
    rotation_times = {"90": None, "180": None}
    steps = 0
    for i in range(round(duration / SIM_DT)):
        walker.step(model, d, cmd)
        steps += 1
        yaw = yaw_of(d.qpos[3:7])
        dyaw = (yaw - previous_yaw + np.pi) % (2 * np.pi) - np.pi
        mean_yaw = previous_yaw + dyaw / 2
        delta = d.qpos[:2] - previous_xy
        c, s = np.cos(mean_yaw), np.sin(mean_yaw)
        body_delta += [c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]]
        previous_xy = d.qpos[:2].copy()
        previous_yaw = yaw
        yaw_total += dyaw
        for degrees in (90, 180):
            if rotation_times[str(degrees)] is None and abs(yaw_total) >= np.deg2rad(degrees):
                rotation_times[str(degrees)] = round(steps * SIM_DT, 3)
        touching = any(c.geom1 in wall_ids or c.geom2 in wall_ids for c in d.contact[:d.ncon])
        contacts += int(touching and not in_contact)
        in_contact = touching
        if fallen():
            break
    elapsed = steps * SIM_DT
    displacement = d.qpos[:2] - start
    lateral = -np.sin(start_yaw) * displacement[0] + np.cos(start_yaw) * displacement[1]
    return {"seed": seed, "scene": scene, "command": list(cmd), "duration_s": elapsed,
            "fallen": fallen(), "wall_contacts": contacts, "mean_body_vx_m_s": float(body_delta[0] / elapsed),
            "mean_body_vy_m_s": float(body_delta[1] / elapsed), "mean_wz_rad_s": float(yaw_total / elapsed),
            "lateral_displacement_m": float(lateral), "rotation_s": rotation_times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--duration", type=float, default=8.)
    parser.add_argument("--scenes", nargs="+", choices=["flat", "corridor"], default=["flat", "corridor"])
    parser.add_argument("--out", type=Path, default=Path("results/marche_banc"))
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration doit etre strictement positive et finie")
    args.out.mkdir(parents=True, exist_ok=True)
    runs = []
    for scene in args.scenes:
        model = build_scene(scene)
        for seed in args.seeds:
            for cmd in COMMANDS:
                result = measure(model, cmd, seed, args.duration, scene)
                runs.append(result)
                print(f"{scene} seed={seed} cmd={cmd} fall={result['fallen']}", flush=True)
    payload = {"config": {"seeds": args.seeds, "duration_s": args.duration, "scenes": args.scenes,
                          "policy_sha256": verify_policy(), "mujoco_version": mujoco.__version__,
                          "numpy_version": np.__version__, "python_version": platform.python_version(),
                          "assumption": "seed 0 nominal; autres graines: petites variations de pose initiale"},
               "runs": runs}
    (args.out / "banc.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Banc de marche G1", "", "Scene couloir : murs du plan fixe sans mobilier.",
             "Les contacts sont des debuts de contact physique, sensibles aux intermittences du solveur.", "",
             "| scene | graine | consigne vx, vy, wz | vx mesure | vy mesure | wz mesure | chute | contacts |",
             "|---|---:|---|---:|---:|---:|---|---:|"]
    for r in runs:
        fmt = lambda k: f"{r[k]:.3f}" if k in r else "n/a"
        lines.append(f"| {r['scene']} | {r['seed']} | {r['command']} | {fmt('mean_body_vx_m_s')} | "
                     f"{fmt('mean_body_vy_m_s')} | {fmt('mean_wz_rad_s')} | {r['fallen']} | {r.get('wall_contacts', 'n/a')} |")
    (args.out / "banc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

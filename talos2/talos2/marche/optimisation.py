"""Essai local de reglages de suivi sur un trajet de couloir et une porte.

La selection se fait sur une graine, puis les reglages sont evalues sur d'autres
graines. Ce banc simplifie ne remplace pas une campagne de missions meublees.
Il ne modifie pas la politique ni le controleur de la mission.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .banc import build_scene, verify_policy, yaw_of
from ..mujoco_g1.g1_policy import G1Walker, SIM_DT, gravity_orientation
from ..recon_g1.explore import follow


def path_points():
    # Entree du couloir jusqu'a la porte du salon puis a l'interieur de la piece.
    corners = np.array([[.9, 6.], [3., 6.], [3., 4.], [3., 3.5]])
    points = []
    for a, b in zip(corners[:-1], corners[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / .1)))
        points.extend(a + (b - a) * (i / n) for i in range(n))
    return np.vstack([points, corners[-1]])


def candidate_follow(path, x, y, yaw, *, vmax, gain, power):
    """Poursuite experimentale : ralentit progressivement pendant un virage."""
    d = np.hypot(path[:, 0] - x, path[:, 1] - y)
    j = int(np.argmin(d))
    while j < len(path) - 1 and d[j] < .5:
        j += 1
    error = (np.arctan2(path[j, 1] - y, path[j, 0] - x) - yaw + np.pi) % (2 * np.pi) - np.pi
    return float(vmax * max(0., np.cos(error)) ** power), float(np.clip(gain * error, -.6, .6))


def run(model, seed, controller, tmax=35.):
    verify_policy()
    rng = np.random.default_rng(seed)
    offset = np.zeros(3) if seed == 0 else rng.uniform([-.03, -.03, -.02], [.03, .03, .02])
    data = mujoco.MjData(model)
    data.qpos[:3] = [.9 + offset[0], 6. + offset[1], .8]
    data.qpos[3:7] = [np.cos(offset[2] / 2), 0., 0., np.sin(offset[2] / 2)]
    walker = G1Walker()
    walker.reset(data)
    mujoco.mj_forward(model, data)
    wall_ids = {i for i in range(model.ngeom)
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("bench_wall_")}
    path = path_points()
    def failed():
        return bool(data.qpos[2] < .45 or gravity_orientation(data.qpos[3:7])[2] > -.5)
    def touched():
        return any(c.geom1 in wall_ids or c.geom2 in wall_ids for c in data.contact[:data.ncon])
    for _ in range(round(1 / SIM_DT)):
        walker.step(model, data, [0., 0., 0.])
        if failed() or touched():
            return {"seed": seed, "success": False, "reason": "stabilisation", "time_s": 0.}
    distance, t, prev = 0., 0., data.qpos[:2].copy()
    reason = "temps limite"
    while t < tmax:
        x, y = data.qpos[:2]
        if np.hypot(*(path[-1] - [x, y])) < .4:
            reason = "arrivee"
            break
        yaw = yaw_of(data.qpos[3:7])
        if controller is None:
            vx, wz = follow(path, x, y, yaw)
        else:
            vx, wz = candidate_follow(path, x, y, yaw, **controller)
        for _ in range(round(.1 / SIM_DT)):
            walker.step(model, data, [vx, 0., wz])
            distance += float(np.linalg.norm(data.qpos[:2] - prev))
            prev = data.qpos[:2].copy()
            t += SIM_DT
            if failed() or touched():
                reason = "chute" if failed() else "contact mur"
                break
        if reason in ("chute", "contact mur"):
            break
    return {"seed": seed, "success": reason == "arrivee", "reason": reason,
            "time_s": round(t, 3), "distance_m": round(distance, 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-seed", type=int, default=0)
    p.add_argument("--validation-seeds", nargs="+", type=int, default=[1, 2])
    p.add_argument("--out", type=Path, default=Path("results/marche_banc/optimisation.json"))
    a = p.parse_args()
    if a.train_seed in a.validation_seeds or len(set(a.validation_seeds)) != len(a.validation_seeds):
        p.error("les graines d'entrainement et de validation doivent etre distinctes")
    model = build_scene("corridor")
    variants = [None, {"vmax": .45, "gain": 1.8, "power": 1.},
                {"vmax": .55, "gain": 1.8, "power": 1.},
                {"vmax": .45, "gain": 2.4, "power": 2.}]
    training = []
    for i, variant in enumerate(variants):
        result = run(model, a.train_seed, variant)
        training.append(result)
        print(f"entrainement {i}: {result}", flush=True)
    eligible = [i for i, r in enumerate(training) if r["success"]]
    winner = min(eligible, key=lambda i: training[i]["time_s"]) if eligible else None
    validation = {}
    for i in sorted({0, winner} - {None}):
        validation[str(i)] = []
        for seed in a.validation_seeds:
            r = run(model, seed, variants[i])
            validation[str(i)].append(r)
            print(f"validation {i}: {r}", flush=True)
    # La selection sur une graine ne constitue pas a elle seule une validation.
    chosen = validation.get(str(winner), []) if winner is not None else []
    base = validation.get("0", [])
    validated = bool(winner not in (None, 0) and len(chosen) == len(a.validation_seeds)
                     and all(r["success"] for r in chosen)
                     and all(r["success"] for r in base)
                     and sum(r["time_s"] for r in chosen) < sum(r["time_s"] for r in base))
    output = {"policy_sha256": verify_policy(), "train_seed": a.train_seed,
              "validation_seeds": a.validation_seeds, "variants": variants,
              "training": training, "selected_index": winner, "validation": validation,
              "faster_on_validation_path": validated,
              "limitations": "Un trajet, murs sans mobilier, pose vraie; aucune integration a la mission."}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

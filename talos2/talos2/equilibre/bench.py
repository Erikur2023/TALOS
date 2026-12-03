"""Banc reproductible d'equilibre G1 (12 ddl et 29 ddl avec mains Dex3-1 + porte articulee).

Usage (depuis talos2/) :
  python -m talos2.equilibre.bench --procs 8 --out results/equilibre_bench.json
  python -m talos2.equilibre.bench --door-only --out results/equilibre_door.json
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import mujoco
import numpy as np

from ..mujoco_g1.g1_policy import G1Walker, SIM_DT
from .models import (
    build_12dof_model,
    build_29h_model,
    build_door_bench_model,
    fell_check,
    foot_geom_sets,
    sample_contacts_and_fn,
    yaw_of,
    yaw_quat,
)
from .policies_29h import G129HandRunner, available_29h_policies


def _stand_12(job):
    deg, seed, yaw_deg, payload_kg, pose, sole, stable_stand = job
    m = build_12dof_model(deg=deg, payload_kg=payload_kg, pose=pose, sole=sole)
    d = mujoco.MjData(m)
    W = G1Walker(stable_stand=stable_stand)
    W.reset(d)
    rng = np.random.default_rng(1000 + seed)
    yaw0 = np.radians(yaw_deg) + (0.0 if seed == 0 else float(rng.uniform(-0.1, 0.1)))
    d.qpos[:3] = [0.0, 0.0, 0.80]
    d.qpos[3:7] = yaw_quat(yaw0)
    d.qvel[:] = 0
    d.xfrc_applied[:] = 0
    mujoco.mj_forward(m, d)
    left_g, right_g, floor_id = foot_geom_sets(m)
    mg = float(m.body_mass.sum()) * 9.81
    cf = np.zeros(6)

    for _ in range(500):
        W.step(m, d, [0, 0, 0])

    p0 = d.qpos[:2].copy()
    lc_h, rc_h, fn_h, tilt_h = [], [], [], []
    fell = False
    for k in range(int(30.0 / SIM_DT)):
        W.step(m, d, [0, 0, 0])
        if (k + 1) % 10 == 0:
            lc, rc, fz = sample_contacts_and_fn(m, d, left_g, right_g, floor_id, cf)
            lc_h.append(lc)
            rc_h.append(rc)
            fn_h.append(fz / mg)
            f, tilt = fell_check(d, deg)
            tilt_h.append(tilt)
            if f:
                fell = True
                break
    T = max(len(lc_h) * 0.02, 0.02)
    dp = d.qpos[:2] - p0
    lc_a, rc_a = np.array(lc_h, bool), np.array(rc_h, bool)
    l_td = int(np.sum((~lc_a[:-1]) & lc_a[1:])) if len(lc_a) > 1 else 0
    r_td = int(np.sum((~rc_a[:-1]) & rc_a[1:])) if len(rc_a) > 1 else 0
    return {
        "stable_stand": stable_stand, "deg": deg, "seed": seed, "yaw_deg": yaw_deg,
        "payload_kg": payload_kg, "pose": pose, "sole": sole, "fell": fell,
        "drift_speed_m_s": round(float(np.hypot(*dp) / T), 4),
        "double_support_pct": round(100.0 * float((lc_a & rc_a).mean()), 1),
        "step_freq_hz": round((l_td + r_td) / (2.0 * T), 2),
        "max_tilt_deg": round(float(np.max(tilt_h)), 2),
        "mean_fn_over_mg": round(float(np.mean(fn_h)), 4),
    }


def _push_12(job):
    state, J, dir_deg, t_push, stable_stand, payload_kg, pose = job
    m = build_12dof_model(deg=0.0, payload_kg=payload_kg, pose=pose, sole="spheres")
    d = mujoco.MjData(m)
    W = G1Walker(stable_stand=stable_stand)
    W.reset(d)
    d.qpos[:3] = [0.0, 0.0, 0.80]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0
    d.xfrc_applied[:] = 0
    mujoco.mj_forward(m, d)
    pelvis_id = m.body("pelvis").id
    cmd = [0.45, 0.0, 0.0] if state == "walking" else [0.0, 0.0, 0.0]
    for _ in range(500):
        W.step(m, d, [0, 0, 0])
    for _ in range(int(round((t_push - 1.0) / SIM_DT))):
        W.step(m, d, cmd)
        if fell_check(d, 0.0)[0]:
            return {
                "stable_stand": stable_stand, "state": state, "J": J,
                "dir_deg": dir_deg, "payload_kg": payload_kg, "pose": pose, "fell": True,
            }

    ang = yaw_of(d.qpos[3:7]) + np.radians(dir_deg)
    F = J / 0.10
    d.xfrc_applied[pelvis_id, :3] = [F * np.cos(ang), F * np.sin(ang), 0.0]
    fell = False
    for _ in range(50):
        W.step(m, d, cmd)
        if fell_check(d, 0.0)[0]:
            fell = True
            break
    d.xfrc_applied[:] = 0.0
    if not fell:
        for _ in range(int(5.0 / SIM_DT)):
            W.step(m, d, cmd)
            if fell_check(d, 0.0)[0]:
                fell = True
                break
    return {
        "stable_stand": stable_stand, "state": state, "J": J,
        "dir_deg": dir_deg, "payload_kg": payload_kg, "pose": pose, "fell": fell,
    }


def _stop_12(job):
    deg, seed, stable_stand, payload_kg, pose = job
    m = build_12dof_model(deg=deg, payload_kg=payload_kg, pose=pose, sole="spheres")
    d = mujoco.MjData(m)
    W = G1Walker(stable_stand=stable_stand)
    W.reset(d)
    rng = np.random.default_rng(2000 + seed)
    d.qpos[:3] = [0.0, 0.0, 0.80]
    d.qpos[3:7] = yaw_quat(float(rng.uniform(-0.1, 0.1)))
    d.qvel[:] = 0
    d.xfrc_applied[:] = 0
    mujoco.mj_forward(m, d)
    for _ in range(500):
        W.step(m, d, [0, 0, 0])
    p_start = d.qpos[:2].copy()
    fell = False
    for _ in range(int(4.0 / SIM_DT)):
        W.step(m, d, [0.45, 0.0, 0.0])
        if fell_check(d, deg)[0]:
            fell = True
            break
    p_stop = d.qpos[:2].copy()
    max_over = 0.0
    if not fell:
        for k in range(int(4.0 / SIM_DT)):
            W.step(m, d, [0, 0, 0])
            fwd = float(d.qpos[0] - p_stop[0])
            max_over = max(max_over, fwd)
            if k == int(2.0 / SIM_DT) - 1:
                d_2s = float(np.hypot(*(d.qpos[:2] - p_stop)))
            if fell_check(d, deg)[0]:
                fell = True
                break
        if fell:
            d_2s = float("nan")
    else:
        d_2s = float("nan")
    return {
        "stable_stand": stable_stand, "deg": deg, "seed": seed,
        "payload_kg": payload_kg, "pose": pose, "fell": fell,
        "v_walk_m_s": round(float(np.hypot(*(p_stop - p_start)) / 4.0), 3),
        "d_2s_m": round(d_2s, 3) if np.isfinite(d_2s) else None,
        "overshoot_m": round(max_over, 3),
    }


def _stand_29h(job):
    policy_key, deg, sole, payload_kg, arm_override, npz_path = job
    m = build_29h_model(deg=deg, sole=sole, payload_kg=payload_kg, split="both")
    d = mujoco.MjData(m)
    runner = G129HandRunner(m, policy_key, arm_override=arm_override, fingers="open", npz_path=npz_path)
    runner.reset(d, yaw=0.0)
    mujoco.mj_forward(m, d)
    left_g, right_g, floor_id = foot_geom_sets(m)
    mg = float(m.body_mass.sum()) * 9.81
    cf = np.zeros(6)

    for _ in range(50):
        runner.control_step(m, d, [0, 0, 0])

    p0 = d.qpos[:2].copy()
    lc_h, rc_h, fn_h, tilt_h = [], [], [], []
    fell = False
    for _ in range(500):  # 10.0 s a 50 Hz
        runner.control_step(m, d, [0, 0, 0])
        lc, rc, fz = sample_contacts_and_fn(m, d, left_g, right_g, floor_id, cf)
        lc_h.append(lc)
        rc_h.append(rc)
        fn_h.append(fz / mg)
        f, tilt = fell_check(d, deg)
        tilt_h.append(tilt)
        if f:
            fell = True
            break
    T = max(len(lc_h) * 0.02, 0.02)
    lc_a, rc_a = np.array(lc_h, bool), np.array(rc_h, bool)
    return {
        "policy": policy_key, "deg": deg, "sole": sole, "payload_kg": payload_kg,
        "arm_override": arm_override or "policy", "fell": fell,
        "drift_speed_m_s": round(float(np.hypot(*(d.qpos[:2] - p0)) / T), 4),
        "double_support_pct": round(100.0 * float((lc_a & rc_a).mean()), 1),
        "max_tilt_deg": round(float(np.max(tilt_h)), 2),
        "mean_fn_over_mg": round(float(np.mean(fn_h)), 4),
    }


def _push_29h(job):
    policy_key, state, J, dir_deg, sole, arm_override, payload_kg, npz_path = job
    m = build_29h_model(deg=0.0, sole=sole, payload_kg=payload_kg, split="both")
    d = mujoco.MjData(m)
    runner = G129HandRunner(m, policy_key, arm_override=arm_override, fingers="open", npz_path=npz_path)
    runner.reset(d, yaw=0.0)
    mujoco.mj_forward(m, d)
    pelvis_id = m.body("pelvis").id
    cmd = [0.45, 0.0, 0.0] if state == "walking" else [0.0, 0.0, 0.0]
    for _ in range(50):
        runner.control_step(m, d, [0, 0, 0])
    for _ in range(100):
        runner.control_step(m, d, cmd)
        if fell_check(d, 0.0)[0]:
            return {"policy": policy_key, "state": state, "J": J, "dir_deg": dir_deg, "fell": True}

    ang = yaw_of(d.qpos[3:7]) + np.radians(dir_deg)
    F = J / 0.10
    d.xfrc_applied[pelvis_id, :3] = [F * np.cos(ang), F * np.sin(ang), 0.0]
    fell = False
    for _ in range(5):  # 0.10 s a 50 Hz
        runner.control_step(m, d, cmd)
        if fell_check(d, 0.0)[0]:
            fell = True
            break
    d.xfrc_applied[:] = 0.0
    if not fell:
        for _ in range(250):  # 5.0 s recuperation
            runner.control_step(m, d, cmd)
            if fell_check(d, 0.0)[0]:
                fell = True
                break
    return {"policy": policy_key, "state": state, "J": J, "dir_deg": dir_deg, "fell": fell}


def _door_trial(job):
    policy_key, sole, door_x, door_yaw_deg, handle_stiffness, door_mass, arm_mode, npz_path = job
    m = build_door_bench_model(
        sole=sole, door_x=door_x, door_yaw_deg=door_yaw_deg,
        handle_stiffness=handle_stiffness, door_mass=door_mass,
    )
    d = mujoco.MjData(m)
    runner = G129HandRunner(m, policy_key, arm_override=arm_mode, fingers="open", npz_path=npz_path)
    runner.reset(d, yaw=0.0)
    mujoco.mj_forward(m, d)

    left_g, right_g, floor_id = foot_geom_sets(m)
    door_bodies = {m.body(n).id for n in ("door_frame", "door_leaf", "door_handle", "door_latch")}
    robot_mass = sum(float(m.body_mass[i]) for i in range(1, m.nbody) if i not in door_bodies)
    mg = robot_mass * 9.81
    cf = np.zeros(6)
    h_qadr = m.joint("handle_hinge").qposadr[0]
    d_qadr = m.joint("door_hinge").qposadr[0]
    l_qadr = m.joint("latch_slide").qposadr[0]
    lever_id = m.geom("handle_lever").id
    wrist_id = m.body("right_wrist_yaw_link").id

    # Phase 1: stabilisation 1.2 s
    for _ in range(60):
        runner.control_step(m, d, [0, 0, 0])

    p0 = d.qpos[:2].copy()
    max_handle = 0.0
    max_door = 0.0
    min_latch = 0.0
    max_tilt = 0.0
    fn_h = []
    fell = False

    phase = "approach"
    t_phase = 0.0
    aligned_steps = 0

    # Phases dynamiques fermees (pas de triche physique, retour geometrique poignet/bequille)
    for step in range(550):  # jusqu'a 11.0 s a 50 Hz
        t_phase += 0.02
        dx_hw = float(d.geom_xpos[lever_id, 0] - d.xpos[wrist_id, 0])
        dy_hw = float(d.geom_xpos[lever_id, 1] - d.xpos[wrist_id, 1])
        lat_yaw = float(np.clip(2.2 * dy_hw, -0.35, 0.35))

        if phase == "approach":
            a = min(1.0, t_phase / 0.8)
            yaw_err = -yaw_of(d.qpos[3:7])
            # right_wrist_yaw_link est ~6 cm derriere le centre paume/doigts
            vx = float(np.clip(2.4 * (dx_hw - 0.055), -0.06, 0.28)) if t_phase > 0.2 else 0.0
            vy = float(np.clip(2.0 * (dy_hw + 0.005), -0.10, 0.10)) if t_phase > 0.2 else 0.0
            cmd = [vx, vy, float(np.clip(1.6 * yaw_err, -0.3, 0.3))]
            custom = {
                22: (1 - a) * 0.05 + a * (-0.98),
                23: -0.05 + 0.4 * lat_yaw,
                24: lat_yaw,
                25: (1 - a) * 0.20 + a * 0.15,
                26: a * (-1.57),
                27: 0.0,
                28: 0.0,
            }
            if abs(dx_hw - 0.055) < 0.035 and abs(dy_hw + 0.005) < 0.035 and t_phase >= 0.8:
                aligned_steps += 1
            else:
                aligned_steps = 0
            if aligned_steps >= 5 or t_phase >= 3.0:
                phase = "grip"
                t_phase = 0.0
        elif phase == "grip":
            runner.set_fingers("closed")
            # Maintenir le suivi poignet/levier pour compenser la derive d'arret
            vx = float(np.clip(2.0 * (dx_hw - 0.055), -0.04, 0.18))
            vy = float(np.clip(1.8 * (dy_hw + 0.005), -0.08, 0.08))
            cmd = [vx, vy, float(np.clip(-1.5 * yaw_of(d.qpos[3:7]), -0.25, 0.25))]
            custom = {
                22: -0.98, 23: -0.05 + 0.4 * lat_yaw, 24: lat_yaw,
                25: 0.15, 26: -1.57, 27: 0.0, 28: 0.0,
            }
            if t_phase >= 0.6:
                phase = "depress"
                t_phase = 0.0
        elif phase == "depress":
            a = min(1.0, t_phase / 1.4)
            # Conserver la main sur le levier pendant l'abaissement (precharge progressive si ressort raide)
            vx = float(np.clip(1.8 * (dx_hw - 0.055), -0.03, 0.14))
            vy = float(np.clip(1.6 * (dy_hw + 0.005), -0.06, 0.06))
            cmd = [vx, vy, float(np.clip(-1.5 * yaw_of(d.qpos[3:7]), -0.25, 0.25))]
            extra = min(0.24, max(0.0, 0.25 * (t_phase - 0.8))) if d.qpos[l_qadr] > -0.026 else 0.0
            custom = {
                15: (1 - a) * 0.05 + a * (-1.05), 16: 0.08, 17: 0.0,
                18: (1 - a) * 0.20 + a * 0.25, 19: 0.0, 20: 0.0, 21: 0.0,
                22: (1 - a) * (-0.98) + a * (-0.34) + extra,
                23: -0.05 + 0.25 * lat_yaw,
                24: 0.4 * lat_yaw,
                25: (1 - a) * 0.15 + a * 0.58 + 0.5 * extra,
                26: -1.57,
                27: 0.0,
                28: 0.0,
            }
            if d.qpos[l_qadr] <= -0.026 or t_phase >= 2.0:
                phase = "push"
                t_phase = 0.0
        else:
            # Poussee bimanuelle : droite garde la bequille abaissee jusqu'a franchir la gache, gauche pousse le vantail
            door_deg_now = float(np.degrees(d.qpos[d_qadr]))
            yaw_err = -yaw_of(d.qpos[3:7])
            cmd = [0.28, 0.0, float(np.clip(1.8 * yaw_err, -0.3, 0.3))]
            a_l = min(1.0, t_phase / 1.5)
            l_arm = {
                15: (1 - a_l) * (-1.05) + a_l * (-1.35), 16: 0.05, 17: 0.0,
                18: (1 - a_l) * 0.25 + a_l * 0.05, 19: 0.0, 20: 0.0, 21: 0.0,
            }
            if door_deg_now < 6.0 and t_phase < 1.6:
                custom = {
                    **l_arm,
                    22: -0.30, 23: -0.05, 24: 0.0,
                    25: 0.62, 26: -1.57, 27: 0.0, 28: 0.0,
                }
            else:
                a = min(1.0, t_phase / 1.8)
                custom = {
                    **l_arm,
                    22: (1 - a) * (-0.45) + a * (-1.15),
                    23: -0.05,
                    24: 0.0,
                    25: (1 - a) * 0.50 + a * 0.10,
                    26: -1.57,
                    27: 0.0,
                    28: 0.0,
                }

        runner.control_step(m, d, cmd, custom_arm_targets=custom)
        max_handle = max(max_handle, float(np.degrees(d.qpos[h_qadr])))
        max_door = max(max_door, float(np.degrees(d.qpos[d_qadr])))
        min_latch = min(min_latch, float(d.qpos[l_qadr]))
        _, _, fz = sample_contacts_and_fn(m, d, left_g, right_g, floor_id, cf)
        fn_h.append(fz / mg)
        f, tilt = fell_check(d, 0.0)
        max_tilt = max(max_tilt, tilt)
        if f:
            fell = True
            break

    return {
        "policy": policy_key, "sole": sole, "door_x": door_x, "door_yaw_deg": door_yaw_deg,
        "handle_stiffness": handle_stiffness, "door_mass": door_mass,
        "fell": fell,
        "max_handle_deg": round(max_handle, 1),
        "min_latch_mm": round(1000.0 * min_latch, 1),
        "max_door_deg": round(max_door, 1),
        "opened_10deg": (not fell) and (max_door >= 10.0),
        "max_tilt_deg": round(max_tilt, 2),
        "drift_m": round(float(np.hypot(*(d.qpos[:2] - p0))), 3),
        "mean_fn_over_mg": round(float(np.mean(fn_h)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="results/equilibre_bench.json")
    ap.add_argument("--door-only", action="store_true")
    ap.add_argument("--npz", default=None)
    args = ap.parse_args()

    t0 = time.time()
    out = {}
    pols = available_29h_policies()
    if args.npz and os.path.exists(args.npz):
        pols.append("np_g1")

    with mp.Pool(args.procs) as pool:
        if not args.door_only:
            print("=== 12 ddl : stand (stable_stand=False vs True, 30 s) ===", flush=True)
            j_stand = [
                (deg, s, 0, 0.0, "neutral", "spheres", ss)
                for ss in (False, True) for deg in (0, 3, 5, 8) for s in range(5)
            ] + [
                (deg, 0, 0, 2.0, "arms_down", "spheres", ss)
                for ss in (False, True) for deg in (0, 5)
            ]
            r_stand = pool.map(_stand_12, j_stand, chunksize=1)
            out["stand_12dof"] = r_stand
            for ss in (False, True):
                for deg in (0, 3, 5, 8):
                    sub = [r for r in r_stand if r["stable_stand"] == ss and r["deg"] == deg and r["payload_kg"] == 0.0]
                    print(
                        f"  stand={str(ss):5s} {deg}deg: falls={sum(r['fell'] for r in sub)}/{len(sub)} "
                        f"med_v={np.median([r['drift_speed_m_s'] for r in sub]):.4f} m/s "
                        f"freq={np.median([r['step_freq_hz'] for r in sub]):.2f} Hz "
                        f"DS={np.median([r['double_support_pct'] for r in sub]):.1f}% "
                        f"FN/mg={np.median([r['mean_fn_over_mg'] for r in sub]):.4f}",
                        flush=True,
                    )
                sub_p = [r for r in r_stand if r["stable_stand"] == ss and r["payload_kg"] == 2.0]
                print(
                    f"  stand={str(ss):5s} 2kg arms_down: 0deg={sub_p[0]['drift_speed_m_s']:.4f} "
                    f"5deg={sub_p[1]['drift_speed_m_s']:.4f} m/s",
                    flush=True,
                )

            print("=== 12 ddl : poussees 0.1 s (8 dirs x 3 phases, 25..40 N.s) ===", flush=True)
            j_push = [
                (state, J, dd, tp, ss, 0.0, "neutral")
                for ss in (False, True)
                for state in ("standing", "walking")
                for J in (25.0, 35.0, 40.0)
                for dd in range(0, 360, 45)
                for tp in (1.5, 1.75, 2.0)
            ]
            r_push = pool.map(_push_12, j_push, chunksize=1)
            out["push_12dof"] = r_push
            for ss in (False, True):
                for state in ("standing", "walking"):
                    row = []
                    for J in (25.0, 35.0, 40.0):
                        sub = [r for r in r_push if r["stable_stand"] == ss and r["state"] == state and r["J"] == J]
                        row.append(f"{int(J)}N.s:{sum(r['fell'] for r in sub)}/{len(sub)}")
                    print(f"  stand={str(ss):5s} {state:8s}: " + " | ".join(row), flush=True)

            print("=== 12 ddl : arret franc apres 0.45 m/s (plat et -5 deg) ===", flush=True)
            j_stop = [
                (deg, s, ss, 0.0, "neutral")
                for ss in (False, True) for deg in (0, -5) for s in range(3)
            ]
            r_stop = pool.map(_stop_12, j_stop, chunksize=1)
            out["stop_12dof"] = r_stop
            for ss in (False, True):
                for deg in (0, -5):
                    sub = [r for r in r_stop if r["stable_stand"] == ss and r["deg"] == deg]
                    print(
                        f"  stand={str(ss):5s} {deg:+2d}deg: falls={sum(r['fell'] for r in sub)}/{len(sub)} "
                        f"med_d2s={np.median([r['d_2s_m'] for r in sub if r['d_2s_m'] is not None]):.3f} m "
                        f"med_over={np.median([r['overshoot_m'] for r in sub]):.3f} m",
                        flush=True,
                    )

            print(f"=== 29 ddl + Dex3-1 : stand/pente/bras/charges ({pols}) ===", flush=True)
            j_29s = [
                (pk, deg, sole, m_kg, arm, args.npz)
                for pk in pols
                for (deg, sole, m_kg, arm) in (
                    (0, "spheres", 0.0, None),
                    (0, "capsules", 0.0, None),
                    (5, "capsules", 0.0, None),
                    (0, "capsules", 2.0, "arms_down"),
                )
            ]
            r_29s = pool.map(_stand_29h, j_29s, chunksize=1)
            out["stand_29h"] = r_29s
            for r in r_29s:
                print(
                    f"  {r['policy']:14s} {r['sole']:8s} {r['deg']}deg {r['payload_kg']}kg ({r['arm_override']:9s}): "
                    f"fell={str(r['fell']):5s} v={r['drift_speed_m_s']:.4f} m/s DS={r['double_support_pct']:.1f}%",
                    flush=True,
                )

            print(f"=== 29 ddl + Dex3-1 : poussees 45 N.s ({pols}) ===", flush=True)
            j_29p = [
                (pk, state, 45.0, dd, "capsules", None, 0.0, args.npz)
                for pk in pols for state in ("standing", "walking") for dd in range(0, 360, 45)
            ]
            r_29p = pool.map(_push_29h, j_29p, chunksize=1)
            out["push_29h"] = r_29p
            for pk in pols:
                for state in ("standing", "walking"):
                    sub = [r for r in r_29p if r["policy"] == pk and r["state"] == state]
                    print(f"  {pk:14s} {state:8s} 45N.s: falls={sum(r['fell'] for r in sub)}/{len(sub)}", flush=True)

        print(f"=== Banc porte articulee (politiques 29 ddl : {pols}) ===", flush=True)
        door_jobs = []
        for pk in pols:
            for dx, dyaw, k_h, dm in (
                (0.42, 0.0, 2.5, 5.0),
                (0.40, 0.0, 2.5, 5.0),
                (0.44, 0.0, 2.5, 5.0),
                (0.42, -3.0, 2.5, 5.0),
                (0.42, +3.0, 2.5, 5.0),
                (0.42, 0.0, 4.0, 8.0),
            ):
                door_jobs.append((pk, "capsules", dx, dyaw, k_h, dm, "arms_down", args.npz))
        r_door = pool.map(_door_trial, door_jobs, chunksize=1)
        out["door_29h"] = r_door
        for pk in pols:
            sub = [r for r in r_door if r["policy"] == pk]
            print(
                f"  {pk:14s}: chutes={sum(r['fell'] for r in sub)}/{len(sub)} | "
                f"ouverture>=10deg={sum(r['opened_10deg'] for r in sub)}/{len(sub)} | "
                f"bequille_max={np.max([r['max_handle_deg'] for r in sub]):.1f}deg | "
                f"porte_max={np.max([r['max_door_deg'] for r in sub]):.1f}deg",
                flush=True,
            )

    out["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"Termine en {out['wall_s']} s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

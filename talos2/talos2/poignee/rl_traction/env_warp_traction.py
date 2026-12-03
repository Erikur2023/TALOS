"""Environnement GPU vectorisé (MuJoCo Warp + PyTorch) pour la traction de porte au bras."""
from __future__ import annotations

import os
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from ..controle import ARM_KD, ARM_KP, ARM_TAU, ARMS_DOWN, JOINTS29, gr00t_dir
from ..controle_v2 import DT_CMD, V_LACET_POIGNET
from ..gpu.env_warp import (
    CHAMPS,
    PORTE_ARTIC,
    PORTE_CORPS,
    PORTE_GEOMS,
    PORTE_SITES,
    PolitiqueTorch,
    _champs_modele,
    _decor_leviers,
    _grav_body,
    _pd,
    _spec_vide,
)
from ..outil import PALM_POS, RobotOutil, robot_spec
from ..scene import Porte, build
from ..sequence import _handle_frame
from .env_cpu_traction import (
    ACT_DIM,
    CMD_SCALE,
    EFFORT_15,
    GY_POSE,
    KP_15,
    MAX_STEPS,
    OBS_DIM,
    SCALE_15,
    SCALE_ARM,
)

SUB = 10
STATIC_DOOR_GEOMS = ["jamb_hinge", "jamb_strike", "keeper", "door_stop", "wall_l", "wall_r"]
CORPS_CROCHET = PORTE_CORPS + ["renvoi"]


def _spec_vide_crochet():
    s = _spec_vide()
    r = s.worldbody.add_body(name="renvoi", pos=[0, 0, -1.0])
    r.add_site(name="renvoi_s", size=[0.012, 0, 0])
    r.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.02, 0],
               contype=0, conaffinity=0, euler=[1.5708, 0, 0])
    return s


class GabaritCrochet:
    """Modèle complet compilé une fois ; champs par porte + renvoi pour MuJoCo Warp."""

    def __init__(self, porte0: Porte | None = None):
        porte0 = porte0 or Porte()
        self.m, self.info = build(
            porte0,
            decor=_decor_leviers(porte0),
            robot_spec=lambda: robot_spec("outil", True, "n_avant"),
            palm_pos=PALM_POS,
        )
        self.rob = RobotOutil(self.m)
        self.base = _champs_modele(self.m)
        m = self.m
        self.idx = dict(
            body=[m.body(n).id for n in CORPS_CROCHET],
            jnt=[m.joint(n).id for n in PORTE_ARTIC],
            dof=[m.joint(n).dofadr[0] for n in PORTE_ARTIC],
            qpos=[m.joint(n).qposadr[0] for n in PORTE_ARTIC],
            geom=[m.geom(n).id for n in PORTE_GEOMS],
            site=[m.site(n).id for n in PORTE_SITES],
        )
        self.static_door_geoms = np.array([m.geom(n).id for n in STATIC_DOOR_GEOMS], dtype=np.int64)
        self.masse_porte0 = float(m.body_subtreemass[m.body("door_leaf").id])

    def champs(self, porte: Porte, renvoi_dx: float = 0.65):
        ms, _ = build(porte, decor=_decor_leviers(porte), robot_spec=_spec_vide_crochet, palm_pos=PALM_POS)
        dm = mujoco.MjData(ms)
        mujoco.mj_forward(ms, dm)
        org0, Rh0, _ = _handle_frame(ms, dm, porte, handle_angle=0.0)
        pt0 = org0 + Rh0 @ np.array([0.0, GY_POSE, 0.0])
        ms.body_pos[ms.body("renvoi").id] = [porte.door_x - renvoi_dx, pt0[1], 0.04]
        out = {f: v.copy() for f, v in self.base.items()}
        I = self.idx
        idx_s = dict(
            body=[ms.body(n).id for n in CORPS_CROCHET],
            jnt=[ms.joint(n).id for n in PORTE_ARTIC],
            dof=[ms.joint(n).dofadr[0] for n in PORTE_ARTIC],
            qpos=[ms.joint(n).qposadr[0] for n in PORTE_ARTIC],
            geom=[ms.geom(n).id for n in PORTE_GEOMS],
            site=[ms.site(n).id for n in PORTE_SITES],
        )
        for f in CHAMPS:
            kind = "qpos" if f == "qpos_spring" else f.split("_")[0]
            kind = {"body": "body", "jnt": "jnt", "dof": "dof", "geom": "geom", "site": "site", "qpos": "qpos"}.get(kind)
            src = np.asarray(getattr(ms, f))
            if f.startswith("eq_"):
                out[f][-1:] = src[-1:]
            elif kind is not None:
                out[f][I[kind]] = src[idx_s[kind]]
        out["body_subtreemass"][0] += float(ms.body_subtreemass[ms.body("door_leaf").id]) - self.masse_porte0
        return out, org0, Rh0, pt0


class EnvTractionGPU:
    """N environnements parallèles sur GPU pour l'entraînement PPO."""

    def __init__(self, nworld: int, nconmax: int = 128, njmax: int = 512,
                 device: str = "cuda:0", graphe: bool = True, verbose: bool = True):
        wp.init()
        self.N = N = nworld
        self.dev = torch.device(device)
        self.ts = torch.cuda.Stream(self.dev)
        self.ws = wp.stream_from_torch(self.ts)
        t0 = time.time()
        self.gab = GabaritCrochet()
        m, R = self.gab.m, self.gab.rob
        self.mjm, self.R = m, R
        batch_sizes = {f: N for f in CHAMPS}
        batch_sizes["tendon_range"] = N
        with wp.ScopedDevice(device), wp.ScopedStream(self.ws):
            self.m = mjw.put_model(m, batch_sizes=batch_sizes)
            self.d = mjw.make_data(m, nworld=N, nconmax=nconmax, njmax=njmax)

        T = lambda x, dt=torch.float64: torch.as_tensor(np.asarray(x), dtype=dt, device=self.dev)
        I = lambda x: wp.array(np.asarray(x, np.int32), dtype=int, device=device)
        F = lambda x: wp.array(np.asarray(x, np.float32), dtype=float, device=device)

        self.qadr = T(R.qadr, torch.long)
        self.dadr = T(R.dadr, torch.long)
        self.arm_q = T(R.arm_r_q, torch.long)
        self.act_arm_idx = T(R.act29[22:29], torch.long)
        self.static_geoms = T(self.gab.static_door_geoms, torch.long)
        self.nh = len(R.hq)
        self.k_args = [
            I(R.qadr), I(R.dadr), I(R.act29), I(R.hq), I(R.hd), I(R.hact),
            F(R.kp15), F(R.kd15), F(ARM_KP), F(ARM_KD), F(ARM_TAU),
        ]
        self.tgt15 = torch.zeros(N, 15, dtype=torch.float32, device=self.dev)
        self.tgta = torch.zeros(N, 14, dtype=torch.float32, device=self.dev)
        self.fing = torch.zeros(N, self.nh, dtype=torch.float32, device=self.dev)
        self.fing[:, R.rf_idx[0]] = 1.1  # verrou ouvert (grip = 0 -> CLOSED * 1.0 = 1.1)
        self.w_tgt15, self.w_tgta, self.w_fing = (wp.from_torch(x) for x in (self.tgt15, self.tgta, self.fing))

        # Vues Warp -> Torch
        d = self.d
        self.qpos = wp.to_torch(d.qpos)
        self.qvel = wp.to_torch(d.qvel)
        self.sens = wp.to_torch(d.sensordata)
        self.ctrl = wp.to_torch(d.ctrl)
        self.xpos = wp.to_torch(d.xpos)
        self.xmat = wp.to_torch(d.xmat)
        self.ten_len = wp.to_torch(d.ten_length)
        self.eq_active = wp.to_torch(d.eq_active)
        self.geom_xpos = wp.to_torch(d.geom_xpos)
        self.efc_type = wp.to_torch(d.efc.type)
        self.efc_id = wp.to_torch(d.efc.id)
        self.efc_force = wp.to_torch(d.efc.force)
        self.nefc = wp.to_torch(d.nefc)
        self.efc_idx_range = torch.arange(self.efc_type.shape[1], device=self.dev)[None, :]
        self.mfields = {f: wp.to_torch(getattr(self.m, f)) for f in CHAMPS}
        self.tr_field = wp.to_torch(self.m.tendon_range)

        # Constantes contrôleur & échelles règle 3
        c = R.c
        self.c = c
        self.q0_15 = T(R.q0_15)
        self.q0 = T(R.q0)
        self.arms_down = T(ARMS_DOWN)
        self.arm_lo = T(R.arm_r_lo)
        self.arm_hi = T(R.arm_r_hi)
        self.cmd_scale_groot = T(c["cmd_scale"])
        self.rpy_cmd = T(c["rpy_cmd"])
        self.scale15 = T(SCALE_15)
        self.scale_arm = T(SCALE_ARM)
        self.cmd_scale = T(CMD_SCALE)
        self.arm_tau = T(ARM_TAU[7:])
        self.gyro = R.gyro
        self.hb = m.body("handle").id
        self.hqa = self.gab.info["handle_q"]
        self.dqa = self.gab.info["door_q"]
        self.crochet_q = R.crochet_q
        self.corde = R.corde
        self.eq_prise = R.eq_prise

        g = gr00t_dir()
        self.bal = PolitiqueTorch(os.path.join(g, "policy", "GR00T-WholeBodyControl-Balance.onnx"), self.dev)
        self.walk = PolitiqueTorch(os.path.join(g, "policy", "GR00T-WholeBodyControl-Walk.onnx"), self.dev)
        self.graphe = None
        self.use_graph = graphe

        # État RL par monde
        self.arm = torch.zeros(N, 14, dtype=torch.float64, device=self.dev)
        self.gr00t_act = torch.zeros(N, 15, dtype=torch.float32, device=self.dev)
        self.hist = torch.zeros(N, 6, 86, dtype=torch.float32, device=self.dev)
        self.last_action = torch.zeros(N, ACT_DIM, dtype=torch.float64, device=self.dev)
        self.ten_limit_0 = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.last_tension = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.prev_tension = torch.zeros(N, dtype=torch.float64, device=self.dev)

        # Métriques épisode
        self.unlock_deg = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.lever_gap = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.best_handle_deg = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.best_door_deg = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.max_handle_deg = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.max_door_deg = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.max_tension = torch.zeros(N, dtype=torch.float64, device=self.dev)
        self.unlatched = torch.zeros(N, dtype=torch.bool, device=self.dev)
        self.reached_15 = torch.zeros(N, dtype=torch.bool, device=self.dev)
        self.fell = torch.zeros(N, dtype=torch.bool, device=self.dev)
        self.hook_lost = torch.zeros(N, dtype=torch.bool, device=self.dev)
        self.active = torch.ones(N, dtype=torch.bool, device=self.dev)
        self.step_count = 0

        if verbose:
            print(f"[env_warp_traction] N={N} prêt en {time.time() - t0:.1f} s", flush=True)

    def _substeps(self):
        d = self.d
        for _ in range(SUB):
            wp.launch(
                _pd,
                dim=(self.N, 29 + self.nh),
                inputs=[d.qpos, d.qvel, d.qfrc_bias, *self.k_args, self.w_tgt15, self.w_tgta, self.w_fing],
                outputs=[d.ctrl],
            )
            mjw.step(self.m, d)

    def _physique(self):
        with wp.ScopedDevice(str(self.dev)), wp.ScopedStream(self.ws):
            if not self.use_graph:
                self._substeps()
                return
            if self.graphe is None:
                self._substeps()
                with wp.ScopedCapture() as cap:
                    self._substeps()
                self.graphe = cap.graph
                return
            wp.capture_launch(self.graphe)

    def _read_tension(self) -> torch.Tensor:
        mask = (
            (self.efc_idx_range < self.nefc[:, None])
            & (self.efc_type == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON))
            & (self.efc_id == self.corde)
        )
        val = torch.where(mask, self.efc_force.abs(), torch.zeros_like(self.efc_force))
        ten = val.sum(1).double()
        return torch.where(torch.isfinite(ten), ten, torch.zeros_like(ten))

    def _gr00t_step(self, cmd3: torch.Tensor, height_cmd: torch.Tensor, res15: torch.Tensor):
        qp = self.qpos.double()
        c = self.c
        o = torch.zeros(self.N, 86, dtype=torch.float64, device=self.dev)
        o[:, 0:3] = cmd3 * self.cmd_scale_groot
        o[:, 3] = height_cmd
        o[:, 4:7] = self.rpy_cmd
        o[:, 7:10] = self.sens[:, self.gyro:self.gyro + 3].double() * c["ang_vel_scale"]
        o[:, 10:13] = _grav_body(qp[:, 3:7])
        o[:, 13:42] = (qp[:, self.qadr] - self.q0) * c["dof_pos_scale"]
        o[:, 42:71] = self.qvel[:, self.dadr].double() * c["dof_vel_scale"]
        o[:, 71:86] = self.gr00t_act.double()
        self.hist = torch.cat([self.hist[:, 1:], o.float()[:, None]], 1)
        x = self.hist.reshape(self.N, -1)
        walk_mask = torch.linalg.vector_norm(cmd3, dim=-1) > 0.05
        out = torch.where(walk_mask[:, None], self.walk(x), self.bal(x))
        self.gr00t_act = out
        tgt15 = out.double() * c["action_scale"] + self.q0_15 + res15
        self.tgt15.copy_(tgt15.float())
        self.tgta.copy_(self.arm.float())
        self._physique()
        self.prev_tension = self.last_tension
        self.last_tension = self._read_tension()

    def get_obs(self) -> torch.Tensor:
        qp = self.qpos.double()
        qv = self.qvel.double()
        c = self.c
        o = torch.zeros(self.N, OBS_DIM, dtype=torch.float64, device=self.dev)
        o[:, 0:3] = self.sens[:, self.gyro:self.gyro + 3].double() * c["ang_vel_scale"]
        o[:, 3:6] = _grav_body(qp[:, 3:7])
        o[:, 6:35] = (qp[:, self.qadr] - self.q0) * c["dof_pos_scale"]
        o[:, 35:64] = qv[:, self.dadr] * c["dof_vel_scale"]
        o[:, 64:79] = self.gr00t_act.double()
        o[:, 79:86] = self.arm[:, 7:] - self.arms_down[7:]
        o[:, 86:93] = self.arm[:, 7:] - qp[:, self.arm_q]
        o[:, 93:119] = self.last_action
        ten_len = self.ten_len[:, self.corde].double()
        ten_lim = self.tr_field[:, self.corde, 1].double()
        df_ten = self.last_tension - self.prev_tension
        o[:, 119] = (self.last_tension / 100.0).clamp(0.0, 5.0)
        o[:, 120] = (df_ten / 100.0).clamp(-5.0, 5.0)
        o[:, 121] = (ten_len - self.ten_limit_0) * 2.0
        o[:, 122] = (ten_lim - ten_len) * 2.0
        return torch.nan_to_num(o.float(), nan=0.0, posinf=10.0, neginf=-10.0)

    def reset(self, portes, graines, dists=None, renvoi_dxs=None):
        """Charge N portes, place le robot en `rapide=True`, stabilise 25 pas et bloque la bobine."""
        N = self.N
        assert len(portes) == N and len(graines) == N
        if dists is None:
            dists = [1.5] * N
        if renvoi_dxs is None:
            renvoi_dxs = [0.65] * N

        par = [self.gab.champs(p, rdx) for p, rdx in zip(portes, renvoi_dxs)]
        for f in CHAMPS:
            arr = np.stack([c[0][f] for c in par])
            dst = self.mfields[f]
            dst.copy_(torch.as_tensor(arr.reshape(dst.shape), dtype=dst.dtype))

        R = self.R
        qpos0 = np.tile(self.mjm.qpos0, (N, 1))
        for i, (p, (_, org0, Rh0, pt0), sd, dist) in enumerate(zip(portes, par, graines, dists)):
            rng = np.random.default_rng(int(sd))
            xy = (p.door_x - float(dist) + rng.normal(0, 0.03), pt0[1] + rng.normal(0, 0.03))
            yaw = float(np.pi + rng.normal(0, 0.03))
            qpos0[i, :3] = [xy[0], xy[1], R.home_z + 0.02]
            qpos0[i, 3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            qpos0[i, R.qadr] = R.q0
            qpos0[i, R.qadr[15:]] = ARMS_DOWN
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, Rh0.reshape(9))
            qpos0[i, R.crochet_q:R.crochet_q + 3] = pt0 + Rh0 @ np.array([0.0, 0.0, 0.003])
            qpos0[i, R.crochet_q + 3:R.crochet_q + 7] = q

        cur = torch.cuda.current_stream(self.dev)
        self.ts.wait_stream(cur)
        with wp.ScopedDevice(str(self.dev)), wp.ScopedStream(self.ws), torch.cuda.stream(self.ts):
            mjw.reset_data(self.m, self.d)
            self.qpos.copy_(torch.as_tensor(qpos0, dtype=torch.float32))
            self.eq_active[:, self.eq_prise] = False
            self.geom_xpos[:, self.static_geoms] = self.mfields["geom_pos"][:, self.static_geoms]
            self.tr_field[:, self.corde, 0] = 0.0
            self.tr_field[:, self.corde, 1] = 30.0
            mjw.forward(self.m, self.d)

            self.arm.copy_(self.arms_down[None, :].expand(N, -1))
            self.gr00t_act.zero_()
            self.hist.zero_()
            self.last_action.zero_()
            self.last_tension.zero_()
            self.prev_tension.zero_()

            z3 = torch.zeros(N, 3, dtype=torch.float64, device=self.dev)
            h0 = torch.full((N,), self.c["height_cmd"], dtype=torch.float64, device=self.dev)
            z15 = torch.zeros(N, 15, dtype=torch.float64, device=self.dev)
            for _ in range(25):
                self._gr00t_step(z3, h0, z15)

            lim = self.ten_len[:, self.corde].double() + 0.005
            self.tr_field[:, self.corde, 1] = lim.float()
            self.ten_limit_0.copy_(lim)
        cur.wait_stream(self.ts)

        self.unlock_deg = torch.tensor(
            [np.degrees(p.angle_deverrouillage) for p in portes], dtype=torch.float64, device=self.dev
        )
        self.lever_gap = torch.tensor([p.lever_gap for p in portes], dtype=torch.float64, device=self.dev)
        self.lever_len = torch.tensor([p.lever_len for p in portes], dtype=torch.float64, device=self.dev)
        self.best_handle_deg.zero_()
        self.best_door_deg.zero_()
        self.max_handle_deg.zero_()
        self.max_door_deg.zero_()
        self.max_tension.zero_()
        self.unlatched.zero_()
        self.reached_15.zero_()
        self.fell.zero_()
        self.hook_lost.zero_()
        self.active.fill_(True)
        self.step_count = 0
        return self.get_obs()

    def step(self, actions: torch.Tensor):
        """Un pas RL à 50 Hz. Retourne (obs, reward, done, info_dict)."""
        N = self.N
        a = actions.double().clamp(-1.0, 1.0)
        da = a - self.last_action
        self.last_action.copy_(a)

        cmd3 = a[:, 0:3] * self.cmd_scale
        height_cmd = 0.645 + 0.095 * a[:, 3]
        res15 = a[:, 4:19] * self.scale15

        prev_arm = self.arm[:, 7:].clone()
        q_arm = prev_arm + a[:, 19:26] * self.scale_arm
        q_arm = torch.minimum(torch.maximum(q_arm, self.arm_lo), self.arm_hi)
        lim_yaw = V_LACET_POIGNET * DT_CMD
        q_arm[:, 6] = prev_arm[:, 6] + (q_arm[:, 6] - prev_arm[:, 6]).clamp(-lim_yaw, lim_yaw)
        self.arm[:, 7:] = q_arm

        cur = torch.cuda.current_stream(self.dev)
        self.ts.wait_stream(cur)
        with wp.ScopedDevice(str(self.dev)), wp.ScopedStream(self.ws), torch.cuda.stream(self.ts):
            self._gr00t_step(cmd3, height_cmd, res15)
        cur.wait_stream(self.ts)

        self.step_count += 1
        qp = self.qpos.double()
        nan = ~torch.isfinite(qp).all(1)
        gb = _grav_body(qp[:, 3:7])
        tilt_deg = torch.rad2deg(torch.arccos((-gb[:, 2]).clamp(-1.0, 1.0)))
        fell_now = (qp[:, 2] < 0.5) | (gb[:, 2] > -0.6) | nan

        ha = torch.rad2deg(qp[:, self.hqa]).clamp(0.0, 90.0)
        da_deg = torch.rad2deg(qp[:, self.dqa]).clamp(0.0, 120.0)
        ha = torch.where(nan, torch.zeros_like(ha), ha)
        da_deg = torch.where(nan, torch.zeros_like(da_deg), da_deg)

        # Position de la béquille (segment complet [0, lever_len]) vs crochet pour détecter la perte du crochet
        Rh = self.xmat[:, self.hb].double()
        zN = torch.zeros(N, dtype=torch.float64, device=self.dev)
        loc_base = torch.stack([-self.lever_gap, zN, zN], dim=1)
        loc_tip = torch.stack([-self.lever_gap, self.lever_len, zN], dim=1)
        h_base = self.xpos[:, self.hb].double() + (Rh @ loc_base[..., None])[..., 0]
        h_tip = self.xpos[:, self.hb].double() + (Rh @ loc_tip[..., None])[..., 0]
        c_pos = qp[:, self.crochet_q:self.crochet_q + 3]
        seg = h_tip - h_base
        seg_len2 = (seg ** 2).sum(1).clamp_min(1e-8)
        t_proj = ((c_pos - h_base) * seg).sum(1) / seg_len2
        t_clamped = t_proj.clamp(0.0, 1.0)
        proj_pt = h_base + t_clamped[:, None] * seg
        hook_dist = torch.linalg.vector_norm(c_pos - proj_pt, dim=1)
        hook_lost_now = (hook_dist > 0.12) | (t_proj < -0.25) | (t_proj > 1.25) | nan

        # Récompenses (calculées seulement pour les mondes actifs)
        new_best_h = torch.maximum(self.best_handle_deg, torch.minimum(ha, self.unlock_deg))
        d_h = (new_best_h - self.best_handle_deg).clamp_min(0.0)
        self.best_handle_deg = new_best_h

        new_best_d = torch.maximum(self.best_door_deg, torch.minimum(da_deg, torch.full_like(da_deg, 35.0)))
        d_d = (new_best_d - self.best_door_deg).clamp_min(0.0)
        self.best_door_deg = new_best_d

        unlatched_now = (~self.unlatched) & (ha >= self.unlock_deg) & (~fell_now)
        self.unlatched = self.unlatched | (ha >= self.unlock_deg)

        reached_now = (~self.reached_15) & self.unlatched & (da_deg >= 15.0) & (~fell_now)
        self.reached_15 = self.reached_15 | (self.unlatched & (da_deg >= 15.0))

        # Saturation couple bras droit & à-coups de tension
        arm_sat = (self.ctrl[:, self.act_arm_idx].abs().double() / self.arm_tau).clamp(0.0, 1.0).mean(1)
        jerk_ten = ((self.last_tension - self.prev_tension).abs() - 40.0).clamp_min(0.0) / 100.0

        rew = torch.zeros(N, dtype=torch.float64, device=self.dev)
        rew += 0.02  # bonus survie debout
        rew += 0.01 * (self.last_tension.clamp(0.0, 120.0) / 120.0) * (~self.reached_15).double()
        rew += 0.15 * d_h + 0.01 * (ha / self.unlock_deg.clamp_min(1.0)).clamp(0.0, 1.0) * (~self.unlatched).double()
        rew += 2.0 * unlatched_now.double()
        rew += 2.00 * d_d
        rew += 25.0 * reached_now.double()
        rew += 0.20 * self.reached_15.double() * (da_deg.clamp(0.0, 30.0) / 30.0)
        # Pénalités physiques
        rew -= 0.05 * (tilt_deg - 15.0).clamp_min(0.0) / 15.0
        rew -= 0.002 * (da ** 2).sum(1)
        rew -= 0.008 * arm_sat
        rew -= 0.02 * jerk_ten
        rew -= 0.02 * (self.last_tension - 220.0).clamp_min(0.0) / 100.0
        rew -= 35.0 * fell_now.double()
        rew -= 25.0 * (hook_lost_now & ~fell_now).double()

        rew = torch.where(self.active, rew, torch.zeros_like(rew))
        ten_safe = torch.where(nan, torch.zeros_like(self.last_tension), self.last_tension)
        self.max_handle_deg = torch.where(self.active, torch.maximum(self.max_handle_deg, ha), self.max_handle_deg)
        self.max_door_deg = torch.where(self.active, torch.maximum(self.max_door_deg, da_deg), self.max_door_deg)
        self.max_tension = torch.where(self.active, torch.maximum(self.max_tension, ten_safe), self.max_tension)
        self.fell = self.fell | (self.active & fell_now)
        self.hook_lost = self.hook_lost | (self.active & hook_lost_now)

        done_now = fell_now | hook_lost_now | (self.step_count >= MAX_STEPS)
        done = self.active & done_now
        self.active = self.active & ~done_now

        obs = self.get_obs()
        info = dict(
            max_handle_deg=self.max_handle_deg,
            max_door_deg=self.max_door_deg,
            max_tension=self.max_tension,
            fell=self.fell,
            unlatched=self.unlatched,
            success=self.unlatched & (self.max_door_deg >= 15.0) & (~self.fell),
        )
        return obs, rew.float(), done, info

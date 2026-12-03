"""Environnement CPU et contrôleur RL de traction au bras (même interface obs/action que le GPU).

Permet :
1. La validation stricte CPU vs GPU (trajectoires, tension, angle béquille/porte).
2. Le suivi vidéo toutes les 10 min et l'évaluation finale dans MuJoCo CPU (`evaluation_crochet`).
"""
from __future__ import annotations

import os

import mujoco
import numpy as np
import torch
import torch.nn as nn

from ..controle import ARM_TAU, ARM_KP, ARMS_DOWN, JOINTS29, grav_body
from ..outil import PALM_POS, RobotOutil, robot_spec
from ..scene import Porte, build
from ..sequence import _handle_frame

# Règle 3 (.agents/rules/humanoid_physics_and_rl.md) : scale_i = 0.25 * effort_i / stiffness_i
EFFORT_15 = np.array([
    88.0, 88.0, 88.0, 139.0, 50.0, 50.0,
    88.0, 88.0, 88.0, 139.0, 50.0, 50.0,
    88.0, 50.0, 50.0,
], dtype=np.float64)
KP_15 = np.array([
    150.0, 150.0, 150.0, 200.0, 40.0, 40.0,
    150.0, 150.0, 150.0, 200.0, 40.0, 40.0,
    250.0, 250.0, 250.0,
], dtype=np.float64)
SCALE_15 = 0.25 * EFFORT_15 / KP_15
SCALE_ARM = 0.25 * ARM_TAU[7:] / ARM_KP[7:]
CMD_SCALE = np.array([0.35, 0.15, 0.40], dtype=np.float64)

OBS_DIM = 123
ACT_DIM = 26  # 4 (vx, vy, wz, height_cmd) + 15 (résiduel jambes/taille) + 7 (delta bras droit)
DT_RL = 0.02
MAX_STEPS = 500  # 10.0 s à 50 Hz
GY_POSE = 0.055


class ActorCritic(nn.Module):
    """Réseau acteur-critique MLP partagé/séparé avec normalisation des observations intégrée."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, hidden: int = 256):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.7, dtype=torch.float32))
        self._init_weights()

    def _init_weights(self):
        for net, last_gain in ((self.actor, 0.01), (self.critic, 1.0)):
            layers = [m for m in net if isinstance(m, nn.Linear)]
            for i, m in enumerate(layers):
                gain = last_gain if i == len(layers) - 1 else np.sqrt(2.0)
                nn.init.orthogonal_(m.weight, gain=gain)
                nn.init.zeros_(m.bias)

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / self.obs_std.clamp_min(1e-4), -10.0, 10.0)

    def forward(self, obs: torch.Tensor):
        x = self.normalize(obs)
        return self.actor(x), self.critic(x).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(obs)
        return torch.clamp(mean, -1.0, 1.0)


def charger_politique(ckpt_path: str, device: str | torch.device = "cpu") -> ActorCritic:
    """Charge un checkpoint sécurisé (`weights_only=True`)."""
    data = torch.load(ckpt_path, map_location=device, weights_only=True)
    net = ActorCritic().to(device)
    state = data["model"] if isinstance(data, dict) and "model" in data else data
    net.load_state_dict(state)
    net.eval()
    return net


class RobotTractionRL(RobotOutil):
    """Sous-classe de RobotOutil pilotée par la politique RL dès que la bobine est bloquée."""

    def __init__(self, m: mujoco.MjModel, policy: ActorCritic | None = None):
        super().__init__(m)
        self.policy = policy
        self.rl_active = False
        self.last_action = np.zeros(ACT_DIM, dtype=np.float64)
        self.ten_limit_0 = 1.5
        self.prev_tension = 0.0
        self.last_tension = 0.0
        self.res15 = np.zeros(15, dtype=np.float64)

    def reset(self, m, d, xy=(0.0, 0.0), yaw=0.0):
        super().reset(m, d, xy, yaw)
        self.rl_active = False
        self.last_action[:] = 0.0
        self.ten_limit_0 = 1.5
        self.prev_tension = 0.0
        self.last_tension = 0.0
        self.res15[:] = 0.0
        self.c = dict(self.c)

    def bobine_bloquee(self, m, d, mou=0.005):
        super().bobine_bloquee(m, d, mou)
        self.ten_limit_0 = float(m.tendon_range[self.corde, 1])
        self.rl_active = True

    def bobine_libre(self, m):
        super().bobine_libre(m)
        self.rl_active = False

    def build_obs(self, m, d) -> np.ndarray:
        """Observations honnêtes (123 dims) : aucune vérité terrain sur la porte."""
        o = np.zeros(OBS_DIM, dtype=np.float32)
        c = self.c
        o[0:3] = d.sensordata[self.gyro:self.gyro + 3] * c["ang_vel_scale"]
        o[3:6] = grav_body(d.qpos[3:7])
        o[6:35] = (d.qpos[self.qadr] - self.q0) * c["dof_pos_scale"]
        o[35:64] = d.qvel[self.dadr] * c["dof_vel_scale"]
        o[64:79] = self.act
        o[79:86] = self.arm_tgt[7:] - ARMS_DOWN[7:]
        o[86:93] = self.arm_tgt[7:] - d.qpos[self.qadr[22:29]]
        o[93:119] = self.last_action
        ten_len = float(d.ten_length[self.corde])
        ten_lim = float(m.tendon_range[self.corde, 1])
        f_ten = self.last_tension
        df_ten = f_ten - self.prev_tension
        o[119] = np.clip(f_ten / 100.0, 0.0, 5.0)
        o[120] = np.clip(df_ten / 100.0, -5.0, 5.0)
        o[121] = (ten_len - self.ten_limit_0) * 2.0
        o[122] = (ten_lim - ten_len) * 2.0
        return o

    def apply_rl_action(self, m, d, action: np.ndarray):
        """Applique une action normalisée [-1, 1]^26 avec mise à l'échelle règle 3."""
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.last_action[:] = a
        self.cmd[:] = a[0:3] * CMD_SCALE
        self.c["height_cmd"] = float(0.645 + 0.095 * a[3])
        self.res15[:] = a[4:19] * SCALE_15
        arm_q = self.arm_tgt[7:] + a[19:26] * SCALE_ARM
        self.set_right_arm(arm_q)

    def _policy(self, d):
        super()._policy(d)
        if self.rl_active:
            self.target15 = self.target15 + self.res15

    def step(self, m, d):
        if self.rl_active and self.policy is not None:
            obs = self.build_obs(m, d)
            with torch.no_grad():
                act = self.policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].cpu().numpy()
            self.apply_rl_action(m, d, act)
        super().step(m, d)
        self.prev_tension = self.last_tension
        self.last_tension = self.tension_corde(m, d)


def preparer_episode_cpu(porte: Porte, policy: ActorCritic | None = None, seed: int = 0,
                         dist_traction: float = 1.5, renvoi_dx: float = 0.65,
                         visuel: bool = False):
    """Prépare un épisode rapide CPU (crochet posé, robot au point de traction)."""
    m, info = build(porte, visuel=visuel,
                    robot_spec=lambda: robot_spec("outil", True, "n_avant"), palm_pos=PALM_POS)
    d = mujoco.MjData(m)
    R = RobotTractionRL(m, policy=policy)
    mujoco.mj_forward(m, d)
    org0, Rh0, _ = _handle_frame(m, d, porte, handle_angle=0.0)
    pt0 = org0 + Rh0 @ np.array([0.0, GY_POSE, 0.0])
    rng = np.random.default_rng(seed)
    xy = (porte.door_x - dist_traction + rng.normal(0, 0.03), pt0[1] + rng.normal(0, 0.03))
    R.reset(m, d, xy=xy, yaw=float(np.pi + rng.normal(0, 0.03)))
    R.grip = 0.0
    d.eq_active[R.eq_prise] = 0
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rh0.reshape(9))
    d.qpos[R.crochet_q:R.crochet_q + 3] = pt0 + Rh0 @ np.array([0.0, 0.0, 0.003])
    d.qpos[R.crochet_q + 3:R.crochet_q + 7] = q
    m.body_pos[m.body("renvoi").id] = [porte.door_x - renvoi_dx, pt0[1], 0.04]
    mujoco.mj_forward(m, d)
    # 25 pas de stabilisation (0.5 s) bobine libre, identique à sequence_crochet "a l'abri"
    R.cmd[:] = 0.0
    for _ in range(25):
        R.step(m, d)
    R.bobine_bloquee(m, d)
    return m, info, d, R, pt0


def jouer_episode_cpu(porte: Porte, policy: ActorCritic, seed: int = 0,
                      dist_traction: float = 1.5, renvoi_dx: float = 0.65,
                      n_steps: int = MAX_STEPS, video: str | None = None,
                      cam_w: int = 640, cam_h: int = 480) -> dict:
    """Joue un épisode complet de traction RL sur MuJoCo CPU (optionnellement rend la vidéo MP4)."""
    m, info, d, R, pt0 = preparer_episode_cpu(
        porte, policy=policy, seed=seed, dist_traction=dist_traction,
        renvoi_dx=renvoi_dx, visuel=(video is not None),
    )
    hq, dq = info["handle_q"], info["door_q"]
    rend = cam = None
    frames = []
    if video is not None:
        rend = mujoco.Renderer(m, cam_h, cam_w)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [porte.door_x - 1.1, pt0[1], 0.75]
        cam.distance, cam.azimuth, cam.elevation = 3.4, 25, -22

    mh, md, mt = 0.0, 0.0, 0.0
    fell = False
    deverrouille = False
    unlock_deg = float(np.degrees(porte.angle_deverrouillage))
    for k in range(n_steps):
        R.step(m, d)
        ha = float(np.degrees(d.qpos[hq]))
        da = float(np.degrees(d.qpos[dq]))
        mh = max(mh, ha)
        md = max(md, da)
        mt = max(mt, R.last_tension)
        if mh >= unlock_deg:
            deverrouille = True
        if rend is not None and k % 2 == 0:
            import cv2
            rend.update_scene(d, cam)
            img = rend.render().copy()
            txt = (f"seed {seed}  t={k*DT_RL:4.1f}s  beq {ha:4.1f} deg  porte {da:4.1f} deg  "
                   f"T={R.last_tension:5.1f} N")
            cv2.rectangle(img, (0, 0), (img.shape[1], 24), (20, 20, 20), -1)
            cv2.putText(img, txt, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(img)
        if R.fallen(d):
            fell = True
            break

    if video is not None and frames:
        import imageio
        os.makedirs(os.path.dirname(os.path.abspath(video)), exist_ok=True)
        imageio.mimwrite(video, frames, fps=25, codec="libx264", quality=8, macro_block_size=2)

    succes = bool(deverrouille and md >= 15.0 and not fell)
    return dict(
        seed=seed,
        succes=succes,
        fell=fell,
        deverrouille=deverrouille,
        max_handle_deg=round(mh, 1),
        max_door_deg=round(md, 1),
        tension_max_N=round(mt, 1),
        unlock_deg=round(unlock_deg, 1),
        steps=k + 1,
    )

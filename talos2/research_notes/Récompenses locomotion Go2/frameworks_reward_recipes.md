# Quadruped rough-terrain reward recipes in open-source frameworks (exact terms, scales, thresholds)

Method note: most numbers below come straight from source code downloaded from GitHub on 2026-12-01. Two repos have been restructured since their published releases, so I read pinned snapshots:
- Isaac Lab: tag `v2.1.0`. Current `main` has moved to a `core/contrib` layout.
- MuJoCo Playground: the `rss2025/` snapshot on `main`. This is the published Go1 joystick code; the top-level package has since been reorganised into `tasks/`.

DreamWaQ has no official code, so its numbers come from the paper's Table I.

**Scale convention (important when comparing numbers).** All of these frameworks multiply each term's weight by the control dt:
- legged_gym: `reward_scales[key] *= self.dt` ([legged_robot.py L554](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)).
- Playground: `reward = clip(sum(r_i*scale_i) * dt, 0, 10000)` ([go1/joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py)).
- Isaac Lab and mjlab: the reward manager does the same, with weight × step_dt.

So the weights are comparable across frameworks as long as the control rate is about 50 Hz: legged_gym, Isaac Lab and Playground all run dt = 0.02 s (legged_gym/Isaac Lab use 0.005 s × decimation 4; Playground uses ctrl_dt 0.02).

## Q1. Per framework: dense table of reward terms (formula + scale + sigma/thresholds)

### Takeaway
Everyone uses the same legged_gym core:
- exp velocity tracking with σ² = 0.25 (weights 1.0 lin / 0.5 yaw, or 1.5 / 0.75 for Go2 in Isaac Lab);
- lin_vel_z −2 (or −0.5 in Playground);
- ang_vel_xy −0.05;
- action_rate −0.01;
- dof_acc −2.5e-7;
- torques −1e-5 to −2e-4;
- feet_air_time computed as Σ(t_air − threshold)·first_contact, gated by command norm.

The frameworks differ in the foot-height / clearance terms and in how they handle standing. The MuJoCo-native recipes (Playground, mjlab) add several terms: feet_clearance, feet_height (swing peak), feet_slip, pose, stand_still and energy.

### Cited Findings

**A. legged_gym (Rudin et al. 2021) base config, used by ANYmal-C rough and A1 rough** — [legged_robot_config.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py), [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)

| Term | Formula (code) | Scale |
|---|---|---|
| tracking_lin_vel | exp(−‖v_cmd,xy − v_xy‖² / σ), σ = `tracking_sigma` = 0.25 (body frame) | +1.0 |
| tracking_ang_vel | exp(−(ω_cmd,z − ω_z)² / 0.25) | +0.5 |
| lin_vel_z | v_z² (body frame) | −2.0 |
| ang_vel_xy | ‖ω_xy‖² | −0.05 |
| orientation | ‖g_proj,xy‖² | 0 (off) |
| torques | Σ τ² | −1e-5 (A1/Go2: −2e-4) |
| dof_acc | Σ ((q̇_prev − q̇)/dt)² | −2.5e-7 |
| base_height | (mean(z_base − measured_heights) − target)², so **relative to the terrain height scan** | 0 (off). Targets: ANYmal 0.5, A1/Go2 0.25 |
| feet_air_time | Σ_feet (t_air − **0.5**)·first_contact, × (‖cmd_xy‖ > 0.1). Contact = F_z > 1 N, OR-filtered with the previous step | +1.0 |
| collision | Σ 1[‖F‖ > 0.1] on `penalize_contacts_on` (ANYmal: SHANK, THIGH; A1/Go2: thigh, calf) | −1.0 |
| feet_stumble | any(‖F_xy‖ > 5·\|F_z\|) on the feet | 0 (off) |
| action_rate | Σ (a_{t−1} − a_t)² | −0.01 |
| stand_still | Σ\|q − q_default\| × (‖cmd_xy‖ < 0.1) | 0 (off) |
| dof_pos_limits | Σ violation beyond `soft_dof_pos_limit` × URDF limits | A1/Go2: −10.0, with soft limit 0.9 |
| termination | reset & ~timeout | −0.0 |
| feet_contact_forces | Σ (‖F_foot‖ − max_contact_force).clip(0) | not enabled (max_contact_force: base 100, ANYmal 500) |

Other legged_gym settings:
- `only_positive_rewards = True`: the total is clipped at 0 each step.
- Termination is any contact force above 1 N on `terminate_after_contacts_on = ["base"]`. There is no orientation-based termination.
- Height-scan observation: 17 × 11 points over a 1.6 m × 1.0 m grid, with `height_measurements` obs scale 5.0 and noise 0.1.

**B. unitree_rl_gym Go2** — [go2_config.py](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/go2/go2_config.py), [base config](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/base/legged_robot_config.py)
- The reward terms are identical to legged_gym. Go2 overrides only `torques = -0.0002` and `dof_pos_limits = -10.0`, with `soft_dof_pos_limit = 0.9` and `base_height_target = 0.25` (base_height scale stays 0).
- `penalize_contacts_on = ["thigh","calf"]`, `terminate_after_contacts_on = ["base"]`.
- PD gains Kp = 20, Kd = 0.5; action_scale = 0.25; default pose: hip ±0.1, thigh 0.8 front / 1.0 rear, calf −1.5.
- **The unitree_rl_gym base config sets `terrain.mesh_type = 'plane'`**, so the shipped Go2 recipe trains on flat ground. It is not a tuned rough-terrain recipe.

**C. Isaac Lab velocity env (v2.1.0)** — [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py), [go2/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py), [mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)

| Term | Formula | Base weight | Go1/Go2 rough override |
|---|---|---|---|
| track_lin_vel_xy_exp | exp(−err²/std²), std = √0.25 | 1.0 | **1.5** |
| track_ang_vel_z_exp | std = √0.25 | 0.5 | **0.75** |
| lin_vel_z_l2 | v_z² | −2.0 | — |
| ang_vel_xy_l2 | ‖ω_xy‖² | −0.05 | — |
| dof_torques_l2 | Σ τ² | −1e-5 | **−2e-4** |
| dof_acc_l2 | Σ q̈² | −2.5e-7 | −2.5e-7 |
| action_rate_l2 | Σ Δa² | −0.01 | — |
| feet_air_time | Σ (last_air_time − **0.5**)·first_contact, × (‖cmd_xy‖ > 0.1) | 0.125 | **0.01** (body `.*_foot`) |
| undesired_contacts | count of ‖F‖ > 1.0 on `.*THIGH` | −1.0 | **None (removed)** |
| flat_orientation_l2 | ‖g_xy‖² | 0.0 | — |
| dof_pos_limits | | 0.0 | — |

Other Isaac Lab settings:
- Terminations: `time_out`, plus `illegal_contact` on base/trunk with threshold 1.0 N. No orientation termination.
- Commands: resampled every 10 s; lin_vel_x and lin_vel_y in ±1.0; ang_vel_z in ±1.0; heading mode on 100 % of envs (stiffness 0.5); `rel_standing_envs = 0.02`.
- Go2 actions: scale 0.25. Go2 domain randomisation: `add_base_mass` (−1, +3) kg on base, `push_robot = None`.
- Go1 and Go2 rough configs are line-for-line identical apart from body names (diffed).
- Height scanner: GridPattern with resolution 0.1 over a 1.6 × 1.0 m grid, ray origin offset 20 m, observation clipped to (−1, 1).

**D. Isaac Lab helper terms that matter for rough terrain**
- `base_height_l2(target_height, sensor_cfg=None)`: when a RayCaster `sensor_cfg` is given, the target becomes `target_height + mean(ray_hits_w.z)`, which makes it terrain-relative. Without a sensor it is world z. — [isaaclab/envs/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab/isaaclab/envs/mdp/rewards.py)
- `feet_slide`: Σ ‖v_foot,xy‖ · contact, where contact = max over the force history of ‖F‖ > 1.0 (used for bipeds). Also `feet_air_time_positive_biped`, which is min(mode time, threshold) during single stance. — [mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)
- Spot flat config: `foot_clearance_reward` = exp(−Σ (z_foot,world − 0.1)² · tanh(2·‖v_foot,xy‖) / 0.05), weight +0.5. **Uses world z.** — [spot/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/mdp/rewards.py)
- Other Spot terms ([spot/flat_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/flat_env_cfg.py)):
  - `air_time` +5.0 with mode_time 0.3 and velocity_threshold 0.5
  - `GaitReward` +10.0 with std 0.1 and max_err 0.2 (diagonal pairs synced)
  - base_motion −2.0, base_orientation −3.0, foot_slip −0.5 (threshold 1.0)

**E. MuJoCo Playground Go1 Joystick (flat and rough use the same reward config)** — [go1/joystick.py (rss2025 snapshot)](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py)

| Term | Formula (code) | Scale |
|---|---|---|
| tracking_lin_vel | exp(−‖cmd_xy − v_local,xy‖² / 0.25) | +1.0 |
| tracking_ang_vel | exp(−(cmd_z − gyro_z)² / 0.25) | +0.5 |
| lin_vel_z | v_z,global² | −0.5 |
| ang_vel_xy | ‖ω_global,xy‖² | −0.05 |
| orientation | ‖upvector_xy‖² (vs world gravity) | **−5.0** |
| pose | exp(−Σ w_j (q − q_home)²), w = [1, 1, 0.1] per leg (hip, thigh, calf) | **+0.5** |
| stand_still | Σ\|q − q_home\| × (‖cmd‖ < 0.01) | **−1.0** |
| termination | done (upvector_z < 0, i.e. inverted) | −1.0 |
| torques | ‖τ‖₂ + ‖τ‖₁ | −2e-4 |
| action_rate | Σ (a_t − a_{t−1})² | −0.01 |
| energy | Σ \|q̇\|·\|τ\| | −0.001 |
| feet_clearance | Σ \|z_foot,world − 0.1\| · √‖v_foot,xy‖ (no command gate) | **−2.0** |
| feet_height | Σ (swing_peak_z / 0.1 − 1)² · first_contact × (‖cmd‖ > 0.01) | −0.2 |
| feet_slip | Σ ‖v_foot,xy‖² · contact × (‖cmd‖ > 0.01) | −0.1 |
| feet_air_time | Σ (t_air − **0.1**)·first_contact × (‖cmd‖ > 0.01) | +0.1 |
| dof_pos_limits | violation of 0.95 × joint range | −1.0 |

Other Playground settings:
- `max_foot_height = 0.1`, `tracking_sigma = 0.25`.
- Kp 35, Kd 0.5, action_scale 0.5, ctrl_dt 0.02, sim_dt 0.004, episode length 1000.
- Contact comes from MuJoCo `feet_floor_found` sensors, OR-filtered with the previous step for first_contact.
- The total is clipped to be ≥ 0.
- PPO: 200 M timesteps, networks (512, 256, 128) with an asymmetric critic using `privileged_state`. — [locomotion_params.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/config/locomotion_params.py)
- `Go1JoystickRoughTerrain` is only `Joystick(task="rough_terrain")` with more contacts (naconmax 8×8192). It has the same rewards, no terrain curriculum and no height scan. — [locomotion/__init__.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/__init__.py)

**F. mjlab Go1 rough velocity task (the Playground recipe ported onto Isaac-Lab-style managers, with terrain-relative sensing)** — [velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py), [go1/env_cfgs.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/env_cfgs.py), [mdp/rewards.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/rewards.py)

| Term | Formula | Weight (Go1 rough) |
|---|---|---|
| track_linear_velocity | exp(−(‖cmd_xy − v_b,xy‖² + v_b,z²)/0.25). The z velocity is included in the error | **+2.0** |
| track_angular_velocity | exp(−((cmd_z − ω_z)² + ‖ω_xy‖²)/0.5) | **+2.0** |
| upright | exp(−‖n_b,xy‖²/0.2), with n = **terrain normal from `terrain_scan`** on Go1 rough (gravity otherwise) | +1.0 |
| pose (`variable_posture`) | exp(−mean((q − q₀)²/std²)). Std depends on speed: standing (< 0.05) hip/thigh 0.05, calf 0.1; walking/running hip/thigh 0.3, calf 0.6; running threshold 1.5 | +1.0 |
| dof_pos_limits | | −1.0 |
| action_rate_l2 | | **−0.1** |
| air_time | count of feet with 0.05 < t_air < 0.5, gated at cmd > 0.5 | **0.0 on Go1** |
| foot_clearance | Σ \|h_foot − 0.1\| · ‖v_foot,xy‖, where **h_foot is from a TerrainHeightSensor (4-ray ring, r = 0.04 m, below each foot site)**, gated at (‖cmd_xy‖ + \|cmd_z\|) > 0.05 | −2.0 |
| foot_swing_height | Σ (peak_h_terrain / 0.1 − 1)² · first_contact, gated at cmd > 0.05 | −0.25 |
| foot_slip | Σ ‖v_foot,xy‖² · contact, gated at cmd > 0.05 | −0.1 |
| soft_landing | Σ ‖F_foot‖ · first_contact | −1e-5 |
| self_collisions / shank_collision / trunk_head_collision | number of substeps with force > 10 N (history length 4) | −0.1 each |
| body_ang_vel, angular_momentum | | 0.0 |

Other mjlab settings:
- Terminations: time_out, `out_of_terrain_bounds`, and `illegal_contact` on **thigh–ground contact**. The base `fell_over` term (70°) is **removed** for Go1 rough; the code comment says "On rough terrain the quadruped tilts significantly; don't terminate on orientation alone."
- Commands: resampled every 3–8 s; `rel_standing_envs = 0.1`; `rel_heading_envs = 0.3`; `rel_forward_envs = 0.2`; lin x/y ±1.0; ang_z ±0.5.
- Pushes every 1–3 s.
- Foot friction is randomised per axis (slide 0.3–1.5, condim 6).
- Height scan: 1.6 × 1.0 m grid at 0.1 m, yaw-aligned, max distance 5 m, scaled by 1/5, noise ±0.1.
- The critic additionally sees foot height, air time, contact and contact forces.

**G. walk-these-ways (Margolis & Agrawal 2022), Go1** — [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py), [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py), [go1_config.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/go1/go1_config.py)

Scales:
- tracking_lin_vel / ang_vel: exp kernel, σ = 0.25 (the scale is inherited from the base config and was not checked).
- tracking_contacts_shaped_force +4.0: −Σ(1 − C_des)(1 − exp(−F²/100))/4, with `gait_force_sigma = 100`.
- tracking_contacts_shaped_vel +4.0: −Σ C_des (1 − exp(−v²/10))/4, with `gait_vel_sigma = 10` and kappa 0.07.
- feet_clearance_cmd_linear **−30.0**: Σ (h_cmd·phase + 0.02 − z_foot)² · (1 − C_des). **z_foot is world z; `reference_heights` is commented out.** The footswing height command ranges over 0.03–0.35 m.
- raibert_heuristic −10.0.
- orientation_control −5.0 (tracks the commanded pitch).
- jump +10.0: −(z_base − (h_cmd + 0.30))², world z.
- feet_slip −0.04.
- action_smoothness_1 −0.1 and action_smoothness_2 −0.1 (first and second differences of joint targets).
- dof_vel −1e-4.
- lin_vel_z −0.02.
- ang_vel_xy −0.001.
- collision −5.0 (thigh, calf).
- torques −1e-4, action_rate −0.01, dof_pos_limits −10.0.
- feet_air_time 0.0.

Reward combination: `only_positive_rewards_ji22_style = True`, i.e. r = r_pos · exp(r_neg / 0.02), with `sigma_rew_neg = 0.02` ([legged_robot.py L286–287](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)).

Terminations: body height < 0.05 and roll/pitch > 1.6 rad, plus base contact.

**Terrain:** trimesh with `terrain_noise_magnitude = 0.0`, `measure_heights = False` and `terrain_proportions = [0,…,0,1.0]`. In effect it trains blind on flat ground.

**H. DreamWaQ (Nahrendra et al., ICRA 2023), A1, blind** — [arXiv 2301.10602, Table I](https://arxiv.org/html/2301.10602)
- lin tracking exp(−4·err²) at 1.0, i.e. σ = 0.25.
- ang tracking at 0.5.
- v_z² at −2.0; ω_xy² at −0.05; orientation ‖g‖² at −0.2.
- q̈² at −2.5e-7.
- joint power \|τ\|·\|q̇\| at −2e-5.
- body height (h_des − h)² at −1.0.
- **foot clearance (p_des,z − p_z)² · v_f,xy at −0.01.** The paper gives neither a numeric target nor its reference frame.
- action rate at −0.01; smoothness (a_t − 2a_{t−1} + a_{t−2})² at −0.01.
- power distribution var(τ·q̇)² at −1e-5.
- No feet_air_time, no stand_still and no termination definition are given.
- Curriculum: game-inspired, over smooth / rough / discrete / stairs terrain, 10 levels, inclination 0–22°, plus a grid-adaptive command curriculum for low speeds.

**I. Extreme Parkour (Cheng et al. 2023), A1** — [legged_robot_config.py](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot_config.py), [legged_robot.py](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py)

Terms:
- tracking_goal_vel +1.5 = min(⟨v_xy, dir_to_waypoint⟩, v_cmd) / v_cmd. This is linear and capped, not exponential.
- tracking_yaw +0.5 = exp(−\|yaw_target − yaw\|).
- lin_vel_z −1.0, scaled ×0.5 on non-parkour terrain classes.
- ang_vel_xy −0.05.
- orientation −1.0, applied **only on terrain class 17** and zeroed elsewhere.
- dof_acc −2.5e-7.
- collision −10.0.
- action_rate −0.1, using the **L2 norm, not the squared norm**.
- delta_torques −1e-7; torques −1e-5.
- hip_pos −0.5 (hip deviation squared).
- dof_error −0.04 (Σ (q − q₀)²).
- feet_stumble −1, defined as ‖F_xy‖ > 4·\|F_z\|.
- feet_edge −1: counts feet in contact on terrain edge cells, active only when terrain_level > 3.

Settings: `tracking_sigma = 0.2`, `soft_torque_limit = 0.4`, `only_positive_rewards = True`. **No feet_air_time, no clearance, no base height.**

Terminations: \|roll\| > 1.5, \|pitch\| > 1.5, z < −0.25, or goal reached.

**J. Robot Parkour Learning (Zhuang et al. 2023), Go1 field config** — [go1_field_config.py](https://github.com/ZiwenZhuang/parkour/blob/main/legged_gym/legged_gym/envs/go1/go1_field_config.py)
- tracking_world_vel +3.0; tracking_ang_vel +0.05.
- legs_energy_substeps −2e-5.
- exceed_dof_pos_limits −0.8; exceed_torque_limits_l1norm −0.8.
- lin_vel_z −1.0; ang_vel_xy −0.05; orientation −4.0.
- dof_acc −2.5e-7; collision −10.0; action_rate −0.1.
- delta_torques −1e-7; torques −1e-5.
- yaw_abs −0.8; lin_pos_y −0.8; hip_pos −0.4; dof_error −0.04.
- `soft_dof_pos_limit = 0.8`, `max_contact_force = 200`.
- There are no foot clearance or air-time terms. The skill comes from terrain and from energy regularisation.

**K. robot_lab (fan-ziqi), Go2 rough (Isaac Lab extension, widely used community Go2 recipe)** — [unitree_go2/rough_env_cfg.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/quadruped/unitree_go2/rough_env_cfg.py), [mdp/rewards.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/mdp/rewards.py)

Tracking terms:
- track_lin 3.0, track_ang 1.5.

Base terms:
- lin_vel_z −2.0, ang_vel_xy −0.05.
- upward +1.0, computed as (1 − g_z)².
- base_height target 0.33 m.

Joint and action terms:
- joint torques −2.5e-5, joint_acc −2.5e-7, joint_power −2e-5.
- joint_pos_limits −5.0.
- stand_still −2.0: joint L1 deviation gated at ‖cmd‖ < 0.06 and scaled by uprightness clamp(−g_z, 0, 0.7)/0.7.
- joint_pos_penalty −1.0, joint_mirror −0.05.
- action_rate −0.01.

Contact terms:
- undesired_contacts −1.0, on all bodies except the feet.
- contact_forces −1.5e-4.

Foot terms:
- feet_air_time +0.1 (threshold 0.5); feet_air_time_variance −1.0.
- feet_contact_without_cmd +0.1: rewards first contacts when ‖cmd‖ < 0.1.
- feet_slide −0.1.
- **feet_height_body −5.0 with target −0.2 m, measured in the body frame**, i.e. foot z relative to the base, weighted by tanh(foot velocity).
- feet_gait +0.5, with diagonal pairs (FL, RR) and (FR, RL).

The world-z `feet_height` (target 0.05) exists in the code, but its weight line did not appear in the non-zero grep. I infer it is weight 0 in the rough config, but I did not confirm this.

### Inferences
- The "consensus core" that every framework shares (σ = 0.25 exp tracking, ~1.0 lin / 0.5 yaw, v_z² penalty, ω_xy² −0.05, Δa² −0.01, q̈² −2.5e-7) is safe to adopt unchanged for a Go2 in MJX.
- The scales that vary by an order of magnitude are the ones that shape gait style: air time, clearance, pose, orientation and action rate.
- The Playground Go1 recipe is the closest drop-in for a Brax/MJX stack. Its weakest point on rough terrain is that the clearance and swing-peak terms use world z (see Q2).

### Gaps
- I did not verify that the mjlab reward manager multiplies weights by step_dt. I assumed it does, since mjlab mirrors Isaac Lab's manager API.
- The current Isaac Lab `main` layout (post-restructure) was not inspected. Go2 rough weights may have changed after v2.1.0.
- DreamWaQ's foot-clearance target and reference frame are not given in the paper, and there is no official code.

## Q2. Which foot height / clearance term does each framework use, and is it relative to terrain or world z?

### Takeaway
Only mjlab computes foot clearance and swing peak relative to the local terrain, using a per-foot downward ray sensor. robot_lab avoids the problem by measuring foot height in the base frame. Playground, Isaac Lab Spot and walk-these-ways all use **absolute world z**, which is only correct on flat ground. legged_gym and Isaac Lab compute base height relative to the terrain from the height scan, but those terms are switched off by default.

### Cited Findings
- **Playground Go1:**
  - `_cost_feet_clearance` uses `foot_z = data.site_xpos[feet][..., -1]` with `delta = |foot_z − max_foot_height (0.1)|`.
  - `swing_peak = max(swing_peak, p_fz)`, again world z.
  - Both are used unchanged in `Go1JoystickRoughTerrain`.
  - Source: [joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py)
- **mjlab:**
  - `feet_clearance` asserts that the height sensor is a `TerrainHeightSensor` and uses `height_sensor.data.heights` (foot height above the terrain).
  - `feet_swing_height` tracks the peak terrain-relative height and resets it on first contact.
  - Go1 wires the sensor to the foot sites with `RingPatternCfg.single_ring(radius=0.04, num_samples=4)`, `max_distance = 1.0`, terrain geoms only.
  - Sources: [mdp/rewards.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/rewards.py), [go1/env_cfgs.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/env_cfgs.py)
- **Isaac Lab Spot `foot_clearance_reward`:** uses `body_pos_w[..., 2] − target_height`, i.e. world z. — [spot/mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/spot/mdp/rewards.py)
- **Isaac Lab Go1/Go2 rough:** has no clearance term at all. Only feet_air_time, at weight 0.01. — [go2/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py)
- **walk-these-ways `feet_clearance_cmd_linear`:** `foot_height = foot_positions[:, :, 2]  # - reference_heights`. The terrain reference is commented out, so this is world z, and the policy trains on flat ground. — [corl_rewards.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/rewards/corl_rewards.py)
- **robot_lab `feet_height_body`:** foot position minus root position, rotated into the base frame, target −0.2 m, weight −5.0. It is weighted by tanh(foot velocity), gated by ‖cmd‖ > 0.1 and scaled by uprightness. — [robot_lab rewards.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/mdp/rewards.py)
- **Base height:**
  - legged_gym `_reward_base_height` uses `mean(root_z − measured_heights)`, which is terrain-relative through the height-scan grid (scale 0 by default). — [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
  - Isaac Lab `base_height_l2` is terrain-relative only if a RayCaster `sensor_cfg` is passed (target + mean ray-hit z). — [isaaclab mdp/rewards.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab/isaaclab/envs/mdp/rewards.py)
- **Orientation on slopes:**
  - mjlab `upright` with `terrain_sensor_names=("terrain_scan",)` penalises tilt relative to the **terrain normal** estimated from the scan, not relative to gravity. — [mdp/rewards.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/rewards.py)
  - Playground uses gravity (`orientation` −5.0). — [joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py)
  - Isaac Lab sets `flat_orientation_l2` to 0.0 on rough terrain. — [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
  - Extreme Parkour applies orientation only on a single terrain class. — [legged_robot.py](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py)

### Inferences
- With a world-z clearance target of 0.1 m, as in Playground, terrain bumps of ±5–10 cm make the cost wrong in both directions:
  - On a raised patch the foot "clears" 0.1 m while barely lifting.
  - In a dip the policy gets penalised for normal steps.
  - On upslopes, a large penalty pushes the policy to avoid stepping uphill.
- For our Go2 on a rough heightfield in MJX, the cheapest terrain-relative fix is to reuse the heightfield the env already samples for the 45-point height scan: bilinearly interpolate the hfield at each foot xy and subtract. This reproduces the mjlab behaviour without an extra ray sensor. A body-frame alternative is robot_lab-style z_foot,base − (−h_nominal).
- An orientation penalty of −5.0 against gravity, as in Playground, conflicts with going up slopes. mjlab's terrain-normal upright, or a lower weight on rough terrain, is the documented remedy.

### Gaps
- Playground does not publish a terrain-relative variant for Go1, and I found no issue thread discussing the world-z clearance bug. The bug is inferred from the code.

## Q3. How do they handle zero-command standing vs walking?

### Takeaway
Every framework gates gait-inducing terms (air time, swing height, slip, sometimes clearance) to zero when the command is near zero. They differ in whether they add an explicit stand-still penalty and in what fraction of environments get a zero command. Gating thresholds range from 0.01 (Playground) to 0.1 (legged_gym, Isaac Lab, robot_lab) to 0.5 (mjlab air_time).

### Cited Findings
- **legged_gym:**
  - feet_air_time is multiplied by (‖cmd_xy‖ > 0.1).
  - `stand_still` = Σ\|q − q₀\| × (‖cmd_xy‖ < 0.1), but its scale is 0.
  - There are no explicit standing envs. Commands are uniform in ±1 and resampled every 10 s, so the only near-zero commands are those that fall below 0.1 by chance.
  - Source: [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- **Isaac Lab:** feet_air_time is gated at ‖cmd_xy‖ > 0.1, with `rel_standing_envs = 0.02` (2 % of envs get an exactly zero command). No stand-still penalty in the base or Go2 configs. — [velocity_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)
- **Playground Go1:**
  - `stand_still` −1.0 when ‖cmd‖ < 0.01.
  - air_time, feet_height and feet_slip are gated at ‖cmd‖ > 0.01. feet_clearance is not gated.
  - `pose` +0.5 is always on.
  - Command sampling uses `b = [0.9, 0.25, 0.5]`, the probability of keeping each axis non-zero. P(all three zero) = 0.1 × 0.75 × 0.5 ≈ 3.75 %.
  - Resampling times are exponential with mean 5 s.
  - Source: [joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py)
- **mjlab:**
  - `rel_standing_envs = 0.1`.
  - The `variable_posture` std switches to standing mode (hip/thigh 0.05, calf 0.1) when the command is below 0.05, and loosens to 0.3 / 0.6 when walking.
  - clearance, swing height, slip and soft landing are gated at a command of 0.05; air_time at 0.5.
  - Source: [velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py), [go1/env_cfgs.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/env_cfgs.py)
- **robot_lab Go2:** stand_still −2.0 gated at ‖cmd‖ < 0.06, plus feet_contact_without_cmd +0.1 (rewards feet on the ground at zero command), both scaled by uprightness. — [robot_lab rewards.py](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/mdp/rewards.py)
- **walk-these-ways:** gait timing is a command (frequency 2–4 Hz), so standing is handled through the contact-schedule rewards. There is no explicit stand_still term in the CoRL recipe. — [train.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/scripts/train.py)

### Inferences
- A good pattern for our Go2 combines three things:
  - 5–10 % standing envs;
  - a stand_still or posture-tightening term when the command is below about 0.05–0.1;
  - command gating on every foot-swing term, including clearance (Playground leaves clearance ungated).
- Without these, policies typically march in place at zero command.
- mjlab's `variable_posture` does both jobs with one smooth term.

### Gaps
- None of the sources quantify how much standing-env fraction is needed. The values seen are 2 %, 3.75 % and 10 %.

## Q4. What scales worked on rough terrain, and what curriculum (terrain levels, command ranges)?

### Takeaway
The legged_gym / Isaac Lab "game-inspired" terrain curriculum is the de facto standard:
- 10 difficulty rows × 20 type columns, 8 × 8 m tiles;
- start at level ≤ 5;
- promote when the distance walked exceeds half the tile size;
- demote when the distance is below 0.5 × ‖cmd‖ × episode length.

Playground's Go1 rough task has no curriculum and uses a single Perlin-noise heightfield, fine-tuned after flat training. mjlab adds a staged command-velocity curriculum.

### Cited Findings
- **legged_gym terrain:**
  - `num_rows = 10` (levels), `num_cols = 20`, 8 × 8 m tiles, `max_init_terrain_level = 5`.
  - Proportions [smooth slope 0.1, rough slope 0.1, stairs up 0.35, stairs down 0.25, discrete 0.2].
  - Promotion when distance > env_length/2; demotion when distance < ‖cmd‖ × T × 0.5.
  - Robots that solve the last level are sent to a random level.
  - Optional command curriculum: widen lin_vel_x by ±0.5 when tracking exceeds 80 % of max (off by default).
  - Sources: [config](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py), [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py)
- **Isaac Lab ROUGH_TERRAINS_CFG:**
  - Sub-terrains: pyramid stairs 0.2 and inverted stairs 0.2 (step height 0.05–0.23 m, width 0.3 m); boxes 0.2 (0.05–0.2 m); random_rough 0.2 (noise 0.02–0.10 m); slopes 0.1 + 0.1 (0–0.4).
  - Go1/Go2 scale it down: boxes 0.025–0.1 m; random_rough 0.01–0.06 m with step 0.01.
  - Same `terrain_levels_vel` curriculum as legged_gym. Episode length 20 s.
  - Sources: [terrains/config/rough.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab/isaaclab/terrains/config/rough.py), [curriculums.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/curriculums.py), [go2/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py)
- **Isaac Lab Go2 rough "scales that worked":**
  - tracking 1.5 / 0.75; torques −2e-4; air_time 0.01; thigh-contact penalty removed; action scale 0.25.
  - Added base mass −1 to +3 kg. This matches our 3 kg payload case.
  - Source: [go2/rough_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py)
- **MuJoCo Playground Go1:**
  1. 100 M steps flat with command range {1.5, 0.8, 1.2}.
  2. Fine-tune 50 M steps with {1.5, 0.8, 2π}.
  3. Fine-tune on rough terrain for 100 M steps. "The rough terrain is modeled as a heightfield generated from Perlin noise."
  - Throughput on an A100: 417 k steps/s flat vs 291 k steps/s rough.
  - Source: [Playground paper, arXiv 2502.08844](https://arxiv.org/html/2502.08844v1)
- **mjlab:**
  - `terrain_levels_vel` with `max_init_terrain_level = 5` on `ROUGH_TERRAINS_CFG`.
  - Command curriculum, in env steps × 24:
    - step 0: lin_x (−1, 1), ang_z ±0.5;
    - 5000 × 24: lin_x (−1.5, 2.0), ang_z ±0.7;
    - 10000 × 24: lin_x (−2.0, 3.0).
  - Source: [velocity_env_cfg.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)
- **DreamWaQ:** game-inspired curriculum over smooth, rough, discrete and stairs terrain, 10 levels, inclinations 0–22°, plus a grid-adaptive command curriculum. — [arXiv 2301.10602](https://arxiv.org/html/2301.10602)

### Inferences
- For an MJX heightfield, the legged_gym curriculum is easy to reproduce:
  - stack N difficulty rows in one large hfield;
  - store a per-env level;
  - promote or demote at reset using the distance rule.
- Using Isaac Lab's Go2 scaled-down noise ranges (random rough 1–6 cm, boxes 2.5–10 cm) as the target top level is a reasonable calibration for a 15 kg Go2 carrying 3 kg.

### Gaps
- No framework publishes a payload-specific reward retune. Isaac Lab only randomises base mass (−1 to +3 kg).

## Q5. Known pitfalls (reward hacking, shuffling, foot dragging, high-frequency stepping)

### Takeaway
Most documented pitfalls are visible in code comments or in later configs that reverse earlier choices:
- unreliable contact detection on meshes, which needs filtering;
- air time rewarded only on first contact, with a threshold that sets the step period;
- clearance targets that are too strict and suppress dynamic motion;
- orientation termination or penalties that hurt on rough terrain;
- negative total rewards causing early-termination seeking, which leads to positive clipping.

### Cited Findings
- **Contact detection on meshes:** legged_gym's air-time code says "Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes" and ORs the contact with the previous step. Playground copies the same filter. — [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py), [joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py)
- **Early-termination seeking:** `only_positive_rewards = True  # if true negative total rewards are clipped at zero (avoids early termination problems)`. Playground clips the total to ≥ 0. walk-these-ways uses r_pos·exp(r_neg/0.02) instead. — [legged_gym config](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py), [walk-these-ways legged_robot.py](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py)
- **The air-time threshold sets the stepping frequency:**
  - The reward is (t_air − threshold) on landing, so steps shorter than the threshold are **penalised**. This discourages high-frequency stepping.
  - The threshold is 0.5 s in legged_gym and Isaac Lab, but 0.1 s in Playground. Playground's value tolerates fast small steps.
  - mjlab instead rewards air time within a band (0.05–0.5 s) and sets the term to 0 for Go1.
  - Sources: [legged_robot.py](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py), [joystick.py](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py), [mjlab rewards.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/rewards.py)
- **Orientation termination on rough terrain:** mjlab removes the 70° `fell_over` termination for Go1 rough because "the quadruped tilts significantly". It terminates on thigh–ground contact instead. — [go1/env_cfgs.py](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/env_cfgs.py)
- **Clearance target too strict (mjlab user report, G1 humanoid, so analogous only):**
  - The 10 cm foot-clearance target was "prohibitive for running, jumping, and dealing with big changes in elevation". The author cut it 10×, and cut `action_error_l2` 10× because it suppressed dynamic behaviour.
  - Raising the upright reward to equal the velocity-tracking weight stopped the robot "falling forward" to chase high velocity commands.
  - Out-of-range height-scan values in gaps caused failures. The fix was normalising to [0, 1] with a 3 m max range.
  - Source: [Perception-aware RL locomotion with Mujoco/Mjlab (blog)](https://eufrizz.github.io/perceptive-locomotion)
- **Foot dragging / stumbling:**
  - legged_gym and Extreme Parkour provide `feet_stumble` (‖F_xy‖ > 5 or 4 × \|F_z\|). Extreme Parkour uses it at −1 together with `feet_edge` −1 to stop feet catching on edges.
  - Playground, mjlab and DreamWaQ instead penalise height error weighted by foot horizontal velocity (\|h − h*\|·‖v_xy‖ or (h* − h)²·v_xy). This specifically punishes moving feet that are low, i.e. dragging.
  - Sources: [Extreme Parkour legged_robot.py](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py), [DreamWaQ](https://arxiv.org/html/2301.10602)
- **unitree_rl_gym Go2 trains on flat ground by default** (`mesh_type = 'plane'`). Users who expect a rough-terrain policy from it will not get one. — [unitree_rl_gym base config](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/legged_gym/envs/base/legged_robot_config.py)

### Inferences
Probable failure modes for our Playground Go2 rough setup, with likely fixes:
- **Stubbing toes on bumps:** world-z clearance and swing-peak terms will mis-shape the gait on the heightfield. Swap in terrain-relative foot height.
- **High-frequency stepping:** possible with the 0.1 s air-time threshold. Raise it to about 0.2–0.3 s, or use the mjlab band form.
- **Avoiding slopes:** a −5 orientation penalty against gravity can cause this. Lower the weight or measure against the terrain normal.
- **Marching in place:** ungated feet_clearance at zero command. Gate it by command.
- **Payload:** randomise base mass over about (−1, +3) kg as Isaac Lab does for Go2, rather than training only at exactly 3 kg.

### Gaps
- I found no GitHub issue in legged_gym, Isaac Lab or Playground that explicitly documents shuffling or foot-dragging with a fix. Searches surfaced only papers and course pages ([search results incl. MARG arXiv 2509.20036](https://arxiv.org/pdf/2509.20036)).
- The pitfalls above are therefore drawn from code comments, config reversals and one blog post, not from issue threads.
- Extreme Parkour and Robot Parkour reward numbers are for A1/Go1 with goal-direction tracking. They are not directly velocity-command comparable.

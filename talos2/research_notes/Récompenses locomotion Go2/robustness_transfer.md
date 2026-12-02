# Robustness rewards and training design for Go2 locomotion (falls on slopes and obstacles, sim-to-sim and sim-to-real)

Context: Go2 policy trained in MJX (MuJoCo Playground, Brax PPO, rough heightfield), deployed in CPU MuJoCo mission sim. About 40% of missions end in falls, mostly while turning in place on slopes steeper than 20%, near trees, with the robot almost stationary.

Note on sources: GitHub raw fetches for mujoco_playground source files returned 404 during this session, so the Playground Go1 default reward and randomization numbers could not be re-verified online. The repo's own `rl/train.py` uses Playground 0.0.5. Verify the exact values in the installed `mujoco_playground/_src/locomotion/go1/joystick.py` and `randomize.py` inside the WSL venv. The legged_gym, mjlab and Isaac Lab numbers below were fetched from source.

## Q1. Reward terms that reduce falls

### Takeaway
Reference stacks (legged_gym, mjlab, Isaac Lab) do not prevent falls with a large termination penalty. They use a moderate termination or upright term, small penalties on body angular velocity, a contact penalty on thigh and calf links, foot slip and stumble terms, and only-positive reward clipping. For this team's failure mode, the most actionable change is to make orientation, base height and stand-still terms relative to the terrain normal and local terrain height. The default world-frame gravity penalty actively pushes the policy into odd postures on slopes. Also add an "undesired contact" penalty on thigh and calf bodies, which requires their collision geoms to be enabled.

### Cited Findings
- legged_gym base defaults: tracking_lin_vel 1.0, tracking_ang_vel 0.5, lin_vel_z -2.0, ang_vel_xy -0.05, torques -1e-5, dof_acc -2.5e-7, feet_air_time 1.0, collision -1.0, action_rate -0.01. Termination, orientation, base_height, stumble and stand_still are all 0 by default. tracking_sigma is 0.25, max_contact_force is 100, and only_positive_rewards is True. — [legged_gym config](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot_config.py)
- legged_gym formulas: [legged_robot.py](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py)
  - stumble = 1 if any foot has |F_xy| > 5·|F_z|
  - collision = Σ 1[|F| > 0.1] over penalized bodies (thigh and calf in the ANYmal and A1 configs)
  - stand_still = Σ|q − q_default| · 1[|cmd_xy| < 0.1]
  - orientation = g_x² + g_y² of projected gravity, which is world-frame and therefore penalizes standing on slopes
  - base_height = (mean(root_z − measured_heights) − target)², so it is relative to the terrain under the robot
  - termination = reset and not timeout, added after clipping
- mjlab velocity task (the newest Berkeley MuJoCo-Warp stack) uses these reward weights: [mjlab velocity_env_cfg.py](https://raw.githubusercontent.com/mujocolab/mjlab/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)

  | Term | Weight | Parameters |
  |---|---|---|
  | track_linear_velocity | +2.0 | std 0.5 |
  | track_angular_velocity | +2.0 | std 0.707 |
  | upright | +1.0 | std 0.447 |
  | pose | +1.0 | walking/running thresholds |
  | dof_pos_limits | -1.0 | |
  | action_rate_l2 | -0.1 | |
  | foot_clearance | -2.0 | target 0.1 m |
  | foot_swing_height | -0.25 | |
  | foot_slip | -0.1 | command_threshold 0.05 |
  | soft_landing | -1e-5 | |
  | body_ang_vel, angular_momentum | 0 | overridden per robot |

  - Termination: fell_over at 70° tilt.
  - Angular tracking gets the same weight as linear tracking, unlike legged_gym's 0.5 ratio.
- Playground's joystick reward set includes tracking lin/ang velocity, feet airtime, clearance, phase, slip, orientation, torque, joint position, action rate, energy, pose deviation, termination, stand still, lin_vel_z and ang_vel_xy. The total is "clipped to ensure it remains non-negative." The joystick env uses a feet-only collision model and terminates when the robot is upside down. — [MuJoCo Playground paper](https://arxiv.org/html/2502.08844v1)
- The team's own `rl/train.py` comment says the Playground Go1 default orientation weight is -5 and computed in the world frame, so it penalizes slopes. The repo already contains `rl/slope_reward.py`, a terrain-normal orientation cost, behind the `--slope` flag. — local file `C:\Users\fredb\Documents\Hackathon\talos2\rl\train.py`

### Inferences
**Collision model.** Because Playground joystick uses feet-only collision, thighs, calves and trunk never collide with trees or terrain in training. In the mission sim, contact with tree trunks or steep ground is a completely unseen event, which is a likely direct cause of "falls near trees."
- Enable thigh, calf and trunk collision geoms, at least primitive capsules, in the training MJCF.
- Add an `undesired_contacts` penalty of about -1.0 per body in contact, using legged_gym's 0.1 N threshold or Isaac Lab's 1 N.
- Terminate on trunk contact.

**Orientation.** Replace or complement world-frame orientation (-5) with the existing terrain-normal version (`--slope`). Use the full weight against the terrain normal, and keep a small world-gravity term around -0.5 to -1 so the robot still leans into slopes.

**Stationary turning.** The failure happens almost stationary, so the stand_still and pose terms dominate there.
- Make stand_still and pose costs active only when |cmd_xy| < 0.1 *and* |cmd_yaw| < 0.1. If stand_still is gated only on cmd_xy, as in legged_gym, it fights turning in place: the policy is punished for moving its legs when it is told to rotate.
- Add a base-height term relative to the terrain under the feet, (z_base − mean(z_feet) − 0.27–0.30 m for Go2)², at about -1 to -10. This stops crouch or lean hacks on slopes.

**Angular velocity.** Penalize ang_vel_xy around -0.05 to -0.1 (rolling and pitching) and lin_vel_z around -0.5 to -2.0. Raise angular yaw tracking toward lin tracking (mjlab uses 2.0/2.0; the team uses 2.0/0.8), because turn-in-place quality is exactly what fails.

**Stumble and slip.** Add stumble (|F_xy| > 5·|F_z|) at about -0.5 to -1 if tree roots or obstacle edges exist. Keep feet_slip at about -0.1 to -0.25, and do not raise it so high that the robot refuses to step on low-friction ground.

**Termination.** A large termination penalty (for example -100 to -200) is a common alternative to positive-only clipping, but no source fetched here gives a validated number. With clipped positive-only rewards, use a termination penalty of -1 to -10 relative to tracking weights of about 2 per step, or simply rely on lost future reward. Also count tilt > 60–70° as termination, as mjlab does with 70°, instead of only "upside down." Otherwise the policy can lie on its side and still collect reward.

### Gaps
- Exact Playground Go1 default reward weights (for example termination, stand_still, feet_slip) could not be re-fetched. Check the installed `joystick.py`.
- No source found that quantifies "termination penalty magnitude vs fall rate" for quadrupeds.

## Q2. Training distribution: commands, terrain, domain randomization, episode length, obstacles

### Takeaway
Reference stacks explicitly train standing and heading-tracking subsets, change commands every 3–10 s, train on slopes up to about 40% (Isaac Lab, tan = 0.4) and steeper, randomize friction across roughly 0.3–1.25, and push the robot every 1–15 s. To match the mission sim, train turn-in-place commands on 20–40% slopes, sample yaw rate independently of linear velocity, and add tree-like obstacles to the heightfield or as geoms.

### Cited Findings
**legged_gym commands, randomization and noise** — [legged_gym config](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot_config.py); [legged_robot.py](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py)
- Commands: heading_command True, resampling 10 s, lin_vel_x/y ±1.0, yaw ±1.0, heading ±π.
- Heading mode sets yaw = clip(0.5·wrap(heading_cmd − heading), −1, 1).
- Commands with |cmd_xy| ≤ 0.2 are zeroed while yaw is kept, so turn-in-place samples arise naturally.
- Domain randomization: friction 0.5–1.25, added mass ±1 kg (off by default), pushes every 15 s up to 1.0 m/s.
- Episode length: 20 s.
- Observation noise: dof_pos 0.01, dof_vel 1.5, ang_vel 0.2, gravity 0.05, height 0.1.

**legged_gym terrain**
- Terrain proportions: smooth slope 0.1, rough slope 0.1, stairs up 0.35, stairs down 0.25, discrete 0.2.
- Grid: 10 levels × 20 types, each tile 8 m × 8 m.
- Curriculum: the robot moves up a level if it walks more than half a tile. It moves down if it travels less than 0.5·|cmd|·T.

**mjlab velocity task** — [mjlab velocity_env_cfg.py](https://raw.githubusercontent.com/mujocolab/mjlab/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)
- Command mix: resampling 3–8 s, 10% standing envs, 30% heading envs, 20% forward-only envs. Ranges are lin ±1.0 and yaw ±0.5, then widened by curriculum to yaw ±0.7.
- Pushes every 1–3 s: lin ±0.5 m/s, roll and pitch ±0.52 rad/s, yaw ±0.78 rad/s.
- Foot friction 0.3–1.2, encoder bias ±0.015 rad, COM offset ±2.5–3 cm.
- Reset: yaw ±π, drop height 0.01–0.05 m.
- Episode length: 20 s.

**Isaac Lab ROUGH_TERRAINS_CFG** — [Isaac Lab rough.py](https://raw.githubusercontent.com/isaac-sim/IsaacLab/main/source/isaaclab/isaaclab/terrains/config/rough.py)
- Pyramid slopes and inverted slopes at 0.1 each, slope_range 0–0.4.
- Stairs 0.05–0.23 m, boxes 0.05–0.2 m, random rough 0.02–0.10 m noise.

**Other sources**
- Playground Go1 joystick schedule: stage 1 commands ±{1.5, 0.8, 1.2} for 100M steps, then yaw widened to 2π for 50M, then 100M on rough Perlin terrain. Trained flat in about 5 min on 2×4090. Throughput was 291k steps/s for RoughTerrain on an A100. — [Playground paper](https://arxiv.org/html/2502.08844v1)
- A study reports that the wider velocity-command range (±1.5, ±0.8, ±1.2) transferred well to the real robot, while a narrower range made transfer much harder. — [What Matters for Simulation to Online RL on Real Robots (arXiv 2602.20220)](https://arxiv.org/pdf/2602.20220), reported via search summary and not read in full.
- UniLab's Go1 configs randomize Kp/Kd multipliers 0.9–1.1, and base mass −1 to +3 kg on rough terrain. — [UniLab arXiv 2605.30313](https://arxiv.org/pdf/2605.30313), via search summary.

### Inferences
**Turn-in-place training.** The failure is turn-in-place on slopes over 20%, and the default rough Playground heightfield is Perlin noise with small slopes. Build a dedicated curriculum tile set: inclined planes or pyramid slopes at 0–50% (0–27°), with a perlin overlay. The repo already has a `mission` terrain built from mission relief tiles. Sample commands so that:
- about 15–20% are pure yaw (|v| = 0, |ω| in 0.3–1.0 rad/s);
- about 10% are full stand;
- the rest are mixed.

Train with direct yaw-rate commands rather than only heading mode, since the mission planner sends yaw rates.

**Episode length.** The repo's own comment says mission falls occur after 60–90 s, while training episodes are 20 s. Longer episodes (`--episode_s`) help reveal drift. The more important fix is resampling commands every 3–8 s *within* episodes, so each episode contains several start-stop-turn transitions.

**Obstacles.** Add 5–20 vertical cylinders of 0.1–0.4 m radius per tile as heightfield spikes or capsule geoms, with thigh and calf collision on. Without them, contact with trees is out of distribution.

**Push and randomization ranges** for an 8 GB GPU at about 120k steps/s:
- Pushes: every 5–10 s, 0.5–1.0 m/s.
- Friction: 0.3–1.25.
- Added trunk mass: −1 to +3 kg, plus the payload used in missions.
- Kp/Kd scale: 0.9–1.1.
- Motor strength: 0.9–1.1.
- Action latency: 0–1 control step (0–20 ms).

At 120k steps/s, 200M steps take about 30 min, so 3–5 iterations per day are feasible.

### Gaps
- No source found giving a measured "fraction of turn-in-place commands" versus fall rate.
- The mjlab and Isaac Lab Go2-specific overrides (Go2 friction, mass, termination contacts) were not fetched.

## Q3. Asymmetric actor-critic, teacher-student, DreamWaQ, RMA, Miki 2022, Walk These Ways, HIMLoco, Barkour, recovery

### Takeaway
The cheapest high-value method for a hackathon is the asymmetric (privileged) critic Playground already uses. The critic sees uncorrupted states, contact forces, perturbation forces and torques. Add a terrain height scan, friction and contact flags to the critic only. Teacher-student (RMA, Miki 2022) and estimator methods (DreamWaQ, HIMLoco) give larger robustness gains but cost one or more extra training stages. They are worth it only if days remain.

### Cited Findings
- In Playground, the policy and value networks are MLPs of 512-256-128 with Swish activations. The critic also receives "uncorrupted versions" of signals plus contact, perturbation forces and joint torques. — [Playground paper](https://arxiv.org/html/2502.08844v1)
- In mjlab, observation noise is applied to the actor only, with critic corruption disabled. The actor gets a height_scan (1.6 × 1.0 m grid at 0.1 m resolution) with noise ±0.1. — [mjlab velocity_env_cfg.py](https://raw.githubusercontent.com/mujocolab/mjlab/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)
- legged_gym's measured height points cover x from −0.8 to 0.8 and y from −0.5 to 0.5 at 0.1 m spacing, giving 187 points. — [legged_gym config](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot_config.py)
- Playground getup and recovery: train with a power termination cutoff of 400 W, then finetune with a joint velocity cost. Handstand reduces the power budget from 400 W to 200 W. Joystick, handstand and getup policies transferred zero-shot to the real Go1. — [Playground paper](https://arxiv.org/html/2502.08844v1)
- Key papers, linked for the writer. Mechanisms are described from the papers' abstracts; their specific numbers were not re-fetched this session.
  - [Rudin et al. 2021, Learning to Walk in Minutes (legged_gym)](https://arxiv.org/abs/2109.11978): game-inspired terrain curriculum with massively parallel PPO.
  - [Kumar et al. 2021, RMA](https://arxiv.org/abs/2107.04034): adaptation module estimates an extrinsics latent from history.
  - [Miki et al. 2022, Learning robust perceptive locomotion](https://arxiv.org/abs/2201.08117): teacher-student with a belief encoder fusing proprioception and noisy height scans.
  - [Margolis & Agrawal 2022, Walk These Ways](https://arxiv.org/abs/2212.03238): multiplicity of behaviors via gait-parameter commands.
  - [Nahrendra et al. 2023, DreamWaQ](https://arxiv.org/abs/2301.10602): asymmetric actor-critic with a context-aided estimator for blind terrain.
  - [Long et al. 2023, HIMLoco](https://arxiv.org/abs/2312.11460): hybrid internal model with contrastive learning.
  - [Caluwaerts et al. 2023, Barkour](https://arxiv.org/abs/2305.14654): agility benchmark with specialist-to-generalist distillation.
  - [Lee et al. 2020, Learning quadrupedal locomotion over challenging terrain](https://arxiv.org/abs/2010.11251): teacher-student with a TCN on proprioceptive history.

### Inferences
**Hackathon priority order:**
1. Asymmetric critic with privileged terrain, friction and contact information (nearly free).
2. History of observations in the actor, for example the last 3–5 frames stacked or a small 1D-CNN over 50 steps. This is the "implicit RMA/DreamWaQ" effect without a second stage.
3. Egocentric height scan in the actor (`--heightscan` exists in the repo), because the mission sim has 3D terrain and the robot must see slope direction before turning.
4. Only if time remains: teacher-student distillation.

**Recovery reward.** Because falls occur near-stationary, a "recovery" bias can be added cheaply. Push hard during stand and turn commands (pushes at 0.5–1.0 m/s while |cmd| ≈ 0). This forces the policy to learn stepping responses instead of a rigid stance that tips over.

### Gaps
- Numeric reward tables of DreamWaQ, HIMLoco and Walk These Ways were not re-fetched. Consult the linked repos (for example HIMLoco is built on legged_gym, so it uses similar weights) before quoting numbers.

## Q4. Sim-to-sim gap MJX vs CPU MuJoCo

### Takeaway
Most MJX-to-CPU discrepancies come from the deployment model not exactly matching the training MJCF: solver iterations and ls_iterations, timestep and decimation, contact pairs or culling, actuator gains, armature, frictionloss and the action-to-target mapping. The mission sim must load the *same* XML options and actuator model as training, plus the trees and the 3D terrain. Collision geoms that were disabled in training (thighs, trunk) become new contacts in the mission.

### Cited Findings
- Playground DM Control environments modify the original XMLs: reduced solver iterations and ls_iterations, sometimes a changed timestep, contact culling (max_contact_points, max_geom_pairs), or contacts disabled entirely. — [Playground paper / search summary](https://arxiv.org/html/2502.08844v1)
- MJX docs advise bringing iterations and ls_iterations "down to just low enough that the simulation remains stable." Accurate solver forces matter less in RL with domain randomization. A single MJX instance can be about 10× slower than CPU MuJoCo. — [MJX docs](https://mujoco.readthedocs.io/en/3.0.1/mjx.html)
- The MuJoCo Warp docs warn that reducing these limits too much can prevent the constraint solver from converging and cause inaccurate or unstable simulation. — [MuJoCo Warp docs](https://mujoco.readthedocs.io/en/3.5.0/_sources/mjwarp/index.rst.txt)
- mjlab settings: timestep 0.005 s, decimation 4 (50 Hz policy), iterations 10, ls_iterations 20, nconmax 35, njmax 1500. Actuator models include ideal PD, a DC motor with velocity-dependent torque saturation, and a learned MLP actuator. Actuation delay is quantized to the physics timestep. — [mjlab cfg](https://raw.githubusercontent.com/mujocolab/mjlab/main/src/mjlab/tasks/velocity/velocity_env_cfg.py); [mjlab paper arXiv 2601.22074](https://arxiv.org/html/2601.22074v1)
- Playground deploys at 50 Hz via ONNX with a 500–2000 Hz state estimator for linear velocity. — [Playground paper](https://arxiv.org/html/2502.08844v1)
- Unitree's mjlab repo validates policies in unitree_mujoco (CPU, DDS) before hardware, and pins mjlab v1.6.0 with MuJoCo/MuJoCo-Warp 3.11. Go2 has a velocity task (`Unitree-GO2-Flat`). — [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)

### Inferences
**Sim-to-sim checklist**, in order of likely impact:
1. Identical `<option>` settings: timestep, iterations, ls_iterations, cone, impratio, noslip. Identical `n_substeps` and decimation, and identical default joint pose and action_scale mapping.
2. Identical actuator model: Kp, Kd, forcerange (Go2 is about 23.7 N·m hip and thigh and 45.4 N·m knee in the menagerie model; verify), armature and frictionloss.
3. Identical collision set. If mission trees or terrain contact thighs and the trunk, include these geoms in training.
4. The heightfield versus mesh terrain contact model. A mesh terrain in the mission versus a heightfield in training changes contact normals on slopes. Use hfield in both, or train with mesh tiles.
5. Observation pipeline: projected gravity from the same quaternion convention, the same joint ordering, and the same last-action buffer.
6. Latency: if the mission sim adds no delay, still train with 0–20 ms random delay to make the policy tolerant.

**Diagnostic.** Run the exact training env in CPU MuJoCo (`mujoco.mj_step` with the MJX model converted back), with no trees, the same slope and the same commands. If falls persist, the gap is physics or interface. If not, it is distribution: trees, slopes and commands. The repo has `rl/eval_cpu.py` and `rl/debug_transfer.py` for this.

### Gaps
- No public issue was found reporting this exact symptom (MJX-trained Go2 falls in CPU MuJoCo only when turning on slopes). The GitHub issue search could not be performed because of fetch 404s.

## Q5. Reward hacking and pitfalls that make policies brittle

### Takeaway
Good training episode length does not imply mission robustness when:
- the training distribution lacks the mission's conditions (steep-slope turn-in-place, obstacle contact);
- positive-only reward clipping lets the policy survive with poor tracking;
- world-frame orientation and stand-still costs encourage stiff, wide-stance "statue" behavior that tips over when it finally has to step on a slope.

### Cited Findings
- legged_gym defaults use only_positive_rewards True and add termination after clipping. — [legged_gym config](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot_config.py)
- legged_gym's feet_air_time reward is gated off when |cmd_xy| < 0.1, so no stepping incentive exists for pure-yaw commands. — [legged_robot.py](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py)
- mjlab gates air_time, clearance, slip and soft-landing terms on a command threshold of 0.05 (0.5 for air_time). — [mjlab cfg](https://raw.githubusercontent.com/mujocolab/mjlab/main/src/mjlab/tasks/velocity/velocity_env_cfg.py)
- The team's shaping notes that default weights converge to a "stay standing" local optimum, with velocity tracking near 0. — local `rl/train.py`

### Inferences
**Gating pitfall.** Gait terms are gated on the *linear* command norm, so during turn-in-place the policy gets no reward for proper stepping. Combined with stand_still and pose penalties, it learns to rotate by shuffling or sliding feet without lifting them. On slopes over 20%, that shuffle slips (low tangential margin) and tips over. Fix: gate gait terms on (|cmd_xy| + 0.3·|cmd_yaw|) > threshold, and exclude yaw-only commands from stand_still.

**Evaluation metric.** Episode length on the training distribution is a weak metric. Add a fixed evaluation suite of turn-in-place at 0.5 and 1.0 rad/s on 20/30/40% slopes, with low friction (0.4) and a nearby cylinder obstacle. Report the fall rate per cell and select checkpoints on it, not on reward.

**Other pitfalls:**
- High action_rate or torque penalties make gaits stiff.
- Very low feet_clearance targets cause toe-stubbing on roots.
- A feet_slip penalty that is too high causes freezing on low friction.
- Orientation penalized against world gravity causes leaning uphill hacks or refusal to stand on slopes.
- A noise-free actor overfits to perfect state.

### Gaps
- No quantitative study was found comparing these gating choices.

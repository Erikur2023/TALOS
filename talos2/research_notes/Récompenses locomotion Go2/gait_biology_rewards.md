# Natural, speed-dependent gaits for RL quadruped locomotion (Go2): biology and reward design

Scope: animal biomechanics (duty factor, Froude number, stride frequency and length, energetics) turned into numbers for a Unitree Go2, plus RL reward and structure designs (periodic reward composition, Walk These Ways, CPG-RL, energy-emergent gaits) with formulas and coefficients. Also covers how to get smooth slow walking, longer strides and higher swing, and how to turn in place.

Go2 geometry used below (from the official URDF): thigh 0.213 m, calf 0.213 m (fully extended leg about 0.426 m), hip x offset ±0.1934 m, total mass 16.09 kg — [unitree_ros go2_description.urdf](https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/robots/go2_description/urdf/go2_description.urdf). Working hip height for Froude calculations: **h ≈ 0.31 m** (see the Inferences under question 1 for how this was derived).

---

## Q1. Biology: duty factor, Froude transitions, stride frequency and length, energetics, and the numbers for Go2

### Takeaway
Quadrupeds switch walk to trot at Froude number Fr = v²/(g·h) ≈ 0.3–0.5, and dogs trot from about Fr 0.5 up to about 3. They choose the gait and speed that minimise energy per distance. Stride length grows roughly as h·Fr^0.3, and stride frequency rises roughly linearly with speed within a gait. For Go2 (h ≈ 0.31 m), this gives a walk below about 0.9–1.0 m/s, a walk-trot transition at **about 0.95–1.25 m/s**, a gallop or bound above about 2.3 m/s, and a natural stride frequency of only **about 1.2–2.0 Hz between 0.3 and 1.0 m/s**. That is much slower than the 2–4 Hz most RL policies use.

### Cited Findings
- **Duty factor definition:** the fraction of the cycle a foot is on the ground. A duty factor above 0.5 is a "walk" and below 0.5 is a "run" — [Wikipedia: Gait](https://Www.wikipedia.org/wiki/Gait).
- One 2008 kinematic dataset reports a mean duty factor of 0.59 for walking and 0.38 for running. That table is not from the Maes dog study — [PMC2658658 table 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC2658658/table/tbl4).
- **Dogs (Maes et al. 2008, J Exp Biol, walk to rotary gallop):** for each foot, cycle duration decreases and stride length increases with speed. Swing duration increases only at the highest speeds, which the authors link to spine flexion — [HAL hal-00263951](https://hal.archives-ouvertes.fr/hal-00263951) (abstract only; the full text was blocked, so no numeric duty factors were extracted).
- Dogs prefer the walk at low speed and the more economical trot from **0.5 Fr up to 3 Fr** (citing Jayes & Alexander 1978 and Bryce & Williams 2017). The walk is "vaulting" (inverted pendulum, Cavagna 1977) and the trot is "bouncing" (spring-mass, Blickhan 1989) — [Frontiers Bioeng. 2023, dog breeds](https://www.frontiersin.org/journals/bioengineering-and-biotechnology/articles/10.3389/fbioe.2023.1193177/pdf).
- The walk-run transition typically occurs at **Fr ≈ 0.3–0.5**. One horse study finds a consistent transition at about 0.35 — [PMC6916616 review](https://pmc.ncbi.nlm.nih.gov/articles/PMC6916616).
- **Dynamic similarity (Alexander & Jayes 1983):** animals at equal Froude number move similarly, with matching phase, duty factor and relative stride length. This holds well for cursorial mammals above about 5 kg, but not for cursorial vs non-cursorial animals in general — [SFU dynamic similarity paper](https://www.sfu.ca/locomotionlab/assets/dynsimwalk1997.pdf); [PMC4933880](https://pmc.ncbi.nlm.nih.gov/articles/PMC4933880).
- **Alexander's stride-length regression:** relative stride λ/h ≈ 2.3·Fr^0.3, fitted on log data across many animals — [Watkins summary of Alexander](https://www.sjsu.edu/faculty/watkins/alexander.htm). The search summary phrased it the other way round (Fr ≈ 2.3·(λ/h)^0.3). The standard form, λ/h = 2.3·Fr^0.3, is the only one that gives plausible numbers. Verify against Alexander (1976/1984) before quoting it formally.
- **Froude numbers at gait boundaries (Fu et al. 2021, Table 3, F = v²/(g·h)):** walk 0.10 (dog), 0.05 (sheep), 0.07 (horse), 0.059 (A1). Trot 0.50 (dog), 0.30 (sheep), 0.61 (horse), 0.316 (A1). Bound or gallop 1.73 (dog), 1.10 (sheep), 1.70 (horse), 1.110 (A1) — [Fu et al. CoRL 2021](https://ar5iv.labs.arxiv.org/html/2111.01674).
- **Heglund & Taylor 1988** (16 species, 30 g to 200 kg):
  - Preferred trotting speed ≈ **1.09·Mb^0.222** m/s.
  - Stride frequency at the preferred trot ≈ **3.35·Mb^-0.130** Hz.
  - Trot-gallop transition speed scales with Mb^0.216, and stride frequency there scales with Mb^-0.150.
  - Stride frequency rises almost linearly with speed within the trot.
  - Small animals would not walk steadily on the treadmill, so no walking allometry was given.
  - Sources: [Heglund & Taylor 1988 PDF](https://www.originalwisdom.com/wp-content/uploads/bsk-pdf-manager/2019/10/Heglund-and-Taylor_1988_Speed-and-stride-frequency-and-energy-cost-per-stride-how-do-they-change-with-body-size-and-gait.pdf); [JEB 138:301](https://cob.silverchair.com/jeb/article-pdf/2638526/jexbio_138_1_301.pdf).
  - Energy cost per kg per stride at "equivalent speeds" is independent of body mass — [madbarn summary](https://madbarn.com/research/speed-stride-frequency-and-energy-cost-per-stride-how-do-they-change-with-body-size-and-gait).
- **Hoyt & Taylor 1981 (Nature 292:239):**
  - Horses or ponies (sources disagree on which) select the gait with the lowest O₂ cost at each speed.
  - Within each gait, cost per distance rises above and below a preferred speed, and the minimum cost is the same for walk, trot and gallop.
  - The transition speeds were later criticised as not rigorously determined.
  - Sources: [Nature 292:239](https://www.nature.com/articles/292239a0.pdf); [JEB 206:1557, trot-gallop energetics](https://cob.silverchair.com/jeb/article/206/9/1557/14682/The-energetics-of-the-trot-gallop-transition).
- **Viability as a competing explanation:** Shafiee, Bellegarda & Ijspeert (Nature Comms 2024) argue that avoiding falls is the primary trigger for gait transitions, with energy secondary. A walk-trot transition on flat ground improves both viability and energy — [Nature Comms 2024](https://www.nature.com/articles/s41467-024-47443-w.pdf); [arXiv 2306.07419](https://arxiv.org/html/2306.07419v2).

### Inferences (computed for Go2; not from sources)
- **Hip height.** With the commonly used legged_gym/Isaac Go2 default pose (thigh about 0.8 rad, calf about −1.5 rad), the foot sits about 0.213·cos(0.8) + 0.213·cos(0.7) ≈ 0.31 m below the hip. Add the foot radius for about 0.33 m. I use h = 0.31 m, so g·h ≈ 3.04 m²/s². The default-pose values come from my own knowledge of common configs; check them against your config.
- **Speed thresholds, v = √(Fr·g·h):**

  | Fr | Meaning | Go2 speed (h = 0.31 m) |
  |---|---|---|
  | 0.05–0.10 | Typical walk (sheep or dog, Fu Table 3) | 0.39–0.55 m/s |
  | 0.30 | Walk-trot, lower bound (A1/sheep 0.3) | 0.95 m/s |
  | 0.35 | Horse walk-trot | 1.03 m/s |
  | 0.50 | Walk-trot, upper bound (dog trot onset) | 1.23 m/s |
  | ~1.1–1.7 | Trot to bound/gallop | 1.8–2.3 m/s |
  | 1.0 | Inverted-pendulum walking limit | 1.74 m/s |

  For a hackathon Go2 running at **0.3–0.8 m/s, a biologically natural gait is a walk or a slow walking-trot**, not a fast trot.
- **Stride length λ = 2.3·h·Fr^0.3 and stride frequency f = v/λ:**

  | v (m/s) | Fr | λ (m) | f (Hz) | Swing time at the assumed duty factor |
  |---|---|---|---|---|
  | 0.3 | 0.030 | 0.25 | 1.2 | DF 0.70 → 0.25 s |
  | 0.5 | 0.082 | 0.34 | 1.5 | DF 0.65 → 0.24 s |
  | 0.8 | 0.21 | 0.45 | 1.8 | DF 0.55 → 0.25 s |
  | 1.0 | 0.33 | 0.51 | 2.0 | DF 0.45 → 0.28 s |
  | 1.5 | 0.74 | 0.65 | 2.3 | DF 0.40 → 0.26 s |

  - Animals keep swing time roughly constant at about 0.25–0.3 s. They speed up mainly by shortening stance (lower duty factor) and lengthening strides.
  - Stance foot sweep = λ·DF ≈ 0.22 m at 0.5 m/s. Go2 can reach this: horizontal reach at h = 0.31 m is about √(0.426² − 0.31²) ≈ ±0.29 m.
- **Heglund-Taylor allometry for a 15–16 kg animal:** preferred trot about 2.0 m/s at f ≈ 2.36 Hz, so λ ≈ 0.84 m. A 15 kg dog has longer legs than Go2. Rescaled by Froude to h = 0.31 m (assuming a dog hip height of about 0.5 m, which is not sourced), the preferred trot is about 1.6 m/s at about 3 Hz. Use Froude scaling rather than mass scaling for robots.
- **Duty factor targets** (a synthesis of the Wikipedia definition, the general 0.59/0.38 data and typical dog values): about 0.75 at a very slow walk, about 0.6–0.65 at a normal walk, about 0.45–0.5 at a trot, and below 0.4 at a fast trot or gallop.

### Gaps
- I could not retrieve Maes et al. 2008 numeric duty factors or speed bands for dogs (HAL blocked the bot, and the scispace PDF was empty). The commonly quoted "walk 0.6–0.75, trot 0.4–0.5" is unverified here.
- No primary source gave the coefficients for Heglund-Taylor walk-trot transition speed or for the stride frequency at the trot-gallop transition. Only exponents were found.
- A frequently cited trot-gallop Fr ≈ 2–3 was not verified. The verified figures are dogs trotting up to about 3 Fr (Frontiers 2023) and the dog gallop boundary at 1.73 (Fu Table 3).
- Hoyt & Taylor's actual O₂-vs-speed numbers were not extracted.

---

## Q2. RL methods: periodic reward composition, Walk These Ways, CPG-RL, energy-emergent gaits, gait conditioning, phase clocks. Which gives smooth slow walking without "burst then pause"?

### Takeaway
Methods that give the policy an explicit gait clock (phase observations plus a per-foot contact schedule reward, as in Siekmann 2021 and Walk These Ways 2022), or that put the clock inside the action space (CPG-RL), force continuous stepping at a commanded frequency. That removes the "burst then pause" mode that pure velocity tracking allows. Energy-minimisation (Fu 2021) produces natural walk, trot and bound per speed, but it needs per-speed experts plus distillation, and rough terrain, to work.

### Cited Findings
**Periodic reward composition (Siekmann, Godse, Fern, Hurst, ICRA 2021, Cassie)** — [ar5iv 2011.01387](https://ar5iv.labs.arxiv.org/html/2011.01387); [arXiv](https://arxiv.org/abs/2011.01387)
- **Phase indicator.** The cycle phase φ ∈ [0, 1). Each phase interval has a start A_i ~ VonMises(2πa_i, κ) and an end B_i ~ VonMises(2πb_i, κ), so P(A_i < φ < B_i) = P(A_i < φ)·(1 − P(B_i < φ)). This gives smooth expected indicators E[I_swing] and E[I_stance].
- **Coefficients.** Swing: c_frc = −1, c_spd = 0. Stance: c_spd = −1, c_frc = 0. That is, penalise foot force during swing and foot speed during stance.
- **Per-leg reward:** R = Σ_legs E[C_frc(φ+θ_leg)]·q_frc + E[C_spd(φ+θ_leg)]·q_spd.
- **Kernels:** q_frc = 1 − exp(−‖F‖²/100) and q_spd = 1 − exp(−2‖v_foot‖²), both bounded in [0, 1].
- **Swing ratio r** sets the gait (for example, phases 0.3–0.7 give r = 0.4). Offsets θ_L − θ_R ≈ 0.5 give a walk or run, and ≈ 0 gives hopping.
- **Clock input:** sin(2π(φ+θ_L)/L) and sin(2π(φ+θ_R)/L). The policy runs at 40 Hz.
- **Standing** is the case r → 0, with a gate ω = 1/(1 + exp(−50(r − 0.15))) and q_standing = 1 − exp(−(err_sym + 20·q_action_diff)).
- **Multi-gait weights:** 0.4·R_bipedal + 0.3·R_cmd + 0.1·R_smooth + 0.1·(ω−1)·q_standing − 0.1·q_hop-sym + 1.

**Walk These Ways (Margolis & Agrawal, CoRL 2022, Go1; Go2 ports exist)** — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238); [project page](https://gmargo11.github.io/walk-these-ways); [Go2 legged_gym doc](https://leggedgym-ex-doc.readthedocs.io/en/latest/_sources/user_guide/blind_locomotion/walk_these_ways.md.txt)
- **Total reward:** r = r_task·exp(c_aux·r_aux) with c_aux = 0.02, so the agent always profits from task progress.
- **Task terms:** xy tracking exp(−‖v_xy − v_cmd‖²/σ) at 0.02, and yaw tracking at 0.01.
- **Gait (augmented) terms:**
  - Swing force Σ(1 − C_cmd)·exp(−‖f‖²/σ_cf): −0.08.
  - Stance velocity Σ C_cmd·exp(−‖v_foot‖²/σ_cv): −0.08. The sign and form are as printed in the paper; the code uses the positive "1 − exp" form.
  - Body height: −0.2.
  - Pitch: −0.1.
  - Raibert foot placement (p_foot − p_cmd(s_y))²: −0.2.
  - **Swing height Σ(h_foot − h_cmd)²·C_cmd: −0.6.**
- **Fixed terms:** v_z² −4e-4, ‖ω_xy‖² −2e-5, foot slip −8e-4, collision −0.02, joint limits −0.2, torque −2e-5, q̇ −2e-5, q̈ −5e-9, action rate −2e-3, second-order action rate −2e-3.
- **Clock:** t ← t + f_cmd/50 Hz. Per-foot phases are [t+θ₂+θ₃, t+θ₁+θ₃, t+θ₁, t+θ₂]. The contact schedule is C = Φ(t,σ)(1 − Φ(t−0.5,σ)) + Φ(t−1,σ)(1 − Φ(t−1.5,σ)), which implies a duty factor of 0.5. Observations include sin(2π t_foot) for all four feet.
- **Offsets:** pronk (0,0,0), trot (0.5,0,0), bound (0,0.5,0), pace (0,0,0.5), gallop example (0.25,0,0).
- **Command ranges:** f ∈ [1.5, 4.0] Hz; swing height ∈ [0.03, 0.25] m; body height ∈ [0.10, 0.45] m; stance width ∈ [0.05, 0.45] m; vx up to ±3 m/s; ωz up to ±5 rad/s (curriculum, bin size 0.5).
- **Limits:** the paper does not give σ values or a dedicated stand mode. The only standing data is the power figure at 0 m/s per gait.

**Energy-emergent gaits (Fu, Kumar, Malik, Pathak, CoRL 2021, A1)** — [ar5iv 2111.01674](https://ar5iv.labs.arxiv.org/html/2111.01674); [PMLR](https://proceedings.mlr.press/v164/fu22a.html)
- **Reward:** r = −α₂|vx − vx*| − v_y² − ω_yaw² + α₁·(−τᵀq̇) + 20·vx*, with α₁ = 0.04 and α₂ = 20. There are no other shaping terms.
- **Emergent gaits per target speed:** 0.375 m/s gave a walk (four-beat), 0.9 m/s a trot, and 1.5 m/s a bound/gallop with about half the cycle airborne. Trot is efficient only around 0.9 m/s.
- **Terrain matters.** Flat-ground training gave tilted, unstable gaits, so fractal terrain was needed. The robot first learns to stand still (around epoch 500).
- **Transitions:** naive multi-speed training collapsed to walk and trot only. The working recipe distils three experts (L2 loss annealed to 0 over 2,500 epochs), then runs RL.

**CPG-based RL (Bellegarda, Ijspeert et al.: CPG-RL 2022, DeepTransition/Viability 2024, AllGaits 2024)** — [CPG-RL arXiv 2211.00458](https://arxiv.org/pdf/2211.00458); [AllGaits arXiv 2411.04787](https://arxiv.org/html/2411.04787v1); [Nature Comms 2024](https://www.nature.com/articles/s41467-024-47443-w.pdf)
- **Oscillators:** amplitude r̈ = a(a/4(μ − r) − ṙ); phase θ̇_i = ω_i + Σ_j r_j w_ij sin(θ_j − θ_i − φ_ij). Strong coupling uses w = 10, and the phase biases φ_ij define the gait.
- **Foot mapping:**
  - Horizontal: x = x_off − d_step(r − 1)cos θ.
  - Vertical in swing (sin θ > 0): z = −h + g_c sin θ.
  - Vertical in stance: z = −h + g_p sin θ.
  - Training ranges: h ∈ [0.18, 0.35] m, g_c ∈ [0.02, 0.12] m, g_p ∈ [0, 0.015] m.
- **Action:** [μ ∈ [1, 2], ω ∈ [0, 8] Hz] per leg at 100 Hz.
- **Reward:** f(x) = exp(−‖x‖²/0.25). Weights: vx tracking 3·dt; −‖v_yz‖² at 2·dt; −‖ω‖² at 0.1·dt; power −|τ·q̇| at 0.001·dt.
- **AllGaits on Go1:** walk has the lowest cost of transport (COT) from **0.3 to 0.9 m/s**, and pace from 0.9 to 3.0 m/s (amble is second). Trot is never the lowest-COT gait, but it has the lowest body angular velocity. The lowest COT always came with g_c = 0.02 m, the smallest clearance. Gaits switch by resampling the coupling matrix every 3 s.
- **DeepTransition:** a deep RL "supraspinal" policy modulates the CPG. A walk-trot transition emerges on flat ground (better viability and energy), and trot-pronk on gaps. Hardware: A1.

**Further related work**
- Symmetry-guided gait reward (temporal, time-reversal and morphological symmetry instead of hand-tuned gait terms) — [arXiv 2510.10455](https://arxiv.org/html/2510.10455v1).
- Decentralised phase oscillators for emergent gaits — [ar5iv 2402.08662](https://ar5iv.labs.arxiv.org/html/2402.08662).

### Inferences
- **Why "burst then pause" happens.** The exp(−err²/σ) velocity reward averaged over time gives partial credit for intermittent motion. With no clock and with stand_still or energy penalties active, the policy can lunge and then rest. The cheapest fix is to add a phase clock to the observations plus a contact-schedule reward: the WTW swing-force and stance-velocity terms, or the Siekmann E[I]-weighted terms. The schedule demands a foot lift at a fixed frequency, so pausing is penalised every cycle.
- **Recommended for slow walking.** Command or schedule the frequency from speed using the Froude table: f ≈ 1.2 Hz at 0.3 m/s, about 1.5 Hz at 0.5 m/s, about 2.0 Hz at 1 m/s. Do not train at a fixed 2–3 Hz. Use walk offsets (θ ≈ quarter-phase, e.g. LF 0, RH 0.25, RF 0.5, LH 0.75) with duty factor about 0.65 below about 0.9 m/s. Switch to trot (θ = 0.5 diagonal) with duty factor about 0.45–0.5 above about 1.0 m/s.
- **Duty factor needs extending.** WTW's contact function hard-codes a duty factor of 0.5. A walk needs the stance window widened, for example C = Φ(t)(1 − Φ(t − DF)).
- **Variance penalty.** A penalty on the variance of base forward speed over a cycle (e.g. a 1 s window) further discourages bursts. This is my suggestion, not taken from a paper.
- **Energy reward as regulariser.** The Fu-style energy reward (−τᵀq̇ with weight about 0.04 relative to the velocity term) is a good regulariser that pushes toward biologically efficient gaits. Used alone, it needs rough terrain and per-speed experts.

### Gaps
- No paper found directly benchmarks "burst-pause" frequency across methods. The recommendation above is inferred from the method structure.
- σ values for the WTW tracking and contact kernels were not in the paper text; check the code.

---

## Q3. Encouraging longer strides and higher knee lift instead of fast shuffling; air-time thresholds by speed

### Takeaway
Shuffling comes from high step frequency plus low clearance. Fix it by commanding or penalising frequency (clock), explicitly tracking swing height (WTW, −0.6 on (h_foot − h_cmd)²), and adding a Raibert foot-placement target. Also make the legged_gym `feet_air_time` threshold speed-dependent: its fixed 0.5 s is about twice the biological swing time of about 0.25–0.3 s.

### Cited Findings
- **legged_gym `feet_air_time`:** rew = Σ(air_time − 0.5)·first_contact, multiplied by (‖cmd_xy‖ > 0.1). That is a fixed 0.5 s threshold, rewarded only at touchdown, with no reward at zero command — [legged_gym source](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py).
- **legged_gym `stand_still`:** Σ|q − q_default|·(‖cmd_xy‖ < 0.1). Tracking is exp(−‖cmd_xy − v_xy‖²/tracking_sigma) — [same source](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py).
- An Isaac Lab user reported that adding feet_air_time stopped a Go2 policy from stepping at all, even after lowering the threshold or raising the weight. Weights do not transfer between codebases — [IsaacLab discussion #1977](https://github.qingwei-s.workers.dev/isaac-sim/IsaacLab/discussions/1977).
- A humanoid robust-walking design rewards single-foot contact only for non-standing commands, with a 0.2 s grace overlap — [robust-walking ICRA 2024 workshop](https://icra-2024-humanoid.github.io/docs/assets/papers/robust-walking.pdf).
- **WTW:**
  - Swing-height tracking Σ(h_foot − h_cmd)²·C_cmd at weight −0.6 (the largest auxiliary weight), with h_cmd ∈ [0.03, 0.25] m.
  - Raibert foot-placement tracking at −0.2.
  - Frequency is commanded in [1.5, 4] Hz.
  - Source: [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238).
- **CPG-RL / AllGaits:** stride length d_step and clearance g_c are explicit geometric parameters. A larger g_c costs energy, and the minimum COT occurred at g_c = 0.02 m — [AllGaits](https://arxiv.org/html/2411.04787v1).
- In dogs, stride length increases with speed and cycle duration decreases. Swing duration stays roughly constant except at top speed — [Maes 2008 abstract](https://hal.archives-ouvertes.fr/hal-00263951).
- In the trot, stride frequency increases roughly linearly with speed — [Heglund & Taylor 1988](https://cob.silverchair.com/jeb/article-pdf/2638526/jexbio_138_1_301.pdf).
- Without gait-dependent rewards, RL produces "unnatural and jerky" gaits. A Go1 paper proposes gait-dependent rewards — [arXiv 2308.03014](https://arxiv.org/pdf/2308.03014.pdf).

### Inferences (concrete proposals)
- **Speed-dependent air-time target.** Replace the 0.5 constant with T_air*(v) ≈ (1 − DF(v))/f(v). From the Froude table this is about 0.25 s at 0.3–0.8 m/s and about 0.28 s at 1 m/s. Use a clipped, symmetric form: r = Σ_first_contact clip(T_air − T*(v), −0.1, 0.1), or exp(−(T_air − T*)²/0.01). This avoids the unbounded reward for very long air times. Gate it with ‖cmd_xy‖ + 0.3·|ω_z| > 0.1, so yaw-only commands count too.
- **Stride frequency target:** f*(v) = v/λ(v) with λ = 2.3·h·(v²/(g·h))^0.3 and h = 0.31. Either feed it to a WTW-style clock, or penalise (f_measured − f*)². Without a clock, f_measured can be counted from first-contact events in a sliding window.
- **Stride length reward:** at touchdown, reward the foot's forward displacement since lift-off, normalised to the target λ(v): exp(−(Δx_foot − λ(v))²/σ²) with σ ≈ 0.05–0.08 m.
- **Knee lift:** use WTW swing-height tracking (weight about −0.6 in WTW scaling) with h_cmd scaled to speed, e.g. 0.06 m at ≤ 0.5 m/s and 0.08–0.10 m at 1 m/s, weighted by (1 − C_cmd) or by the swing phase.
- **Energy versus clearance.** The AllGaits COT result (minimum at 2 cm) warns that energy penalties alone push toward low shuffling clearance. A clearance floor is needed for real-world robustness.
- **Raibert heuristic:** p_foot,cmd = p_hip + (T_stance/2)·v + k·(v − v_cmd), with k ≈ 0.03–0.05. This is the classic Raibert form; WTW cites Raibert 1986 but does not print the formula. It anchors stride length to speed and stance duration, which discourages short, fast steps.

### Gaps
- No quantitative study comparing air-time thresholds against gait naturalness on Go2 was found.
- The default legged_gym Go2 weight for feet_air_time was not extracted. The config file was not fetched; common values are about 1.0, but this is unverified.

---

## Q4. Turning in place on slopes: how the gait should change for yaw-only commands

### Takeaway
Little literature addresses this directly. The main practical issue is reward gating: in legged_gym, a yaw-only command has ‖cmd_xy‖ < 0.1, so the robot gets the `stand_still` penalty and no air-time reward. That rewards pivoting by foot slip or hip twisting rather than stepping. Gate stepping on |ω_z| too, and keep a trot-like diagonal clock at a low frequency during turning.

### Cited Findings
- The legged_gym gates are `stand_still` × (‖cmd_xy‖ < 0.1) and `feet_air_time` × (‖cmd_xy‖ > 0.1). Both ignore yaw commands — [legged_gym source](https://raw.githubusercontent.com/leggedrobotics/legged_gym/master/legged_gym/envs/base/legged_robot.py).
- WTW trains ωz up to ±5 rad/s with a curriculum (bin size 0.5) while the gait clock stays active, so turning uses the commanded gait — [ar5iv 2212.03238](https://ar5iv.labs.arxiv.org/html/2212.03238).
- A low-cost quadruped paper found that a baseline trained without heading resampling walked forward but failed whenever turning was needed. Resampling the heading at reset (current yaw + random offset) fixed it — [ar5iv 2503.11059](https://ar5iv.labs.arxiv.org/html/2503.11059).
- A humanoid paper reports that feeding the next two footstep targets suffices for omnidirectional walking, turning in place and standing — [search result, arXiv 2207.12644](https://arxiv.org/pdf/2207.12644.pdf) (not fetched; attribution from the search summary).
- The Fu et al. reward penalises ω_yaw² for forward-only experts. This shows energy-emergent gaits were not studied for turning — [ar5iv 2111.01674](https://ar5iv.labs.arxiv.org/html/2111.01674).
- DeepTransition and AllGaits found that trot gives the lowest mean body angular velocity, i.e. the most stable base among the gaits tested — [AllGaits](https://arxiv.org/html/2411.04787v1).

### Inferences (proposals)
- **Gating.** Define a "moving" mask as ‖cmd_xy‖ > 0.1 OR |ω_z,cmd| > 0.2 rad/s. Apply the air-time, clock and swing-height rewards under that mask. Apply `stand_still` only when both are near zero. This is likely the single most important change for clean in-place turning.
- **Gait for yaw-only commands.** Use a diagonal trot clock (θ = 0.5), which is the most stable for body angular velocity per AllGaits, at a low frequency of about 1.5–2 Hz with duty factor about 0.5–0.6. Each foot then steps tangentially by about r_hip·ω_z·T_stance, where r_hip = √(0.1934² + 0.14²) ≈ 0.24 m including the thigh offset. At ω_z = 1 rad/s and T_stance = 0.3 s, that is about 7 cm per step.
- **Raibert-style placement for turning:** p_foot,cmd = p_hip + (T_stance/2)·(ω_z × r_hip). This extends the WTW Raibert term to rotation.
- **On slopes:**
  - Keep the swing height command ≥ 0.06–0.08 m, because the uphill feet need clearance.
  - Raise the duty factor to about 0.6 and lower the frequency, giving more support time.
  - Penalise foot slip (WTW −8e-4·‖v_foot,xy‖² during contact) more strongly. Slipping is the failure mode when pivoting on an incline.
  - Train with yaw-only commands sampled on slope terrain, using a curriculum over slope angle.
  - Optionally add an orientation reward relative to the gravity-projected terrain normal rather than world-flat.

### Gaps
- No primary source was found that specifically studies quadruped gait changes for turning in place on slopes. The recommendations above are engineering inferences.
- No biology data was retrieved on how dogs turn in place (pivot-trot vs walk).

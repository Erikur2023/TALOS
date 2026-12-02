"""Laboratoire de recompenses (nuit du 01/12) : pistes activables par la variable LAB="piste1,piste2,...".
Chaque piste est un petit changement isole, pour mesurer son effet seul (balayage rl/lab_night.sh).
Base commune : rl/trot_reward.py v3 (garde au sol relative au terrain, allure reguliere) + Playground Go1 Joystick.

Pistes (inspirees de reports/Recompenses locomotion Go2.md ; certaines volontairement « absurdes ») :
  trunkterm  fin d'episode si tronc < 0,12 m au-dessus du terrain ou inclinaison > 60 deg (mjlab : 70 deg)
  kneeclear  cout si genoux < 0,05 m ou tronc < 0,18 m au-dessus du terrain (contacts corps-sol que les
             collisions « pieds seuls » de Playground ne voient pas) ; echelle LAB_KNEE (-2)
  yawcmd     consignes : 20 % rotation pure (0,3-1,0 rad/s), 10 % arret, sinon tirage Playground
  slopes     tuiles de mission a pente x LAB_SLOPE (2,0)
  gait4      transition marche->trot placee par le nombre de Froude : trot a partir de ~1 m/s (au lieu de 0,6)
  airth      temps de vol : cible 0,25 s (Playground 0,1 s), recompense bornee, active aussi en rotation pure
  floorclear garde au sol en PLANCHER : cout seulement si le pied en mouvement est sous 0,08 m (pas au-dessus)
  angtrack   suivi de rotation 0,8 -> 1,5
  sigma      noyau de suivi plus etroit (0,25 -> 0,1) : un robot immobile ne touche plus 85 % de la recompense
  alive      bonus de survie LAB_ALIVE (2,0) par pas : la recompense est bornee a >= 0, donc la penalite de chute
             Playground (-1) ne compte presque pas ; seul ce qu'on perd en tombant dissuade
  energy     energie x10 (absurde ? Fu 2021 : les allures emergent de l'energie)
  noorient   orientation 0 (absurde : on laisse le robot s'incliner comme il veut)
  slip       glissement des pieds -0,1 -> -0,5
  calm       roulis/tangage -0,05 -> -0,3 et vitesse verticale -0,5 -> -2
  smooth     variation d'action -0,01 -> -0,1 (mjlab)
  lowpose    pose 0,2 -> 0 et stand_still 0 (absurde : aucune posture imposee)
  trees      LAB_TREES (80) troncs d'arbre graves dans le heightfield (piliers de 1,5 m, rayon 0,12-0,30 m), hors
             d'un disque de 1,2 m autour du depart : solides pour les pieds, visibles dans le scan de hauteurs,
             detectes par kneeclear / trunkterm (le genou ou le tronc « dans » un pilier = sous sa surface)
"""
import os
import jax
import jax.numpy as jp

PISTES = [p for p in os.environ.get("LAB", "").split(",") if p]


def has(p):
    return p in PISTES


def set_cfg(cfg):
    """Avant registry.load (config verrouillee ensuite)."""
    sc = cfg.reward_config.scales
    if has("kneeclear"):
        sc["kneeclear"] = float(os.environ.get("LAB_KNEE", "-2.0"))
    if has("alive"):
        sc["alive"] = float(os.environ.get("LAB_ALIVE", "2.0"))
    if has("angtrack"):
        sc["tracking_ang_vel"] = 1.5
    if has("sigma"):
        cfg.reward_config.tracking_sigma = 0.1
    if has("energy"):
        sc["energy"] = sc["energy"] * 10
    if has("noorient"):
        sc["orientation"] = 0.0
    if has("slip"):
        sc["feet_slip"] = -0.5
    if has("calm"):
        sc["ang_vel_xy"] = -0.3
        sc["lin_vel_z"] = -2.0
    if has("smooth"):
        sc["action_rate"] = -0.1
    if has("lowpose"):
        sc["pose"] = 0.0
        sc["stand_still"] = 0.0
    if has("airth") and sc.get("feet_air_time", 0) < 0.3:
        sc["feet_air_time"] = 0.5


def terrain_kwargs():
    return {"slope_gain": float(os.environ.get("LAB_SLOPE", "2.0"))} if has("slopes") else {}


def terrain_post(h):
    """h (N, N) metres sur 20 x 20 m (rl/terrain.py) -> h avec les pistes de terrain appliquees."""
    if not has("trees"):
        return h
    import numpy as np
    n, size = h.shape[0], 20.0
    rng = np.random.default_rng(int(os.environ.get("LAB_TREE_SEED", "7")))
    c = (np.arange(n) + 0.5) / n * size - size / 2
    X, Y = np.meshgrid(c, c)
    h = h.copy()
    k = 0
    while k < int(os.environ.get("LAB_TREES", "80")):
        x, y = rng.uniform(-9.3, 9.3, 2)
        if np.hypot(x, y) < 1.2:
            continue
        r = rng.uniform(0.12, 0.30)
        msk = (X - x) ** 2 + (Y - y) ** 2 < r * r
        h[msk] = np.maximum(h[msk], h[msk].max() + 1.5)
        k += 1
    return h


def apply(env):
    """Apres terrain.apply et apply_trot_reward (le heightfield est celui d'entrainement)."""
    if not PISTES:
        return env
    from heightscan import make_height_fn
    height = make_height_fn(env._mj_model)
    m = env._mj_model
    calf = jp.array([i for i in range(m.nbody) if "calf" in m.body(i).name])
    torso = env._torso_body_id

    def clearances(data):
        t = data.xpos[torso]
        k = data.xpos[calf]
        return t[2] - height(t[0], t[1]), k[:, 2] - height(k[:, 0], k[:, 1])

    if has("trunkterm"):
        term0 = env._get_termination

        def _get_termination(data):
            tc, _ = clearances(data)
            return term0(data) | (tc < 0.12) | (env.get_upvector(data)[-1] < 0.5)
        env._get_termination = _get_termination

    if has("yawcmd"):
        samp0 = env.sample_command

        def sample_command(rng, x_k):
            r1, r2, r3 = jax.random.split(rng, 3)
            base = samp0(r1, x_k)
            u = jax.random.uniform(r2)
            w = jax.random.uniform(r3, minval=0.3, maxval=1.0) * jp.where(jax.random.uniform(r3) > 0.5, 1.0, -1.0)
            turn = jp.array([0.0, 0.0, 1.0]) * w
            return jp.where(u < 0.2, turn, jp.where(u < 0.3, jp.zeros(3), base))
        env.sample_command = sample_command

    orig = env._get_reward

    def _get_reward(data, action, info, metrics, done, first_contact, contact):
        r = dict(orig(data, action, info, metrics, done, first_contact, contact))
        cmd = info["command"]
        moving = (jp.linalg.norm(cmd[:2]) > 0.1) | (jp.abs(cmd[2]) > 0.2)
        if has("kneeclear"):
            tc, kc = clearances(data)
            r["kneeclear"] = jp.sum(jax.nn.relu(0.05 - kc)) + jax.nn.relu(0.18 - tc)
        if has("alive"):
            r["alive"] = 1.0 - done.astype(jp.float32)
        if has("airth"):
            air = info["feet_air_time"]
            r["feet_air_time"] = jp.sum(jp.clip(air - 0.25, -0.2, 0.15) * first_contact) * moving
        if has("floorclear"):
            fp = data.site_xpos[env._feet_site_id]
            clear = fp[:, 2] - height(fp[:, 0], fp[:, 1])
            fv = data.sensordata[env._foot_linvel_sensor_adr][..., :2]
            r["feet_clearance"] = jp.sum(jax.nn.relu(0.08 - clear) * jp.sqrt(jp.linalg.norm(fv, axis=-1)))
        if has("gait4"):
            from trot_reward import gait_reward
            r["trot"] = gait_reward(contact, cmd, v_lo=0.5, v_hi=1.0)
        return r
    env._get_reward = _get_reward
    return env

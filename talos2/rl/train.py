"""Entrainement PPO massivement parallele (GPU, MuJoCo MJX + Brax) d'une politique de marche.
  bash rl/run.sh train.py --env Go1JoystickRoughTerrain --run go1_ua --steps 100e6 --terrain ua --payload 3
Sorties : results/rl/<run>/{progress.json, config.json, params.pkl, policy.npz, terrain.png}
Base : MuJoCo Playground 0.0.5 (Google DeepMind, Apache-2.0) — environnements, recompenses, randomisation de domaine,
hyperparametres PPO publies ; ajouts TALOS : terrain 'front ukrainien', charge portee, export numpy."""
import argparse, functools, json, os, pickle, time
import numpy as np
import jax
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
import terrain as T

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "rl")
PAYLOAD_BODY = {"G1": "torso_link", "Go1": "trunk", "T1": "Trunk", "Berkeley": "torso"}


# Mise en forme de la recompense (TALOS) : avec les poids par defaut, nos entrainements convergent vers l'optimum
# local 'rester debout' (suivi de vitesse ~0). On renforce le suivi de vitesse et on allege les penalites de pieds.
SHAPING = {"tracking_lin_vel": 2.0, "tracking_ang_vel": 0.8, "feet_clearance": -0.5, "pose": 0.2, "stand_still": -0.5}


def make_env(name, terrain, payload, seed, cfg=None, shaping=True, episode_s=None, orientation=None, push=None, slope=False, heightscan=False, trot=False):
    cfg = cfg or registry.get_default_config(name)
    if episode_s:                                  # episodes longs : les chutes en mission arrivent apres 60-90 s
        cfg.episode_length = int(episode_s / float(cfg.ctrl_dt))
    if shaping:
        for k, v in SHAPING.items():
            if k in cfg.reward_config.scales:
                cfg.reward_config.scales[k] = v
    if orientation is not None and "orientation" in cfg.reward_config.scales:
        cfg.reward_config.scales["orientation"] = orientation   # defaut Go1 -5 : repere monde, penalise la pente
    if push and "pert_config" in cfg:                          # poussees aleatoires (desactivees par defaut)
        cfg.pert_config.enable = True
        cfg.pert_config.velocity_kick = [0.0, float(push)]
    if trot:                                       # trot diagonal (rl/trot_reward.py)
        cfg.reward_config.scales["trot"] = float(os.environ.get("TROT_SCALE", "0.8"))
        cfg.reward_config.scales["feet_air_time"] = float(os.environ.get("TROT_AIR", "0.6"))
        from trot_reward import set_scales
        set_scales(cfg.reward_config.scales)
    import reward_lab
    reward_lab.set_cfg(cfg)
    env = registry.load(name, config=cfg)
    if terrain == "ua":
        T.apply(env, T.make(seed))
    elif terrain == "mission":                     # tuiles du relief de mission (rl/mission_tiles.py)
        import mission_tiles as MT
        T.apply(env, reward_lab.terrain_post(MT.make_from_missions(seed, **reward_lab.terrain_kwargs())))
    elif terrain == "ua_doux":                     # etape intermediaire du curriculum
        T.apply(env, T.make(seed, hills=0.2, craters=4, debris=60, depth=(0.05, 0.15), block=(0.02, 0.06)))
    if payload:
        body = [v for k, v in PAYLOAD_BODY.items() if name.startswith(k)][0]
        T.add_payload(env, body, payload)
    if slope:                                       # cout d'orientation relatif a la normale du sol (rl/slope_reward.py)
        from slope_reward import apply_slope_relative_rewards
        apply_slope_relative_rewards(env)
    if trot:
        from trot_reward import apply_trot_reward
        apply_trot_reward(env)
    reward_lab.apply(env)                           # pistes du laboratoire de recompenses (LAB=...)
    if heightscan:                                  # scan de hauteurs egocentrique (rl/heightscan.py), obs +45
        from heightscan import apply_heightscan
        apply_heightscan(env)
    return nan_guard(env)


def nan_guard(env):
    """G1 + randomisation de domaine Playground : ~1 robot sur 128 diverge (NaN) en quelques centaines de pas, ce qui
    empoisonne tout le lot PPO. On termine l'episode du robot concerne (recompense 0, obs nettoyees) ; l'auto-reset
    de Brax le reinitialise."""
    import jax.numpy as jp
    step0 = env.step

    def step(state, action):
        s = step0(state, action)
        bad = jp.isnan(s.data.qpos).any() | jp.isnan(s.data.qvel).any() | jp.isnan(s.reward)
        obs = jax.tree_util.tree_map(lambda o: jp.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0), s.obs)
        data = s.data.replace(qpos=jp.where(bad, state.data.qpos, s.data.qpos),
                              qvel=jp.where(bad, jp.zeros_like(s.data.qvel), s.data.qvel))
        metrics = {k: jp.nan_to_num(v) for k, v in s.metrics.items()}
        return s.replace(obs=obs, data=data, metrics=metrics, reward=jp.where(bad, 0.0, s.reward),
                         done=jp.where(bad, 1.0, s.done))
    env.step = step
    return env


def export_policy(params, path):
    """Politique deterministe en numpy : normalisation -> MLP (swish) -> tanh(moyenne)."""
    norm, pol = params[0], params[1]
    mean = norm.mean["state"] if isinstance(norm.mean, dict) else norm.mean
    std = norm.std["state"] if isinstance(norm.std, dict) else norm.std
    layers = pol["params"]
    names = sorted(layers.keys(), key=lambda s: int(s.split("_")[-1]))
    arrs = {"obs_mean": np.asarray(mean), "obs_std": np.asarray(std)}
    for i, n in enumerate(names):
        arrs["W%d" % i] = np.asarray(layers[n]["kernel"]); arrs["b%d" % i] = np.asarray(layers[n]["bias"])
    np.savez(path, **arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="Go1JoystickRoughTerrain")
    ap.add_argument("--run", default=None)
    ap.add_argument("--steps", type=float, default=100e6)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--terrain", default="ua", choices=["ua", "ua_doux", "default", "mission"])
    ap.add_argument("--restore", default=None, help="run precedent dont on reprend les parametres (curriculum)")
    ap.add_argument("--payload", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evals", type=int, default=12)
    ap.add_argument("--episode-s", type=float, default=None, help="duree d'episode en secondes (defaut Playground : 20 s)")
    ap.add_argument("--orientation", type=float, default=None, help="echelle du cout d'orientation (defaut Playground -5)")
    ap.add_argument("--push", type=float, default=None, help="vitesse max des poussees aleatoires m/s (0 = desactive)")
    ap.add_argument("--slope-reward", action="store_true", help="orientation/lin_vel_z/ang_vel_xy relatifs a la pente locale")
    ap.add_argument("--heightscan", action="store_true", help="observation : scan de hauteurs 9x5 (oracle + bruit) ; entrainement depuis zero")
    ap.add_argument("--no-shaping", action="store_true")
    ap.add_argument("--trot", action="store_true", help="recompense de trot diagonal (rl/trot_reward.py)")
    ap.add_argument("--robot", default=None, choices=[None, "go2"], help="go2 : modele Unitree Go2 dans l'env Go1 (rl/go2_model.py)")
    a = ap.parse_args()
    run = a.run or "%s_%s" % (a.env, a.terrain)
    out = os.path.join(OUT, run)
    os.makedirs(out, exist_ok=True)
    if a.robot == "go2":
        import go2_model
        go2_model.use_go2()
    env = make_env(a.env, a.terrain, a.payload, a.seed, shaping=not a.no_shaping, episode_s=a.episode_s, orientation=a.orientation, push=a.push, slope=a.slope_reward, heightscan=a.heightscan, trot=a.trot)
    eval_env = make_env(a.env, a.terrain, a.payload, a.seed, shaping=not a.no_shaping, episode_s=a.episode_s, orientation=a.orientation, push=a.push, slope=a.slope_reward, heightscan=a.heightscan, trot=a.trot)
    if a.terrain == "ua":
        T.preview(T.make(a.seed), os.path.join(out, "terrain.png"), "(%s)" % a.env)
    if a.terrain == "ua_doux":
        T.preview(T.make(a.seed, hills=0.2, craters=4, debris=60, depth=(0.05, 0.15), block=(0.02, 0.06)), os.path.join(out, "terrain.png"), "doux (%s)" % a.env)
    pp = locomotion_params.brax_ppo_config(a.env)
    tp = dict(pp)
    nf = ppo_networks.make_ppo_networks
    if "network_factory" in pp:
        del tp["network_factory"]
        nf = functools.partial(ppo_networks.make_ppo_networks, **pp.network_factory)
    tp.update(num_timesteps=int(a.steps), num_envs=a.num_envs, num_evals=a.evals, seed=a.seed)
    if a.episode_s:
        tp.update(episode_length=int(a.episode_s / 0.02))   # ctrl_dt Go1 et G1 = 0.02 s
    cfg = {"env": a.env, "terrain": a.terrain, "payload_kg": a.payload, "gpu": str(jax.devices()[0]),
           "reward_shaping": None if a.no_shaping else SHAPING,
           **{k: (list(v) if isinstance(v, tuple) else v) for k, v in tp.items() if isinstance(v, (int, float, str, bool, tuple))},
           "policy_layers": list(pp.network_factory.policy_hidden_layer_sizes) if "network_factory" in pp else None}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    prog, t0 = [], time.time()

    def progress(step, metrics):
        row = {"step": int(step), "wall_s": round(time.time() - t0, 1),
               "reward": float(metrics.get("eval/episode_reward", np.nan)),
               "reward_std": float(metrics.get("eval/episode_reward_std", 0.0))}
        for k, v in metrics.items():
            if k.startswith("eval/episode_reward/") and any(s in k for s in ("tracking_lin_vel", "tracking_ang_vel", "orientation", "termination", "feet_slip")):
                row[k.split("/")[-1]] = float(v)
            if k == "eval/avg_episode_length":
                row["episode_length"] = float(v)
        if len(prog) and step > prog[-1]["step"]:
            row["sps"] = round((step - prog[-1]["step"]) / max(1e-6, row["wall_s"] - prog[-1]["wall_s"]))
        prog.append(row)
        json.dump(prog, open(os.path.join(out, "progress.json"), "w"), indent=1)
        print("[%s] %5.1fM pas  R=%.2f  %s  %.0f s" % (run, step / 1e6, row["reward"], ("%d pas/s" % row["sps"]) if "sps" in row else "", row["wall_s"]), flush=True)

    if a.restore:
        rp = a.restore if a.restore.endswith(".pkl") else os.path.join(OUT, a.restore, "params.pkl")
        tp["restore_params"] = pickle.load(open(rp, "rb"))
        cfg["restore"] = a.restore; json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    def checkpoint(step, make_policy, params):     # reprise possible apres une coupure (veille du PC, etc.)
        p = jax.device_get(params)
        pickle.dump(p, open(os.path.join(out, "checkpoint.pkl.tmp"), "wb"))
        os.replace(os.path.join(out, "checkpoint.pkl.tmp"), os.path.join(out, "checkpoint.pkl"))
        json.dump({"step": int(step)}, open(os.path.join(out, "checkpoint.json"), "w"))

    train_fn = functools.partial(ppo.train, **tp, network_factory=nf, progress_fn=progress, policy_params_fn=checkpoint,
                                 randomization_fn=registry.get_domain_randomizer(a.env))
    make_inf, params, _ = train_fn(environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training)
    pickle.dump(jax.device_get(params), open(os.path.join(out, "params.pkl"), "wb"))
    export_policy(jax.device_get(params), os.path.join(out, "policy.npz"))
    cfg["train_wall_s"] = round(time.time() - t0); json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    print("termine :", out)


if __name__ == "__main__":
    main()

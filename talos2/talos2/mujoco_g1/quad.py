"""Quadrupede Unitree Go1 sous MuJoCo (CPU), pilote par une politique de marche ENTRAINEE PAR NOUS (rl/train.py,
PPO GPU sur terrain 'front ukrainien', charge 3 kg) et par le meme Navigator que le G1.

Modele : Menagerie / MuJoCo Playground (scene 'feetonly' : seuls les pieds entrent en collision — limite connue,
le corps traverse les troncs ; les contacts pieds-obstacles restent comptes).
Observation (identique a l'entrainement, Playground Go1Joystick) : vitesse locale (3), gyro (3), gravite (3),
angles - pose de repos (12), vitesses articulaires (12), derniere action (12), consigne vx vy wz (3) = 48.
Action : position cible = pose de repos + 0,5 x tanh(sortie du reseau), PD Kp 35 / Kd 0,5, 50 Hz, physique 250 Hz."""
import json, os, re
import numpy as np
import mujoco
from ..params import Params
from ..world import World
from ..prior_map import PriorMap
from ..planner import Planner
from ..sensors import ImuOdometry
from . import scene as S
from .run import Lidar2D, scale_relief, yaw_of, G1Mission

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.join(HERE, "..", "..", "rl")
MODELS = os.path.join(RL, "models")
RESULTS_RL = os.path.join(HERE, "..", "..", "results", "rl")
CTRL_DT, PHYS_DT = 0.02, 0.004
ACTION_SCALE, KP, KD = 0.5, 35.0, 0.5
LIDAR_HEIGHT_Q = 0.15      # ASSUMPTION m au-dessus du tronc (LiDAR monte sur le dos)


def load_assets(robot="go1"):
    d = os.path.join(MODELS, robot, "assets")
    assets = {}
    for f in os.listdir(d):
        b = open(os.path.join(d, f), "rb").read()
        if f.endswith(".xml"):                               # chemins Menagerie -> fichiers a plat (VFS)
            b = re.sub(rb'meshdir="[^"]*"', b'meshdir=""', b)
            b = re.sub(rb'texturedir="[^"]*"', b'texturedir=""', b)
            b = re.sub(rb'file="[^"]*/([^"/]+)"', lambda mm: b'file="' + mm.group(1) + b'"', b)
        assets[f] = b
    return assets, open(os.path.join(MODELS, robot, "scene.xml")).read()


class NpPolicy:
    """MLP exporte (rl/train.py:export_policy) : normalisation -> couches denses (swish) -> tanh(moyenne)."""
    def __init__(self, path):
        z = np.load(path)
        self.mean, self.std = z["obs_mean"], z["obs_std"]
        k = 0
        self.W = []
        while "W%d" % k in z:
            self.W.append((z["W%d" % k], z["b%d" % k])); k += 1

    def __call__(self, obs):
        x = (obs - self.mean) / np.maximum(self.std, 1e-6)
        for i, (W, b) in enumerate(self.W):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = x / (1 + np.exp(-x))                       # swish
        na = x.shape[-1] // 2
        return np.tanh(x[..., :na])


def robot_spec(payload_kg=3.0, model="go1"):
    """model = "go1" (Playground) ou "go2" (parametres Menagerie Go2 au format Go1, rl/go2_model.py)."""
    assets, xml = load_assets(model)
    flat = os.path.join(MODELS, model, "flat")                 # fichiers a plat sur disque (chemins Menagerie reecrits)
    os.makedirs(flat, exist_ok=True)
    if not os.path.exists(os.path.join(flat, "scene.xml")):     # une seule fois (processus paralleles : ecriture atomique)
        for k, v in assets.items():
            tmp = os.path.join(flat, k + ".%d.tmp" % os.getpid())
            open(tmp, "wb").write(v); os.replace(tmp, os.path.join(flat, k))
        tmp = os.path.join(flat, "scene.xml.%d.tmp" % os.getpid())
        open(tmp, "w").write(xml); os.replace(tmp, os.path.join(flat, "scene.xml"))
    spec = mujoco.MjSpec.from_file(os.path.join(flat, "scene.xml"))
    for g in list(spec.geoms):
        if g.name == "floor":
            spec.delete(g)
    for g in spec.geoms:                                    # groupes du robot hors des groupes sol (2) / obstacles (3)
        if g.group in (2, 3):
            g.group = 1 if g.group == 2 else 5
    trunk = spec.body("trunk")
    trunk.mass = trunk.mass + payload_kg
    spec.option.timestep = PHYS_DT
    # Le XML Playground fixe iterations=1 / ls_iterations=5 (reglage MJX pour la vitesse GPU). Sous MuJoCo CPU sur un
    # heightfield, les pieds traversent alors le sol au bout de quelques minutes : on remonte la precision du solveur.
    spec.option.iterations = 30
    spec.option.ls_iterations = 30
    return spec


HS_XS = np.arange(-0.4, 1.21, 0.2)          # grille du scan de hauteurs : DOIT rester identique a rl/heightscan.py
HS_YS = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])
HS_CLIP, HS_NOISE = 0.4, 0.02


def make_lidar_height_scan(m, mount=LIDAR_HEIGHT_Q, body_name="trunk"):
    """Scan de hauteurs mesure par LiDAR : un rayon depuis le capteur (sur le dos, +mount au-dessus du tronc) vers
    chaque point de la grille, vise au niveau suppose du sol ; on garde l'altitude du point touche (sol OU obstacle,
    avec les occultations). Approxime un LiDAR 3D dense type MID-360 accumule ~0,1 s (ASSUMPTION), sans erreur de pose.
    Sol sous le robot : rayon vertical. Groupes vus : sol (2) et obstacles (3), pas le robot."""
    gg = np.zeros(6, np.uint8); gg[S.G_GROUND] = 1
    if os.environ.get("TALOS_HS_OBST", "1") == "1":      # 0 : obstacles retires du scan (segmentes, laisses au planificateur)
        gg[S.G_OBST] = 1
    body = m.body(body_name).id

    def scan(d, px, py):
        o = d.xpos[body] + np.array([0.0, 0.0, mount])
        n = len(px) + 1
        z_ground = o[2] - 0.55                                  # niveau du sol suppose (tronc ~0,3 m + capteur)
        tgt = np.c_[np.r_[o[0], px], np.r_[o[1], py], np.full(n, z_ground)]
        gid = np.zeros(n, np.int32); dist = np.zeros(n)
        for _ in range(3):      # re-visee : le point touche doit tomber sur la cellule (x, y) voulue (nuage en repere monde)
            vec = tgt - o
            vec /= np.linalg.norm(vec, axis=1, keepdims=True)
            mujoco.mj_multiRay(m, d, o, vec.ravel(), gg, 1, -1, gid, dist, None, n, 5.0)
            z = np.where(dist > 0, o[2] + vec[:, 2] * dist, tgt[:, 2] - 0.4)   # pas d'impact : trou / hors portee
            tgt[:, 2] = z
        return float(z[0]), z[1:]
    return scan


class Go1Walker:
    def __init__(self, m, policy_path):
        self.pi = NpPolicy(policy_path)
        # politique avec scan de hauteurs (obs 48 + 45) : height_fn(x, y) -> altitude, fournie par la mission
        self.scan_dim = int(self.pi.mean.shape[0]) - 48
        self.height_fn = None
        self.lidar_scan = None                       # make_lidar_height_scan(m) si TALOS_HS_SOURCE=lidar
        self.scan_rng = np.random.default_rng(0)
        key = m.key("home")
        self.default = key.qpos[7:19].copy()
        self.home_z = float(key.qpos[2])
        self.last_act = np.zeros(12)
        self.cmd = np.zeros(3)
        self.s_gyro = m.sensor("gyro").adr[0]
        self.s_lin = m.sensor("local_linvel").adr[0]
        self.s_up = m.sensor("upvector").adr[0]
        self.imu = m.site("imu").id
        m.dof_damping[6:18] = KD
        m.actuator_gainprm[:, 0] = KP
        m.actuator_biasprm[:, 1] = -KP

    def reset(self, d):
        d.qpos[7:19] = self.default
        d.ctrl[:] = self.default
        self.last_act[:] = 0

    def obs(self, d):
        grav = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0, 0, -1.0])
        o = np.concatenate([d.sensordata[self.s_lin:self.s_lin + 3], d.sensordata[self.s_gyro:self.s_gyro + 3], grav,
                            d.qpos[7:19] - self.default, d.qvel[6:18], self.last_act, self.cmd])
        if self.scan_dim > 0:
            o = np.concatenate([o, self.height_scan(d)])
        return o

    def height_scan(self, d):
        """Scan 9 x 5 dans le repere du tronc (lacet), hauteur relative au sol sous le robot, borne +-0,4 m, bruit 2 cm
        (comme rl/heightscan.py). Source des hauteurs : self.height_fn (carte)."""
        assert self.scan_dim == len(HS_XS) * len(HS_YS) and self.height_fn is not None, "politique a scan : height_fn requis"
        w, x, y, z = d.qpos[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        gx, gy = np.meshgrid(HS_XS, HS_YS, indexing="ij"); gx, gy = gx.ravel(), gy.ravel()
        c, s = np.cos(yaw), np.sin(yaw)
        px, py = d.qpos[0] + c * gx - s * gy, d.qpos[1] + s * gx + c * gy
        if self.lidar_scan is not None:                 # hauteurs mesurees par rayons LiDAR (occultations, troncs vus)
            h0, hh = self.lidar_scan(d, px, py)
            h = np.clip(hh - h0, -HS_CLIP, HS_CLIP)
        else:                                          # carte oracle (terrain vrai)
            h0 = float(self.height_fn(d.qpos[0], d.qpos[1]))
            h = np.clip(np.array([float(self.height_fn(a, b)) for a, b in zip(px, py)]) - h0, -HS_CLIP, HS_CLIP)
        return np.clip(h + (2 * self.scan_rng.random(h.shape) - 1) * HS_NOISE, -HS_CLIP, HS_CLIP)

    def control_step(self, m, d, cmd):
        self.cmd = np.asarray(cmd, float)
        a = self.pi(self.obs(d))
        self.last_act = a
        d.ctrl[:] = self.default + ACTION_SCALE * a
        for _ in range(int(round(CTRL_DT / PHYS_DT))):
            mujoco.mj_step(m, d)

    def upright(self, d):
        return float(d.sensordata[self.s_up + 2])


def default_policy(model="go1"):
    if os.environ.get("TALOS_GO1_POLICY"):
        return os.environ["TALOS_GO1_POLICY"]
    if model == "go2":                       # politique Go2 si entrainee, sinon celle du Go1 (memes obs/actions)
        for run in ("go2_hs",):
            p = os.path.join(RESULTS_RL, run, "policy.npz")
            if os.path.exists(p):
                return p
    # go1_v5hs_c : v5e + scan de hauteurs LiDAR, 32/64 missions neuves contre 20/64 pour v5e (RECHERCHE.md §9d)
    for run in ("go1_v5hs_c", "go1_terrain_ua", "go1_sol_plat"):
        p = os.path.join(RESULTS_RL, run, "policy.npz")
        if os.path.exists(p):
            return p
    raise FileNotFoundError("aucune politique Go1 entrainee (results/rl/go1_*/policy.npz) : lancer rl/train_all.sh")


class QuadMission(G1Mission):
    """Meme interface que G1Mission (pose, advance, proprio, slope_meas, scan2d), robot = Go1."""
    def __init__(self, seed, p, relief_scale=1.0, world=None, prior=None, policy_path=None, payload_kg=3.0, model="go1"):
        self.p = p
        self.w = world or World(seed)
        self.prior = prior or PriorMap(self.w, p, seed)
        scale_relief(self.w, self.prior, relief_scale)
        self.rng = np.random.default_rng(40_000 + seed)
        self.imu = ImuOdometry(p, seed)
        w = self.w
        corridor = Planner(self.prior, p).plan(w.start, w.goal)
        if corridor is None:                              # aucun chemin sous la pente max : ligne droite (decor)
            corridor = np.linspace(w.start, w.goal, 50)
        self.m, self.info = S.build(w, np.vstack([w.start, corridor, w.goal]), robot_spec=robot_spec(payload_kg, model))
        self.d = mujoco.MjData(self.m)
        self.walker = Go1Walker(self.m, policy_path or default_policy(model))
        self.walker.height_fn = lambda x, y: self.w.height_at(x, y)      # carte de hauteurs oracle
        if os.environ.get("TALOS_HS_SOURCE", "lidar") == "lidar":   # le sol physique MuJoCo differe de height_at de 1,5 a 6 cm : le LiDAR est plus fidele
            self.walker.lidar_scan = make_lidar_height_scan(self.m)
        self.yaw0 = float(np.arctan2(*(w.goal - w.start)[::-1]))
        x0, y0 = map(float, w.start)
        ring = [(x0 + 0.35 * np.cos(a), y0 + 0.35 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        z = max(float(w.height_at(x0, y0)), max(float(w.height_at(*q)) for q in ring))
        d = self.d
        d.qpos[:3] = [x0, y0, z + self.walker.home_z + 0.05]
        d.qpos[3:7] = [np.cos(self.yaw0 / 2), 0, 0, np.sin(self.yaw0 / 2)]
        self.walker.reset(d)
        if os.environ.get("TALOS_FULLCOL", "1" if os.environ.get("TALOS_SCENE") in ("real", "sim", "presentation", "showcase") else "0") == "1":
            # collisions de tout le corps (ventre, cuisses, mollets) : le modele Playground « feetonly » ne fait toucher
            # le sol qu'aux pieds, si bien qu'un robot qui penche n'est retenu par rien et que le corps traverse le sol.
            body = [g for g in range(self.m.ngeom) if self.m.geom_group[g] == 5 and self.m.geom_conaffinity[g] == 0]
            self.m.geom_conaffinity[body] = 1
        for n in ("FR", "FL", "RR", "RL"):                   # pieds : touchent aussi les dalles de boue (contype 2)
            self.m.geom_conaffinity[self.m.geom(n).id] |= 2
        mujoco.mj_forward(self.m, d)
        self.lidar = Lidar2D(p.lidar_rays, p.lidar_range)
        self.obst_set = set(self.info["obst_geom"].tolist())
        self.mech_j, self.dist_true = 0.0, 0.0
        self.contacts, self.last_contact_t = 0, -9.0
        for _ in range(25):                                   # 0,5 s de stabilisation
            self.walker.control_step(self.m, d, [0, 0, 0])

    def _sense_init(self):
        from ..terrain_sense import TerrainSense
        m = self.m
        self.sense = TerrainSense(mass_kg=float(m.body_subtreemass[1]))
        self.foot_site = [m.site(n).id for n in ("FR", "FL", "RR", "RL")]
        self.foot_geom = np.array([m.geom(n).id for n in ("FR", "FL", "RR", "RL")])
        self.foot_r = float(m.geom_size[self.foot_geom[0], 0])
        surf = self.info.get("surface")
        self.surface = surf if surf is not None else (lambda x, y: float(self.w.height_at(x, y)))
        self.foot_prev = self.d.site_xpos[self.foot_site].copy()
        self.sense_state = self.sense.state()

    def _sense_step(self, dt, power):
        d = self.d
        fp = d.site_xpos[self.foot_site].copy()
        fv = (fp - self.foot_prev)[:, :2] / dt
        self.foot_prev = fp
        g1, g2 = d.contact.geom1[:d.ncon], d.contact.geom2[:d.ncon]
        stance = np.array([np.any((g1 == g) | (g2 == g)) for g in self.foot_geom])
        depth = np.array([self.surface(p[0], p[1]) - (p[2] - self.foot_r) for p in fp])
        R = d.xmat[1].reshape(3, 3)
        w_loc = R.T @ d.qvel[3:6]
        v_fwd = float((R.T @ d.qvel[:3])[0])
        self.sense_state = self.sense.update(dt, stance, fv, depth, power, v_fwd, w_loc[:2])

    def advance(self, vc, wc, t, dt=0.1):
        m, d = self.m, self.d
        xp, yp, yawp = self.pose
        if not hasattr(self, "sense"):
            self._sense_init()
        for _ in range(int(round(dt / CTRL_DT))):
            self.walker.control_step(m, d, [vc, 0.0, wc])
            tau = d.actuator_force[:12] if self.m.nu else d.qfrc_applied[6:18]   # ext : couples appliques directement
            pw = float(np.sum(np.maximum(0.0, tau * d.qvel[6:6 + len(tau)])))
            self.mech_j += pw * CTRL_DT
            self._sense_step(CTRL_DT, pw)
        x, y, yaw = self.pose
        # chute = tronc incline de plus de ~60 deg (la hauteur au-dessus du relief, echantillonne a 1 m, n'est pas
        # assez precise pour un robot de 30 cm en pente : fausses chutes)
        fell = self.walker.upright(d) < 0.5
        for c in d.contact[:d.ncon]:
            if (c.geom1 in self.obst_set) != (c.geom2 in self.obst_set):
                if t - self.last_contact_t > 1.0:
                    self.contacts += 1
                self.last_contact_t = t
                break
        dyaw = (yaw - yawp + np.pi) % (2 * np.pi) - np.pi
        dx, dy = x - xp, y - yp
        self.dist_true += float(np.hypot(dx, dy))
        ym = yawp + dyaw / 2
        v_fwd = (dx * np.cos(ym) + dy * np.sin(ym)) / dt
        self.v_lat = (-dx * np.sin(ym) + dy * np.cos(ym)) / dt
        return v_fwd, dyaw / dt, fell

    def recover(self, max_s=6.0):
        """Relevage apres chute (politique Go1Getup entrainee par nous, rl/nuit9.sh) : active les collisions du corps
        (le modele de marche ne fait toucher le sol qu'aux pieds), joue le relevage jusqu'a ce que le robot soit debout
        et stable, desactive les collisions du corps, se stabilise 0,5 s. Retourne (reussi, duree_s, (dx, dy, dyaw))."""
        if not hasattr(self, "getup"):
            self.getup = GetupWalker(self.m, default_getup_policy())
            # geoms de collision du robot (groupe 5 apres robot_spec), hors pieds (conaffinity deja 1)
            body = np.array([self.m.geom_group[g] == 5 and self.m.geom_conaffinity[g] == 0 for g in range(self.m.ngeom)])
            self.body_geoms = np.flatnonzero(body)
        m, d = self.m, self.d
        x0, y0, yaw0 = self.pose
        m.geom_conaffinity[self.body_geoms] = 1
        self.getup.reset()
        ok, k, steady = False, 0, 0
        n = int(max_s / CTRL_DT)
        while k < n:
            self.getup.control_step(m, d)
            k += 1
            up = self.walker.upright(d)
            steady = steady + 1 if (up > 0.95 and np.abs(d.qvel[:3]).max() < 0.3) else 0
            if steady >= 25:                                  # 0,5 s debout et immobile
                ok = True
                break
        m.geom_conaffinity[self.body_geoms] = 0
        if ok:
            self.walker.last_act[:] = 0
            for _ in range(25):
                self.walker.control_step(m, d, [0, 0, 0])
            k += 25
            ok = self.walker.upright(d) > 0.8
        x, y, yaw = self.pose
        return ok, k * CTRL_DT, (x - x0, y - y0, (yaw - yaw0 + np.pi) % (2 * np.pi) - np.pi)

    def scan2d(self):
        x, y, yaw = self.pose
        p = self.p
        return self.lidar.scan(self.m, self.d, x, y, float(self.d.qpos[2]) + LIDAR_HEIGHT_Q, yaw,
                               p.lidar_sigma, p.lidar_dropout, self.rng)


def default_getup_policy():
    p = os.environ.get("TALOS_GETUP_POLICY") or os.path.join(RESULTS_RL, "go1_getup", "policy.npz")
    if not os.path.exists(p):
        raise FileNotFoundError("politique de relevage absente : " + p + " (rl/nuit9.sh)")
    return p


class GetupWalker:
    """Politique de relevage Go1Getup (MuJoCo Playground, entrainee par nous). Obs 42 = gyro (3), gravite (3),
    angles - pose de repos (12), vitesses (12), derniere action (12). Action : cible = angles ACTUELS + 0,5 x tanh(sortie),
    meme PD Kp 35 / Kd 0,5 que la marche."""
    def __init__(self, m, policy_path):
        self.pi = NpPolicy(policy_path)
        self.default = m.key("home").qpos[7:19].copy()
        self.s_gyro = m.sensor("gyro").adr[0]
        self.imu = m.site("imu").id
        self.last = np.zeros(12)

    def reset(self):
        self.last[:] = 0

    def control_step(self, m, d):
        grav = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0, 0, -1.0])
        o = np.concatenate([d.sensordata[self.s_gyro:self.s_gyro + 3], grav, d.qpos[7:19] - self.default, d.qvel[6:18], self.last])
        a = self.pi(o)
        self.last = a
        d.ctrl[:] = d.qpos[7:19] + ACTION_SCALE * a
        for _ in range(int(round(CTRL_DT / PHYS_DT))):
            mujoco.mj_step(m, d)


class ExtMission(QuadMission):
    """Humanoide G1 29 ddl pilote par une politique pre-entrainee tierce (ext_policies.py), meme Navigator."""
    def __init__(self, seed, p, relief_scale=1.0, world=None, prior=None, key="unitree_mjlab", payload_kg=3.0):
        from . import ext_policies as E
        self.p = p
        self.w = world or World(seed)
        self.prior = prior or PriorMap(self.w, p, seed)
        scale_relief(self.w, self.prior, relief_scale)
        self.rng = np.random.default_rng(40_000 + seed)
        self.imu = ImuOdometry(p, seed)
        w = self.w
        self.key = key
        payload_kg = float(os.environ.get("TALOS_PAYLOAD_KG", payload_kg))   # essais de sensibilite a la charge
        spec_fn, Walker = E.REGISTRY[key]
        corridor = Planner(self.prior, p).plan(w.start, w.goal)
        if corridor is None:                              # aucun chemin sous la pente max : ligne droite (decor)
            corridor = np.linspace(w.start, w.goal, 50)
        self.m, self.info = S.build(w, np.vstack([w.start, corridor, w.goal]), robot_spec=spec_fn(payload_kg))
        self.d = d = mujoco.MjData(self.m)
        self.walker = Walker(self.m)
        self.yaw0 = float(np.arctan2(*(w.goal - w.start)[::-1]))
        x0, y0 = map(float, w.start)
        ring = [(x0 + 0.35 * np.cos(a), y0 + 0.35 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        z = max(float(w.height_at(x0, y0)), max(float(w.height_at(*q)) for q in ring))
        self.walker.reset(d)
        d.qpos[:3] = [x0, y0, z + self.walker.home_z + 0.03]
        d.qpos[3:7] = [np.cos(self.yaw0 / 2), 0, 0, np.sin(self.yaw0 / 2)]
        mujoco.mj_forward(self.m, d)
        self.lidar = Lidar2D(p.lidar_rays, p.lidar_range)
        self.obst_set = set(self.info["obst_geom"].tolist())
        self.mech_j, self.dist_true = 0.0, 0.0
        self.contacts, self.last_contact_t = 0, -9.0
        for _ in range(50):
            self.walker.control_step(self.m, d, [0, 0, 0])

    def scan2d(self):
        if self.key.startswith("isaac_go"):
            return QuadMission.scan2d(self)
        return G1Mission.scan2d(self)

"""Simulateur de mission Go2 EDU « cote robot » : expose par DDS les MEMES services que le vrai Go2, pour que le
noeud de navigation (deploy/talos_go2_node.py) soit identique en simulation et sur le robot.

Robot : modele OFFICIEL Unitree `unitree_mujoco/unitree_robots/go2/go2.xml` (BSD-3), + charge 3 kg, dans le monde
TALOS (relief, arbres, tranchee : talos2/mujoco_g1/scene.py).

Services DDS publies (noms du vrai Go2, SDK unitree_sdk2_python) :
- service RPC `sport` : Move(vx, vy, vyaw) (1008), StopMove (1003), StandUp/BalanceStand/RecoveryStand (acquittes).
  Le vrai Go2 y repond avec le controleur de marche d'Unitree (proprietaire). ICI ce controleur est REMPLACE par
  notre politique RL (results/rl/*.npz) : c'est la seule partie qui differe du robot reel.
- `rt/sportmodestate` (SportModeState_) : IMU (quaternion, rpy, gyro, accelero), vitesse et position d'odometrie.
  ASSUMPTION : vitesse = verite x (1 + erreur d'echelle 3 %) + bruit 0,03 m/s, gyro + biais 0,002 rad/s ;
  position = integrale de cette vitesse (derive comme une odometrie de jambes).
- `rt/lowstate` (LowState_) : moteurs + IMU (diagnostic).
- `rt/utlidar/cloud` (PointCloud2, repere capteur `utlidar_lidar`, 10 Hz) : LiDAR 4D L1 simule. Specs constructeur
  (unitree.com/LiDAR) : champ 360 x 90 deg, 21 600 pts/s, portee 30 m (90 % reflectivite), zone aveugle 0,05 m.
  Montage : URDF unitree_ros go2_description, joint `radar_joint` : xyz (0.28945, 0, -0.046825), rpy (0, 2.8782, 0).
  ASSUMPTION : echantillonnage quasi uniforme de la demi-sphere (motif non repetitif approche par une rotation
  aleatoire par trame), bruit 2 cm, 3 % de pertes, pas d'auto-occultation par les pattes.

Fin de mission : arrivee vraie (< tolerance), chute (tronc > 60 deg), --max-time. Resultat : JSON (--out).
Usage (WSL, venv ~/unitree_dds) : python sim_go2_mission.py --seed 100 --rt 3 --out ../results/dds/mission_100.json
"""
import argparse, json, os, sys, threading, time
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from talos2.world import World                                       # noqa: E402
from talos2.prior_map import PriorMap                                # noqa: E402
from talos2.planner import Planner                                   # noqa: E402
from talos2.mujoco_g1 import scene as S                              # noqa: E402
from talos2.mujoco_g1.run import mujoco_params, scale_relief, yaw_of  # noqa: E402
from talos2.mujoco_g1.quad import NpPolicy, make_lidar_height_scan, HS_XS, HS_YS, HS_CLIP, HS_NOISE  # noqa: E402

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize   # noqa: E402
from unitree_sdk2py.idl.default import (unitree_go_msg_dds__SportModeState_, unitree_go_msg_dds__LowState_,  # noqa: E402
                                        std_msgs_msg_dds__Header_)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_, LowState_       # noqa: E402
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_         # noqa: E402
from unitree_sdk2py.rpc.server import Server                                          # noqa: E402

GO2_XML = os.path.abspath(os.path.join(ROOT, "..", "unitree_mujoco", "unitree_robots", "go2", "go2.xml"))
DEFAULT = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8])   # ordre moteurs FR FL RR RL
ACTION_SCALE, KP, KD, CTRL_DT, PHYS_DT = 0.5, 35.0, 0.5, 0.02, 0.004
L1_POS = np.array([0.28945, 0.0, -0.046825])
L1_PITCH = 2.8782
L1_PTS_PER_FRAME, L1_RANGE, L1_DT = 2160, 30.0, 0.1


def roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def quat_mat(q):
    m = np.zeros(9); mujoco.mju_quat2Mat(m, np.asarray(q, float)); return m.reshape(3, 3)


def hemisphere(n):
    """Directions quasi uniformes sur la demi-sphere z >= 0 du capteur (spirale de Fibonacci)."""
    i = np.arange(n) + 0.5
    z = 1 - i / n                                   # cos(angle polaire) de 1 a 0 : 90 deg d'ouverture
    r = np.sqrt(1 - z * z)
    phi = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


class Go2Sim:
    def __init__(self, seed, policy, relief=1.0, payload=3.0, l1_noise=0.02):
        self.p = mujoco_params(plan_slope_max=0.35)
        w = self.w = World(seed)
        self.prior = PriorMap(w, self.p, seed)
        scale_relief(w, self.prior, relief)
        corridor = Planner(self.prior, self.p).plan(w.start, w.goal)
        if corridor is None:
            corridor = np.linspace(w.start, w.goal, 50)
        spec = mujoco.MjSpec.from_file(GO2_XML)
        for g in spec.geoms:                          # groupes du robot hors des groupes sol / obstacles des rayons
            if g.group in (2, 3):
                g.group = 1 if g.group == 2 else 5
        spec.body("base_link").mass = spec.body("base_link").mass + payload
        spec.option.timestep = PHYS_DT
        spec.option.iterations, spec.option.ls_iterations = 30, 30
        self.m, self.info = S.build(w, np.vstack([w.start, corridor, w.goal]), robot_spec=spec)
        m = self.m
        self.d = mujoco.MjData(m)
        self.base = m.body("base_link").id
        self.imu = m.site("imu").id
        self.s_gyro = m.sensor("imu_gyro").adr[0]
        self.s_acc = m.sensor("imu_acc").adr[0]
        self.s_vel = m.sensor("frame_vel").adr[0]
        self.pi = NpPolicy(policy)
        self.scan_dim = int(self.pi.mean.shape[0]) - 48
        self.hscan = make_lidar_height_scan(m, body_name="base_link")
        self.rng = np.random.default_rng(50_000 + seed)
        self.yaw0 = float(np.arctan2(*(w.goal - w.start)[::-1]))
        x0, y0 = map(float, w.start)
        ring = [(x0 + 0.35 * np.cos(a), y0 + 0.35 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        z = max(float(w.height_at(x0, y0)), max(float(w.height_at(*q)) for q in ring))
        d = self.d
        d.qpos[:3] = [x0, y0, z + 0.32]
        d.qpos[3:7] = [np.cos(self.yaw0 / 2), 0, 0, np.sin(self.yaw0 / 2)]
        self.jq = [m.joint(m.actuator(i).trnid[0]).qposadr[0] for i in range(12)]   # ordre moteurs -> qpos
        self.jv = [m.joint(m.actuator(i).trnid[0]).dofadr[0] for i in range(12)]
        d.qpos[self.jq] = DEFAULT
        mujoco.mj_forward(m, d)
        self.cmd = np.zeros(3); self.cmd_t = -1.0
        self.last = np.zeros(12); self.q_tgt = DEFAULT.copy()
        self.t = 0.0
        self.l1_noise = l1_noise
        self.l1_dirs = hemisphere(L1_PTS_PER_FRAME)
        self.gg = np.zeros(6, np.uint8); self.gg[S.G_GROUND] = 1; self.gg[S.G_OBST] = 1
        self.l1_gid = np.zeros(L1_PTS_PER_FRAME, np.int32); self.l1_dist = np.zeros(L1_PTS_PER_FRAME)
        self.odom_pos = np.array([x0, y0, 0.0]); self.odom_scale = 1.0 + self.rng.normal(0, 0.03)
        self.gyro_bias = self.rng.normal(0, 0.002)
        self.obst = set(self.info["obst_geom"].tolist())
        self.contacts, self.last_contact = 0, -9.0
        self.traj, self.dist = [], 0.0

    # --- capteurs du robot ---
    def q(self): return self.d.qpos[self.jq].copy()
    def dq(self): return self.d.qvel[self.jv].copy()

    def R(self): return quat_mat(self.d.qpos[3:7])

    def policy_obs(self):
        d = self.d
        Ri = self.d.site_xmat[self.imu].reshape(3, 3)
        v_loc = Ri.T @ d.sensordata[self.s_vel:self.s_vel + 3]
        gyro = d.sensordata[self.s_gyro:self.s_gyro + 3]
        o = np.concatenate([v_loc, gyro, Ri.T @ np.array([0, 0, -1.0]), self.q() - DEFAULT, self.dq(), self.last, self.cmd])
        if self.scan_dim > 0:
            yaw = yaw_of(d.qpos[3:7])
            gx, gy = np.meshgrid(HS_XS, HS_YS, indexing="ij"); gx, gy = gx.ravel(), gy.ravel()
            c, s = np.cos(yaw), np.sin(yaw)
            px, py = d.qpos[0] + c * gx - s * gy, d.qpos[1] + s * gx + c * gy
            h0, hh = self.hscan(d, px, py)
            h = np.clip(hh - h0, -HS_CLIP, HS_CLIP)
            o = np.concatenate([o, np.clip(h + (2 * self.rng.random(h.shape) - 1) * HS_NOISE, -HS_CLIP, HS_CLIP)])
        return o

    def control(self):
        if self.t - self.cmd_t > 1.0:                  # chien de garde : plus de Move depuis 1 s -> arret
            self.cmd[:] = 0
        if self.t < 1.0:                               # mise en place debout
            self.q_tgt = DEFAULT.copy()
        else:
            a = self.pi(self.policy_obs())
            self.last = a
            self.q_tgt = DEFAULT + ACTION_SCALE * a

    def physics(self):
        d = self.d
        d.ctrl[:12] = KP * (self.q_tgt - self.q()) - KD * self.dq()
        xp = d.qpos[:2].copy()
        mujoco.mj_step(self.m, d)
        self.dist += float(np.hypot(*(d.qpos[:2] - xp)))
        self.t += PHYS_DT

    def upright(self): return float(self.R()[2, 2])

    def check_contact(self):
        for c in self.d.contact[:self.d.ncon]:
            if (c.geom1 in self.obst) != (c.geom2 in self.obst):
                if self.t - self.last_contact > 1.0:
                    self.contacts += 1
                self.last_contact = self.t
                return

    def odom_step(self, dt):
        v = self.d.qvel[:3] * self.odom_scale + self.rng.normal(0, 0.03, 3)
        self.odom_pos += v * dt
        return v

    def l1_cloud(self):
        """Points du L1 en repere capteur (x, y, z) float32."""
        d = self.d
        Rb = self.R()
        Rs = Rb @ roty(L1_PITCH)
        o = d.xpos[self.base] + Rb @ L1_POS
        rot = quat_mat(np.r_[np.cos(self.rng.uniform(0, np.pi)), 0, 0, np.sin(self.rng.uniform(0, np.pi))])
        dirs_s = self.l1_dirs @ rot.T                  # motif tourne a chaque trame (non repetitif)
        vec = dirs_s @ Rs.T
        mujoco.mj_multiRay(self.m, d, o, vec.ravel(), self.gg, 1, -1, self.l1_gid, self.l1_dist, None,
                           L1_PTS_PER_FRAME, L1_RANGE)
        r = self.l1_dist
        ok = (r > 0.05) & (self.rng.random(L1_PTS_PER_FRAME) > 0.03)
        r = r[ok] + self.rng.normal(0, self.l1_noise, ok.sum())
        return (dirs_s[ok] * r[:, None]).astype(np.float32)


class SportServer(Server):
    """Service RPC 'sport' (meme nom et memes identifiants que le Go2 : unitree_sdk2py/go2/sport/sport_api.py)."""
    def __init__(self, sim, lock):
        super().__init__("sport")
        self.sim, self.lock = sim, lock

    def Init(self):
        self._SetApiVersion("1.0.0.1")
        self._RegistHandler(1008, self.move, False)
        for api in (1001, 1002, 1004, 1006):
            self._RegistHandler(api, lambda p: (0, ""), False)
        self._RegistHandler(1003, self.stop, False)

    def move(self, parameter):
        p = json.loads(parameter)
        with self.lock:
            self.sim.cmd[:] = [p["x"], p["y"], p["z"]]
            self.sim.cmd_t = self.sim.t
        return 0, ""

    def stop(self, parameter):
        with self.lock:
            self.sim.cmd[:] = 0
        return 0, ""


def make_cloud_msg(pts, t):
    msg = PointCloud2_(std_msgs_msg_dds__Header_(), 1, len(pts),
                       [PointField_("x", 0, 7, 1), PointField_("y", 4, 7, 1), PointField_("z", 8, 7, 1)],
                       False, 12, 12 * len(pts), list(pts.tobytes()), True)
    msg.header.stamp.sec, msg.header.stamp.nanosec = int(t), int((t % 1) * 1e9)
    msg.header.frame_id = "utlidar_lidar"
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--policy", default=os.path.join(ROOT, "results", "rl", "go1_v5hs_c", "policy.npz"))
    ap.add_argument("--relief", type=float, default=1.0)
    ap.add_argument("--rt", type=float, default=1.0, help="facteur temps reel (0 = aussi vite que possible)")
    ap.add_argument("--max-time", type=float, default=1500.0)
    ap.add_argument("--domain", type=int, default=1)
    ap.add_argument("--net", default="lo")
    ap.add_argument("--out", default=None)
    ap.add_argument("--l1-noise", type=float, default=0.02, help="bruit de portee du L1 (m) ; le L1 reel est bruite (CMU)")
    a = ap.parse_args()

    sim = Go2Sim(a.seed, a.policy, a.relief, l1_noise=a.l1_noise)
    lock = threading.Lock()
    ChannelFactoryInitialize(a.domain, a.net)
    srv = SportServer(sim, lock); srv.Init(); srv.Start(False)
    pub_sport = ChannelPublisher("rt/sportmodestate", SportModeState_); pub_sport.Init()
    pub_low = ChannelPublisher("rt/lowstate", LowState_); pub_low.Init()
    pub_cloud = ChannelPublisher("rt/utlidar/cloud", PointCloud2_); pub_cloud.Init()
    sm = unitree_go_msg_dds__SportModeState_(); ls = unitree_go_msg_dds__LowState_()
    w, d = sim.w, sim.d
    # le noeud de navigation a besoin de la mission (carte a priori, depart, cap, but) : fichier partage
    json.dump({"seed": a.seed, "relief": a.relief, "start": list(map(float, w.start)), "goal": list(map(float, w.goal)),
               "yaw0": sim.yaw0}, open(os.path.join(ROOT, "results", "dds", "mission_%d_meta.json" % a.seed), "w"))
    n_ctrl = int(round(CTRL_DT / PHYS_DT))
    wall0, k, status, next_cloud = time.perf_counter(), 0, "timeout", 0.0
    while sim.t < a.max_time:
        with lock:
            if k % n_ctrl == 0:
                sim.control()
            sim.physics()
        k += 1
        if k % n_ctrl == 0:                                       # 50 Hz : etat
            t = sim.t
            v = sim.odom_step(CTRL_DT)
            q = d.qpos[3:7]
            sm.stamp.sec, sm.stamp.nanosec = int(t), int((t % 1) * 1e9)
            sm.imu_state.quaternion = [float(x) for x in q]
            g = d.sensordata[sim.s_gyro:sim.s_gyro + 3].copy(); g[2] += sim.gyro_bias
            sm.imu_state.gyroscope = [float(x) for x in g]
            sm.imu_state.accelerometer = [float(x) for x in d.sensordata[sim.s_acc:sim.s_acc + 3]]
            Rb = sim.R()
            sm.imu_state.rpy = [float(np.arctan2(Rb[2, 1], Rb[2, 2])), float(-np.arcsin(np.clip(Rb[2, 0], -1, 1))), yaw_of(q)]
            sm.position = [float(x) for x in sim.odom_pos]
            sm.velocity = [float(x) for x in v]
            sm.yaw_speed = float(g[2])
            sm.body_height = float(d.qpos[2] - w.height_at(d.qpos[0], d.qpos[1]))
            pub_sport.Write(sm)
            for i in range(12):
                ls.motor_state[i].q, ls.motor_state[i].dq = float(sim.q()[i]), float(sim.dq()[i])
            ls.imu_state = sm.imu_state
            pub_low.Write(ls)
            sim.check_contact()
            if k % (n_ctrl * 25) == 0:
                sim.traj.append([round(t, 1), round(float(d.qpos[0]), 2), round(float(d.qpos[1]), 2)])
            if sim.upright() < 0.5:
                status = "fall"; break
            if np.hypot(d.qpos[0] - w.goal[0], d.qpos[1] - w.goal[1]) < sim.p.success_tolerance_true and sim.t > 5:
                status = "arrived"; break
        if sim.t >= next_cloud:
            next_cloud += L1_DT
            pub_cloud.Write(make_cloud_msg(sim.l1_cloud(), sim.t))
        if a.rt > 0:
            time.sleep(max(0.0, wall0 + sim.t / a.rt - time.perf_counter()))
    x, y = float(d.qpos[0]), float(d.qpos[1])
    res = {"seed": a.seed, "status": status, "success": status == "arrived", "time_s": round(sim.t, 1),
           "dist_true_m": round(sim.dist, 1), "final_goal_error_m": round(float(np.hypot(x - w.goal[0], y - w.goal[1])), 2),
           "contacts": sim.contacts, "policy": os.path.relpath(a.policy, ROOT), "robot_model": "unitree_mujoco go2.xml",
           "wall_s": round(time.perf_counter() - wall0, 1), "traj": sim.traj}
    print(json.dumps({k: v for k, v in res.items() if k != "traj"}), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"))
    os._exit(0)


if __name__ == "__main__":
    main()

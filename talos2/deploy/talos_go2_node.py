"""Noeud de navigation TALOS pour le Go2 EDU : le MEME programme en simulation (deploy/sim_go2_mission.py) et sur
le robot reel. Il n'utilise que les services officiels du Go2 (unitree_sdk2_python, BSD-3 Unitree) :

  entrees : rt/sportmodestate (odometrie + IMU du controleur Unitree), rt/utlidar/cloud (LiDAR 4D L1)
  sortie  : SportClient.Move(vx, 0, wz) -- c'est le controleur de marche d'Unitree qui gere l'equilibre.

Chaine : nuage L1 -> repere tronc (montage URDF) -> repere stabilise (roulis/tangage IMU) -> segmentation sol/obstacles
(talos2/mujoco_g1/lidar3d.py:Lidar3D.segment, la meme qu'en simulation) -> scan 2D + pente -> Navigator (filtre
particulaire + recalage sur carte embarquee + A*) -> consigne. Pas de GNSS.

Usage : python talos_go2_node.py --seed 100            (simulation, carte et mission lues dans results/dds)
        python talos_go2_node.py --domain 0 --net eth0 --map <carte>   (robot reel : non encore branche, voir LIMITES)
LIMITES : sur le robot reel, la carte a priori et le but viennent d'un fichier mission a ecrire ; repere du nuage
(utlidar_lidar vs odom) a verifier sur le firmware ; auto-occultation par les pattes filtree par une boite.
"""
import argparse, json, os, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from talos2.world import World                                       # noqa: E402
from talos2.prior_map import PriorMap                                # noqa: E402
from talos2.navigator import Navigator                               # noqa: E402
from talos2.mujoco_g1.run import mujoco_params, scale_relief, NAV_DT  # noqa: E402
from talos2.mujoco_g1.lidar3d import Lidar3D                         # noqa: E402

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize   # noqa: E402
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_                   # noqa: E402
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_                      # noqa: E402
from unitree_sdk2py.go2.sport.sport_client import SportClient                         # noqa: E402

L1_POS = np.array([0.28945, 0.0, -0.046825])      # URDF go2_description, radar_joint
L1_PITCH = 2.8782
VIRTUAL_ORIGIN_Z = 0.45                           # Lidar3D.segment suppose une origine ~0,77 m au-dessus du sol (tronc + 0,45)
SELF_BOX = (np.array([-0.45, -0.30, -0.45]), np.array([0.45, 0.30, 0.25]))   # retour sur le robot lui-meme (pattes)


def roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def cloud_points(msg):
    """PointCloud2 (x, y, z float32 en tete de point) -> (N, 3)."""
    n = msg.width * msg.height
    buf = np.frombuffer(bytes(msg.data), np.uint8).reshape(n, msg.point_step)
    return buf[:, :12].copy().view(np.float32).reshape(n, 3).astype(float)


def level_cloud(pts_sensor, quat):
    """Repere capteur -> tronc -> repere 'stabilise' (z vertical, x = cap du robot)."""
    pb = pts_sensor @ roty(L1_PITCH).T + L1_POS
    inside = np.all((pb > SELF_BOX[0]) & (pb < SELF_BOX[1]), axis=1)
    pb = pb[~inside]
    R = quat_mat(quat)
    yaw = yaw_of(quat)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    R_level = Rz.T @ R                                 # roulis/tangage seuls
    rel = pb @ R_level.T - np.array([0, 0, VIRTUAL_ORIGIN_Z])
    return rel


class Node:
    def __init__(self, a):
        meta = json.load(open(os.path.join(ROOT, "results", "dds", "mission_%d_meta.json" % a.seed)))
        self.p = mujoco_params(plan_slope_max=0.35)
        w = World(meta["seed"])
        prior = PriorMap(w, self.p, meta["seed"])
        scale_relief(w, prior, meta["relief"])
        self.goal = np.array(meta["goal"])
        self.nav = Navigator(prior, self.p, np.array(meta["start"]), meta["yaw0"], self.goal, seed=a.seed, matching=True)
        self.l3d = Lidar3D(max_range=self.p.lidar_range)
        self.lock = threading.Lock()
        self.state, self.cloud = None, None
        ChannelSubscriber("rt/sportmodestate", SportModeState_).Init(self._on_state, 10)
        ChannelSubscriber("rt/utlidar/cloud", PointCloud2_).Init(self._on_cloud, 2)
        self.sport = SportClient(); self.sport.SetTimeout(3.0); self.sport.Init()
        # Fonctions de l'appli Unitree accessibles aussi par le SDK (robot reel uniquement, absentes du simulateur) :
        self.mover = self.sport
        if a.auto_recovery:                           # relevage automatique d'Unitree apres une chute
            print("AutoRecoverySet ->", self.sport.AutoRecoverySet(True), flush=True)
        if a.unitree_avoid:                           # evitement d'obstacles d'Unitree (L1) SOUS notre planification
            from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient
            oa = ObstaclesAvoidClient(); oa.SetTimeout(3.0); oa.Init()
            print("avoid SwitchSet ->", oa.SwitchSet(True), oa.UseRemoteCommandFromApi(True), flush=True)
            self.mover = oa
        self.video = None
        if a.camera_every > 0:                        # camera frontale -> JPEG pour l'IHM
            from unitree_sdk2py.go2.video.video_client import VideoClient
            self.video = VideoClient(); self.video.SetTimeout(3.0); self.video.Init()
        self.camera_every, self.last_photo = a.camera_every, -1e9
        self.log = []
        self.lat = []
        self.out = a.out

    def _on_state(self, msg):
        with self.lock:
            self.state = msg

    def _on_cloud(self, msg):
        with self.lock:
            self.cloud = msg

    # detecteur de blocage, identique a talos2/mujoco_g1/run.py : < 1,5 m de progres (estime) vers le but en 15 s ->
    # reculer 3 s, bloquer un disque de 2 m dans le planificateur, replanifier ; au plus 4 recuperations.
    SW, S_MIN, S_BACK, S_MAX = 15.0, 1.5, 3.0, 4

    def unstuck(self, t, vc, wc):
        nav = self.nav
        if nav.arrived:
            return vc, wc
        if not hasattr(self, "sref_t"):
            self.sref_t, self.sref_d, self.back_until, self.n_recov = t, None, -1.0, 0
        ex, ey = nav.est[:2]
        dg = float(np.hypot(ex - self.goal[0], ey - self.goal[1]))
        if t < self.back_until:
            if t + NAV_DT >= self.back_until:
                nav.planner.add_obstacle(ex, ey, 2.0)
                nav.last_replan = t
                nav._new_path(t, "blocage : recul + replanification", ex, ey)
                self.sref_t, self.sref_d = t, None
            return -0.35, 0.0
        if self.sref_d is None:
            self.sref_t, self.sref_d = t, dg
        elif t - self.sref_t >= self.SW:
            if self.sref_d - dg < self.S_MIN and self.n_recov < self.S_MAX:
                self.n_recov += 1
                self.back_until = t + self.S_BACK
                print("t=%6.1f blocage -> recul (%d)" % (t, self.n_recov), flush=True)
                return -0.35, 0.0
            self.sref_t, self.sref_d = t, dg
        return vc, wc

    def run(self, max_time):
        while self.state is None:
            time.sleep(0.01)
        self.sport.StandUp(); self.sport.BalanceStand()
        st = self.state
        t_prev = st.stamp.sec + st.stamp.nanosec * 1e-9
        last_cloud_t = -1.0
        while True:
            time.sleep(0.005)
            with self.lock:
                st, cl = self.state, self.cloud
            t = st.stamp.sec + st.stamp.nanosec * 1e-9
            if t - t_prev < NAV_DT:
                continue
            dt, t_prev = t - t_prev, t
            q = np.array(st.imu_state.quaternion, float)
            yaw = yaw_of(q)
            v = np.array(st.velocity, float)
            v_fwd = v[0] * np.cos(yaw) + v[1] * np.sin(yaw)
            v_lat = -v[0] * np.sin(yaw) + v[1] * np.cos(yaw)
            self.nav.on_proprio(v_fwd, float(st.yaw_speed), dt, v_lat)
            if cl is not None:
                tc = cl.header.stamp.sec + cl.header.stamp.nanosec * 1e-9
                if tc >= last_cloud_t + self.p.scan_dt - 1e-6:     # meme cadence de recalage que les benchmarks
                    last_cloud_t = tc
                    w0 = time.perf_counter()
                    rel = level_cloud(cloud_points(cl), q)
                    az = np.arctan2(rel[:, 1], rel[:, 0])
                    seg = self.l3d.segment(rel, az)
                    ang, rr = seg["scan"]
                    pl = seg["plane"]
                    along, across = (float(pl[0]), float(pl[1])) if pl is not None else (None, None)
                    self.nav.on_scan(ang, rr, t, along, across)
                    self.lat.append((t - tc, time.perf_counter() - w0))      # age du nuage (s simu), calcul (s mur)
            vc, wc = self.nav.command(t, dt)
            vc, wc = self.unstuck(t, vc, wc)
            self.mover.Move(float(vc), 0.0, float(wc))
            if self.video is not None and t - self.last_photo >= self.camera_every:
                self.last_photo = t
                code, data = self.video.GetImageSample()
                if code == 0:
                    open(os.path.join(ROOT, "results", "dds", "cam_%06.0f.jpg" % t), "wb").write(bytes(data))
            ex, ey = self.nav.est[:2]
            if len(self.log) == 0 or t - self.log[-1][0] >= 5.0:
                self.log.append([round(t, 1), round(float(ex), 2), round(float(ey), 2), round(float(vc), 2), round(float(wc), 2)])
                la = np.array(self.lat[-25:]) if self.lat else np.zeros((1, 2))
                print("t=%6.1f est=(%6.1f,%6.1f) cmd=(%.2f,%.2f) d_goal_est=%.1f age_nuage=%.2fs calcul=%.0fms" % (
                    t, ex, ey, vc, wc, np.hypot(ex - self.goal[0], ey - self.goal[1]), la[:, 0].mean(), 1000 * la[:, 1].mean()), flush=True)
                if self.out:                                       # ecrit au fil de l'eau (le noeud peut etre arrete)
                    json.dump({"est_log": self.log, "arrived_est": bool(self.nav.arrived)}, open(self.out, "w"))
            if self.nav.arrived or t > max_time:
                self.sport.StopMove()
                if self.out:
                    json.dump({"est_log": self.log, "arrived_est": bool(self.nav.arrived), "t_end": t}, open(self.out, "w"))
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--domain", type=int, default=1)
    ap.add_argument("--net", default="lo")
    ap.add_argument("--max-time", type=float, default=1500.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--auto-recovery", action="store_true", help="robot reel : relevage automatique Unitree")
    ap.add_argument("--unitree-avoid", action="store_true", help="robot reel : evitement Unitree sous la planification")
    ap.add_argument("--camera-every", type=float, default=0.0, help="robot reel : photo camera frontale toutes les N s")
    a = ap.parse_args()
    ChannelFactoryInitialize(a.domain, a.net)
    n = Node(a)
    n.run(a.max_time)
    if a.out:
        json.dump({"est_log": n.log, "arrived_est": bool(n.nav.arrived)}, open(a.out, "w"))
    os._exit(0)


if __name__ == "__main__":
    main()

"""Controleur bas niveau Go2 par DDS (unitree_sdk2_python, BSD-3 Unitree) : notre politique de marche (results/rl/*.npz)
lit rt/lowstate (+ rt/sportmodestate pour la vitesse) et publie rt/lowcmd. Le MEME code tourne contre unitree_mujoco
(--net lo, domaine 1) et contre le vrai Go2 (interface Ethernet 192.168.123.x, domaine 0) : etape de validation
MuJoCo exigee par Innov8 avant tout acces au robot.

Observation identique a l'entrainement (talos2/mujoco_g1/quad.py:Go1Walker.obs) : vitesse locale (3), gyro (3),
gravite projetee (3), q - pose de repos (12), dq (12), derniere action (12), consigne (3) [+ scan 45].
Action : q* = pose de repos + 0,5 tanh(sortie), PD Kp 35 / Kd 0,5 calcule par le robot (ou le pont du simulateur).

LIMITES CONNUES (a lever avant le robot reel) :
- vitesse lineaire : prise dans rt/sportmodestate. Le simulateur la publie (verite terrain) ; sur le vrai robot en mode
  bas niveau, le service sport est arrete -> il faut notre propre estimateur (odometrie de jambes + IMU) ou une
  politique sans vitesse lineaire (comme celle d'Unitree, unitree_rl_mjlab deploy.yaml).
- scan de hauteurs : ici sol plat suppose (zeros) ; sur le robot, il viendra du LiDAR L1 (point_lio_unilidar).

Usage (WSL, venv ~/unitree_dds) : python go2_dds_controller.py --policy ../results/rl/go1_v5hs_c/policy.npz --vx 0.5
"""
import argparse, os, sys, time
import numpy as np

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_, SportModeState_
from unitree_sdk2py.utils.crc import CRC

DEFAULT = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8])   # FR FL RR RL (= Playground)
ACTION_SCALE, KP, KD, CTRL_DT = 0.5, 35.0, 0.5, 0.02
POS_STOP, VEL_STOP = 2.146e9, 16000.0


class NpPolicy:
    def __init__(self, path):
        z = np.load(path)
        self.mean, self.std = z["obs_mean"], z["obs_std"]
        self.W, k = [], 0
        while "W%d" % k in z:
            self.W.append((z["W%d" % k], z["b%d" % k])); k += 1

    def __call__(self, obs):
        x = (obs - self.mean) / np.maximum(self.std, 1e-6)
        for i, (W, b) in enumerate(self.W):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = x / (1 + np.exp(-x))
        return np.tanh(x[: x.shape[-1] // 2])


def rotmat(q):                       # quaternion (w, x, y, z) -> R (repere corps -> monde)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Go2Controller:
    def __init__(self, policy, cmd):
        self.pi = NpPolicy(policy)
        self.scan_dim = int(self.pi.mean.shape[0]) - 48
        self.cmd = np.asarray(cmd, float)
        self.low = None; self.sport = None
        self.last = np.zeros(12)
        self.crc = CRC()
        self.lc = unitree_go_msg_dds__LowCmd_()
        self.lc.head[0], self.lc.head[1], self.lc.level_flag, self.lc.gpio = 0xFE, 0xEF, 0xFF, 0
        for i in range(20):
            m = self.lc.motor_cmd[i]
            m.mode, m.q, m.dq, m.kp, m.kd, m.tau = (0x01, POS_STOP, VEL_STOP, 0, 0, 0) if i >= 12 else (0x01, 0, 0, 0, 0, 0)
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_); self.pub.Init()
        ChannelSubscriber("rt/lowstate", LowState_).Init(self._on_low, 10)
        ChannelSubscriber("rt/sportmodestate", SportModeState_).Init(self._on_sport, 10)

    def _on_low(self, msg): self.low = msg
    def _on_sport(self, msg): self.sport = msg

    def state(self):
        s = self.low
        q = np.array([s.motor_state[i].q for i in range(12)])
        dq = np.array([s.motor_state[i].dq for i in range(12)])
        quat = np.array(s.imu_state.quaternion, float)
        gyro = np.array(s.imu_state.gyroscope, float)
        return q, dq, quat, gyro

    def obs(self):
        q, dq, quat, gyro = self.state()
        R = rotmat(quat)
        v_world = np.array(self.sport.velocity, float) if self.sport is not None else np.zeros(3)
        o = np.concatenate([R.T @ v_world, gyro, R.T @ np.array([0, 0, -1.0]), q - DEFAULT, dq, self.last, self.cmd])
        if self.scan_dim > 0:
            o = np.concatenate([o, np.zeros(self.scan_dim)])          # sol plat suppose (voir LIMITES)
        return o

    def send(self, q_target, kp=KP, kd=KD):
        for i in range(12):
            m = self.lc.motor_cmd[i]
            m.q, m.dq, m.kp, m.kd, m.tau = float(q_target[i]), 0.0, kp, kd, 0.0
        self.lc.crc = self.crc.Crc(self.lc)
        self.pub.Write(self.lc)

    def upright(self):
        return rotmat(np.array(self.low.imu_state.quaternion, float))[2, 2]

    def run(self, duration, stand_s=2.0, log=None):
        while self.low is None:
            time.sleep(0.01)
        q0 = self.state()[0]
        t0 = time.perf_counter(); k = 0; rows = []
        while True:
            t = time.perf_counter() - t0
            if t > duration:
                break
            if t < stand_s:                                          # mise en pose de repos (rampe)
                a = min(t / (0.8 * stand_s), 1.0)
                self.send((1 - a) * q0 + a * DEFAULT, kp=KP, kd=1.0)
            else:
                act = self.pi(self.obs())
                self.last = act
                self.send(DEFAULT + ACTION_SCALE * act)
            if self.sport is not None and k % 25 == 0:
                rows.append((round(t, 2), *np.round(self.sport.position, 3), round(float(self.upright()), 3)))
            k += 1
            time.sleep(max(0.0, t0 + k * CTRL_DT - time.perf_counter()))
        if log:
            np.savetxt(log, np.array(rows), fmt="%.3f", header="t x y z upright_zz")
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--domain", type=int, default=1, help="1 = unitree_mujoco, 0 = robot reel")
    ap.add_argument("--net", default="lo", help="lo = simulateur ; interface Ethernet du robot sinon")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    ChannelFactoryInitialize(a.domain, a.net)
    c = Go2Controller(a.policy, [a.vx, 0.0, a.wz])
    rows = c.run(a.duration, log=a.log)
    if rows:
        print("fin : t=%.1f s  x=%.2f y=%.2f z=%.2f  upright=%.2f" % rows[-1])


if __name__ == "__main__":
    main()

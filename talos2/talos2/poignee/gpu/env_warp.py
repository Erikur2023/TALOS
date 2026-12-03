"""Épisodes d'ouverture de porte en lot sur le GPU : MuJoCo Warp (physique) + torch (contrôleur).

Reprend à l'identique `sequence.episode` joué avec `entrainement_dex5.RobotDex5V3` et `dex5.SCENE_KW` :
- scène `scene.build(porte, **dex5.SCENE_KW)` : G1 29 ddl + main droite Dex5-1, porte à pêne (contrainte d'égalité),
  gravité -9,81, aucune force appliquée (xfrc_applied = 0), physique 500 Hz, commande 50 Hz ;
- jambes / taille : politiques GR00T-WholeBodyControl Balance / Walk (poids ONNX officiels, relus dans le fichier ONNX
  et exécutés en torch, vérifiés contre onnxruntime) ;
- bras droit : IK moindres carrés amortis sur le site `palm` (Jacobiennes des 7 articulations du bras à partir de
  xanchor / xaxis calculés par Warp), PD + qfrc_bias, garde-fous v2/v3 (marges 10°, vitesse du lacet du poignet) ;
- doigts : PD ; phases stand, reach, desc, close, press, push, release ; mêmes métriques et même score.

Une seule structure de modèle pour tous les mondes (Warp ne sait pas changer le type d'une géométrie par monde) :
la béquille est construite en double (capsule « rond » + boîte « carre » / « plat ») ; celle qui ne sert pas est réduite
à 0,1 mm, sans masse, cachée dans le col de la béquille. Le gabarit complet est compilé une fois ; pour chaque porte,
seule la porte est recompilée (robot remplacé par 3 corps vides) et ses champs sont recopiés, monde par monde, dans les
champs « batchés » du modèle Warp (positions, masses, inerties, ressorts, frottements, tailles, contrainte du pêne).
`verifier_champs` contrôle que ce montage donne exactement les champs de la scène complète.
"""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import warp as wp

import mujoco_warp as mjw

from ..controle import ARM_KD, ARM_KP, ARM_TAU, ARMS_DOWN, JOINTS29, gr00t_dir
from ..controle_v2 import DT_CMD, V_LACET_POIGNET
from .. import dex5
from ..entrainement_dex5 import RobotDex5V3
from ..scene import Porte, build
from ..sequence import OPEN_OK_DEG, R_TOP, STANDOFF_X, STANDOFF_Y, Params, score
from ..entrainement_v3 import score_v3

DT = 0.002
SUB = 10                  # 500 Hz / 50 Hz
REST_IK = np.array([0.0, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0])
ARM_REL = np.array([0.05, -0.15, 0.0, 1.3, 0, 0, 0])
TINY = 1e-4

# champs du modèle qui dépendent de la porte (relevés en comparant des scènes complètes, + sûreté)
CHAMPS = ["qpos_spring", "body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_subtreemass",
          "body_inertia", "body_invweight0", "jnt_pos", "jnt_axis", "jnt_stiffness", "jnt_range", "dof_frictionloss",
          "dof_damping", "dof_armature", "dof_invweight0", "geom_size", "geom_aabb", "geom_rbound", "geom_pos",
          "geom_quat", "geom_friction", "site_pos", "eq_data", "eq_solref"]
PORTE_CORPS = ["door_leaf", "handle", "latch"]
PORTE_ARTIC = ["door_hinge", "handle_hinge", "latch_slide"]
PORTE_GEOMS = ["jamb_hinge", "jamb_strike", "keeper", "door_stop", "wall_l", "wall_r", "door_panel", "rosette",
               "handle_neck", "lever_cap", "lever_box", "latch_bolt"]
PORTE_SITES = ["lever_grip"]


# ---------------------------------------------------------------------------------------------- scène
def _decor_leviers(porte: Porte):
    """Remplace la béquille par deux géométries de types fixes (capsule, boîte), une seule active."""
    def decor(s):
        hb = s.body("handle")
        for g in list(hb.geoms):
            if g.name == "handle_lever":
                s.delete(g)
        gap, L, r = porte.lever_gap, porte.lever_len, porte.lever_r
        fr = porte.lever_friction or porte.friction
        # priorité 2 toujours : sans frottement propre, fr = friction des doigts, le contact est identique (max = fr)
        kw = dict(material="lever_mat", friction=[fr, 0.01, 0.0001], condim=4, priority=2)
        on = dict(pos=[-gap, L / 2, 0], mass=0.15)
        off = dict(pos=[-0.004, 0, 0], mass=0.0)
        cap = porte.lever_shape not in ("carre", "plat")
        hb.add_geom(name="lever_cap", type=mujoco.mjtGeom.mjGEOM_CAPSULE, euler=[np.pi / 2, 0, 0],
                    size=[r, L / 2, 0] if cap else [TINY, TINY, 0], **(on if cap else off), **kw)
        if porte.lever_shape == "plat":
            sz = [r * 0.6, L / 2, r * 1.4]
        else:
            sz = [r, L / 2, r]
        hb.add_geom(name="lever_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[TINY] * 3 if cap else sz,
                    **(off if cap else on), **kw)
    return decor


def _spec_vide():
    s = mujoco.MjSpec()
    s.compiler.degree = False          # comme g1_29dof_with_hand.xml (angles en radians)
    for n in ("left_ankle_roll_link", "right_ankle_roll_link", "right_wrist_yaw_link"):
        b = s.worldbody.add_body(name=n, pos=[0, 0, -3])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], contype=0, conaffinity=0)
    return s


def _champs_modele(m):
    return {f: np.array(getattr(m, f), dtype=np.float64).copy() for f in CHAMPS}


class Gabarit:
    """Modèle complet compilé une fois ; champs par porte = gabarit + porte recompilée seule."""

    def __init__(self, porte0: Porte | None = None):
        porte0 = porte0 or Porte()
        self.m, self.info = build(porte0, decor=_decor_leviers(porte0), **dex5.SCENE_KW)
        self.rob = RobotDex5V3(self.m)          # applique armature / amortissement bras et doigts, comme sur CPU
        self.base = _champs_modele(self.m)
        m = self.m
        self.idx = dict(
            body=[m.body(n).id for n in PORTE_CORPS], jnt=[m.joint(n).id for n in PORTE_ARTIC],
            dof=[m.joint(n).dofadr[0] for n in PORTE_ARTIC], qpos=[m.joint(n).qposadr[0] for n in PORTE_ARTIC],
            geom=[m.geom(n).id for n in PORTE_GEOMS], site=[m.site(n).id for n in PORTE_SITES])
        main = [g for g in range(m.ngeom) if (m.body(m.geom_bodyid[g]).name.startswith("right_hand_")
                                              or m.body(m.geom_bodyid[g]).name == "right_wrist_yaw_link")
                and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.geom_main = np.array(main)
        self.masse_porte0 = float(m.body_subtreemass[m.body("door_leaf").id])

    def champs(self, porte: Porte):
        ms, _ = build(porte, decor=_decor_leviers(porte), robot_spec=_spec_vide, palm_pos=dex5.PALM_POS)
        out = {f: v.copy() for f, v in self.base.items()}
        I = self.idx
        idx_s = dict(body=[ms.body(n).id for n in PORTE_CORPS], jnt=[ms.joint(n).id for n in PORTE_ARTIC],
                     dof=[ms.joint(n).dofadr[0] for n in PORTE_ARTIC],
                     qpos=[ms.joint(n).qposadr[0] for n in PORTE_ARTIC],
                     geom=[ms.geom(n).id for n in PORTE_GEOMS], site=[ms.site(n).id for n in PORTE_SITES])
        for f in CHAMPS:
            kind = ("qpos" if f == "qpos_spring" else f.split("_")[0])
            kind = {"body": "body", "jnt": "jnt", "dof": "dof", "geom": "geom", "site": "site", "qpos": "qpos"}.get(kind)
            src = np.asarray(getattr(ms, f))
            if f.startswith("eq_"):
                out[f][:] = src
            elif kind is not None:
                out[f][I[kind]] = src[idx_s[kind]]
        # monde : masse totale ; main : frottement des doigts = porte.friction
        out["body_subtreemass"][0] += float(ms.body_subtreemass[ms.body("door_leaf").id]) - self.masse_porte0
        out["geom_friction"][self.geom_main] = [porte.friction, 0.01, 0.0001]
        return out


def verifier_champs(gab: Gabarit, portes, tol=1e-9):
    """Écart max entre les champs reconstitués et ceux de la scène complète compilée (même décor)."""
    pire = {}
    for p in portes:
        mf, _ = build(p, decor=_decor_leviers(p), **dex5.SCENE_KW)
        RobotDex5V3(mf)
        ref = _champs_modele(mf)
        got = gab.champs(p)
        for f in CHAMPS:
            e = float(np.abs(ref[f] - got[f]).max()) if ref[f].size else 0.0
            pire[f] = max(pire.get(f, 0.0), e)
    return pire


# ---------------------------------------------------------------------------------------------- politique GR00T
class PolitiqueTorch:
    """Réseau GR00T-WholeBodyControl (estimateur + acteur) : poids lus dans l'ONNX officiel, calcul en torch."""

    def __init__(self, path, device):
        import onnx
        from onnx import numpy_helper
        g = onnx.load(path).graph
        W = {t.name: torch.tensor(numpy_helper.to_array(t), dtype=torch.float32, device=device) for t in g.initializer}
        ops = [n.op_type for n in g.node if n.op_type != "Constant"]
        assert ops == ["Gemm", "Elu", "Gemm", "Elu", "Gemm", "Slice", "Slice", "ReduceL2", "Clip", "Shape", "Expand",
                       "Div", "Slice", "Slice", "Concat", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"], ops
        self.W = W

    def __call__(self, x):
        W = self.W
        F = torch.nn.functional
        h = F.elu(F.linear(x, W["estimator.0.weight"], W["estimator.0.bias"]))
        h = F.elu(F.linear(h, W["estimator.2.weight"], W["estimator.2.bias"]))
        e = F.linear(h, W["estimator.4.weight"], W["estimator.4.bias"])
        v, z = e[:, :3], e[:, 3:]
        z = z / torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-12)
        a = torch.cat([x[:, -86:], v, z], 1)
        for i in (0, 2, 4):
            a = F.elu(F.linear(a, W[f"actor.{i}.weight"], W[f"actor.{i}.bias"]))
        return F.linear(a, W["actor.6.weight"], W["actor.6.bias"])


# ---------------------------------------------------------------------------------------------- noyau PD 500 Hz
@wp.kernel
def _pd(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), bias: wp.array2d(dtype=float),
        qadr: wp.array(dtype=int), dadr: wp.array(dtype=int), act29: wp.array(dtype=int),
        hq: wp.array(dtype=int), hd: wp.array(dtype=int), hact: wp.array(dtype=int),
        kp15: wp.array(dtype=float), kd15: wp.array(dtype=float), kpa: wp.array(dtype=float),
        kda: wp.array(dtype=float), taua: wp.array(dtype=float),
        tgt15: wp.array2d(dtype=float), tgta: wp.array2d(dtype=float), fing: wp.array2d(dtype=float),
        ctrl: wp.array2d(dtype=float)):
    w, j = wp.tid()
    if j < 15:
        ctrl[w, act29[j]] = kp15[j] * (tgt15[w, j] - qpos[w, qadr[j]]) - kd15[j] * qvel[w, dadr[j]]
    elif j < 29:
        k = j - 15
        t = kpa[k] * (tgta[w, k] - qpos[w, qadr[j]]) - kda[k] * qvel[w, dadr[j]] + bias[w, dadr[j]]
        ctrl[w, act29[j]] = wp.clamp(t, -taua[k], taua[k])
    else:
        h = j - 29
        t = 1.0 * (fing[w, h] - qpos[w, hq[h]]) - 0.03 * qvel[w, hd[h]]
        ctrl[w, hact[h]] = wp.clamp(t, -1.4, 1.4)


# ---------------------------------------------------------------------------------------------- outils torch (fp64)
def _rot(axis, a):
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    if axis == "x":
        r = [o, z, z, z, c, -s, z, s, c]
    elif axis == "y":
        r = [c, z, s, z, o, z, -s, z, c]
    else:
        r = [c, -s, z, s, c, z, z, z, o]
    return torch.stack(r, -1).reshape(*a.shape, 3, 3)


def _mat2quat(R):
    """Quaternion (w, x, y, z) d'une rotation, en lot (signe indifférent pour l'usage qui suit)."""
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    cands = torch.stack([
        torch.stack([1 + tr, R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1),
        torch.stack([R[..., 2, 1] - R[..., 1, 2], 1 + m00 - m11 - m22, R[..., 0, 1] + R[..., 1, 0], R[..., 0, 2] + R[..., 2, 0]], -1),
        torch.stack([R[..., 0, 2] - R[..., 2, 0], R[..., 0, 1] + R[..., 1, 0], 1 - m00 + m11 - m22, R[..., 1, 2] + R[..., 2, 1]], -1),
        torch.stack([R[..., 1, 0] - R[..., 0, 1], R[..., 0, 2] + R[..., 2, 0], R[..., 1, 2] + R[..., 2, 1], 1 - m00 - m11 + m22], -1),
    ], -2)
    k = torch.stack([tr, m00, m11, m22], -1).argmax(-1)
    q = torch.gather(cands, -2, k[..., None, None].expand(*k.shape, 1, 4)).squeeze(-2)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


def _qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _quat2vel(q):
    axis = q[..., 1:]
    sn = torch.linalg.vector_norm(axis, dim=-1)
    ax = torch.where((sn > 1e-15)[..., None], axis / sn.clamp_min(1e-300)[..., None],
                     torch.tensor([1.0, 0, 0], dtype=q.dtype, device=q.device))
    sp = 2 * torch.atan2(sn, q[..., 0])
    sp = torch.where(sp > np.pi, sp - 2 * np.pi, sp)
    return ax * sp[..., None]


def _grav_body(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)], -1)


# ---------------------------------------------------------------------------------------------- environnement
class EnvWarp:
    """N épisodes en parallèle. `jouer(portes, params, graines)` -> liste de (score_v3, métriques)."""

    def __init__(self, nworld: int, nconmax: int = 96, njmax: int = 480, device="cuda:0", graphe=True, verbose=True,
                 opt=None):
        wp.init()
        self.N = N = nworld
        self.dev = torch.device(device)
        self.ts = torch.cuda.Stream(self.dev)
        self.ws = wp.stream_from_torch(self.ts)
        t0 = time.time()
        self.gab = Gabarit()
        m, R = self.gab.m, self.gab.rob
        for k, v in (opt or {}).items():          # réglages numériques du GPU (ex. ccd_iterations), physique inchangée
            setattr(m.opt, k, v)
        self.mjm, self.R = m, R
        with wp.ScopedDevice(device), wp.ScopedStream(self.ws):
            self.m = mjw.put_model(m, batch_sizes={f: N for f in CHAMPS})
            self.d = mjw.make_data(m, nworld=N, nconmax=nconmax, njmax=njmax)
            self.dk = mjw.make_data(m, nworld=N, nconmax=1, njmax=1)
        self.naconmax = N * nconmax
        self.njmax = njmax
        T = lambda x, dt=torch.float64: torch.as_tensor(np.asarray(x), dtype=dt, device=self.dev)
        I = lambda x: wp.array(np.asarray(x, np.int32), dtype=int, device=device)
        F = lambda x: wp.array(np.asarray(x, np.float32), dtype=float, device=device)
        self.qadr, self.dadr = T(R.qadr, torch.long), T(R.dadr, torch.long)
        self.hq, self.rf_idx = T(R.hq, torch.long), T(R.rf_idx, torch.long)
        self.nh = len(R.hq)
        self.k_args = [I(R.qadr), I(R.dadr), I(R.act29), I(R.hq), I(R.hd), I(R.hact), F(R.kp15), F(R.kd15),
                       F(ARM_KP), F(ARM_KD), F(ARM_TAU)]
        self.tgt15 = torch.zeros(N, 15, dtype=torch.float32, device=self.dev)
        self.tgta = torch.zeros(N, 14, dtype=torch.float32, device=self.dev)
        self.fing = torch.zeros(N, self.nh, dtype=torch.float32, device=self.dev)
        self.w_tgt15, self.w_tgta, self.w_fing = (wp.from_torch(x) for x in (self.tgt15, self.tgta, self.fing))
        # vues torch des données Warp
        d, dk = self.d, self.dk
        self.qpos, self.qvel = wp.to_torch(d.qpos), wp.to_torch(d.qvel)
        self.sens = wp.to_torch(d.sensordata)
        self.xpos, self.xmat = wp.to_torch(d.xpos), wp.to_torch(d.xmat)
        self.site_xpos = wp.to_torch(d.site_xpos)
        self.kq = wp.to_torch(dk.qpos)
        self.kanch, self.kaxis = wp.to_torch(dk.xanchor), wp.to_torch(dk.xaxis)
        self.ksite, self.ksmat = wp.to_torch(dk.site_xpos), wp.to_torch(dk.site_xmat)
        self.mfields = {f: wp.to_torch(getattr(self.m, f)) for f in CHAMPS}
        # constantes contrôleur
        c = R.c
        self.q0_15 = T(R.q0_15)
        self.q0 = T(R.q0)
        self.arm_q = T(R.arm_r_q, torch.long)
        self.arm_jid = T([m.joint(n).id for n in JOINTS29[22:29]], torch.long)
        self.lo, self.hi = T(R.arm_r_lo), T(R.arm_r_hi)
        self.rng7 = T(R.rng7)
        self.vmax7 = T(R.vmax7)
        self.cmd_scale = T(c["cmd_scale"])
        self.c = c
        self.palm = R.palm
        self.gyro = R.gyro
        self.hb, self.door_b = m.body("handle").id, m.body("door_leaf").id
        self.hqa, self.dqa = self.gab.info["handle_q"], self.gab.info["door_q"]
        self.closed = T(R.CLOSED)
        g = gr00t_dir()
        self.bal = PolitiqueTorch(os.path.join(g, "policy", "GR00T-WholeBodyControl-Balance.onnx"), self.dev)
        self.walk = PolitiqueTorch(os.path.join(g, "policy", "GR00T-WholeBodyControl-Walk.onnx"), self.dev)
        self.graphe = None
        self.use_graph = graphe
        self.trace = None             # liste -> relevé tous les 5 pas (diagnostic)
        if verbose:
            print(f"[env_warp] N={N} modèle prêt en {time.time() - t0:.1f} s", flush=True)

    # -------------------------------------------------------------------------- physique (10 sous-pas)
    def _substeps(self):
        d = self.d
        for _ in range(SUB):
            wp.launch(_pd, dim=(self.N, 29 + self.nh),
                      inputs=[d.qpos, d.qvel, d.qfrc_bias, *self.k_args, self.w_tgt15, self.w_tgta, self.w_fing],
                      outputs=[d.ctrl])
            mjw.step(self.m, d)

    def _physique(self):
        with wp.ScopedDevice(str(self.dev)), wp.ScopedStream(self.ws):
            if not self.use_graph:
                self._substeps()
                return
            if self.graphe is None:
                self._substeps()                      # chargement des noyaux avant capture
                with wp.ScopedCapture() as cap:
                    self._substeps()
                self.graphe = cap.graph
                self._graph_done_once = True
                return
            wp.capture_launch(self.graphe)

    # -------------------------------------------------------------------------- IK en lot
    def _ik(self, pos, rot, w_rot, iters=12):
        N = self.N
        with wp.ScopedDevice(str(self.dev)), wp.ScopedStream(self.ws):
            self.kq.copy_(self.qpos)
            q = self.qpos[:, self.arm_q].double()
            qt = _mat2quat(rot)
            active = torch.ones(N, dtype=torch.bool, device=self.dev)
            err = torch.zeros(N, dtype=torch.float64, device=self.dev)
            rest = torch.as_tensor(REST_IK, device=self.dev)
            eye = 0.02 * torch.eye(6, dtype=torch.float64, device=self.dev)
            for _ in range(iters):
                self.kq[:, self.arm_q] = q.float()
                mjw.kinematics(self.m, self.dk)
                sp = self.ksite[:, self.palm].double()
                e_p = pos - sp
                qc = _mat2quat(self.ksmat[:, self.palm].double())
                qcn = qc * torch.tensor([1.0, -1, -1, -1], dtype=torch.float64, device=self.dev)
                e_r = _quat2vel(_qmul(qt, qcn))
                ax = self.kaxis[:, self.arm_jid].double()            # (N,7,3)
                an = self.kanch[:, self.arm_jid].double()
                jp = torch.linalg.cross(ax, sp[:, None, :] - an).transpose(1, 2)   # (N,3,7)
                jr = ax.transpose(1, 2)
                J = torch.cat([jp, w_rot[:, None, None] * jr], 1)                 # (N,6,7)
                e = torch.cat([e_p, w_rot[:, None] * e_r], 1)
                A = J @ J.transpose(1, 2) + eye
                dq = (J.transpose(1, 2) @ torch.linalg.solve(A, e[..., None]))[..., 0]
                dq = dq + 0.02 * (rest - q) * 0.1
                qn = torch.minimum(torch.maximum(q + dq.clamp(-0.3, 0.3), self.lo), self.hi)
                enp = torch.linalg.vector_norm(e_p, dim=1)
                err = torch.where(active, enp, err)
                q = torch.where(active[:, None], qn, q)
                active = active & ~((enp < 0.002) & (torch.linalg.vector_norm(e_r, dim=1) < 0.02))
                # (pas de sortie anticipée globale : une synchronisation coûterait plus qu'une itération)
        return q, err

    def _set_arm(self, q, mask, arm):
        q = torch.minimum(torch.maximum(q, self.lo), self.hi)
        prev = arm[:, 13]
        lim = V_LACET_POIGNET * DT_CMD
        q = q.clone()
        q[:, 6] = prev + (q[:, 6] - prev).clamp(-lim, lim)
        arm[:, 7:] = torch.where(mask[:, None], q, arm[:, 7:])

    # -------------------------------------------------------------------------- épisodes
    def charger_portes(self, portes):
        """Champs de la porte de chaque monde (len(portes) == N)."""
        assert len(portes) == self.N
        par = [self.gab.champs(p) for p in portes]
        for f in CHAMPS:
            arr = np.stack([c[f] for c in par])
            dst = self.mfields[f]
            dst.copy_(torch.as_tensor(arr.reshape(dst.shape), dtype=dst.dtype))

    def jouer(self, portes, params, graines, t_portes=None):
        N, dev = self.N, self.dev
        n_real = len(portes)
        assert n_real == len(params) == len(graines) and 0 < n_real <= N
        portes, params, graines = list(portes), list(params), list(graines)
        while len(portes) < N:                      # remplissage : copies du dernier épisode (ignorées)
            portes.append(portes[-1]); params.append(params[-1]); graines.append(graines[-1])
        t0 = time.time()
        self.charger_portes(portes)
        t_build = time.time() - t0
        P = lambda name: torch.tensor([getattr(p, name) for p in params], dtype=torch.float64, device=dev)
        R = self.R
        # placement (même tirage aléatoire que sequence.episode)
        qpos0 = np.tile(self.mjm.qpos0, (N, 1))
        for i, (porte, prm, sd) in enumerate(zip(portes, params, graines)):
            rng = np.random.default_rng(sd)
            y_grip = porte.hinge_y - porte.width + 0.065 + prm.gy
            x = porte.door_x - STANDOFF_X + prm.stand_x + rng.normal(0, 0.02)
            y = y_grip + STANDOFF_Y + prm.stand_y + rng.normal(0, 0.02)
            yaw = float(rng.normal(0, 0.02))
            qpos0[i, :3] = [x, y, R.home_z + 0.02]
            qpos0[i, 3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            qpos0[i, R.qadr] = R.q0
            qpos0[i, R.qadr[15:]] = ARMS_DOWN
        with wp.ScopedDevice(str(dev)), wp.ScopedStream(self.ws), torch.cuda.stream(self.ts):
            mjw.reset_data(self.m, self.d)
            self.qpos.copy_(torch.as_tensor(qpos0, dtype=torch.float32))
            mjw.forward(self.m, self.d)
            res = self._boucle(portes, params, P)
        torch.cuda.synchronize()
        out = []
        for i in range(n_real):
            r = {k: (v[i] if k in ("marge", "vit") else v[i].item()) for k, v in res.items()}
            out.append(self._resultat(r, portes[i]))
        self.t_build, self.t_total = t_build, time.time() - t0
        return out

    def _boucle(self, portes, params, P):
        N, dev = self.N, self.dev
        durs = np.array([[1.0, p.t_reach, p.t_desc, p.t_close, p.t_press, p.t_push, 1.0] for p in params])
        bounds_np = np.concatenate([np.zeros((N, 1)), np.cumsum(durs, 1)], 1)
        n_steps = np.array([int(round(b[-1] / 0.02)) for b in bounds_np])
        bounds = torch.as_tensor(bounds_np, device=dev)
        durs_t = torch.as_tensor(durs, device=dev)
        nstep_t = torch.as_tensor(n_steps, device=dev)
        gap = torch.tensor([p.lever_gap for p in portes], dtype=torch.float64, device=dev)
        g_loc = torch.stack([P("gx"), P("gy"), P("gz")], 1)
        Rg = torch.as_tensor(R_TOP, device=dev) @ _rot("y", P("pitch")) @ _rot("z", P("yaw"))
        pre = torch.stack([P("pre_dx"), torch.zeros(N, dtype=torch.float64, device=dev), P("pre_h")], 1)
        pre_grip, grip, press, press_over = P("pre_grip"), P("grip"), P("press"), P("press_over")
        lead, vx, w_rot = P("lead"), P("vx"), P("w_rot")
        z3 = torch.zeros(N, dtype=torch.float64, device=dev)
        ez = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
        # état contrôleur
        arm = torch.as_tensor(ARMS_DOWN, device=dev).repeat(N, 1)
        act = torch.zeros(N, 15, dtype=torch.float32, device=dev)
        hist = torch.zeros(N, 6, 86, dtype=torch.float32, device=dev)
        palm_start = torch.zeros(N, 3, dtype=torch.float64, device=dev)
        has_start = torch.zeros(N, dtype=torch.bool, device=dev)
        c = self.c
        # métriques
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        fell = torch.zeros(N, dtype=torch.bool, device=dev)
        mh = torch.zeros(N, dtype=torch.float64, device=dev)
        md = torch.zeros_like(mh); mt = torch.zeros_like(mh); ike = torch.zeros_like(mh); fd = torch.zeros_like(mh)
        t_unl = torch.full((N,), -1.0, dtype=torch.float64, device=dev)
        marge = torch.full((N, 7), 9.0, dtype=torch.float64, device=dev)
        vit = torch.zeros(N, 7, dtype=torch.float64, device=dev)
        bad = torch.zeros(N, dtype=torch.bool, device=dev)
        n_max = int(n_steps.max())
        self.max_nacon = 0
        for k in range(n_max):
            t = k * 0.02
            ph = ((bounds <= t).sum(1) - 1).clamp(0, 6)
            b0 = bounds.gather(1, ph[:, None])[:, 0]
            du = durs_t.gather(1, ph[:, None])[:, 0]
            a = (t - b0) / du
            s = 0.5 - 0.5 * torch.cos(np.pi * a.clamp(0.0, 1.0))
            qp = self.qpos.double()
            Rd = self.xmat[:, self.door_b].double()
            org = self.xpos[:, self.hb].double() + (Rd @ torch.stack([-gap, z3, z3], 1)[..., None])[..., 0]
            # repère béquille à angle 0 -> point de prise
            p_grip = org + (Rd @ g_loc[..., None])[..., 0]
            rot0 = Rd @ Rg
            p_pre = p_grip + pre
            # press : béquille à press*s ; push : béquille à press
            ang_pr = torch.where(ph == 4, press * s, press)
            Rh2 = Rd @ _rot("x", -ang_pr)
            gsh = g_loc - (torch.where(ph == 4, press_over * s, press_over))[:, None] * ez
            p_h2 = org + (Rh2 @ gsh[..., None])[..., 0]
            rot_h2 = Rh2 @ Rg
            # push : rotation d'avance autour de la charnière
            Rz = _rot("z", lead * torch.clamp(a * 4, max=1.0))
            hinge = self.xpos[:, self.door_b].double()
            p_push = hinge + (Rz @ (p_h2 - hinge)[..., None])[..., 0]
            rot_push = Rz @ rot_h2
            # palm_start au premier pas de reach
            first = (ph == 1) & ~has_start
            palm_start = torch.where(first[:, None], self.site_xpos[:, self.palm].double(), palm_start)
            has_start = has_start | first
            # cibles par phase
            pos = torch.where((ph == 1)[:, None], palm_start * (1 - s)[:, None] + p_pre * s[:, None], p_grip)
            pos = torch.where((ph == 2)[:, None], p_pre * (1 - s)[:, None] + p_grip * s[:, None], pos)
            pos = torch.where((ph == 4)[:, None], p_h2, pos)
            pos = torch.where((ph == 5)[:, None], p_push, pos)
            rot = torch.where((ph == 4)[:, None, None], rot_h2, rot0)
            rot = torch.where((ph == 5)[:, None, None], rot_push, rot)
            g = torch.zeros(N, dtype=torch.float64, device=dev)
            g = torch.where(ph == 1, pre_grip * s, g)
            g = torch.where(ph == 2, pre_grip, g)
            g = torch.where(ph == 3, pre_grip + (grip - pre_grip) * s, g)
            g = torch.where((ph == 4) | (ph == 5), grip, g)
            g = torch.where(ph == 6, grip * (1 - s), g)
            cmd0 = torch.where(ph == 5, vx * torch.clamp(a * 3, max=1.0), z3)
            tgt_mask = (ph >= 1) & (ph <= 5)
            if bool(tgt_mask.any()):
                q, err = self._ik(pos, rot, w_rot)
                self._set_arm(q, tgt_mask, arm)
                upd = alive & ((ph == 4) | (ph == 5))
                ike = torch.where(upd, torch.maximum(ike, err), ike)
            rel = (ph == 6) & (a > 0.4)
            if bool(rel.any()):
                blend = arm[:, 7:] * 0.97 + 0.03 * torch.as_tensor(ARM_REL, device=dev)
                self._set_arm(blend, rel, arm)
            # politique GR00T (obs comme Robot._policy)
            o = torch.zeros(N, 86, dtype=torch.float64, device=dev)
            o[:, 0] = cmd0 * self.cmd_scale[0]
            o[:, 3] = c["height_cmd"]
            o[:, 4:7] = torch.as_tensor(c["rpy_cmd"], dtype=torch.float64, device=dev)
            o[:, 7:10] = self.sens[:, self.gyro:self.gyro + 3].double() * c["ang_vel_scale"]
            o[:, 10:13] = _grav_body(qp[:, 3:7])
            o[:, 13:42] = (qp[:, self.qadr] - self.q0) * c["dof_pos_scale"]
            o[:, 42:71] = self.qvel[:, self.dadr].double() * c["dof_vel_scale"]
            o[:, 71:86] = act.double()
            hist = torch.cat([hist[:, 1:], o.float()[:, None]], 1)
            x = hist.reshape(N, -1)
            walk = cmd0.abs() > 0.05
            out = torch.where(walk[:, None], self.walk(x), self.bal(x))
            act = out
            self.tgt15.copy_((out.double() * c["action_scale"] + self.q0_15).float())
            self.tgta.copy_(arm.float())
            fing = torch.zeros(N, self.nh, dtype=torch.float64, device=dev)
            fing[:, self.rf_idx] = g[:, None] * self.closed
            self.fing.copy_(fing.float())
            self._physique()
            # métriques (après le pas, comme sur CPU)
            qp = self.qpos.double()
            if self.trace is not None and k % 5 == 0:
                self.trace.append(dict(t=round(t, 2), ph=ph.cpu().numpy(), ha=torch.rad2deg(qp[:, self.hqa]).cpu().numpy(),
                                       da=torch.rad2deg(qp[:, self.dqa]).cpu().numpy(), pelvis=qp[:, :3].cpu().numpy(),
                                       err=(self.site_xpos[:, self.palm].double() - pos).cpu().numpy(),
                                       arm=qp[:, self.arm_q].cpu().numpy(), tgt=arm[:, 7:].cpu().numpy()))
            qv = self.qvel.double()
            live = alive & (k < nstep_t)
            q7 = qp[:, self.arm_q]
            marge = torch.where(live[:, None], torch.minimum(marge, torch.minimum(q7 - self.rng7[:, 0], self.rng7[:, 1] - q7)), marge)
            vit = torch.where(live[:, None], torch.maximum(vit, qv[:, self.dadr[22:29]].abs() / self.vmax7), vit)
            ha = torch.rad2deg(qp[:, self.hqa])
            da = torch.rad2deg(qp[:, self.dqa])
            mh = torch.where(live, torch.maximum(mh, ha), mh)
            md = torch.where(live, torch.maximum(md, da), md)
            t_unl = torch.where(live & (da > 2.0) & (t_unl < 0), torch.full_like(t_unl, round(t, 2)), t_unl)
            gb = _grav_body(qp[:, 3:7])
            tilt = torch.rad2deg(torch.arccos((-gb[:, 2]).clamp(-1, 1)))
            mt = torch.where(live, torch.maximum(mt, tilt), mt)
            fd = torch.where(live, da, fd)
            nan = ~torch.isfinite(qp).all(1)
            bad = bad | (live & nan)
            f_now = live & ((qp[:, 2] < 0.5) | (gb[:, 2] > -0.6) | nan)
            fell = fell | f_now
            alive = alive & ~f_now
            if k % 50 == 0:
                self.max_nacon = max(self.max_nacon, int(wp.to_torch(self.d.nacon)[0].item()))
        return dict(fell=fell, max_handle_deg=mh, max_door_deg=md, max_tilt_deg=mt, ik_err_max=ike,
                    t_unlatch=t_unl, final_door_deg=fd, marge=marge, vit=vit, bad=bad,
                    sim_s=torch.as_tensor(n_steps * 0.02))

    def _resultat(self, r, porte):
        if r["bad"]:
            return -100.0, dict(fell=True, success=False, max_handle_deg=0.0, max_door_deg=0.0, err="nan")
        res = dict(fell=bool(r["fell"]), max_handle_deg=round(r["max_handle_deg"], 1),
                   max_door_deg=round(r["max_door_deg"], 1), unlatched=r["t_unlatch"] >= 0,
                   max_tilt_deg=round(r["max_tilt_deg"], 1), ik_err_max=round(r["ik_err_max"], 3),
                   t_unlatch=round(r["t_unlatch"], 2) if r["t_unlatch"] >= 0 else None)
        res["final_door_deg"] = round(r["final_door_deg"], 1)
        res["success"] = bool(not res["fell"] and res["max_door_deg"] >= OPEN_OK_DEG)
        res["handle_unlock_deg"] = round(float(np.degrees(porte.angle_deverrouillage)), 1)
        res["sim_s"] = round(float(r["sim_s"]), 1)
        marge = r["marge"].cpu().numpy()
        vit = r["vit"].cpu().numpy()
        res["marge_min_deg"] = float(np.degrees(marge).min())
        res["vit_frac_max"] = float(vit.max())
        return score_v3(res, SimpleNamespace(marge_min=marge, vit_frac=vit)), res

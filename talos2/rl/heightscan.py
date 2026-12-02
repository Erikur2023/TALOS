"""Scan de hauteurs egocentrique pour la politique Go1 (TALOS) : grille 9 x 5 points (-0,4..+1,2 m devant, +-0,4 m
de cote, pas 0,2 m) dans le repere du tronc (lacet seul), hauteur du sol relative a celle sous le robot, bornee a +-0,4 m.
Les hauteurs sont lues directement dans le heightfield du modele (bilinaire, JAX) : en entrainement c'est une carte
'oracle' + bruit uniforme ; au deploiement elle sera remplacee par la carte de hauteurs du LiDAR 3D.
Les observations 'state' ET 'privileged_state' recoivent le scan (concatene a la fin).
Le nombre d'observations change : on ne peut pas reprendre un checkpoint sans scan (entrainement depuis zero)."""
import numpy as np
import jax
import jax.numpy as jp

XS = np.arange(-0.4, 1.21, 0.2)
YS = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])
CLIP = 0.4
NOISE = 0.02
N_SCAN = len(XS) * len(YS)


def grid_offsets():
    gx, gy = np.meshgrid(XS, YS, indexing="ij")
    return gx.ravel(), gy.ravel()


def make_height_fn(m):
    """Fonction (x, y) -> altitude monde, pour le premier heightfield du modele MuJoCo m."""
    nrow, ncol = int(m.hfield_nrow[0]), int(m.hfield_ncol[0])
    data = jp.asarray(np.asarray(m.hfield_data[:nrow * ncol]).reshape(nrow, ncol), jp.float32)
    rx, ry, rz = [float(v) for v in m.hfield_size[0][:3]]
    import mujoco
    gid = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD][0]
    gx, gy, gz = [float(v) for v in m.geom_pos[gid]]

    def height(x, y):
        u = jp.clip((x - gx + rx) / (2 * rx) * (ncol - 1), 0.0, ncol - 1.001)
        v = jp.clip((y - gy + ry) / (2 * ry) * (nrow - 1), 0.0, nrow - 1.001)
        i0, j0 = jp.floor(v).astype(int), jp.floor(u).astype(int)
        fv, fu = v - i0, u - j0
        h = (data[i0, j0] * (1 - fu) * (1 - fv) + data[i0, j0 + 1] * fu * (1 - fv)
             + data[i0 + 1, j0] * (1 - fu) * fv + data[i0 + 1, j0 + 1] * fu * fv)
        return gz + rz * h
    return height


def scan(height, xy, yaw, key=None):
    ox, oy = grid_offsets()
    c, s = jp.cos(yaw), jp.sin(yaw)
    px = xy[0] + c * ox - s * oy
    py = xy[1] + s * ox + c * oy
    h = height(px, py) - height(xy[0], xy[1])
    h = jp.clip(h, -CLIP, CLIP)
    if key is not None:
        h = jp.clip(h + (2 * jax.random.uniform(key, h.shape) - 1) * NOISE, -CLIP, CLIP)
    return h


def apply_heightscan(env):
    """Ajoute le scan aux observations de l'environnement Playground Go1 (patch d'instance de reset/step)."""
    height = make_height_fn(env._mj_model)
    reset0, step0 = env.reset, env.step

    def add(state, key):
        q = state.data.qpos
        w, x, y, z = q[3], q[4], q[5], q[6]
        yaw = jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        sc = scan(height, q[:2], yaw, key)
        obs = {k: jp.concatenate([v, sc]) for k, v in state.obs.items()}
        return state.replace(obs=obs)

    def reset(rng):
        s = reset0(rng)
        return add(s, jax.random.fold_in(rng, 7))

    def step(state, action):
        s = step0(state, action)
        k = jax.random.fold_in(s.info["rng"], 11)
        return add(s, k)
    env.reset, env.step = reset, step
    return env

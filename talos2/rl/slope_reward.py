"""Couts de base 'relatifs a la pente' pour Go1 Joystick (MuJoCo Playground) sur heightfield.

Probleme : Playground calcule  orientation = -5*||z_torse[:2]||^2  (repere MONDE), lin_vel_z = vz^2, ang_vel_xy = wx^2+wy^2.
Sur une pente de 20 deg un robot parfaitement aligne sur le sol paye sin^2(20)*5 = -0.58 / pas : on le paye pour rester
a plat, donc pour ne pas suivre la pente.

Ici, la normale locale du sol n est lue dans le heightfield de l'env (celui qu'applique terrain.apply : hfield_data,
hfield_size, geom_pos) par interpolation bilineaire a la position xy de la base + differences finies centrees
(pas = 2 cellules par defaut, lisse les blocs d'eboulis). Puis, avec z = axe z du torse (monde), v = vitesse lineaire
monde, w = vitesse angulaire monde :
    orientation = 1 - (z.n)^2          (= ||z_perp||^2 ; = z_x^2+z_y^2 sur sol plat, 0 si z = n)
    lin_vel_z   = (v.n)^2              (= vz^2 sur sol plat)
    ang_vel_xy  = ||w||^2 - (w.n)^2    (= wx^2+wy^2 sur sol plat)
Tout est JAX pur (jit / vmap / grad OK). Les echelles (-5, -0.5, -0.05) du cfg restent appliquees par Playground :
seules les valeurs brutes des 3 couts changent.
Limites : la normale est celle du terrain sous la BASE (pas sous les pieds) ; hfield suppose non tourne (quat identite,
comme dans notre scene) ; hors du hfield les coordonnees sont clampees (bord).

--- Branchement dans rl/train.py (NON applique ; 3 lignes + passage de l'argument) ---------------------------------
  1) apres  ap.add_argument("--no-shaping", ...) :
         ap.add_argument("--slope-reward", action="store_true", help="couts orientation/vitesse relatifs a la pente")
  2) signature de make_env :  def make_env(..., push=None, slope=False):
  3) juste avant  return nan_guard(env)  dans make_env :
         if slope: from slope_reward import apply_slope_relative_rewards; apply_slope_relative_rewards(env)
     et passer  slope=a.slope_reward  aux deux appels make_env (env et eval_env) dans main.
  Appliquer apres terrain.apply (le hfield doit deja etre celui d'entrainement) : c'est le cas a cet endroit.
  La fonction de recompense change : ne pas comparer les 'reward' bruts avec un run non-slope.
"""
import jax.numpy as jp
import numpy as np


def make_ground_normal_fn(hfield_data, nrow, ncol, rx, ry, zscale, z0=0.0, x0=0.0, y0=0.0, eps=None):
    """-> (height(xy), normal(xy)) ; hfield_data normalise 0..1, ligne = y, colonne = x, grille [-rx,rx]x[-ry,ry]
    (pixels aux coins, convention MuJoCo), altitude = z0 + zscale*data."""
    H = jp.asarray(np.asarray(hfield_data, dtype=np.float32).reshape(nrow, ncol)) * zscale + z0
    dx, dy = 2.0 * rx / (ncol - 1), 2.0 * ry / (nrow - 1)
    e = float(eps) if eps is not None else 2.0 * max(dx, dy)

    def height(xy):
        u = jp.clip((xy[0] - x0 + rx) / dx, 0.0, ncol - 1.0)
        v = jp.clip((xy[1] - y0 + ry) / dy, 0.0, nrow - 1.0)
        i0 = jp.clip(jp.floor(u).astype(int), 0, ncol - 2)
        j0 = jp.clip(jp.floor(v).astype(int), 0, nrow - 2)
        fu, fv = u - i0, v - j0
        return ((1 - fv) * ((1 - fu) * H[j0, i0] + fu * H[j0, i0 + 1])
                + fv * ((1 - fu) * H[j0 + 1, i0] + fu * H[j0 + 1, i0 + 1]))

    def normal(xy):
        ex, ey = jp.array([e, 0.0]), jp.array([0.0, e])
        gx = (height(xy + ex) - height(xy - ex)) / (2 * e)
        gy = (height(xy + ey) - height(xy - ey)) / (2 * e)
        n = jp.array([-gx, -gy, 1.0])
        return n / jp.linalg.norm(n)

    return height, normal


def slope_relative_costs(z, v, w, n):
    """z: axe z du torse (monde), v/w: vitesses lineaire/angulaire monde, n: normale du sol (unitaires)."""
    zn = jp.dot(z, n)
    return {"orientation": jp.maximum(1.0 - zn * zn, 0.0),
            "lin_vel_z": jp.square(jp.dot(v, n)),
            "ang_vel_xy": jp.maximum(jp.dot(w, w) - jp.square(jp.dot(w, n)), 0.0)}


def apply_slope_relative_rewards(env, eps=None):
    """Monkeypatch env._get_reward (appele par reset/step de Joystick) : remplace les 3 couts. Retourne env."""
    import mujoco
    m = env._mj_model
    gid = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD]
    if not gid:
        return env                                              # terrain sans hfield : rien a faire
    g = gid[0]
    h = int(m.geom_dataid[g])
    nrow, ncol = int(m.hfield_nrow[h]), int(m.hfield_ncol[h])
    adr = int(m.hfield_adr[h])
    _, normal = make_ground_normal_fn(m.hfield_data[adr:adr + nrow * ncol], nrow, ncol,
                                      float(m.hfield_size[h][0]), float(m.hfield_size[h][1]), float(m.hfield_size[h][2]),
                                      float(m.geom_pos[g][2]), float(m.geom_pos[g][0]), float(m.geom_pos[g][1]), eps)
    orig = env._get_reward

    def _get_reward(data, action, info, metrics, done, first_contact, contact):
        r = dict(orig(data, action, info, metrics, done, first_contact, contact))
        n = normal(data.qpos[:2])                               # qpos[:3] = position de la base (joint libre)
        r.update(slope_relative_costs(env.get_upvector(data), env.get_global_linvel(data),
                                      env.get_global_angvel(data), n))
        return r
    env._get_reward = _get_reward
    return env

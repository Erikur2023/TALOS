"""Tuiles d'entrainement extraites du VRAI relief de mission (talos2.world.World), pour remplacer/completer rl/terrain.py.

Sortie compatible avec terrain.apply : tableau float64 (N, N) = (256, 256), metres, h[i, j] avec i = y, j = x,
hfield 20 x 20 m centre sur l'origine, h(0,0) = 0 (zone de depart plate de rayon 1,5 m, comme T.make).

Principe :
  - fenetres de `tile_m` metres tirees au hasard dans World(seed).height (grille 1 m) sur de nombreuses seeds
    (defaut 200..260 ; les seeds 100..116 sont reservees a l'evaluation -> ValueError) ;
  - sur-echantillonnage cubique 1 m -> 20/side*... m/pixel (78 mm), + rugosite fine (bruit lisse, correlation ~0,25 m) ;
  - chaque tuile : moyenne retiree, puis fondu vers 0 sur ~2 m au bord (pas de falaise aux jointures ; pentes un peu
    reduites pres des bords) ;
  - `slope_gain` multiplie le relief (1.0 = pentes de mission preservees : mediane ~10 deg, p99 ~40 deg mesures ; ne pas depasser ~1.5,
    a 4 la mediane passe a 33 deg) ;
  - friction : carte 'boue' du World (mud) sur-echantillonnee -> coefficient (1 = normal, mud_mu = boue).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy.ndimage import zoom, gaussian_filter

N, SIZE = 256, 20.0
EVAL_SEEDS = tuple(range(100, 117))
DEFAULT_SEEDS = tuple(range(200, 261))


def _check_seeds(seeds):
    bad = sorted(set(int(s) for s in seeds) & set(EVAL_SEEDS))
    if bad:
        raise ValueError("seeds d'evaluation interdites a l'entrainement : %s" % bad)


def _taper(n, edge_px):
    t = np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / max(edge_px, 1), 0, 1)
    t = t * t * (3 - 2 * t)
    return np.outer(t, t)


def make_from_missions(seed=0, n_tiles=24, tile_m=10.0, seeds=DEFAULT_SEEDS, slope_gain=1.0, rough=0.03,
                       mud_mu=0.4, world_size=300, return_friction=False):
    """-> h (N, N) metres ; si return_friction : (h, mu) avec mu (N, N) float32 dans [mud_mu, 1]."""
    from talos2.world import World
    _check_seeds(seeds)
    rng = np.random.default_rng(seed)
    side = int(round(SIZE / tile_m))
    cell = N // side
    seeds = list(seeds)
    # pool de n_tiles fenetres : seed tiree, fenetre tiree (hors bordure de 5 m), sans cache global -> World par seed utile
    pool, cache = [], {}
    for _ in range(n_tiles):
        s = int(rng.choice(seeds))
        if s not in cache:
            w = World(seed=s, size=world_size, res=1.0)
            cache[s] = (w.height, w.mud)
        H, M = cache[s]
        k = int(tile_m)
        i0, j0 = rng.integers(5, H.shape[0] - k - 5, 2)
        pool.append((H[i0:i0 + k, j0:j0 + k], M[i0:i0 + k, j0:j0 + k].astype(float)))
    h = np.zeros((N, N))
    mu = np.ones((N, N), np.float32)
    tp = _taper(cell, int(2.0 / (SIZE / N)))
    for a in range(side):
        for b in range(side):
            hh, mm = pool[int(rng.integers(len(pool)))]
            if rng.random() < 0.5: hh, mm = hh[::-1], mm[::-1]
            if rng.random() < 0.5: hh, mm = hh[:, ::-1], mm[:, ::-1]
            f = cell / hh.shape[0]
            t = zoom(hh, f, order=3, mode="nearest")[:cell, :cell]
            t = (t - t.mean()) * slope_gain
            h[a * cell:(a + 1) * cell, b * cell:(b + 1) * cell] = t * tp
            mu[a * cell:(a + 1) * cell, b * cell:(b + 1) * cell] = 1 - (1 - mud_mu) * (zoom(mm, f, order=1, mode="nearest")[:cell, :cell] > 0.5)
    if rough > 0:
        r = gaussian_filter(rng.standard_normal((N, N)), 0.25 / (SIZE / N))
        h += rough * r / (r.std() + 1e-9) * 0.5
    c = (np.arange(N) + 0.5) / N * SIZE - SIZE / 2
    X, Y = np.meshgrid(c, c)
    h = h * np.clip((np.hypot(X, Y) - 1.5) / 1.5, 0, 1)
    return (h, mu) if return_friction else h


def apply_friction(env, mu):
    """Optionnel : fixe la friction du heightfield a la valeur moyenne ponderee (MuJoCo n'a qu'un mu par geom).
    Garde simple : mu moyen sur la carte. (Une vraie carte spatiale demanderait plusieurs geoms.)"""
    import mujoco
    from mujoco import mjx
    m = env._mj_model
    for i in range(m.ngeom):
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD:
            m.geom_friction[i][0] *= float(mu.mean())
    env._mjx_model = mjx.put_model(m)


def slopes_deg(h, res=SIZE / N):
    gy, gx = np.gradient(h, res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def preview(path, seed=0, **kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h, mu = make_from_missions(seed, return_friction=True, **kw)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    im = ax[0].imshow(h, origin="lower", extent=[-10, 10, -10, 10], cmap="gist_earth"); ax[0].set_title("hauteur (m)"); plt.colorbar(im, ax=ax[0])
    im = ax[1].imshow(slopes_deg(h), origin="lower", extent=[-10, 10, -10, 10], cmap="magma"); ax[1].set_title("pente (deg)"); plt.colorbar(im, ax=ax[1])
    im = ax[2].imshow(mu, origin="lower", extent=[-10, 10, -10, 10], cmap="Blues", vmin=0, vmax=1); ax[2].set_title("friction (boue = faible)"); plt.colorbar(im, ax=ax[2])
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close()
    return path


if __name__ == "__main__":
    import os
    os.makedirs("results/rl", exist_ok=True)
    print(preview("results/rl/mission_tiles_preview.png", slope_gain=1.0))

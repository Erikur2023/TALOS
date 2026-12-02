"""Chirurgie de reseau : ajoute N entrees (scan de hauteurs) a une politique Brax PPO existante, poids NULS pour les
nouvelles entrees -> au depart la politique se comporte EXACTEMENT comme l'originale, puis PPO apprend a utiliser le scan.
  python expand_obs.py go1_terrain_ua_v5e go1_v5e_hs0 [45]
Normaliseur : moyenne 0, ecart-type 0,07 m pour les nouvelles entrees (ordre de grandeur mesure sur go1_hs_a)."""
import os, pickle, sys
import numpy as np
import jax

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "rl")


def expand(params, n, sigma=0.07):
    norm, pol, val = params
    count = float(np.asarray(norm.count))
    f = lambda d, v: {k: np.concatenate([np.asarray(x), np.full(n, v, np.float32)]) for k, x in d.items()}
    norm2 = norm.replace(mean=f(norm.mean, 0.0), std=f(norm.std, sigma), summed_variance=f(norm.summed_variance, count * sigma ** 2))

    def grow(net):
        net = jax.tree_util.tree_map(np.asarray, net)
        k = net["params"]["hidden_0"]["kernel"]
        net["params"]["hidden_0"]["kernel"] = np.concatenate([k, np.zeros((n, k.shape[1]), k.dtype)])
        return net
    return norm2, grow(pol), grow(val)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 45
    p = pickle.load(open(os.path.join(OUT, src, "params.pkl"), "rb"))
    q = expand(p, n)
    os.makedirs(os.path.join(OUT, dst), exist_ok=True)
    pickle.dump(q, open(os.path.join(OUT, dst, "params.pkl"), "wb"))
    print("ok", jax.tree_util.tree_map(lambda a: getattr(a, "shape", a), q[0].mean), q[1]["params"]["hidden_0"]["kernel"].shape, q[2]["params"]["hidden_0"]["kernel"].shape)

"""Tests CPU : cd rl && JAX_PLATFORMS=cpu python -m pytest test_slope_reward.py -q"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import pytest
pytest.importorskip("jax")   # absent sous Windows : ces tests tournent dans WSL
import numpy as np, jax, jax.numpy as jp
import slope_reward as S

N, SZ = 256, 20.0
Z = jp.array([0.0, 0.0, 1.0])


def plane_fn(deg):
    c = (np.arange(N) / (N - 1) * 2 - 1) * SZ / 2
    X, _ = np.meshgrid(c, c)
    h = np.tan(np.radians(deg)) * X
    lo, hi = h.min(), h.max()
    return S.make_ground_normal_fn(((h - lo) / (hi - lo + 1e-9)).ravel(), N, N, SZ / 2, SZ / 2, hi - lo + 1e-9, lo)


def tilted_z(deg):  # axe z d'un torse aligne sur un plan montant vers +x
    a = np.radians(deg)
    return jp.array([-np.sin(a), 0.0, np.cos(a)])


def test_flat_identical_to_original():
    _, nf = plane_fn(0.0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        z = rng.normal(size=3); z = jp.array(z / np.linalg.norm(z))
        v = jp.array(rng.normal(size=3)); w = jp.array(rng.normal(size=3))
        c = S.slope_relative_costs(z, v, w, nf(jp.array([1.3, -2.1])))
        np.testing.assert_allclose(c["orientation"], jp.sum(z[:2] ** 2), atol=1e-5)
        np.testing.assert_allclose(c["lin_vel_z"], v[2] ** 2, atol=1e-5)
        np.testing.assert_allclose(c["ang_vel_xy"], jp.sum(w[:2] ** 2), atol=1e-5)


def test_20deg_plane_aligned_robot_zero_cost():
    _, n = plane_fn(20.0)
    nn = n(jp.array([2.0, 3.0]))
    np.testing.assert_allclose(nn, tilted_z(20.0), atol=2e-3)
    z = tilted_z(20.0)
    c = S.slope_relative_costs(z, jp.zeros(3), jp.zeros(3), nn)
    assert float(c["orientation"]) < 1e-4
    orig = float(5.0 * jp.sum(z[:2] ** 2))
    assert 0.55 < orig < 0.62, orig                        # ~0.585 = 5*sin^2(20 deg)
    v = jp.array([np.cos(np.radians(20)), 0.0, np.sin(np.radians(20))])   # marche le long de la pente
    assert float(S.slope_relative_costs(z, v, jp.zeros(3), nn)["lin_vel_z"]) < 1e-4
    assert float(v[2] ** 2) > 0.1
    assert float(S.slope_relative_costs(Z, jp.zeros(3), jp.zeros(3), nn)["orientation"]) > 0.1  # a plat sur pente : puni


def test_jit_vmap_grad():
    _, n = plane_fn(20.0)
    f = jax.jit(jax.vmap(lambda xy, z: S.slope_relative_costs(z, jp.zeros(3), jp.ones(3), n(xy))["orientation"]))
    xy = jp.stack([jp.linspace(-5, 5, 64), jp.linspace(5, -5, 64)], 1)
    out = f(xy, jp.tile(tilted_z(20.0), (64, 1)))
    assert out.shape == (64,) and float(jp.abs(out).max()) < 1e-4
    jax.grad(lambda xy: n(xy)[0])(jp.array([0.5, 0.5]))


def test_env_integration():
    """Env Go1 reel (CPU) : hfield pente 20 deg, _get_reward jit + vmap."""
    import pytest
    try:
        from mujoco_playground import registry
        import terrain as T
        env = registry.load("Go1JoystickRoughTerrain")
    except Exception as e:
        pytest.skip("env indisponible: %r" % e)
    T.apply(env, T.slope_plane(20.0))
    orig_r = env._get_reward
    S.apply_slope_relative_rewards(env)
    assert env._get_reward is not orig_r
    s = jax.jit(env.reset)(jax.random.PRNGKey(0))
    a = np.radians(-20.0)                                   # rotation autour de y -> z torse = normale du plan
    qpos = s.data.qpos.at[:2].set(jp.array([3.0, 0.0])).at[3:7].set(jp.array([np.cos(a / 2), 0, np.sin(a / 2), 0]))
    import mujoco.mjx as mjx
    d = mjx.forward(env.mjx_model, s.data.replace(qpos=qpos))
    args = (jp.zeros(env.action_size), s.info, s.metrics, jp.zeros(()), jp.zeros(4), jp.zeros(4))
    new = jax.jit(env._get_reward)(d, *args)
    old = orig_r(d, *args)
    assert abs(float(new["orientation"])) < 2e-3, float(new["orientation"])
    assert abs(float(old["orientation"]) - np.sin(np.radians(20)) ** 2) < 5e-3, float(old["orientation"])
    vm = jax.jit(jax.vmap(lambda dd: env._get_reward(dd, *args)["orientation"]))
    dd = jax.tree_util.tree_map(lambda x: jp.stack([x] * 8), d)
    assert vm(dd).shape == (8,)

"""Verifie que l'env Go2 + scan + trot se construit et que la recompense 'trot' est calculee (CPU)."""
import go2_model; go2_model.use_go2()
import jax, jax.numpy as jp
from train import make_env
env = make_env("Go1JoystickRoughTerrain", "mission", 3, 0, episode_s=50, slope=True, heightscan=True, trot=True)
s = jax.jit(env.reset)(jax.random.PRNGKey(0)); st = jax.jit(env.step)
for i in range(30):
    s = st(s, jp.zeros(12))
print("ok", {k: float(v) for k, v in s.metrics.items() if any(s in k for s in ("trot", "air", "clear", "pace", "feet_height"))})

"""Entraînement PPO GPU pour la traction de porte au bras (G1 + outil + renvoi au sol).

Usage (depuis talos2/, PYTHONPATH=.) :
    python -m talos2.poignee.rl_traction.ppo --iters 300 --nworld 256
Reprise :
    python -m talos2.poignee.rl_traction.ppo --reprendre C:\\talos_shared\\nuit\\poignee\\rl_traction\\latest.pt
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from ..scene import Porte
from .env_cpu_traction import ACT_DIM, ActorCritic, MAX_STEPS, OBS_DIM
from .env_warp_traction import EnvTractionGPU

SHARE_DIR = r"C:\talos_shared\nuit\poignee\rl_traction"
LOCAL_DIR = os.path.join("results", "poignee", "rl_traction")


class RunningMeanStd:
    """Statistiques en ligne pour normaliser les observations sur GPU."""

    def __init__(self, shape: int, device: torch.device):
        self.mean = torch.zeros(shape, dtype=torch.float64, device=device)
        self.var = torch.ones(shape, dtype=torch.float64, device=device)
        self.count = 1e-4

    def update(self, x: torch.Tensor):
        if x.numel() == 0:
            return
        x64 = x.double()
        batch_mean = x64.mean(0)
        batch_var = x64.var(0, unbiased=False)
        batch_count = x64.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot)
        self.mean = new_mean
        self.var = M2 / tot
        self.count = tot

    def sync_to_model(self, model: ActorCritic):
        model.obs_mean.copy_(self.mean.float())
        model.obs_std.copy_(torch.sqrt(self.var.clamp_min(1e-6)).float())


def _sample_doors(rng: np.random.Generator, n: int):
    portes, graines, dists, rdx = [], [], [], []
    for _ in range(n):
        sd = int(rng.integers(0, 1_000_000))  # jamais >= 40_000_000 (réservé éval)
        p = Porte.tirer_varie(np.random.default_rng(sd))
        p.sens, p.cote, p.a_cle = "tirer", "droite", False
        portes.append(p)
        graines.append(int(rng.integers(0, 1_000_000)))
        dists.append(float(rng.uniform(1.40, 1.65)))
        rdx.append(float(rng.uniform(0.50, 0.80)))
    return portes, graines, dists, rdx


def _save_atomic(obj: dict, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--nworld", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=SHARE_DIR)
    ap.add_argument("--local-out", default=LOCAL_DIR)
    ap.add_argument("--reprendre", default=None)
    a = ap.parse_args(argv)

    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda:0")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.local_out, exist_ok=True)

    model = ActorCritic().to(dev)
    with torch.no_grad():
        # Léger a priori de marche en avant (dos à la porte) pour sentir la corde dès l'itér. 0
        model.actor[-1].bias[0] = 0.25
        model.log_std.fill_(-0.6)

    rms = RunningMeanStd(OBS_DIM, dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)

    iter0, total_steps, best_score = 0, 0, -1e9
    hist = []
    if a.reprendre and os.path.exists(a.reprendre):
        ck = torch.load(a.reprendre, map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"])
        rms.mean.copy_(model.obs_mean.double())
        rms.var.copy_((model.obs_std.double()) ** 2)
        rms.count = float(ck.get("rms_count", 1e4))
        iter0 = int(ck.get("iter", -1)) + 1
        total_steps = int(ck.get("total_steps", 0))
        best_score = float(ck.get("best_score", -1e9))
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        print(f"[ppo] repris depuis {a.reprendre} (iter={iter0}, steps={total_steps})", flush=True)

    env = EnvTractionGPU(nworld=a.nworld, device="cuda:0", graphe=True, verbose=True)
    rng = np.random.default_rng(a.seed + 1000 * iter0)
    T = MAX_STEPS
    N = a.nworld

    # Buffers de rollout (T, N, ...)
    obs_buf = torch.zeros((T, N, OBS_DIM), dtype=torch.float32, device=dev)
    act_buf = torch.zeros((T, N, ACT_DIM), dtype=torch.float32, device=dev)
    logp_buf = torch.zeros((T, N), dtype=torch.float32, device=dev)
    rew_buf = torch.zeros((T, N), dtype=torch.float32, device=dev)
    val_buf = torch.zeros((T, N), dtype=torch.float32, device=dev)
    active_buf = torch.zeros((T, N), dtype=torch.bool, device=dev)
    term_buf = torch.zeros((T, N), dtype=torch.bool, device=dev)

    t0 = time.time()
    journal_path = os.path.join(a.out, "journal.jsonl")
    local_journal = os.path.join(a.local_out, "journal.jsonl")

    for it in range(iter0, iter0 + a.iters):
        ti = time.time()
        # Décroissance douce du learning rate
        frac = max(0.1, 1.0 - it / max(1, iter0 + a.iters))
        opt.param_groups[0]["lr"] = a.lr * frac

        portes, graines, dists, rdx = _sample_doors(rng, N)
        obs = env.reset(portes, graines, dists=dists, renvoi_dxs=rdx)

        ep_rew = torch.zeros(N, dtype=torch.float32, device=dev)
        model.eval()
        with torch.no_grad():
            for t in range(T):
                act_mask = env.active.clone()
                active_buf[t] = act_mask
                obs_buf[t] = obs

                mean, val = model(obs)
                std = torch.exp(model.log_std).clamp(0.05, 1.0)
                dist = torch.distributions.Normal(mean, std)
                raw_act = dist.sample()
                logp = dist.log_prob(raw_act).sum(-1)

                act_buf[t] = raw_act
                logp_buf[t] = logp
                val_buf[t] = val

                obs_next, rew, done, info = env.step(raw_act)
                rew_buf[t] = rew
                # Terminal = mort ou crochet lâché (pas la troncature à T)
                term_buf[t] = done & (env.fell | env.hook_lost)
                ep_rew += rew
                obs = obs_next

            # Bootstrap final pour mondes encore actifs à T
            _, next_val = model(obs)
            next_val = torch.where(env.active, next_val, torch.zeros_like(next_val))

        # GAE vectorisé sur les pas actifs
        adv_buf = torch.zeros((T, N), dtype=torch.float32, device=dev)
        last_gae = torch.zeros(N, dtype=torch.float32, device=dev)
        for t in reversed(range(T)):
            if t == T - 1:
                next_nonterm = (~term_buf[t]).float()
                next_v = next_val
            else:
                next_nonterm = ((~term_buf[t]) & active_buf[t + 1]).float()
                next_v = val_buf[t + 1]
            delta = rew_buf[t] + a.gamma * next_v * next_nonterm - val_buf[t]
            last_gae = delta + a.gamma * a.gae_lambda * next_nonterm * last_gae
            adv_buf[t] = torch.where(active_buf[t], last_gae, torch.zeros_like(last_gae))
        ret_buf = adv_buf + val_buf

        # Mise à jour RunningMeanStd sur les transitions actives uniquement
        flat_mask = active_buf.reshape(-1)
        b_obs = obs_buf.reshape(-1, OBS_DIM)[flat_mask]
        b_act = act_buf.reshape(-1, ACT_DIM)[flat_mask]
        b_logp = logp_buf.reshape(-1)[flat_mask]
        b_adv = adv_buf.reshape(-1)[flat_mask]
        b_ret = ret_buf.reshape(-1)[flat_mask]
        b_val = val_buf.reshape(-1)[flat_mask]

        rms.update(b_obs)
        rms.sync_to_model(model)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        n_samples = b_obs.shape[0]
        total_steps += int(n_samples)

        model.train()
        pg_losses, vf_losses, ent_losses = [], [], []
        for _ in range(a.epochs):
            perm = torch.randperm(n_samples, device=dev)
            for start in range(0, n_samples, a.minibatch):
                idx = perm[start:start + a.minibatch]
                mean, new_val = model(b_obs[idx])
                std = torch.exp(model.log_std).clamp(0.05, 1.0)
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(b_act[idx]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()

                ratio = torch.exp(new_logp - b_logp[idx])
                mb_adv = b_adv[idx]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - a.clip_eps, 1.0 + a.clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()

                v_clipped = b_val[idx] + torch.clamp(new_val - b_val[idx], -a.clip_eps, a.clip_eps)
                vf_loss = 0.5 * torch.max((new_val - b_ret[idx]) ** 2, (v_clipped - b_ret[idx]) ** 2).mean()

                loss = pg_loss + 0.5 * vf_loss - a.ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                pg_losses.append(pg_loss.item())
                vf_losses.append(vf_loss.item())
                ent_losses.append(entropy.item())

        # Métriques de l'itération
        rew_mean = float(ep_rew.mean().item())
        succ_rate = float(info["success"].float().mean().item())
        unlatch_rate = float(info["unlatched"].float().mean().item())
        fall_rate = float(info["fell"].float().mean().item())
        hook_lost_rate = float(env.hook_lost.float().mean().item())
        door_mean = float(info["max_door_deg"].mean().item())
        handle_mean = float(info["max_handle_deg"].mean().item())
        ten_mean = float(info["max_tension"].mean().item())
        dt_it = time.time() - ti

        rec = dict(
            iter=it,
            steps=total_steps,
            t_min=round((time.time() - t0) / 60.0, 2),
            rew=round(rew_mean, 2),
            succes=round(succ_rate, 3),
            deverr=round(unlatch_rate, 3),
            chutes=round(fall_rate, 3),
            crochet_perdu=round(hook_lost_rate, 3),
            porte_moy=round(door_mean, 1),
            bequille_moy=round(handle_mean, 1),
            ten_moy=round(ten_mean, 1),
            pg_loss=round(float(np.mean(pg_losses)), 4),
            vf_loss=round(float(np.mean(vf_losses)), 2),
            ent=round(float(np.mean(ent_losses)), 2),
            ep_par_min=round(N / dt_it * 60.0, 1),
        )
        hist.append(rec)
        line = json.dumps(rec, ensure_ascii=False)
        print(line, flush=True)
        for jp in (journal_path, local_journal):
            with open(jp, "a", encoding="utf-8") as f:
                f.write(line + "\n")

        ckpt = dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            iter=it,
            total_steps=total_steps,
            rms_count=rms.count,
            best_score=best_score,
            metrics=rec,
        )
        _save_atomic(ckpt, os.path.join(a.out, "latest.pt"))
        _save_atomic(ckpt, os.path.join(a.local_out, "latest.pt"))

        # Critère de meilleur modèle : réussite prioritaire - pénalité forte si chutes > 4%
        score_sel = succ_rate * 100.0 + door_mean * 0.2 - max(0.0, fall_rate - 0.04) * 200.0
        if score_sel > best_score and it >= 3:
            best_score = score_sel
            ckpt["best_score"] = best_score
            _save_atomic(ckpt, os.path.join(a.out, "best.pt"))
            _save_atomic(ckpt, os.path.join(a.local_out, "best.pt"))

        etat = dict(iter=it, total_steps=total_steps, best_score=best_score, last=rec)
        for ep in (os.path.join(a.out, "etat.json"), os.path.join(a.local_out, "etat.json")):
            with open(ep, "w", encoding="utf-8") as f:
                json.dump(etat, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

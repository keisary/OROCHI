"""PPO maison pour A6 : acteur-critique, GAE, clipping.

Un episode = un bloc de 365 jours (fold d'entrainement). Chaque iteration PPO
collecte un rollout complet avec la politique courante (actions stochastiques),
puis met a jour acteur + critique sur la trajectoire (plusieurs epochs, batch complet).
Optimisation : pendant le rollout on ne calcule que les scores (pour echantillonner) ;
les valeurs et log-probs anciennes sont calculees en batch apres le rollout.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .data import COST_BPS, RISK_AVERSION, N_FEATURES
from .env import FoldTensors, PortfolioEnv
from .model import ActorCritic, gaussian_logp, scores_to_weights

DEFAULTS = dict(
    hidden=24,
    n_hidden_layers=1,
    linear_actor=False,
    iterations=40,
    gamma=0.99,
    gae_lambda=0.95,
    clip=0.2,
    lr=3e-3,
    ppo_epochs=4,
    vf_coef=0.5,
    ent_coef=0.0,
    reward_scale=100.0,
    init_log_std=-1.2,   # sigma ~ 0.30
    log_std_end=None,    # si renseigne : annealed lineairement de init_log_std vers log_std_end
    init_alpha=2.0,      # persistance initiale des poids
    head_init_std=0.05,
    max_grad_norm=0.5,
    log_std_min=-3.0,
    log_std_max=0.5,
    # --- deep-dive v2 ---
    smooth=1.0,          # 1.0 = pas de lissage ; w_exec = w_prev + smooth*(w_tgt - w_prev)
    cap=None,            # plafond |w_i| <= cap (projection) ; None = pas de plafond
    var_scale=1.0,       # penalite variance = risk_aversion * var_scale * r_net^2 (1.0 = v0)
    hhi_penalty=0.0,     # penalite concentration = hhi_penalty * sum(w^2)
    dd_penalty=0.0,      # penalite drawdown = dd_penalty * dd_t
    turn_penalty=0.0,    # penalite turnover additionnelle = turn_penalty * turnover
    prior_scale=0.0,     # prior fixe sur une feature (ex. momentum composite)
    prior_idx=-1,        # index de la feature du prior
    prior_blend=0.0,     # melange de portefeuilles : w = (1-b)*w_ppo + b*w_prior (feature prior_idx)
)

ENV_KEYS = ("smooth", "cap", "var_scale", "hhi_penalty", "dd_penalty", "turn_penalty")


def train_ppo(fold: FoldTensors, seed: int = 0, device: str = "cpu",
              n_features: int = N_FEATURES, cost_bps: float = COST_BPS,
              risk_aversion: float = RISK_AVERSION, verbose: bool = False,
              **kwargs):
    """Entraine un acteur-critique PPO sur un fold ; retourne (actor, history)."""
    cfg = dict(DEFAULTS)
    unknown = set(kwargs) - set(cfg)
    if unknown:
        raise TypeError(f"hyperparametres inconnus: {sorted(unknown)}")
    cfg.update(kwargs)
    env_kwargs = {k: cfg[k] for k in ENV_KEYS}

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))
    gen = torch.Generator(device=device).manual_seed(int(seed) + 12345)

    actor = ActorCritic(n_features=n_features, hidden=cfg["hidden"],
                        n_hidden_layers=cfg["n_hidden_layers"],
                        linear_actor=cfg["linear_actor"],
                        init_log_std=cfg["init_log_std"], init_alpha=cfg["init_alpha"],
                        head_init_std=cfg["head_init_std"],
                        prior_scale=cfg["prior_scale"], prior_idx=cfg["prior_idx"],
                        prior_blend=cfg["prior_blend"]).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=cfg["lr"])
    env = PortfolioEnv(fold, cost_bps=cost_bps, risk_aversion=risk_aversion, **env_kwargs)
    history = []
    T = env.T

    for it in range(int(cfg["iterations"])):
        if cfg["log_std_end"] is not None and int(cfg["iterations"]) > 1:
            frac = it / float(int(cfg["iterations"]) - 1)
            target = cfg["init_log_std"] + frac * (cfg["log_std_end"] - cfg["init_log_std"])
            with torch.no_grad():
                actor.log_std.fill_(float(target))
        # --- rollout (episode complet) ---
        x, m, w_prev = env.reset()
        xs, ms, wps, means, zs, rews, rnets = [], [], [], [], [], [], []
        with torch.no_grad():
            std = actor.log_std.exp()
            for _ in range(T):
                mean = actor.scores(x, w_prev)
                z = mean + std * torch.randn(mean.shape, generator=gen,
                                             device=mean.device, dtype=mean.dtype)
                w = actor.to_weights(z, x, m)
                xs.append(x); ms.append(m); wps.append(w_prev); means.append(mean); zs.append(z)
                (x, m, w_prev), r, done, info = env.step(w)
                rews.append(r * cfg["reward_scale"])
                rnets.append(info["r_net"])
        xs_t = torch.stack(xs)
        ms_t = torch.stack(ms)
        wps_t = torch.stack(wps)
        zs_t = torch.stack(zs)
        means_t = torch.stack(means)
        rews_t = torch.stack(rews)
        rnets_t = torch.stack(rnets)
        with torch.no_grad():
            old_logp = gaussian_logp(zs_t, means_t, actor.log_std, ms_t)
            vals_t = actor.value(xs_t, ms_t)

        # --- GAE ---
        adv = torch.zeros(T, device=device)
        gae = torch.zeros((), device=device)
        for t in reversed(range(T)):
            next_v = vals_t[t + 1] if t + 1 < T else torch.zeros((), device=device)
            delta = rews_t[t] + cfg["gamma"] * next_v - vals_t[t]
            gae = delta + cfg["gamma"] * cfg["gae_lambda"] * gae
            adv[t] = gae
        returns = (adv + vals_t).detach()
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

        # --- epochs PPO ---
        stats = {}
        for _ep in range(int(cfg["ppo_epochs"])):
            scores, values = actor.scores_value(xs_t, wps_t, ms_t)   # [T,K], [T]
            logp = gaussian_logp(zs_t, scores, actor.log_std, ms_t)
            ratio = torch.exp(logp - old_logp)
            surr1 = ratio * adv_n
            surr2 = torch.clamp(ratio, 1.0 - cfg["clip"], 1.0 + cfg["clip"]) * adv_n
            p_loss = -torch.min(surr1, surr2).mean()
            v_loss = ((values - returns) ** 2).mean()
            ent = actor.log_std + 0.5 * math.log(2.0 * math.pi * math.e)
            loss = p_loss + cfg["vf_coef"] * v_loss - cfg["ent_coef"] * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"])
            opt.step()
            with torch.no_grad():
                actor.log_std.clamp_(cfg["log_std_min"], cfg["log_std_max"])
            stats = {
                "p_loss": float(p_loss.detach()), "v_loss": float(v_loss.detach()),
                "kl": float(((ratio - 1.0) - (logp - old_logp)).mean().detach()),
                "sigma": float(actor.log_std.exp().detach()),
                "alpha": float(actor.alpha.detach()),
            }
        mean_rnet = float(rnets_t.mean())
        history.append({"iter": it, "mean_rnet_day": mean_rnet, **stats})
        if verbose and (it % 10 == 0 or it == int(cfg["iterations"]) - 1):
            print(f"  it {it:3d} r_net/j {mean_rnet*1e4:7.2f}bps sigma {stats['sigma']:.3f} "
                  f"alpha {stats['alpha']:.2f} kl {stats['kl']:.4f}")
    return actor, history

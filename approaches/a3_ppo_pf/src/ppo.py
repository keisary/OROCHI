"""A3 PPO-PF — PPO : rollout complet sur un fold (épisode), GAE, clipping, epochs de mise à jour."""

from __future__ import annotations

import math

import numpy as np
import torch

from approaches.a3_ppo_pf.src.data import Steps
from approaches.a3_ppo_pf.src.model import ActorCritic, gaussian_logp, scores_to_weights


def _t(a) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


@torch.no_grad()
def rollout(
    actor: ActorCritic,
    steps: Steps,
    cost_mult: float = 1.0,
    gen: torch.Generator | None = None,
    stochastic: bool = True,
) -> dict:
    """Déroule la politique sur les K étapes ; renvoie tenseurs + rendements.

    Les scores de base (encodeur + tête) sont calculés en un seul forward batché sur les K
    étapes ; la boucle séquentielle ne fait que le couplage w_prev (persistance α).
    """
    X = _t(steps.X)
    RF = _t(np.nan_to_num(steps.RF, nan=0.0))
    SP = _t(np.nan_to_num(steps.SP, nan=0.0))
    M = _t(steps.mask.astype(np.float32))
    K, S = len(steps.idx), X.shape[1]
    base = actor.actor_head(actor.encode(X)).squeeze(-1)  # (K, S)
    alpha = actor.alpha.detach()
    w_prev = torch.zeros(S)
    out = {k: [] for k in ("x", "m", "w_prev", "z", "mean", "r", "gross", "cost", "turn", "w")}
    sigma = actor.log_std.detach().exp()
    for t in range(K):
        mean = base[t] + alpha * w_prev
        z = mean + sigma * torch.randn(S, generator=gen) if stochastic else mean
        w = scores_to_weights(z, M[t])
        gross = (w * RF[t]).sum()
        dw = (w - w_prev).abs() * M[t]
        turn = dw.sum()
        cost = (dw * (cost_mult * (0.5 * SP[t] + 0.5))).sum() * 1e-4
        r_net = gross - cost
        out["x"].append(X[t])
        out["m"].append(M[t])
        out["w_prev"].append(w_prev)
        out["z"].append(z)
        out["mean"].append(mean)
        out["r"].append(r_net)
        out["gross"].append(gross)
        out["cost"].append(cost)
        out["turn"].append(turn)
        out["w"].append(w)
        w_prev = w
    return {k: torch.stack(v) for k, v in out.items()}


def train_ppo(steps: Steps, cfg: dict, seed: int = 0) -> tuple[ActorCritic, list[dict]]:
    """Entraîne l'acteur-critique PPO sur un fold (épisode = toutes les étapes du fold)."""
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed) + 12345)
    n_feat = int(steps.X.shape[2])
    actor = ActorCritic(
        n_feat,
        hidden=int(cfg["hidden"]),
        n_layers=int(cfg.get("layers", 1)),
        init_log_std=float(cfg["init_log_std"]),
        init_alpha=float(cfg["init_alpha"]),
    )
    opt = torch.optim.Adam(actor.parameters(), lr=float(cfg["lr"]))
    K = len(steps.idx)
    hist: list[dict] = []

    for it in range(int(cfg["iterations"])):
        with torch.no_grad():
            ro = rollout(actor, steps, cost_mult=1.0, gen=gen, stochastic=True)
            vals = actor.value(ro["x"], ro["m"])
            old_logp = gaussian_logp(ro["z"], ro["mean"], actor.log_std, ro["m"])
        rew = ro["r"] * float(cfg["reward_scale"])
        adv = torch.zeros(K)
        gae = torch.zeros(())
        for t in reversed(range(K)):
            next_v = vals[t + 1] if t + 1 < K else torch.zeros(())
            delta = rew[t] + cfg["gamma"] * next_v - vals[t]
            gae = delta + cfg["gamma"] * cfg["gae_lambda"] * gae
            adv[t] = gae
        returns = (adv + vals).detach()
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

        stats = {}
        for _ in range(int(cfg["ppo_epochs"])):
            scores, values = actor.scores_value(ro["x"], ro["w_prev"], ro["m"])
            logp = gaussian_logp(ro["z"], scores, actor.log_std, ro["m"])
            ratio = torch.exp(logp - old_logp)
            surr = torch.min(ratio * adv_n, torch.clamp(ratio, 1.0 - cfg["clip"], 1.0 + cfg["clip"]) * adv_n)
            p_loss = -surr.mean()
            v_loss = ((values - returns) ** 2).mean()
            ent = actor.log_std + 0.5 * math.log(2.0 * math.pi * math.e)
            loss = p_loss + cfg["vf_coef"] * v_loss - cfg["ent_coef"] * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                actor.log_std.clamp_(-3.0, 0.5)
            stats = {
                "p_loss": float(p_loss.detach()),
                "v_loss": float(v_loss.detach()),
                "kl": float(((ratio - 1.0) - (logp - old_logp)).mean().detach()),
                "sigma": float(actor.log_std.exp().detach()),
                "alpha": float(actor.alpha.detach()),
            }
        hist.append({"it": it, "mean_r_net": float(ro["r"].mean()), "mean_turn": float(ro["turn"].mean()), **stats})
    return actor, hist

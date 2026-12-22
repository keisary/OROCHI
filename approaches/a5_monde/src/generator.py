"""Generateur conditionnel A5 : WGAN-GP par regime + repli bootstrap par blocs.

- ``CondGenerator`` / ``CondCritic`` : WGAN-GP conditionne par un label de regime
  (vol haute/basse x tendance), fenetres 20 j x 30 actifs.
- ``structural_penalty`` : contraintes structurelles inspirees de SFAG (ICASSP 2026) :
  queues epaisses (kurtosis), clustering de volatilite (ACF |r|), correlations croisees,
  niveau de volatilite.
- ``ConditionalBlockBootstrap`` : repli robuste (blocs 20 j tires dans le passe, conditions
  par le regime observe a t-1), avec funding joint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RET_SCALE = 0.05  # echelle des rendements (5 %) pour stabiliser le GAN
N_REGIMES = 4
Z_DIM = 32


# --------------------------------------------------------------------------- stats
def stylized_stats_np(x: np.ndarray) -> dict:
    """Statistiques stylisees de fenetres (N, L, A) en unites RET_SCALE.

    Moyenne : moyenne des ecarts-types par actif/fenetre.
    kurt : kurtosis brute moyennee (normale = 3).
    acf_abs_k : autocorrelation moyenne de |r| au lag k (par actif/fenetre).
    xcorr : correlation croisee moyenne hors diagonale.
    """
    x = np.asarray(x, dtype=np.float64)
    n, l, a = x.shape
    c = x - x.mean(axis=1, keepdims=True)
    m2 = (c ** 2).mean(axis=1)
    m4 = (c ** 4).mean(axis=1)
    kurt = float((m4 / (m2 ** 2 + 1e-12)).mean())
    std = float(np.sqrt(m2).mean())
    ar = np.abs(x)
    out = {"mean": float(x.mean()), "std": std, "kurt": kurt}
    for lag in (1, 2, 3):
        u = ar[:, :-lag, :]
        v = ar[:, lag:, :]
        u = u - u.mean(axis=1, keepdims=True)
        v = v - v.mean(axis=1, keepdims=True)
        den = np.sqrt((u * u).mean(axis=1) * (v * v).mean(axis=1)) + 1e-12
        out[f"acf_abs_{lag}"] = float(((u * v).mean(axis=1) / den).mean())
    cov = np.einsum("nla,nlb->nab", c, c) / max(l, 1)
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2)) + 1e-12
    corr = cov / (sd[:, :, None] * sd[:, None, :])
    off = ~np.eye(a, dtype=bool)
    out["xcorr"] = float(corr[:, off].mean())
    return out


# --------------------------------------------------------------------------- torch models
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


class CondGenerator:
    """Fabrique paresseuse (evite d'importer torch pour les tests sans GPU)."""

    def __new__(cls, n_assets: int = 30, window: int = 20, z_dim: int = Z_DIM,
                n_regimes: int = N_REGIMES, hidden: int = 48):
        torch, nn = _torch()

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.window = window
                self.hidden = hidden
                self.fc = nn.Sequential(nn.Linear(z_dim + n_regimes, hidden * window), nn.GELU())
                self.conv = nn.Sequential(
                    nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(),
                    nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(),
                    nn.Conv1d(hidden, n_assets, 3, padding=1),
                )

            def forward(self, z, reg_oh):
                h = self.fc(torch.cat([z, reg_oh], dim=1)).view(-1, self.hidden, self.window)
                return self.conv(h).transpose(1, 2)  # (B, L, A)

        return _Net()


def CondCritic(n_assets: int = 30, window: int = 20, n_regimes: int = N_REGIMES,
               hidden: int = 48):
    torch, nn = _torch()

    class _Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_regimes, 8)
            self.conv = nn.Sequential(
                nn.Conv1d(n_assets, hidden, 3, padding=1), nn.LeakyReLU(0.2),
                nn.Conv1d(hidden, hidden, 3, padding=1), nn.LeakyReLU(0.2),
            )
            self.head = nn.Sequential(
                nn.Linear(hidden * window + 8, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1)
            )

        def forward(self, x, reg):
            h = self.conv(x.transpose(1, 2)).flatten(1)
            e = self.emb(reg)
            return self.head(torch.cat([h, e], dim=1)).squeeze(-1)

    return _Critic()


def _gen_loss_terms(x_scaled, targets: dict, torch):
    """Penalites structurelles (x_scaled : (B, L, A) en unites RET_SCALE)."""
    c = x_scaled - x_scaled.mean(dim=1, keepdim=True)
    m2 = (c ** 2).mean(dim=1)
    m4 = (c ** 4).mean(dim=1)
    kurt = (m4 / (m2 ** 2 + 1e-12)).mean()
    std = torch.sqrt(m2 + 1e-12).mean()
    ar = x_scaled.abs()
    acf_pen = 0.0
    for lag in (1, 2, 3):
        u = ar[:, :-lag, :]
        v = ar[:, lag:, :]
        u = u - u.mean(dim=1, keepdim=True)
        v = v - v.mean(dim=1, keepdim=True)
        den = torch.sqrt((u * u).mean(dim=1) * (v * v).mean(dim=1)) + 1e-8
        acf = ((u * v).mean(dim=1) / den).mean()
        tgt = torch.tensor(targets[f"acf_abs_{lag}"], dtype=x_scaled.dtype, device=x_scaled.device)
        acf_pen = acf_pen + (acf - tgt) ** 2
    z = x_scaled.reshape(-1, x_scaled.shape[-1])
    z = z - z.mean(dim=1, keepdim=True)
    cov = z.T @ z / z.shape[0]
    sd = torch.sqrt(torch.diag(cov) + 1e-10)
    corr = cov / (sd[:, None] * sd[None, :])
    a = x_scaled.shape[-1]
    xcorr = (corr.sum() - torch.diag(corr).sum()) / (a * (a - 1))
    t_xcorr = torch.tensor(targets["xcorr"], dtype=x_scaled.dtype, device=x_scaled.device)
    t_kurt = torch.tensor(targets["kurt"], dtype=x_scaled.dtype, device=x_scaled.device)
    t_std = torch.tensor(targets["std"], dtype=x_scaled.dtype, device=x_scaled.device)
    loss = (1.0 * x_scaled.mean() ** 2
            + 2.0 * (std - t_std) ** 2
            + 0.05 * (kurt - t_kurt) ** 2
            + 2.0 * acf_pen
            + 3.0 * (xcorr - t_xcorr) ** 2)
    return loss


def _batch_indices(by_regime: list[np.ndarray], batch: int, rng: np.random.Generator,
                   n_regimes: int = N_REGIMES):
    present = [r for r in range(n_regimes) if by_regime[r].size > 0]
    per = max(1, batch // len(present))
    idx, regs = [], []
    for r in present:
        pool = by_regime[r]
        pick = rng.choice(pool, size=per, replace=True)
        idx.append(pick)
        regs.append(np.full(per, r, dtype=np.int64))
    idx = np.concatenate(idx)
    regs = np.concatenate(regs)
    order = rng.permutation(len(idx))
    return idx[order], regs[order]


def train_wgan(windows: np.ndarray, labels: np.ndarray, steps: int = 400,
               batch: int = 64, n_critic: int = 5, lr: float = 2e-4,
               gp_weight: float = 10.0, seed: int = 0, device: str | None = None,
               n_regimes: int = N_REGIMES, verbose: bool = False):
    """Entraine un WGAN-GP conditionnel sur des fenetres (N, L, A) de rendements bruts.

    Retourne ``(generator, history)`` ; le generateur est en mode eval.
    """
    torch, nn = _torch()
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    x = np.asarray(windows, dtype=np.float64) / RET_SCALE
    n, l, a = x.shape
    targets = stylized_stats_np(x)
    by_regime = [np.where(labels == r)[0] for r in range(n_regimes)]
    xt = torch.tensor(x, dtype=torch.float32)

    gen = CondGenerator(a, l, Z_DIM, n_regimes).to(dev)
    crit = CondCritic(a, l, n_regimes).to(dev)
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_c = torch.optim.Adam(crit.parameters(), lr=lr, betas=(0.5, 0.9))
    oh = F.one_hot

    def one_hot(reg):
        return oh(reg, num_classes=n_regimes).float()

    history = {"loss_c": [], "loss_g": [], "loss_str": []}
    for step in range(int(steps)):
        for _ in range(int(n_critic)):
            idx, regs = _batch_indices(by_regime, batch, rng, n_regimes)
            real = xt[idx].to(dev)
            reg = torch.tensor(regs, dtype=torch.long, device=dev)
            z = torch.randn(len(idx), Z_DIM, device=dev)
            with torch.no_grad():
                fake = gen(z, one_hot(reg))
            d_real = crit(real, reg).mean()
            d_fake = crit(fake, reg).mean()
            alpha = torch.rand(len(idx), 1, 1, device=dev)
            interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
            d_interp = crit(interp, reg)
            grad = torch.autograd.grad(outputs=d_interp.sum(), inputs=interp,
                                       create_graph=True, retain_graph=True)[0]
            gp = ((grad.reshape(len(idx), -1).norm(2, dim=1) - 1.0) ** 2).mean()
            loss_c = d_fake - d_real + gp_weight * gp
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            opt_c.step()

        idx, regs = _batch_indices(by_regime, batch, rng, n_regimes)
        reg = torch.tensor(regs, dtype=torch.long, device=dev)
        z = torch.randn(len(idx), Z_DIM, device=dev)
        fake = gen(z, one_hot(reg))
        loss_adv = -crit(fake, reg).mean()
        loss_str = _gen_loss_terms(fake, targets, torch)
        loss_g = loss_adv + loss_str
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        if step % 50 == 0 or step == int(steps) - 1:
            history["loss_c"].append(float(loss_c.detach().cpu()))
            history["loss_g"].append(float(loss_adv.detach().cpu()))
            history["loss_str"].append(float(loss_str.detach().cpu()))
            if verbose:
                print(f"step {step:4d} loss_c={history['loss_c'][-1]:.3f} "
                      f"loss_g={history['loss_g'][-1]:.3f} str={history['loss_str'][-1]:.3f}")
    gen.eval()
    meta = {"targets": targets, "n_windows": int(n), "steps": int(steps),
            "regime_counts": [int(v.size) for v in by_regime]}
    return gen, {"history": history, "meta": meta}


def sample_wgan(gen, regime: int, n: int, seed: int = 0, device: str | None = None,
                n_regimes: int = N_REGIMES, z_dim: int = Z_DIM,
                window: int = 20, n_assets: int = 30) -> np.ndarray:
    """Echantillonne ``n`` fenetres du generateur pour un regime donne -> (n, L, A) bruts."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    gen = gen.to(dev)
    gen.eval()
    with torch.no_grad():
        z = torch.randn(n, z_dim, device=dev)
        reg = torch.full((n,), int(regime), dtype=torch.long, device=dev)
        out = gen(z, F.one_hot(reg, num_classes=n_regimes).float())
    return out.detach().cpu().numpy().astype(np.float64) * RET_SCALE


# --------------------------------------------------------------------------- DDPM
class CondDenoiser:
    """Residual epsilon-prediction MLP conditionne par (t, regime) pour DDPM leger.

    On predit le residu ``r = eps - sqrt(1 - alpha_bar) x_t`` (le terme lineaire est
    fourni par le skip) : l'optimisation est stable meme a bruit fort.
    """

    def __new__(cls, n_assets: int = 30, window: int = 20, n_regimes: int = N_REGIMES,
                hidden: int = 256, n_freq: int = 16):
        torch, nn = _torch()

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.dim = n_assets * window
                self.register_buffer("freqs", 2.0 ** torch.arange(n_freq).float() * 3.141592653589793)
                self.reg = nn.Embedding(n_regimes, 16)
                self.net = nn.Sequential(
                    nn.Linear(self.dim + 2 * n_freq + 17, hidden), nn.SiLU(),
                    nn.Linear(hidden, hidden), nn.SiLU(),
                    nn.Linear(hidden, hidden), nn.SiLU(),
                    nn.Linear(hidden, self.dim),
                )

            def forward(self, x, t, skip, reg):
                # x (B, L, A), t (B,) dans [0, 1], skip = sqrt(1-alpha_bar) (B,), reg (B,)
                ang = t[:, None] * self.freqs[None, :]
                te = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)
                h = torch.cat([x.reshape(x.shape[0], -1), te, skip[:, None],
                               self.reg(reg)], dim=1)
                return self.net(h).reshape(x.shape)

        return _Net()


def _cosine_schedule(T: int, torch, device):
    """alpha_bar[t] = cos^2((t/T + s)/(1+s) * pi/2), t = 0..T-1 (bruit croissant)."""
    import math
    s = 0.008
    steps = torch.arange(T + 1, dtype=torch.float32, device=device) / T
    f = torch.cos((steps + s) / (1 + s) * (math.pi / 2)) ** 2
    ab = f / f[0]
    return ab[:T].clamp(1e-5, 1.0)



def _window_stats_torch(x, torch):
    """Statistiques stylisees differentiables sur un lot (B, L, A) en unites scale."""
    c = x - x.mean(dim=(1, 2), keepdim=True)
    mean = c.mean()
    var = (c * c).mean() + 1e-8
    std = torch.sqrt(var)
    kurt = (c ** 4).mean() / (var ** 2 + 1e-8)
    ar = x.abs()
    acfs = []
    for lag in (1, 2, 3):
        u = ar[:, :-lag, :]
        v = ar[:, lag:, :]
        u = u - u.mean(dim=1, keepdim=True)
        v = v - v.mean(dim=1, keepdim=True)
        den = torch.sqrt((u * u).mean(dim=1) * (v * v).mean(dim=1)) + 1e-8
        acfs.append(((u * v).mean(dim=1) / den).mean())
    a = x.shape[-1]
    z = x.reshape(-1, a)
    z = z - z.mean(dim=1, keepdim=True)
    cov = z.T @ z / z.shape[0]
    sd = torch.sqrt(torch.diag(cov) + 1e-10)
    corr = cov / (sd[:, None] * sd[None, :])
    xcorr = (corr.sum() - torch.diag(corr).sum()) / (a * (a - 1))
    return mean, std, kurt, acfs, xcorr


def train_ddpm(windows: np.ndarray, labels: np.ndarray, steps: int = 1200,
               batch: int = 128, lr: float = 1e-3, T: int = 200, seed: int = 0,
               device: str | None = None, n_regimes: int = N_REGIMES,
               verbose: bool = False, scale: float = RET_SCALE,
               hidden: int = 256, struct_weight: float = 0.0):
    """Entraine un DDPM leger conditionnel sur des fenetres (N, L, A) brutes.

    ``scale`` : les donnees sont divisées par ``scale`` avant diffusion (0.05 pour des
    rendements ; 1.0 pour des coefficients PCA deja standardises).
    """
    torch, nn = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    x = np.asarray(windows, dtype=np.float64) / float(scale)
    n, l, a = x.shape
    by_regime = [np.where(labels == r)[0] for r in range(n_regimes)]
    xt_all = torch.tensor(x, dtype=torch.float32)
    model = CondDenoiser(a, l, n_regimes, hidden=hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)))
    ab = _cosine_schedule(T, torch, dev)
    tgt_stats = stylized_stats_np(x) if struct_weight > 0 else None
    history = []
    model.train()
    for step in range(int(steps)):
        idx, regs = _batch_indices(by_regime, batch, rng, n_regimes)
        x0 = xt_all[idx].to(dev)
        reg = torch.tensor(regs, dtype=torch.long, device=dev)
        t_int = torch.randint(0, T, (len(idx),), device=dev)
        eps = torch.randn_like(x0)
        a_bar = ab[t_int].view(-1, 1, 1)
        skip = torch.sqrt(1.0 - a_bar)
        xt = torch.sqrt(a_bar) * x0 + skip * eps
        pred = model(xt, t_int.float() / T, skip.reshape(-1), reg)
        target = eps - skip * xt
        loss = ((pred - target) ** 2).mean()
        if struct_weight > 0 and tgt_stats is not None:
            mask = (a_bar.reshape(-1) > 0.2)
            if bool(mask.any()):
                a_use = a_bar.reshape(-1)[mask].view(-1, 1, 1)
                eps_hat = skip[mask] * xt[mask] + pred[mask]
                x0_hat = (xt[mask] - skip[mask] * eps_hat) / torch.sqrt(a_use)
                m_, s_, k_, acfs_, xc_ = _window_stats_torch(x0_hat, torch)
                ls = ((m_ - tgt_stats["mean"]) ** 2
                      + (s_ - tgt_stats["std"]) ** 2
                      + 0.05 * (k_ - tgt_stats["kurt"]) ** 2
                      + 2.0 * sum((acfs_[i] - tgt_stats[f"acf_abs_{i + 1}"]) ** 2 for i in range(3))
                      + 3.0 * (xc_ - tgt_stats["xcorr"]) ** 2)
                loss = loss + struct_weight * a_use.mean() * ls
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == int(steps) - 1:
            history.append(float(loss.detach().cpu()))
            if verbose:
                print(f"ddpm step {step:4d} loss={history[-1]:.4f}")
    model.eval()
    meta = {"n_windows": int(n), "steps": int(steps), "T": int(T), "batch": int(batch),
            "regime_counts": [int(v.size) for v in by_regime]}
    return model, {"history": history, "meta": meta}


def sample_ddpm(model, regime: int, n: int, seed: int = 0, n_steps: int = 50,
                T: int = 200, device: str | None = None, n_regimes: int = N_REGIMES,
                window: int = 20, n_assets: int = 30, clip_x0: float = 8.0,
                scale: float = RET_SCALE) -> np.ndarray:
    """Echantillonnage DDIM deterministe conditionne par regime -> (n, L, A) bruts."""
    import torch

    torch.manual_seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    ab = _cosine_schedule(T, torch, dev)
    x = torch.randn(n, window, n_assets, device=dev)
    reg = torch.full((n,), int(regime), dtype=torch.long, device=dev)
    ts = torch.linspace(T - 1, 0, n_steps).round().long().to(dev)
    with torch.no_grad():
        for i in range(int(n_steps)):
            t = int(ts[i].item())
            t_next = int(ts[i + 1].item()) if i + 1 < int(n_steps) else -1
            a_t = ab[t]
            skip = torch.sqrt(1.0 - a_t)
            r = model(x, torch.full((n,), t / T, device=dev),
                      torch.full((n,), float(skip), device=dev), reg)
            eps = skip * x + r
            a_prev = ab[t_next] if t_next >= 0 else torch.tensor(1.0, device=dev)
            x0 = (x - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t)
            x0 = x0.clamp(-clip_x0, clip_x0)
            x = torch.sqrt(a_prev) * x0 + torch.sqrt(1.0 - a_prev) * eps
    return x.detach().cpu().numpy().astype(np.float64) * float(scale)


# --------------------------------------------------------------------------- DDPM + PCA
class PCAWindowTransform:
    """Projection PCA des fenetres (N, L, A) -> coefficients unitaires (N, k).

    Le DDPM modelise les coefficients dans cet espace de facteurs (reduction de dimension
    indispensable avec ~350 fenetres d'entrainement) ; l'inverse reconstruit la fenetre.
    """

    def __init__(self, X: np.ndarray, n_components: int = 64):
        x = np.asarray(X, dtype=np.float64)
        self.window, self.n_assets = int(x.shape[1]), int(x.shape[2])
        flat = x.reshape(len(x), -1)
        self.mean = flat.mean(axis=0)
        xc = flat - self.mean
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        k = int(min(n_components, len(s), flat.shape[1]))
        self.V = vt[:k].T.copy()  # (D, k)
        self.s = (s[:k] / np.sqrt(max(len(x) - 1, 1))).copy()
        self.s = np.where(self.s > 1e-12, self.s, 1e-12)
        self.n_components = k
        self.explained_var = float((s[:k] ** 2).sum() / max((s ** 2).sum(), 1e-12))

    def transform(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=np.float64)
        flat = x.reshape(len(x), -1) - self.mean
        z = (flat @ self.V) / self.s
        return z.reshape(len(x), 1, self.n_components)

    def inverse(self, Z: np.ndarray) -> np.ndarray:
        z = np.asarray(Z, dtype=np.float64).reshape(len(Z), self.n_components)
        x = self.mean + (z * self.s) @ self.V.T
        return x.reshape(len(Z), self.window, self.n_assets)


def train_ddpm_pca(windows: np.ndarray, labels: np.ndarray, n_components: int = 64,
                   steps: int = 1500, seed: int = 0, **kwargs):
    """DDPM conditionnel dans l'espace PCA des fenetres -> (modele, pca, info)."""
    pca = PCAWindowTransform(windows, n_components=n_components)
    z = pca.transform(windows)
    model, info = train_ddpm(z, labels, steps=steps, seed=seed, scale=1.0, **kwargs)
    info["meta"]["pca_components"] = int(pca.n_components)
    info["meta"]["pca_explained_var"] = float(pca.explained_var)
    return model, pca, info


def sample_ddpm_pca(model, pca: PCAWindowTransform, regime: int, n: int, seed: int = 0,
                    n_steps: int = 50, **kwargs) -> np.ndarray:
    """Echantillonne n fenetres (n, L, A) brutes depuis le DDPM PCA."""
    z = sample_ddpm(model, regime, n, seed=seed, n_steps=n_steps, window=1,
                    n_assets=pca.n_components, scale=1.0, **kwargs)
    return pca.inverse(z)


def window_vols(X: np.ndarray) -> np.ndarray:
    """Volatilite scalaire de chaque fenetre (std de tous ses rendements)."""
    x = np.asarray(X, dtype=np.float64)
    return x.reshape(len(x), -1).std(axis=1)


class RegimeDDPM:
    """DDPM conditionnel par regime avec normalisation de volatilite.

    - Chaque fenetre est standardisee par sa volatilite realisee (forme pure) ;
    - PCA (k composantes) + DDPM conditionnel (embedding de regime) modelisent la forme ;
    - a l'echantillonnage, l'echelle de volatilite est tiree dans la distribution
      empirique du regime (conditionnement explicite du niveau de vol par regime).
    """

    def __init__(self, n_components: int = 64, steps: int = 1200, n_steps: int = 50,
                 seed: int = 0, hidden: int = 256, struct_weight: float = 0.0):
        self.n_components = int(n_components)
        self.steps = int(steps)
        self.n_steps = int(n_steps)
        self.seed = int(seed)
        self.hidden = int(hidden)
        self.struct_weight = float(struct_weight)
        self.pca = None
        self.model = None
        self.residual_std = 0.0
        self.vol_dist: dict[int, np.ndarray] = {}
        self.info: dict = {}

    def fit(self, X: np.ndarray, y: np.ndarray):
        x = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y, dtype=int)
        vols = window_vols(x)
        self.vol_dist = {int(r): vols[labels == r].copy()
                         for r in range(N_REGIMES) if int((labels == r).sum()) > 0}
        xn = x / np.maximum(vols, 1e-12)[:, None, None]
        self.pca = PCAWindowTransform(xn, n_components=self.n_components)
        z = self.pca.transform(xn)
        rec = self.pca.inverse(z)
        self.residual_std = float(np.clip((xn - rec).std(), 0.0, 0.95))
        self.model, info = train_ddpm(z, labels, steps=self.steps, seed=self.seed,
                                      hidden=self.hidden, scale=1.0,
                                      struct_weight=getattr(self, "struct_weight", 0.0))
        self.info = info
        self.info["meta"]["pca_components"] = int(self.pca.n_components)
        self.info["meta"]["pca_explained_var"] = float(self.pca.explained_var)
        return self

    def sample(self, regime: int, n: int, seed: int = 0, n_steps: int | None = None) -> np.ndarray:
        r = int(regime)
        z = sample_ddpm(self.model, r, n, seed=seed, n_steps=n_steps or self.n_steps,
                        window=1, n_assets=self.pca.n_components, scale=1.0)
        shapes = self.pca.inverse(z)
        shapes = shapes / np.maximum(shapes.reshape(len(shapes), -1).std(axis=1), 1e-12)[:, None, None]
        rng = np.random.default_rng(seed + 7919)
        res = float(self.residual_std)
        if res > 0:
            noise = rng.standard_normal(shapes.shape)
            shapes = np.sqrt(max(1.0 - res * res, 0.0)) * shapes + res * noise
        pool = self.vol_dist.get(r)
        if pool is None or pool.size == 0:
            pool = np.concatenate([v for v in self.vol_dist.values()])
        vols = rng.choice(pool, size=int(n), replace=True)
        return shapes * vols[:, None, None]


# --------------------------------------------------------------------------- bootstrap
class ConditionalBlockBootstrap:
    """Bootstrap par blocs conditionne par regime (repli robuste du brief A5).

    Tire des blocs de ``window`` jours commencant a un jour j tel que le regime observe
    a j-1 soit r, entierement inclus dans la periode d'entrainement (dates <= fit_end).
    """

    def __init__(self, rets: pd.DataFrame, funding: pd.DataFrame | None,
                 regimes: pd.DataFrame, window: int = 20, fit_end=None):
        self.window = int(window)
        self.columns = list(rets.columns)
        self.rets = rets.to_numpy(dtype=np.float64)
        self.funding = (funding.reindex(index=rets.index, columns=rets.columns).fillna(0.0).to_numpy(dtype=np.float64)
                        if funding is not None else np.zeros_like(self.rets))
        self.regime = regimes["regime"].reindex(rets.index).to_numpy(dtype=int)
        self.dates = rets.index
        self.starts_by_regime = {r: [] for r in range(N_REGIMES)}
        for i in range(1, len(self.rets) - self.window + 1):
            if fit_end is not None and self.dates[i + self.window - 1] > fit_end:
                break
            r = int(self.regime[i - 1])
            if r >= 0:
                self.starts_by_regime[r].append(i)
        self.starts_by_regime = {r: np.asarray(v, dtype=int) for r, v in self.starts_by_regime.items()}
        self.block_labels = np.asarray(
            [self.regime[i - 1] for r in range(N_REGIMES) for i in self.starts_by_regime[r]], dtype=int)
        self.transition = self._transition(self.block_labels)

    @staticmethod
    def _transition(labels: np.ndarray, n_regimes: int = N_REGIMES) -> np.ndarray:
        counts = np.ones((n_regimes, n_regimes), dtype=float)
        for a, b in zip(labels[:-1], labels[1:]):
            counts[int(a), int(b)] += 1.0
        return counts / counts.sum(axis=1, keepdims=True)

    def available_regimes(self) -> list[int]:
        return [r for r in range(N_REGIMES) if self.starts_by_regime[r].size > 0]

    def sample_block(self, regime: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        pool = self.starts_by_regime[int(regime)]
        if pool.size == 0:
            pool = np.concatenate([self.starts_by_regime[r] for r in self.available_regimes()])
        j = int(rng.choice(pool))
        return (self.rets[j:j + self.window].copy(),
                self.funding[j:j + self.window].copy())

    def sample_scenario(self, regime: int, n_blocks: int, seed: int = 0,
                        include_funding: bool = True):
        """Scenario de ``n_blocks * window`` jours conditionne au regime fixe."""
        rng = np.random.default_rng(seed)
        rs, fs = [], []
        for _ in range(int(n_blocks)):
            r, f = self.sample_block(regime, rng)
            rs.append(r)
            fs.append(f)
        rets = np.concatenate(rs, axis=0)
        fund = np.concatenate(fs, axis=0) if include_funding else np.zeros_like(rets)
        return rets, fund

    def sample_world(self, n_blocks: int, seed: int = 0, include_funding: bool = True):
        """Monde synthetique par chaine de Markov sur les regimes (etat initial empirique)."""
        rng = np.random.default_rng(seed)
        avail = self.available_regimes()
        probs = np.array([self.starts_by_regime[r].size for r in avail], dtype=float)
        probs /= probs.sum()
        r = int(rng.choice(avail, p=probs))
        rs, fs = [], []
        for _ in range(int(n_blocks)):
            rets_b, fund_b = self.sample_block(r, rng)
            rs.append(rets_b)
            fs.append(fund_b)
            r = int(rng.choice(N_REGIMES, p=self.transition[r]))
        rets = np.concatenate(rs, axis=0)
        fund = np.concatenate(fs, axis=0) if include_funding else np.zeros_like(rets)
        return rets, fund


def sample_model_windows(kind: str, model, regime: int, n: int, seed: int = 0) -> np.ndarray:
    """Echantillonne n fenetres (n, L, A) brutes pour un regime selon le type de modele.

    ``model`` : reseau seul pour ``wgan``/``ddpm`` ; tuple ``(net, pca)`` pour ``ddpm_pca``.
    """
    if kind == "regime_ddpm":
        return model.sample(regime, n, seed=seed)
    if kind == "ddpm":
        return sample_ddpm(model, regime, n, seed=seed)
    if kind == "ddpm_pca":
        net, pca = model
        return sample_ddpm_pca(net, pca, regime, n, seed=seed)
    if kind == "wgan":
        return sample_wgan(model, regime, n, seed=seed)
    raise ValueError(f"kind inconnu: {kind}")


def sample_world_from_model(kind: str, model, boot: ConditionalBlockBootstrap, n_blocks: int,
                            seed: int = 0, include_funding: bool = True,
                            start_regime: int | None = None):
    """Monde synthetique : rendements par modele conditionnel (WGAN/DDPM), funding par
    bootstrap conditionne au meme regime. Production par lots (rapide)."""
    rng = np.random.default_rng(seed)
    avail = boot.available_regimes()
    if start_regime is None:
        probs = np.array([boot.starts_by_regime[r].size for r in avail], dtype=float)
        probs /= probs.sum()
        r = int(rng.choice(avail, p=probs))
    else:
        r = int(start_regime)
    regime_seq = []
    for _ in range(int(n_blocks)):
        regime_seq.append(r)
        if start_regime is None:
            r = int(rng.choice(N_REGIMES, p=boot.transition[r]))
    blocks = {}
    for rr in sorted(set(regime_seq)):
        cnt = regime_seq.count(rr)
        blocks[rr] = sample_model_windows(kind, model, rr, cnt, seed=seed * 100003 + rr * 17)
    counters = {rr: 0 for rr in blocks}
    rs, fs = [], []
    for rr in regime_seq:
        i = counters[rr]
        counters[rr] += 1
        block = blocks[rr][i]
        _, fund_b = boot.sample_block(rr, rng)
        rs.append(block)
        fs.append(fund_b if include_funding else np.zeros_like(block))
    rets = np.concatenate(rs, axis=0)
    fund = np.concatenate(fs, axis=0)
    return rets, fund


def sample_world_from_wgan(gen, boot: ConditionalBlockBootstrap, n_blocks: int,
                           seed: int = 0, include_funding: bool = True,
                           start_regime: int | None = None):
    """Alias historique : monde synthetique WGAN-GP."""
    return sample_world_from_model("wgan", gen, boot, n_blocks, seed=seed,
                                   include_funding=include_funding, start_regime=start_regime)

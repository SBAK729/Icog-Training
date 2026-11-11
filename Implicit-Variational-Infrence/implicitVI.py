"""
Implicit Variational Inference on 2-D toy posteriors  (v2: aligned with the papers)

Target: an unnormalised density p~(z) (banana / X-shape / Gaussian mixture), so
        ELBO(q) = E_q[ log p~(z) - log q(z) ]          <- log q(z) is intractable for implicit q

Methods
  0. Explicit Gaussian VI (full covariance)           exact entropy, reparameterised ELBO
  1. Implicit VI + adversarial density-ratio (DRE)    Huszar 2017 / Mescheder 2017 (AVB)
  2. Implicit VI + KIVI                               Shi, Sun, Zhu, ICLR 2018 (arXiv:1705.10119)
  3. SIVI (optional second bonus)                     Yin & Zhou, ICML 2018 (arXiv:1805.11183)

Key ideas implemented (and where they come from)
  * Adaptive contrast (AVB; KIVI Appendix D): instead of comparing q to a far-away prior,
    compare q to a Gaussian r matched to q's mean/cov. Then
        KL(q||p~) -> grad E_q[ log r(z) + log(q/r)(z) - log p~(z) ]
    and the ONLY intractable piece is log(q/r), which is a density RATIO between q and a
    Gaussian, estimated from samples (discriminator or kernel). Ratios between close
    distributions are far easier to estimate than q vs. a wide prior.
  * Huszar's identity (KIVI Eq.7 / App. C): the score term E_q[grad log q] is zero, so the
    gradient only flows through z = G(eps); the ratio estimate is treated as a fixed function.
  * KIVI reverse-ratio trick: estimate p/q (squared loss under q), KL = -E_q[log r_pq].
  * KIVI closed form: Eq.(5)-(6) with roles swapped for the reverse ratio, median-heuristic
    bandwidth, clip at 1e-8.  (Closed form verified against a direct RKHS solve.)

Usage:
    python implicit_vi.py --target banana --seeds 3 --steps 2000
    python implicit_vi.py --target x --ablate          # d_steps ablation for adversarial DRE
Needs: torch>=1.11, numpy, matplotlib
"""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal

DIM = 2


# ----------------------------------------------------------------------------
# Targets: each returns (log_p, sampler). log_p is only needed up to a constant.
# ----------------------------------------------------------------------------
def banana_target(S=1.5, B=0.25, SIG=0.5):
    def log_p(z):
        z1, z2 = z[:, 0], z[:, 1]
        lp1 = -0.5 * (z1 / S) ** 2
        lp2 = -0.5 * ((z2 - B * (z1 ** 2 - S ** 2)) / SIG) ** 2
        return lp1 + lp2

    def sample(n):
        z1 = S * torch.randn(n)
        z2 = B * (z1 ** 2 - S ** 2) + SIG * torch.randn(n)
        return torch.stack([z1, z2], 1)

    return log_p, sample


def _mixture_target(means, covs, weights):
    mix = MixtureSameFamily(
        Categorical(torch.tensor(weights)),
        MultivariateNormal(torch.tensor(means), scale_tril=torch.linalg.cholesky(torch.tensor(covs))),
    )
    return (lambda z: mix.log_prob(z)), (lambda n: mix.sample((n,)))


def mixture_target():
    means = [[-3.0, -3.0], [3.0, -3.0], [0.0, 3.5]]
    covs = [(0.6 ** 2 * np.eye(2)).tolist()] * 3
    return _mixture_target(means, covs, [1 / 3] * 3)


def x_target():
    def cov(theta):
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        return (R @ np.diag([4.0, 0.1]) @ R.T).tolist()
    return _mixture_target([[0.0, 0.0], [0.0, 0.0]], [cov(math.pi / 4), cov(-math.pi / 4)], [0.5, 0.5])


TARGETS = {"banana": banana_target, "mixture": mixture_target, "x": x_target}


# ----------------------------------------------------------------------------
# Metric: RBF-MMD between samples and ground truth (lower = better)
# ----------------------------------------------------------------------------
def mmd(x, y, bw=1.0):
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    return (k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()).item()


def evaluate(sampler, truth, n=1000):
    with torch.no_grad():
        return mmd(sampler(n), truth[:n])


# ----------------------------------------------------------------------------
# 0. Explicit baseline: full-covariance Gaussian VI
# ----------------------------------------------------------------------------
def train_gaussian_vi(log_p, truth, steps=3000, batch=256, lr=1e-2, log_every=250):
    mu = torch.zeros(DIM, requires_grad=True)
    L_raw = torch.zeros(DIM, DIM, requires_grad=True)
    opt = torch.optim.Adam([mu, L_raw], lr=lr)
    chol = lambda: torch.tril(L_raw, -1) + torch.diag(torch.exp(torch.diagonal(L_raw)))

    for t in range(steps):
        z = mu + torch.randn(batch, DIM) @ chol().T
        entropy = torch.diagonal(L_raw).sum()          # log|det L| + const: EXACT, no ratio needed
        loss = -(log_p(z).mean() + entropy)
        opt.zero_grad(); loss.backward(); opt.step()

    def sampler(n):
        with torch.no_grad():
            return mu + torch.randn(n, DIM) @ chol().T
    return sampler, []


# ----------------------------------------------------------------------------
# Implicit generator z = G(eps): density of z is NOT available
# ----------------------------------------------------------------------------
class Generator(nn.Module):
    def __init__(self, noise_dim=4, hidden=64):
        super().__init__()
        self.noise_dim = noise_dim
        self.net = nn.Sequential(nn.Linear(noise_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, DIM))

    def forward(self, eps):
        return self.net(eps)

    def sample(self, n):
        return self(torch.randn(n, self.noise_dim))


# ---- adaptive contrast helpers (Gaussian r matched to current q-samples) -----
def ac_stats(zq_ref):
    with torch.no_grad():
        mu = zq_ref.mean(0)
        cov = torch.cov(zq_ref.T) + 1e-4 * torch.eye(DIM)
        L = torch.linalg.cholesky(cov)
    return mu, L


def standardize(z, mu, L):                              # z_hat = L^{-1}(z - mu); gradient flows through z
    return torch.linalg.solve_triangular(L, (z - mu).T, upper=False).T


def log_r(z, mu, L):                                    # log N(z; mu, L L^T)
    zh = standardize(z, mu, L)
    return -0.5 * (zh ** 2).sum(1) - torch.log(torch.diagonal(L)).sum() - 0.5 * DIM * math.log(2 * math.pi)


# ----------------------------------------------------------------------------
# 1. Implicit VI + adversarial DRE
#    D(z_hat) logit trained with logistic loss: q_hat -> 1, N(0,I) -> 0.
#    Optimum: D = log q_hat(z_hat)/N(z_hat) = log q(z)/r(z)   (Jacobians cancel).
#    Generator minimises  E_q[ log r + T - log p~ ]   (= negative ELBO), grads through z only.
# ----------------------------------------------------------------------------
def train_adversarial(log_p, truth, steps=2000, batch=256, d_steps=5, lr_g=1e-3, lr_d=1e-3, log_every=200):
    G = Generator()
    D = nn.Sequential(nn.Linear(DIM, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt_g = torch.optim.Adam(G.parameters(), lr=lr_g)
    opt_d = torch.optim.Adam(D.parameters(), lr=lr_d)
    bce = nn.BCEWithLogitsLoss()
    hist = []

    for t in range(steps):
        with torch.no_grad():
            mu, L = ac_stats(G.sample(2 * batch))
        for _ in range(d_steps):                                        # (a) detective
            with torch.no_grad():
                zq_hat = standardize(G.sample(batch), mu, L)
            zp_hat = torch.randn(batch, DIM)
            loss_d = bce(D(zq_hat), torch.ones(batch, 1)) + bce(D(zp_hat), torch.zeros(batch, 1))
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()

        zq = G.sample(batch)                                            # (b) forger
        T = D(standardize(zq, mu, L)).squeeze(1)                        # ~ log q/r
        loss_g = (log_r(zq, mu, L) + T - log_p(zq)).mean()              # = -ELBO estimate
        opt_g.zero_grad(); loss_g.backward(); opt_g.step()

        if t % log_every == 0 or t == steps - 1:
            hist.append((t, evaluate(G.sample, truth), loss_d.item(), -loss_g.item()))
    return G.sample, hist


# ----------------------------------------------------------------------------
# 2. KIVI (arXiv:1705.10119), reverse-ratio version, closed form Eq.(5)-(6)
#    Fit r_pq = p/q (here p = N(0,I) in standardised space) with squared loss under q:
#        r(z) = sum_i alpha_i k(zq_i, z) + sum_j beta_j k(zp_j, z)
#        beta = 1/(lam n_p) 1 ,  alpha = -1/(lam n_q n_p) (Kq/n_q + lam I)^-1 Kqp 1
#    KL estimate = -mean log r_pq(zq).  lam trades bias vs variance.
# ----------------------------------------------------------------------------
def rbf_t(a, b, bw):
    return torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))


def kivi_T(ze_hat, zq_hat, zp_hat, lam, clip=1e-8):
    """T(ze) = -log r_pq(ze)  ~  log q_hat/N(0,I).  alpha/beta/centres are constants; grads flow via ze."""
    with torch.no_grad():
        nq, npp = zq_hat.shape[0], zp_hat.shape[0]
        bw = torch.median(torch.pdist(torch.cat([zq_hat, zp_hat]))).item() + 1e-8   # median heuristic
        Kq, Kqp = rbf_t(zq_hat, zq_hat, bw), rbf_t(zq_hat, zp_hat, bw)
        beta = torch.full((npp,), 1.0 / (lam * npp))
        alpha = -(1.0 / (lam * nq * npp)) * torch.linalg.solve(Kq / nq + lam * torch.eye(nq), Kqp.sum(1))
    r = rbf_t(ze_hat, zq_hat, bw) @ alpha + rbf_t(ze_hat, zp_hat, bw) @ beta
    return -torch.log(torch.clamp(r, min=clip))


def train_kivi(log_p, truth, steps=2000, n=200, lam=1e-2, lr_g=1e-3, log_every=200):
    G = Generator()
    opt_g = torch.optim.Adam(G.parameters(), lr=lr_g)
    hist = []
    for t in range(steps):
        zq = G.sample(n)
        mu, L = ac_stats(zq)
        zq_hat_c = standardize(zq, mu, L).detach()                      # kernel centres (constants)
        zp_hat = torch.randn(n, DIM)
        T = kivi_T(standardize(zq, mu, L), zq_hat_c, zp_hat, lam)       # evaluated at the same samples (Alg. 1)
        loss_g = (log_r(zq, mu, L) + T - log_p(zq)).mean()
        opt_g.zero_grad(); loss_g.backward(); opt_g.step()
        if t % log_every == 0 or t == steps - 1:
            hist.append((t, evaluate(G.sample, truth), float("nan"), -loss_g.item()))
    return G.sample, hist


# ----------------------------------------------------------------------------
# 3. SIVI (arXiv:1805.11183): q(z) = int q(z|psi) q(psi) dpsi,  psi = G(eps) implicit,
#    q(z|psi) = N(psi, diag(sigma^2)) explicit.  Surrogate (a LOWER bound on the ELBO):
#       L_K = E[ log p~(z) - log( 1/(K+1) * sum_{k=0..K} q(z|psi_k) ) ],  psi_0 generated z
#    No ratio, no discriminator.  Larger K -> tighter bound, more compute.
# ----------------------------------------------------------------------------
def train_sivi(log_p, truth, steps=2000, batch=128, K=50, lr=1e-3, log_every=200):
    G = Generator()
    log_sigma = nn.Parameter(torch.full((DIM,), -0.5))
    opt = torch.optim.Adam(list(G.parameters()) + [log_sigma], lr=lr)
    logN = lambda x, m, s: (-0.5 * ((x - m) / s) ** 2 - torch.log(s) - 0.5 * math.log(2 * math.pi)).sum(-1)
    hist = []

    def sampler(n):
        with torch.no_grad():
            psi = G.sample(n)
            return psi + torch.exp(log_sigma) * torch.randn(n, DIM)

    for t in range(steps):
        s = torch.exp(log_sigma)
        psi0 = G.sample(batch)
        z = psi0 + s * torch.randn(batch, DIM)
        psi_k = G.sample(K)                                              # K extra mixture components
        own = logN(z, psi0, s)                                           # [B]
        others = logN(z[:, None, :], psi_k[None, :, :], s)               # [B, K]
        log_q_hat = torch.logsumexp(torch.cat([own[:, None], others], 1), 1) - math.log(K + 1)
        loss = (log_q_hat - log_p(z)).mean()                             # = -L_K
        opt.zero_grad(); loss.backward(); opt.step()
        if t % log_every == 0 or t == steps - 1:
            hist.append((t, evaluate(sampler, truth), float("nan"), -loss.item()))
    return sampler, hist


# ----------------------------------------------------------------------------
# Experiment driver
# ----------------------------------------------------------------------------
def run(target, seeds, steps, ablate):
    log_p, sample_t = TARGETS[target]()
    torch.manual_seed(123)
    truth = sample_t(2000)
    methods = {
        "Gaussian VI (explicit)": lambda: train_gaussian_vi(log_p, truth),
        "Implicit + adversarial DRE": lambda: train_adversarial(log_p, truth, steps=steps),
        "Implicit + KIVI": lambda: train_kivi(log_p, truth, steps=steps),
        "SIVI": lambda: train_sivi(log_p, truth, steps=steps),
    }
    scores = {m: [] for m in methods}
    first = {}
    for seed in range(seeds):
        for name, fn in methods.items():
            torch.manual_seed(seed)
            sampler, hist = fn()
            scores[name].append(evaluate(sampler, truth))
            if seed == 0:
                first[name] = (sampler, hist)
            print(f"seed {seed}  {name:30s} MMD = {scores[name][-1]:.4f}")

    print("\n=== MMD to ground truth (mean +- std over seeds; lower is better) ===")
    for name, v in scores.items():
        print(f"{name:30s} {np.mean(v):.4f} +- {np.std(v):.4f}")

    # scatter plots
    fig, axes = plt.subplots(1, len(methods) + 1, figsize=(4.2 * (len(methods) + 1), 4.2), sharex=True, sharey=True)
    axes[0].scatter(*truth.T, s=3, alpha=0.4); axes[0].set_title(f"True ({target})")
    for ax, (name, (sampler, _)) in zip(axes[1:], first.items()):
        with torch.no_grad():
            z = sampler(2000)
            ax.scatter(*z.T, s=3, alpha=0.4, c="tab:orange")
            ax.set_title(f"{name}\nMMD={np.mean(scores[name]):.3f}", fontsize=9)
    plt.tight_layout(); plt.savefig(f"results_{target}.png", dpi=130); plt.close()

    # training curves (MMD vs step) for the implicit methods
    plt.figure(figsize=(6, 4))
    for name, (_, hist) in first.items():
        if hist:
            h = np.array(hist)
            plt.plot(h[:, 0], h[:, 1], label=name)
    plt.yscale("log"); plt.xlabel("generator step"); plt.ylabel("MMD to truth"); plt.legend()
    plt.tight_layout(); plt.savefig(f"curves_{target}.png", dpi=130); plt.close()

    if ablate:
        print("\n=== Ablation: discriminator steps per generator step (adversarial DRE) ===")
        for ds in (1, 5, 10):
            v = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                sampler, _ = train_adversarial(log_p, truth, steps=steps, d_steps=ds)
                v.append(evaluate(sampler, truth))
            print(f"d_steps={ds:2d}: MMD {np.mean(v):.4f} +- {np.std(v):.4f}")
        print("\n=== Ablation: KIVI lambda (bias-variance knob) ===")
        for lam in (1e-1, 1e-2, 1e-3):
            v = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                sampler, _ = train_kivi(log_p, truth, steps=steps, lam=lam)
                v.append(evaluate(sampler, truth))
            print(f"lam={lam:g}: MMD {np.mean(v):.4f} +- {np.std(v):.4f}")
        print("\n=== Ablation: SIVI K (bound tightness) ===")
        for K in (1, 10, 50):
            v = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                sampler, _ = train_sivi(log_p, truth, steps=steps, K=K)
                v.append(evaluate(sampler, truth))
            print(f"K={K:3d}: MMD {np.mean(v):.4f} +- {np.std(v):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=list(TARGETS), default="banana")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--ablate", action="store_true")
    a = ap.parse_args()
    run(a.target, a.seeds, a.steps, a.ablate)
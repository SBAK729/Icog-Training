"""
Diagnostics for the implicit-VI experiments.
Put this next to implicitVI.py (change the import below if your file has another name).

  python diagnostics.py kivi-check   # TEST 1+2: is the KIVI KL estimate / objective trustworthy? (fast, ~1 min)
  python diagnostics.py kivi-sweep   # TEST 3: does ANY (n, lambda) make KIVI work on banana?   (slow)
  python diagnostics.py tails        # TEST 4: tail overshoot (adversarial) / truncation (SIVI)   (medium)
"""
import math
import sys

import torch

from implicitVI import (DIM, banana_target, ac_stats, standardize, log_r, kivi_T,
                        train_kivi, train_adversarial, train_sivi, evaluate)

S, SIG = 1.5, 0.5                      # must match banana_target defaults
log_p, sample = banana_target(S=S, B=0.25, SIG=SIG)
LOG_NORM = math.log(S * SIG * 2 * math.pi)          # log_p(z) = log q_banana(z) + LOG_NORM
logq_banana = lambda z: log_p(z) - LOG_NORM         # exact normalised log-density of the banana
LAMS = (0.1, 0.03, 0.01, 0.003, 0.001)


def kivi_T_at(z, lam):
    """Exactly what train_kivi does for one batch: AC stats, standardise, evaluate at the same samples."""
    mu, L = ac_stats(z)
    zh = standardize(z, mu, L)
    return mu, L, kivi_T(zh, zh, torch.randn(len(z), DIM), lam)


@torch.no_grad()
def kivi_check():
    torch.manual_seed(0)
    # ---- TEST 1: KL estimate vs exact value, with q = the TRUE banana -------------------------
    big = sample(200000)
    mu, L = ac_stats(big)
    true_kl = (logq_banana(big) - log_r(big, mu, L)).mean().item()
    print(f"TEST 1: q = true banana, r = moment-matched Gaussian.  exact KL(q||r) = {true_kl:.3f}")
    print("        (my numpy check of the paper's estimator gave roughly 0.3-0.45 for lam 0.1-0.01,")
    print("         i.e. biased LOW but not wild; lam=0.001 overshoots.)")
    for lam in LAMS:
        est = torch.tensor([kivi_T_at(sample(200), lam)[2].mean().item() for _ in range(10)])
        print(f"        lam={lam:<6}  KIVI estimate = {est.mean():.3f} +- {est.std():.3f}")

    # ---- TEST 2: does the objective still rank the TRUE banana best? -------------------------
    print("\nTEST 2: -ELBO estimate for the true banana (scale 1.0) vs shrunk copies z = c*x.")
    print("        The exact -ELBO is minimised at c = 1. If a KIVI row is minimised at c < 1,")
    print("        the objective itself rewards collapse (estimator bias, not optimisation).")
    scales = (1.0, 0.7, 0.5, 0.3)
    exact = []
    for c in scales:
        v = []
        for _ in range(10):
            x = sample(200)
            z = c * x
            v.append((logq_banana(x) - DIM * math.log(c) - log_p(z)).mean())
        exact.append(torch.stack(v).mean().item())
    print("        scale c      " + "  ".join(f"{c:>8}" for c in scales))
    print("        exact        " + "  ".join(f"{e:8.3f}" for e in exact) + f"   argmin c = {scales[int(torch.tensor(exact).argmin())]}")
    for lam in LAMS:
        row = []
        for c in scales:
            v = []
            for _ in range(10):
                z = c * sample(200)
                m, Lc, T = kivi_T_at(z, lam)
                v.append((log_r(z, m, Lc) + T - log_p(z)).mean())
            row.append(torch.stack(v).mean().item())
        print(f"        KIVI lam={lam:<5}" + "  ".join(f"{r:8.3f}" for r in row) + f"   argmin c = {scales[int(torch.tensor(row).argmin())]}")


def kivi_sweep():
    truth = sample(2000)
    print("TEST 3: KIVI on banana, 2000 steps, 3 seeds.  std ratio = sample std / true std (1.0 is ideal)")
    for n in (200, 500):
        for lam in LAMS:
            mm, sr = [], []
            for seed in range(3):
                torch.manual_seed(seed)
                sampler, _ = train_kivi(log_p, truth, steps=2000, n=n, lam=lam)
                with torch.no_grad():
                    z = sampler(2000)
                mm.append(evaluate(sampler, truth))
                sr.append((z.std(0) / truth.std(0)))
            mm = torch.tensor(mm)
            sr = torch.stack(sr).mean(0)
            print(f"  n={n:<4} lam={lam:<6} MMD {mm.mean():.4f} +- {mm.std():.4f}   std ratio = [{sr[0]:.2f}, {sr[1]:.2f}]")


def tails():
    truth = sample(20000)
    thr = torch.quantile(log_p(truth), 0.001)          # density level that only 0.1% of TRUE samples fall below
    ref = truth[:2000]
    print("TEST 4: fraction of samples in the far tail (true value = 0.001) and std ratio (ideal 1.0)")

    def report(name, make):
        fr, sr = [], []
        for seed in range(3):
            torch.manual_seed(seed)
            sampler = make()
            with torch.no_grad():
                z = sampler(5000)
            fr.append((log_p(z) < thr).float().mean().item())
            sr.append((z.std(0) / truth.std(0)))
        sr = torch.stack(sr).mean(0)
        print(f"  {name:<28} tail fraction {sum(fr) / len(fr):.4f}   std ratio = [{sr[0]:.2f}, {sr[1]:.2f}]")

    for ds in (1, 5, 10):
        report(f"adversarial d_steps={ds}", lambda ds=ds: train_adversarial(log_p, ref, steps=2000, d_steps=ds)[0])
    for K in (1, 10, 50, 200):
        report(f"SIVI K={K}", lambda K=K: train_sivi(log_p, ref, steps=2000, K=K)[0])


if __name__ == "__main__":
    cmds = {"kivi-check": kivi_check, "kivi-sweep": kivi_sweep, "tails": tails}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]]()
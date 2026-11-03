"""
parameter_recovery.py -- simulate synthetic participants on the
RL_three_cond design, refit them, and check whether the generating
parameters come back.

    python parameter_recovery.py            # all scenarios, 100 agents each
    python parameter_recovery.py --n 40     # quicker

Writes recovery_<scenario>.csv and recovery.png. A parameter whose
true-vs-recovered correlation is low (or that trades off with another
parameter) should not be interpreted as an individual difference, however
well the model fits.
"""
import argparse
import zlib
import multiprocessing as mp
import numpy as np
import pandas as pd
import opal_star as om
import fit

# generating ranges (uniform)
RANGES = dict(alpha_a=(0.05, 0.9), alpha_c=(0.05, 0.9), beta=(0.3, 8.0), k=(0.0, 30.0),
              rho_base=(-0.8, 0.8))

SCENARIOS = {
    # name: (config, free parameters)
    "bayes_context_relative": (om.ModelConfig(critic="bayes"), ["alpha_a", "beta"]),
    "bayes_context_absolute": (om.ModelConfig(critic="bayes", richness="absolute"), ["alpha_a", "beta"]),
    "deltapair_context_relative": (om.ModelConfig(critic="delta_pair"), ["alpha_a", "alpha_c", "beta"]),
    "bayes_context_relative_kfree": (om.ModelConfig(critic="bayes"), ["alpha_a", "beta", "k"]),
    "bayes_context_relative_k0_rhofree": (om.ModelConfig(critic="bayes"), ["alpha_a", "beta", "rho_base"]),
}


def one_agent(args):
    name, i = args
    cfg, free = SCENARIOS[name]
    rng = np.random.default_rng([zlib.crc32(name.encode()), i])
    true = {p: rng.uniform(*RANGES[p]) for p in free}
    fixed = {"k": 0.0} if name.endswith("k0_rhofree") else {}
    task = om.make_design(rng)
    sim = om.simulate({**fixed, **true}, task, cfg, rng=rng)
    res = fit.fit_subject(task, sim["choices"], sim["outcomes"], cfg, free=free,
                          fixed=fixed, n_starts=8, seed=i)
    row = {"agent": i}
    for p in free:
        row[f"true_{p}"] = true[p]
        row[f"fit_{p}"] = res["params"][p]
    row["nll"] = res["nll"]
    row["acc_train"] = np.mean([c == (l if task.p_better[l] > task.p_better[r] else r)
                                for c, l, r in zip(sim["choices"], task.left, task.right)
                                ][: int((~task.is_test).sum())])
    return row


def summarise(name, df, free):
    print(f"\n== {name}  (n={len(df)}, mean training accuracy {df.acc_train.mean():.2f})")
    for p in free:
        r = np.corrcoef(df[f"true_{p}"], df[f"fit_{p}"])[0, 1]
        rs = pd.Series(df[f"true_{p}"]).corr(df[f"fit_{p}"], method="spearman")
        print(f"   {p:<9} r = {r:5.2f}   spearman = {rs:5.2f}")
    fits = df[[f"fit_{p}" for p in free]]
    if len(free) > 1:
        c = fits.corr(method="spearman").values
        off = [(free[a], free[b], c[a, b]) for a in range(len(free)) for b in range(a + 1, len(free))]
        print("   between fitted params (spearman): "
              + ", ".join(f"{a}~{b} {v:.2f}" for a, b, v in off))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {}
    with mp.Pool() as pool:
        for name in a.scenarios:
            rows = pool.map(one_agent, [(name, i) for i in range(a.n)])
            df = pd.DataFrame(rows)
            df.to_csv(f"recovery_{name}.csv", index=False)
            results[name] = df
            summarise(name, df, SCENARIOS[name][1])

    nrow = len(results)
    ncol = max(len(SCENARIOS[n][1]) for n in results)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow), squeeze=False)
    for i, (name, df) in enumerate(results.items()):
        free = SCENARIOS[name][1]
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(free):
                ax.axis("off")
                continue
            p = free[j]
            x, y = df[f"true_{p}"], df[f"fit_{p}"]
            ax.scatter(x, y, s=10, alpha=0.6, color="#3b6ea5")
            lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
            ax.plot([lo, hi], [lo, hi], color="#999", lw=1, ls="--")
            ax.set_title(f"{p}  r={np.corrcoef(x, y)[0, 1]:.2f}", fontsize=9)
            ax.set_xlabel("true", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{name}\nfitted", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig("recovery.png", dpi=130)
    print("\nsaved recovery.png")

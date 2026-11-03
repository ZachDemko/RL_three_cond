"""
Equivalence test: does opal_star.run_model reproduce the original OpAL class
(opal-star/opal/opal.py) exactly?

The original class is driven on the RL_three_cond structure with the same
loop the authors use in learning.py / palminteri.py (calc_rho with
mod="beta" -> policy_subset -> critic -> act). It samples its own choices
and outcomes. Those are then replayed through run_model, and the per-trial
choice probabilities and final actor/critic values must match.

Only configurations that exist in the original code can be compared:
meta_scope="pooled", richness="relative". For the Bayes critic the original
PE uses r_mag[0]/l_mag[0] for every option, so that comparison uses a design
where all options share gain magnitudes.

Usage:  python tests/test_equivalence.py [/path/to/opal-star/opal]
"""
import sys
import copy
import numpy as np

import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # modeling/
import opal_star as om

# default: RL_three_cond and opal-star side by side in the same folder
opal_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "..", "opal-star", "opal")
sys.path.insert(0, opal_dir)
if not hasattr(np, "int"):
    np.int = int  # opal.py uses np.int, removed in numpy >= 1.24
from opal import OpAL  # noqa: E402


def run_original(task, crit, params, seed):
    np.random.seed(seed)
    alpha_c, alpha_a, beta = params["alpha_c"], params["alpha_a"], params["beta"]
    k, phi, T = params["k"], params["phi"], params["T"]
    train = np.where(~task.is_test)[0]
    n = len(train)
    if crit == "Bayes-SA":
        # OpAL.__init__ crashes for Bayes-SA with != 2 options (it adds the
        # length-2 v0 to an (n, n_options) array for the Palminteri "Q"
        # attribute). Build with "SA", then install the Bayes critic exactly
        # as init_crit("Bayes-SA") would with v0 = [0, 0]: all ones.
        st = OpAL(n, "SA", 0.0, task.n_options, task.p_better, task.opt_better.copy(),
                  task.opt_worse.copy(), anneal=True, use_var=True, T=T)
        st.crit = "Bayes-SA"
        st.V = np.ones((n + 1, task.n_options * 2))
    else:
        st = OpAL(n, crit, params["v0"], task.n_options, task.p_better, task.opt_better.copy(),
                  task.opt_worse.copy(), anneal=True, use_var=True, T=T)
    st.ctx_order = task.opt_pair[task.left[train]]
    all_actions = np.arange(task.n_options)
    for t in range(n):
        st.idx = t
        # --- learning.py calc_rho, mod == "beta", variant None (verbatim logic)
        mean = st.mean[t]
        thresh = phi * st.std[t]
        if (mean - thresh) > .5 or (mean + thresh) < .5:
            st.rho[t] = (mean - .5) * k + 0.0
        else:
            st.rho[t] = 0.0
        st.beta_g[t] = np.max([0, beta * (1 + st.rho[t])])
        st.beta_n[t] = np.max([0, beta * (1 - st.rho[t])])
        i = train[t]
        st.policy_subset(np.array([task.left[i], task.right[i]]), all_actions, st.ctx_order[t])
        st.critic(alpha_c)
        st.act(alpha_a, norm=False, hebb=True)
    p_chosen = st.SM[np.arange(n), st.C]
    outcome = np.where(st.R == 1, task.opt_better[st.C], task.opt_worse[st.C])
    if crit == "Bayes-SA":
        crit_final = st.V[n, ::2] / (st.V[n, ::2] + st.V[n, 1::2])
    else:
        crit_final = st.V[n]
    return train, st.C, outcome, p_chosen, st.QG[n], st.QN[n], crit_final


def check(name, crit_orig, crit_new, task, params, seed):
    train, C, O, p_orig, G_orig, N_orig, V_orig = run_original(task, crit_orig, params, seed)
    choices = np.full(task.n_trials, -1)
    outcomes = np.full(task.n_trials, np.nan)
    choices[train], outcomes[train] = C, O
    # learning trials only (original code has no test phase in this loop)
    tr_task = copy.deepcopy(task)
    for f in ("left", "right", "is_test"):
        setattr(tr_task, f, getattr(task, f)[train])
    cfg = om.ModelConfig(critic=crit_new, meta_scope="pooled", richness="relative",
                         anneal="variance", fit_phases=("train",))
    res = om.run_model(params, tr_task, cfg, choices=choices[train], outcomes=outcomes[train])
    errs = dict(p_choice=np.max(np.abs(res["p_choice"] - p_orig)),
                G=np.max(np.abs(res["G"] - G_orig)),
                N=np.max(np.abs(res["N"] - N_orig)),
                critic=np.max(np.abs(res["critic"] - V_orig)))
    ok = all(v < 1e-10 for v in errs.values())
    print(f"{'PASS' if ok else 'FAIL'}  {name:<28} seed={seed}  max abs diff: "
          + ", ".join(f"{k}={v:.1e}" for k, v in errs.items()))
    return ok


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    task = om.make_design(rng)
    gain_only = copy.deepcopy(task)
    gain_only.opt_better[:] = 1.0
    gain_only.opt_worse[:] = 0.0
    all_ok = True
    for seed in (1, 2, 3):
        prm = dict(om.DEFAULT_PARAMS, alpha_a=0.3, alpha_c=0.2, beta=2.0, v0=0.0)
        all_ok &= check("delta_option (crit='SA')", "SA", "delta_option", task, prm, seed)
        all_ok &= check("delta_pair (crit='S-ctx')", "S-ctx", "delta_pair", task, prm, seed)
        all_ok &= check("bayes (crit='Bayes-SA')", "Bayes-SA", "bayes", gain_only, prm, seed)
        # a high-learning-rate / low-beta setting that exercises the clipping at 0
        prm2 = dict(om.DEFAULT_PARAMS, alpha_a=0.95, alpha_c=0.9, beta=0.5, v0=0.0, T=100.0)
        all_ok &= check("delta_pair, alpha_a=.95", "S-ctx", "delta_pair", task, prm2, seed)
    print("ALL PASS" if all_ok else "SOME FAILED")
    sys.exit(0 if all_ok else 1)

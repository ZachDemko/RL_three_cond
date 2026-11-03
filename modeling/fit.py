"""
fit.py -- maximum-likelihood fitting of OpAL* to one participant.

Example
-------
    from load_data import load_session
    import opal_star as om, fit

    df = load_session("results/RL_results_RLP002_20250917_140523.mat")
    task, choices, outcomes = om.task_from_dataframe(df)
    cfg = om.ModelConfig(critic="bayes")             # paper's main OpAL*
    res = fit.fit_subject(task, choices, outcomes, cfg,
                          free=["alpha_a", "beta"])  # k, phi, T fixed
    print(res)

Multi-start L-BFGS-B within PARAM_BOUNDS. Note that the meta-critic (and
therefore rho) depends only on the outcome history, not on alpha_a/beta, so
the likelihood surface is smooth in the learning parameters apart from the
max(0, .) clipping of G, N, beta_G, beta_N.
"""
import numpy as np
from scipy.optimize import minimize
import opal_star as om


def default_free(config):
    """Free parameters that match Jaskir & Frank's optimisation: actor
    learning rate and softmax gain, plus the critic learning rate when the
    critic is a delta rule."""
    return ["alpha_a", "beta"] if config.critic == "bayes" else ["alpha_a", "alpha_c", "beta"]


def fit_subject(task, choices, outcomes, config, free=None, fixed=None,
                n_starts=10, seed=0, bounds=None):
    free = free or default_free(config)
    bnds = [(bounds or {}).get(n, om.PARAM_BOUNDS[n]) for n in free]
    rng = np.random.default_rng(seed)
    best = None
    for i in range(n_starts):
        x0 = [rng.uniform(lo + 0.05 * (hi - lo), lo + 0.5 * (hi - lo)) for lo, hi in bnds]
        r = minimize(om.negloglik, x0, args=(free, task, choices, outcomes, config, fixed),
                     method="L-BFGS-B", bounds=bnds)
        if best is None or r.fun < best.fun:
            best = r
    in_fit = ((task.is_test & ("test" in config.fit_phases))
              | (~task.is_test & ("train" in config.fit_phases)))
    n_obs = int(np.sum(in_fit & (np.asarray(choices) >= 0)))
    nll = float(best.fun)
    return dict(params={n: float(v) for n, v in zip(free, best.x)}, nll=nll, n_obs=n_obs,
                aic=2 * nll + 2 * len(free), bic=float(2 * nll + len(free) * np.log(n_obs)),
                converged=bool(best.success))

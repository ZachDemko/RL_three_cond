"""
opal_star.py -- OpAL* (Jaskir & Frank, 2023, eLife) adapted to the
RL_three_cond task (gain-only, loss-only and mixed training blocks with
fixed stimulus pairs, followed by a no-feedback transfer test over all
28 pairs).

One function, `run_model`, implements the algorithm. It is used both
  * to compute the likelihood of a participant's observed choices
    (choices and outcomes supplied -> `negloglik`), and
  * to generate synthetic data (choices and outcomes sampled -> `simulate`),
so the fitted model and the generative model can never drift apart.

Every equation is annotated with the function in opal-star/opal/opal.py or
opal-star/opal/learning.py it was extracted from. Choices that the original
code does not make for us (because it never simulated this task) are marked
"TASK DECISION" and are configurable through `ModelConfig`; see README.md.
"""
from dataclasses import dataclass, field
import math
import numpy as np

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
# Defaults for fixed parameters follow Jaskir & Frank (2023): k = 20, phi = 1,
# T = 10 were fixed in all their simulations; only the actor learning rate and
# the softmax gain were optimised (plus the critic learning rate for the
# delta-rule critic variants).
DEFAULT_PARAMS = dict(
    alpha_a=0.1,   # actor (G/N) learning rate
    alpha_c=0.1,   # critic learning rate (only used by delta-rule critics)
    beta=1.0,      # overall softmax gain
    k=20.0,        # strength of dopamine (rho) modulation by richness
    phi=1.0,       # # of meta-critic SDs required before rho is modulated
    T=10.0,        # annealing constant for the actor learning rate
    rho_base=0.0,  # baseline rho during learning ("baselinerho"/"rho" in learning.py)
    rho_test=0.0,  # rho during the no-feedback test (palminteri.py uses 0)
    v0=0.0,        # initial critic value (delta-rule critics only)
)

PARAM_BOUNDS = dict(
    alpha_a=(1e-4, 1.0),
    alpha_c=(1e-4, 1.0),
    beta=(1e-3, 30.0),
    k=(0.0, 50.0),
    phi=(0.0, 5.0),
    T=(0.1, 1000.0),
    rho_base=(-1.0, 1.0),
    rho_test=(-1.0, 1.0),
    v0=(-1.0, 1.0),
)


@dataclass
class ModelConfig:
    # Critic that generates the prediction error.
    #   "bayes"        - beta distribution per option (crit="Bayes-SA"); the
    #                    critic in the paper's main OpAL* simulations. No
    #                    critic learning rate.
    #   "delta_option" - delta-rule Q(option) (crit="SA"; the "rlCrit"
    #                    version in complexity_revisions.py). Uses alpha_c.
    #   "delta_pair"   - delta-rule V(pair) (crit="S-ctx"; how the authors
    #                    simulated the Palminteri et al. 2015 task, which has
    #                    the same pair structure as yours). Uses alpha_c.
    critic: str = "bayes"
    # TASK DECISION -- which outcomes feed the meta-critic that sets rho.
    #   "context" - one meta-critic for the gain context, one for the loss
    #               context (rho on a trial reflects that context's richness)
    #   "pooled"  - one meta-critic over all options (what the original code
    #               does, since it only ever simulated a single environment)
    meta_scope: str = "context"
    # TASK DECISION -- what counts as "rich" in the loss context.
    #   "relative" - outcome coded as better (1) / worse (0) outcome of its
    #                own context, so avoiding a loss counts like a win. This
    #                is what the original code does (R indicator with
    #                r_mag/l_mag per option, cf. palminteri.py).
    #   "absolute" - outcome rescaled over the whole task range
    #                (-1 -> 0, 0 -> .5, +1 -> 1), so the loss context reads
    #                as lean and the gain context as rich. EXTENSION: not in
    #                the original code.
    richness: str = "relative"
    # Actor learning-rate annealing (opal.py act()).
    #   "variance" - alpha_a / (1 + 1/(var*T*10))  (anneal=True, use_var=True)
    #   "trial"    - alpha_a / (1 + t/T)           (anneal=True, use_var=False)
    #   "none"
    anneal: str = "variance"
    # Which phases contribute to the likelihood.
    fit_phases: tuple = ("train", "test")


# ---------------------------------------------------------------------------
# Task representation
# ---------------------------------------------------------------------------
@dataclass
class Task:
    """Trial-by-trial description of one session, in model indices.

    left, right : option indices (0..n_options-1) shown on each trial
    is_test     : True for no-feedback test trials
    opt_context : +1 (gain) / -1 (loss) for each option
    opt_pair    : training-pair index for each option
    opt_better  : the better outcome of each option's context (gain 1, loss 0)
    opt_worse   : the worse outcome (gain 0, loss -1)
    p_better    : P(better outcome) per option (only needed to simulate)
    stim_ids    : original stimulus ID of each option index
    """
    left: np.ndarray
    right: np.ndarray
    is_test: np.ndarray
    opt_context: np.ndarray
    opt_pair: np.ndarray
    opt_better: np.ndarray
    opt_worse: np.ndarray
    p_better: np.ndarray = None
    stim_ids: np.ndarray = None

    @property
    def n_options(self):
        return len(self.opt_context)

    @property
    def n_trials(self):
        return len(self.left)


def task_from_dataframe(df):
    """Build a Task plus observed choice/outcome arrays from load_data output.

    Returns (task, choices, outcomes) where choices are option indices
    (-1 = no response) and outcomes are the feedback actually shown.
    """
    stims = sorted(set(df.stim_left) | set(df.stim_right))
    idx = {s: i for i, s in enumerate(stims)}
    train = df[df.phase == "train"]
    ctx = {}
    pairs = {}
    for _, r in train.iterrows():
        for s in (r.stim_left, r.stim_right):
            ctx[s] = r.true_context
        key = tuple(sorted((r.stim_left, r.stim_right)))
        pairs.setdefault(key, len(pairs))
    opt_context = np.array([ctx[s] for s in stims])
    opt_pair = np.zeros(len(stims), dtype=int)
    for (a, b), p in pairs.items():
        opt_pair[idx[a]] = p
        opt_pair[idx[b]] = p
    task = Task(
        left=df.stim_left.map(idx).values,
        right=df.stim_right.map(idx).values,
        is_test=(df.phase == "test").values,
        opt_context=opt_context,
        opt_pair=opt_pair,
        opt_better=np.where(opt_context == 1, 1.0, 0.0),
        opt_worse=np.where(opt_context == 1, 0.0, -1.0),
        stim_ids=np.array(stims),
    )
    choices = np.array([idx[c] if c == c else -1 for c in df.choice])  # NaN -> -1
    outcomes = df.outcome_shown.values.astype(float)
    return task, choices, outcomes


def make_design(rng, n_per_pair_single=48, n_per_pair_mixed=24, test_reps=5,
                probs=((0.80, 0.20), (0.65, 0.35))):
    """Synthetic session with the same structure as runTask.m (without the
    mixed-block labelling bug). Options 0-3 are gain stimuli (pairs 0-1),
    options 4-7 loss stimuli (pairs 2-3). `probs` are P(win) for gain pairs
    and P(loss) for loss pairs, as in runTask.m."""
    gain_pairs = [(0, 1), (2, 3)]
    loss_pairs = [(4, 5), (6, 7)]
    p_better = np.zeros(8)
    for (a, b), (pa, pb) in zip(gain_pairs, probs):
        p_better[a], p_better[b] = pa, pb
    for (a, b), (pa, pb) in zip(loss_pairs, probs):
        p_better[a], p_better[b] = 1 - pa, 1 - pb  # P(no loss)

    def block(pairs, n):
        trials = [p if i % 2 == 0 else p[::-1] for p in pairs for i in range(n)]
        order = rng.permutation(len(trials))
        return [trials[i] for i in order]

    train = (block(gain_pairs, n_per_pair_single) + block(loss_pairs, n_per_pair_single)
             + block(gain_pairs + loss_pairs, n_per_pair_mixed)
             + block(gain_pairs + loss_pairs, n_per_pair_mixed))
    test = []
    for a in range(8):
        for b in range(a + 1, 8):
            test += [(a, b) if r % 2 == 0 else (b, a) for r in range(test_reps)]
    test = [test[i] for i in rng.permutation(len(test))]
    lr = np.array(train + test)
    opt_context = np.array([1] * 4 + [-1] * 4)
    return Task(
        left=lr[:, 0], right=lr[:, 1],
        is_test=np.array([False] * len(train) + [True] * len(test)),
        opt_context=opt_context,
        opt_pair=np.array([0, 0, 1, 1, 2, 2, 3, 3]),
        opt_better=np.where(opt_context == 1, 1.0, 0.0),
        opt_worse=np.where(opt_context == 1, 0.0, -1.0),
        p_better=p_better,
        stim_ids=np.arange(1, 9),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _beta_mean_var(a, b):
    """Mean and variance of Beta(a, b) (scipy.stats.beta.stats(a, b, 'mv'))."""
    s = a + b
    return a / s, a * b / (s * s * (s + 1.0))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
def run_model(params, task, config, choices=None, outcomes=None, rng=None,
              trace=False):
    """Run OpAL* through one session.

    params   : dict of parameter values (missing keys -> DEFAULT_PARAMS)
    task     : Task
    config   : ModelConfig
    choices  : observed option index per trial (-1 = no response). If None,
               choices are sampled from the model (simulation mode).
    outcomes : observed outcome per trial (feedback shown). If None,
               outcomes are sampled from task.p_better.
    trace    : if True, also return per-trial internals for plotting.

    Returns dict with 'loglik' (sum over config.fit_phases), 'p_choice'
    (model probability of the chosen option per trial, NaN if not
    applicable), 'choices', 'outcomes', and optionally 'trace'.
    """
    p = dict(DEFAULT_PARAMS)
    p.update(params)
    alpha_a, alpha_c, beta = p["alpha_a"], p["alpha_c"], p["beta"]
    k, phi, T = p["k"], p["phi"], p["T"]
    simulate = choices is None
    if simulate and rng is None:
        rng = np.random.default_rng()
    if simulate and outcomes is None and task.p_better is None:
        raise ValueError("simulation needs task.p_better")

    n_opt = task.n_options
    n_trials = task.n_trials
    better = task.opt_better.tolist()
    worse = task.opt_worse.tolist()
    opt_ctx = task.opt_context.tolist()
    opt_pair = task.opt_pair.tolist()
    left = task.left.tolist()
    right = task.right.tolist()
    is_test = task.is_test.tolist()

    # --- Actors: Go (G, direct pathway) and NoGo (N, indirect pathway) ---
    # opal.py __init__: QG = QN = 1 for every option.
    G = [1.0] * n_opt
    N = [1.0] * n_opt

    # --- Critic ---
    crit = config.critic
    if crit == "bayes":
        # opal.py init_crit("Bayes-SA"): Beta(1, 1) per option (v0 = [0, 0]).
        ca = [1.0] * n_opt
        cb = [1.0] * n_opt
    elif crit == "delta_option":
        Q = [p["v0"]] * n_opt                          # init_crit("SA")
    elif crit == "delta_pair":
        Q = [p["v0"]] * (max(opt_pair) + 1)            # init_crit("S-ctx")
    else:
        raise ValueError(f"unknown critic {crit!r}")

    # --- Meta-critic: estimate of how rich the environment is ---
    # Scopes: "context" -> key +1 / -1; "pooled" -> key 0 for every option.
    if config.meta_scope == "context":
        scope_of = opt_ctx
        scopes = sorted(set(opt_ctx))
    elif config.meta_scope == "pooled":
        scope_of = [0] * n_opt
        scopes = [0]
    else:
        raise ValueError(f"unknown meta_scope {config.meta_scope!r}")
    n_in_scope = {s: scope_of.count(s) for s in scopes}
    succ = {s: 0.0 for s in scopes}     # summed "rich" evidence
    fail = {s: 0.0 for s in scopes}
    seen = {s: False for s in scopes}

    def meta_beta(s):
        """Parameters of the meta-critic Beta for scope s.

        Bayes critic (opal.py critic(), "Bayes-SA" branch): mean of the
        per-option alphas and betas -> 1 + successes / n_options.
        Delta critics ("SA"/"S-ctx" branches): a separate count that starts
        at Beta(1, 1) and, after the first update, is divided by n_options:
        (1 + successes) / n_options. (Yes, the two differ; this mirrors the
        original code exactly. Before any update both are Beta(1, 1).)
        """
        n = n_in_scope[s]
        if crit == "bayes":
            return 1.0 + succ[s] / n, 1.0 + fail[s] / n
        if not seen[s]:
            return 1.0, 1.0
        return (1.0 + succ[s]) / n, (1.0 + fail[s]) / n

    loglik = 0.0
    p_choice = np.full(n_trials, np.nan)
    ch_out = np.full(n_trials, -1, dtype=int)
    oc_out = np.full(n_trials, np.nan)
    tr = {key: np.full(n_trials, np.nan) for key in
          ("rho", "beta_g", "beta_n", "meta_mean", "meta_sd", "pe", "alpha_eff")} if trace else None
    if trace:
        tr["G"] = np.full((n_trials + 1, n_opt), np.nan)
        tr["N"] = np.full((n_trials + 1, n_opt), np.nan)
        tr["G"][0], tr["N"][0] = G, N
    fit_train = "train" in config.fit_phases
    fit_test = "test" in config.fit_phases
    t_learn = 0  # learning-trial counter for "trial" annealing

    for t in range(n_trials):
        a_opt, b_opt = left[t], right[t]

        # ---------- 1. Dopamine state rho (learning.py calc_rho, mod="beta") ----
        if is_test[t]:
            # palminteri.py post-learning test: rho fixed (0), no learning.
            rho = p["rho_test"]
            var = None
        else:
            s = scope_of[a_opt]
            ma, mb = meta_beta(s)
            mean, var = _beta_mean_var(ma, mb)
            sd = math.sqrt(var)
            # Only modulate once the meta-critic is confident that the
            # environment is above or below chance (phi SDs away from .5).
            if (mean - phi * sd) > 0.5 or (mean + phi * sd) < 0.5:
                rho = k * (mean - 0.5) + p["rho_base"]
            else:
                rho = p["rho_base"]
            if trace:
                tr["meta_mean"][t], tr["meta_sd"][t] = mean, sd

        # ---------- 2. Choice (calc_rho + opal.py policy_subset) -------------
        # rho > 0 (rich): weight the Go actor more; rho < 0 (lean): NoGo.
        beta_g = max(0.0, beta * (1.0 + rho))
        beta_n = max(0.0, beta * (1.0 - rho))
        act_a = beta_g * G[a_opt] - beta_n * N[a_opt]
        act_b = beta_g * G[b_opt] - beta_n * N[b_opt]
        # two-option softmax == logistic of the activation difference
        d = act_a - act_b
        if d >= 0:
            pa = 1.0 / (1.0 + math.exp(-d))
        else:
            e = math.exp(d)
            pa = e / (1.0 + e)
        if trace:
            tr["rho"][t], tr["beta_g"][t], tr["beta_n"][t] = rho, beta_g, beta_n

        if simulate:
            c = a_opt if rng.random() < pa else b_opt
        else:
            c = choices[t]
            if c < 0:            # no response: no choice, no feedback, no learning
                if trace:
                    tr["G"][t + 1], tr["N"][t + 1] = G, N
                continue
            if c != a_opt and c != b_opt:
                raise ValueError(f"trial {t}: choice {c} not among options ({a_opt}, {b_opt})")
        pc = pa if c == a_opt else 1.0 - pa
        pc = min(max(pc, 1e-300), 1.0)
        p_choice[t] = pc
        ch_out[t] = c
        if (is_test[t] and fit_test) or (not is_test[t] and fit_train):
            loglik += math.log(pc)

        if is_test[t]:
            if trace:
                tr["G"][t + 1], tr["N"][t + 1] = G, N
            continue

        # ---------- 3. Outcome -------------------------------------------------
        if simulate and outcomes is None:
            o = better[c] if rng.random() < task.p_better[c] else worse[c]
        else:
            o = outcomes[t]
        oc_out[t] = o
        R = 1.0 if o == better[c] else 0.0   # opal.py: R indicator of "reward"

        # ---------- 4. Critic prediction error (opal.py policy_subset) ---------
        if crit == "bayes":
            m = ca[c] / (ca[c] + cb[c])
            expected = better[c] * m + worse[c] * (1.0 - m)
            # (original uses r_mag[0], l_mag[0] for every option because all
            # its options shared magnitudes; here each option uses its own
            # context's magnitudes)
        elif crit == "delta_option":
            expected = Q[c]
        else:
            expected = Q[opt_pair[c]]
        pe = o - expected

        # ---------- 5. Critic + meta-critic update (opal.py critic()) ----------
        if crit == "bayes":
            ca[c] += R
            cb[c] += 1.0 - R
        elif crit == "delta_option":
            Q[c] += alpha_c * pe
        else:
            Q[opt_pair[c]] += alpha_c * pe
        if config.richness == "relative":
            u = R
        elif config.richness == "absolute":
            u = (o + 1.0) / 2.0          # -1 -> 0, 0 -> .5, +1 -> 1
        else:
            raise ValueError(f"unknown richness {config.richness!r}")
        s = scope_of[c]
        succ[s] += u
        fail[s] += 1.0 - u
        seen[s] = True

        # ---------- 6. Actor update (opal.py act(), hebb=True) -----------------
        # PE normalisation (norm=True, mag=1 in the paper) is a no-op here
        # because outcomes span 1 unit within each context.
        if config.anneal == "variance":
            # uses the meta-critic variance from the start of this trial
            a_eff = alpha_a / (1.0 + 1.0 / (var * T * 10.0))
        elif config.anneal == "trial":
            a_eff = alpha_a / (1.0 + t_learn / T)
        else:
            a_eff = alpha_a
        # Three-factor Hebbian rule: the change is scaled by the current
        # weight, so G grows faster the larger it already is (and likewise N),
        # which is what lets G and N specialise in benefits vs costs.
        G[c] = max(0.0, G[c] + a_eff * G[c] * pe)
        N[c] = max(0.0, N[c] + a_eff * N[c] * (-pe))
        t_learn += 1
        if trace:
            tr["pe"][t], tr["alpha_eff"][t] = pe, a_eff
            tr["G"][t + 1], tr["N"][t + 1] = G, N

    out = dict(loglik=loglik, p_choice=p_choice, choices=ch_out, outcomes=oc_out,
               G=np.array(G), N=np.array(N))
    if crit == "bayes":
        out["critic"] = np.array(ca) / (np.array(ca) + np.array(cb))
    else:
        out["critic"] = np.array(Q)
    if trace:
        out["trace"] = tr
    return out


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------
def negloglik(theta, free, task, choices, outcomes, config, fixed=None):
    """Negative log-likelihood of the observed choices.

    theta : sequence of values for the parameter names in `free`
    free  : list of parameter names being estimated, e.g. ["alpha_a", "beta"]
    fixed : dict of any other parameter values (defaults otherwise)
    """
    params = dict(fixed or {})
    params.update(zip(free, theta))
    return -run_model(params, task, config, choices=choices, outcomes=outcomes)["loglik"]


def simulate(params, task, config, rng=None):
    """Generate synthetic choices and outcomes for one session."""
    return run_model(params, task, config, rng=rng)

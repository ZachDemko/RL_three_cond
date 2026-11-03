# OpAL* for RL_three_cond

A likelihood-based version of OpAL\* (Jaskir & Frank, 2023) for this task. It takes a candidate parameter set and returns the negative log-likelihood of the chosen options. The algorithm was pulled out of the generative code in [`opal-star`](https://github.com/amjaskir/opal-star) and reshaped to this task's structure. It was then checked against the original code, matching to machine precision (see *Verification*).

| File | What it does |
|---|---|
| `opal_star.py` | The model. `run_model()` implements OpAL\* once; `negloglik()` (fitting) and `simulate()` (synthetic data) both call it, so the fitted model and the generative model can't diverge. |
| `load_data.py` | Reads `results/*.mat` (v7.3 MATLAB tables, which scipy can't open) into a tidy DataFrame. Also reconstructs the feedback participants actually saw (see *Task bug*). |
| `fit.py` | Multi-start L-BFGS-B maximum likelihood for one participant. |
| `parameter_recovery.py` | Simulate → refit → compare, on the real task design. |
| `tests/test_equivalence.py` | Replays the authors' `OpAL` class on this task and checks that `run_model` reproduces it exactly. |

```python
from load_data import load_session
import opal_star as om, fit

df = load_session("../results/RL_results_RLP002_20250917_140523.mat")
task, choices, outcomes = om.task_from_dataframe(df)

# NLL for a candidate parameter set
om.negloglik([0.3, 2.0], ["alpha_a", "beta"], task, choices, outcomes, om.ModelConfig())

# maximum-likelihood fit
fit.fit_subject(task, choices, outcomes, om.ModelConfig(critic="bayes"), free=["alpha_a", "beta"])
```
Requires numpy, scipy, pandas, h5py (and matplotlib for the recovery plot).

---

## 1. The algorithm

OpAL\* is an actor–critic model of the basal ganglia. In the usual one-actor actor–critic, one weight per action learns "how good is this action." OpAL splits the actor in two, following the anatomy of the striatum (Collins & Frank, 2014):

* **G (Go, D1/direct pathway)**: learns the *benefits* of an action and grows after positive prediction errors.
* **N (NoGo, D2/indirect pathway)**: learns the *costs* of an action and grows after negative prediction errors.

OpAL\* (Jaskir & Frank, 2023) adds a mechanism that sets how much each actor counts at choice, based on whether the environment seems **rich** (mostly rewarding) or **lean**. The paper's normative argument is that in rich environments the best options are told apart by their benefits (so lean on G), and in lean environments by their costs (so lean on N).

Each training trial runs in this order (function names refer to `opal-star/opal/`):

**1. Dopamine state ρ** (`learning.py: calc_rho`, `mod="beta"`).
A *meta-critic* keeps a Beta distribution over "how often do outcomes here come out on the good side," with mean *m* and SD *s*. ρ changes only once the meta-critic is confident the environment is above or below chance:

  if *m − φs > .5* or *m + φs < .5*: ρ = k (m − .5) + ρ_base; otherwise ρ = ρ_base.

**2. Choice** (`calc_rho` + `opal.py: policy_subset`).

  β_G = max(0, β(1 + ρ)), β_N = max(0, β(1 − ρ))
  Act(a) = β_G·G(a) − β_N·N(a)
  P(a) = softmax over the two presented options = logistic(Act(left) − Act(right))

So ρ > 0 makes choice depend more on G (and with k = 20 it soon turns N off completely, since β_N floors at 0). ρ < 0 does the opposite.

**3. Prediction error** from the critic (`policy_subset`):
  δ = outcome − critic's expectation for the chosen option (or pair; see the critic options below).

**4. Critic update** (`opal.py: critic`). For the Bayes critic: add 1 to the chosen option's α if the better outcome occurred, otherwise to its β. For the delta-rule critics: V ← V + α_c·δ. The meta-critic counts get the same success/failure update.

**5. Actor update** (`opal.py: act`, `hebb=True`), the core of OpAL:

  G(c) ← max(0, G(c) + α·G(c)·δ)
  N(c) ← max(0, N(c) − α·N(c)·δ)

The `G(c)·δ` and `N(c)·δ` terms make this a **three-factor Hebbian** rule: the change depends on the dopamine signal (δ) *and* on the weight's current size. That's what makes the two actors specialize nonlinearly. G becomes most sensitive to differences among good options, and N to differences among bad ones (Collins & Frank, 2014, explain why that's useful). Both are floored at 0 because they represent firing rates.

**6. Annealing** (`act`, `anneal=True, use_var=True`): α = α_a / (1 + 1/(var·T·10)), where var is the meta-critic variance at the start of the trial. Learning slows as the model becomes more certain about the environment (by the end of this task the effective rate is about 30% of α_a).

**Test phase** (`notebooks/palminteri.py`): no feedback and no learning. ρ is fixed (default 0, so β_G = β_N = β) and choice uses the final G/N.

### What's fixed vs free
In Jaskir & Frank's simulations only the actor learning rate and β were optimized (plus α_c for the delta-rule critic). k = 20, φ = 1, and T = 10 were fixed. Keep in mind that **the meta-critic, and therefore ρ, depends only on the outcome history**, not on any free parameter. With k fixed, nothing in the model treats "dopamine state" as an individual difference. If that's the construct you care about, k or ρ_base has to be free (see the recovery results below).

---

## 2. What had to be decided for this task

The original code only ever simulated a single bandit environment (plus a Palminteri-style variant with ρ held constant). Your task has two outcome contexts, single-context and mixed blocks, and a cross-context transfer test, so several choices had no answer in the original. Each one is a `ModelConfig` option, and **they are theoretical decisions, not implementation details**. They're worth going over with your mentor.

| Decision | Options (default first) | Notes |
|---|---|---|
| **Critic** | `bayes` (Beta per option; the paper's main OpAL\*), `delta_option` (Q per option; the paper's RL-critic variant), `delta_pair` (V per pair; how the authors simulated Palminteri et al., 2015, whose structure matches yours) | Not neutral (see below). With a per-option critic, δ for an option averages to ~0 once the critic has learned it, so G/N reflect the *learning trajectory*. With a per-pair critic, δ for the better option stays positive, so G − N encodes the advantage within the pair, which is what produces relative-value effects at transfer. |
| **Meta-critic scope** | `context` (separate gain and loss meta-critics), `pooled` (one over all options, as in the original code) | With `pooled`, gain and loss outcomes are mixed into one richness estimate, even during the gain-only block (unseen loss options still contribute their prior). |
| **What counts as "rich"** | `relative` (better outcome of its own context = success, so avoiding a loss counts like a win; this is what the original code does), `absolute` (outcomes rescaled over −1…+1, so the loss context reads as lean; **my extension, not in the paper**) | **Important.** Your pairs are symmetric around .5 (80/20, 65/35), so under `relative` coding *both* contexts become "rich" as soon as the participant learns to pick the better option. Then ρ ≫ 0 and β_N = 0, and the NoGo actor drops out of choice in both contexts. Under `relative`, the task doesn't manipulate richness in OpAL\*'s sense. Under `absolute`, gain is rich and loss is lean, which is probably closer to the question the gain/loss design is asking. |
| ρ at test | `rho_test = 0` (the authors' choice) | Could also be free, or carried over from the end of learning. |
| Initial critic value (delta critics) | `v0 = 0` (as in the authors' Palminteri simulation) | In the loss context this makes the first prediction errors ≤ 0, so N gets a head start there. A midpoint (−0.5 in loss, 0.5 in gain) is the alternative. |
| Non-responses | skipped: no choice, no feedback, no learning | The −5 token penalty isn't modeled, because no stimulus outcome was shown. |
| Prediction-error normalization | none (equivalent to the paper's `norm=True, mag=1`, since outcomes span 1 unit within each context) | |

One more change from the original: the Bayes critic's expected value uses the chosen option's own context magnitudes. The original uses `r_mag[0]`/`l_mag[0]` for every option because all its options shared magnitudes.

---

## 3. Verification

**Equivalence with the original code** (`python tests/test_equivalence.py ../../opal-star/opal`). The authors' `OpAL` class is run on this task's structure using their own loop (`calc_rho` → `policy_subset` → `critic` → `act`). It samples its own choices and outcomes, and those are then replayed through `run_model`. For all three critics, over three seeds and two parameter settings (one strong enough to trigger the clipping at 0), the trial-by-trial choice probabilities and final G, N, and critic values agree to ≤ 2e-16, i.e., floating-point rounding. This can only test configurations the original code supports (`meta_scope="pooled"`, `richness="relative"`). The `context` and `absolute` options are new code paths, built from the same components.

**Parameter recovery** (`python parameter_recovery.py`; 100 simulated agents per scenario on the real design: 384 training + 140 test trials). See `recovery.png`.

| Scenario | Free params | Spearman ρ (true vs fitted) | β fits at bound | r(α_a·β) |
|---|---|---|---|---|
| `bayes_context_relative` | alpha_a, beta | alpha_a 0.94, beta 0.81 | 3/100 | 0.99 (Spearman) |
| `bayes_context_absolute` | alpha_a, beta | alpha_a 0.97, beta 0.74 | 5/100 | 0.98 (Spearman) |
| `deltapair_context_relative` | alpha_a, alpha_c, beta | alpha_a 0.97, alpha_c 0.93, beta 0.83 | 7/100 | 0.99 (Spearman) |
| `bayes_context_relative_kfree` | alpha_a, beta, k | alpha_a 0.90, beta 0.69, k 0.77 | 8/100 | 0.98 (Spearman) |
| `bayes_context_relative_k0_rhofree` | alpha_a, beta, rho_base | alpha_a 0.81, beta 0.75, rho_base 0.64 | 1/100 | 0.98 (Spearman) |

In short:
* **The learning rates recover well** (α_a, α_c: ρ ≈ .9–.97).
* **β recovers only moderately**, and 1–8% of fits run off to the upper bound (30). The *product* α_a·β recovers almost perfectly (ρ ≈ .98–.99). So the data mostly constrain how fast the G − N difference grows, and only weakly how that splits into learning rate and gain. RLP002's fits that hit β = 30 with α_a ≈ 0 are the same problem. Mild priors (MAP) or a hierarchical fit are the standard fix (Wilson & Collins, 2019).
* **The dopamine-related parameters are only moderately identifiable** in this design: k ρ = .77 (with α_a and β also free), ρ_base ρ = .64 (with k = 0). If a dopamine-like individual difference is the target, this is the weak spot. The design could be strengthened, for example with blocks whose base rates are actually rich or lean (in the paper's sense, both options above or both below .5) instead of pairs symmetric around .5.

Don't interpret a parameter as an individual difference unless it recovers in the configuration you actually plan to use. These numbers are for simulated agents with no lapses and no model misspecification, so real-data recovery will be worse.

---

## 4. Problems found along the way

**Task bug in `runTask.m` (affects collected data).** In the mixed blocks, the rows are shuffled *before* `trialType` is assigned, so about half the trials carry the wrong context label:
```matlab
mixedC1 = [mixedC1_R; mixedC1_L];
mixedC1 = mixedC1(randperm(height(mixedC1)), :);           % shuffle
mixedC1.trialType = [repmat(GAIN, height(mixedC1_R),1); ...  % labels in UNshuffled order
                     repmat(LOSS, height(mixedC1_L),1)];
```
`showTrial.m` chooses the feedback icon and band color from `trialType`, so on a mislabeled trial the participant saw the **"nothing" icon whatever the outcome was**, got 0 tokens, and in C1 saw the wrong band color. In RLP002 this hit 46% of C1 trials and 54% of C2 trials (31 wins and 14 losses were hidden). The fix is to set `trialType` on `mixedC1_R`/`mixedC1_L` (and on C2) *before* concatenating. `runTaskPilot.m` doesn't have this bug. `load_data.py` reconstructs the feedback actually shown (`outcome_shown`), and the model uses it.

**Smaller things:**
* `subjectPairings.m` seeds the RNG with the *sum of the character codes* of the ID, so IDs that are anagrams of each other (e.g., `RLP012` and `RLP021`) get the same stimulus assignment.
* `opal-star`: `OpAL.__init__` crashes for the Bayes critic with anything other than 2 options. `palminteri.py`'s test phase reads the actor values from trial 95 instead of 96, so it skips the last learning update. Neither affects this code.

---

## 5. A first look at RLP002

RLP002 learned well (83–100% correct in training, 78% at test) and showed an *absolute*-value pattern at transfer: gain stimuli were generally preferred over loss stimuli (the 35% gain option was chosen 73% of the time, the 80% loss option 57%). Maximum-likelihood fits (NLL, 524 choices, chance = 363):

| Model | NLL |
|---|---|
| bayes critic / context / relative (default) | 320 |
| bayes critic / context / absolute | 312 |
| delta_pair critic | 197 |
| delta_option critic | 172 |
| bayes critic with k = 0 (plain OpAL, no ρ modulation) | 348 |

Don't read this as a model comparison: it's one participant, and the mixed-block bug drives much of it. On the 192 single-context trials (unaffected by the bug), all three critics fit about equally well (NLL 78–88, chance 133). Over the full session, the Bayes critic breaks down, partly because hidden wins in the mixed blocks look like large negative prediction errors to a critic whose counts never forget (with the outcomes that were actually drawn, its NLL improves from 320 to 261). Several fits also hit β = 30 with α_a ≈ 0, the trade-off noted above.

---

## References

* Jaskir, A., & Frank, M. J. (2023). On the normative advantages of dopamine and striatal opponency for learning and choice. *eLife, 12*, e85107. https://doi.org/10.7554/eLife.85107
* Collins, A. G. E., & Frank, M. J. (2014). Opponent actor learning (OpAL): Modeling interactive effects of striatal dopamine on reinforcement learning and choice incentive. *Psychological Review, 121*(3), 337–366. https://doi.org/10.1037/a0035893
* Palminteri, S., Khamassi, M., Joffily, M., & Coricelli, G. (2015). Contextual modulation of value signals in reward and punishment learning. *Nature Communications, 6*, 8096. https://doi.org/10.1038/ncomms9096
* Wilson, R. C., & Collins, A. G. E. (2019). Ten simple rules for the computational modeling of behavioral data. *eLife, 8*, e49547. https://doi.org/10.7554/eLife.49547

# MCBS Simulation Code

Reference implementation of the **Monte Carlo-Inspired Business Strategy (MCBS)** framework and its benchmark strategies, used to generate every simulation result, table, and figure reported in the accompanying manuscript.

MCBS models entrepreneurial opportunity discovery as a sequential process: the decision-maker samples opportunities, records profit, capital, risk, time, and burden outcomes, estimates the empirical utility of each opportunity, and shifts attention through a softmax policy with a persistent exploration floor. It adapts established multi-armed bandit logic and does **not** claim a new learning rule. It is compared with five benchmark strategies: **Random**, **Uniform**, **Greedy**, **UCB1**, and **Thompson sampling**.

## Repository contents

| File | Purpose |
|---|---|
| `mcbs_simulation.py` | Core module: opportunity-archetype generators, the three scenarios (A_Stable, B_Noisy, C_Rare), the utility function with online min-max normalization, the MCBS algorithm, and the five benchmark strategies. |
| `run_experiment.py` | Main experiment (3 scenarios x 6 strategies x 500 runs, T = 1000). Prints Table 3 (descriptive results), Table 4 (Welch's t-test and Cohen's d for cumulative utility, MCBS vs. Greedy, UCB1, Thompson) and Table 5 (two-proportion z-test and Cohen's h for identification accuracy). |
| `run_sensitivity.py` | Pre-specified sensitivity analysis: parameter grids, held-out re-evaluation, and alternative utility weights. Resumable. |
| `report_sensitivity.py` | Prints the sensitivity results (grids, Table 6 held-out comparison, weight sets) from the cache written by `run_sensitivity.py`. |
| `plot_all_figures.py` | Regenerates Figures 1-4 (`fig1_cumulative_utility.png`, `fig2_identification_accuracy.png`, `fig3_variability.png`, `fig4_learning_dynamics.png`). |
| `requirements.txt` | Python dependencies. |

## Quick start

```bash
pip install -r requirements.txt
python run_experiment.py          # Tables 3-5 (a few minutes on one core)
python plot_all_figures.py        # Figures 1-4
python run_sensitivity.py run 100000   # sensitivity analysis (about 20 minutes on one core)
python report_sensitivity.py      # prints the sensitivity tables
```

`run_sensitivity.py run <seconds>` stops after the given time budget and continues from its cache (`sens_cache.pkl`, or the path in the `SENS_CACHE` environment variable) the next time it is called, so it can be run in short sessions.

## Model summary

* **Opportunities and scenarios.** Ten opportunities per scenario. A_Stable: one low-variance High-Potential opportunity and nine Moderate-Performance opportunities. B_Noisy: one High-Potential/High-Risk opportunity and nine Red Herrings. C_Rare: one masked (high-variance) High-Potential opportunity, five Efficiency-Based opportunities, and four Red Herrings. Red Herrings have a profit mean that is transiently inflated early on and converges to a low value. All attribute distributions are Normal; the generator functions in `mcbs_simulation.py` give the exact means and standard deviations.
* **Utility.** Each experiment returns raw profit P, capital C, risk R, time T, and burden S. Each attribute is min-max normalized online, and U = alpha*P - beta*C - gamma*R - delta*T - lambda*S.
* **Metrics.** Cumulative utility (CU), its standard deviation across runs (SDCU), and opportunity identification accuracy (OIA): the share of runs in which the opportunity with the highest estimated utility at the end is the one with the highest long-run expected utility.
* **MCBS.** Sampling with probability (1 - epsilon) * softmax(eta * estimated utility) + epsilon / n, incremental sample-mean updates, softmax update after each observation.
* **UCB1.** Each option is pulled once, then the option with the highest estimated utility plus c * R * sqrt(2 ln t / N_i) is chosen, where R = alpha + beta + gamma + delta + lambda is the width of the normalized-utility interval.
* **Thompson sampling.** Gaussian posterior with prior N(0, sigma^2) and known observation standard deviation sigma.

## Parameters

The manuscript describes the opportunity profiles qualitatively, so several numeric values are **assumptions chosen by the authors**, fixed before the final experiments and not tuned to reach any result. They are not calibrated to real ventures.

| Parameter | Main-experiment value |
|---|---|
| Utility weights (alpha, beta, gamma, delta, lambda) | 2.0, 0.3, 0.3, 0.2, 0.2 |
| MCBS exploration floor epsilon / temperature eta | 0.10 / 8.0 |
| UCB1 multiplier c | 1.0 (textbook form) |
| Thompson sigma | 1.5 (= R / 2, the Popoviciu bound) |
| Opportunities, horizon, runs | 10, 1000, 500 |

Equal weights were rejected early because four subtracted terms against one added term penalize any high-return, high-cost opportunity regardless of its profit.

## Sensitivity analysis

Specified in `run_sensitivity.py` before it was run:

1. **Grids:** epsilon in {0.05, 0.10, 0.20} and eta in {2, 4, 8, 16} for MCBS; c in {1.0, 0.5, 0.25, 0.10} for UCB1; sigma in {1.5, 1.0, 0.5, 0.25} for Thompson sampling (500 runs per configuration and scenario).
2. **Held-out evaluation:** for each method and scenario, the grid configuration with the highest mean cumulative utility is re-run on 500 new independent runs.
3. **Utility weights:** four weight vectors (W1 main text; W2 profit-heavier; W3 cost-sensitive; W4 balanced), all six strategies with main-experiment parameters.

Findings reported in the manuscript: with main-experiment parameters MCBS earns more than UCB1 and Thompson sampling in the noisy and rare-opportunity scenarios, but this advantage disappears once the benchmarks are tuned, while MCBS remains clearly better than Greedy search.

## Reproducibility

Random numbers come from NumPy's `default_rng`, seeded with a SHA-256 hash of (scenario, strategy, run index) (plus a tag for the sensitivity runs), so results are exactly reproducible and independent of which other strategies are run. Changing the seed scheme, parameters, number of runs, or horizon changes the numbers.

## Known limitations

* Simulation only; no empirical venture data.
* Assumed parameters and attribute distributions; the sensitivity grids are coarse and some best values lie at the grid edges.
* The best opportunity is defined from long-run means in raw units, whereas the agents optimize online-normalized utilities. Under cost-sensitive weights the two can diverge, so identification accuracy in scenario C is uninformative for weight sets W3 and W4.

## License and citation

Add a license file before making the repository public. A citation entry will be added after publication of the accompanying manuscript.

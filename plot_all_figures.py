"""
plot_all_figures.py
====================
Regenerates Figures 1-4 of the manuscript for the six strategies
(Random, Uniform, Greedy, UCB1, Thompson sampling, MCBS).

Figures 1-3 are computed from the same deterministic runs used for Table 3
(run_experiment.py); Figure 4 tracks the running cumulative utility of each
strategy over the decision epochs, averaged over the same 500 runs per
(scenario, strategy) cell.

Usage:
    python plot_all_figures.py
Output:
    fig1_cumulative_utility.png, fig2_identification_accuracy.png,
    fig3_variability.png, fig4_learning_dynamics.png
"""
import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mcbs_simulation as m
import run_experiment as rx

ORDER = ["random", "uniform", "greedy", "ucb1", "thompson", "MCBS"]
LABEL = {"random": "Random", "uniform": "Uniform", "greedy": "Greedy",
         "ucb1": "UCB1", "thompson": "Thompson", "MCBS": "MCBS"}
COLOR = {"random": "#9ecae1", "uniform": "#6baed6", "greedy": "#fd8d3c",
         "ucb1": "#9e9ac8", "thompson": "#74c476", "MCBS": "#2f6eb5"}
LINE_COLOR = {"random": "#7f7f7f", "uniform": "#bcbd22", "greedy": "#d62728",
              "ucb1": "#8c6bb1", "thompson": "#17becf", "MCBS": "#2ca02c"}
MARKER = {"random": "o", "uniform": "s", "greedy": "^", "ucb1": "v", "thompson": "P", "MCBS": "D"}
SCEN = list(m.SCENARIOS.keys())

def _seed(*parts):
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest(), 16) % (2**31)

def grouped_bars(values, ylabel, fname, legend_loc="upper right"):
    fig, ax = plt.subplots(figsize=(10, 6))
    w = 0.8 / len(ORDER)
    x = np.arange(len(SCEN))
    for k, s in enumerate(ORDER):
        ax.bar(x + (k - (len(ORDER) - 1) / 2) * w, [values[(sc, s)] for sc in SCEN], w,
               label=LABEL[s], color=COLOR[s], edgecolor="black", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(SCEN)
    ax.set_xlabel("Scenario"); ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    ax.legend(title="Strategy", loc=legend_loc, ncol=2)
    fig.tight_layout(); fig.savefig(fname, dpi=200); plt.close(fig)

def main():
    raw = rx.run_experiment_raw()
    cu_mean = {k: v[0].mean() for k, v in raw.items()}
    cu_sd = {k: v[0].std(ddof=1) for k, v in raw.items()}
    oia = {k: v[1].mean() for k, v in raw.items()}

    grouped_bars(cu_mean, "Average Cumulative Utility (CU)", "fig1_cumulative_utility.png")
    grouped_bars(cu_sd, "Variability (SDCU)", "fig3_variability.png", legend_loc="upper left")

    # Figure 2: OIA across scenarios (lines), small horizontal offsets to keep identical lines visible
    fig, ax = plt.subplots(figsize=(10, 6))
    xs = np.arange(len(SCEN))
    for k, s in enumerate(ORDER):
        off = (k - (len(ORDER) - 1) / 2) * 0.05
        ax.plot(xs + off, [oia[(sc, s)] for sc in SCEN], marker=MARKER[s], markersize=8,
                linewidth=2.2 if s == "MCBS" else 1.6, color=LINE_COLOR[s], label=LABEL[s])
    ax.set_xticks(xs); ax.set_xticklabels(["Scenario A (Stable)", "Scenario B (Noisy)", "Scenario C (Rare)"])
    ax.set_xlabel("Scenario"); ax.set_ylabel("Best Opportunity Identification Rate (OIA)")
    ax.set_ylim(0.1, 1.05); ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig("fig2_identification_accuracy.png", dpi=200); plt.close(fig)

    # Figure 4: learning dynamics (running mean cumulative utility), 500 runs per cell
    def tracked(generators, rng, select, softmax=False):
        n = len(generators)
        N = np.zeros(n); Uhat = np.zeros(n); pi = np.full(n, 1.0 / n)
        norm = m.RunningMinMax(); cum = 0.0; trace = np.empty(m.T_HORIZON)
        for t in range(1, m.T_HORIZON + 1):
            o_t, pi = select(t, N, Uhat, pi, n, rng)
            U_t = m.compute_utility(norm.update_and_normalize(generators[o_t](rng, t)))
            cum += U_t; trace[t - 1] = cum
            N[o_t] += 1; Uhat[o_t] += (U_t - Uhat[o_t]) / N[o_t]
            if softmax:                      # step (d) of Algorithm 1: policy update AFTER the evidence update
                e = np.exp(m.ETA * Uhat); pi = e / e.sum()
        return trace

    def sel_random(t, N, U, pi, n, rng): return rng.integers(0, n), pi
    def sel_uniform(t, N, U, pi, n, rng): return (t - 1) % n, pi
    def sel_greedy(t, N, U, pi, n, rng): return (t - 1 if t <= n else int(np.argmax(U))), pi
    def sel_ucb1(t, N, U, pi, n, rng):
        if t <= n: return t - 1, pi
        return int(np.argmax(U + m.REWARD_RANGE * np.sqrt(2 * np.log(t) / N))), pi
    def sel_ts(t, N, U, pi, n, rng):
        theta = rng.normal((U * N) / (N + 1.0), m.TS_SIGMA / np.sqrt(N + 1.0))
        return int(np.argmax(theta)), pi
    def sel_mcbs(t, N, U, pi, n, rng):
        p = (1 - m.EPSILON) * pi + m.EPSILON / n; p = p / p.sum()
        return rng.choice(n, p=p), pi
    SEL = {"random": sel_random, "uniform": sel_uniform, "greedy": sel_greedy,
           "ucb1": sel_ucb1, "thompson": sel_ts, "MCBS": sel_mcbs}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True)
    t_axis = np.arange(1, m.T_HORIZON + 1)
    for ax, sc in zip(axes, SCEN):
        for s in ORDER:
            tr = np.mean([tracked(m.SCENARIOS[sc], np.random.default_rng(_seed(sc, s, str(r))), SEL[s], softmax=(s == "MCBS"))
                          for r in range(m.R_RUNS)], axis=0)
            assert abs(tr[-1] - cu_mean[(sc, s)]) < 1e-6, (sc, s, tr[-1], cu_mean[(sc, s)])
            ax.plot(t_axis, tr, label=LABEL[s], color=LINE_COLOR[s], linewidth=2.2 if s == "MCBS" else 1.6)
        ax.set_title(sc.replace("_", " ")); ax.set_xlabel("Decision Epoch (t)"); ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean Cumulative Utility")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig("fig4_learning_dynamics.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("done")

if __name__ == "__main__":
    main()

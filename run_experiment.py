"""
run_experiment.py
==================
Runs the full MCBS experiment (3 scenarios x 6 strategies x 500 independent
runs; T = 1000 decision epochs per run, as specified in Table 2 of the
manuscript) using the single, pre-committed parameterization defined in
mcbs_simulation.py.

Strategies: Random, Uniform, Greedy, UCB1, Thompson sampling, MCBS.

Outputs
  Table 3  descriptive results (mean CU, SD of CU, OIA) for all strategies
  Table 4  Welch's t-test + Cohen's d on cumulative utility, MCBS vs each of
           Greedy, UCB1, Thompson
  Table 5  two-proportion z-test + Cohen's h on identification accuracy
           (OIA), MCBS vs each of Greedy, UCB1, Thompson

Seeds are derived with SHA-256 from (scenario, strategy, run index), so
results are exactly reproducible and the results of any strategy do not
depend on which other strategies are included.

Usage:
    python run_experiment.py
"""
import hashlib
import math
import numpy as np
from scipy import stats
import mcbs_simulation as m

STRATEGIES = [
    ("random",   m.run_random),
    ("uniform",  m.run_uniform),
    ("greedy",   m.run_greedy),
    ("ucb1",     m.run_ucb1),
    ("thompson", m.run_thompson),
    ("MCBS",     m.run_mcbs),
]
COMPARATORS = ["greedy", "ucb1", "thompson"]

def _deterministic_seed(*parts):
    s = "|".join(parts).encode("utf-8")
    return int(hashlib.sha256(s).hexdigest(), 16) % (2**31)

def run_experiment_raw():
    raw = {}
    for scen_name, generators in m.SCENARIOS.items():
        true_means = np.array([m.true_expected_utility(g) for g in generators])
        for strat_name, strat_fn in STRATEGIES:
            cu_list, oia_list = [], []
            for run_idx in range(m.R_RUNS):
                seed = _deterministic_seed(scen_name, strat_name, str(run_idx))
                rng = np.random.default_rng(seed)
                cu, identified = strat_fn(generators, true_means, rng)
                cu_list.append(cu)
                oia_list.append(identified)
            raw[(scen_name, strat_name)] = (np.array(cu_list), np.array(oia_list, dtype=float))
    return raw

def welch(a, b):
    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    se = math.sqrt(s1**2 / n1 + s2**2 / n2)
    t = (m1 - m2) / se
    df = (s1**2 / n1 + s2**2 / n2) ** 2 / ((s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1))
    p = 2 * (1 - stats.t.cdf(abs(t), df))
    tcrit = stats.t.ppf(0.975, df)
    ci = ((m1 - m2) - tcrit * se, (m1 - m2) + tcrit * se)
    d = (m1 - m2) / math.sqrt((s1**2 + s2**2) / 2)
    return m1 - m2, t, df, p, ci, d

def two_prop(x, y):
    n1, n2 = len(x), len(y)
    p1, p2 = x.mean(), y.mean()
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)) if 0 < p_pool < 1 else float("nan")
    if se != se or se == 0:      # both proportions identical at 0 or 1: no difference to test
        z, p = 0.0, 1.0
    else:
        z = (p1 - p2) / se
        p = 2 * (1 - stats.norm.cdf(abs(z)))
    se_unp = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    ci = ((p1 - p2) - 1.96 * se_unp, (p1 - p2) + 1.96 * se_unp)
    phi = lambda q: 2 * math.asin(math.sqrt(q))
    h = phi(p1) - phi(p2)
    return p1 - p2, z, p, ci, h

if __name__ == "__main__":
    raw = run_experiment_raw()

    print("=== Table 3 (Descriptive) ===")
    print(f"{'Scenario':<10} {'Strategy':<9} {'Avg CU':>10} {'SD CU':>10} {'OIA':>6}")
    for (scen, strat), (cu, oia) in raw.items():
        print(f"{scen:<10} {strat:<9} {cu.mean():>10.2f} {cu.std(ddof=1):>10.2f} {oia.mean():>6.3f}")

    print("\n=== Table 4 (CU: MCBS vs comparator, Welch's t) ===")
    for comp in COMPARATORS:
        print(f"-- MCBS vs {comp}")
        for scen in m.SCENARIOS:
            diff, t, df, p, ci, d = welch(raw[(scen, "MCBS")][0], raw[(scen, comp)][0])
            print(f"{scen}: diff={diff:.2f}, t({df:.1f})={t:.2f}, p={p:.4g}, CI=[{ci[0]:.2f},{ci[1]:.2f}], d={d:.3f}")

    print("\n=== Table 5 (OIA: MCBS vs comparator, two-proportion z) ===")
    for comp in COMPARATORS:
        print(f"-- MCBS vs {comp}")
        for scen in m.SCENARIOS:
            diff, z, p, ci, h = two_prop(raw[(scen, "MCBS")][1], raw[(scen, comp)][1])
            print(f"{scen}: diff={diff:.3f}, z={z:.3f}, p={p:.4g}, CI=[{ci[0]:.3f},{ci[1]:.3f}], h={h:.3f}")

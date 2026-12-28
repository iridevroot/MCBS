# -*- coding: utf-8 -*-
"""
run_sensitivity.py
===================
Pre-specified sensitivity analysis for the MCBS manuscript.

Design (fixed BEFORE any of these runs were executed; nothing below was adjusted afterwards):
  A. Exploration-parameter grids (500 independent 'grid' runs per cell)
       MCBS     : epsilon in {0.05, 0.10, 0.20} x eta in {2, 4, 8, 16}
       UCB1     : bonus multiplier c in {1.0, 0.5, 0.25, 0.10}   (c = 1 is the textbook form used in the main text)
       Thompson : observation s.d. sigma in {1.5, 1.0, 0.5, 0.25} (sigma = 1.5 is the main-text value)
  B. Held-out evaluation: for each method and scenario the grid configuration with the highest mean cumulative
     utility is selected, then re-run on 500 NEW independent runs ('eval' seeds) so that the comparison is not
     inflated by selecting the best of several noisy estimates. Greedy (no parameters) is re-run on the same eval seeds.
  C. Utility-weight sensitivity: four weight vectors, all six strategies at their main-text parameters
       W1 (2.0, 0.3, 0.3, 0.2, 0.2)  main text
       W2 (3.0, 0.3, 0.3, 0.2, 0.2)  profit-heavier
       W3 (2.0, 0.6, 0.6, 0.4, 0.4)  cost-sensitive
       W4 (1.5, 0.5, 0.5, 0.25, 0.25) balanced

Usage (resumable; stops after a time budget and continues from the cache on the next call):
    python run_sensitivity.py run [seconds]      # run pending jobs
    python run_sensitivity.py report             # print all tables
"""
import sys, os, time, pickle, hashlib, math, itertools
import numpy as np
from scipy import stats
import mcbs_simulation as m

CACHE = os.environ.get("SENS_CACHE", "sens_cache.pkl")
EPS_GRID, ETA_GRID = [0.05, 0.10, 0.20], [2, 4, 8, 16]
C_GRID, SIG_GRID = [1.0, 0.5, 0.25, 0.10], [1.5, 1.0, 0.5, 0.25]
WEIGHTS = {"W1": (2.0, 0.3, 0.3, 0.2, 0.2), "W2": (3.0, 0.3, 0.3, 0.2, 0.2),
           "W3": (2.0, 0.6, 0.6, 0.4, 0.4), "W4": (1.5, 0.5, 0.5, 0.25, 0.25)}
SC = list(m.SCENARIOS.keys())
MAIN_STRATS = ["random", "uniform", "greedy", "ucb1", "thompson", "MCBS"]
FN = {"random": m.run_random, "uniform": m.run_uniform, "greedy": m.run_greedy, "ucb1": m.run_ucb1,
      "thompson": m.run_thompson, "MCBS": m.run_mcbs}

def seed(*parts): return int(hashlib.sha256("|".join(parts).encode()).hexdigest(), 16) % (2**31)

def set_weights(w):
    m.ALPHA, m.BETA, m.GAMMA, m.DELTA, m.LAMBDA = w
    m.REWARD_RANGE = sum(w); m.TS_SIGMA = m.REWARD_RANGE / 2.0

def run_cell(strat, kwargs, scen, tag, seed_strat_name):
    gens = m.SCENARIOS[scen]; tm = np.array([m.true_expected_utility(g) for g in gens])
    cu, oia = [], []
    for r in range(m.R_RUNS):
        rng = np.random.default_rng(seed(*(tag + [scen, seed_strat_name, str(r)])))
        c_, i_ = FN[strat](gens, tm, rng, **kwargs); cu.append(c_); oia.append(float(i_))
    return np.array(cu), np.array(oia)

def load():
    return pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
def save(c):
    os.makedirs(os.path.dirname(CACHE), exist_ok=True); pickle.dump(c, open(CACHE + ".tmp", "wb")); os.replace(CACHE + ".tmp", CACHE)

def best_configs(cache):
    best = {}
    for scen in SC:
        for meth, cfgs in (("MCBS", [(e, h) for e in EPS_GRID for h in ETA_GRID]), ("ucb1", [(c,) for c in C_GRID]), ("thompson", [(s,) for s in SIG_GRID])):
            keys = [("grid", meth, cf, scen) for cf in cfgs]
            if all(k in cache for k in keys):
                best[(meth, scen)] = max(cfgs, key=lambda cf: cache[("grid", meth, cf, scen)][0].mean())
    return best

def job_list(cache):
    jobs = []
    for scen in SC:
        for e, h in itertools.product(EPS_GRID, ETA_GRID): jobs.append((("grid", "MCBS", (e, h), scen), "MCBS", dict(epsilon=e, eta=h), scen, ["grid"], "MCBS|%s|%s" % (e, h)))
        for c in C_GRID: jobs.append((("grid", "ucb1", (c,), scen), "ucb1", dict(c=c), scen, ["grid"], "ucb1|%s" % c))
        for s in SIG_GRID: jobs.append((("grid", "thompson", (s,), scen), "thompson", dict(sigma=s), scen, ["grid"], "thompson|%s" % s))
    best = best_configs(cache)
    for scen in SC:
        if all((mm, scen) in best for mm in ("MCBS", "ucb1", "thompson")):
            e, h = best[("MCBS", scen)]; jobs.append((("eval", "MCBS", (e, h), scen), "MCBS", dict(epsilon=e, eta=h), scen, ["eval"], "MCBS|%s|%s" % (e, h)))
            (c,) = best[("ucb1", scen)]; jobs.append((("eval", "ucb1", (c,), scen), "ucb1", dict(c=c), scen, ["eval"], "ucb1|%s" % c))
            (s,) = best[("thompson", scen)]; jobs.append((("eval", "thompson", (s,), scen), "thompson", dict(sigma=s), scen, ["eval"], "thompson|%s" % s))
            jobs.append((("eval", "greedy", (), scen), "greedy", {}, scen, ["eval"], "greedy"))
    for wn in WEIGHTS:
        for scen in SC:
            for st in MAIN_STRATS:
                jobs.append((("w", wn, st, scen), st, {}, scen, [], st))   # same seeds as the main experiment (common random numbers)
    return jobs

def run(budget):
    cache = load(); t0 = time.time(); done = 0
    while True:
        pending = [j for j in job_list(cache) if j[0] not in cache]
        if not pending or time.time() - t0 > budget: break
        key, strat, kw, scen, tag, sname = pending[0]
        if key[0] == "w": set_weights(WEIGHTS[key[1]])
        else: set_weights(WEIGHTS["W1"])
        cache[key] = run_cell(strat, kw, scen, tag, sname); save(cache); done += 1
    print(f"ran {done} cells; pending now: {len([j for j in job_list(cache) if j[0] not in cache])}; elapsed {time.time()-t0:.0f}s")

if __name__ == "__main__":
    if sys.argv[1] == "run": run(float(sys.argv[2]) if len(sys.argv) > 2 else 240)

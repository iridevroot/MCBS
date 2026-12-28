import sys, math, pickle, numpy as np
sys.path.insert(0, ".")
import run_sensitivity as rs
import run_experiment as rx
cache = rs.load(); best = rs.best_configs(cache)
SC = rs.SC
def mean_sd_oia(k): cu, oi = cache[k]; return cu.mean(), cu.std(ddof=1), oi.mean()
print("=== W1 reproduces main results? (spot checks) ===")
for sc, st, exp in [("A_Stable","MCBS",903.32),("B_Noisy","thompson",315.50),("C_Rare","greedy",267.23),("B_Noisy","ucb1",112.41)]:
    print(sc, st, round(cache[("w","W1",st,sc)][0].mean(),2), "expected", exp)
print("\n=== MCBS grid: mean CU (OIA) by scenario; rows eps, cols eta", rs.ETA_GRID)
for sc in SC:
    print(sc)
    for e in rs.EPS_GRID:
        print("  eps", e, ["%.1f (%.3f)" % (cache[("grid","MCBS",(e,h),sc)][0].mean(), cache[("grid","MCBS",(e,h),sc)][1].mean()) for h in rs.ETA_GRID])
print("\n=== UCB1 grid c", rs.C_GRID)
for sc in SC: print(sc, ["%.1f (%.3f)" % (cache[("grid","ucb1",(c,),sc)][0].mean(), cache[("grid","ucb1",(c,),sc)][1].mean()) for c in rs.C_GRID])
print("\n=== Thompson grid sigma", rs.SIG_GRID)
for sc in SC: print(sc, ["%.1f (%.3f)" % (cache[("grid","thompson",(s,),sc)][0].mean(), cache[("grid","thompson",(s,),sc)][1].mean()) for s in rs.SIG_GRID])
print("\n=== Selected configs (grid) ->", best)
print("\n=== Held-out evaluation (eval seeds) ===")
for sc in SC:
    print(sc)
    ev = {}
    for meth in ("greedy","ucb1","thompson","MCBS"):
        k = [kk for kk in cache if kk[0]=="eval" and kk[1]==meth and kk[3]==sc][0]; ev[meth]=cache[k]
        mu, sd, oi = mean_sd_oia(k); print("  %-9s cfg=%-10s CU %.2f (SD %.2f) OIA %.3f" % (meth, k[2], mu, sd, oi))
    for comp in ("greedy","ucb1","thompson"):
        diff,t,df,p,ci,d = rx.welch(ev["MCBS"][0], ev[comp][0]); b = rx.two_prop(ev["MCBS"][1], ev[comp][1])
        print("   MCBS - %-8s CU diff %.2f, t(%.1f)=%.2f, p=%.4g, d=%.2f | OIA diff %.3f, z=%.2f, p=%.4g, h=%.2f" % (comp, diff,df,t,p,d,b[0],b[1],b[2],b[4]))
print("\n=== Weight sensitivity: mean CU (OIA) ===")
for wn, w in rs.WEIGHTS.items():
    print(wn, w)
    for sc in SC:
        print("  ", sc, {st: "%.1f (%.2f)" % (cache[("w",wn,st,sc)][0].mean(), cache[("w",wn,st,sc)][1].mean()) for st in rs.MAIN_STRATS})
print("\n=== Stability of key MCBS contrasts across weight sets (Welch t on CU; sign and d) ===")
for wn in rs.WEIGHTS:
    for sc in SC:
        row=[]
        for comp in ("greedy","ucb1","thompson"):
            diff,t,df,p,ci,d = rx.welch(cache[("w",wn,"MCBS",sc)][0], cache[("w",wn,comp,sc)][0]); row.append("%s %+.0f (d=%.2f,p%s)" % (comp,diff,d,"<.001" if p<0.001 else "=%.3f"%p))
        oi = {st: cache[("w",wn,st,sc)][1].mean() for st in ("greedy","ucb1","thompson","MCBS")}
        print(wn, sc, "|", "; ".join(row), "| OIA", {k:round(v,3) for k,v in oi.items()})

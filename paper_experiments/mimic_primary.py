"""Summary of the rate-mimicry test. Planned comparisons (fixed before the run, rule fpr4e-05; p_adj = p_raw x 3):
  P1 full model: clean minus rate-mimic   P2 full model: control-mimic minus rate-mimic (positive = rate hurts more)
  P3 no-score model: clean minus rate-mimic.   Exploratory: stale vs recomputed AE score; clean minus control.
Usage: python mimic_primary.py --kit KITDIR --dir experiments_v4/cicapt_mimic [--orig experiments_v4/cicapt_random5_block]"""
import argparse, glob, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--kit", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--orig", default=None)
a = ap.parse_args(); sys.path.insert(0, a.kit); import aptevalkit as ak
files = sorted(glob.glob(a.dir + "/split_seed*.json")); R = [json.load(open(f)) for f in files]
print(len(R), "runs. Only attack test flows are edited, so thresholds and false positives are unchanged.")
def comb(r):
    res = {}
    for m, t in (("lgbm_full", "full"), ("lgbm_noscore", "noscore")):
        res[t + "|clean"] = r["res"][m]
        for v in ("rate", "ctrl", "rate_stale", "ctrl_stale"): res[t + "|" + v] = r["mimic"][m][v]
    return {"info": r["info"], "res": res}
C = [comb(r) for r in R]
print("rate columns:", R[0]["mimic"]["lgbm_full"]["rate_cols"], "| control columns, first 3 runs:", [r["mimic"]["lgbm_full"]["ctrl_cols"] for r in R[:3]])
for rule in ("fpr4e-05", "mccrule"):
    print("\nmedian over runs, rule", rule)
    for k in C[0]["res"]:
        print("  %-18s MCC %.3f  recall %.3f" % (k, np.median([c["res"][k][rule]["mcc"] for c in C]), np.median([c["res"][k][rule]["recall"] for c in C])))
print("\ndifferences A minus B (positive = A better), run-bootstrap interval, Nadeau-Bengio corrected t-test")
for tag, A, B, planned in (("P1", "full|clean", "full|rate", 1), ("P2", "full|ctrl", "full|rate", 1), ("P3", "noscore|clean", "noscore|rate", 1),
                           ("E1", "full|rate_stale", "full|rate", 0), ("E2", "full|clean", "full|ctrl", 0)):
    sub = [{"info": c["info"], "res": {m: c["res"][m] for m in (A, B)}} for c in C]
    for p in ak.summarize(sub, deployed=A)[1]:
        if p["rule"] in ("fpr4e-05", "mccrule"):
            pc = p.get("p_corrected"); praw = ("%.3f" % pc) if pc is not None else "n/a (no variation)"
            adj = (("p_adj %.3f" % min(1, 3 * pc)) if pc is not None else "p_adj n/a") if planned else "exploratory"
            print("  %s %-9s %-16s minus %-16s %+.3f [%+.3f, %+.3f] p_raw %s %s | A better %s/%s" % (tag, p["rule"], A, B, p["mean"], p["ci_runs"][0], p["ci_runs"][1], praw, adj, p.get("a_better"), p.get("runs")))
if a.orig:
    d = []
    for f, r in zip(files, R):
        g = os.path.join(a.orig, os.path.basename(f))
        if os.path.exists(g): d.append(r["res"]["lgbm_full"]["fpr4e-05"]["mcc"] - json.load(open(g))["res"]["lgbm_full"]["fpr4e-05"]["mcc"])
    if d: print("\nsanity: clean MCC here minus the earlier run of the same seed, median %+.3f, range [%+.3f, %+.3f] over %d seeds" % (np.median(d), min(d), max(d), len(d)))

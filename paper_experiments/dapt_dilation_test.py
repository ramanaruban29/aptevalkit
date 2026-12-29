"""Time-dilation and payload-padding sensitivity test on DAPT2020 (raw CICFlowMeter values). Written 2026-12-28, before any run.
LightGBM without the AE score (200 trees, as in dapt_redundancy_test.py), 5 s bursts, random benign split, 10 runs, same seeds and
training as dapt_redundancy_test.py, so the unedited model reproduces its 'base'. Only the attack TEST flows are edited; thresholds
come from benign validation scores and benign test flows are untouched, so false positives do not change; only recall can.
  dilK : a slower copy of the flow. Times (duration, IATs, active, idle; microseconds) x K, capped at the 120 s flow timeout seen in the
         data (1.2e8); per-second rates (flow bytes/s, flow, fwd and bwd packets/s, fwd and bwd bulk rate) / K. Counts, sizes, flags untouched.
         K = 2 and 10 are planned; 0.5 (faster) and 30 are exploratory.
  pad2 : payload sizes x 2 (lengths, segment sizes, bulk bytes, subflow bytes; variance x 4; byte rates x 2). Counts, times, flags untouched.
Planned comparisons (rule 0.5%; p_adj = p_raw x 3): P1 base vs dil2, P2 base vs dil10, P3 pad2 minus dil10 (positive = time dilation hurts more).
Everything else is exploratory. This is a sensitivity test, not proof of evasion: the edit is an approximation (a really slowed flow could be
split or time out differently). Usage (WSL, venv active, in experiments_v4):
  python dapt_dilation_test.py --kit KITDIR --check | --selftest | --seeds 10 | --summarize"""
import argparse, glob, json, os, sys
import numpy as np
P = dict(csv="/mnt/d/dapt_work/dapt_clean.csv", out="/mnt/d/dapt_work/results_dilation")
ap = argparse.ArgumentParser()
ap.add_argument("--kit"); ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--cap", type=int, default=1000000)
ap.add_argument("--train_benign_cap", type=int, default=300000); ap.add_argument("--csv"); ap.add_argument("--out")
ap.add_argument("--orig", default="/mnt/d/dapt_work/results_redund_dapt")
ap.add_argument("--check", action="store_true"); ap.add_argument("--summarize", action="store_true"); ap.add_argument("--selftest", action="store_true")
a = ap.parse_args()
if a.csv: P["csv"] = a.csv
if a.out: P["out"] = a.out
if a.kit: sys.path.insert(0, a.kit)
TIME = ["Flow Duration", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
        "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min"]
RATE = ["Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s", "Fwd Bulk Rate Avg", "Bwd Bulk Rate Avg"]
SIZE = ["Total Length of Fwd Packet", "Total Length of Bwd Packet", "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
        "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std", "Packet Length Min", "Packet Length Max", "Packet Length Mean",
        "Packet Length Std", "Average Packet Size", "Fwd Segment Size Avg", "Bwd Segment Size Avg", "Fwd Bytes/Bulk Avg", "Bwd Bytes/Bulk Avg", "Subflow Fwd Bytes", "Subflow Bwd Bytes"]
SIZE2 = ["Packet Length Variance"]; BRATE = ["Flow Bytes/s", "Fwd Bulk Rate Avg", "Bwd Bulk Rate Avg"]; CAP = 1.2e8
VAR = {"dil0.5": ("dil", .5), "dil2": ("dil", 2.), "dil10": ("dil", 10.), "dil30": ("dil", 30.), "pad2": ("pad", 2.)}
if a.summarize:
    import aptevalkit as ak
    R = [json.load(open(f)) for f in sorted(glob.glob(P["out"] + "/seed*.json"))]
    print(len(R), "runs. Only attack test flows are edited, so thresholds and false positives are unchanged.")
    for rule in ("fpr0.005", "mccrule"):
        print("\nmedian over runs, rule", rule)
        for m in R[0]["res"]: print("  %-7s MCC %.3f  recall %.3f" % (m, np.median([r["res"][m][rule]["mcc"] for r in R]), np.median([r["res"][m][rule]["recall"] for r in R])))
    print("\ndifferences A minus B (positive = A better), run-bootstrap interval, Nadeau-Bengio corrected t-test")
    for tag, A, B, pl in (("P1", "base", "dil2", 1), ("P2", "base", "dil10", 1), ("P3", "pad2", "dil10", 1), ("E1", "base", "dil0.5", 0), ("E2", "base", "dil30", 0), ("E3", "base", "pad2", 0)):
        sub = [{"info": r["info"], "res": {m: r["res"][m] for m in (A, B)}} for r in R]
        for p in ak.summarize(sub, deployed=A)[1]:
            if p["rule"] in ("fpr0.005", "mccrule"):
                pc = p.get("p_corrected"); praw = ("%.3f" % pc) if pc is not None else "n/a (no variation)"
                adj = (("p_adj %.3f" % min(1, 3 * pc)) if pc is not None else "p_adj n/a") if pl else "exploratory"
                print("  %s %-9s %-6s minus %-6s %+.3f [%+.3f, %+.3f] p_raw %s %s | A better %s/%s" % (tag, p["rule"], A, B, p["mean"], p["ci_runs"][0], p["ci_runs"][1], praw, adj, p.get("a_better"), p.get("runs")))
    d = []
    for f, r in zip(sorted(glob.glob(P["out"] + "/seed*.json")), R):
        g = os.path.join(a.orig, os.path.basename(f))
        if os.path.exists(g): d.append(r["res"]["base"]["fpr0.005"]["mcc"] - json.load(open(g))["res"]["base"]["fpr0.005"]["mcc"])
    if d: print("\nsanity: unedited MCC here minus 'base' of dapt_redundancy_test.py, same seed: median %+.3f, range [%+.3f, %+.3f] over %d seeds" % (np.median(d), min(d), max(d), len(d)))
    sys.exit()
def load():
    import pandas as pd
    head = pd.read_csv(P["csv"], nrows=3000)
    names = [c for c in head.select_dtypes("number").columns if c not in ("y", "sec")]
    df = pd.read_csv(P["csv"], usecols=names + ["y", "sec"], dtype={c: np.float32 for c in names})
    y = df["y"].values.astype(int); sec = df["sec"].values.astype(float); X = df[names].values; del df
    bad = ~np.isfinite(X); print("non-finite cells replaced by 0:", int(bad.sum())); X[bad] = 0.0
    o = np.argsort(sec, kind="stable"); X, y, sec = X[o], y[o], sec[o]
    rng = np.random.default_rng(0); att = np.where(y == 1)[0]; ben = np.where(y == 0)[0]
    keep = np.sort(np.r_[att, rng.choice(ben, min(a.cap, len(ben)), replace=False)])
    return np.asarray(X[keep], dtype=np.float32), y[keep], sec[keep], names
if a.selftest:
    rng = np.random.default_rng(0); n = 20000; y = (rng.random(n) < .2).astype(int)
    names = list(dict.fromkeys(["Src Port", "Dst Port"] + TIME + RATE + SIZE + SIZE2 + BRATE)); X = rng.lognormal(size=(n, len(names))).astype(np.float32)
    for c in TIME: X[y == 1, names.index(c)] *= .05
    for c in RATE: X[y == 1, names.index(c)] *= 20
    ts = np.sort(rng.uniform(0, 86400, n))
else:
    X, y, ts, names = load()
    print("rows %d | attacks %d | benign %d | features %d | span %.1f h" % (len(y), y.sum(), (y == 0).sum(), len(names), (ts.max() - ts.min()) / 3600))
tI = [names.index(c) for c in TIME if c in names]; rI = [names.index(c) for c in RATE if c in names]; sI = [names.index(c) for c in SIZE if c in names]
s2I = [names.index(c) for c in SIZE2 if c in names]; bI = [names.index(c) for c in BRATE if c in names]
print("columns found: time %d/%d, rate %d/%d, size %d/%d, variance %d/%d, byte rate %d/%d" % (len(tI), len(TIME), len(rI), len(RATE), len(sI), len(SIZE), len(s2I), len(SIZE2), len(bI), len(BRATE)))
if not a.selftest:
    if a.check:
        at = X[y == 1]; print("median attack duration %.0f us, median attack Flow Packets/s %.1f" % (np.median(at[:, names.index("Flow Duration")]), np.median(at[:, names.index("Flow Packets/s")]))); sys.exit()
assert (len(tI), len(rI), len(sI), len(s2I), len(bI)) == (len(TIME), len(RATE), len(SIZE), len(SIZE2), len(BRATE)), "some planned columns are missing"
import aptevalkit as ak, lightgbm as lgb
def edit(Z, kind, k):
    Z = Z.copy()
    if kind == "dil":
        for c in tI: Z[:, c] = np.minimum(Z[:, c] * k, CAP)
        for c in rI: Z[:, c] = Z[:, c] / k
    else:
        for c in sI: Z[:, c] = Z[:, c] * k
        for c in s2I: Z[:, c] = Z[:, c] * k * k
        for c in bI: Z[:, c] = Z[:, c] * k
    return Z
def fit_predict(tr, va, te, seed):
    rg = np.random.default_rng(seed + 1000)
    b = tr[y[tr] == 0]; b = rg.choice(b, min(len(b), 50 * max(1, int(y[tr].sum())), a.train_benign_cap), replace=False)
    idx = np.r_[b, tr[y[tr] == 1]]
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=4).fit(X[idx], y[idx])
    sv = m.predict_proba(X[va])[:, 1]; Xt = X[te]; out = {"base": (sv, m.predict_proba(Xt)[:, 1])}; att = y[te] == 1
    for name, (kind, k) in VAR.items():
        Z = Xt.copy(); Z[att] = edit(Z[att], kind, k); out[name] = (sv, m.predict_proba(Z)[:, 1])
    return out
od = P["out"] if not a.selftest else "/tmp/dilation_selftest"; os.makedirs(od, exist_ok=True)
res = ak.run_protocol(ts, y, fit_predict, mode="burst", gap=5.0, benign="random", seeds=range(a.seeds if not a.selftest else 2), fpr_targets=(2e-3, 5e-3, 1e-2), out_dir=od)
rows, paired = ak.summarize(res, deployed="base")
for r in rows:
    if r["rule"] == "fpr0.005": print("%-8s %s MCC %.3f recall %.3f" % (r["model"], r["rule"], r["mcc_median"], r["recall_median"]))

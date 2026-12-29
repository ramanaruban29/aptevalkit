"""Ladder-robust model selection. Question: if the model is chosen from evidence on several rungs of the ladder instead of
one split, does it do better on a rung it has not seen?  For every held-out rung H, models are chosen from the OTHER rungs only:
  naive      : highest median MCC on the naive rung (default: the first rung given, normally the row split)
  mean       : highest mean, over the other rungs, of the median MCC
  worst      : highest minimum, over the other rungs, of the median MCC (maximin)
  rank       : highest mean rank over the other rungs
Regret on H = best median MCC on H among the candidate models minus the chosen model's median MCC on H (0 is best).
Single-run versions repeat the choice with run j of every rung (seed j) and report mean regret and the share above --tol.
Candidates = models present on every rung. Rules are fixed here, before any result is seen.
Usage: python robust_selection.py --rule fpr4e-05 --exclude ae_only iforest ocsvm --naive row --rung "row=DIR" --rung "5s_blk=DIR" ..."""
import argparse, glob, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--rule", required=True); ap.add_argument("--exclude", nargs="*", default=[])
ap.add_argument("--rung", action="append", required=True); ap.add_argument("--naive", default=None); ap.add_argument("--tol", type=float, default=0.02)
a = ap.parse_args()
R = {}
for item in a.rung:
    name, d = item.split("=", 1); M = {}
    for f in sorted(glob.glob(d + "/*.json")):
        for m, rules in json.load(open(f))["res"].items():
            if m in a.exclude or a.rule not in rules: continue
            M.setdefault(m, []).append(rules[a.rule]["mcc"])
    R[name] = M
names = list(R); naive = a.naive or names[0]
common = sorted(set.intersection(*[set(R[r]) for r in names]))
assert len(common) >= 3 and len(names) >= 3, "need >= 3 rungs and >= 3 models on every rung; models on all rungs: %s" % common
n = min(len(R[r][m]) for r in names for m in common)
med = {r: np.array([np.median(R[r][m]) for m in common]) for r in names}
runs = {r: np.array([R[r][m][:n] for m in common]) for r in names}      # models x runs
def pick(S, how):
    if how == "mean": return int(np.argmax(S.mean(1)))
    if how == "worst": return int(np.argmax(S.min(1)))
    rk = S.argsort(0).argsort(0); return int(np.argmax(rk.mean(1)))      # rank
print("rule %s | %d candidate models: %s | %d runs per rung used for single-run versions" % (a.rule, len(common), ", ".join(common), n))
print("%-9s %9s %9s %9s %9s | %-22s %-22s" % ("held out", "naive", "mean", "worst", "rank", "1-run naive (mean,>tol)", "1-run mean-rule (mean,>tol)"))
rows = []
for H in names:
    oth = [r for r in names if r != H]; best = med[H].max(); reg = lambda i: float(best - med[H][i])
    S = np.column_stack([med[o] for o in oth])
    nv = reg(int(np.argmax(med[naive]))) if H != naive else float("nan")
    rg = [reg(pick(S, h)) for h in ("mean", "worst", "rank")]
    if H != naive:
        rn = np.array([best - med[H][int(np.argmax(runs[naive][:, j]))] for j in range(n)])
    else: rn = np.array([float("nan")])
    rm = np.array([best - med[H][pick(np.column_stack([runs[o][:, j] for o in oth]), "mean")] for j in range(n)])
    rows.append([nv] + rg + [rn.mean(), (rn > a.tol).mean(), rm.mean(), (rm > a.tol).mean()])
    print("%-9s %9.3f %9.3f %9.3f %9.3f | %8.3f %9.0f%%      %8.3f %9.0f%%" % (H, nv, rg[0], rg[1], rg[2], rn.mean(), 100 * (rn > a.tol).mean(), rm.mean(), 100 * (rm > a.tol).mean()))
ok = [i for i, H in enumerate(names) if H != naive]; m_ = np.array(rows, float)[ok].mean(axis=0)
print("%-9s %9.3f %9.3f %9.3f %9.3f | %8.3f %9.0f%%      %8.3f %9.0f%%" % ("average", m_[0], m_[1], m_[2], m_[3], m_[4], 100 * m_[5], m_[6], 100 * m_[7]))
print("(naive = %s. The average covers the held-out rungs other than %s, so every column is averaged over the same rungs.)" % (naive, naive))

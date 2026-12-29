"""Writes cicapt_runner_mimic.py = a COPY of cicapt_runner_v4.py plus a rate-mimicry sensitivity test.
For lgbm_full and lgbm_noscore, after the normal evaluation, the attack TEST flows are edited and rescored at the SAME thresholds:
  rate : feat_Rate, feat_Srate, feat_Drate replaced by those of one random benign TRAINING flow (all three from the same row);
         the AE score is recomputed from the edited features
  ctrl : three random columns (not rate, not ports) replaced the same way (control: is the effect specific to the rate?)
  *_stale : same edits but the AE score left as before the edit (shows whether recomputing it matters)
Benign test flows are untouched, so false positives and thresholds do not change; only recall (and so MCC) can.
Settings fixed before any run: 10 seeds, 5 s bursts, blocked benign traffic, target 4e-05 primary.
This is a sensitivity test, not proof of evasion. Usage:  python patch_mimic.py [src] [dst]"""
import sys
src = sys.argv[1] if len(sys.argv) > 1 else "cicapt_runner_v4.py"
dst = sys.argv[2] if len(sys.argv) > 2 else "cicapt_runner_mimic.py"
s = open(src).read()
def rep(old, new):
    global s
    if s.count(old) != 1: sys.exit("STOP: expected this line exactly once in %s, found %d:\n%s" % (src, s.count(old), old))
    s = s.replace(old, new)
FN = '''    def mimic_eval(model, var, base):
        nm = [x for x in names if x != "anomaly_score"]; assert len(nm) == Rte_a.shape[1], (len(nm), Rte_a.shape)
        rate = [nm.index(c) for c in ("feat_Rate", "feat_Srate", "feat_Drate")]
        Rben = Rtr[ytr == 0]; src = Rben[np.random.default_rng(5000 + seed).integers(0, len(Rben), len(Rte_a))]
        cand = [i for i in range(len(nm)) if i not in set(rate) and nm[i] not in ("feat_Source_Port", "feat_Destination_Port")]
        ctrl = sorted(int(i) for i in np.random.default_rng(7000 + seed).choice(cand, 3, replace=False))
        rules = [k for k, v in base.items() if "thr" in v]
        def at(sc_, k):
            t, fp0 = base[k]["thr"], base[k]["fp"]; tp = int((sc_ >= t).sum()); n = len(Rte_a)
            return dict(mcc=mcc(tp, fp0, n - tp, len(ctx["Rtb"]) - fp0), recall=tp / n, fp=fp0, tp=tp, thr=t)
        o = dict(rate_cols=[nm[i] for i in rate], ctrl_cols=[nm[i] for i in ctrl])
        for lab, cols in (("rate", rate), ("ctrl", ctrl)):
            Re = Rte_a.copy(); Re[:, cols] = src[:, cols]
            s_new = predict(model, Re, err(ae, sc, Re), var, clip); s_old = predict(model, Re, Ete_a, var, clip)
            o[lab] = {k: at(s_new, k) for k in rules}; o[lab + "_stale"] = {k: at(s_old, k) for k in rules}
        return o
'''
rep("    st_te = stage[i_te]; res = {}; trees = {}\n", "    st_te = stage[i_te]; res = {}; trees = {}; mim = {}\n" + FN)
rep("        res[name] = evaluate(vb, va, tb, ta, st_te)\n",
    "        res[name] = evaluate(vb, va, tb, ta, st_te)\n        if name in (\"lgbm_full\", \"lgbm_noscore\"): mim[name] = mimic_eval(model, var, res[name])\n")
rep('json.dump({"info": info, "res": res}, ', 'json.dump({"info": info, "res": res, "mimic": mim}, ')
open(dst, "w").write(s); print("wrote", dst, "- 3 edits applied")

"""How much does the evaluation choice change which model wins?
Reads aptevalkit result folders (one folder per rung) and reports
  1) the winner of every single run (how often a single run picks each model),
  2) the median-MCC ranking per rung and the Kendall tau between rungs,
  3) the share of single runs whose winner differs from the rung's median-based winner.
Usage:
  python rank_stability.py --rule fpr4e-05 --exclude ae_only iforest ocsvm \
      --rung "row=DIR1" --rung "5s_blk=DIR2" --rung "120s=DIR3" --rung "chrono=DIR4"
"""
import argparse, glob, json, itertools
import numpy as np
from scipy.stats import kendalltau
ap=argparse.ArgumentParser(); ap.add_argument("--rule",required=True)
ap.add_argument("--rung",action="append",required=True); ap.add_argument("--exclude",nargs="*",default=[]); ap.add_argument("--common",action="store_true")
a=ap.parse_args()
R={}
for item in a.rung:
    name,d=item.split("=",1); M={}
    for f in sorted(glob.glob(d+"/*.json")):
        for m,rules in json.load(open(f))["res"].items():
            if m in a.exclude or a.rule not in rules: continue
            M.setdefault(m,[]).append(rules[a.rule]["mcc"])
    R[name]=M
if a.common:
    keep=set.intersection(*[set(M) for M in R.values()]); R={k:{m:v for m,v in M.items() if m in keep} for k,M in R.items()}; print('common models:',sorted(keep))
for name,M in R.items():
    models=sorted(M); n=min(len(v) for v in M.values())
    A=np.array([M[m][:n] for m in models])            # models x runs
    med=np.median(A,axis=1); best=models[int(np.argmax(med))]
    wins=np.argmax(A,axis=0); share={models[i]:float((wins==i).mean()) for i in set(wins)}
    diff=float((np.array(models)[wins]!=best).mean())
    print(f"\n[{name}] runs={n} median-winner={best}")
    print("  single-run winners:",{k:round(v,2) for k,v in sorted(share.items(),key=lambda x:-x[1])})
    print(f"  share of single runs whose winner differs from the median winner: {diff:.2f}")
    R[name]={m:float(x) for m,x in zip(models,med)}
print("\nKendall tau between rung rankings (median MCC):")
for x,y in itertools.combinations(R,2):
    c=sorted(set(R[x])&set(R[y])); t,p=kendalltau([R[x][m] for m in c],[R[y][m] for m in c])
    print(f"  {x:>10} vs {y:<10} tau={t:+.2f} (n={len(c)} models)")

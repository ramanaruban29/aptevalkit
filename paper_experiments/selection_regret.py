import argparse, glob, json, itertools
import numpy as np
ap=argparse.ArgumentParser(); ap.add_argument("--rule",required=True)
ap.add_argument("--exclude",nargs="*",default=[]); ap.add_argument("--rung",action="append",required=True)
ap.add_argument("--tol",type=float,default=0.02)
a=ap.parse_args()
R={}
for item in a.rung:
    name,d=item.split("=",1); M={}
    for f in sorted(glob.glob(d+"/*.json")):
        for m,rules in json.load(open(f))["res"].items():
            if m in a.exclude or a.rule not in rules: continue
            M.setdefault(m,[]).append(rules[a.rule]["mcc"])
    R[name]=M
print("%-10s -> %-10s %6s %12s %10s %12s %14s"%("select on","test on","models","picked","regret","1-run mean","1-run >tol"))
for A,B in itertools.permutations(R,2):
    common=sorted(set(R[A])&set(R[B]))
    if len(common)<3: continue
    nA=min(len(R[A][m]) for m in common)
    medA=np.array([np.median(R[A][m]) for m in common]); medB=np.array([np.median(R[B][m]) for m in common])
    pick=int(np.argmax(medA)); reg=float(medB.max()-medB[pick])
    runs=np.array([R[A][m][:nA] for m in common]); picks=runs.argmax(axis=0)
    regs=medB.max()-medB[picks]
    print("%-10s -> %-10s %6d %12s %10.3f %12.3f %13.0f%%"%(A,B,len(common),common[pick][:12],reg,regs.mean(),100*(regs>a.tol).mean()))

"""Reliance versus necessity on DAPT2020 (5 s bursts, random benign split; written 2026-12-26, before any run).
Same design as redundancy_test.py (CICAPT-IIoT). LightGBM without the AE score; features ranked by gain on TRAINING data only.
  shuf_topJ    test time: top-J feature permuted across test flows, model unchanged   (reliance), J = 1..10
  drop_topJ    retrain without the top-J feature                                      (necessity), J = 1..10
  dropcum_K    retrain without the K highest-gain features together, K = 2..10
  drop_ports   retrain without Src Port and Dst Port;  drop_rate4  without Flow Packets/s, Flow Bytes/s, Fwd Packets/s, Bwd Packets/s
Targets 0.2%, 0.5% (main), 1% and the MCC rule, as in the DAPT2020 shuffle table. Each model uses thresholds from its own benign validation scores.
Training benign flows are capped at --train_benign_cap (default 300000) in addition to the 50:1 ratio, to bound run time; this is for this test only.
Primary comparisons (fixed in advance, rule 0.5%): base vs shuf_top1, base vs drop_top1, base vs dropcum_5. All others exploratory.
Usage (WSL, venv active), in experiments_v4:
  python dapt_redundancy_test.py --kit /home/ramanan/apt_project/retrain_phase2/aptevalkit --check
  python dapt_redundancy_test.py --kit /home/ramanan/apt_project/retrain_phase2/aptevalkit --selftest
  python dapt_redundancy_test.py --kit /home/ramanan/apt_project/retrain_phase2/aptevalkit --seeds 10
  python dapt_redundancy_test.py --kit /home/ramanan/apt_project/retrain_phase2/aptevalkit --summarize
"""
import argparse, json, os, sys
import numpy as np
P=dict(csv="/mnt/d/dapt_work/dapt_clean.csv", out="/mnt/d/dapt_work/results_redund_dapt")
ap=argparse.ArgumentParser()
ap.add_argument("--kit",default=None); ap.add_argument("--seeds",type=int,default=10)
ap.add_argument("--cap",type=int,default=1000000,help="benign flows kept (all attacks kept)")
ap.add_argument("--train_benign_cap",type=int,default=300000)
ap.add_argument("--csv",default=None); ap.add_argument("--check",action="store_true")
ap.add_argument("--summarize",action="store_true"); ap.add_argument("--selftest",action="store_true")
a=ap.parse_args()
if a.csv: P["csv"]=a.csv
if a.kit: sys.path.insert(0,a.kit)
if a.summarize:
    import subprocess
    env=dict(os.environ); env["PYTHONPATH"]=(a.kit or ".")+os.pathsep+env.get("PYTHONPATH","")
    subprocess.run([sys.executable,"-m","aptevalkit","summarize",P["out"],"--deployed","base"],env=env); sys.exit()
PORTS=("Src Port","Dst Port"); RATES=("Flow Packets/s","Flow Bytes/s","Fwd Packets/s","Bwd Packets/s")
def load():
    import pandas as pd
    head=pd.read_csv(P["csv"],nrows=3000)
    names=[c for c in head.select_dtypes("number").columns if c not in ("y","sec")]
    df=pd.read_csv(P["csv"],usecols=names+["y","sec"],dtype={c:np.float32 for c in names})
    y=df["y"].values.astype(int); sec=df["sec"].values.astype(float); X=df[names].values; del df
    bad=~np.isfinite(X); print("non-finite cells replaced by 0:",int(bad.sum()))
    X[bad]=0.0; o=np.argsort(sec,kind="stable"); X,y,sec=X[o],y[o],sec[o]
    rng=np.random.default_rng(0); att=np.where(y==1)[0]; ben=np.where(y==0)[0]
    keep=np.sort(np.r_[att,rng.choice(ben,min(a.cap,len(ben)),replace=False)])
    return np.asarray(X[keep],dtype=np.float32),y[keep],sec[keep],names
if a.selftest:
    rng=np.random.default_rng(0); n=20000; y=(rng.random(n)<.02).astype(int)
    names=list(PORTS)+list(RATES)+["f0","f1","f2"]
    X=rng.normal(size=(n,9)); X[y==1,6:]+=1.0; X[y==1,2]+=1.0; ts=np.sort(rng.uniform(0,86400,n))
else:
    X,y,ts,names=load()
    print("rows %d | attacks %d | benign %d | features %d | span %.1f h"%(len(y),y.sum(),(y==0).sum(),len(names),(ts.max()-ts.min())/3600))
    print("first features:",names[:3],"| last:",names[-3:]); print("ports found:",[p in names for p in PORTS],"| rates found:",[r in names for r in RATES])
    if a.check: sys.exit()
import aptevalkit as ak, lightgbm as lgb
od=P["out"] if not a.selftest else "/tmp/dredund_selftest"; os.makedirs(od+"/ranks",exist_ok=True)
pi=[names.index(n) for n in PORTS if n in names]; r4=[names.index(n) for n in RATES if n in names]
K=min(10,X.shape[1]); allc=list(range(X.shape[1]))
def fit(Xtr,ytr,cols,seed):
    m=lgb.LGBMClassifier(n_estimators=200,learning_rate=.05,num_leaves=31,random_state=seed,verbose=-1,n_jobs=4)
    m.fit(Xtr[:,cols],ytr); return m
def fit_predict(tr,va,te,seed):
    rg=np.random.default_rng(seed+1000)
    b=tr[y[tr]==0]; b=rg.choice(b,min(len(b),50*max(1,int(y[tr].sum())),a.train_benign_cap),replace=False)
    idx=np.r_[b,tr[y[tr]==1]]; Xi,yi=X[idx],y[idx]; Xv,Xt=X[va],X[te]
    base=fit(Xi,yi,allc,seed); order=[int(c) for c in np.argsort(-base.booster_.feature_importance("gain"))[:K]]
    sv=base.predict_proba(Xv)[:,1]; out={"base":(sv,base.predict_proba(Xt)[:,1])}
    def drop(removed,name):
        kc=[c for c in allc if c not in removed]
        if len(kc)<2: return
        m=fit(Xi,yi,kc,seed); out[name]=(m.predict_proba(Xv[:,kc])[:,1],m.predict_proba(Xt[:,kc])[:,1])
    for j,c in enumerate(order,1):
        Z=Xt.copy(); Z[:,c]=rg.permutation(Z[:,c]); out[f"shuf_top{j}"]=(sv,base.predict_proba(Z)[:,1])
        drop([c],f"drop_top{j}")
        if j>=2: drop(order[:j],f"dropcum_{j}")
    if pi: drop(pi,"drop_ports")
    if r4: drop(r4,"drop_rate4")
    json.dump({"seed":seed,"top":[names[c] for c in order]},open(f"{od}/ranks/rank_seed{seed:02d}.json","w"))
    return out
rule="fpr0.005"
res=ak.run_protocol(ts,y,fit_predict,mode="burst",gap=5.0,benign="random",seeds=range(a.seeds if not a.selftest else 2),
                    fpr_targets=(2e-3,5e-3,1e-2),out_dir=od)
rows,paired=ak.summarize(res,deployed="base")
for r in rows:
    if r["rule"]==rule: print("%-12s %s MCC %.3f recall %.3f FP %.0f"%(r["model"],r["rule"],r["mcc_median"],r["recall_median"],r["fp_median"]))

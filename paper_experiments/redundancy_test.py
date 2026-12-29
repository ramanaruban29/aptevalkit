"""Reliance versus necessity (CICAPT-IIoT, 5 s bursts, blocked benign; written 2026-12-25, before any run).
LightGBM without the AE score. Features are ranked by gain on TRAINING data only (no test information).
  shuf_topJ    test time: top-J feature permuted across test flows, model unchanged     (reliance), J = 1..10
  drop_topJ    retrain without the top-J feature, test data unchanged                  (necessity), J = 1..10
  dropcum_K    retrain without the K highest-gain features together, K = 2..10         (how many are needed)
  drop_ports   retrain without both ports;  drop_rate3  retrain without feat_Rate, feat_Srate, feat_Drate
Every model uses thresholds from its own unedited benign validation scores. Nothing is rescaled.
Primary comparisons (fixed in advance): base vs shuf_top1, base vs drop_top1, base vs dropcum_5. All others exploratory.
Usage (WSL, venv active), in experiments_v4:
  python redundancy_test.py --kit /home/ramanan/apt_project/retrain_phase2/aptevalkit --selftest
  python redundancy_test.py --kit /home/ramanan/apt_project/retrain_phase2/aptevalkit --seeds 10
  python redundancy_test.py --kit /home/ramanan/apt_project/retrain_phase2/aptevalkit --summarize
"""
import argparse, json, os, sys
import numpy as np
P=dict(X="../X_full.npy", names="../feature_names.json", ts="ts_full.npy",
       att="../all_attack_bursts.csv", out="/mnt/d/dapt_work/results_redund")
ap=argparse.ArgumentParser()
ap.add_argument("--kit",default=None); ap.add_argument("--seeds",type=int,default=10)
ap.add_argument("--cap",type=int,default=1000000); ap.add_argument("--summarize",action="store_true")
ap.add_argument("--selftest",action="store_true")
a=ap.parse_args()
if a.kit: sys.path.insert(0,a.kit)
if a.summarize:
    import subprocess
    env=dict(os.environ); env["PYTHONPATH"]=(a.kit or ".")+os.pathsep+env.get("PYTHONPATH","")
    subprocess.run([sys.executable,"-m","aptevalkit","summarize",P["out"],"--deployed","base"],env=env); sys.exit()
import aptevalkit as ak, lightgbm as lgb
if a.selftest:
    rng=np.random.default_rng(0); n=20000; y=(rng.random(n)<.02).astype(int)
    names=["feat_Source_Port","feat_Destination_Port","feat_Rate","feat_Srate","feat_Drate","f0","f1","f2"]
    X=rng.normal(size=(n,8)); X[y==1,5:]+=1.0; X[y==1,2]+=1.0; ts=np.sort(rng.uniform(0,86400,n))
else:
    X=np.load(P["X"],mmap_mode="r")[:,1:]; names=json.load(open(P["names"]))
    names=names["feature_names"] if isinstance(names,dict) else names
    names=[n for n in names if n!="anomaly_score"][:X.shape[1]]
    ts=np.load(P["ts"]); import pandas as pd
    y=np.zeros(len(ts),int); y[pd.read_csv(P["att"])["csv_row"].values]=1
    rng=np.random.default_rng(0); keep=np.where(y==1)[0]; ben=np.where(y==0)[0]
    keep=np.sort(np.r_[keep,rng.choice(ben,min(a.cap,len(ben)),replace=False)])
    X=np.asarray(X[keep],dtype=np.float32); y=y[keep]; ts=ts[keep]
od=P["out"] if not a.selftest else "/tmp/redund_selftest"; os.makedirs(od+"/ranks",exist_ok=True)
pi=[names.index(n) for n in ("feat_Source_Port","feat_Destination_Port") if n in names]
r3=[names.index(n) for n in ("feat_Rate","feat_Srate","feat_Drate") if n in names]
K=min(10,X.shape[1]); allc=list(range(X.shape[1]))
def fit(Xtr,ytr,cols,seed):
    m=lgb.LGBMClassifier(n_estimators=200,learning_rate=.05,num_leaves=31,random_state=seed,verbose=-1,n_jobs=4)
    m.fit(Xtr[:,cols],ytr); return m
def fit_predict(tr,va,te,seed):
    rg=np.random.default_rng(seed+1000)
    b=tr[y[tr]==0]; b=rg.choice(b,min(len(b),50*max(1,int(y[tr].sum()))),replace=False)
    idx=np.r_[b,tr[y[tr]==1]]; Xi,yi=X[idx],y[idx]; Xv,Xt=X[va],X[te]
    base=fit(Xi,yi,allc,seed); order=[int(c) for c in np.argsort(-base.booster_.feature_importance("gain"))[:K]]
    sv=base.predict_proba(Xv)[:,1]; out={"base":(sv,base.predict_proba(Xt)[:,1])}
    def drop(removed,name):
        kc=[c for c in allc if c not in removed]
        if len(kc)<2: return
        m=fit(Xi,yi,kc,seed)
        out[name]=(m.predict_proba(Xv[:,kc])[:,1],m.predict_proba(Xt[:,kc])[:,1])
    for j,c in enumerate(order,1):
        Z=Xt.copy(); Z[:,c]=rg.permutation(Z[:,c]); out[f"shuf_top{j}"]=(sv,base.predict_proba(Z)[:,1])
        drop([c],f"drop_top{j}")
        if j>=2: drop(order[:j],f"dropcum_{j}")
    if pi: drop(pi,"drop_ports")
    if r3: drop(r3,"drop_rate3")
    json.dump({"seed":seed,"top":[names[c] for c in order]},open(f"{od}/ranks/rank_seed{seed:02d}.json","w"))
    return out
res=ak.run_protocol(ts,y,fit_predict,mode="burst",gap=5.0,benign="block",seeds=range(a.seeds if not a.selftest else 2),
                    fpr_targets=(4e-5,) if not a.selftest else (5e-3,),out_dir=od)
rows,paired=ak.summarize(res,deployed="base")
for r in rows:
    if r["rule"].startswith("fpr"): print("%-12s %s MCC %.3f recall %.3f FP %.0f"%(r["model"],r["rule"],r["mcc_median"],r["recall_median"],r["fp_median"]))

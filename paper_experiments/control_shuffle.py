"""Control for the port-shuffle stress test (CICAPT-IIoT, 5 s bursts, blocked benign).
For each run it trains LightGBM (no AE score) and scores the test set four ways:
  base        unchanged test features
  portshuf    Source_Port and Destination_Port permuted across test flows
  ctrl_top    the 2 non-port features with the highest LightGBM gain, permuted
  ctrl_rand   2 random non-port features, permuted (new draw every run)
Thresholds come from benign validation scores (aptevalkit FPR rule), never from the shuffled data.
Usage (WSL):  source ~/apt_project/venv/bin/activate
  python control_shuffle.py --kit PATH/TO/aptevalkit-main --seeds 10
  python control_shuffle.py --summarize
"""
import argparse, json, glob, os, sys
import numpy as np
P=dict(X="../X_full.npy", names="../feature_names.json", ts="ts_full.npy",
       att="../all_attack_bursts.csv", out="/mnt/d/dapt_work/results_ctrl")
ap=argparse.ArgumentParser()
ap.add_argument("--kit",default=None); ap.add_argument("--seeds",type=int,default=10)
ap.add_argument("--cap",type=int,default=1000000,help="benign flows kept (all attacks kept)")
ap.add_argument("--summarize",action="store_true"); ap.add_argument("--selftest",action="store_true")
a=ap.parse_args()
if a.kit: sys.path.insert(0,a.kit)

def summarize():
    import subprocess
    env=dict(os.environ); env["PYTHONPATH"]=(a.kit or ".")+os.pathsep+env.get("PYTHONPATH","")
    subprocess.run([sys.executable,"-m","aptevalkit","summarize",P["out"],"--deployed","lgbm_base"],env=env)
if a.summarize: summarize(); sys.exit()

import lightgbm as lgb, aptevalkit as ak
from sklearn.preprocessing import StandardScaler
if a.selftest:
    rng=np.random.default_rng(0); n=20000
    X=rng.normal(size=(n,8)); y=(rng.random(n)<.02).astype(int); X[y==1]+=1.5
    X[:,0]=np.where(y==1,rng.integers(1,50,n),rng.integers(1000,65000,n)); X[:,1]=X[:,0]
    ts=np.sort(rng.uniform(0,86400,n)); names=["feat_Source_Port","feat_Destination_Port"]+[f"f{i}" for i in range(6)]
else:
    X=np.load(P["X"],mmap_mode="r")[:,1:]; names=json.load(open(P["names"]))
    names=names["feature_names"] if isinstance(names,dict) else names
    names=[n for n in names if n!="anomaly_score"][:X.shape[1]]
    ts=np.load(P["ts"]); import pandas as pd
    y=np.zeros(len(ts),int); y[pd.read_csv(P["att"])["csv_row"].values]=1
    rng=np.random.default_rng(0); keep=np.where(y==1)[0]; ben=np.where(y==0)[0]
    keep=np.sort(np.r_[keep,rng.choice(ben,min(a.cap,len(ben)),replace=False)])
    X=np.asarray(X[keep],dtype=np.float32); y=y[keep]; ts=ts[keep]
pi=[i for i,n in enumerate(names) if n in("feat_Source_Port","feat_Destination_Port")]; assert len(pi)==2,pi
non=[i for i in range(X.shape[1]) if i not in pi]

def shuf(Xt,cols,rg):
    Z=Xt.copy()
    for c in cols: Z[:,c]=rg.permutation(Z[:,c])
    return Z
def fit_predict(tr,va,te,seed):
    rg=np.random.default_rng(seed+1000)
    sc=StandardScaler().fit(X[tr][y[tr]==0]); f=lambda Z: sc.transform(Z)
    b=tr[y[tr]==0]; b=rg.choice(b,min(len(b),50*max(1,int(y[tr].sum()))),replace=False)
    idx=np.r_[b,tr[y[tr]==1]]
    m=lgb.LGBMClassifier(n_estimators=200,learning_rate=.05,num_leaves=31,random_state=seed,verbose=-1,n_jobs=4)
    m.fit(f(X[idx]),y[idx]); g=m.booster_.feature_importance("gain")
    top=[non[i] for i in np.argsort(-g[non])[:2]]; rnd=list(rg.choice(non,2,replace=False))
    print("seed",seed,"top",[names[i] for i in top],"rand",[names[i] for i in rnd])
    sv=m.predict_proba(f(X[va]))[:,1]; Xt=X[te]; out={}
    for nm,cols in (("base",[]),("portshuf",pi),("ctrl_top",top),("ctrl_rand",rnd),("ctrl_rate",[names.index("feat_Rate")])):
        out["lgbm_"+nm]=(sv,m.predict_proba(f(shuf(Xt,cols,rg)))[:,1])
    return out
os.makedirs(P["out"],exist_ok=True) if not a.selftest else None
out=P["out"] if not a.selftest else "/tmp/ctrl_selftest"
res=ak.run_protocol(ts,y,fit_predict,mode="burst",gap=5.0,benign="block",seeds=range(a.seeds if not a.selftest else 2),
                    fpr_targets=(4e-5,) if not a.selftest else (5e-3,),out_dir=out)
rows,paired=ak.summarize(res,deployed="lgbm_base"); print(rows)
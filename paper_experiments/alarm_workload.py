"""Turn false-positive counts into alarms per hour of traffic.
For each rung folder it takes, per run, the realised false-positive rate on the test benign flows
(fp / benign_test) and multiplies it by the average flow rate of the whole capture (flows per hour).
Usage:
  python alarm_workload.py --ts ts_full.npy --rule fpr4e-05 --models lgbm_full lgbm_noscore rf et \
      --rung "row=DIR" --rung "5s_blk=DIR" ...
Output: per rung and model, median realised FPR, median FP count and median alarms per hour.
Caveat: alarms/hour assumes the test traffic has the same average flow rate as the whole capture.
"""
import argparse, glob, json
import numpy as np
ap=argparse.ArgumentParser()
ap.add_argument("--ts",required=True,help="npy of flow timestamps in seconds")
ap.add_argument("--rule",required=True); ap.add_argument("--models",nargs="+",required=True)
ap.add_argument("--rung",action="append",required=True)
a=ap.parse_args()
ts=np.load(a.ts,mmap_mode="r"); hours=(float(ts[-1])-float(ts[0]))/3600.0
if hours<=0: hours=(float(np.max(ts))-float(np.min(ts)))/3600.0
fph=len(ts)/hours
print(f"capture: {len(ts):,} flows over {hours:.1f} h -> {fph:,.0f} flows/hour on average\n")
print("%-10s %-16s %10s %10s %14s  runs"%("rung","model","FPR_med","FP_med","alarms/hour"))
for item in a.rung:
    name,d=item.split("=",1); acc={m:([],[]) for m in a.models}
    for f in sorted(glob.glob(d+"/*.json")):
        r=json.load(open(f)); nb=r["info"]["benign_sizes"][2]
        for m in a.models:
            c=r["res"].get(m,{}).get(a.rule)
            if c and nb: acc[m][0].append(c["fp"]/nb); acc[m][1].append(c["fp"])
    for m,(fpr,fp) in acc.items():
        if fpr: print("%-10s %-16s %10.2e %10.1f %14.1f  %d"%(name,m,np.median(fpr),np.median(fp),np.median(fpr)*fph,len(fpr)))

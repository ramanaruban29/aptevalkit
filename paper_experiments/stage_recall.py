import argparse, glob, json
import numpy as np
ap=argparse.ArgumentParser(); ap.add_argument("--rule",required=True)
ap.add_argument("--models",nargs="+",required=True); ap.add_argument("--rung",action="append",required=True)
a=ap.parse_args()
for item in a.rung:
    name,d=item.split("=",1); files=sorted(glob.glob(d+"/*.json"))
    print(f"\n=== {name}  ({len(files)} runs)")
    for m in a.models:
        rec={}; cnt={}
        for f in files:
            r=json.load(open(f)); c=r["res"].get(m,{}).get(a.rule)
            if not c or "stage_recall" not in c: continue
            for s,v in c["stage_recall"].items():
                rec.setdefault(s,[]).append(v); cnt.setdefault(s,[]).append(r["info"].get("test_stages",{}).get(s,np.nan))
        if not rec: continue
        print(f"  {m}")
        for s in sorted(rec):
            print(f"     {s:28s} recall_med {np.median(rec[s]):.3f}  test_attacks_med {np.nanmedian(cnt[s]):6.0f}  runs {len(rec[s])}")

import io, sys
import numpy as np, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
RUNS = ["baseline","seed52","seed62","seed72","sparse005","sparse02","temp03","temp07"]
G = {"seed":RUNS[1:4],"parameter":RUNS[4:],"all":RUNS}
cols = ["event_id","target_station_id","u_norm","u_share_pos","l_share_pos","r_share_pos","dominant_source"]
dom = {"local_persistence":"L_dom","external_shock":"R_dom","upstream":"U_dom"}
rows=[]; ids={}
for r in RUNS:
    d = pd.read_parquet(f"per_run_events/events_{r}.parquet", columns=cols)
    s = d[d.u_norm!=0]; ids[r]=set(s.event_id)
    row=dict(run=r,n=len(s),U=s.u_share_pos.mean(),L=s.l_share_pos.mean(),R=s.r_share_pos.mean())
    for k,v in dom.items(): row[v]=100*(s.dominant_source==k).mean()
    rows.append(row)
pr=pd.DataFrame(rows); pr.to_csv("followup_subset37041_ownpop_per_run.csv",index=False)
print(pr.round(4).to_string(index=False))
out=[]
for q in ["U","L","R","L_dom","R_dom","U_dom"]:
    for g,m in G.items():
        v=pr.loc[pr.run.isin(m),q].to_numpy()
        out.append(dict(quantity=q,group=g,runs=len(v),baseline=pr.loc[pr.run=="baseline",q].iloc[0],mean=v.mean(),sd=v.std(ddof=1),min=v.min(),max=v.max()))
o=pd.DataFrame(out); o.to_csv("followup_subset37041_ownpop_dispersion.csv",index=False)
print(o.round(4).to_string(index=False))
u=set().union(*ids.values()); inter=set.intersection(*ids.values())
print("union of runs' own u!=0 sets:",len(u)," intersection:",len(inter))

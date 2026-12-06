import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import het_analysis as het
EV = r"0511_ana\06_causal_attribution\06.0_main_regime_events_class4_ulr.csv"
d = pd.read_csv(EV, encoding="utf-8-sig", usecols=["event_id","target_station_id","variable","u_norm","y_norm","u_directed","l_directed","r_directed","u_share_signed","l_share_signed","r_share_signed","u_share_pos","l_share_pos","r_share_pos","dominant_source"])
d["sid"] = d.target_station_id.astype(int)
full_ids = np.sort(d.sid.unique())
boot = het.ClusterBoot(full_ids)
s = d[d.u_norm!=0].copy()
print("comparable onsets", len(s))
print("directed terms <=0 (clamped to 0): U %.3f  L %.3f  R %.3f | U and L both <=0: %.4f" % (
    (s.u_directed<=0).mean(), (s.l_directed<=0).mean(), (s.r_directed<=0).mean(), ((s.u_directed<=0)&(s.l_directed<=0)).mean()))
print("R exactly 1: %d (%.2f%%) ; R>=0.99: %d (%.2f%%)" % ((s.r_share_pos==1).sum(), 100*(s.r_share_pos==1).mean(), (s.r_share_pos>=0.99).sum(), 100*(s.r_share_pos>=0.99).mean()))
print("signed shares sum check (first 5):", (s.u_share_signed+s.l_share_signed+s.r_share_signed).head().round(6).tolist())

def summarize(x, label, u="u_share_pos", l="l_share_pos", r="r_share_pos"):
    site = x.groupby("sid").agg(u=(u,"mean"), l=(l,"mean"), r=(r,"mean"), n=("event_id","size"),
        du=("dominant_source", lambda z:(z=="upstream").mean()), dl=("dominant_source", lambda z:(z=="local_persistence").mean()),
        dr=("dominant_source", lambda z:(z=="external_shock").mean())).reset_index()
    one = np.ones(len(site)); ids = site.sid.values
    lu,lo,hi,ns = boot.ratio(ids, (site.l-site.u).values, one)
    return dict(population=label, onsets=len(x), sites=ns,
        U_event=x[u].mean(), L_event=x[l].mean(), R_event=x[r].mean(),
        U_site=site.u.mean(), L_site=site.l.mean(), R_site=site.r.mean(),
        LminusU_site=lu, lo=lo, hi=hi,
        dom_U=100*(x.dominant_source=="upstream").mean(), dom_L=100*(x.dominant_source=="local_persistence").mean(), dom_R=100*(x.dominant_source=="external_shock").mean())
rows = [summarize(s, "all 37,041 comparable onsets"),
        summarize(s[s.r_share_pos<1], "excluding R = 1 exactly"),
        summarize(s[s.r_share_pos<0.99], "excluding R >= 0.99"),
        summarize(s, "signed (untruncated) shares, all 37,041", "u_share_signed","l_share_signed","r_share_signed")]
out = pd.DataFrame(rows); out.to_csv("followup_r6_saturation.csv", index=False)
pd.set_option("display.width",250)
print(out.round(4).to_string(index=False))
# signed shares: medians, and share of onsets with L signed share < U signed share
print("signed shares median U/L/R:", round(s.u_share_signed.median(),3), round(s.l_share_signed.median(),3), round(s.r_share_signed.median(),3))
print("signed L>U in %.1f%% of onsets" % (100*(s.l_share_signed>s.u_share_signed).mean()))
# severity relation
s["absy"]=s.y_norm.abs()
print("Spearman(|Y|, R share) = %.3f ; Spearman(|Y|, L share) = %.3f ; Spearman(|Y|, U share) = %.3f" % (
    s.absy.corr(s.r_share_pos, method="spearman"), s.absy.corr(s.l_share_pos, method="spearman"), s.absy.corr(s.u_share_pos, method="spearman")))
q = pd.qcut(s.absy, 5, labels=False)
print(s.groupby(q)[["u_share_pos","l_share_pos","r_share_pos"]].mean().round(3).assign(absY_median=s.groupby(q).absy.median().round(2)).to_string())

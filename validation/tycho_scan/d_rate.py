import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
O=pd.read_parquet("orbits_raw.parquet"); orb={c:O[c].values for c in O.columns}; orb["rate"]=np.ones(len(O))
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb"]); h=pd.read_csv("../../static/hip2.csv",usecols=["hip","ra","dec"])
h=h[h.hip.isin(R.hip.unique())]; hs=h.hip.values[np.random.default_rng(7).random(len(h))<0.25]; H=h.set_index("hip").loc[hs]
pos=pd.Series(np.arange(len(O)),index=O.iorb.values)
ovsum=np.zeros(len(O)); nsum=np.zeros(len(O)); npred=np.zeros(len(O)); nhit=np.zeros(len(O))
cnt=R[R.hip.isin(hs)].groupby(["hip","iorb"]).size()
for hp,(ra,de) in H[["ra","dec"]].iterrows():
    p=ts.passes(ra,de,orb,h_deg=0.45); j=pos[p["iorb"]].values; ovsum[j]+=p["w"]; npred[j]+=1
    a=cnt.loc[hp]; ja=pos[a.index].values; nsum[ja]+=a.values
    hit=np.isin(p["iorb"],a.index); nhit[j[hit]]+=1
O["rate"]=nsum/np.maximum(ovsum,1e-9); O["frac_passes_observed"]=nhit/np.maximum(npred,1)
print(O.rate.describe()); print(O.frac_passes_observed.describe())
O.to_parquet("orbits_rate.parquet")

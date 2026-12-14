import sys, os; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
O=pd.read_parquet("orbits_raw.parquet"); orb={c:O[c].values for c in O.columns}; orb["rate"]=np.ones(len(O))
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb"]); h=pd.read_csv("../../static/hip2.csv",usecols=["hip","ra","dec"])
rng=np.random.default_rng(5); hs=rng.choice(h.hip.values,3000,replace=False); H=h.set_index("hip").loc[hs]
cnt=R[R.hip.isin(hs)].groupby(["hip","iorb"]).size()
for hd in (0.35,0.40,0.45,0.50,0.55):
    tp=fp=fn=0; ovs=[];ns=[]
    for hp,(ra,de) in H[["ra","dec"]].iterrows():
        p=ts.passes(ra,de,orb,h_deg=hd); pred=set(p["iorb"]); act=cnt.loc[hp]; aset=set(act.index)
        tp+=len(pred&aset); fp+=len(pred-aset); fn+=len(aset-pred)
        d=dict(zip(p["iorb"],p["w"])); ovs+= [d.get(i,0) for i in act.index]; ns+=list(act.values)
    ovs=np.array(ovs); ns=np.array(ns); k=ovs>0
    print(f"h={hd}: recall {tp/(tp+fn):.3f} precision {tp/(tp+fp):.3f}  corr(n, overlap) {np.corrcoef(ns[k],ovs[k])[0,1]:.3f}  median n/ov {np.median(ns[k]/ovs[k]):.0f}",flush=True)

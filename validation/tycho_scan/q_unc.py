# how wrong can W be? sensitivity of E, b and of a smeared orbit prediction to r, transit weights, and the transit set
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb","epoch","cpsi","spsi","sres"]); h=pd.read_csv("../../static/hip2.csv",usecols=["hip","ra","dec"])
O=pd.read_parquet("orbits_rate.parquet"); Oi=O.set_index("iorb"); orb={c:O[c].values for c in O.columns}; orb["h_deg"]=0.45
h=h[h.hip.isin(R.hip.unique())]; hs=np.random.default_rng(21).choice(h.hip.values,2500,replace=False); H=h.set_index("hip").loc[hs]; G=R[R.hip.isin(hs)].groupby("hip")
def summ(t,c,s,w,r,ra,de,earth):
    W,N=ts.weights(c,s,w,r); E=np.einsum("kij,k->ij",W,t); b=np.einsum("kij,kj->i",W,ts.parallax_vectors(ra,de,earth))
    # a circular face-on orbit, P=6 yr, a=1 (unit), random phase: prediction error per unit amplitude
    ph=np.random.default_rng(0).uniform(0,2*np.pi); o=np.stack([np.cos(2*np.pi*t/6+ph),np.sin(2*np.pi*t/6+ph)],-1)
    return np.r_[E[0,0],E[1,1],E[0,1],b,ts.predict(W,o)]
out={k:[] for k in ("base","r0.1","r0.3","sres","gen","gen_r0.1","gen_r0.3")}
for hp,(ra,de) in H[["ra","dec"]].iterrows():
    a=G.get_group(hp); ag=a.groupby("iorb").agg(epoch=("epoch","first"),cpsi=("cpsi","mean"),spsi=("spsi","mean"),n=("cpsi","size"),ws=("sres",lambda x: np.sum(1/np.clip(np.abs(x),0.5,None)**2)))
    e=Oi.loc[ag.index,["earth_x","earth_y","earth_z"]].values; t=ag.epoch.values; c,s=ag.cpsi.values,ag.spsi.values
    out["base"].append(summ(t,c,s,ag.n.values*1.0,0.2,ra,de,e)); out["r0.1"].append(summ(t,c,s,ag.n.values*1.0,0.1,ra,de,e)); out["r0.3"].append(summ(t,c,s,ag.n.values*1.0,0.3,ra,de,e))
    out["sres"].append(summ(t,c,s,ag.ws.values,0.2,ra,de,e))
    p=ts.passes(ra,de,orb)
    for k,rr in (("gen",0.2),("gen_r0.1",0.1),("gen_r0.3",0.3)): out[k].append(summ(p["epoch"],p["cpsi"],p["spsi"],p["w"],rr,ra,de,p["earth"]))
B=np.array(out["base"]); names=["E_aa","E_dd","E_ad","b_ra","b_dec","orb6_ra","orb6_dec"]
print("rms of base:",dict(zip(names,np.round(np.std(B,0),4))))
for k in out:
    if k=="base": continue
    D=np.array(out[k])-B; print(f"{k:9s} rms diff:",dict(zip(names,np.round(np.sqrt(np.mean(D**2,0)),4))))
Dg=np.array(out["gen"])-B; Qb=np.cov(Dg[:,3:5].T); print("Q_b (generator - own records) [aa, ad, dd]:",np.round([Qb[0,0],Qb[0,1],Qb[1,1]],5))
print("generator - own records, mean:",dict(zip(names,np.round(np.mean(Dg,0),4))))

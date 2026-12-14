import sys, os; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
O=pd.read_parquet(sys.argv[2] if len(sys.argv)>2 else "orbits_rate.parquet"); orb={c:O[c].values for c in O.columns}
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb","epoch","cpsi","spsi"]); h=pd.read_csv("../../static/hip2.csv",usecols=["hip","ra","dec"])
rng=np.random.default_rng(6); h=h[h.hip.isin(R.hip.unique())]; hs=rng.choice(h.hip.values,3000,replace=False); H=h.set_index("hip").loc[hs]
G=R[R.hip.isin(hs)].groupby("hip"); Ot=O.set_index("iorb")
r=float(sys.argv[1]) if len(sys.argv)>1 else 0.25
out=[]
for hp,(ra,de) in H[["ra","dec"]].iterrows():
    a=G.get_group(hp); ag=a.groupby("iorb").agg(epoch=("epoch","first"),cpsi=("cpsi","mean"),spsi=("spsi","mean"),n=("cpsi","size"))
    ea=Ot.loc[ag.index,["earth_x","earth_y","earth_z"]].values
    Wa,Na=ts.weights(ag.cpsi.values,ag.spsi.values,ag.n.values.astype(float),r); Pa=ts.parallax_vectors(ra,de,ea); Ea,ba=ts.design_summary(ag.epoch.values,Wa,Pa)
    p=ts.passes(ra,de,orb,h_deg=0.45)
    Wp,Np=ts.weights(p["cpsi"],p["spsi"],p["w"],r); Pp=ts.parallax_vectors(ra,de,p["earth"]); Ep,bp=ts.design_summary(p["epoch"],Wp,Pp)
    Ca=np.linalg.inv(Na); Cp=np.linalg.inv(Np)
    ang=lambda C: 0.5*np.degrees(np.arctan2(2*C[0,1],C[0,0]-C[1,1]))
    out.append(dict(hip=hp,Ea_aa=Ea[0,0],Ep_aa=Ep[0,0],Ea_dd=Ea[1,1],Ep_dd=Ep[1,1],Ea_ad=Ea[0,1],Ep_ad=Ep[0,1],ba_a=ba[0],bp_a=bp[0],ba_d=ba[1],bp_d=bp[1],
       ra_a=np.sqrt(Ca[0,0]/Ca[1,1]),ra_p=np.sqrt(Cp[0,0]/Cp[1,1]),ang_a=ang(Ca),ang_p=ang(Cp)))
D=pd.DataFrame(out); D.to_csv(f"cmp_r{r}.csv",index=False)
for x in ("E_aa","E_dd","E_ad","b_a","b_d"):
    A=D[x.replace("_","a_",1) if x[0]=="E" else x[0]+"a_"+x[2]]; B=D[x.replace("_","p_",1) if x[0]=="E" else x[0]+"p_"+x[2]]
    print(f"{x}: rms actual {np.std(A):.4f}  rms(pred-actual) {np.std(B-A):.4f}  median|d| {np.median(np.abs(B-A)):.4f} slope {np.polyfit(A,B,1)[0]:.3f}")
print("axis ratio sqrt(Caa/Cdd): rms log diff",np.std(np.log(D.ra_p/D.ra_a)))

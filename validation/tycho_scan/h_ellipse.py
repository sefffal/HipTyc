# validation (ii): shape and orientation of the design covariance N^-1 against the published Tycho-2 ellipse, as published and rotated by 90 deg
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb","epoch","cpsi","spsi"])
T=pd.read_parquet("../../static/tycho2_full.parquet",columns=["hip","e_ra_deg","e_de_deg","corr","posflg","vt_mag"])
T=T[T.hip.notna()]; T["hip"]=T.hip.astype(int); T=T[~T.hip.duplicated(keep=False)]; T=T[T.posflg.fillna(" ").astype(str).str.strip()==""]
hs=np.intersect1d(T.hip.values,R.hip.unique()); rng=np.random.default_rng(4); hs=rng.choice(hs,8000,replace=False)
G=R[R.hip.isin(hs)].groupby("hip").indices; Rv=R.iloc; T=T.set_index("hip").loc[hs]
def shape(C):  # orientation of major axis (deg, from alpha* towards delta) and axis ratio
    th=0.5*np.degrees(np.arctan2(2*C[:,0,1],C[:,0,0]-C[:,1,1])); tr=C[:,0,0]+C[:,1,1]; dt=np.sqrt((C[:,0,0]-C[:,1,1])**2+4*C[:,0,1]**2)
    return th,np.sqrt((tr-dt)/(tr+dt))
ea,ed,rho=T.e_ra_deg.values,T.e_de_deg.values,T["corr"].fillna(0).values
Cpub=np.stack([np.stack([ea**2,rho*ea*ed],-1),np.stack([rho*ea*ed,ed**2],-1)],-2)
Crot=np.stack([np.stack([ed**2,-rho*ea*ed],-1),np.stack([-rho*ea*ed,ea**2],-1)],-2)
for r in (0.0,0.12,0.25,0.5,1.0):
    Cd=[]
    for hp in hs:
        a=R.iloc[G[hp]]; W,N=ts.weights(a.cpsi.values,a.spsi.values,np.ones(len(a)),r); Cd.append(np.linalg.inv(N))
    Cd=np.array(Cd); thd,qd=shape(Cd)
    for lab,C in (("published",Cpub),("rotated 90",Crot)):
        th,q=shape(C); dth=(th-thd+90)%180-90; el=q<0.8      # orientation only meaningful when elongated
        print(f"r={r:4.2f} vs {lab:10s}: median |d orientation| {np.median(np.abs(dth[el])):5.1f} deg (N={el.sum()} elongated; uniform 45)  corr(axis ratio) {np.corrcoef(q,qd)[0,1]:.3f}  median ratio design {np.median(qd):.3f} published {np.median(q):.3f}")

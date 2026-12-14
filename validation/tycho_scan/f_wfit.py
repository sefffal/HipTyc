# fit a time weighting w(t) (piecewise constant, NB bins over the mission) and r to the published Tycho-2 epochs of Hipparcos stars
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
from scipy.optimize import least_squares
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb","epoch","cpsi","spsi"])
T=pd.read_parquet("../../static/tycho2_full.parquet",columns=["id","hip","ep_ra1990","ep_de1990","vt_mag","bt_mag","posflg"])
T=T[T.hip.notna()&np.isfinite(T.ep_ra1990)]; T["hip"]=T.hip.astype(int); T=T[~T.hip.duplicated(keep=False)]
hs=np.intersect1d(T.hip.values,R.hip.unique()); rng=np.random.default_rng(11); rng.shuffle(hs); hs=hs[:40000]
G=R[R.hip.isin(hs)]; T=T.set_index("hip").loc[hs]
NB=int(sys.argv[1]) if len(sys.argv)>1 else 12
edges=np.linspace(-1.41,1.95,NB+1)
pos=pd.Series(np.arange(len(hs)),index=hs); i=pos[G.hip.values].values; b=np.clip(np.digitize(G.epoch.values,edges)-1,0,NB-1)
c,s=G.cpsi.values,G.spsi.values; t=G.epoch.values
UU=np.stack([c*c,c*s,s*s],1); VV=np.stack([s*s,-c*s,c*c],1)
A=np.zeros((len(hs),NB,3)); B=np.zeros_like(A); At=np.zeros_like(A); Bt=np.zeros_like(A)
for X,Y in ((A,UU),(B,VV),(At,UU*t[:,None]),(Bt,VV*t[:,None])): np.add.at(X,(i,b),Y)
y=np.c_[T.ep_ra1990.values+1990-ts.HIP_EPOCH,T.ep_de1990.values+1990-ts.HIP_EPOCH]
def model(p,sel):
    w=np.exp(np.r_[0,p[:NB-1]]); r=np.exp(p[NB-1])
    N=np.einsum("b,nbk->nk",w,A[sel]+r*B[sel]); M=np.einsum("b,nbk->nk",w,At[sel]+r*Bt[sel])
    det=N[:,0]*N[:,2]-N[:,1]**2
    Eaa=(N[:,2]*M[:,0]-N[:,1]*M[:,1])/det; Edd=(-N[:,1]*M[:,1]+N[:,0]*M[:,2])/det
    return np.c_[Eaa,Edd]
tr=np.arange(len(hs))<len(hs)//2; te=~tr
f=lambda p: (model(p,tr)-y[tr]).ravel()
p0=np.r_[np.zeros(NB-1),np.log(0.25)]
sol=least_squares(f,p0,loss="soft_l1",f_scale=0.05)
w=np.exp(np.r_[0,sol.x[:NB-1]]); r=np.exp(sol.x[NB-1])
print("bins (yr from 1991.25):",np.round(edges,2)); print("w(t) relative:",np.round(w/w.max(),3)); print("r =",round(r,3))
for lab,sel in (("train",tr),("test",te)):
    d=model(sol.x,sel)-y[sel]; print(lab,"median",np.round(np.median(d,0),4),"rms",np.round(np.std(d,0),4),"MAD",np.round(1.4826*np.median(np.abs(d-np.median(d,0)),0),4))
d0=model(np.r_[np.zeros(NB-1),np.log(0.25)],te)-y[te]; print("flat w, r=.25 test: median",np.round(np.median(d0,0),4),"MAD",np.round(1.4826*np.median(np.abs(d0-np.median(d0,0)),0),4))
d=model(sol.x,te)-y[te]; vt=T.vt_mag.values[te]
for lo,hi in ((0,7),(7,8),(8,9),(9,10),(10,11),(11,14)):
    k=(vt>=lo)&(vt<hi); print(f"VT {lo}-{hi}: N {k.sum()} median {np.round(np.median(d[k],0),4)} MAD {np.round(1.4826*np.median(np.abs(d[k]-np.median(d[k],0)),0),4)}")
np.save(f"wfit_NB{NB}.npy",np.r_[edges,w,r])

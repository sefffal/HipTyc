# per-orbit Tycho transit weights w_j and r fitted to the published Tycho-2 epochs of Hipparcos stars (own scan records)
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, csr_matrix, vstack, identity
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb","epoch","cpsi","spsi"])
T=pd.read_parquet("../../static/tycho2_full.parquet",columns=["id","hip","ep_ra1990","ep_de1990","vt_mag","posflg"])
T=T[T.hip.notna()&np.isfinite(T.ep_ra1990)]; T["hip"]=T.hip.astype(int); T=T[~T.hip.duplicated(keep=False)]
T=T[T.posflg.fillna(" ").astype(str).str.strip()==""]
vsel=sys.argv[1] if len(sys.argv)>1 else "all"
if vsel=="bright": T=T[T.vt_mag<8.5]
if vsel=="faint": T=T[T.vt_mag>=9.5]
hs=np.intersect1d(T.hip.values,R.hip.unique()); rng=np.random.default_rng(11); rng.shuffle(hs); hs=hs[:min(len(hs),60000)]
G=R[R.hip.isin(hs)]; T=T.set_index("hip").loc[hs]
O=pd.read_parquet("orbits_rate.parquet"); opos=pd.Series(np.arange(len(O)),index=O.iorb.values); NO=len(O)
spos=pd.Series(np.arange(len(hs)),index=hs)
c,s,t=G.cpsi.values,G.spsi.values,G.epoch.values
key=spos[G.hip.values].values*NO+opos[G.iorb.values].values
uk,inv=np.unique(key,return_inverse=True); n_=uk//NO; j_=uk%NO
UU=np.stack([c*c,c*s,s*s],1); VV=np.stack([s*s,-c*s,c*c],1)
agg=lambda X: np.stack([np.bincount(inv,X[:,q],minlength=len(uk)) for q in range(3)],1)
A=agg(UU); B=agg(VV); tj=O.epoch.values[j_]; At=A*tj[:,None]; Bt=B*tj[:,None]
y=np.c_[T.ep_ra1990.values+1990-ts.HIP_EPOCH,T.ep_de1990.values+1990-ts.HIP_EPOCH]
tr=np.arange(len(hs))<int(0.7*len(hs)); te=~tr
LAM=float(sys.argv[2]) if len(sys.argv)>2 else 0.3
def pred(p,stars_mask):
    w=np.exp(p[:NO]); r=np.exp(p[NO]); ww=w[j_]
    sel=stars_mask[n_]; nn=n_[sel]
    N=np.stack([np.bincount(nn,(ww[sel,None]*(A[sel]+r*B[sel]))[:,q],minlength=len(hs)) for q in range(3)],1)
    M=np.stack([np.bincount(nn,(ww[sel,None]*(At[sel]+r*Bt[sel]))[:,q],minlength=len(hs)) for q in range(3)],1)
    N=N[stars_mask]; M=M[stars_mask]; det=N[:,0]*N[:,2]-N[:,1]**2
    return np.c_[(N[:,2]*M[:,0]-N[:,1]*M[:,1])/det,(-N[:,1]*M[:,1]+N[:,0]*M[:,2])/det]
def resid(p):
    d=(pred(p,tr)-y[tr]).ravel()
    return np.r_[d,LAM*p[:NO]*0.05]          # weak ridge on log w (prior sd ~ 0.05/LAM ... in residual units of yr)
# sparsity
ntr=tr.sum(); trpos=np.cumsum(tr)-1
rows=[];cols=[]
sel=tr[n_]
for q in (0,1): rows.append(2*trpos[n_[sel]]+q); cols.append(j_[sel])
rows=np.concatenate(rows); cols=np.concatenate(cols)
p0=np.r_[np.zeros(NO),np.log(0.25)]
from scipy.sparse import coo_matrix
def m2(v): return np.stack([np.stack([v[:,0],v[:,1]],-1),np.stack([v[:,1],v[:,2]],-1)],-2)
def jac(p):
    w=np.exp(p[:NO]); r=np.exp(p[NO]); ww=w[j_]; sel=tr[n_]; nn=n_[sel]; jj=j_[sel]
    Nj=m2(A[sel]+r*B[sel]); Bj=m2(B[sel])
    N=np.zeros((len(hs),2,2)); M=np.zeros((len(hs),2,2))
    np.add.at(N,nn,ww[sel,None,None]*Nj); np.add.at(M,nn,ww[sel,None,None]*Nj*tj[sel,None,None])
    Ni=np.linalg.inv(N[tr]); E=np.einsum("nij,njk->nik",Ni,M[tr])       # per train star
    ti=trpos[nn]; Eij=E[ti]; Nii=Ni[ti]
    D=ww[sel,None,None]*np.einsum("nij,njk->nik",Nii,np.einsum("nij,njk->nik",Nj,tj[sel,None,None]*np.eye(2)-Eij))
    rows=np.r_[2*ti,2*ti+1]; cols=np.r_[jj,jj]; vals=np.r_[D[:,0,0],D[:,1,1]]
    # d/dlog r: r N^-1 sum_j w_j B_j (t_j - E)
    DR=np.zeros((len(hs),2,2)); np.add.at(DR,nn,ww[sel,None,None]*np.einsum("nij,njk->nik",Bj,tj[sel,None,None]*np.eye(2)-Eij))
    DR=r*np.einsum("nij,njk->nik",Ni,DR[tr])
    rows=np.r_[rows,2*np.arange(ntr),2*np.arange(ntr)+1,2*ntr+np.arange(NO)]; cols=np.r_[cols,np.full(ntr,NO),np.full(ntr,NO),np.arange(NO)]
    vals=np.r_[vals,DR[:,0,0],DR[:,1,1],np.full(NO,LAM*0.05)]
    return coo_matrix((vals,(rows,cols)),shape=(2*ntr+NO,NO+1)).tocsr()
sol=least_squares(resid,p0,jac=jac,loss="soft_l1",f_scale=0.05,max_nfev=60,verbose=1,x_scale=1.0)
w=np.exp(sol.x[:NO]); r=np.exp(sol.x[NO]); print("r =",r)
for lab,m in (("train",tr),("test",te)):
    d=pred(sol.x,m)-y[m]; print(lab,"median",np.round(np.median(d,0),4),"rms",np.round(np.std(d,0),4),"MAD",np.round(1.4826*np.median(np.abs(d-np.median(d,0)),0),4))
O["w_tycho_"+vsel]=w/np.median(w); O.to_parquet(f"orbits_w_{vsel}.parquet")
ep=O.epoch.values; 
for lo in np.arange(-1.4,1.95,0.25): k=(ep>=lo)&(ep<lo+0.25); print(f"{lo+1991.25:.2f}: median w {np.median(w[k]/np.median(w)):.3f}  (n orbits {k.sum()})")

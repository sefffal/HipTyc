# which estimator? position-only (b2 = sum W_k P_k) vs position + proper motion evaluated at the published epochs (b4(t_pub))
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts, pyarrow.parquet as pq
O=pd.read_parquet("orbits_w_all.parquet"); orb={c:O[c].values for c in O.columns}; orb["h_deg"]=0.45; r=0.2
cols=["tyc","hip","ra_obs","dec_obs","d_ra","d_dec","frame_dra","frame_ddec","sigma_ra","sigma_dec","plx_gaia","pos_flag","persp_dra","persp_ddec","epoch_ra","epoch_dec","plx_leak_ra_geometric","plx_leak_dec_geometric","leak_source"]
T=pq.read_table("../../catalogues/dr4/v0.3.1/tycho2.parquet",columns=cols).to_pandas()
T=T[T.hip.isna()&(T.plx_gaia>8)&(T.pos_flag.str.strip()=="")&np.isfinite(T.d_ra)].reset_index(drop=True)
b2=np.zeros((len(T),2)); b4=np.zeros((len(T),2)); b4m=np.zeros((len(T),2))
for i in range(len(T)):
    p=ts.passes(T.ra_obs.values[i],T.dec_obs.values[i],orb); u=np.stack([p["cpsi"],p["spsi"]],-1); v=np.stack([-p["spsi"],p["cpsi"]],-1)
    M=p["w"][:,None,None]*(u[:,:,None]*u[:,None,:]+r*v[:,:,None]*v[:,None,:]); P=ts.parallax_vectors(T.ra_obs.values[i],T.dec_obs.values[i],p["earth"]); t=p["epoch"]
    J=np.zeros((len(t),2,5)); J[:,0,0]=J[:,1,1]=1; J[:,:,2]=P; J[:,0,3]=J[:,1,4]=t
    N=np.einsum("kai,kab,kbj->ij",J,M,J); C=np.linalg.inv(N)
    b2[i]=np.linalg.solve(N[:2,:2],N[:2,2])
    tp=np.array([T.epoch_ra.values[i],T.epoch_dec.values[i]])-ts.HIP_EPOCH
    b4[i]=-(C[[0,1],2]+tp*C[[3,4],2])/C[2,2]
    tm=-np.array([C[0,3]/C[3,3],C[1,4]/C[4,4]])        # the 4-parameter fit's own mean epochs (min variance)
    b4m[i]=-(C[[0,1],2]+tm*C[[3,4],2])/C[2,2]
y=np.c_[T.d_ra-T.frame_dra+T.persp_dra,T.d_dec-T.frame_ddec+T.persp_ddec]; s=np.c_[T.sigma_ra,T.sigma_dec]; pp=T.plx_gaia.values
def fit(Xs,lab):
    X=np.stack([(pp[:,None]*x).ravel() for x in Xs],1); yy=y.ravel(); w=1/s.ravel()**2; ok=np.all(np.isfinite(X),1)&(np.abs(yy)*np.sqrt(w)<5)
    H=X[ok].T@(X[ok]*w[ok,None]); be=np.linalg.solve(H,X[ok].T@(yy[ok]*w[ok])); er=np.sqrt(np.diag(np.linalg.inv(H)))
    chi=np.sum(w[ok]*(yy[ok]-X[ok]@be)**2)-np.sum(w[ok]*yy[ok]**2)
    print(f"{lab}: coefficients {np.round(be,3)} +- {np.round(er,3)}, dchi2 {chi:.0f}")
print(len(T),"Tycho-only plx>8")
fit([b2],"b2 (position only)"); fit([b4],"b4 at published epochs"); fit([b4m],"b4 at the fit's own mean epoch"); fit([b2,b4],"b2 + b4(t_pub) jointly")
bT=np.c_[T.plx_leak_ra_geometric,T.plx_leak_dec_geometric]; fit([bT],"Tycho-1/neighbours b2"); fit([b2,bT],"design b2 + Tycho-1 b2 jointly")
own=(T.leak_source=="tycho1").values
print("corr design b2 vs Tycho-1 own b2:",np.corrcoef(b2[own,0],bT[own,0])[0,1],np.corrcoef(b2[own,1],bT[own,1])[0,1])

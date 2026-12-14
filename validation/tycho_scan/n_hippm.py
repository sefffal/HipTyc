# Hipparcos entries in Tycho-2: which a-priori motion and parallax did the reduction remove? residual (Tycho - Gaia at t_pub)
# regressed on (E - t_pub)(mu_G - mu_ap) for mu_ap = Hipparcos-1997 or Tycho-2 proper motion, and on (plx_G - plx_sub) b
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts, pyarrow.parquet as pq
r=0.2
cols=["tyc","hip","ra_obs","dec_obs","d_ra","d_dec","frame_dra","frame_ddec","sigma_ra","sigma_dec","plx_gaia","pos_flag","persp_dra","persp_ddec","epoch_ra","epoch_dec","pm_g_ra","pm_g_dec","recommended_for_hip"]
T=pq.read_table("../../catalogues/dr4/v0.3.1/tycho2.parquet",columns=cols).to_pandas()
T=T[T.hip.notna()&T.recommended_for_hip&(T.pos_flag.str.strip()=="")&np.isfinite(T.d_ra)].reset_index(drop=True); T["hip"]=T.hip.astype(int)
h1=pd.read_csv("../../static/hip1.csv"); print(h1.columns.tolist()[:20])
h1=h1.set_index("hip"); t2=pd.read_parquet("../../static/tycho2_full.parquet",columns=["id","pm_ra","pm_de"]).set_index("id")
T["pmH_ra"]=h1.pmra.reindex(T.hip.values).values; T["pmH_de"]=h1.pmde.reindex(T.hip.values).values; T["plxH1"]=h1.plx.reindex(T.hip.values).values
T["pmT_ra"]=t2.pm_ra.reindex(T.tyc.values).values; T["pmT_de"]=t2.pm_de.reindex(T.tyc.values).values
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb","epoch","cpsi","spsi"]); R=R[R.hip.isin(T.hip)]
O=pd.read_parquet("orbits_w_all.parquet").set_index("iorb"); g=R.groupby("hip").indices
T=T[T.hip.isin(g.keys())].reset_index(drop=True)
E=np.zeros((len(T),2,2)); b=np.zeros((len(T),2))
for i,hp in enumerate(T.hip.values):
    a=R.iloc[g[hp]]; W,N=ts.weights(a.cpsi.values,a.spsi.values,np.ones(len(a)),r)
    E[i]=np.einsum("kij,k->ij",W,a.epoch.values+ts.HIP_EPOCH); P=ts.parallax_vectors(T.ra_obs.values[i],T.dec_obs.values[i],O.loc[a.iorb.values,["earth_x","earth_y","earth_z"]].values); b[i]=np.einsum("kij,kj->i",W,P)
tp=np.c_[T.epoch_ra,T.epoch_dec]; D=E-np.einsum("ni,ij->nij",tp,np.eye(2)); muG=np.c_[T.pm_g_ra,T.pm_g_dec]
y=np.c_[T.d_ra-T.frame_dra+T.persp_dra,T.d_dec-T.frame_ddec+T.persp_ddec]; s=np.c_[T.sigma_ra,T.sigma_dec]
print(len(T),"recommended Tycho-2 rows of Hipparcos stars; median E-t_pub",np.round(np.median(D[:,[0,1],[0,1]],0),3))
def fit(Xs,lab,clip=8):
    X=np.stack([x.ravel() for x in Xs],1); yy=y.ravel(); w=1/s.ravel()**2; ok=np.all(np.isfinite(X),1)&np.isfinite(yy)&(np.abs(yy)*np.sqrt(w)<clip)
    H=X[ok].T@(X[ok]*w[ok,None]); be=np.linalg.solve(H,X[ok].T@(yy[ok]*w[ok])); er=np.sqrt(np.diag(np.linalg.inv(H))); chi=np.sum(w[ok]*(yy[ok]-X[ok]@be)**2)-np.sum(w[ok]*yy[ok]**2)
    print(f"  {lab}: coef {np.round(be,3)} +- {np.round(er,3)}  dchi2 {chi:.0f}  rms regressor {np.round(np.sqrt(np.mean(X[ok]**2,0)),2)} mas  (N={ok.sum()})")
lev=lambda mu: np.einsum("nij,nj->ni",D,muG-mu)
fit([np.einsum("nij,nj->ni",D,muG)],"(E - t_pub) mu_G  [1 = no motion removed]")
fit([lev(np.c_[T.pmH_ra,T.pmH_de])],"(E - t_pub)(mu_G - mu_Hip1997)")
fit([lev(np.c_[T.pmT_ra,T.pmT_de])],"(E - t_pub)(mu_G - mu_Tycho2)")
fit([lev(np.c_[T.pmH_ra,T.pmH_de]),lev(np.c_[T.pmT_ra,T.pmT_de])],"both jointly")
fit([(T.plx_gaia.values-T.plxH1.values)[:,None]*b],"(plx_G - plx_Hip1997) b  [1 = Hip-1997 parallax removed]")
fit([T.plx_gaia.values[:,None]*b],"plx_G b  [1 = no parallax removed]")

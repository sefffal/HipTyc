# what epoch is the Tycho-2 observed position at? high proper-motion stars: residual (Tycho - Gaia at the published epochs)
# against (E_design - t_pub) mu: slope 1 = the position is the design average with no a-priori motion removed
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts, pyarrow.parquet as pq
O=pd.read_parquet("orbits_w_all.parquet"); orb={c:O[c].values for c in O.columns}; orb["h_deg"]=0.45
cols=["tyc","hip","ra_obs","dec_obs","d_ra","d_dec","frame_dra","frame_ddec","sigma_ra","sigma_dec","plx_gaia","plx_leak_ra","plx_leak_dec","pos_flag","persp_dra","persp_ddec","epoch_ra","epoch_dec","pm_g_ra","pm_g_dec"]
T=pq.read_table("../../catalogues/dr4/v0.3.1/tycho2.parquet",columns=cols).to_pandas()
t2=pd.read_parquet("../../static/tycho2_full.parquet",columns=["id","pm_ra","pm_de"]).set_index("id")
T=T[(np.hypot(T.pm_g_ra,T.pm_g_dec)>80)&(T.pos_flag.str.strip()=="")&np.isfinite(T.d_ra)].reset_index(drop=True)
T["pmT_ra"]=t2.pm_ra.reindex(T.tyc.values).values; T["pmT_de"]=t2.pm_de.reindex(T.tyc.values).values
print("stars with |mu|>80 mas/yr:",len(T),"(Hipparcos",T.hip.notna().sum(),")")
Ef=np.zeros((len(T),2,2))
for i in range(len(T)):
    p=ts.passes(T.ra_obs.values[i],T.dec_obs.values[i],orb); W,N=ts.weights(p["cpsi"],p["spsi"],p["w"],0.25); Ef[i]=np.einsum("kij,k->ij",W,p["epoch"]+ts.HIP_EPOCH)
tp=np.c_[T.epoch_ra,T.epoch_dec]; mu=np.c_[T.pm_g_ra,T.pm_g_dec]; muT=np.c_[T.pmT_ra,T.pmT_de]
D=Ef-np.einsum("ni,ij->nij",tp,np.eye(2))          # E - diag(t_pub)
xG=np.einsum("nij,nj->ni",D,mu); xd=np.einsum("nij,nj->ni",D,mu-muT)
lk=np.where(T.hip.isna().values[:,None],T.plx_gaia.fillna(0).values[:,None]*np.c_[T.plx_leak_ra,T.plx_leak_dec],0)
y=np.c_[T.d_ra-T.frame_dra+T.persp_dra,T.d_dec-T.frame_ddec+T.persp_ddec]-lk; s=np.c_[T.sigma_ra,T.sigma_dec]
def fit(x,lab):
    xx=x.ravel(); yy=y.ravel(); w=1/s.ravel()**2; ok=np.isfinite(xx)&np.isfinite(yy)&(np.abs(yy-xx)*np.sqrt(w)<8)
    sl=np.sum(w[ok]*xx[ok]*yy[ok])/np.sum(w[ok]*xx[ok]**2); er=1/np.sqrt(np.sum(w[ok]*xx[ok]**2))
    c0=np.sum(w[ok]*yy[ok]**2); c1=np.sum(w[ok]*(yy[ok]-xx[ok])**2)
    print(f"{lab}: rms x {np.sqrt(np.mean(xx[ok]**2)):.1f} mas, slope {sl:.3f} +- {er:.3f}; chi2 no term {c0:.0f}, with slope-1 term {c1:.0f} (N={ok.sum()})")
for lab,m in (("Tycho-only",T.hip.isna().values),("Hipparcos",T.hip.notna().values)):
    print(lab,m.sum()); y0,s0=y,s
    globals()["y"],globals()["s"]=y0[m],s0[m]; fit(xG[m],"  (E_flat - t_pub) mu_Gaia"); fit(xd[m],"  (E_flat - t_pub)(mu_Gaia - mu_Tycho2)"); globals()["y"],globals()["s"]=y0,s0
print("median E_flat diag - t_pub:",np.median(D[:,0,0]),np.median(D[:,1,1]))

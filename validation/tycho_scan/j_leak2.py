# validation (iv): regression slope of Tycho-only residuals on Gaia parallax x leak, leak from the design vs from Tycho-1
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts, pyarrow.parquet as pq
O=pd.read_parquet("orbits_w_all.parquet")
cols=["tyc","hip","ra_obs","dec_obs","d_ra","d_dec","frame_dra","frame_ddec","sigma_ra","sigma_dec","plx_gaia","leak_source","plx_leak_ra_geometric","plx_leak_dec_geometric","pos_flag","persp_dra","persp_ddec","epoch_ra","epoch_dec"]
T=pq.read_table("../../catalogues/dr4/v0.3.1/tycho2.parquet",columns=cols).to_pandas()
T=T[T.hip.isna()&(T.plx_gaia>10)&(T.pos_flag.str.strip()=="")&np.isfinite(T.d_ra)].reset_index(drop=True)
print("Tycho-only, plx>10, no D/P flag:",len(T),"; own Tycho-1:",(T.leak_source=="tycho1").sum())
pw=np.load("wfit_NB12.npy"); ed_=pw[:13]; w12=pw[13:25]; r12=pw[25]
wb=w12[np.clip(np.digitize(O.epoch.values,ed_)-1,0,11)]
designs={"flat r=0.25":(np.ones(len(O)),0.25),"12-bin w(t) r=0.12":(wb,r12),"fitted w_j r=0.094":(O.w_tycho_all.values,0.094)}
B={k:np.zeros((len(T),2)) for k in designs}; E={k:np.zeros((len(T),2)) for k in designs}
orb={c:O[c].values for c in O.columns}; orb["h_deg"]=0.45
for i in range(len(T)):
    p=ts.passes(T.ra_obs.values[i],T.dec_obs.values[i],orb); j=np.searchsorted(O.iorb.values,p["iorb"])
    P=ts.parallax_vectors(T.ra_obs.values[i],T.dec_obs.values[i],p["earth"])
    for k,(wj,r) in designs.items():
        W,N=ts.weights(p["cpsi"],p["spsi"],p["w"]*wj[j],r); Em,b=ts.design_summary(p["epoch"],W,P); B[k][i]=b; E[k][i]=np.diag(Em)+ts.HIP_EPOCH
y=np.c_[T.d_ra-T.frame_dra+T.persp_dra,T.d_dec-T.frame_ddec+T.persp_ddec]; s=np.c_[T.sigma_ra,T.sigma_dec]; p=T.plx_gaia.values
def slope(b,m):
    x=(p[:,None]*b)[m].ravel(); yy=y[m].ravel(); w=1/s[m].ravel()**2; ok=np.isfinite(x)&(np.abs(yy)*np.sqrt(w)<5)
    sl=np.sum(w[ok]*x[ok]*yy[ok])/np.sum(w[ok]*x[ok]**2); er=1/np.sqrt(np.sum(w[ok]*x[ok]**2)); d=np.sum(w[ok]*(yy[ok]-sl*x[ok])**2)-np.sum(w[ok]*yy[ok]**2); d1=np.sum(w[ok]*(yy[ok]-x[ok])**2)-np.sum(w[ok]*yy[ok]**2)
    return f"slope {sl:.3f} +- {er:.3f}, dchi2 {d:.0f} (at slope 1: {d1:.0f})"
own=(T.leak_source=="tycho1").values; allm=np.ones(len(T),bool)
bT1=np.c_[T.plx_leak_ra_geometric,T.plx_leak_dec_geometric]
for lab,m in (("own Tycho-1 subset",own),("all",allm)):
    print(lab, m.sum()); print("   Tycho-1 / neighbours geometry b2:",slope(bT1,m))
    for k in designs: print(f"   design {k}:",slope(B[k],m))
for k in designs:
    print(k,"design epochs vs published, Tycho-only: median",np.round(np.median(E[k]-np.c_[T.epoch_ra,T.epoch_dec],0),3),"MAD",np.round(1.4826*np.median(np.abs(E[k]-np.c_[T.epoch_ra,T.epoch_dec]-np.median(E[k]-np.c_[T.epoch_ra,T.epoch_dec],0)),0),3))
np.savez("j_leak2.npz",**{k.replace(" ","_"):B[k] for k in B},bT1=bT1,y=y,s=s,p=p,own=own)

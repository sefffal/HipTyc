# validation (i) on Hipparcos stars: own scan records -> design epochs vs Tycho-2 published epoch_ra, epoch_dec
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb","epoch","cpsi","spsi","sres"])
T=pd.read_parquet("../../static/tycho2_full.parquet",columns=["id","hip","ep_ra1990","ep_de1990","vt_mag","e_ra_deg","e_de_deg","corr","posflg"])
T=T[T.hip.notna()&np.isfinite(T.ep_ra1990)]; T["hip"]=T.hip.astype(int); T=T[~T.hip.duplicated(keep=False)]
rng=np.random.default_rng(3); hs=np.intersect1d(T.hip.values,R.hip.unique()); hs=rng.choice(hs,8000,replace=False)
G=R[R.hip.isin(hs)].sort_values(["hip","iorb"]); T=T.set_index("hip").loc[hs]
grp=G.groupby("hip").indices
rs=[0.0,0.1,0.25,0.5,1.0]; res={}
for wmode in ("count","sres","all_records_sres"):
  for r in rs:
    out=[]
    for hp in hs:
        a=G.iloc[grp[hp]]
        if wmode!="all_records_sres": a=a[a.sres>0]
        w=np.ones(len(a)) if wmode=="count" else 1/np.abs(a.sres.values)**2
        W,N=ts.weights(a.cpsi.values,a.spsi.values,w,r); E=np.einsum("kij,k->ij",W,a.epoch.values+ts.HIP_EPOCH)
        C=np.linalg.inv(N); out.append((E[0,0],E[1,1],E[0,1],E[1,0],C[0,0],C[1,1],C[0,1]))
    o=np.array(out); da=o[:,0]-(T.ep_ra1990.values+1990); dd=o[:,1]-(T.ep_de1990.values+1990)
    res[(wmode,r)]=o
    print(f"{wmode:17s} r={r:4.2f}: epoch_ra design-published median {np.median(da):+.4f} rms {np.std(da):.4f} MAD {1.4826*np.median(np.abs(da-np.median(da))):.4f} | epoch_dec median {np.median(dd):+.4f} rms {np.std(dd):.4f} MAD {1.4826*np.median(np.abs(dd-np.median(dd))):.4f}",flush=True)
np.save("e_epochs_hs.npy",hs); pd.to_pickle(res,"e_epochs_res.pkl")

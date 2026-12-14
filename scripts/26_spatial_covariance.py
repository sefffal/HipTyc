"""Covariance of the Hipparcos errors of NEIGHBOURING stars, as a function of separation (a product for anyone comparing
two Hipparcos stars: wide pairs, common-proper-motion tests).  usage: 26_spatial_covariance.py FIT
The per-abscissa floor sA of the calibration is noise shared by stars observed together. For each pair of core stars,
the product of the two residuals divided by sA^2 sqrt(CA_i CA_j) estimates the fraction rho(sep) of the floor that the two
stars have in common. Parallax difference (Hipparcos only, Gaia negligible) and position residual (frame model removed;
includes whatever Gaia contributes) are tabulated separately. Writes data/hip_spatial_covariance.csv."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
import calmodel as cm
fit=sys.argv[1]; F=json.load(open(f"data/unified_{fit}.json")); sA=F["par"]["sA"]
S=cm.load_sample(); d=S["d"]; s=pd.read_parquet(f"data/unified_{fit}_stars.parquet"); assert (s.hip.values==d.hip.values).all()
CA=S["CA"]; core=(s.p_core.values>0.5)&(np.abs(s.z3.values)<4)&(np.hypot(s.z1,s.z2).values<4)
def uv(ra,dec):
    ra=np.radians(ra);dec=np.radians(dec);return np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
X=uv(d.ra_p.values,d.dec_p.values); ix=np.flatnonzero(core); pr=cKDTree(X[ix]).query_pairs(2*np.sin(np.radians(6)/2),output_type="ndarray"); i,j=ix[pr[:,0]],ix[pr[:,1]]
sep=np.degrees(np.arccos(np.clip((X[i]*X[j]).sum(1),-1,1)))
rp=s.res_plx.values; ra_,rd_=s.res_a.values,s.res_d.values; vp=CA[:,2,2]; vpos=0.5*(CA[:,0,0]+CA[:,1,1])
rows=[]; edges=[0,0.1,0.2,0.3,0.45,0.6,0.8,1.0,1.3,1.6,2.0,2.5,3,4,5,6]
for lo,hi in zip(edges[:-1],edges[1:]):
    k=(sep>=lo)&(sep<hi); n=k.sum(); a,b=i[k],j[k]
    qp=rp[a]*rp[b]; qx=0.5*(ra_[a]*ra_[b]+rd_[a]*rd_[b]); fp=qp/(sA**2*np.sqrt(vp[a]*vp[b])); fx=qx/(sA**2*np.sqrt(vpos[a]*vpos[b]))
    rows.append((lo,hi,np.mean(sep[k]),n,np.mean(qp),np.std(qp)/np.sqrt(n),np.mean(fp),np.std(fp)/np.sqrt(n),np.mean(qx),np.std(qx)/np.sqrt(n),np.mean(fx),np.std(fx)/np.sqrt(n)))
T=pd.DataFrame(rows,columns=["sep_lo","sep_hi","sep_mean","pairs","plx_cov_mas2","plx_cov_err","plx_rho_floor","plx_rho_err","pos_cov_mas2","pos_cov_err","pos_rho_floor","pos_rho_err"])
pd.set_option("display.width",220); print(T.round(4).to_string(index=False)); T.to_csv("data/hip_spatial_covariance.csv",index=False)
f=lambda x,a,l:a*np.exp(-x/l)
for nm in ("plx","pos"):
    try:
        p,c=curve_fit(f,T.sep_mean,T[nm+"_rho_floor"],p0=[0.8,0.7],sigma=T[nm+"_rho_err"],absolute_sigma=True)
        chi=np.sum(((T[nm+"_rho_floor"]-f(T.sep_mean,*p))/T[nm+"_rho_err"])**2)
        print(f"{nm}: shared fraction of the floor ~ {p[0]:.2f}(+-{np.sqrt(c[0,0]):.2f}) exp(-sep/{p[1]:.2f}(+-{np.sqrt(c[1,1]):.2f}) deg);  chi2 {chi:.0f} for {len(T)-2} dof")
    except Exception as e: print(nm,"fit failed",e)
print(f"floor per abscissa sA = {sA:.3f} mas; median floor in parallax {sA*np.sqrt(np.median(vp)):.3f} mas, in position {sA*np.sqrt(np.median(vpos)):.3f} mas")

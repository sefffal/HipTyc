"""Diagnostics after a calibration fit: frame rotation and whitened-residual width of the core
as a function of G magnitude, colour, parallax and ecliptic latitude; leverage (leave-one-out) summary."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, sys, json
from calib import rot_design
tag=sys.argv[1]
m=pd.read_parquet(__import__("os").environ.get("RESFILE","data/hip_dr3_residuals.parquet")); s=pd.read_parquet(f"data/fit_{tag}_stars.parquet")
d=m.merge(s,on=["hip","source_id"]); F=json.load(open(f"data/fit_{tag}.json"))
kH,aH,kG=F["kH"],F["aH"],F["kG"]
mad=lambda x: 1.4826*np.median(np.abs(x-np.median(x)))
def wstd(z,w): return np.sqrt(np.sum(w*z*z)/np.sum(w))
d["res_a"]=d.dra-d.mean_a; d["res_d"]=d.ddec-d.mean_d
va=kH**2*d.ch_aa*d.uw**2+aH**2+kG**2*d.cg_aa+(d.grv_a*d.sig_rv)**2; vd=kH**2*d.ch_dd*d.uw**2+aH**2+kG**2*d.cg_dd+(d.grv_d*d.sig_rv)**2
def table(col,bins,lab):
    rows=[]
    for b,q in d.groupby(pd.cut(d[col],bins),observed=True):
        if len(q)<200: continue
        w=q.p_core.values
        M0,M1=rot_design(q.ra_p.values,q.dec_p.values)
        X=np.vstack([M0,M1]); y=np.r_[q.res_a,q.res_d]; W=np.r_[w/va[q.index],w/vd[q.index]]
        Nm=(X.T*W)@X; eps=np.linalg.solve(Nm,(X.T*W)@y); ee=np.sqrt(np.diag(np.linalg.inv(Nm)))
        z=np.r_[q.z1,q.z2]
        rows.append((str(b),len(q),round(q.p_core.mean(),3),round(mad(z),3),round(wstd(z,np.r_[w,w]),3),
            *np.round(eps,3),round(float(np.mean(ee)),3),round(float(np.linalg.norm(eps))/cfg.T*1000,1),
            round(np.sqrt(np.median(kH**2*q.ch_aa*q.uw**2)),2),round(np.sqrt(np.median(kG**2*q.cg_aa)),2)))
    T=pd.DataFrame(rows,columns=[lab,"N","mean_p_core","z_width_mad","z_width_core","eps_x","eps_y","eps_z","eps_err","spin_equiv_uas_yr","sig_hip_mas","sig_gaia_mas"])
    print(T.to_string(index=False)); T.to_csv(f"data/diag_{tag}_{col}.csv",index=False)
print("== by G magnitude (rotation in mas at 1991.25 relative to global fit; spin-equivalent = |eps|/cfg.T yr)"); table("phot_g_mean_mag",[0,4,5,6,7,8,9,10,11,13],"G")
print("== by colour"); table("bp_rp",[-0.5,0.2,0.5,0.8,1.1,1.5,3],"BP-RP")
print("== by DR3 parallax [mas]"); table("parallax",[0,1,2,3,5,10,20,50,1000],"plx")
print("== by |ecliptic latitude|"); d["abs_beta"]=d.ecl_lat.abs(); table("abs_beta",[0,15,30,45,60,90],"|beta|")
print("leverage median/max",d.lev.median(),d.lev.max(),"-> leave-one-out changes a residual by at most",f"{d.lev.max()*100:.3f}%")

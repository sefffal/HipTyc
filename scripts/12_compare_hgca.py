"""Star-by-star comparison of the dry-run calibration (joint fit per G bin, Hip2 only) with HGCA vEDR3."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json, glob, sys
from astropy.table import Table
from calib import rot_design
mad=lambda x:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
m=pd.read_parquet("data/hip_dr3_residuals.parquet")
S=[];
for g in ['0-6','6-7','7-8','8-9','9-10','10-14']:
    F=json.load(open(f"data/fit_L1_plx_uw_kG0_G{g}_joint.json")); s=pd.read_parquet(f"data/fit_L1_plx_uw_kG0_G{g}_joint_stars.parquet")
    s["kH"],s["aH"],s["kG"]=F["kH"],F["aH"],F["kG"]; S.append(s)
d=m.merge(pd.concat(S),on=["hip","source_id"])
if not __import__("os").environ.get("HGCA_FITS"): print("SKIP: HGCA_FITS is not set (HGCA vEDR3 FITS file, Brandt 2021): no comparison with the HGCA"); raise SystemExit(0)
h=Table.read(__import__("os").environ["HGCA_FITS"]).to_pandas().rename(columns=dict(hip_id="hip"))
d=d.merge(h,on="hip"); print("calibration-sample stars in HGCA",len(d))
# ours, expressed as proper-motion difference
d["o_a"]=-d.dra/cfg.T; d["o_d"]=-d.ddec/cfg.T   # sign: (Hip - DR3_backprop)/cfg.T = mu_Gaia - mu_HG
d["os_a"]=np.sqrt(d.kH**2*d.ch_aa*d.uw**2+d.aH**2+d.kG**2*d.cg_aa+(d.grv_a*d.sig_rv)**2)/cfg.T
d["os_d"]=np.sqrt(d.kH**2*d.ch_dd*d.uw**2+d.aH**2+d.kG**2*d.cg_dd+(d.grv_d*d.sig_rv)**2)/cfg.T
d["h_a"]=d.pmra_hg-d.pmra_gaia; d["h_d"]=d.pmdec_hg-d.pmdec_gaia
d["hs_a"]=np.hypot(d.pmra_hg_error,d.pmra_gaia_error); d["hs_d"]=np.hypot(d.pmdec_hg_error,d.pmdec_gaia_error)
d["chi2_o"]=d.z1**2+d.z2**2
# HGCA 2-d chi2 of HG - Gaia
ca=d.pmra_hg_error**2+d.pmra_gaia_error**2; cd=d.pmdec_hg_error**2+d.pmdec_gaia_error**2
cx=d.pmra_pmdec_hg*d.pmra_hg_error*d.pmdec_hg_error+d.pmra_pmdec_gaia*d.pmra_gaia_error*d.pmdec_gaia_error
det=ca*cd-cx**2; d["chi2_h"]=(cd*d.h_a**2-2*cx*d.h_a*d.h_d+ca*d.h_d**2)/det
print("HGCA catalogue chisq vs HG-Gaia chi2 recomputed: median ratio",np.nanmedian(d.chisq/d.chi2_h).round(3))
rows=[]
for b,q in d.groupby(pd.cut(d.phot_g_mean_mag,[0,6,7,8,9,10,14]),observed=True):
    far=q[q.parallax<2.5]
    rows.append((str(b),len(q),round(mad(np.r_[q.o_a-q.h_a,q.o_d-q.h_d])*1000,1),round(np.median(q.os_a/q.hs_a),3),
      round(np.median(q.os_a)*1000,1),round(np.median(q.hs_a)*1000,1),
      round(mad(np.r_[q.h_a/q.hs_a,q.h_d/q.hs_d]),3),round(mad(np.r_[q.z1,q.z2]),3),
      round(mad(np.r_[far.h_a/far.hs_a,far.h_d/far.hs_d]),3) if len(far)>200 else np.nan,round(mad(np.r_[far.z1,far.z2]),3) if len(far)>200 else np.nan,len(far),
      round(100*np.mean(q.chi2_h>11.8),1),round(100*np.mean(q.chi2_o>11.8),1),round(100*np.mean((q.chi2_h>11.8)&(q.chi2_o>11.8)),1)))
T=pd.DataFrame(rows,columns=["G","N","scatter_between_uas_yr","err_ratio_ours/hgca","our_err_uas_yr","hgca_err_uas_yr","zwidth_hgca","zwidth_ours","zwidth_hgca_far","zwidth_ours_far","N_far","pct_3sig_hgca","pct_3sig_ours","pct_both"])
print(T.to_string(index=False)); T.to_csv("data/compare_hgca.csv",index=False)
print("== frame rotation left in the HGCA (HG - Gaia) differences, as mas over 24.75 yr, core-weighted; compare with ours before any correction")
def rot(q,ya,yd,sa,sd):
    M0,M1=rot_design(q.ra_p.values,q.dec_p.values); X=np.vstack([M0,M1]); y=np.r_[ya,yd]; W=np.r_[q.p_core/sa**2,q.p_core/sd**2]
    Nm=(X.T*W)@X; return np.linalg.solve(Nm,(X.T*W)@y),np.sqrt(np.diag(np.linalg.inv(Nm))).mean()
rows=[]
for col,bins in (("phot_g_mean_mag",[0,5,6,7,8,9,10,11,13]),("bp_rp",[-0.5,0.2,0.5,0.8,1.1,1.5,3])):
    for b,q in d.groupby(pd.cut(d[col],bins),observed=True):
        if len(q)<300: continue
        eh,se=rot(q,q.h_a*cfg.T,q.h_d*cfg.T,q.hs_a*cfg.T,q.hs_d*cfg.T); eo,so=rot(q,-q.dra,-q.ddec,q.os_a*cfg.T,q.os_d*cfg.T)
        rows.append((col,str(b),len(q),*np.round(eh,2),round(se,2),*np.round(eo,2),round(so,2)))
Rr=pd.DataFrame(rows,columns=["by","bin","N","hgca_x","hgca_y","hgca_z","hgca_err","ours_x","ours_y","ours_z","ours_err"]); print(Rr.to_string(index=False)); Rr.to_csv("data/compare_hgca_rotation.csv",index=False)
print("rank correlation of chi2 (ours vs HGCA):",d[["chi2_o","chi2_h"]].corr(method="spearman").iloc[0,1].round(3))

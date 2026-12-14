"""The catalogue of this release against HGCA vEDR3 (Brandt 2021): size of the uncertainties and their calibration.
usage: 28_compare_hgca_unified.py [VERSION]        (DR3 only: HGCA vEDR3 is built on EDR3 astrometry)
Both are reduced to the same quantity, the difference between the long-baseline (Hipparcos-Gaia) motion and Gaia's own
proper motion: ours is the calibrated position difference divided by the baseline. Calibration is judged on stars that
are quiet by criteria neither catalogue used for its errors: marker significance < 1, constant Gaia RV (p > 1e-3), and
parallax < 2.5 mas (a companion's signal scales with parallax). For such stars the 2-D chi2 should follow chi2 with
2 degrees of freedom: median 1.386, 90% 4.61, 99% 9.21, and 0.27% beyond 11.83.
Writes data/compare_hgca_unified.csv, data/compare_hgca_unified_quiet.csv, data/compare_hgca_unified_core.csv."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json
from astropy.table import Table
ver=sys.argv[1] if len(sys.argv)>1 else "v0"; T=cfg.T
H=pd.read_parquet(os.path.join(cfg.catalogue_dir(ver),"hipparcos.parquet")); M=json.load(open(os.path.join(cfg.catalogue_dir(ver),"model.json"))); kG=M["scale_parameters"]["kG"]
m=pd.read_parquet("data/hip_dr3_residuals.parquet",columns=["hip","phot_g_mean_mag","parallax"]); mk=pd.read_parquet("data/accel_markers.parquet")[["hip","rv_chisq_pvalue"]]
if not __import__("os").environ.get("HGCA_FITS"): print("SKIP: HGCA_FITS is not set (HGCA vEDR3 FITS file, Brandt 2021): no comparison with the HGCA"); raise SystemExit(0)
h=Table.read(os.environ["HGCA_FITS"]).to_pandas().rename(columns=dict(hip_id="hip"))
d=H[H.source_id.notna()].merge(m,on="hip").merge(mk,on="hip",how="left").merge(h,on="hip"); print("stars in both:",len(d),"; of which calibration sample:",d.in_calibration.sum())
mad=lambda x:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
# ours as a proper motion [mas/yr]; error parts (alpha* and delta averaged in quadrature)
rv2a=(d.rv_sigma_used*d.rv_sens_ra)**2; rv2d=(d.rv_sigma_used*d.rv_sens_dec)**2
d["o_tot"]=np.sqrt(0.5*(d.tot_c_aa+rv2a+d.tot_c_dd+rv2d))/T; d["o_hip"]=np.sqrt(0.5*(d.hip_c_aa+d.hip_c_dd))/T; d["o_gaia"]=kG*np.sqrt(0.5*(d.gaia_c_aa+d.gaia_c_dd))/T
d["oz_a"]=(d.d_ra+d.persp_dra-d.frame_dra)/np.sqrt(d.tot_c_aa+rv2a); d["oz_d"]=(d.d_dec+d.persp_ddec-d.frame_ddec)/np.sqrt(d.tot_c_dd+rv2d); d["chi2_o"]=d.chi2_pos
# HGCA: mu_HG - mu_Gaia and its covariance
d["h_a"]=d.pmra_hg-d.pmra_gaia; d["h_d"]=d.pmdec_hg-d.pmdec_gaia
ca=d.pmra_hg_error**2+d.pmra_gaia_error**2; cd=d.pmdec_hg_error**2+d.pmdec_gaia_error**2; cx=d.pmra_pmdec_hg*d.pmra_hg_error*d.pmdec_hg_error+d.pmra_pmdec_gaia*d.pmra_gaia_error*d.pmdec_gaia_error
d["chi2_h"]=(cd*d.h_a**2-2*cx*d.h_a*d.h_d+ca*d.h_d**2)/(ca*cd-cx**2); d["hz_a"]=d.h_a/np.sqrt(ca); d["hz_d"]=d.h_d/np.sqrt(cd)
d["h_tot"]=np.sqrt(0.5*(ca+cd)); d["h_hip"]=np.sqrt(0.5*(d.pmra_hg_error**2+d.pmdec_hg_error**2)); d["h_gaia"]=np.sqrt(0.5*(d.pmra_gaia_error**2+d.pmdec_gaia_error**2))
bins=[0,5,6,7,8,9,10,14]; pd.set_option("display.width",250); rows=[]
for b,q in d.groupby(pd.cut(d.phot_g_mean_mag,bins),observed=True):
    rows.append((str(b),len(q),*[round(1e3*np.median(q[c]),1) for c in ("o_tot","h_tot","o_hip","h_hip","o_gaia","h_gaia")],round(np.median(q.o_tot/q.h_tot),2),round(np.median(q.o_hip/q.h_hip),2),round(np.median(q.o_gaia/q.h_gaia),2),round(100*np.mean(q.chi2_o>11.83),1),round(100*np.mean(q.chi2_h>11.83),1),round(100*np.mean((q.chi2_o>11.83)&(q.chi2_h>11.83)),1)))
A=pd.DataFrame(rows,columns=["G","N","total ours","total HGCA","Hipparcos part ours","HGCA (mu_HG error)","Gaia part ours","HGCA (Gaia PM error)","ratio total","ratio Hipparcos","ratio Gaia","% > 3 sigma ours","% > 3 sigma HGCA","% both"])
print("== median 1-sigma errors [uas/yr] of (long-baseline motion - Gaia proper motion), all stars in common"); print(A.to_string(index=False)); A.to_csv("data/compare_hgca_unified.csv",index=False)
q0=d[d.in_calibration&(d.marker_z<1)&(d.rv_chisq_pvalue>1e-3)&(d.parallax<2.5)]; print("\n== calibration on quiet, distant stars:",len(q0)); rows=[]
for b,q in list(q0.groupby(pd.cut(q0.phot_g_mean_mag,bins),observed=True))+[("all",q0)]:
    if len(q)<150: continue
    r=[str(b),len(q)]
    for z_a,z_d,c2 in (("oz_a","oz_d","chi2_o"),("hz_a","hz_d","chi2_h")):
        r+=[round(mad(np.r_[q[z_a],q[z_d]]),3),round(np.median(q[c2])/1.386,3),round(np.percentile(q[c2],90)/4.605,3),round(np.percentile(q[c2],99)/9.21,3),round(100*np.mean(q[c2]>11.83),2)]
    rows.append(r)
B=pd.DataFrame(rows,columns=["G","N","width ours","median chi2 / expected","90% / expected","99% / expected","% > 3 sigma (0.27 expected)","width HGCA","median chi2 / expected ","90% / expected ","99% / expected ","% > 3 sigma (0.27 expected) "]); print(B.to_string(index=False)); B.to_csv("data/compare_hgca_unified_quiet.csv",index=False)
# the calibration's own core, expressed in each catalogue's error units (weights: this calibration's core probability;
# by construction ~1 for ours, so the HGCA column says by how much HGCA's errors would have to grow to match that core)
c=d[d.in_calibration]; w=c.p_core.values; rows=[]
for lo,hi in list(zip(bins[:-1],bins[1:]))+[(0,14)]:
    k=((c.phot_g_mean_mag>=lo)&(c.phot_g_mean_mag<hi)).values; f=lambda a,b:np.sqrt(np.sum(w[k]*(c[a].values[k]**2+c[b].values[k]**2))/(2*w[k].sum()))
    rows.append((f"{lo}-{hi}" if hi-lo<14 else "all",int(k.sum()),round(f("oz_a","oz_d"),3),round(f("hz_a","hz_d"),3)))
Cc=pd.DataFrame(rows,columns=["G","N","width ours","width in HGCA errors"]); print("\n== core-weighted width"); print(Cc.to_string(index=False)); Cc.to_csv("data/compare_hgca_unified_core.csv",index=False)
print("\nrank correlation of the two chi2, all stars:",round(d[["chi2_o","chi2_h"]].corr(method="spearman").iloc[0,1],3))

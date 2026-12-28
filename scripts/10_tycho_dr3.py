"""Tycho-2 observed positions (epoch ~1991.5, position only) against back-propagated Gaia (zero radial velocity).
Writes data/tycho_all_residuals.parquet (every entry with a five/six-parameter counterpart) and data/tycho_dr3_residuals.parquet
(the subset with a single Gaia source within 3 arcsec), with z = residual / error using the published ellipse rotated by 90 deg.
Reports the error calibration by VT magnitude, the proper-motion-equivalent sensitivity of the ~24.4 yr
baseline, the excess of outliers, and the neglected-parallax test on Tycho-only stars with leak vectors
borrowed from the nearest Hipparcos star's scan geometry."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, glob, sys
from scipy.spatial import cKDTree
from calib import *
mad=lambda x: 1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
t=pd.read_parquet("data/tycho_gaia.parquet")
print("rows",len(t),"unique tycho",t.id.nunique())
t=t[np.isfinite(t.ra_deg)&np.isfinite(t.ep_ra1990)&(t.astrometric_params_solved>3)].reset_index(drop=True)
t["posflg"]=t.posflg.fillna(" ").astype(str).str.strip().replace("", " ")
ea=t.ep_ra1990.values+1990; ed=t.ep_de1990.values+1990; em=(ea+ed)/2
# Gaia is propagated with ZERO radial velocity (the catalogue convention, as for Hipparcos): the perspective term for the
# Gaia radial velocity is kept separately (persp_*), with the sensitivity to v_r (rv_sens_*, mas per km/s)
rv=t.radial_velocity.values; x=[t.ra.values,t.dec.values,t.parallax.values,t.pmra.values,t.pmdec.values]
def resid(v):
    ra0,dec0,_,pma,pmd=propagate(*x,v,em-cfg.REF_EPOCH); o=offset_mas(t.ra_deg.values,t.de_deg.values,ra0,dec0); return o[0]-pma*(ea-em),o[1]-pmd*(ed-em)
t["dra"],t["ddec"]=resid(np.zeros(len(t))); r1=resid(np.nan_to_num(rv)); r10=resid(np.full(len(t),10.0))
t["persp_dra"]=r1[0]-t.dra; t["persp_ddec"]=r1[1]-t.ddec      # residual with the Gaia radial velocity minus residual without: ADD to dra, ddec (0 where none)
t["rv_sens_ra"]=(r10[0]-t.dra)/10; t["rv_sens_dec"]=(r10[1]-t.ddec)/10
dt=cfg.REF_EPOCH-em
ga=np.sqrt(t.ra_error**2+(dt*t.pmra_error)**2-2*dt*t.ra_pmra_corr*t.ra_error*t.pmra_error)*1.0
gd=np.sqrt(t.dec_error**2+(dt*t.pmdec_error)**2-2*dt*t.dec_pmdec_corr*t.dec_error*t.pmdec_error)
# the published error ellipse of the observed position behaves as if rotated by 90 degrees (TGCA v5.2; confirmed by
# 33_tycho_ellipse_test.py on Tycho-2 - Hipparcos, no Gaia): RA* and Dec errors swapped, correlation sign changed
t["sig_ra_rot"]=t.e_de_deg; t["sig_dec_rot"]=t.e_ra_deg; t["corr_rot"]=-t["corr"].fillna(0)
t["za"]=t.dra/np.hypot(t.sig_ra_rot,ga); t["zd"]=t.ddec/np.hypot(t.sig_dec_rot,gd); t["dt"]=dt
t["is_hip"]=np.isfinite(pd.to_numeric(t.hip,errors="coerce"))
t.to_parquet("data/tycho_all_residuals.parquet")      # every Tycho-2 entry with a 5/6-parameter counterpart, whatever its neighbours (catalogue)
t=t[t.number_of_neighbours==1].reset_index(drop=True); t.to_parquet("data/tycho_dr3_residuals.parquet")      # one Gaia source within 3 arcsec (tests, calibration)
n=t[(t.posflg==" ")]
print("normal-treatment stars",len(n),"of which Tycho-only",(~n.is_hip).sum())
rows=[]
for hip,lab in ((False,"Tycho-only"),(True,"Hipparcos")):
    for b,q in n[n.is_hip==hip].groupby(pd.cut(n.vt_mag,[0,7,8,9,10,10.5,11,11.5,12,14]),observed=True):
        if len(q)<300: continue
        z=np.r_[q.za,q.zd]; sc=np.hypot(mad(q.dra),mad(q.ddec))/np.sqrt(2)
        rows.append((lab,str(b),len(q),round(np.median(np.hypot(q.e_ra_deg,q.e_de_deg)/np.sqrt(2)),1),round(sc,1),round(sc/q.dt.median(),2),
          round(mad(q.za),2),round(mad(q.zd),2),round(np.median(q.dra),2),round(np.median(q.ddec),2),
          round(100*np.mean(np.hypot(q.za/mad(q.za),q.zd/mad(q.zd))>3.44),2), round(q.e_pm_ra_t2.median(),2)))
T=pd.DataFrame(rows,columns=["sample","VT","N","tycho_err_mas","scatter_mas","pm_equiv_mas_yr","zwidth_ra","zwidth_dec","med_dra","med_ddec","pct_beyond_3sig_2d","tycho2_cat_pm_err"])
print(T.to_string(index=False)); T.to_csv("data/test_tycho_dr3.csv",index=False)
print("(a 2-D Gaussian puts 0.27% beyond the 3-sigma-equivalent radius 3.44)")
# neglected-parallax test on Tycho-only stars
O=pd.read_parquet("data/hip2_operators.parquet").drop(columns=["cov"]); h=pd.read_csv("data/hip2.csv")[["hip","ra","dec","sn"]].merge(O,on="hip"); h=h[(h.isol==5)]
def uv(ra,dec):
    ra=np.radians(ra);dec=np.radians(dec);return np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
tr=cKDTree(uv(h.ra.values,h.dec.values)); dist,ix=tr.query(uv(n.ra_deg.values,n.de_deg.values))
n=n.assign(b2a=h.b2_ra.values[ix],b2d=h.b2_dec.values[ix],b4a=h.b4_ra.values[ix],b4d=h.b4_dec.values[ix],nn_deg=np.degrees(dist))
print("median distance to nearest Hipparcos star [deg]",np.median(n.nn_deg))
for lab,q in (("Tycho-only, plx>10",n[(~n.is_hip)&(n.parallax>10)]),("Tycho-only, plx>20",n[(~n.is_hip)&(n.parallax>20)]),("Hipparcos, plx>20",n[(n.is_hip)&(n.parallax>20)])):
    for nm,ba,bd in (("2-param","b2a","b2d"),("4-param","b4a","b4d")):
        y=np.r_[q.dra,q.ddec]; xx=np.r_[q.parallax*q[ba],q.parallax*q[bd]]; w=1/np.r_[q.e_ra_deg**2,q.e_de_deg**2]
        ok=np.abs(y)*np.sqrt(w)<5
        s=np.sum(w[ok]*xx[ok]*y[ok])/np.sum(w[ok]*xx[ok]**2); e=1/np.sqrt(np.sum(w[ok]*xx[ok]**2))
        print(f"  {lab:20s} {nm} N={ok.sum():6d} slope={s:6.3f} +- {e:.3f}  rms predicted={np.sqrt(np.mean(xx**2)):.2f} mas")

"""Hipparcos-2 proper-motion residuals against the long-baseline (Hipparcos-Gaia) proper motion.
delta = mu_Hip - mu_HG,   mu_HG = mu_Gaia(propagated to the Hipparcos epoch) - r/24.75,
with r = (Hip position - back-propagated DR3) at the star's epoch tstar, where the Hipparcos position and
proper-motion errors are (nearly) uncorrelated. Written with the same column names as hip_dr3_residuals.parquet so
that 07_fit_calibration.py / 09_diagnostics.py run unchanged (RESFILE=...): dra/ddec -> delta [mas/yr],
ch_* -> operator PM covariance, cg_* -> (small) covariance of mu_HG, with position scales fixed at 1.3 (Hip) and 2 (Gaia)."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, sys
from calib import *
m=pd.read_parquet("data/hip_dr3_residuals.parquet"); O=pd.read_parquet("data/hip2_operators.parquet")[["hip","cov"]]
m=m.merge(O,on="hip"); N=len(m)
ts=m.tstar.clip(-1.5,1.5).values
x=[m.ra.values,m.dec.values,m.parallax.values,m.pmra.values,m.pmdec.values]
_,_,_,pa,pd_=propagate(*x,m.radial_velocity.values,-cfg.T+ts)
T=cfg.T-ts
m["pos_dra"],m["pos_ddec"]=m.dra,m.ddec
da=m.pm_ra.values-(pa-m.dra.values/T); dd=m.pm_de.values-(pd_-m.ddec.values/T)
C=np.stack(m["cov"].values).reshape(N,5,5)
vga=(1.3**2*m.ch_aa*m.uw**2+4*m.cg_aa)/T**2+m.pmra_error**2; vgd=(1.3**2*m.ch_dd*m.uw**2+4*m.cg_dd)/T**2+m.pmdec_error**2
vgx=(1.3**2*m.ch_ad*m.uw**2+4*m.cg_ad)/T**2+m.pmra_pmdec_corr*m.pmra_error*m.pmdec_error
m["dra"],m["ddec"]=da,dd
m["ch_aa"],m["ch_ad"],m["ch_dd"]=C[:,3,3],C[:,3,4],C[:,4,4]
m["cg_aa"],m["cg_ad"],m["cg_dd"]=vga,vgx,vgd
m["grv_a"]=0.0; m["grv_d"]=0.0
m.drop(columns=["cov"]).to_parquet("data/hip_pm_residuals.parquet")
print(N, "median |delta|",np.nanmedian(np.hypot(da,dd)).round(3),"mas/yr; median Hip PM err",np.sqrt(np.median(C[:,3,3]*m.uw**2)).round(3),"; median mu_HG err",np.sqrt(np.median(vga)).round(3))

"""Select the DR3 counterpart of each Hipparcos-2 star and build position residuals.
Selection: among candidates with a DR3 proper motion, the one closest to the Hip2 position after
rigorous back-propagation of DR3 to J1991.25 (accepted if < 1.5 arcsec).
Residual: Hip2 position minus back-propagated DR3, evaluated at the star's own epoch tstar that
minimises the Hipparcos position variance. Covariance pieces are stored separately:
  hip (operator covariance x unit-weight^2 = catalogue convention), gaia (propagated DR3 5p), rv (rank one)."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, sys
from calib import *
c=pd.read_csv("data/candidates_union.csv"); g=pd.read_parquet("data/dr3_candidates.parquet")
h2=pd.read_csv("data/hip2.csv"); h1=pd.read_csv("data/hip1.csv"); O=pd.read_parquet("data/hip2_operators.parquet")
hd=pd.read_parquet("data/iad2_header.parquet")
d=c.merge(g,on="source_id").merge(h2[["hip","ra","dec","plx","pm_ra","pm_de","sn","nc","hp_mag","b_v","e_plx","e_ra_rad","e_de_rad"]].rename(columns=dict(ra="ra_h",dec="dec_h")),on="hip")
d["has_pm"]=d.astrometric_params_solved>3
dp=d[d.has_pm].copy()
rv=dp.radial_velocity.values
ra0,dec0,_,_=backprop_with_jac(dp,-cfg.T,rv)
o=offset_mas(dp.ra_h.values,dp.dec_h.values,ra0,dec0); dp["sep91"]=np.hypot(*o)
dp=dp.sort_values(["hip","sep91"]); 
dp["rank"]=dp.groupby("hip").cumcount(); 
sec=dp[dp["rank"]==1].set_index("hip")
m=dp[dp["rank"]==0].copy()
m["sep91_second"]=m.hip.map(sec.sep91); m["g_second"]=m.hip.map(sec.phot_g_mean_mag)
m["n_cand"]=m.hip.map(d.groupby("hip").size())
print("hip2",len(h2),"with any candidate",d.hip.nunique(),"with PM candidate",len(m))
m=m[m.sep91<1500].copy(); print("accepted (<1.5 arcsec)",len(m))
if len(m)<0.9*len(h2): raise SystemExit(f"ERROR: only {len(m)} of {len(h2)} Hipparcos entries have a counterpart within 1.5 arcsec at J1991.25 (DR2 and DR3: 98%). Wrong reference epoch, proper-motion units, or an incomplete Gaia table?")
# comparison with HGCA
hg=c[c.src.str.contains("hgca")][["hip","source_id"]].rename(columns=dict(source_id="sid_hgca"))
mm=m.merge(hg,on="hip",how="left"); print("in HGCA",mm.sid_hgca.notna().sum(),"same source",(mm.sid_hgca==mm.source_id).sum(),"different",((mm.sid_hgca!=mm.source_id)&mm.sid_hgca.notna()).sum(),"new (not in HGCA)",mm.sid_hgca.isna().sum())
m["hgca_same"]=(mm.sid_hgca==mm.source_id).values; m["in_hgca"]=mm.sid_hgca.notna().values
m=m.merge(O,on="hip").merge(hd[["hip","f2","f1","isol_n"]],on="hip")
R=pd.read_parquet("data/iad2_abscissae.parquet"); R=R[R.sres>0]; R["z2"]=(R.res/R.sres)**2
gg=R.groupby("hip").z2.agg(["sum","size"])
m["uw"]=np.sqrt(m.hip.map(gg["sum"])/(m.hip.map(gg["size"])-np.where(m.isol==9,9,np.where(m.isol==7,7,5)))).values
N=len(m); ts=m.tstar.clip(-1.5,1.5).values
rv=m.radial_velocity.values
ra0,dec0,J,grv=backprop_with_jac(m,-cfg.T+ts,rv)
o=offset_mas(m.ra_h.values,m.dec_h.values,ra0,dec0)
m["dra"]=o[0]+m.pm_ra.values*ts; m["ddec"]=o[1]+m.pm_de.values*ts
CH=np.stack(m["cov"].values).reshape(N,5,5)
P=np.zeros((N,2,5)); P[:,0,0]=1;P[:,1,1]=1;P[:,0,3]=ts;P[:,1,4]=ts
ch=np.einsum("nij,njk,nlk->nil",P,CH,P)
m["ch_aa"],m["ch_ad"],m["ch_dd"]=ch[:,0,0],ch[:,0,1],ch[:,1,1]   # operator covariance (no unit-weight scaling)
CG=gaia_cov5(m); cg=np.einsum("nij,njk,nlk->nil",J,CG,J)
m["cg_aa"],m["cg_ad"],m["cg_dd"]=cg[:,0,0],cg[:,0,1],cg[:,1,1]
srv=np.where(np.isfinite(rv),np.hypot(np.nan_to_num(m.radial_velocity_error.values),0.5),30.0)
m["grv_a"],m["grv_d"],m["sig_rv"]=grv[:,0],grv[:,1],srv
# same quantities at J1991.25 exactly, for Hip1 and for the blend test
ra0,dec0,J0,_=backprop_with_jac(m,-cfg.T,rv)
o=offset_mas(m.ra_h.values,m.dec_h.values,ra0,dec0); m["dra91_h2"],m["ddec91_h2"]=o
h1i=h1.set_index("hip").reindex(m.hip.values)
o=offset_mas(h1i.ra.values,h1i.de.values,ra0,dec0); m["dra91_h1"],m["ddec91_h1"]=o
for k in ["e_radeg","e_dedeg","dera","plx","e_plx","astroref","multflag","hpmag","b_v","v_i","source","pmra","pmde","e_pmra","e_pmde"]: m["h1_"+k]=h1i[k].values
m["ra_p"],m["dec_p"]=ra0,dec0
m.drop(columns=["cov","cov_att"]).to_parquet("data/hip_dr3_residuals.parquet")
print(m[["dra","ddec","sep91"]].describe().to_string())

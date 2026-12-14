"""Hipparcos PROPER MOTIONS against the long-baseline motion: a test of the Hipparcos error model on data it was not
fitted to (the calibration uses positions and parallaxes only).
usage: 32_hip_pm_calibration.py NAME [active=kH,sA,aH] [fixed=kH:FIT,sA:FIT] [markers=1]     (FIT = value of data/unified_final.json)
  delta = mu_Hip - mu_HG,   mu_HG = (x_Gaia(ref) - x_Hip(t*)) / T'   (the long-baseline motion; Gaia's own proper motion
  cancels in it, so delta is almost purely Hipparcos: the error of mu_HG is ~0.02 mas/yr against ~0.9 for mu_Hip)
  cov(delta) = L (kH^2 C_cat + sA^2 C_A) L'  with L the rows that form delta from the Hipparcos 5-parameter solution,
  so the model's prediction for the proper motion has NO free parameter once kH and sA are taken from the position fit.
The same mixture is used (companion components scale with parallax, weights per marker class; the mean is a rotation as
a function of G and colour, here a spin of the Hipparcos proper-motion system). aH is an isotropic floor in mas/yr.
Writes data/hip_pm_NAME.json (the fit 'predicted' also supplies the catalogue's proper-motion frame term)."""
import os, sys, time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json
import calmodel as cm
from calib import propagate
name=sys.argv[1]; o=dict(active="",fixed="",markers="1"); o.update(dict(a.split("=",1) for a in sys.argv[2:])); t0=time.time()
m=pd.read_parquet("data/hip_dr3_residuals.parquet"); O=pd.read_parquet("data/hip2_operators.parquet")[["hip","cov","cov_att"]]
m=m.drop(columns=[c for c in ("cov","cov_att","s_med") if c in m.columns])
sel=(m.isol==5)&(m.sn==5)&(m.shift_max<0.1)&(m.astrometric_params_solved>3)&np.isfinite(m.dra)&np.isfinite(m.uw)&((m.n_cand==1)|(m.sep91_second>4000))&(m.parallax>0)
d=m[sel].merge(O,on="hip").merge(pd.read_parquet("data/accel_markers.parquet")[["hip","z_marker"]],on="hip",how="left").reset_index(drop=True); N=len(d)
ts=d.tstar.clip(-1.5,1.5).values; Tp=cfg.T-ts
_,_,_,pa,pd_=propagate(d.ra.values,d.dec.values,d.parallax.values,d.pmra.values,d.pmdec.values,d.radial_velocity.values,-cfg.T+ts)
# v0.3 (review 2026-12-02, item F): the long-baseline motion is formed from Hipparcos positions with the POSITION frame
# term of the unified fit removed, so that the proper-motion frame term fitted here is the spin of the Hipparcos
# proper-motion system relative to the frame-corrected positions and Gaia (before v0.3 the position frame term divided by
# T' leaked into it: (+0.011, +0.053, -0.028) mas/yr on DR4, whose rotation at J1991.25 is 1.3 mas)
FU=json.load(open("data/unified_final.json")); nb_=len(FU["beta"])
fa_,fd_,*_=cm.frame_eval(FU,np.zeros((nb_,nb_)),d.ra_p.values,d.dec_p.values,d.phot_g_mean_mag.values,d.bp_rp.fillna(cm.fb.CK[cm.fb.CREF]).values)
y=np.zeros((N,3)); y[:,0]=d.pm_ra.values-(pa-(d.dra.values-fa_)/Tp); y[:,1]=d.pm_de.values-(pd_-(d.ddec.values-fd_)/Tp)
L=np.zeros((N,3,5)); L[:,0,0]=1/Tp; L[:,0,3]=1+ts/Tp; L[:,1,1]=1/Tp; L[:,1,4]=1+ts/Tp
CH=np.einsum("nij,njk,nlk->nil",L,np.stack(d["cov"].values).reshape(N,5,5),L)*d.uw.values[:,None,None]**2; CA=np.einsum("nij,njk,nlk->nil",L,np.stack(d["cov_att"].values).reshape(N,5,5),L)
F=np.zeros((N,3,3)); F[:,0,0]=(d.ra_error.values/Tp)**2; F[:,1,1]=(d.dec_error.values/Tp)**2; F[:,2,2]=1.0      # Gaia position at its own epoch; third component is a dummy
S=dict(d=d.drop(columns=["cov","cov_att"]),N=N,y=y,CH=CH,CA=CA,CG=np.zeros((N,3,3)),F=F,plx=d.parallax.values/Tp)
nf_="data/nss_origin.parquet"; S["d"]["nss_origin"]=S["d"].source_id.isin(pd.read_parquet(nf_).query("nss_origin").source_id.values).values if os.path.exists(nf_) else False
X,names=cm.mean_design(S["d"],"rotGC"); cls,ncls=cm.classes(S["d"],dict(markers=o["markers"],nsssplit=FU["options"].get("nsssplit","0")))      # (v0.3) same classes as the position fit
FIT=json.load(open("data/unified_final.json"))["par"]      # "FIT" as a value means: the value of the position and parallax fit
fixed=dict(kH=1.0,sA=0.0,aH=0.0,kG=1.0); fixed.update({k:(FIT[k] if v=="FIT" else float(v)) for k,v in (a.split(":") for a in o["fixed"].split(",") if a)})
M=cm.Model(S,X,cls,ncls,active=[a for a in o["active"].split(",") if a],fixed=fixed,start=dict(aH=0.2)); print(name,o,"N",N,flush=True); M.fit(); s=M.summary()
z=s["z"][:,:2]; pc=s["p_core"]; G=d.phot_g_mean_mag.values; cw=lambda k:float(np.sqrt(np.sum(pc[k,None]*z[k]**2)/(2*np.sum(pc[k]))))
C=s["core_cov"]; sig=np.sqrt(0.5*(C[:,0,0]+C[:,1,1])); cat=np.sqrt(0.5*(CH[:,0,0]+CH[:,1,1]))
bins=((0,5),(5,6),(6,7),(7,8),(8,9),(9,10),(10,11),(11,20)); p=M.par
out=dict(name=name,options=o,N=N,lnL=s["lnL"]+N*0.5*np.log(2*np.pi),npar=M.npar()-1,par={k:p[k] for k in ("kH","sA","aH")},kH_by_bin=[p["kH"]]+[p["kH"]*p[f"kHb{i}"] for i in range(1,6)],active=M.active,
  core_weight_by_class=[float(w[0]) for w in s["w"]],zwidth_by_G={f"{a}-{b}":cw((G>=a)&(G<b)) for a,b in bins},
  sigma_model_by_G={f"{a}-{b}":float(np.median(sig[(G>=a)&(G<b)])) for a,b in bins},sigma_catalogue_by_G={f"{a}-{b}":float(np.median(cat[(G>=a)&(G<b)])) for a,b in bins},
  spin_mas_yr={g:[float(M.beta[names.index(f"rot_{a}:G{g:g}")]) for a in "xyz"] for g in (6.5,7.5,8.5,9.5)},
  beta=M.beta.tolist(),beta_names=names,beta_cov=M.Cb.tolist(),seconds=time.time()-t0)      # the frame term of the proper-motion system, for the catalogue
json.dump(out,open(f"data/hip_pm_{name}.json","w"),indent=1); print(json.dumps({k:out[k] for k in ("name","lnL","npar","par","kH_by_bin","zwidth_by_G","core_weight_by_class")},indent=1))

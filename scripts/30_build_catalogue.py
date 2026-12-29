"""Assemble the catalogue of one Gaia release from that release's working folder.
usage: 30_build_catalogue.py FIT [VERSION]      FIT = name of a stored unified fit (data/unified_FIT.json)
Writes <repo>/catalogues/<release>/<version>/ (or CAL_CATALOGUE_DIR, e.g. for a rehearsal):
  hipparcos.parquet   one row per Hipparcos entry (117,955): the datum, its calibrated error model, the frame term,
                      the comparison with this Gaia release, and the acceleration marker
  tycho2.parquet      one row per Tycho-2 entry: observed position and epochs, error scale, frame term, comparison
  candidates.parquet  the non-unique Hipparcos -> Gaia candidate table
  model.json          every fitted number needed to re-evaluate the calibration elsewhere
  README.md           column descriptions;  MANIFEST.json  provenance (release, git commit, checksums, row counts)
The same script builds the DR3 and the DR4 catalogues; 31_compare_releases.py compares two of them."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json, hashlib, subprocess, datetime
import calmodel as cm
fit=sys.argv[1]; ver=sys.argv[2] if len(sys.argv)>2 else cfg.CATALOGUE_VERSION
MODEL_VERSION="v0.4"; rel=cfg.RELEASE      # the calibration model (2026-12-01: v0 model + Tycho-2 branch and products harmonised with TGCA v5.2, leak-vector uncertainty; v0.2: saturation of large published Tycho-2 errors and a faint BP-RP colour term)
# Every input that shapes the catalogue must exist: the optional branches below would otherwise write a catalogue with
# columns missing or with unit error scales, and nothing would say so.
NEED={f"data/unified_{fit}.json":f"25_unified_fit.py {fit}","data/accel_markers.parquet":"24_accel_markers.py","data/hip_pm_predicted.json":"32_hip_pm_calibration.py predicted fixed=kH:FIT,sA:FIT",
      "data/hip_pm_free.json":"32_hip_pm_calibration.py free active=kH,sA","data/candidates_union.csv":"02b","data/tycho_all_residuals.parquet":"10_tycho_dr3.py","data/tycho_calibrated.parquet":"34_tycho_calibration.py final","data/tycho_model.json":"34_tycho_calibration.py final",
      "data/tycho_neighbours.parquet":"15_neighbour_inflation.py","data/tycho_neighbour_inflation.csv":"15_neighbour_inflation.py","data/tycho_parallax_leak.parquet":"27_tycho_parallax_geometry.py"}
lack=[f"{f}  (made by {s})" for f,s in NEED.items() if not os.path.exists(f)]
if lack: raise SystemExit("ERROR: 30_build_catalogue.py needs products that do not exist:\n  "+"\n  ".join(lack))
out=cfg.catalogue_dir(ver); os.makedirs(out,exist_ok=True)
F=json.load(open(f"data/unified_{fit}.json")); o=F["options"]; par=F["par"]; markers=o["markers"]=="1"
# covariance of the mean-model coefficients, recomputed at the stored solution on the calibration sample
S=cm.load_sample(float(o["gmin"]),float(o["gmax"])); X,names=cm.mean_design(S["d"],o["mean"],int(o["L"]))
cls,ncls=cm.classes(S["d"],o)
M=cm.Model(S,X,cls,ncls,active=[]).restore(F); Cb=M.Cb; print("restored fit",fit,"lnL",round(float(M.loglik(M.logp())[0].sum()),1),"stored",round(F["lnL"],1))
DOC={}   # column -> description, filled as the tables are built
def col(df,name,values,doc): df[name]=values; DOC[name]=doc

# ---------------- Hipparcos ----------------
A=cm.load_sample(calibration=False); d=A["d"]; N=A["N"]
Xall,_=cm.mean_design(d,o["mean"],int(o["L"])); c_all,_=cm.classes(d,o)
Mall=cm.Model(A,Xall,c_all,ncls,active=[]); Mall.par.update(par); Mall.w=np.array(F["w"]); Mall.pi=np.array(F["pi"]); Mall.beta=np.array(F["beta"])
s=Mall.summary(); C=s["core_cov"]; r=s["resid"]
CHc=par["kH"]**2*A["CH"]+par["sA"]**2*A["CA"]; CHc[:,0,0]+=par["aH"]**2; CHc[:,1,1]+=par["aH"]**2      # Hipparcos part alone
fa,fd,vaa,vad,vdd=cm.frame_eval(F,Cb,d.ra_p.values,d.dec_p.values,d.phot_g_mean_mag.values,d.bp_rp.fillna(cm.fb.CK[cm.fb.CREF]).values)
det=C[:,0,0]*C[:,1,1]-C[:,0,1]**2; chi2=(C[:,1,1]*r[:,0]**2-2*C[:,0,1]*r[:,0]*r[:,1]+C[:,0,0]*r[:,1]**2)/det
g=pd.DataFrame(dict(hip=d.hip.values))
col(g,"source_id",d.source_id.values,f"Gaia {rel.upper()} source adopted as counterpart: closest after rigorous back-propagation to J1991.25 among candidates with a proper motion")
col(g,"n_candidates",d.n_cand.values,"number of Gaia candidates within the search radius (see candidates.parquet)")
col(g,"sep_backprop_mas",d.sep91.values,"separation of the counterpart from the Hipparcos position after back-propagation [mas]")
col(g,"sep_second_mas",d.sep91_second.values,"the same for the second-closest candidate with a proper motion [mas]")
col(g,"in_calibration",d.in_calibration.values,"used to fit the calibration: plain 5-parameter solution, consistent scan records, unambiguous counterpart, Gaia parallax > 0")
col(g,"t_star",d.tstar.clip(-1.5,1.5).values,"epoch of the position datum, years from J1991.25: minimises the Hipparcos position variance")
# Two sets of columns. The POSITION-SPACE datum (d_ra, d_dec, d_pmra, d_pmdec) is for orbit models that carry their own radial
# velocity: v_r = 0, with the perspective term beside it (persp_*, to be added) and its sensitivity to v_r (rv_sens_*). The
# PROPER MOTIONS (pm_h, pm_hg, pm_g and their differences, below) are ready to use, as in the HGCA: perspective included.
from calib import propagate, offset_mas
ts_=d.tstar.clip(-1.5,1.5).values; xg=[d.ra.values,d.dec.values,d.parallax.values,d.pmra.values,d.pmdec.values]
r1_,q1_,*_=propagate(*xg,d.radial_velocity.values,-cfg.T+ts_); r0_,q0_,*_=propagate(*xg,np.zeros(N),-cfg.T+ts_); persp_a,persp_d=offset_mas(r0_,q0_,r1_,q1_)
col(g,"d_ra",d.dra.values-persp_a,"Hipparcos minus back-propagated Gaia at t_star, alpha*cos(delta) [mas], Gaia propagated rigorously with ZERO radial velocity: no perspective acceleration, frame term NOT removed")
col(g,"d_dec",d.ddec.values-persp_d,"the same in declination [mas]")
col(g,"persp_dra",persp_a,"perspective-acceleration term for the radial velocity rv_used [mas]: ADD to d_ra (0 where no radial velocity was available)"); col(g,"persp_ddec",persp_d,"the same in declination [mas]")
col(g,"rv_sens_ra",-d.grv_a.values,"sensitivity of d_ra to the radial velocity [mas per km/s]: for another v_r add rv_sens_ra x v_r instead of persp_dra (linear to 0.01 mas except for the ~10 fastest nearby stars)"); col(g,"rv_sens_dec",-d.grv_d.values,"the same in declination")
col(g,"rv_used",d.radial_velocity.values,"radial velocity used for this star [km/s] (rv_source, rv_reference); NaN = none known: taken as 0 +- 30 km/s"); col(g,"rv_sigma_used",d.sig_rv.values,"its uncertainty as used [km/s]: published error with a 0.5 km/s floor; 30 km/s where there is no radial velocity")
col(g,"rv_source",d.rv_source.values,f"where rv_used comes from: gaia_{rel} (this release), literature (scripts/literature_rv.csv: stars whose perspective term matters and that have no radial velocity in this release, or one uncertain by more than {cm.RV_BAD:g} km/s) or none. The calibration was fitted with the Gaia {rel.upper()} velocities alone")
col(g,"rv_reference",d.rv_reference.values,"reference of a literature radial velocity (bibcode, or Gaia DR4); empty otherwise")
col(g,"d_plx",A["y"][:,2],"Hipparcos minus Gaia parallax [mas]; the fitted offset is in model.json")
col(g,"frame_dra",fa,"frame term at this star (Hipparcos minus Gaia frame, at the Hipparcos epoch), alpha* [mas]: subtract from d_ra")
col(g,"frame_ddec",fd,"the same in declination [mas]")
for n,v in (("frame_var_aa",vaa),("frame_var_ad",vad),("frame_var_dd",vdd)): col(g,n,v,"covariance of the frame term from the fit [mas^2] (formal: excludes sky structure the model does not contain)")
for n,(i,j) in (("hip_c_aa",(0,0)),("hip_c_ad",(0,1)),("hip_c_dd",(1,1)),("hip_c_ap",(0,2)),("hip_c_dp",(1,2)),("hip_c_pp",(2,2))):
    col(g,n,CHc[:,i,j],"calibrated HIPPARCOS covariance of (alpha*, delta at t_star, parallax) [mas^2]: kH^2 x catalogue + sA^2 x per-abscissa-floor term (+ aH^2); for fits that model Gaia themselves")
for n,(i,j) in (("tot_c_aa",(0,0)),("tot_c_ad",(0,1)),("tot_c_dd",(1,1)),("tot_c_pp",(2,2))):
    col(g,n,(C-A["F"])[:,i,j],f"calibrated covariance of the difference d_* [mas^2]: Hipparcos + gaia_k^2 x propagated Gaia {rel.upper()} + gaia_c_floor; the radial-velocity term is NOT included (add rv_sigma^2 x rv_sens rv_sens')")
for n,(i,j) in (("gaia_c_aa",(0,0)),("gaia_c_ad",(0,1)),("gaia_c_dd",(1,1))):
    col(g,n,A["CG"][:,i,j],f"FORMAL propagated Gaia {rel.upper()} covariance of the back-propagated position [mas^2], unscaled. The calibration finds the real one to be kG^2 times this: "
        "a fit that models Gaia itself with formal errors must add (gaia_k^2 - 1) x this PLUS gaia_c_floor (isotropic) to the Hipparcos rows, or it will overstate the significance of every offset")
aG=float(par.get("aG",0.0)); kGs=cm.gaia_scale(par,d.phot_g_mean_mag.values,d.nss_origin.values)      # (v0.3) Gaia-side floor [mas/yr] and per-star Gaia scale
col(g,"gaia_c_floor",(aG*(cfg.T-d.tstar.clip(-1.5,1.5).values))**2,"(v0.3) Gaia-side floor of the back-propagated position [mas^2], isotropic: (aG x (T - t_star))^2 with aG of model.json [mas/yr], a proper-motion systematic of the Gaia release. Add to the (alpha*,alpha*) and (delta,delta) elements. Included in tot_c_*; NOT in gaia_c_*")
col(g,"gaia_k",kGs,"(v0.3) multiplier of the formal Gaia covariance at this star (model.json kG, x per-magnitude and NSS-origin factors if fitted)")
kGm=cm.gaia_scale(par,d.phot_g_mean_mag.values); kGnn=np.where(d.nss_origin.values.astype(bool),float(par.get("kGn",1.0)),1.0)
assert np.allclose(kGm*kGnn,kGs)
col(g,"gaia_k_mag",kGm,"(v0.3) per-magnitude part of gaia_k: model.json kG x kGb<bin> for the star's G (bins split at 6,7,8,9,10): the Gaia error-model scale for any star of this magnitude")
col(g,"gaia_k_nss",kGnn,"(v0.3) NSS-origin part of gaia_k: model.json kGn if the Gaia row's astrometry is of NSS origin (nss_origin), else 1; gaia_k = gaia_k_mag x gaia_k_nss. A fit that models the orbit from Gaia epoch data may leave this factor out")
col(g,"chi2_pos",chi2,"position difference d_* + persp_d* - frame_d*, in the calibrated covariance tot_c_* PLUS the radial-velocity term rv_sigma_used^2 x rv_sens rv_sens' but WITHOUT the frame-term variance frame_var_* (2 degrees of freedom for an unperturbed star); a calibration diagnostic. chi2_dpm_g_hg is the same difference with frame_var_*")
col(g,"p_core",s["p_core"],"posterior probability, under the calibration mixture, that the star belongs to the unperturbed component (a calibration diagnostic, not a detection statistic)")
# ---- proper-motion rows (Will, 2026-11-26): the full calibrated five-parameter covariance, the Hipparcos proper motion
# against the long-baseline motion mu_HG = (x_Gaia(ref) - x_Hip(t_star))/T' (Gaia's own proper motion cancels in it), and the
# frame term of the Hipparcos proper-motion system from 32_hip_pm_calibration.py (fit "predicted": same kH, sA; nothing
# is fitted to the proper motions except the mixture weights and this frame term).
O5=pd.read_parquet("data/hip2_operators.parquet")[["hip","cov","cov_att"]].set_index("hip").reindex(d.hip.values)
C5=par["kH"]**2*np.stack(O5["cov"].values).reshape(N,5,5)*d.uw.values[:,None,None]**2+par["sA"]**2*np.stack(O5["cov_att"].values).reshape(N,5,5); C5[:,0,0]+=par["aH"]**2; C5[:,1,1]+=par["aH"]**2
nm5=["ra","dec","plx","pmra","pmdec"]
for i in range(5):
    for j in range(i,5): col(g,f"hip_cov_{nm5[i]}_{nm5[j]}",C5[:,i,j],"calibrated Hipparcos covariance of the five parameters AT J1991.25, order (alpha*, delta, parallax, pm alpha*, pm delta) [mas, mas/yr]: kH^2 x catalogue + sA^2 x per-abscissa-floor term. For fits that use the proper-motion rows as well as the position rows; hip_c_* are its (position at t_star, parallax) rows. It also gives the cross-covariance of the position difference (d_*) and the proper-motion difference (d_pm*): A C5 L' with A = (I, 0, t_star I), L = (I/T', 0, (1 + t_star/T') I), T' = T - t_star; include it when both are used")
Tp=cfg.T-ts_; _,_,_,pa1,pd1=propagate(*xg,d.radial_velocity.values,-cfg.T+ts_); _,_,_,pa0,pd0=propagate(*xg,np.zeros(N),-cfg.T+ts_)
dpa1=d.pm_ra.values-(pa1-d.dra.values/Tp); dpd1=d.pm_de.values-(pd1-d.ddec.values/Tp); dpa0=d.pm_ra.values-(pa0-(d.dra.values-persp_a)/Tp); dpd0=d.pm_de.values-(pd0-(d.ddec.values-persp_d)/Tp)
Lm=np.zeros((N,2,5)); Lm[:,0,0]=1/Tp; Lm[:,0,3]=1+ts_/Tp; Lm[:,1,1]=1/Tp; Lm[:,1,4]=1+ts_/Tp; PC=np.einsum("nij,njk,nlk->nil",Lm,C5,Lm); PC[:,0,0]+=(d.ra_error.values/Tp)**2; PC[:,1,1]+=(d.dec_error.values/Tp)**2
col(g,"d_pmra",dpa0,"Hipparcos proper motion minus the long-baseline motion (Gaia position at its epoch minus Hipparcos position at t_star, over the baseline), alpha* [mas/yr]; zero radial velocity, frame terms NOT removed: the residual is d_pmra - frame_dra/(T - t_star) - frame_dpmra (v0.3: frame_dpmra is fitted against the frame-corrected long-baseline motion). Almost purely Hipparcos: Gaia's proper motion cancels")
col(g,"d_pmdec",dpd0,"the same in declination [mas/yr]")
col(g,"persp_dpmra",dpa1-dpa0,"perspective-acceleration term of d_pmra for the radial velocity rv_used [mas/yr]: ADD to d_pmra"); col(g,"persp_dpmdec",dpd1-dpd0,"the same in declination [mas/yr]")
for n,(i,j) in (("pm_c_aa",(0,0)),("pm_c_ad",(0,1)),("pm_c_dd",(1,1))): col(g,n,PC[:,i,j],"calibrated covariance of (d_pmra, d_pmdec) [mas^2/yr^2]; radial-velocity variance not included")
PMF="data/hip_pm_predicted.json"; has_pm=os.path.exists(PMF)
if has_pm:
    PF=json.load(open(PMF)); FP=dict(options=dict(mean="rotGC",L="0"),beta=PF["beta"]); CbP=np.array(PF["beta_cov"])
    pfa,pfd,pva,pvx,pvd=cm.frame_eval(FP,CbP,d.ra_p.values,d.dec_p.values,d.phot_g_mean_mag.values,d.bp_rp.fillna(cm.fb.CK[cm.fb.CREF]).values)
    col(g,"frame_dpmra",pfa,"frame term of the Hipparcos PROPER-MOTION system at this star (a spin, as a function of G and colour), alpha* [mas/yr], relative to the frame-corrected positions and Gaia: pmra_hip - frame_dpmra is the Hipparcos proper motion in the Gaia frame. Subtract from d_pmra together with frame_dra/(T - t_star)"); col(g,"frame_dpmdec",pfd,"the same in declination [mas/yr]")
    for n,v in (("frame_pm_var_aa",pva),("frame_pm_var_ad",pvx),("frame_pm_var_dd",pvd)): col(g,n,v,"covariance of the proper-motion frame term from the fit [mas^2/yr^2]")
    ra_,rd_=dpa1-fa/Tp-pfa,dpd1-fd/Tp-pfd; dt_=PC[:,0,0]*PC[:,1,1]-PC[:,0,1]**2      # v0.3: position frame term removed from the long-baseline motion too (32)
    col(g,"chi2_pm",(PC[:,1,1]*ra_**2-2*PC[:,0,1]*ra_*rd_+PC[:,0,0]*rd_**2)/dt_,"proper-motion difference after its frame term and the perspective term, in pm_c_* (2 degrees of freedom for an unperturbed star); a calibration diagnostic")
# ---- proper motions, ready to use as in the HGCA (v0.5). Three proper motions with calibrated covariances and the differences
# between them: mu_H = Hipparcos, mu_HG = long-baseline motion (Gaia position at its epoch - Hipparcos position at t_star, over
# T - t_star), mu_G = Gaia. All three have the frame terms removed and are given AT THE GAIA EPOCH, in its coordinate basis, with
# perspective acceleration included for rv_used: for a star without a companion they agree within their errors. The part of each that
# depends on v_r is in persp_included_*; its uncertainty is in the covariances. The Hipparcos parallax was solved, so no Gaia
# parallax enters these.
Cg5=cm.gaia_cov5(d)*kGs[:,None,None]**2; Cg5[:,3,3]+=aG**2; Cg5[:,4,4]+=aG**2; Tp2=Tp**2      # (v0.3) per-star scale and the Gaia proper-motion floor
if not has_pm: raise SystemExit("ERROR: the proper-motion frame term (32 predicted) is required for the proper-motion-unit columns")
dga=(d.dra.values-fa)/Tp; dgd=(d.ddec.values-fd)/Tp      # mu_G - mu_HG: the frame- and perspective-corrected position difference over the baseline
col(g,"pm_hg_ra",d.pmra.values-dga,"long-baseline proper motion (Gaia position at the Gaia epoch minus Hipparcos position at t_star, over T - t_star), alpha* [mas/yr], at the Gaia epoch: frame term removed, perspective acceleration for rv_used INCLUDED (persp_included_pm_hg_ra). Compare directly with pm_g and pm_h, as pmra_hg of the HGCA"); col(g,"pm_hg_dec",d.pmdec.values-dgd,"the same in declination")
col(g,"persp_included_pm_hg_ra",-persp_a/Tp,"perspective acceleration included in pm_hg_ra, for rv_used [mas/yr]; 0 where there is no radial velocity. SUBTRACT to undo it; for another velocity v add -rv_sens_ra x (v - rv_used)/(T - t_star)"); col(g,"persp_included_pm_hg_dec",-persp_d/Tp,"the same in declination")
_,_,_,pa10,pd10=propagate(*xg,np.full(N,10.0),-cfg.T+ts_); sv2=d.sig_rv.values**2; sa_,sd_=d.grv_a.values,d.grv_d.values; ka=(pa0-pa10)/10; kd=(pd0-pd10)/10      # sensitivities to v_r of the position difference (up to sign) and of mu_H
vHa=CHc[:,0,0]+Cg5[:,0,0]+vaa+sv2*sa_**2; vHx=CHc[:,0,1]+Cg5[:,0,1]+vad+sv2*sa_*sd_; vHd=CHc[:,1,1]+Cg5[:,1,1]+vdd+sv2*sd_**2
for n,v in (("pm_hg_c_aa",vHa/Tp2),("pm_hg_c_ad",vHx/Tp2),("pm_hg_c_dd",vHd/Tp2)): col(g,n,v,"calibrated covariance of (pm_hg_ra, pm_hg_dec) [mas^2/yr^2]: (Hipparcos position at t_star + gaia_k^2 x Gaia position at its epoch + frame term + radial-velocity uncertainty) / (T - t_star)^2")
col(g,"pm_g_ra",d.pmra.values,f"Gaia {rel.upper()} proper motion, alpha* [mas/yr], as published"); col(g,"pm_g_dec",d.pmdec.values,"the same in declination")
for n,v in (("pm_g_c_aa",Cg5[:,3,3]),("pm_g_c_ad",Cg5[:,3,4]),("pm_g_c_dd",Cg5[:,4,4])): col(g,n,v,"calibrated covariance of the Gaia proper motion: gaia_k^2 x catalogue + aG^2 I [mas^2/yr^2]")
for n,v in (("pm_hg_g_c_aa",Cg5[:,0,3]/Tp),("pm_hg_g_c_ad",Cg5[:,0,4]/Tp),("pm_hg_g_c_da",Cg5[:,1,3]/Tp),("pm_hg_g_c_dd",Cg5[:,1,4]/Tp)): col(g,n,v,"covariance between pm_hg (first index) and pm_g (second) through the Gaia position-proper motion correlation [mas^2/yr^2]")
col(g,"pm_h_ra",d.pmra.values-pa1+d.pm_ra.values-pfa,"Hipparcos (2007) proper motion with its frame term removed, carried to the Gaia epoch and its coordinate basis, alpha* [mas/yr]: pmra_hip - frame_dpmra plus the change of the star's proper motion over the baseline (perspective acceleration for rv_used INCLUDED). At J1991.25 it is pmra_hip - frame_dpmra"); col(g,"pm_h_dec",d.pmdec.values-pd1+d.pm_de.values-pfd,"the same in declination")
col(g,"persp_included_pm_h_ra",pa0-pa1,"perspective acceleration included in pm_h_ra, for rv_used [mas/yr]; 0 where there is no radial velocity. SUBTRACT to undo it"); col(g,"persp_included_pm_h_dec",pd0-pd1,"the same in declination")
for n,(i,j),fv,kk in (("pm_h_c_aa",(3,3),pva,ka*ka),("pm_h_c_ad",(3,4),pvx,ka*kd),("pm_h_c_dd",(4,4),pvd,kd*kd)): col(g,n,C5[:,i,j]+fv+sv2*kk,"calibrated covariance of pm_h: hip_cov_pm* + frame_pm_var_* + radial-velocity uncertainty [mas^2/yr^2]")
Ga=C[:,0,0]+vaa; Gx=C[:,0,1]+vad; Gd=C[:,1,1]+vdd      # C contains the radial-velocity term
col(g,"dpm_g_hg_ra",dga,"proper-motion anomaly pm_g - pm_hg, alpha* [mas/yr]: (d_ra + persp_dra - frame_dra)/(T - t_star), frame term removed and perspective acceleration for rv_used INCLUDED (undo it by adding persp_included_pm_hg_ra)"); col(g,"dpm_g_hg_dec",dgd,"the same in declination")
for n,v in (("dpm_g_hg_c_aa",Ga/Tp2),("dpm_g_hg_c_ad",Gx/Tp2),("dpm_g_hg_c_dd",Gd/Tp2)): col(g,n,v,"calibrated covariance of the anomaly dpm_g_hg [mas^2/yr^2]: (tot_c_* + frame_var_* + rv_sigma_used^2 x rv_sens rv_sens') / (T - t_star)^2, i.e. including the radial-velocity uncertainty")
dt2=Ga*Gd-Gx**2
col(g,"chi2_dpm_g_hg",(Gd*dga**2-2*Gx*dga*dgd+Ga*dgd**2)/dt2*Tp2,"chi2 (2 degrees of freedom for an unperturbed star) of dpm_g_hg in dpm_g_hg_c_*, as chisq of the HGCA. chi2_pos is the same difference without the frame-term variance")
col(g,"dpm_h_hg_ra",dpa1-fa/Tp-pfa,"Hipparcos anomaly pm_h - pm_hg, alpha* [mas/yr]; perspective acceleration for rv_used INCLUDED in both. Equal to d_pmra + persp_dpmra - frame_dra/(T - t_star) - frame_dpmra"); col(g,"dpm_h_hg_dec",dpd1-fd/Tp-pfd,"the same in declination")
col(g,"marker_z",d.z_marker.values,"Gaia-internal acceleration marker of the release: RUWE^(2/3) of the AGIS solution, standardised per G bin by the median and the lower half-width (24_accel_markers.py; DR4: AGIS refill for NSS-origin rows)")
split_=o.get("nsssplit")=="1"
col(g,"nss_origin",d.nss_origin.values.astype(bool),"(v0.3) Gaia row's astrometry is of NSS origin in the release (DR4: astrometry_origin nss_*, values refilled with the source's AGIS solution; DR3: non_single_star bit 1)")
col(g,"mixture_class",c_all,"(v0.3) class carrying the mixture weights of model.json (mixture_class_definition): 2 x marker_class + nss_origin when the fit splits by NSS origin, else = marker_class")
col(g,"marker_class",np.where(markers,c_all//2 if split_ else c_all,-1),"class of the marker used for the mixture weights: 0..6 = <1, 1-2, 2-3, 3-5, 5-10, 10-30, >30; 7 = no marker")
h=pd.read_csv("data/hip2.csv"); O=pd.read_parquet("data/hip2_operators.parquet")
H=pd.DataFrame(dict(hip=h.hip.values))
for n,src,doc in (("ra_hip","ra","Hipparcos 2007 right ascension at J1991.25 [deg]"),("dec_hip","dec","declination [deg]"),("plx_hip","plx","parallax [mas]"),("pmra_hip","pm_ra","proper motion alpha* [mas/yr]"),("pmdec_hip","pm_de","proper motion delta [mas/yr]"),
                  ("hp_mag","hp_mag","Hp magnitude"),("b_v","b_v","B-V"),("solution_type","sn","Hipparcos 2007 solution type Sn")):
    col(H,n,h[src].values,doc)
Oc=O.set_index("hip").reindex(H.hip.values)
col(H,"repaired",pd.array(Oc.repaired.values,dtype="Int64"),"number of shifted scan records repaired (0 = none needed; NaN = no scan records)")
col(H,"records_consistent",(Oc.shift_max<0.1).values,"published residuals orthogonal to the solution after repair (operator trustworthy)")
col(H,"unit_weight",H.hip.map(d.set_index("hip").uw).values,"unit-weight error u of the Hipparcos solution; the catalogue covariance is u^2 x operator covariance")
col(H,"abscissa_sigma_median",Oc.s_med.values,"median formal error of the star's abscissae [mas]")
for c_ in ("source_id","n_candidates","marker_class","mixture_class"): g[c_]=pd.array(g[c_].values,dtype="Int64")      # nullable integers: a float column would round the 19-digit ids
H=H.merge(g,on="hip",how="left")
# entries without a usable Gaia counterpart still get a frame term, from Hp and B-V proxies of G and colour
ok=d.b_v.notna()&d.hp_mag.notna()&d.bp_rp.notna(); bv=d.b_v[ok].clip(-0.3,2); pG=np.polyfit(bv,(d.phot_g_mean_mag-d.hp_mag)[ok],3); pC=np.polyfit(bv,d.bp_rp[ok],3)
miss=H.frame_dra.isna().values; bvm=H.b_v[miss].fillna(0.6).clip(-0.3,2).values
Gp=H.hp_mag[miss].values+np.polyval(pG,bvm); Cp=np.polyval(pC,bvm); fa2,fd2,va2,vx2,vd2=cm.frame_eval(F,Cb,H.ra_hip[miss].values,H.dec_hip[miss].values,Gp,Cp)
sG=float(np.std((d.phot_g_mean_mag-d.hp_mag)[ok]-np.polyval(pG,bv))); sC=float(np.std(d.bp_rp[ok]-np.polyval(pC,bv)))
fa3,fd3,*_=cm.frame_eval(F,Cb,H.ra_hip[miss].values,H.dec_hip[miss].values,Gp+sG,Cp); fa4,fd4,*_=cm.frame_eval(F,Cb,H.ra_hip[miss].values,H.dec_hip[miss].values,Gp,Cp+sC)
if has_pm:
    pf2=cm.frame_eval(FP,CbP,H.ra_hip[miss].values,H.dec_hip[miss].values,Gp,Cp)
    for n,v in zip(("frame_dpmra","frame_dpmdec","frame_pm_var_aa","frame_pm_var_ad","frame_pm_var_dd"),pf2): H.loc[miss,n]=v
for n,v in (("frame_dra",fa2),("frame_ddec",fd2),("frame_var_aa",va2+(fa3-fa2)**2+(fa4-fa2)**2),("frame_var_ad",vx2),("frame_var_dd",vd2+(fd3-fd2)**2+(fd4-fd2)**2)): H.loc[miss,n]=v
col(H,"frame_inputs",np.where(miss,"proxy",np.where(H.hip.map(d.set_index("hip").bp_rp).isna(),"gaia_nocolour","gaia")),"what the frame term was evaluated with: Gaia G and BP-RP, Gaia G only, or Hp/B-V proxies (extra variance included)")
col(H,"ra_gaiaframe",H.ra_hip-H.frame_dra/3.6e6/np.cos(np.radians(H.dec_hip)),"Hipparcos position with the frame term removed, i.e. in the Gaia frame, at J1991.25 [deg]"); col(H,"dec_gaiaframe",H.dec_hip-H.frame_ddec/3.6e6,"declination [deg]")
H["in_calibration"]=H.in_calibration.eq(True)
print("hipparcos table",len(H),"entries;",H.source_id.notna().sum(),"with a counterpart;",H.in_calibration.sum(),"in the calibration sample;",miss.sum(),"frame terms from proxies")

# ---------------- candidates ----------------
if os.path.exists("data/candidates_union.csv"):
    c=pd.read_csv("data/candidates_union.csv"); c["adopted"]=(c.hip.map(H.set_index("hip").source_id).astype("Int64")==c.source_id).fillna(False).astype(bool); c.to_parquet(os.path.join(out,"candidates.parquet")); print("candidates.parquet",len(c))

# ---------------- Tycho-2 ----------------
# Error model from 34_tycho_calibration.py (rotated ellipse x scale x bright-neighbour factor + additive term, companion
# mixture), leak vectors from each star's own Tycho-1 geometry (27), Gaia propagated with zero radial velocity (10).
import tycho_common as tc
T=pd.read_parquet("data/tycho2_full.parquet")[["id","hip","ra_deg","de_deg","ep_ra1990","ep_de1990","e_ra_deg","e_de_deg","corr","vt_mag","bt_mag","posflg"]]; T=T[np.isfinite(T.ra_deg)].reset_index(drop=True)
import pyarrow.parquet as pq
want=["id","source_id","ra","dec","phot_g_mean_mag","bp_rp","dra","ddec","persp_dra","persp_ddec","rv_sens_ra","rv_sens_dec","number_of_neighbours","ruwe","parallax","parallax_error","pmra","pmdec",
   "ra_error","dec_error","pmra_error","pmdec_error","ra_dec_corr","ra_parallax_corr","ra_pmra_corr","ra_pmdec_corr","dec_parallax_corr","dec_pmra_corr","dec_pmdec_corr","parallax_pmra_corr","parallax_pmdec_corr","pmra_pmdec_corr","radial_velocity","radial_velocity_error"]
have_=pq.read_schema("data/tycho_all_residuals.parquet").names; lackc=[c for c in want if c not in have_]
if [c for c in lackc if not c.endswith("_corr")]: raise SystemExit(f"ERROR: data/tycho_all_residuals.parquet lacks {lackc}")
if lackc: print("NOTE: Gaia correlations",lackc,"not in the Tycho-2 rows (an older 06): taken as 0 in the Gaia covariance of the Tycho-2 proper-motion columns")
tg=pd.read_parquet("data/tycho_all_residuals.parquet",columns=[c for c in want if c in have_]).drop_duplicates("id")
for c_ in lackc: tg[c_]=0.0
tg["source_id"]=tg.source_id.astype("Int64"); T=T.merge(tg,on="id",how="left"); Nt=len(T)
TC=pd.read_parquet("data/tycho_calibrated.parquet").set_index("id").reindex(T.id.values); TM=json.load(open("data/tycho_model.json"))
okk=np.isfinite(T.phot_g_mean_mag)&np.isfinite(T.bp_rp)&np.isfinite(T.bt_mag)&np.isfinite(T.vt_mag); btv=(T.bt_mag-T.vt_mag).clip(-0.3,2.2)
qG=np.polyfit(btv[okk],(T.phot_g_mean_mag-T.vt_mag)[okk],3); qC=np.polyfit(btv[okk],T.bp_rp[okk],3); btv=btv.fillna(0.7); vt=T.vt_mag.fillna(T.bt_mag)
Gt=np.where(np.isfinite(T.phot_g_mean_mag),T.phot_g_mean_mag,vt+np.polyval(qG,btv)); Ct=np.where(np.isfinite(T.bp_rp),T.bp_rp,np.polyval(qC,btv))
fa,fd,vaa,vad,vdd=cm.frame_eval(F,Cb,T.ra_deg.values,T.de_deg.values,Gt,Ct)
# calibrated Tycho-2 covariance for EVERY entry (also those without a Gaia counterpart): the same formula as 34
blend=T.posflg.fillna(" ").astype(str).str.strip().isin(["D","P"]).values.astype(float); nbf=tc.neighbour_factor(T.id.values)
ea,ed,rho=T.e_ra_deg.values,T.e_de_deg.values,T["corr"].fillna(0).values
# the published ellipse rotated by 90 degrees, scaled, (v0.2) saturated and with the faint colour term, + the additive term (tycho_common.tycho_cov,
# the same function 34 fitted with); G and BP-RP from Gaia, or the V_T / B_T-V_T proxies where there is no counterpart
sTa,sTx,sTd=tc.tycho_cov(TM["par"],TM["kind"],T.vt_mag.values,(T.bt_mag-T.vt_mag).values,blend,tc.sin_ecl_lat(T.ra_deg.values,T.de_deg.values),nbf,Gt,Ct,ea,ed,rho,TM["additive"])
lk=pd.read_parquet("data/tycho_parallax_leak.parquet").set_index("id").reindex(T.id.values); hipn=pd.array(pd.to_numeric(T.hip,errors="coerce").round().values,dtype="Int64"); nohip=np.asarray(pd.isna(hipn),dtype=bool)
Lra=np.where(nohip,lk.plx_leak_ra.values,0.0); Lde=np.where(nohip,lk.plx_leak_dec.values,0.0)
Oa=np.where(nohip,lk.plx_leak_offset_ra.values,0.0); Od=np.where(nohip,lk.plx_leak_offset_dec.values,0.0)      # 0 for the one-term leak estimator
Qaa=np.where(nohip,lk.plx_leak_q_aa.values,0.0); Qad=np.where(nohip,lk.plx_leak_q_ad.values,0.0); Qdd=np.where(nohip,lk.plx_leak_q_dd.values,0.0)
pG2=np.nan_to_num(T.parallax.values)**2      # the leak-vector uncertainty enters at the GAIA parallax (0 where none)
sTa=sTa+pG2*Qaa; sTd=sTd+pG2*Qdd; sTx=sTx+pG2*Qad
sig_a,sig_d=np.sqrt(sTa),np.sqrt(sTd)
TO=pd.DataFrame(dict(tyc=T.id.values)); DT={}
def colt(n,v,doc): TO[n]=v; DT[n]=doc
colt("hip",hipn,"Hipparcos number where the entry has one")
colt("source_id",T.source_id.values,f"Gaia {rel.upper()} counterpart: nearest source within 2 arcsec after propagating Gaia to J1991.5 (five/six-parameter solutions only carry d_ra, d_dec)")
colt("n_gaia_within_3arcsec",pd.array(T.number_of_neighbours.values,dtype="Int64"),"number of Gaia sources within 3 arcsec (> 1: the counterpart is less certain and the entry is not in the calibration sample)")
colt("ra_obs",T.ra_deg.values,"Tycho-2 OBSERVED right ascension at its own mean epoch [deg] (never the catalogue proper motion)"); colt("dec_obs",T.de_deg.values,"observed declination [deg]")
colt("epoch_ra",T.ep_ra1990.values+1990,"mean epoch of the right ascension [yr]"); colt("epoch_dec",T.ep_de1990.values+1990,"mean epoch of the declination [yr]")
colt("e_ra",ea,"PUBLISHED catalogue error of the observed position, alpha* [mas] (as published; see sigma_ra: the published ellipse is rotated by 90 deg)"); colt("e_dec",ed,"PUBLISHED catalogue error, delta [mas]")
colt("corr_published",rho,"PUBLISHED correlation of the observed alpha*, delta")
colt("sigma_ra",sig_a,"CALIBRATED error of the observed position, alpha* [mas]: published ellipse rotated by 90 deg (i.e. built from e_dec), times the error scale and the bright-neighbour factor, plus the additive term in quadrature, plus the leak-vector uncertainty at the Gaia parallax (parallax_gaia^2 x plx_leak_q_aa)")
colt("sigma_dec",sig_d,"calibrated error, delta [mas] (built from e_ra)"); colt("corr_radec",sTx/(sig_a*sig_d),"calibrated correlation of (alpha*, delta): minus the published one, diluted by the additive term")
colt("err_scale_ra",sig_a/ea,"sigma_ra / e_ra: the multiplier that turns the published e_ra into the calibrated error (CHANGED 2026-12-01: includes the 90-deg rotation of the ellipse and the additive term, so it is not a pure scale)")
colt("err_scale_dec",sig_d/ed,"sigma_dec / e_dec (CHANGED 2026-12-01, as err_scale_ra)")
colt("neighbour_inflation",nbf,"the bright-neighbour factor alone (1 = isolated), included in sigma_*"); colt("pos_flag",T.posflg.fillna(" ").values,"Tycho-2 position flag: blank = normal, P = photocentre, D = double treatment")
colt("d_ra",T.dra.values,"observed minus back-propagated Gaia at the Tycho epochs, alpha* [mas]; Gaia propagated with ZERO radial velocity (CHANGED 2026-12-01: was with the Gaia radial velocity); frame term NOT removed; neglected parallax NOT corrected"); colt("d_dec",T.ddec.values,"the same in declination [mas]")
nogaia=~np.isfinite(T.dra.values); vT,svT,srcT,refT=cm.literature_rv(hipn,T.radial_velocity.values,np.where(np.isfinite(T.radial_velocity),np.hypot(np.nan_to_num(T.radial_velocity_error.values),0.5),30.0),rel)
pTa,pTd=T.persp_dra.fillna(0).values.copy(),T.persp_ddec.fillna(0).values.copy(); isl=(srcT=="literature")&~nogaia; em_=(T.ep_ra1990.values+T.ep_de1990.values)/2+1990
def tyc_persp(v,k):      # perspective term of (d_ra, d_dec) at the Tycho-2 epochs, as in 10_tycho_dr3.py: position at v_r = 0 minus position at v
    R=[]
    for w in (np.zeros(int(k.sum())),v[k]):
        a_,b_,_,pma,pmd=propagate(*[T[c].values[k] for c in ("ra","dec","parallax","pmra","pmdec")],w,em_[k]-cfg.REF_EPOCH); R.append((a_,b_,pma*(T.ep_ra1990.values[k]+1990-em_[k]),pmd*(T.ep_de1990.values[k]+1990-em_[k])))
    o_=offset_mas(R[0][0],R[0][1],R[1][0],R[1][1]); return o_[0]+R[0][2]-R[1][2],o_[1]+R[0][3]-R[1][3]
ck=np.isfinite(T.radial_velocity.values)&~nogaia&(np.hypot(pTa,pTd)>1); oa,od=tyc_persp(T.radial_velocity.values,ck); assert np.allclose(oa,pTa[ck],atol=1e-3) and np.allclose(od,pTd[ck],atol=1e-3),"persp_* of 10_tycho_dr3.py disagrees with step 30 (sign or epoch)"
pTa[isl],pTd[isl]=tyc_persp(vT,isl); print("Tycho-2 rows with a literature radial velocity:",int(isl.sum()),"; perspective terms > 1 mas checked:",int(ck.sum()))
colt("persp_dra",pTa,"perspective-acceleration term for the radial velocity rv_used [mas]: ADD to d_ra (0 where none)"); colt("persp_ddec",pTd,"the same in declination")
colt("rv_used",np.where(nogaia,np.nan,vT),"radial velocity used for this star [km/s] (rv_source, rv_reference); NaN = none known: taken as 0 +- 30 km/s"); colt("rv_sigma_used",np.where(nogaia,np.nan,svT),"its uncertainty as used [km/s]: published error with a 0.5 km/s floor; 30 km/s where there is no radial velocity")
colt("rv_source",np.where(nogaia,"none",srcT),"where rv_used comes from, as in hipparcos.parquet"); colt("rv_reference",np.where(nogaia,"",refT),"reference of a literature radial velocity; empty otherwise")
colt("rv_sens_ra",T.rv_sens_ra.values,"sensitivity of d_ra to the radial velocity [mas per km/s]"); colt("rv_sens_dec",T.rv_sens_dec.values,"the same in declination")
colt("frame_dra",fa,"frame term (Hipparcos-system minus Gaia frame) [mas]: subtract from d_ra"); colt("frame_ddec",fd,"the same in declination [mas]")
colt("frame_var_aa",vaa,"covariance of the frame term from the fit [mas^2]"); colt("frame_var_ad",vad,"[mas^2]"); colt("frame_var_dd",vdd,"[mas^2]")
colt("frame_inputs",np.where(np.isfinite(T.phot_g_mean_mag)&np.isfinite(T.bp_rp),"gaia",np.where(np.isfinite(T.phot_g_mean_mag),"gaia_nocolour","proxy")),"Gaia G and colour, Gaia G only, or VT/BT-VT proxies")
colt("plx_leak_ra",Lra,"neglected parallax: the observed position is displaced by (parallax x this) in alpha* [mas per mas]; 0 for entries with a Hipparcos number, whose parallax was applied. From the star's OWN Tycho-1 five-parameter covariance (CHANGED 2026-12-01: was the nearest Hipparcos star's geometry), else the mean of the nearest Tycho-1 solutions (leak_source)")
colt("plx_leak_dec",Lde,"the same in declination; d_ra, d_dec are NOT corrected for it")
colt("plx_leak_q_aa",Qaa,"covariance of the shipped leak vector itself, (alpha*, alpha*) [mas^2 per mas^2 of parallax]: the position variance it adds is parallax^2 x this. sigma_*, corr_radec and the proper-motion covariances INCLUDE it at the Gaia parallax; a fit with its own parallax should subtract parallax_gaia^2 x Q and add parallax_model^2 x Q. 0 for Hipparcos entries")
colt("plx_leak_q_ad",Qad,"the same, (alpha*, delta)"); colt("plx_leak_q_dd",Qdd,"the same, (delta, delta)")
colt("plx_leak_offset_ra",Oa,"parallax-independent offset along the leak direction [mas] of the two-term leak estimator (c x b): subtract from d_ra together with parallax x plx_leak_ra; 0 for the one-term estimator (the baseline; model.json tycho2_parallax_leak.estimator)")
colt("plx_leak_offset_dec",Od,"the same in declination [mas]")
colt("plx_leak_ra_geometric",np.where(nohip,lk.plx_leak_ra_geometric.values,0.0),"the leak geometry b before the fitted slope (plx_leak_ra = slope x this; slopes in model.json tycho2_parallax_leak)")
colt("plx_leak_dec_geometric",np.where(nohip,lk.plx_leak_dec_geometric.values,0.0),"the same in declination")
colt("leak_source",np.where(nohip,lk.leak_source.values,"hipparcos_parallax_applied"),"where the leak vector comes from: tycho1 (own solution), tycho1_neighbours (mean of the 16 nearest Tycho-1 solutions within 1 deg), nearest_hipparcos (no Tycho-1 solution within 1 deg), hipparcos_parallax_applied (leak 0)")
colt("plx_leak_sep_deg",lk.leak_sep_deg.values,"0 for an own Tycho-1 solution; otherwise the distance to the farthest neighbour used (or to the Hipparcos star) [deg]")
# ---- HGCA-style proper-motion units (TGCA harmonisation): mu_TG = (Gaia position at its epoch - Tycho-2 position, frame term
# removed and the neglected parallax corrected with GAIA's parallax) / (T_Gaia - epoch), per coordinate; mu_G; anomaly.
Tpa=cfg.REF_EPOCH-TO.epoch_ra.values; Tpd=cfg.REF_EPOCH-TO.epoch_dec.values; p_=T.parallax.values
from calib import gaia_cov5
nssT=T.source_id.isin(pd.read_parquet("data/nss_origin.parquet").query("nss_origin").source_id.values).values if os.path.exists("data/nss_origin.parquet") else np.zeros(len(T),bool)
kGt=cm.gaia_scale(par,T.phot_g_mean_mag.values,nssT); Cg=gaia_cov5(T.fillna({c:0.0 for c in T.columns if c.endswith("_corr")}))*kGt[:,None,None]**2; Cg[:,3,3]+=aG**2; Cg[:,4,4]+=aG**2      # (v0.3)
ca_=T.dra.values-fa-p_*Lra-Oa; cd_=T.ddec.values-fd-p_*Lde-Od      # position anomaly: Tycho - Gaia(back-propagated) - frame - parallax x leak
colt("pm_g_ra",T.pmra.values,f"Gaia {rel.upper()} proper motion, alpha* [mas/yr], as published"); colt("pm_g_dec",T.pmdec.values,"the same in declination")
colt("plx_gaia",T.parallax.values,"(v0.3.1) parallax of the Gaia counterpart as published [mas]: the value the leak-vector terms of sigma_*, corr_radec and the proper-motion covariances were evaluated at (parallax_gaia in their descriptions; NaN = no counterpart or no parallax, where 0 was used)")
colt("plx_gaia_error",T.parallax_error.values,"(v0.3.1) its published (formal, unscaled) error [mas]: the value in the dpm_g_tg_c_* / pm_tg_c_* leak-error term")
kGtm=cm.gaia_scale(par,T.phot_g_mean_mag.values); colt("gaia_k_mag",kGtm,"(v0.3) per-magnitude part of the Gaia covariance multiplier (model.json kG x kGb<bin>)"); colt("gaia_k_nss",np.where(nssT,float(par.get("kGn",1.0)),1.0),"(v0.3) NSS-origin part (model.json kGn for NSS-origin Gaia rows, else 1); the Gaia covariance used here is (gaia_k_mag x gaia_k_nss)^2 x formal")
for n,v in (("pm_g_c_aa",Cg[:,3,3]),("pm_g_c_ad",Cg[:,3,4]),("pm_g_c_dd",Cg[:,4,4])): colt(n,v,"calibrated covariance of the Gaia proper motion: gaia_k^2 x catalogue + aG^2 I [mas^2/yr^2]")
ca0,cd0=ca_,cd_; ca_=ca_+pTa; cd_=cd_+pTd
colt("dpm_g_tg_ra",ca_/Tpa,"proper-motion anomaly pm_g - pm_tg, alpha* [mas/yr] = (d_ra + persp_dra - frame_dra - Gaia parallax x plx_leak_ra) / (T_Gaia - epoch_ra): applies GAIA's parallax to the neglected-parallax term; perspective acceleration for rv_used INCLUDED (undo it by adding persp_included_pm_tg_ra)")
colt("dpm_g_tg_dec",cd_/Tpd,"the same in declination")
colt("pm_tg_ra",T.pmra.values-ca_/Tpa,"long-baseline proper motion Tycho-2 -> Gaia (pm_g - dpm_g_tg), alpha* [mas/yr]: Gaia position at its epoch minus the Tycho-2 position (frame removed, neglected parallax corrected with Gaia's parallax) over the baseline, to first order; at the Gaia epoch, perspective acceleration for rv_used INCLUDED: compare directly with pm_g"); colt("pm_tg_dec",T.pmdec.values-cd_/Tpd,"the same in declination")
colt("persp_included_pm_tg_ra",-pTa/Tpa,"perspective acceleration included in pm_tg_ra, for rv_used [mas/yr]; 0 where there is no radial velocity. SUBTRACT to undo it"); colt("persp_included_pm_tg_dec",-pTd/Tpd,"the same in declination")
sp2=T.parallax_error.values**2
# covariance of the anomaly: Tycho-2 (calibrated) + kG^2 Gaia propagated + frame + Gaia parallax through the leak, over the baselines
dta=cfg.REF_EPOCH-TO.epoch_ra.values; dtd=cfg.REF_EPOCH-TO.epoch_dec.values
gaa=Cg[:,0,0]+dta**2*Cg[:,3,3]-2*dta*Cg[:,0,3]; gdd=Cg[:,1,1]+dtd**2*Cg[:,4,4]-2*dtd*Cg[:,1,4]; gad=Cg[:,0,1]-dtd*Cg[:,0,4]-dta*Cg[:,3,1]+dta*dtd*Cg[:,3,4]
Vaa=svT**2*T.rv_sens_ra.values**2; Vdd=svT**2*T.rv_sens_dec.values**2; Vad=svT**2*T.rv_sens_ra.values*T.rv_sens_dec.values      # radial-velocity uncertainty
Aaa=sTa+gaa+vaa+sp2*Lra**2+Vaa; Add=sTd+gdd+vdd+sp2*Lde**2+Vdd; Aad=sTx+gad+vad+sp2*Lra*Lde+Vad
for n,v in (("dpm_g_tg_c_aa",Aaa/Tpa**2),("dpm_g_tg_c_ad",Aad/(Tpa*Tpd)),("dpm_g_tg_c_dd",Add/Tpd**2)): colt(n,v,"calibrated covariance of the anomaly [mas^2/yr^2]: (Tycho-2 sigma + gaia_k^2 x Gaia propagated + frame + Gaia parallax error x leak + radial-velocity uncertainty) over the baselines")
Ha=sTa+Cg[:,0,0]+vaa+sp2*Lra**2+Vaa; Hd=sTd+Cg[:,1,1]+vdd+sp2*Lde**2+Vdd; Hx=sTx+Cg[:,0,1]+vad+sp2*Lra*Lde+Vad
for n,v in (("pm_tg_c_aa",Ha/Tpa**2),("pm_tg_c_ad",Hx/(Tpa*Tpd)),("pm_tg_c_dd",Hd/Tpd**2)): colt(n,v,"calibrated covariance of pm_tg [mas^2/yr^2]")
for n,v in (("pm_tg_g_c_aa",Cg[:,0,3]/Tpa),("pm_tg_g_c_ad",Cg[:,0,4]/Tpa),("pm_tg_g_c_da",Cg[:,1,3]/Tpd),("pm_tg_g_c_dd",Cg[:,1,4]/Tpd)): colt(n,v,"covariance between pm_tg (first index) and pm_g (second) [mas^2/yr^2]")
dt_=Aaa*Add-Aad**2
colt("chi2_pm",(Add*ca_**2-2*Aad*ca_*cd_+Aaa*cd_**2)/dt_,"chi2 (2 dof) of dpm_g_tg in dpm_g_tg_c_*; same as the position-space chi2")
# p_core and p_null_emp of step 34 are for v_r = 0. Where the perspective term or its uncertainty moves chi2 by more than 1%, both are
# evaluated again here with the same model: mixture weights and scales of tycho_model.json, the null distribution of the star's class
# as the step function of chi2 that step 34 tabulated.
Sa,Sx,Sd=(TC[c].values for c in ("tot_c_aa","tot_c_ad","tot_c_dd")); q2=lambda a,x,b,u,v:(b*u*u-2*x*u*v+a*v*v)/(a*b-x*x)
u34,v34=ca0+fa-TC.frame_dra.values,cd0+fd-TC.frame_ddec.values      # with step 34's frame term (another colour proxy for the few rows without a Gaia colour)
c34=TC.chi2_pos.values; cnew=q2(Sa+Vaa,Sx+Vad,Sd+Vdd,u34+pTa,v34+pTd); pc_=TC.p_core.values.copy(); pn_=TC.p_null_emp.values.copy(); mv=np.isfinite(c34)&np.isfinite(cnew)&(np.abs(cnew-c34)>0.01*(1e-3+c34))
assert np.nanmax(np.abs(q2(Sa,Sx,Sd,u34,v34)-c34)/(1+c34))<1e-6,"step 34's residuals are not the v_r = 0 residuals of this step"
def tyc_pcore(k,a,x,b,u,v):
    e=np.r_[0.0,np.array(TM["companion_scales_mas_per_mas"])**2,0.0][:,None]*np.clip(np.nan_to_num(p_[k]),0,None)[None,:]**2; e[-1]=TM["junk_mas"]**2
    dd=(a+e)*(b+e)-x**2; lg_=-0.5*np.log(dd)-0.5*((b+e)*u**2-2*x*u*v+(a+e)*v**2)/dd+np.log(np.array(TM["w"]).T+1e-300)[:,TC.marker_class.values[k].astype(int)]
    lg_=np.exp(lg_-lg_.max(0)); keep=e<0.25*0.5*(a+b)[None,:]; keep[0]=True; return (lg_*keep).sum(0)/lg_.sum(0)
k=np.flatnonzero(mv); assert np.allclose(tyc_pcore(k,Sa[k],Sx[k],Sd[k],u34[k],v34[k]),pc_[k],atol=1e-6),"p_core of step 34 not reproduced"
pc_[k]=tyc_pcore(k,(Sa+Vaa)[k],(Sx+Vad)[k],(Sd+Vdd)[k],(u34+pTa)[k],(v34+pTd)[k])
for c_ in pd.unique(TC.null_class.dropna()):
    w_=np.flatnonzero((TC.null_class.values==c_)&np.isfinite(TC.p_null_emp.values)); w_=w_[np.argsort(c34[w_],kind="stable")]; j=np.flatnonzero(mv&(TC.null_class.values==c_)&np.isfinite(pn_))
    if len(j): pn_[j]=TC.p_null_emp.values[w_][np.clip(np.searchsorted(c34[w_],cnew[j]),0,len(w_)-1)]
print("Tycho-2 rows whose p_core and p_null_emp are re-evaluated with the perspective term:",len(k))
colt("p_core",pc_,"posterior probability, under the Tycho-2 mixture, that the entry is unperturbed at Tycho-2 precision: the core plus the companion components whose extra variance is below a quarter of the core variance (a calibration diagnostic, not a detection statistic)")
colt("marker_class",pd.array(TC.marker_class.values,dtype="Int64"),"class of the Gaia marker used for the mixture weights: RUWE < 1.2, 1.2-1.4, 1.4-2, 2-4, 4-10, > 10 (0..5); 6 = no RUWE")
colt("null_class",TC.null_class.values,"class of the empirical null distribution of chi2_pm (V_T range | hip/tyc | blend | bright_nb)")
colt("p_null_emp",pn_,"empirical false-alarm probability of chi2_pm: fraction of the held-out quiet reference stars of the same class with a larger chi2 (thresholds in model.json)")
# flags (TGCA-style): bit 1 blend (position flag D/P), 2 Hipparcos star with a non-standard solution (component, acceleration,
# orbital, VIM, stochastic) or inconsistent scan records, 4 no own Tycho-1 geometry (leak from neighbours), 8 bright neighbour,
# 16 more than one Gaia source within 3", 32 no five/six-parameter Gaia counterpart
hsn=h.set_index("hip").sn; hrc=O.set_index("hip").shift_max
compsol=TO.hip.notna().to_numpy()&((TO.hip.map(hsn).fillna(5).to_numpy()!=5)|~(TO.hip.map(hrc).fillna(0).to_numpy()<0.1))
fl=(blend>0)*1+compsol*2+(nohip&(TO.leak_source.values!="tycho1"))*4+(nbf>1)*8+(T.number_of_neighbours.fillna(1).values>1)*16+(~np.isfinite(T.dra.values))*32
colt("flags",fl.astype(np.int16),"bit flags: 1 blend (Tycho-2 position flag D or P), 2 Hipparcos star whose Hipparcos solution is not a plain single-star five-parameter one (use this Tycho-2 row instead; see early_epoch_use in hipparcos.parquet), 4 no own Tycho-1 geometry for the leak, 8 bright neighbour (neighbour_inflation > 1), 16 more than one Gaia source within 3 arcsec, 32 no five/six-parameter Gaia counterpart (no d_ra, d_dec)")
# the Tycho-2 row recommended for each Hipparcos star: the entry matched to the same Gaia source as the Hipparcos counterpart,
# else the brightest entry with a counterpart, else the brightest entry
hsrc=H.set_index("hip").source_id
cand=TO[TO.hip.notna()].assign(vt=T.vt_mag.values[TO.hip.notna().to_numpy()],same=lambda q:(q.source_id.astype("Int64")==q.hip.map(hsrc).astype("Int64")).fillna(False),has=lambda q:np.isfinite(q.d_ra))
cand=cand.sort_values(["hip","same","has","vt"],ascending=[True,False,False,True]); best=cand.drop_duplicates("hip")
TO["recommended_for_hip"]=TO.tyc.isin(best.tyc); DT["recommended_for_hip"]="True for the Tycho-2 entry of a Hipparcos star that hipparcos.parquet points to (tyc_recommended): one per Hipparcos number"
TO.attrs["rehearsal"]=cfg.C.get("rehearsal") or ""; TO.to_parquet(os.path.join(out,"tycho2.parquet")); tyc_n=len(TO); print("tycho2.parquet",tyc_n,"entries;",TO.source_id.notna().sum(),"with a counterpart;",np.isfinite(TO.d_ra).sum(),"with d_ra")

# ---- which early-epoch measurement each Hipparcos star should use (decision of the PI, 2026-12-01): Hipparcos only for plain
# single-star five-parameter solutions with consistent scan records and a Gaia counterpart; otherwise the Tycho-2 row
bt=best.set_index("hip"); H["tyc_recommended"]=H.hip.map(bt.tyc); DOC["tyc_recommended"]="Tycho-2 identifier of this star's recommended Tycho-2 row in tycho2.parquet (recommended_for_hip); empty if none"
tyok=H.hip.map(bt.has).fillna(False).astype(bool).values
hipok=(H.solution_type.values==5)&H.records_consistent.fillna(False).astype(bool).values&H.source_id.notna().to_numpy()&np.isfinite(H.d_ra.values)
use=np.where(hipok,"hipparcos",np.where(tyok,"tycho2","none")); H["early_epoch_use"]=use
DOC["early_epoch_use"]="which early-epoch measurement to use for this star: 'hipparcos' (plain single-star five-parameter solution, solution_type 5, consistent scan records, Gaia counterpart), 'tycho2' (any other Hipparcos solution type, inconsistent records or no Hipparcos-side counterpart: use the tycho2.parquet row tyc_recommended), 'none' (neither usable)"
H["early_epoch_use_code"]=np.select([use=="hipparcos",use=="tycho2"],[1,2],0).astype(np.int8); DOC["early_epoch_use_code"]="the same as an integer: 1 Hipparcos, 2 Tycho-2, 0 none"
H.attrs["rehearsal"]=cfg.C.get("rehearsal") or ""; H.to_parquet(os.path.join(out,"hipparcos.parquet")); print("hipparcos.parquet",len(H),"entries; early_epoch_use:",pd.Series(use).value_counts().to_dict())
nt=(H.hip.isin(TO.hip.dropna().astype(int))).sum(); print("Hipparcos stars with a Tycho-2 entry:",nt,"; of these with a usable recommended Tycho-2 row (d_ra):",int(tyok.sum()))

# ---------------- rotation vectors per bin (for the comparison with TGCA's Table 1) ----------------
# Convention: d = Hipparcos - Gaia; the frame term is f = M(alpha, delta) eps with  f_alpha* = -eps_x sin(d) cos(a) - eps_y sin(d) sin(a)
# + eps_z cos(d),  f_delta = eps_x sin(a) - eps_y cos(a)  (calib.rot_design). This is the orientation of the Gaia frame relative
# to the Hipparcos frame at J1991.25 in the convention of Lindegren et al. (2018, eq. 5; Gaia minus reference). If it is read as a
# spin of the Gaia proper-motion system, omega = -eps / (ref_epoch - 1991.25). Only the rotation(G, colour) part of the mean
# model enters (not the harmonics); each bin is the mean over the catalogue's Hipparcos stars in it, relative to G = 7-10
# (and, for the colour bins at 6 < G < 10, relative to BP-RP 0.2-1.5), with the covariance from the fit.
from frame_basis import basis as fbasis
nb_=len(cm.fb.GK)+len(cm.fb.CK)-1; beta_=np.array(F["beta"]); Gs=d.phot_g_mean_mag.values; Cs=d.bp_rp.values; okr=np.isfinite(Gs)&np.isfinite(Cs); Bst=fbasis(Gs[okr],Cs[okr]); Gs,Cs=Gs[okr],Cs[okr]
def rotvec(sel,ref):
    w=Bst[sel].mean(0)-Bst[ref].mean(0); out=[]
    for a in range(3):
        ia=slice(a*nb_,(a+1)*nb_); out.append((w@beta_[ia],np.sqrt(w@Cb[ia,ia]@w)))
    return out
rows=[]; refG=(Gs>=7)&(Gs<10)
for lo,hi in ((0,4),(4,5),(5,6),(6,7),(7,8),(8,9),(9,10),(10,11),(11,13)):
    k=(Gs>=lo)&(Gs<hi)
    if k.sum()<5: continue
    v=rotvec(k,refG); rows.append(dict(kind="G",bin=f"{lo}-{hi}",N=int(k.sum()),**{f"eps_{x}_mas":round(float(v[i][0]),4) for i,x in enumerate("xyz")},**{f"eps_{x}_err":round(float(v[i][1]),4) for i,x in enumerate("xyz")},
        **{f"omega_{x}_uas_yr":round(float(-1000*v[i][0]/cfg.T),2) for i,x in enumerate("xyz")},**{f"omega_{x}_err":round(float(1000*v[i][1]/cfg.T),2) for i,x in enumerate("xyz")}))
mid=(Gs>6)&(Gs<10); refC=mid&(Cs>=0.2)&(Cs<1.5)
for lo,hi in ((-1,0.2),(0.2,0.5),(0.5,0.8),(0.8,1.1),(1.1,1.5),(1.5,2.0),(2.0,5)):
    k=mid&(Cs>=lo)&(Cs<hi)
    if k.sum()<5: continue
    v=rotvec(k,refC); rows.append(dict(kind="BP-RP (6<G<10)",bin=f"{lo}-{hi}",N=int(k.sum()),**{f"eps_{x}_mas":round(float(v[i][0]),4) for i,x in enumerate("xyz")},**{f"eps_{x}_err":round(float(v[i][1]),4) for i,x in enumerate("xyz")},
        **{f"omega_{x}_uas_yr":round(float(-1000*v[i][0]/cfg.T),2) for i,x in enumerate("xyz")},**{f"omega_{x}_err":round(float(1000*v[i][1]/cfg.T),2) for i,x in enumerate("xyz")}))
RV=pd.DataFrame(rows); RV["omega_amplitude_uas_yr"]=np.round(np.sqrt(RV.omega_x_uas_yr**2+RV.omega_y_uas_yr**2+RV.omega_z_uas_yr**2),1); RV.to_csv(os.path.join(out,"rotation_vectors.csv"),index=False)
print("rotation vectors (relative to G 7-10; omega = -eps/T, Lindegren 2018 convention):"); print(RV[["kind","bin","N","omega_x_uas_yr","omega_y_uas_yr","omega_z_uas_yr","omega_x_err","omega_amplitude_uas_yr"]].to_string(index=False))

# ---------------- model, README, manifest ----------------
# (v0.3) parallax offset in both conventions (review 2026-12-02): the fitted offset is against the PUBLISHED Gaia parallaxes;
# with DR4's tentative_parallax_bias Z subtracted (corrected = parallax - Z) it is offset + <Z> (core-weighted over the calibration stars)
PLXCONV=dict(published_parallax=F["beta"][-1],note="parallax_offset_hip_minus_gaia (the catalogue default) is against the Gaia parallaxes AS PUBLISHED, and the catalogue's d_plx column uses them too: the default stays the published convention because the downstream pipeline (GaiaTempest) fits Gaia epoch astrometry with no parallax-bias correction")
zf="data/parallax_bias.parquet"
if os.path.exists(zf):
    zz=pd.read_parquet(zf).set_index("source_id").tentative_parallax_bias.reindex(S["d"].source_id.values).values; pcs=M.summary()["p_core"]; ok=np.isfinite(zz)
    zm=float(np.sum(pcs[ok]*zz[ok])/np.sum(pcs[ok])); PLXCONV.update(tentative_parallax_bias_subtracted=F["beta"][-1]+zm,mean_tentative_parallax_bias=zm,
      note2="with Z = tentative_parallax_bias subtracted from the Gaia parallaxes the offset is published-convention offset + <Z> (core-weighted mean over the calibration stars); the independent review's refit of step 25 with Z applied gave 0.0644 +- 0.0030 mas on DR4 v0.2 (runs/review_dr4/REVIEW.md); DPAC's own Hipparcos-based value is 0.063 +- 0.003 mas",review_refit_bias_subtracted=0.0644,review_refit_bias_subtracted_sigma=0.0030)
model=dict(release=rel,model_version=MODEL_VERSION,catalogue_version=ver,rehearsal=cfg.C.get("rehearsal"),ref_epoch=cfg.REF_EPOCH,fit=fit,options=o,N_calibration=F["N"],lnL=F["lnL"],scale_parameters={k:par.get(k,d0) for k,d0 in (("kH",1.0),("sA",0.0),("aH",0.0),("kG",1.0),("aG",0.0),("kGn",1.0),("kGb1",1.0),("kGb2",1.0),("kGb3",1.0),("kGb4",1.0),("kGb5",1.0))},
  scale_parameter_meaning=dict(kH="multiplier of the Hipparcos catalogue covariance (operator x unit weight^2)",sA="error floor per abscissa [mas], propagated through each star's operator",aH="isotropic position floor [mas]",kG="multiplier of the propagated Gaia covariance",
    aG="(v0.3) Gaia-side proper-motion floor [mas/yr]: adds aG^2 to each Gaia proper-motion variance, hence (aG x (T - t_star))^2 to the back-propagated position (column gaia_c_floor)",
    kGn="(v0.3) extra multiplier of kG for Gaia rows of NSS origin (1 = not fitted)",kGb1="(v0.3) kGb1..kGb5: per-magnitude factors of kG for G bins split at 6,7,8,9,10 (bin 0, G < 6, carries kG itself; 1 = not fitted)"),
  parallax_offset_hip_minus_gaia=F["beta"][-1],parallax_offset_conventions=PLXCONV,companion_scales_mas_per_mas=cm.SCALES.tolist(),junk_scale_mas=cm.JUNK,marker_class_edges=cm.MARKER_EDGES if markers else None,
  mixture_weights_by_class=F["w"],mixture_class_definition=("(v0.3) class = 2 x marker class + nss_origin (1 if the Gaia row's astrometry is of NSS origin: DR4 astrometry_origin nss_*, refilled with AGIS; DR3 non_single_star bit 1); marker class from marker_class_edges, last = no marker" if o.get("nsssplit")=="1" else "marker class from marker_class_edges; last = no marker"),parallax_outlier_fraction=F["pi"][1],mean_model=dict(kind=o["mean"],harmonic_degree=int(o["L"]),g_knots=cm.fb.GK.tolist(),colour_knots=cm.fb.CK.tolist(),colour_ref_index=cm.fb.CREF,names=names,beta=F["beta"],cov=Cb.tolist()),
  proxies=dict(G_minus_Hp_poly_in_BV=pG.tolist(),BPRP_poly_in_BV=pC.tolist()))
if has_pm:
    model["proper_motion_frame"]=dict(note="spin of the Hipparcos proper-motion system relative to the long-baseline motion [mas/yr]: rotation components piecewise-linear in G and colour, same knots as the position frame term; last coefficient unused",names=PF["beta_names"],beta=PF["beta"],cov=PF["beta_cov"])
    if os.path.exists("data/hip_pm_free.json"): model["proper_motion_check"]=dict(note="the two Hipparcos parameters fitted to the proper motions instead of taken from the position and parallax fit",**json.load(open("data/hip_pm_free.json"))["par"])
model["tycho2"]=dict(note="error model of the Tycho-2 observed positions (34_tycho_calibration.py): S = g^2 n^2 C_rot + a^2 I; C_rot = published ellipse rotated by 90 deg; g from 'par' (form 'kind'); n = bright-neighbour factor; companion mixture with weights by RUWE class",**{k:v for k,v in TM.items() if k not in ("seconds",)})
model["tycho2_parallax_leak"]=json.load(open("data/tycho_leak_model.json")) if os.path.exists("data/tycho_leak_model.json") else None
model["rotation_vectors"]=dict(convention="eps: orientation of the Gaia frame relative to the Hipparcos frame at J1991.25 (Lindegren et al. 2018 convention, Gaia minus reference), from the rotation(G, colour) part of the mean model; omega = -eps/(ref_epoch - 1991.25) [uas/yr]; relative to G 7-10 (colour bins: to BP-RP 0.2-1.5 at 6 < G < 10)",table=RV.to_dict(orient="records"))
json.dump(model,open(os.path.join(out,"model.json"),"w"))
def sha(p):
    hh=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<22),b""): hh.update(b)
    return hh.hexdigest()
try: commit=subprocess.run(["git","-C",cfg.REPO,"rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(); dirty=bool(subprocess.run(["git","-C",cfg.REPO,"status","--porcelain","--untracked-files=no"],capture_output=True,text=True).stdout.strip())
except Exception: commit,dirty="unknown",True
files=[f for f in ("hipparcos.parquet","tycho2.parquet","candidates.parquet","model.json") if os.path.exists(os.path.join(out,f))]
doi=cfg.CATALOGUE_DOI if ver==cfg.CATALOGUE_VERSION and not cfg.C.get("rehearsal") else None
json.dump(dict(release=rel,version=ver,doi=doi,rehearsal=cfg.C.get("rehearsal"),release_config={k:v for k,v in cfg.C.items() if k!="rehearsal"},config_override=cfg.OVERRIDDEN or None,route=os.environ.get("CAL_INPUT_ROUTE") or cfg.ROUTE or "tap",      # (v0.3.1) CAL_INPUT_ROUTE: where the Gaia rows of the work folder came from (step 30 itself reads only local products, so its CAL_ROUTE is not that)
built=datetime.datetime.utcnow().isoformat(timespec="seconds")+"Z",git_commit=commit,git_dirty=dirty,fit=fit,rows=dict(hipparcos=len(H),tycho2=tyc_n),sha256={f:sha(os.path.join(out,f)) for f in files}),open(os.path.join(out,"MANIFEST.json"),"w"),indent=1)
with open(os.path.join(out,"README.md"),"w") as f:
    f.write(f"# Hipparcos and Tycho-2 positions calibrated against Gaia {rel.upper()} ({ver})\n\nBuilt by `scripts/30_build_catalogue.py {fit} {ver}`; provenance in `MANIFEST.json`, fitted numbers in `model.json`.\n"
            +(f"Please cite https://doi.org/{doi} and the version. Licence of the catalogue files: CC-BY-NC-4.0.\n" if doi else "")
            +(f"**{cfg.C['rehearsal']}**\n\n" if cfg.C.get("rehearsal") else "")+
            f"Reference epoch of the Gaia release: J{cfg.REF_EPOCH}. Scale parameters: "+", ".join(f"{k} = {v:.4g}" for k,v in model["scale_parameters"].items())+".\n\n"
            +"Parallax offset (Hipparcos minus Gaia): "+", ".join(f"{k} = {v:.4f} mas" for k,v in PLXCONV.items() if isinstance(v,float))+". "+PLXCONV["note"]+".\n\n")
    f.write("## hipparcos.parquet\n\n| column | meaning |\n|---|---|\n| `hip` | Hipparcos number |\n"+"".join(f"| `{c}` | {DOC.get(c,'')} |\n" for c in H.columns if c!="hip"))
    if tyc_n: f.write("\n## tycho2.parquet\n\n| column | meaning |\n|---|---|\n| `tyc` | Tycho-2 identifier |\n"+"".join(f"| `{c}` | {DT.get(c,'')} |\n" for c in TO.columns if c!="tyc"))
    f.write("\n## candidates.parquet\n\nEvery Gaia source within the search radius of each Hipparcos entry (non-unique on purpose); `adopted` marks the counterpart used in `hipparcos.parquet`.\n")
print("written",out)

"""Held-out check of the frame rotation in (G, colour) cells (asked for in the TGCA comparison note, 2026-11-30).
The unified fit is repeated on half of the calibration stars (25_unified_fit.py final_half0 holdout=0: stars with an odd HIP
number; final_half1 holdout=1: even), and evaluated on the other half: in each (G, BP-RP) cell a residual rotation vector
d_eps is fitted to the held-out position residuals (core-weighted, calibrated core covariance), with chi2 against zero
(3 dof). A model that captures the rotation(G, colour) without overfitting gives chi2/dof ~ 1 over the cells.
Sign convention as in rotation_vectors.csv (30_build_catalogue.py): eps = orientation of Gaia relative to Hipparcos at
J1991.25 (Lindegren et al. 2018), omega = -eps/T.     Writes data/test_rotation_heldout_cells.csv."""
import os, sys, json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd
import calmodel as cm
from calib import rot_design
from scipy.stats import chi2 as chi2d
S0=cm.load_sample(); d0=S0["d"]
GB=[-9,5,6,7,8,9,10,11,20]; CBn=[-9,0.5,0.8,1.1,1.5,9]; rows=[]
for half in (0,1):
    fn=f"data/unified_final_half{half}.json"
    if not os.path.exists(fn): raise SystemExit(f"ERROR: {fn} missing (25_unified_fit.py final_half{half} active=kH,sA,kG markers=1 L=10 holdout={half})")
    F=json.load(open(fn)); ho=(d0.hip.values%2)==half
    S={k:(v[ho] if isinstance(v,np.ndarray) and len(v)==S0["N"] else v) for k,v in S0.items()}; S["d"]=d=d0[ho].reset_index(drop=True); S["N"]=len(d)
    X,_=cm.mean_design(d,F["options"]["mean"],int(F["options"]["L"])); cls,ncls=cm.classes(d,F["options"])
    M=cm.Model(S,X,cls,ncls,active=[]); M.par.update(F["par"]); M.w=np.array(F["w"]); M.pi=np.array(F["pi"]); M.beta=np.array(F["beta"]); s=M.summary()
    r=s["resid"][:,:2]; C=s["core_cov"][:,:2,:2]; pc=s["p_core"]; Ci=np.linalg.inv(C); M0,M1=rot_design(d.ra_p.values,d.dec_p.values); Mr=np.stack([M0,M1],1)   # (N,2,3)
    G=d.phot_g_mean_mag.values; c=d.bp_rp.values
    for i in range(len(GB)-1):
        for j in range(len(CBn)-1):
            k=(G>=GB[i])&(G<GB[i+1])&(c>=CBn[j])&(c<CBn[j+1])&(pc>0.5)
            if k.sum()<30: continue
            W=pc[k,None,None]*Ci[k]; Nm=np.einsum("nai,nab,nbj->ij",Mr[k],W,Mr[k]); b=np.einsum("nai,nab,nb->i",Mr[k],W,r[k]); Cv=np.linalg.inv(Nm); e=Cv@b; x2=float(e@Nm@e)
            rows.append(dict(half=half,G=f"{GB[i]}-{GB[i+1]}",bp_rp=f"{CBn[j]}-{CBn[j+1]}",N=int(k.sum()),**{f"deps_{a}_mas":float(e[q]) for q,a in enumerate("xyz")},**{f"deps_{a}_err":float(np.sqrt(Cv[q,q])) for q,a in enumerate("xyz")},
                 omega_amp_uas_yr=float(1000*np.linalg.norm(e)/cfg.T),chi2_3dof=x2,p=float(chi2d.sf(x2,3))))
T=pd.DataFrame(rows); T.to_csv("data/test_rotation_heldout_cells.csv",index=False); pd.set_option("display.width",250)
print(T[["half","G","bp_rp","N","deps_x_mas","deps_y_mas","deps_z_mas","deps_x_err","omega_amp_uas_yr","chi2_3dof","p"]].round(3).to_string(index=False))
tot=T.chi2_3dof.sum(); dof=3*len(T); print(f"held-out rotation in {len(T)} cells: chi2 = {tot:.1f} for {dof} dof (chi2/dof = {tot/dof:.2f}, p = {chi2d.sf(tot,dof):.3g}); cells with p < 0.01: {(T.p<0.01).sum()} (expected {0.01*len(T):.1f})")
for g,q in T.groupby("G",sort=False): print(f"  G {g}: chi2/dof {q.chi2_3dof.sum()/(3*len(q)):.2f} over {len(q)} colour cells, median |omega| {q.omega_amp_uas_yr.median():.1f} uas/yr")

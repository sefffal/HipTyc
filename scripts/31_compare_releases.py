"""Compare the catalogues built on two Gaia releases (e.g. dr3 dr4): which is more accurate, and is the calibration
consistent?  usage: 31_compare_releases.py A B [VERSION]   (A = the earlier release)
A and B are release names (catalogues/<release>/<VERSION>, VERSION default v0.2; "dr3:v0" picks a version per release) or
paths of catalogue directories. Output: <repo>/comparison/<A>_vs_<B>/, or CAL_COMPARISON_DIR.
Hipparcos is the same in both, so
  * the Hipparcos-side parameters (kH, per-abscissa floor) must agree between the two calibrations;
  * the per-star difference of the two residuals, (Hip - Gaia_A) - (Hip - Gaia_B), contains NO Hipparcos error: it is
    Gaia_B minus Gaia_A back-propagated to 1991, a test of the Gaia error scales alone. If B's data contain A's and both
    are efficient estimates, var(A - B) = var(A) - var(B).
Writes <repo>/comparison/<A>_vs_<B>/report.md and tables."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, json
REPO=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ver=sys.argv[3] if len(sys.argv)>3 else "v0.2"
def where(a):      # a catalogue directory, or release[:version]
    if os.path.exists(os.path.join(a,"model.json")): return os.path.abspath(a)
    r,_,v=a.partition(":"); return os.path.join(REPO,"catalogues",r,v or ver)
DA,DB=where(sys.argv[1]),where(sys.argv[2])
for D in (DA,DB):
    if not os.path.exists(os.path.join(D,"hipparcos.parquet")): raise SystemExit(f"ERROR: no catalogue at {D}")
A=pd.read_parquet(os.path.join(DA,"hipparcos.parquet")); B=pd.read_parquet(os.path.join(DB,"hipparcos.parquet")); MA=json.load(open(os.path.join(DA,"model.json"))); MB=json.load(open(os.path.join(DB,"model.json")))
ra,rb=MA["release"],MB["release"]; out=os.environ.get("CAL_COMPARISON_DIR") or os.path.join(REPO,"comparison",f"{ra}_vs_{rb}"); os.makedirs(out,exist_ok=True)
mad=lambda v:1.4826*np.nanmedian(np.abs(v-np.nanmedian(v))); L=[]; say=lambda *a:(print(*a),L.append(" ".join(str(x) for x in a)))
say(f"# Hipparcos calibration on Gaia {ra.upper()} and on Gaia {rb.upper()}\n\nCatalogues: `{DA}` and `{DB}`.\n")
say("## Fitted parameters\n\n| | "+ra.upper()+" | "+rb.upper()+" |\n|---|---|---|")
for k,lab in (("kH","Hipparcos covariance multiplier kH"),("sA","Hipparcos floor per abscissa sA [mas]"),("aH","isotropic Hipparcos floor aH [mas]"),("kG","Gaia covariance multiplier kG"),("aG","Gaia proper-motion floor aG [mas/yr] (v0.3)"),("kGn","kG factor for NSS-origin rows (v0.3)")):
    say(f"| {lab} | {MA['scale_parameters'].get(k,float('nan')):.3f} | {MB['scale_parameters'].get(k,float('nan')):.3f} |")
say(f"| parallax offset Hip - Gaia [mas] | {MA['parallax_offset_hip_minus_gaia']:.3f} | {MB['parallax_offset_hip_minus_gaia']:.3f} |")
say(f"| calibration stars | {MA['N_calibration']} | {MB['N_calibration']} |")
say(f"| core weight by marker class | {np.round([w[0] for w in MA['mixture_weights_by_class']],3).tolist()} | {np.round([w[0] for w in MB['mixture_weights_by_class']],3).tolist()} |")
if MA.get("tycho2") and MB.get("tycho2"):      # the Tycho-2 error model (catalogues from 2026-12-01 on)
    TA,TB=MA["tycho2"],MB["tycho2"]; say("\n## Tycho-2 error model\n\n| | "+ra.upper()+" | "+rb.upper()+" |\n|---|---|---|")
    for k in sorted(set(TA["par"])|set(TB["par"])): say(f"| {k} | {TA['par'].get(k,float('nan')):.3f} | {TB['par'].get(k,float('nan')):.3f} |")
    say(f"| core weight by RUWE class | {np.round([w[0] for w in TA['w']],3).tolist()} | {np.round([w[0] for w in TB['w']],3).tolist()} |")
    ca,cb=TA.get("correlated_error",{}),TB.get("correlated_error",{}); say(f"| correlated error [mas^2, deg] | {ca.get('amplitude_mas2',float('nan')):.2f}, {ca.get('scale_deg',float('nan')):.2f} | {cb.get('amplitude_mas2',float('nan')):.2f}, {cb.get('scale_deg',float('nan')):.2f} |")
    la,lb=MA.get("tycho2_parallax_leak") or {},MB.get("tycho2_parallax_leak") or {}; say(f"| leak slope (own Tycho-1, neighbours) | {la.get('k_own',float('nan')):.3f}, {la.get('k_neighbours',float('nan')):.3f} | {lb.get('k_own',float('nan')):.3f}, {lb.get('k_neighbours',float('nan')):.3f} |")
d=A.merge(B,on="hip",suffixes=("_a","_b")); d=d[d.in_calibration_a&d.in_calibration_b&np.isfinite(d.d_ra_a)&np.isfinite(d.d_ra_b)].reset_index(drop=True)
G=d.hp_mag_a.values; bins=((0,6),(6,7),(7,8),(8,9),(9,10),(10,14))
say(f"\n## Precision of the long-baseline constraint ({len(d)} calibration stars in both)\n\nMedian calibrated 1-sigma of the position difference at the Hipparcos epoch, and the proper-motion equivalent over the baseline.\n")
say("| Hp | N | Hipparcos part [mas] | total "+ra.upper()+" [mas] | total "+rb.upper()+" [mas] | "+ra.upper()+" [uas/yr] | "+rb.upper()+" [uas/yr] |\n|---|---|---|---|---|---|---|")
Ta,Tb=MA["ref_epoch"]-1991.25,MB["ref_epoch"]-1991.25; rows=[]
for lo,hi in bins:
    k=(G>=lo)&(G<hi); sh=np.sqrt(np.median((d.hip_c_aa_a+d.hip_c_dd_a)[k]/2)); sa=np.sqrt(np.median((d.tot_c_aa_a+d.tot_c_dd_a)[k]/2)); sb=np.sqrt(np.median((d.tot_c_aa_b+d.tot_c_dd_b)[k]/2))
    say(f"| {lo}-{hi} | {k.sum()} | {sh:.2f} | {sa:.2f} | {sb:.2f} | {1e3*sa/Ta:.0f} | {1e3*sb/Tb:.0f} |"); rows.append((lo,hi,k.sum(),sh,sa,sb))
pd.DataFrame(rows,columns=["hp_lo","hp_hi","N","sigma_hip","sigma_tot_a","sigma_tot_b"]).to_csv(os.path.join(out,"precision.csv"),index=False)
# the Gaia-only difference: Hipparcos cancels star by star (same datum, same t_star)
# (the catalogue's d_* carry no perspective term; the two baselines differ, so it must be added before differencing)
xa=d.d_ra_a+d.persp_dra_a-d.frame_dra_a-(d.d_ra_b+d.persp_dra_b-d.frame_dra_b); xd=d.d_dec_a+d.persp_ddec_a-d.frame_ddec_a-(d.d_dec_b+d.persp_ddec_b-d.frame_ddec_b)
ga_a,ga_b=d.tot_c_aa_a-d.hip_c_aa_a,d.tot_c_aa_b-d.hip_c_aa_b; gd_a,gd_b=d.tot_c_dd_a-d.hip_c_dd_a,d.tot_c_dd_b-d.hip_c_dd_b      # calibrated Gaia parts
say(f"\n## The Gaia-only difference: (Hip - {ra.upper()}) - (Hip - {rb.upper()}), frame terms removed\n\nNo Hipparcos error enters. Robust width of the difference normalised three ways (1 = that error model is right): "
    "`nested` var(A) - var(B) (B contains A's data), `independent` var(A) + var(B), and `A only`.\n")
say("| Hp | N | robust scatter [mas] | nested | independent | A only | fraction with p_core > 0.5 in both |\n|---|---|---|---|---|---|---|"); rows=[]
core=(d.p_core_a>0.5)&(d.p_core_b>0.5)
for lo,hi in bins:
    k=(G>=lo)&(G<hi)&core; n=(G>=lo)&(G<hi)
    w=[mad(np.r_[xa[k]/np.sqrt(v1[k]),xd[k]/np.sqrt(v2[k])]) for v1,v2 in ((np.clip(ga_a-ga_b,1e-6,None),np.clip(gd_a-gd_b,1e-6,None)),(ga_a+ga_b,gd_a+gd_b),(ga_a,gd_a))]
    sc=np.hypot(mad(xa[k]),mad(xd[k]))/np.sqrt(2); say(f"| {lo}-{hi} | {k.sum()} | {sc:.3f} | {w[0]:.2f} | {w[1]:.2f} | {w[2]:.2f} | {core[n].mean():.2f} |"); rows.append((lo,hi,k.sum(),sc,*w))
pd.DataFrame(rows,columns=["hp_lo","hp_hi","N","scatter_mas","z_nested","z_independent","z_a_only"]).to_csv(os.path.join(out,"gaia_only_difference.csv"),index=False)
# relative rotation of the two Gaia frames as the calibrations see it
say(f"\n## Frame terms\n\nMedian size of each frame term and of their difference (the relative rotation of the two Gaia frames over the baseline).\n\n| Hp | |frame| {ra.upper()} [mas] | |frame| {rb.upper()} [mas] | |difference| [mas] | as a spin [uas/yr] |\n|---|---|---|---|---|")
for lo,hi in bins:
    k=(G>=lo)&(G<hi); fa=np.hypot(d.frame_dra_a,d.frame_ddec_a)[k]; fb=np.hypot(d.frame_dra_b,d.frame_ddec_b)[k]; fd=np.hypot(d.frame_dra_a-d.frame_dra_b,d.frame_ddec_a-d.frame_ddec_b)[k]
    say(f"| {lo}-{hi} | {np.median(fa):.2f} | {np.median(fb):.2f} | {np.median(fd):.2f} | {1e3*np.median(fd)/Ta:.0f} |")
# agreement of the per-star outcome
from scipy.stats import spearmanr
k=np.isfinite(d.chi2_pos_a)&np.isfinite(d.chi2_pos_b)
say(f"\n## Star-by-star outcome\n\n- rank correlation of the position chi2: {spearmanr(d.chi2_pos_a[k],d.chi2_pos_b[k])[0]:.3f}; of p_core: {spearmanr(d.p_core_a[k],d.p_core_b[k])[0]:.3f}")
for thr in (11.83,):   # 3-sigma equivalent for 2 degrees of freedom
    a3,b3=d.chi2_pos_a>thr,d.chi2_pos_b>thr; say(f"- beyond the 3-sigma radius: {ra.upper()} {a3.mean():.3f}, {rb.upper()} {b3.mean():.3f}, both {(a3&b3).mean():.3f}, only {ra.upper()} {(a3&~b3).mean():.3f}, only {rb.upper()} {(~a3&b3).mean():.3f}")
say(f"- mean p_core: {ra.upper()} {d.p_core_a.mean():.3f}, {rb.upper()} {d.p_core_b.mean():.3f}; stars whose p_core moves by more than 0.5: {(np.abs(d.p_core_a-d.p_core_b)>0.5).mean():.3f}")
a3,b3=d.chi2_pos_a>11.83,d.chi2_pos_b>11.83
json.dump(dict(N=int(len(d)),rank_chi2=float(spearmanr(d.chi2_pos_a[k],d.chi2_pos_b[k])[0]),rank_pcore=float(spearmanr(d.p_core_a[k],d.p_core_b[k])[0]),frac3_a=float(a3.mean()),frac3_b=float(b3.mean()),frac3_both=float((a3&b3).mean()),
  pcore_moves=float((np.abs(d.p_core_a-d.p_core_b)>0.5).mean())),open(os.path.join(out,"summary.json"),"w"),indent=1)
open(os.path.join(out,"report.md"),"w").write("\n".join(L)+"\n"); print("written",out)

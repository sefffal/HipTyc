"""Gaia-internal evidence, per source, of the configured release only (no other catalogue is read).

1. data/accel_markers.parquet: the acceleration marker of every Hipparcos counterpart. It says, WITHOUT the 25-year
   baseline, how likely a star is to be perturbed, and sets the class of the companion-mixture weights (calmodel.classes).
   The statistic is the release's own RUWE of the AGIS solution, as a cube root of the unit-weight error variance,
       x = RUWE^(2/3)                                                        (Wilson-Hilferty cube root of RUWE^2)
   standardised empirically per magnitude bin (edges G = 4, 5, 6, 7, 8, 9, 10) with the median and the LOWER half-width (median minus 16th percentile;
   the upper side holds the signal): z_marker = (x - median) / (median - P16). The release's normalisation of RUWE
   (DR4 rescaled it) cancels in this standardisation. Sources without a RUWE (DR4: 5-parameter solutions; DR2) have no
   marker and form the last class. For DR4 the AGIS solution is the one in gaia_source for single stars and the
   all_source_astrometry refill for rows of NSS origin (tools/dr4_bright_sky/), so the marker is homogeneous over both.
   Chosen by held-out likelihood (2-fold by HIP parity, production model form, 2026-12-07) against the raw unit-weight
   error chi2_AL/(N - p) (also stored, as uwe), no marker, and, for DR3, the G23H UEVA significance; the bins at
   G = 4 and 5 gain 364 (DR3) and 22 (DR4) over edges starting at 6.
   Also stored: the release's RV-variability p-value where the release has one.
2. data/nss_origin.parquet: for every source of the bright-sky table, whether its astrometry in the release is of NSS
   origin (DR4: astrometry_origin nss_*, values refilled with AGIS; DR3: non_single_star bit 1; DR2: none). Mixture
   classes are split by it (nsssplit=1), and kGn multiplies the Gaia scale of those rows.
3. data/parallax_bias.parquet (DR4): tentative_parallax_bias per source, reported in model.json, never applied."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, pyarrow.parquet as pq
import gaia_fetch as gf
G_EDGES=[4,5,6,7,8,9,10]      # standardisation bins; 4 and 5 follow DR3's steep rise of RUWE for the brightest stars
if not os.path.exists(gf.BRIGHT): raise SystemExit(f"ERROR: {gf.BRIGHT} does not exist (02f_bright_flathub.py makes it; CAL_ROUTE=flathub or bulk)")
have=set(pq.read_schema(gf.BRIGHT).names)
need=["source_id","ruwe","astrometric_chi2_al","astrometric_n_good_obs_al","astrometric_params_solved","phot_g_mean_mag"]
lack=[c for c in need if c not in have]
if lack: raise SystemExit(f"ERROR: {gf.BRIGHT} lacks {lack}: rebuild it (remove it and re-run 02f) with this version of the pipeline")
opt=[c for c in ("rv_chisq_pvalue","non_single_star","astrometry_origin","tentative_parallax_bias") if c in have]
b=pd.read_parquet(gf.BRIGHT,columns=need+opt)

# ---- 2. NSS origin, all bright sources ----
if "astrometry_origin" in opt and b.astrometry_origin.notna().any():
    nss=b.astrometry_origin.fillna("").str.startswith("nss_").values; how="astrometry_origin nss_*"
elif "non_single_star" in opt and b.non_single_star.notna().any():
    nss=(np.nan_to_num(b.non_single_star.values).astype(int)&1)==1; how="non_single_star bit 1"
else: nss=np.zeros(len(b),bool); how="none (the release has no NSS solutions)"
pd.DataFrame(dict(source_id=b.source_id.values,nss_origin=nss)).to_parquet("data/nss_origin.parquet",index=False)
print(f"NSS origin ({how}): {nss.sum():,} of {len(b):,} bright sources",flush=True)
if "tentative_parallax_bias" in opt and b.tentative_parallax_bias.notna().any():
    b[["source_id","tentative_parallax_bias"]].to_parquet("data/parallax_bias.parquet",index=False); print("tentative_parallax_bias stored (not applied)")
elif os.path.exists("data/parallax_bias.parquet"): os.remove("data/parallax_bias.parquet")

# ---- 1. the marker, Hipparcos counterparts ----
m=pd.read_parquet("data/hip_dr3_residuals.parquet",columns=["hip","source_id"])
d=m.merge(b.drop(columns=[c for c in ("non_single_star","astrometry_origin","tentative_parallax_bias") if c in b]),on="source_id",how="left")
ps=d.astrometric_params_solved.values; p=np.where(ps==31,5.0,np.where(ps==95,6.0,np.where(ps==3,2.0,np.nan)))
d["uwe"]=d.astrometric_chi2_al.values/(d.astrometric_n_good_obs_al.values-p); x=np.cbrt(d.ruwe.values**2)
gb=np.digitize(d.phot_g_mean_mag.values,G_EDGES); z=np.full(len(d),np.nan); norm=[]
for k in range(len(G_EDGES)+1):
    s=(gb==k)&np.isfinite(x)
    if s.sum()<100: continue
    med=np.median(x[s]); w=med-np.percentile(x[s],15.87); z[s]=(x[s]-med)/w; norm.append((k,int(s.sum()),float(med),float(w)))
d["z_marker"]=z
for c in ("rv_chisq_pvalue",):
    if c not in d: d[c]=np.nan
d["nss_origin"]=d.source_id.isin(b.source_id.values[nss]).values
d[["hip","source_id","z_marker","uwe","ruwe","rv_chisq_pvalue","nss_origin"]].to_parquet("data/accel_markers.parquet",index=False)
print(len(d),"Hipparcos counterparts;",np.isfinite(z).sum(),"with a marker; normalisation per G bin (bin, N, median, lower width):",[(k,n,round(a,4),round(w,4)) for k,n,a,w in norm])
print("fraction above 1 / 3 / 10 / 30: "+" / ".join(f"{np.nanmean(z>c):.3f}" for c in (1,3,10,30)),"; NSS origin:",int(d.nss_origin.sum()))

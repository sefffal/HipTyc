"""Step 3 of 3. The G < 13.5 gaia_source cut (files/) with the astrometry of every NSS-origin row (astrometry_origin nss_*) replaced by
the source's own all_source_astrometry (ASA) row, which on the data is the AGIS 6-parameter solution
(astrometric_params 95, same source_id; winning_source_id_astro == source_id for all NSS rows; for AGIS-origin rows the
two tables agree exactly in every astrometric column). This is what DR3's gaia_source held for NSS stars.
Photometry, RV and positions-of-record stay from gaia_source. Provenance columns: astrometry_provenance
('gaia_source' | 'asa_agis_refill') and gs_astrometry_origin, gs_astrometric_params, gs_pmra, gs_pmdec, gs_parallax.
usage: python refill_agis.py <files dir> <asa dir> <out dir>; asserts, exits non-zero on the first failure."""
import os, sys, glob
import numpy as np, pandas as pd, pyarrow.dataset as ds
SRC, ASA, OUT = sys.argv[1:4]
COLS = ("ref_epoch ra dec parallax pmra pmdec ra_error dec_error parallax_error pmra_error pmdec_error ra_dec_corr "
        "ra_parallax_corr ra_pmra_corr ra_pmdec_corr dec_parallax_corr dec_pmra_corr dec_pmdec_corr parallax_pmra_corr "
        "parallax_pmdec_corr pmra_pmdec_corr astrometric_params ruwe astrometric_excess_noise astrometric_n_good_obs_al "
        "visibility_periods_used ipd_frac_multi_peak ipd_gof_harmonic_amplitude nu_eff_used_in_astrometry pseudocolour "
        "tentative_parallax_bias astrometric_chi2_al astrometric_gof_al").split()
def fail(msg): print("ASSERTION FAILED:", msg, flush=True); sys.exit(1)
asa = ds.dataset(ASA, format="parquet").to_table(columns=["source_id", "astro_pipeline"] + COLS).to_pandas().set_index("source_id")
if asa.index.duplicated().any(): fail("duplicate source_id in ASA cut")
os.makedirs(OUT, exist_ok=True); tot = dict(rows=0, nss=0, refilled=0)
for f in sorted(glob.glob(os.path.join(SRC, "*.parquet"))):
    d = pd.read_parquet(f); n0 = len(d)
    nss = d.astrometry_origin.fillna("").str.startswith("nss_").values
    for c in ("astrometry_origin", "astrometric_params", "pmra", "pmdec", "parallax"): d["gs_" + c] = d[c]
    d["astrometry_provenance"] = "gaia_source"
    if nss.any():
        a = asa.reindex(d.source_id.values[nss])
        if a.ra.isna().any(): fail(f"{f}: {int(a.ra.isna().sum())} NSS-origin rows have no ASA row")
        if not (a.astrometric_params.values == 95).all(): fail(f"{f}: ASA rows of NSS sources are not all 6-parameter: {np.unique(a.astrometric_params.values)}")
        if (a.ref_epoch.values != 2017.5).any(): fail(f"{f}: ASA ref_epoch not 2017.5")
        for c in COLS:
            v = d[c].values.astype("float64"); v[nss] = a[c].values.astype("float64"); d[c] = v   # float64: what the bulk reader casts to anyway
        d.loc[nss, "astrometry_provenance"] = "asa_agis_refill"
        if d.loc[nss, ["pmra", "pmdec", "parallax"]].isna().any().any(): fail(f"{f}: refilled rows still lack pm/parallax")
    tot["rows"] += n0; tot["nss"] += int(nss.sum()); tot["refilled"] += int((d.astrometry_provenance == "asa_agis_refill").sum())
    if len(d) != n0: fail(f"{f}: row count changed")
    d.to_parquet(os.path.join(OUT, os.path.basename(f)), index=False)
print("refill:", tot, flush=True)
if tot["rows"] != 11125277: fail(f"total rows {tot['rows']} != 11,125,277 (ESA COUNT and bulk cut)")
if tot["refilled"] != tot["nss"]: fail("not every NSS-origin row was refilled")
print("REFILL OK", flush=True)

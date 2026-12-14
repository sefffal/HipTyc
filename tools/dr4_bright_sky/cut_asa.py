"""Step 2 of 3: the all_source_astrometry (ASA) rows of every source in the G < 13.5 gaia_source cut (output of step 1),
so that sources whose gaia_source astrometry comes from an NSS solution can be given their AGIS solution (step 3). usage: python -P cut_asa.py <AllSourceAstrometry dir> <bright cut dir> <out dir> <processes>"""
import os, sys, glob, time
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow.dataset as ds
from multiprocessing import Pool
SRC, BR, OUT, NP = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
COLS = ["source_id","solution_id","astro_pipeline","in_gaia_source","quality_flag","unreliable_astrometry","duplicated_source","ref_epoch","ra","dec","parallax","pmra","pmdec","ra_error","dec_error","parallax_error","pmra_error","pmdec_error","ra_dec_corr","ra_parallax_corr","ra_pmra_corr","ra_pmdec_corr","dec_parallax_corr","dec_pmra_corr","dec_pmdec_corr","parallax_pmra_corr","parallax_pmdec_corr","pmra_pmdec_corr","astrometric_params","ruwe","astrometric_excess_noise","astrometric_chi2_al","astrometric_gof_al","astrometric_n_good_obs_al","visibility_periods_used","ipd_frac_multi_peak","ipd_gof_harmonic_amplitude","nu_eff_used_in_astrometry","pseudocolour","tentative_parallax_bias","raw_g_mean_mag"]
IDS = None
def init():
    global IDS; IDS = ds.dataset(BR, format="parquet").to_table(columns=["source_id"])["source_id"]
def one(reg):
    name = os.path.basename(reg); out = os.path.join(OUT, name + ".parquet"); parts = []; n = 0
    for f in sorted(glob.glob(os.path.join(reg, "**", "*.parquet"), recursive=True)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=500_000, columns=COLS):
            n += b.num_rows; t = pa.Table.from_batches([b]); t = t.filter(pc.is_in(t["source_id"], value_set=IDS))
            if t.num_rows: parts.append(t)
    t = pa.concat_tables(parts) if parts else None
    if t is not None: pq.write_table(t.replace_schema_metadata(None), out + ".tmp"); os.replace(out + ".tmp", out)
    return name, n, 0 if t is None else t.num_rows
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); regs = sorted(glob.glob(os.path.join(SRC, "data", "region=*")))
    with Pool(NP, initializer=init) as p: rows = list(p.imap_unordered(one, regs))
    with open(os.path.join(OUT, "_asa_counts.csv"), "w") as f:
        f.write("region,rows_read,rows_kept\n"); [f.write(",".join(map(str, r)) + "\n") for r in sorted(rows)]
    print("done", len(rows), "regions", sum(r[1] for r in rows), "read", sum(r[2] for r in rows), "kept", round(time.time() - t0), "s", flush=True)

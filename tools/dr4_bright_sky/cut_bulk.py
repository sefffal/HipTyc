"""Step 1 of 3: cut the bright sky (phot_g_mean_mag < 13.5) from the DR4 bulk gaia_source Parquet files (ESA region
layout: <GaiaSource dir>/data/region=*/...) into one small Parquet file per region, with the columns in cols.txt (DR4
names: everything the calibration reads plus a few DR4 quality columns). 2.0e9 rows read; 11,125,277 kept. Took 13 s
on one 192-core node.
usage: python -P cut_bulk.py <GaiaSource dir> <out dir> <cols.txt> <processes>
Writes <out>/region=<name>.parquet and <out>/counts.csv (region, files, rows read, rows kept)."""
import os, sys, glob, time
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from multiprocessing import Pool
SRC, OUT, COLS, NP = sys.argv[1], sys.argv[2], open(sys.argv[3]).read().strip().split(","), int(sys.argv[4])

def one(reg):
    name = os.path.basename(reg); out = os.path.join(OUT, name + ".parquet")
    files = sorted(glob.glob(os.path.join(reg, "**", "*.parquet"), recursive=True))
    nread = 0; parts = []
    for f in files:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=500_000, columns=COLS):
            nread += b.num_rows; t = pa.Table.from_batches([b])
            t = t.filter(pc.fill_null(pc.less(t["phot_g_mean_mag"], 13.5), False))
            if t.num_rows: parts.append(t)
    t = pa.concat_tables(parts) if parts else pq.read_schema(files[0]).empty_table().select(COLS)
    pq.write_table(t.replace_schema_metadata(None), out + ".tmp"); os.replace(out + ".tmp", out)
    return name, len(files), nread, t.num_rows

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    regs = sorted(glob.glob(os.path.join(SRC, "data", "region=*")))
    print(len(regs), "regions", flush=True)
    rows = []
    with Pool(NP) as p:
        for i, r in enumerate(p.imap_unordered(one, regs)):
            rows.append(r)
            if i % 100 == 0: print(i, r, round(time.time() - t0), "s", flush=True)
    with open(os.path.join(OUT, "counts.csv"), "w") as f:
        f.write("region,files,rows_read,rows_kept\n")
        for r in sorted(rows): f.write(",".join(map(str, r)) + "\n")
    print("done", len(rows), "regions", sum(r[2] for r in rows), "rows read", sum(r[3] for r in rows), "kept", round(time.time() - t0), "s", flush=True)

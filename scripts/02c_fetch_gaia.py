"""Raw gaia_source rows of the configured release for every candidate source_id.
Route: the local bright-sky table (CAL_ROUTE=flathub, or bulk with CAL_BULK_DIR: no network), else sync TAP by source_id
(default) or a cut of the bulk files on ESA's server (CAL_ROUTE=bulk). No table upload. The reference epoch of the rows
is checked against the configuration."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import pandas as pd, time
import gaia_fetch as gf
inp,out=(sys.argv+["data/candidates_union.csv","data/dr3_candidates.parquet"])[1:3]
ids=pd.read_csv(inp).source_id.drop_duplicates().values; t0=time.time()
d=gf.rows_for_ids(ids,threads=int(os.environ.get("BULK_THREADS",8)) if os.environ.get("CAL_ROUTE")=="bulk" else 4)
if not len(d): raise SystemExit("ERROR: no gaia_source rows for the candidates")
gf.check_ref_epoch(d.ref_epoch.values,"candidate rows")
d.to_parquet(out); print(cfg.RELEASE,len(ids),"ids ->",len(d),"rows in",round(time.time()-t0),"s")

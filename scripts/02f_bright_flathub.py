"""The bright-sky table of the configured release, data/gaia_bright.parquet: every source brighter than GMAX (default 13.5).
  CAL_ROUTE=flathub                    pulled from FlatHUB (Flatiron Institute)
  CAL_ROUTE=bulk CAL_BULK_DIR=<dir>    cut from bulk gaia_source files that are already on disk (no network)
With this table the pipeline needs neither TAP nor any cross-match table of the release: 02a seeds the Hipparcos
candidates by position, 02c and 06 take their rows from it, and 06 matches Tycho-2 by position. Named 02f but run FIRST
among the 02 steps. The reference epoch and the magnitude limit of what was fetched are checked before the table is kept."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import time, shutil, gaia_fetch as gf
if cfg.have(gf.BRIGHT): print(gf.BRIGHT,"present - skipping"); raise SystemExit(0)
gmax=float(os.environ.get("GMAX",13.5)); t0=time.time()
if cfg.ROUTE=="bulk":
    if not cfg.BULK_DIR: raise SystemExit("ERROR: CAL_ROUTE=bulk needs CAL_BULK_DIR=<directory of bulk gaia_source files> to build the bright-sky table")
    cache="data/bulk_bright_cache"; src=f"bulk files in {cfg.BULK_DIR}"; expect=None
    files=gf.bulk_bright_local(cfg.BULK_DIR,gmax,procs=int(os.environ.get("BULK_THREADS",8)),cache=cache,partial=bool(os.environ.get("CAL_BULK_PARTIAL")))
else:
    cache="data/flathub_cache"; src=f"FlatHUB catalogue {cfg.C['flathub']}"
    files,expect=gf.flathub_bright(gmax,threads=int(os.environ.get("FLATHUB_THREADS",8)),cache=cache)
n=gf.assemble_bright(files,gf.BRIGHT,gmax,expect); shutil.rmtree(cache)      # the per-strip / per-file cache only makes the step resumable
print(cfg.RELEASE,n,"sources brighter than",gmax,"from",src,"in",round(time.time()-t0),"s; ref_epoch",cfg.REF_EPOCH)

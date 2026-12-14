"""Tycho-1 (ESA 1997, VizieR I/239 tyc_main.dat, 1,058,332 entries) into the static cache: the five-parameter star-mapper
solutions with errors and correlations, from which each Tycho-2 star's own parallax leak follows (27_tycho_parallax_geometry.py).
Fetched once from CDS (cdsarc, then the VizieR mirror at CfA); static/tycho1_main.parquet. Not needed on release day."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, requests, io
out=os.path.join(cfg.STATIC,"tycho1_main.parquet")
if os.path.exists(out): print(out,"present - skipping"); raise SystemExit(0)
src=os.environ.get("TYCHO1_DAT")
if src: raw=open(src,"rb").read()
else:
    raw=None
    for u in ("https://cdsarc.cds.unistra.fr/ftp/cats/I/239/tyc_main.dat","https://cdsarc.u-strasbg.fr/ftp/cats/I/239/tyc_main.dat","https://vizier.cfa.harvard.edu/ftp/cats/I/239/tyc_main.dat"):
        try:
            r=requests.get(u,timeout=3600)
            if r.status_code==200 and len(r.content)>3e8: raw=r.content; print("fetched",u); break
        except Exception as e: print(u,type(e).__name__)
    if raw is None: raise SystemExit("ERROR: could not fetch I/239/tyc_main.dat (set TYCHO1_DAT=<local copy>)")
# byte ranges from the ReadMe of I/239 (1-based, inclusive)
F=dict(tyc=(3,14),proxy=(16,16),ra=(52,63),dec=(65,76),plx=(80,86),pmra=(88,95),pmdec=(97,104),e_ra=(106,111),e_dec=(113,118),e_plx=(120,125),
  e_pmra=(127,132),e_pmdec=(134,139),c_de_ra=(141,145),c_plx_ra=(147,151),c_plx_de=(153,157),c_pmra_ra=(159,163),c_pmra_de=(165,169),c_pmra_plx=(171,175),
  c_pmde_ra=(177,181),c_pmde_de=(183,187),c_pmde_plx=(189,193),c_pmde_pmra=(195,199),nastro=(201,203),f2=(205,209),hip=(211,216),bt=(218,223),vt=(231,236),
  q=(261,261),source=(268,268),multflag=(296,296))
d=pd.read_fwf(io.BytesIO(raw),colspecs=[(a-1,b) for a,b in F.values()],names=list(F),header=None,dtype=str)
for c in d.columns:
    if c not in ("tyc","proxy","source","multflag"): d[c]=pd.to_numeric(d[c],errors="coerce")
p=d.tyc.str.split(expand=True).astype(int); d["id"]=p[0].astype(str)+"-"+p[1].astype(str)+"-"+p[2].astype(str)
print(len(d),"entries;",d.e_plx.notna().sum(),"with a parallax error;",d.hip.notna().sum(),"with a HIP number")
if len(d)!=1058332: raise SystemExit(f"ERROR: {len(d)} rows, expected 1,058,332")
d.drop(columns=["tyc"]).to_parquet(out); print("written",out)

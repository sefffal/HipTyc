"""Download / build every release-independent input once, into the static cache (cfg.STATIC).
On release day only Gaia rows of the new release are fetched. Safe to re-run: existing files are kept.
  hip1.csv, hip2.csv        Hipparcos 1997 and 2007 main catalogues
  tycho2_full.parquet       Tycho-2 (observed positions, epochs, errors, flags, photometry), 2.5M rows
  tycho2_hip.csv            Tycho-2 rows carrying a HIP number
  iad2_*.parquet, hip2_operators.parquet   parsed scan records and operators (built by 03/04, then moved here)
  candidates_union_dr3.csv, tycho_dr3_ids.parquet   DR3-side id lists, used to seed a later release through its
                                                    DR3 neighbourhood table"""
import os, sys, shutil; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, glob
import gaia_fetch as gf
S=cfg.STATIC; os.makedirs(S,exist_ok=True); P=lambda f: os.path.join(S,f)
for tab,f in (("public.hipparcos_newreduction","hip2.csv"),("public.hipparcos","hip1.csv")):
    if not os.path.exists(P(f)):
        if os.path.exists("data/"+f) and not os.path.islink("data/"+f): shutil.copy("data/"+f,P(f))
        else: gf.tap(f"select * from {tab}").to_csv(P(f),index=False)
    print(f,"ok",flush=True)
if not os.path.exists(P("tycho2_full.parquet")):
    cols="*"   # an explicit column list makes the archive fail with HTTP 500 on this table
    parts=[]   # sliced by right ascension (filtering on tyc1 also fails on this table)
    for a in range(0,360,10):
        d=gf.tap(f"select {cols} from public.tycho2 where ra>={a} and ra<{a+10}")
        if d is None: raise RuntimeError("Tycho-2 download failed")
        parts.append(d); print("tycho2 ra",a,len(d),flush=True)
    t=pd.concat(parts,ignore_index=True); t.to_parquet(P("tycho2_full.parquet")); print("tycho2_full",len(t))
if not os.path.exists(P("tycho2_hip.csv")):
    t=pd.read_parquet(P("tycho2_full.parquet")); t[t.hip.notna()].to_csv(P("tycho2_hip.csv"),index=False)
for f in ("iad2_header.parquet","iad2_abscissae.parquet","hip2_operators.parquet"):
    if not os.path.exists(P(f)) and os.path.exists("data/"+f) and not os.path.islink("data/"+f): shutil.move("data/"+f,P(f)); os.symlink(os.path.relpath(P(f),"data"),"data/"+f)
# DR3-side id lists (only meaningful when they were built on DR3)
if cfg.RELEASE=="dr3":
    if os.path.exists("data/candidates_union.csv") and not os.path.exists(P("candidates_union_dr3.csv")): shutil.copy("data/candidates_union.csv",P("candidates_union_dr3.csv"))
    if os.path.exists("data/tycho_gaia_ids.parquet") and not os.path.exists(P("tycho_dr3_ids.parquet")): shutil.copy("data/tycho_gaia_ids.parquet",P("tycho_dr3_ids.parquet"))
print({f:(os.path.getsize(P(f))>>20,"MB") for f in sorted(os.listdir(S))})

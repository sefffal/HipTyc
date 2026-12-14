"""Candidate counterparts of every Hipparcos-2 entry in the configured Gaia release (non-unique on purpose).
Sources, in order, each tolerated to be absent:
  1. local positional seed (02a: FlatHUB bright-sky table of the release, or the G23H catalogue for DR3)
  2. the archive's Hipparcos-2 neighbourhood table for this release
  3. HGCA EDR3 ids (DR3 only); the G23H joint catalogue's DR2 counterparts (DR2 only)
  4. the DR3 candidate list mapped through this release's DR3 neighbourhood table (later releases)
  5. position re-seed: a 6-arcsec cone around the Hipparcos position propagated to the release epoch, for every
     Hipparcos entry that still has no candidate (ALL entries if 2 and 4 are unavailable: ~118k cones, several hours)."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd
import gaia_fetch as gf
parts=[]
if os.path.exists("data/candidates_local.csv"):
    parts.append(pd.read_csv("data/candidates_local.csv")[["hip","source_id"]].assign(src="local"))
t=cfg.C.get("hip_neighbourhood")
if gf.table_exists(t):
    n=gf.tap(f"select original_ext_source_id as hip, source_id from {t}"); parts.append(n.assign(src="gaia_nbhd")); print("neighbourhood table:",len(n),flush=True)
else: print("no Hipparcos neighbourhood table for",cfg.RELEASE,"(none configured)" if not t else f"({t} not found at {cfg.TAP_SYNC})",flush=True)
if cfg.RELEASE=="dr3":
    hf=os.environ.get("HGCA_FITS","")      # optional: HGCA vEDR3 ids as extra candidates
    if os.path.exists(hf):
        from astropy.table import Table
        hg=Table.read(hf).to_pandas(); parts.append(pd.DataFrame(dict(hip=hg["hip_id"].astype(int),source_id=hg["gaia_source_id"].astype(np.int64),src="hgca")))
else:
    prev=os.path.join(cfg.STATIC,"candidates_union_dr3.csv")
    if os.path.exists(prev):
        p=pd.read_csv(prev); mp=gf.map_prev_ids(p.source_id.values)
        if mp is not None:
            parts.append(p.rename(columns=dict(source_id="prev_source_id")).merge(mp,on="prev_source_id")[["hip","source_id"]].assign(src="dr3_map")); print("mapped from DR3:",len(parts[-1]),flush=True)
        else: print("no DR3 neighbourhood table: falling back to position re-seed",flush=True)
if cfg.RELEASE=="dr2":      # the G23H joint catalogue carries the DR2 counterpart of its Hipparcos stars
    A=os.environ.get("G23H_ARROW","")
    if os.path.exists(A):
        import pyarrow as pa, pyarrow.ipc as ipc
        t=ipc.open_file(pa.memory_map(A)).read_all().select(["hip_id","source_id_dr2"]).to_pandas().dropna()
        parts.append(pd.DataFrame(dict(hip=t.hip_id.astype(int),source_id=t.source_id_dr2.astype(np.int64),src="g23h"))); print("G23H DR2 ids:",len(t),flush=True)
h=pd.read_csv("data/hip2.csv"); dt=cfg.T
h["ra"]=(h.ra+h.pm_ra*dt/3.6e6/np.cos(np.radians(h.dec)))%360; h["dec"]=(h.dec+h.pm_de*dt/3.6e6).clip(-90,90)
allc=pd.concat(parts) if parts else pd.DataFrame(columns=["hip","source_id","src"])
miss=h[~h.hip.isin(allc.hip)].rename(columns=dict(hip="key"))[["key","ra","dec"]]
if os.path.exists(gf.BRIGHT):      # the local bright-sky table has already been searched by position (02a): a cone would find nothing new
    print(len(miss),"Hipparcos entries have no source within 4 arcsec in the bright-sky table (no cone search: it would find nothing new)",flush=True); miss=miss.iloc[:0]
print("position re-seed for",len(miss),"entries",flush=True)
c,bad=gf.cone_ids(miss,threads=int(os.environ.get("CONE_THREADS",8)))
print("cone failures",len(bad))
if len(c): allc=pd.concat([allc,c.rename(columns=dict(key="hip")).assign(src="cone")])
allc["source_id"]=allc.source_id.astype(np.int64)
allc=allc.groupby(["hip","source_id"]).src.agg(lambda s:"+".join(sorted(set(s)))).reset_index()
if not len(allc): raise SystemExit("ERROR: no candidate counterparts at all - check the bright-sky table and the reference epoch")
allc.to_csv("data/candidates_union.csv",index=False)
print(len(allc),allc.hip.nunique(),allc.src.value_counts().to_string())

"""Candidate Gaia counterparts for every Hipparcos-2 entry, found locally.
Hip2 positions (J1991.25) are propagated linearly to the release epoch with the Hip2 proper motion and matched within
4 arcsec to a local table of bright sources: the bright-sky table of the release pulled from FlatHUB (02f), or, for DR3
without it, the G23H joint catalogue (18M bright DR3 sources).
Only (hip, source_id, sep, G) are kept; raw DR3 rows are fetched by source_id in 02b."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.ipc as ipc
from scipy.spatial import cKDTree
import gaia_fetch as gf
A=os.environ.get("G23H_ARROW","")      # optional: the G23H joint catalogue (DR3 only, when there is no bright-sky table)
if cfg.LOCAL_ROUTE and not os.path.exists(gf.BRIGHT): raise SystemExit(f"ERROR: CAL_ROUTE={cfg.ROUTE} but {gf.BRIGHT} does not exist (02f_bright_flathub.py makes it)")
if os.path.exists(gf.BRIGHT):         # any release: the bright-sky table pulled from FlatHUB (02f)
    t=pd.read_parquet(gf.BRIGHT,columns=["source_id","ra","dec","phot_g_mean_mag"]).rename(columns=dict(source_id="gaia_source_id",phot_g_mean_mag="phot_g_mean_mag_dr3")); t["hip_id"]=np.nan
elif cfg.RELEASE=="dr3" and os.path.exists(A):
    t=ipc.open_file(pa.memory_map(A)).read_all().select(["gaia_source_id","ra","dec","phot_g_mean_mag_dr3","hip_id"]).to_pandas()
else: print("no local table of bright sources for",cfg.RELEASE,"- skipping"); raise SystemExit(0)
print(len(t), t.phot_g_mean_mag_dr3.describe().to_string())
def uv(ra,dec):
    ra=np.radians(ra);dec=np.radians(dec);return np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
tree=cKDTree(uv(t.ra.values,t.dec.values))
h=pd.read_csv("data/hip2.csv"); dt=cfg.T
dec=h.dec+h.pm_de*dt/3.6e6; ra=h.ra+h.pm_ra*dt/3.6e6/np.cos(np.radians(h.dec))
r=np.radians(4/3600)
idx=tree.query_ball_point(uv(ra.values,dec.values),r)
rows=[]
X=uv(ra.values,dec.values); U=tree.data
for i,ii in enumerate(idx):
    for j in ii:
        rows.append((h.hip.values[i],t.gaia_source_id.values[j],np.degrees(np.arccos(min(1,X[i]@U[j])))*3600,t.phot_g_mean_mag_dr3.values[j],t.hip_id.values[j]))
c=pd.DataFrame(rows,columns=["hip","source_id","sep16","g","hgca_hip"])
c.to_csv("data/candidates_local.csv",index=False)
print("candidates",len(c),"hip with >=1",c.hip.nunique(),"of",len(h))
hg=t[np.isfinite(t.hip_id)]; print("HGCA-matched rows in joint catalogue",len(hg))
m=c[c.hip==c.hgca_hip]; print("HGCA pairs recovered among candidates",len(m))

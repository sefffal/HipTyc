"""Tycho-2 (static cache) joined to gaia_source rows of the configured release.
Id list: this release's Tycho-2 best-neighbour table if it exists; otherwise a positional match against the bright-sky
table pulled from FlatHUB (02f); otherwise the DR3 id list mapped through the DR3 neighbourhood table. Rows: sync TAP by source_id, or the bulk files (CAL_ROUTE=bulk). Output data/tycho_gaia.parquet."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, time
import gaia_fetch as gf
# Tycho-2's own ra/dec (J2000 mean position, built with its catalogue proper motion) are renamed: they are never used, and
# left as they were they collide with Gaia's ra/dec in the join below (which is what stopped 10_tycho_dr3.py on 2026-11-19).
tyc=pd.read_parquet("data/tycho2_full.parquet").rename(columns=dict(pm_ra="pm_ra_t2",pm_de="pm_de_t2",e_pm_ra="e_pm_ra_t2",e_pm_de="e_pm_de_t2",ra="ra_j2000_t2",dec="dec_j2000_t2"))
t0=time.time(); bn=cfg.C.get("tycho_best_neighbour")
if os.path.exists("data/tycho_gaia_ids.parquet"): ids=pd.read_parquet("data/tycho_gaia_ids.parquet"); print("id list: reusing data/tycho_gaia_ids.parquet",flush=True)
elif gf.table_exists(bn):
    parts=[]; e=cfg.C["tycho_ext_id"]; edges=np.linspace(0,2**63-1,25).astype(np.int64)
    for a,b in zip(edges[:-1],edges[1:]):
        d=gf.tap(f"select {e} as id, source_id, number_of_neighbours, angular_distance from {bn} where source_id>={a} and source_id<{b}")
        if d is None: raise RuntimeError("best-neighbour download failed")
        parts.append(d); print("ids",len(d),flush=True)
    ids=pd.concat(parts,ignore_index=True); ids.to_parquet("data/tycho_gaia_ids.parquet")
elif os.path.exists(gf.BRIGHT):
    # no best-neighbour table: match by position against the bright-sky table of the release (02f). Gaia is propagated
    # to J1991.5 (proper motion where it has one), each Tycho-2 entry takes the nearest source within 2 arcsec, and
    # number_of_neighbours counts the sources within 3 arcsec.
    from scipy.spatial import cKDTree
    from calib import propagate
    b=pd.read_parquet(gf.BRIGHT,columns=["source_id","ra","dec","parallax","pmra","pmdec"]); pm=np.isfinite(b.pmra.values)
    ra,dec,*_=propagate(b.ra.values,b.dec.values,np.nan_to_num(b.parallax.values),np.nan_to_num(b.pmra.values),np.nan_to_num(b.pmdec.values),np.zeros(len(b)),1991.5-cfg.REF_EPOCH)
    uv=lambda a,d:np.column_stack([np.cos(np.radians(d))*np.cos(np.radians(a)),np.cos(np.radians(d))*np.sin(np.radians(a)),np.sin(np.radians(d))])
    tt=tyc[np.isfinite(tyc.ra_deg)]; tr=cKDTree(uv(ra,dec)); X=uv(tt.ra_deg.values,tt.de_deg.values); r2=2*np.sin(np.radians(2/3600)/2); r3=2*np.sin(np.radians(3/3600)/2)
    # nearest source within 2" that HAS a proper motion (a two-parameter source cannot be back-propagated); the nearest of any
    # kind only where none of the 4 nearest has one
    dk,ik=tr.query(X,k=4,distance_upper_bound=r2); okk=np.isfinite(dk); haspm=okk&pm[np.where(okk,ik,0)]
    first=np.argmax(haspm,axis=1); anypm=haspm.any(1); sel=np.where(anypm,first,0)
    dist=dk[np.arange(len(X)),sel]; ix=ik[np.arange(len(X)),sel]; ok=np.isfinite(dist); nn=tr.query_ball_point(X[ok],r3,return_length=True)
    print("Tycho-2 entries whose nearest source within 2\" has no proper motion but another of the 4 nearest has:",int((anypm&~haspm[:,0]).sum()),flush=True)
    ids=pd.DataFrame(dict(id=tt.id.values[ok],source_id=b.source_id.values[ix[ok]],number_of_neighbours=nn,angular_distance=np.degrees(2*np.arcsin(dist[ok]/2))*3600))
    # a Tycho-2 entry of a Hipparcos star whose match has no proper motion (or that has no match) takes the Hipparcos
    # counterpart (05): same star, same epoch; otherwise it would have no usable row (decision of 2026-12-01: every
    # Hipparcos star with a Tycho-2 entry needs one, since non-standard Hipparcos solutions use the Tycho-2 row)
    if os.path.exists("data/hip_dr3_residuals.parquet"):
        hr=pd.read_parquet("data/hip_dr3_residuals.parquet",columns=["hip","source_id","dra"]); hr=hr[np.isfinite(hr.dra)].drop_duplicates("hip").set_index("hip").source_id
        sidpm=pd.Series(pm,index=b.source_id.values); ids["source_id"]=ids.source_id.astype("Int64"); ids=tt[["id","hip"]].merge(ids,on="id",how="left")      # nullable integers: a float would round the 19-digit ids
        nopm=ids.source_id.isna()|~ids.source_id.map(sidpm).fillna(False).astype(bool); hh=pd.to_numeric(ids.hip,errors="coerce"); sub=nopm&hh.notna()&hh.isin(hr.index)
        ids.loc[sub,"source_id"]=pd.array(hh[sub].map(hr).values,dtype="Int64"); ids.loc[sub,"angular_distance"]=np.nan; ids.loc[sub,"number_of_neighbours"]=ids.loc[sub,"number_of_neighbours"].fillna(1)
        ids=ids[ids.source_id.notna()].drop(columns=["hip"]); ids["source_id"]=ids.source_id.astype(np.int64); ids["number_of_neighbours"]=ids.number_of_neighbours.astype(int)
        print("Tycho-2 entries of Hipparcos stars given the Hipparcos counterpart (no proper-motion source within 2\"):",int(sub.sum()),flush=True)
    if len(ids)<0.9*len(tt): raise SystemExit(f"ERROR: only {len(ids)} of {len(tt)} Tycho-2 entries have a source within 2 arcsec in the bright-sky table (DR2 and DR3: 99%). Wrong reference epoch, or an incomplete table?")
    ids.to_parquet("data/tycho_gaia_ids.parquet"); print("positional match:",len(ids),"of",len(tt),"Tycho-2 entries",flush=True)
else:
    prev=os.path.join(cfg.STATIC,"tycho_dr3_ids.parquet")
    mp=gf.map_prev_ids(pd.read_parquet(prev).source_id.values,threads=6) if os.path.exists(prev) else None
    if mp is None: raise SystemExit("No Tycho-2 best-neighbour table and no DR3 neighbourhood table for "+cfg.RELEASE+": use the bulk positional route (not implemented) or wait for the cross-match tables.")
    p=pd.read_parquet(prev)[["id","source_id"]].rename(columns=dict(source_id="prev_source_id")).merge(mp,on="prev_source_id")
    p["number_of_neighbours"]=p.groupby("id").source_id.transform("size"); p["angular_distance"]=np.nan; ids=p[["id","source_id","number_of_neighbours","angular_distance"]]; ids.to_parquet("data/tycho_gaia_ids.parquet")
print("id list",len(ids),round(time.time()-t0),"s",flush=True)
cols="source_id ra dec parallax pmra pmdec ra_error dec_error parallax_error pmra_error pmdec_error ra_pmra_corr dec_pmdec_corr ra_dec_corr pmra_pmdec_corr ra_parallax_corr dec_parallax_corr ra_pmdec_corr dec_pmra_corr parallax_pmra_corr parallax_pmdec_corr astrometric_params_solved ruwe ipd_frac_multi_peak phot_g_mean_mag bp_rp radial_velocity radial_velocity_error non_single_star".split()
cols=[c for c in cols if c not in cfg.C.get("missing",())]
g=gf.rows_for_ids(ids.source_id.values,cols=cols,threads=int(os.environ.get("BULK_THREADS",8)) if os.environ.get("CAL_ROUTE")=="bulk" else int(os.environ.get("TAP_THREADS",6)))
for c in cfg.C.get("missing",()): g[c]=np.nan
ntyc=len(tyc); d=ids.merge(tyc,on="id"); del tyc      # (freed before the second join: each copy of this table is ~3 GB)
d=d.merge(g,on="source_id"); del g; d.to_parquet("data/tycho_gaia.parquet")
print(cfg.RELEASE,"tycho rows",ntyc,"matched",len(d),"in",round(time.time()-t0),"s")

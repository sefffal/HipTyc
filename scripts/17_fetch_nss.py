"""Gaia non-single-star solutions (orbits and accelerations) of the matched Hipparcos stars, for the validation in 18.
OPTIONAL: runs only when a source of the NSS tables is configured, and never contacts the ESA archive by default.
  CAL_NSS_DIR=<dir>   the tables as parquet: <dir>/<table>.parquet or <dir>/<table>/*.parquet, <table> = last part of
                      the configured names (nss_two_body_orbit, nss_acceleration_astro)
  GAIA_TAP=<url>      a TAP service that has them (e.g. https://gaia.ari.uni-heidelberg.de/tap/sync for DR3)
Otherwise the step is skipped with a message, and 18 skips the two tests that need the tables."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import glob, numpy as np, pandas as pd, requests, io, time
from concurrent.futures import ThreadPoolExecutor
TABS=((cfg.C.get("nss_orbit"),"source_id,nss_solution_type,ra,dec,parallax,parallax_error,pmra,pmra_error,pmdec,pmdec_error,ra_error,dec_error,a_thiele_innes,b_thiele_innes,f_thiele_innes,g_thiele_innes,period,period_error,t_periastron,eccentricity,significance,goodness_of_fit,flags","data/nss_orbits.parquet"),
      (cfg.C.get("nss_accel"),"source_id,nss_solution_type,ra,dec,parallax,parallax_error,pmra,pmra_error,pmdec,pmdec_error,accel_ra,accel_ra_error,accel_dec,accel_dec_error,deriv_accel_ra,deriv_accel_dec,significance,goodness_of_fit,flags","data/nss_accel.parquet"))
nd=os.environ.get("CAL_NSS_DIR"); tapurl=os.environ.get("GAIA_TAP")
if not all(t for t,_,_ in TABS) or not (nd or tapurl):
    print("SKIP: 17_fetch_nss.py - no source of the NSS tables configured (set CAL_NSS_DIR=<parquet dir> or GAIA_TAP=<TAP url>); 18 will skip its NSS tests"); raise SystemExit(0)
ids=pd.read_parquet("data/hip_dr3_residuals.parquet",columns=["source_id"]).source_id.unique()
if nd:
    for tab,cols,out in TABS:
        name=tab.split(".")[-1]; fs=sorted(glob.glob(os.path.join(nd,name+".parquet"))+glob.glob(os.path.join(nd,name,"*.parquet")))
        if not fs: raise SystemExit(f"ERROR: no {name}.parquet or {name}/*.parquet under CAL_NSS_DIR={nd}")
        d=pd.concat([pd.read_parquet(f,columns=cols.split(",")) for f in fs],ignore_index=True); d=d[np.isin(d.source_id.values,ids)].drop_duplicates().reset_index(drop=True)
        d.to_parquet(out); print(tab,"from",len(fs),"local file(s):",len(d),d.nss_solution_type.value_counts().to_dict())
    raise SystemExit(0)
def get(args):
    tab,cols,ch=args
    s=f"select {cols} from {tab} where source_id in ({','.join(map(str,ch))})"
    for k in range(6):
        try:
            r=requests.post(tapurl,data=dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",MAXREC=-1,QUERY=s),timeout=300)
            if r.status_code==200 and not r.text.startswith("<"): return pd.read_csv(io.StringIO(r.text))
        except Exception: pass
        time.sleep(5*(k+1))
    raise RuntimeError(f"NSS chunk failed at {tapurl}")
chunks=[ids[i:i+2000] for i in range(0,len(ids),2000)]
for tab,cols,out in TABS:
    with ThreadPoolExecutor(4) as ex: res=list(ex.map(get,[(tab,cols,c) for c in chunks]))
    d=pd.concat(res); d.to_parquet(out); print(tab,len(d),d.nss_solution_type.value_counts().to_dict())

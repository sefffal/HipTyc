"""Fetch the Hipparcos 2007 (I/311) and 1997 (I/239) main catalogues from the Gaia archive."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
if cfg.have("data/hip1.csv"): print("data/hip1.csv present (static cache) - skipping"); raise SystemExit(0)
import requests, sys
u=cfg.TAP_SYNC
for tab,out in [("public.hipparcos_newreduction","data/hip2.csv"),("public.hipparcos","data/hip1.csv")]:
    r=requests.post(u,data=dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",MAXREC=-1,QUERY=f"select * from {tab}"),timeout=1200)
    open(out,"w").write(r.text); print(tab,len(r.text.splitlines())-1)

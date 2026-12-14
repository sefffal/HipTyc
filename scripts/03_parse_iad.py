"""Parse the Hipparcos-2 Java-tool (2014) residual records into a single parquet:
one row per abscissa (hip, iorb, epoch, parf, cpsi, spsi, res, sres) plus a header table."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
if cfg.have("data/iad2_abscissae.parquet"): print("data/iad2_abscissae.parquet present (static cache) - skipping"); raise SystemExit(0)
import glob, os, numpy as np, pandas as pd, sys
root=os.environ.get("HIP2_IAD_DIR",os.path.expanduser("~/.julia/datadeps/Hipparcos_IAD/ResRec_JavaTool_2014"))
files=sorted(glob.glob(root+"/H*/H*.d"))
from concurrent.futures import ThreadPoolExecutor
hdr=[];rows=[]
ex=ThreadPoolExecutor(48)
for k,txt in enumerate(ex.map(lambda f: open(f).read(), files, chunksize=64)):
    L=txt.split("\n")
    h1=L[6][1:].split(); h2=L[8][1:].split(); h3=L[10][1:].split()
    hip=int(h1[0])
    hdr.append([hip]+h1[1:8]+h2[:5]+h3[:23])
    d=np.array(" ".join(L[13:]).split(),dtype=float).reshape(-1,7)
    if d.size: rows.append(np.column_stack([np.full(len(d),hip),d]))
    if k%10000==0: print(k,flush=True)
cols=["hip","mce","nres","nc","isol_n","sce","f2","f1","hp","bv","varann","nob","nr",
"ra","dec","plx","pmra","pmdec","e_ra","e_dec","e_plx","e_pmra","e_pmdec","dpmra","dpmdec","e_dpmra","e_dpmdec",
"ddpmra","ddpmdec","e_ddpmra","e_ddpmdec","upsra","upsdec","e_upsra","e_upsdec","var"]
H=pd.DataFrame(hdr,columns=cols).replace("---",np.nan)
for c in cols: H[c]=pd.to_numeric(H[c],errors="coerce")
H.to_parquet("data/iad2_header.parquet")
R=pd.DataFrame(np.vstack(rows),columns=["hip","iorb","epoch","parf","cpsi","spsi","res","sres"])
R["hip"]=R.hip.astype(np.int32); R["iorb"]=R.iorb.astype(np.int32)
R.to_parquet("data/iad2_abscissae.parquet"); print(len(H),len(R))

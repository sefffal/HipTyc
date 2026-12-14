"""v0.3 (2026-12-02): held-out comparison of forms of the Gaia-side error term in the unified likelihood (calmodel.py).
usage: 42_gaia_term_compare.py FORM FOLD [key=value ...]     (FOLD 0|1: fit on the stars whose HIP parity != FOLD,
       evaluate on the others; mean model, mixture weights and scale parameters all come from the training half)
  keys as in 25_unified_fit.py: active=..., fixed=..., markers=1, L=10; nsssplit=1 doubles the marker classes by
  NSS origin of the Gaia row (data/nss_origin.parquet)
Writes data/gterm_FORM_fFOLD.json: training and held-out lnL, parameters, core-weighted widths by G on the held-out half."""
import os, sys, time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json
import calmodel as cm
form,fold=sys.argv[1],int(sys.argv[2]); o=dict(mean="rotGC",L="10",active="kH,sA,kG",markers="1",fixed="",nsssplit="0"); o.update(dict(a.split("=",1) for a in sys.argv[3:])); t0=time.time()
S0=cm.load_sample(); d0=S0["d"]
def half(keep):
    S={k:(v[keep] if isinstance(v,np.ndarray) and len(v)==S0["N"] else v) for k,v in S0.items()}; S["d"]=d0[keep].reset_index(drop=True); S["N"]=int(keep.sum()); return S
def classes(d):
    cls,ncls=cm.marker_classes(d.z_marker.values) if o["markers"]=="1" else (np.zeros(len(d),int),1)
    if o["nsssplit"]=="1": cls=cls*2+d.nss_origin.values.astype(int); ncls*=2
    return cls,ncls
tr=(d0.hip.values%2)!=fold; out={}
models={}
for nm,keep in (("train",tr),("test",~tr)):
    S=half(keep); X,names=cm.mean_design(S["d"],o["mean"],int(o["L"])); cls,ncls=classes(S["d"])
    models[nm]=cm.Model(S,X,cls,ncls,active=[a for a in o["active"].split(",") if a],fixed={k:float(v) for k,v in (a.split(":") for a in o["fixed"].split(",") if a)})
M=models["train"]; print(form,fold,o,"N train",M.N,"test",models["test"].N,flush=True); M.fit()
T=models["test"]; T.par=dict(M.par); T.w=M.w.copy(); T.pi=M.pi.copy(); T.beta=M.beta.copy()
s=T.summary(); G=T.S["d"].phot_g_mean_mag.values; pc=s["p_core"]; z=s["z"]
cw=lambda k:float(np.sqrt(np.sum(pc[k,None]*z[k,:2]**2)/(2*np.sum(pc[k]))))
bins=((0,6),(6,7),(7,8),(8,9),(9,10),(10,11),(11,20))
nss=T.nss
out=dict(form=form,fold=fold,options=o,N_train=M.N,N_test=T.N,lnL_train=float(M.lnL),lnL_test=s["lnL"],n_scale=len(M.active),npar=M.npar(),par=M.par,
  core_weight_by_class=[float(x[0]) for x in M.w],zwidth_test_by_G={f"{a}-{b}":cw((G>=a)&(G<b)) for a,b in bins},
  zwidth_test_nss={"nss":cw(nss) if nss.any() else None,"single":cw(~nss)},seconds=time.time()-t0)
json.dump(out,open(f"data/gterm_{form}_f{fold}.json","w"),indent=1); print(json.dumps({k:out[k] for k in ("form","fold","lnL_train","lnL_test","par","zwidth_test_by_G","zwidth_test_nss","seconds")},indent=1,default=float))

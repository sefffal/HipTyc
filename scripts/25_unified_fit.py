"""Run one configuration of the unified calibration likelihood (calmodel.py) and store its summary.
usage: 25_unified_fit.py NAME [key=value ...]
  legacy=1       position and parallax independent, as in 07_fit_calibration.py (default 0: full 3x3 covariance)
  mean=rot|rotGC frame model (default rotGC: rotation as a function of G and colour);  L=10 adds harmonics of degree 2..L
  active=kH,sA,kG   fitted scale parameters, from kH sA aH kG and the per-magnitude-bin factors kHb1..5, kGb1..5
  markers=1      mixture weights depend on the class of the Gaia-internal acceleration marker (data/accel_markers.parquet);
                 markers=2 crosses it with the DR3 radial-velocity variability class
  fixed=kG:1.37  hold a scale parameter at a value (leave it out of active)
  holdout=0|1    fit only the stars whose HIP number has the other parity (held-out checks)
  gmin= gmax=    magnitude range;  sim=SEED  fit a simulated data set drawn from the stored fit NAME_from (from=NAME_from)
Writes data/unified_NAME.json and data/unified_NAME_stars.parquet."""
import os, sys, time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json
import calmodel as cm
name=sys.argv[1]; o=dict(legacy="0",mean="rotGC",L="0",active="kH,sA,kG",markers="0",nsssplit="0",gmin="-99",gmax="99",sim="",fixed="",holdout="",**{"from":""}); o.update(dict(a.split("=",1) for a in sys.argv[2:]))
t0=time.time(); S=cm.load_sample(float(o["gmin"]),float(o["gmax"]),legacy=o["legacy"]=="1"); d=S["d"]
if o["holdout"]!="":      # fit on half of the stars only (HIP number parity != holdout); 35_rotation_checks.py evaluates the other half
    keep=(d.hip.values%2)!=int(o["holdout"]); S={k:(v[keep] if isinstance(v,np.ndarray) and len(v)==S["N"] else v) for k,v in S.items()}; S["d"]=d=d[keep].reset_index(drop=True); S["N"]=len(d)
X,names=cm.mean_design(d,o["mean"],int(o["L"]))
cls,ncls=cm.classes(d,o)
if o["markers"]=="2":      # second marker: DR3 radial-velocity variability (no RV / p > 1e-3 / p < 1e-3), crossed with the marker class
    rvc=np.where(np.isfinite(d.rv_chisq_pvalue.values),np.where(d.rv_chisq_pvalue.values<1e-3,2,1),0); cls=cls*3+rvc; ncls*=3      # (markers=2 with nsssplit=1 is not supported)
M=cm.Model(S,X,cls,ncls,active=[a for a in o["active"].split(",") if a],fixed={k:float(v) for k,v in (a.split(":") for a in o["fixed"].split(",") if a)})
if o["sim"]:
    F=json.load(open(f"data/unified_{o['from']}.json")); M.par.update(F["par"]); M.w=np.array(F["w"]); M.pi=np.array(F["pi"]); M.beta=np.array(F["beta"])
    truth=dict(par=dict(M.par),w0=M.w[:,0].tolist(),beta=M.beta.tolist()); S["y"]=M.y=M.simulate(np.random.default_rng(int(o["sim"])))
    for k,v in dict(kH=1.1,sA=2.0,aH=0.3,kG=1.5).items():
        if k in M.active: M.par[k]=v
    M.w[:]=np.r_[0.65,np.full(M.J-2,0.34/(M.J-2)),0.01]; M.beta[:]=0
print(name,o,"N",S["N"],"mean terms",X.shape[2],"classes",ncls,flush=True)
M.fit(); s=M.summary(); G=d.phot_g_mean_mag.values; pc=s["p_core"]; z=s["z"]
def cw(k): return float(np.sqrt(np.sum(pc[k,None]*z[k]**2)/(3*np.sum(pc[k]))))      # core-weighted whitened width (1 = calibrated)
out=dict(name=name,options=o,N=S["N"],lnL=s["lnL"],npar=s["npar"],par=s["par"],active=M.active,w=s["w"],pi=s["pi"],beta=s["beta"],beta_err=np.sqrt(np.diag(M.Cb)).tolist(),beta_names=names,
  core_weight_by_class=[float(x[0]) for x in s["w"]],class_counts=np.bincount(M.cls,minlength=ncls).tolist(),
  zwidth_by_G={f"{a}-{b}":cw((G>=a)&(G<b)) for a,b in ((0,5),(5,6),(6,7),(7,8),(8,9),(9,10),(10,11),(11,20))},seconds=time.time()-t0)
if o["sim"]: out["truth"]=truth
json.dump(out,open(f"data/unified_{name}.json","w"),indent=1)
if not o["sim"]:
    C=s["core_cov"]; pd.DataFrame(dict(hip=d.hip.values,source_id=d.source_id.values,p_core=pc,z1=z[:,0],z2=z[:,1],z3=z[:,2],res_a=s["resid"][:,0],res_d=s["resid"][:,1],res_plx=s["resid"][:,2],
      mean_a=d.dra.values-s["resid"][:,0],mean_d=d.ddec.values-s["resid"][:,1],c_aa=C[:,0,0],c_ad=C[:,0,1],c_dd=C[:,1,1],c_pp=C[:,2,2],cls=M.cls)).to_parquet(f"data/unified_{name}_stars.parquet")
print(json.dumps({k:out[k] for k in ("name","N","lnL","npar","par","core_weight_by_class","class_counts","zwidth_by_G","seconds")},indent=1))

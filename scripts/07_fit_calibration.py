"""Mixture calibration of Hipparcos-2 positions against back-propagated Gaia DR3 (dry run).
r_i = X_i beta + e_i,   e_i ~ sum_j w_j N(0, S_i + (s_j)^2 I)
S_i = kH^2 C_H,i + aH^2 I + kG^2 C_G,i + sig_rv^2 g g'
Companion components: s_j = s0 * 10^j * parallax  (model 'plx')  or  s_j = s0*10^j (model 'const', HGCA-like),
plus a fixed 300 mas junk component.  Mean model: vector spherical harmonics to degree L (l=1 toroidal = frame rotation).
"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, sys, json
from scipy.special import lpmv
from scipy.optimize import minimize
L=int(sys.argv[1]) if len(sys.argv)>1 else 4
model=sys.argv[2] if len(sys.argv)>2 else "plx"
uwmode=sys.argv[3] if len(sys.argv)>3 else "uw"     # 'uw': C_H scaled by unit-weight^2 (catalogue convention); 'raw': operator covariance
fixkG=float(sys.argv[4]) if len(sys.argv)>4 else 0  # 0 = fit kG
import os
GMIN=float(os.environ.get("GMIN",-99)); GMAX=float(os.environ.get("GMAX",99)); RUWEMAX=float(os.environ.get("RUWEMAX",1e9)); FIXKH=float(os.environ.get("FIXKH",0)); JOINT=int(os.environ.get("JOINT",0))  # JOINT=1: add the Hip-DR3 parallax difference with the same kH  # FIXKH: fix the Hipparcos scale (e.g. from the parallax null test)
tag=f"L{L}_{model}_{uwmode}_kG{fixkG:g}"+(f"_G{GMIN:g}-{GMAX:g}" if GMIN>-99 else "")+(f"_ruwe{RUWEMAX:g}" if RUWEMAX<1e9 else "")+(f"_kH{FIXKH:g}" if FIXKH else "")+("_joint" if JOINT else "")+os.environ.get("TAGSFX","")
m=pd.read_parquet(__import__("os").environ.get("RESFILE","data/hip_dr3_residuals.parquet"))
sel=(m.isol==5)&(m.sn==5)&(m.shift_max<0.1)&(m.astrometric_params_solved>3)&np.isfinite(m.dra)&np.isfinite(m.uw)&((m.n_cand==1)|(m.sep91_second>4000))&(m.parallax>0)&(m.phot_g_mean_mag>=GMIN)&(m.phot_g_mean_mag<GMAX)&(m.ruwe<RUWEMAX)
d=m[sel].reset_index(drop=True); N=len(d); print(tag,"calibration sample",N,"of",len(m))
r=np.column_stack([d.dra,d.ddec])
sc=d.uw.values**2 if uwmode=="uw" else 1.0
def mats(aa,ad,dd): 
    M=np.zeros((N,2,2)); M[:,0,0]=aa;M[:,0,1]=M[:,1,0]=ad;M[:,1,1]=dd; return M
CH=mats(d.ch_aa*sc,d.ch_ad*sc,d.ch_dd*sc); CG=mats(d.cg_aa,d.cg_ad,d.cg_dd)
g=np.column_stack([d.grv_a,d.grv_d])*d.sig_rv.values[:,None]; CRV=np.einsum("ni,nj->nij",g,g)
I2=np.eye(2)[None]; plx=d.parallax.values
from calib import vsh
Xa,Xd,names=vsh(d.ra_p.values,d.dec_p.values,L); p=Xa.shape[1]
X=np.stack([Xa,Xd],1)  # N,2,p
def comps(th):
    kH,aH,kG=np.exp(th[:3])
    if fixkG: kG=fixkG
    if FIXKH: kH=FIXKH
    lw=np.r_[0,th[3:3+NW]]; w=np.exp(lw-lw.max()); w/=w.sum()
    S=kH**2*CH+aH**2*I2+kG**2*CG+CRV
    base=plx if model=="plx" else np.ones(N)
    extra=[np.zeros(N)]+[(sj*base)**2 for sj in SC]+[np.full(N,300.0**2)]
    return w,S,extra
def loglik_parts(th,res):
    w,S,extra=comps(th); out=[];prec=[]
    for wj,ej in zip(w,extra):
        a=S[:,0,0]+ej; b=S[:,0,1]; c=S[:,1,1]+ej; det=a*c-b*b
        q=(c*res[:,0]**2-2*b*res[:,0]*res[:,1]+a*res[:,1]**2)/det
        out.append(np.log(wj+1e-300)-np.log(2*np.pi)-0.5*np.log(det)-0.5*q)
        Pm=np.zeros((N,2,2)); Pm[:,0,0]=c/det;Pm[:,1,1]=a/det;Pm[:,0,1]=Pm[:,1,0]=-b/det; prec.append(Pm)
    lp=np.array(out); mx=lp.max(0); ll=mx+np.log(np.exp(lp-mx).sum(0)); gam=np.exp(lp-ll)
    if JOINT:
        kH=FIXKH or np.exp(th[0]); off=th[-2]; fo=1/(1+np.exp(-th[-1])); v=kH**2*vH+vGp; x=dplx-off
        n1=np.exp(-0.5*x*x/v)/np.sqrt(2*np.pi*v); v2=v+9.0; n2=np.exp(-0.5*x*x/v2)/np.sqrt(2*np.pi*v2)
        ll=ll+np.log((1-fo)*n1+fo*n2+1e-300)
    return ll,gam,prec
SC=10**np.arange(-1.5,2.01,0.5) if model=="plx" else 10**np.arange(-0.5,2.01,0.5)   # mas per mas of parallax, or mas
NW=len(SC)+1
th=np.r_[np.log([1.1,0.3,1.37]),np.linspace(-2,-5,len(SC)),-7.0]
if JOINT: th=np.r_[th,0.08,-3.0]   # parallax offset [mas], logit of parallax outlier fraction
dplx=(d.plx-d.parallax).values; vH=d.e_plx.values**2*(1.0 if uwmode=='uw' else 1/d.uw.values**2); vGp=(1.3*d.parallax_error.values)**2; beta=np.zeros(p)
for it in range(4):
    res=r-np.einsum("nip,p->ni",X,beta)
    f=lambda t:-loglik_parts(t,res)[0].sum()
    o=minimize(f,th,method="Nelder-Mead",options=dict(maxiter=9000,xatol=1e-4,fatol=1e-3)); th=o.x
    ll,gam,prec=loglik_parts(th,res)
    Weff=sum(gj[:,None,None]*Pj for gj,Pj in zip(gam,prec))
    XtW=np.einsum("nip,nij->njp",X,Weff); Nm=np.einsum("njp,njq->pq",XtW,X); bv=np.einsum("njp,nj->p",XtW,r)
    Cb=np.linalg.inv(Nm); beta=Cb@bv
    print(it,round(-o.fun,1),np.round(np.exp(th[:3]),4),flush=True)
res=r-np.einsum("nip,p->ni",X,beta); ll,gam,prec=loglik_parts(th,res); w,S,extra=comps(th)
lev=np.einsum("njp,pq,njq->n",XtW,Cb,X)   # leverage (trace of per-star hat block)
kH,aH,kG=np.exp(th[:3]); kG=fixkG or kG; kH=FIXKH or kH
out=dict(tag=tag,N=N,lnL=float(ll.sum()),npar=int(p+len(th)-(1 if fixkG else 0)),kH=kH,aH=aH,kG=kG,scales=SC.tolist(),plx_offset=float(th[-2]) if JOINT else None,plx_outlier_frac=float(1/(1+np.exp(-th[-1]))) if JOINT else None,w=w.tolist(),
  leverage_median=float(np.median(lev)),leverage_max=float(lev.max()),
  rot_mas={n:[float(beta[i]),float(np.sqrt(Cb[i,i]))] for i,n in enumerate(names) if n.startswith("T1")},
  chi2_beta=float(beta@Nm@beta),p=p,
  chi2_l1=float(beta[:6]@np.linalg.inv(Cb[:6,:6])@beta[:6]), chi2_higher=float(beta[6:]@np.linalg.inv(Cb[6:,6:])@beta[6:]) if p>6 else 0.0,
  rms_field_mas=float(np.sqrt(np.mean(np.einsum("nip,p->ni",X,beta)**2))))
print(json.dumps(out,indent=1))
json.dump(out,open(f"data/fit_{tag}.json","w"),indent=1)
d["p_core"]=gam[0]; d["mean_a"],d["mean_d"]=np.einsum("nip,p->ni",X,beta).T
# whitened core residuals
a=S[:,0,0];b=S[:,0,1];c=S[:,1,1]; l11=np.sqrt(a); l21=b/l11; l22=np.sqrt(c-l21**2)
d["z1"]=res[:,0]/l11; d["z2"]=(res[:,1]-l21*d.z1)/l22; d["lev"]=lev
d[["hip","source_id","p_core","z1","z2","mean_a","mean_d","lev"]].to_parquet(f"data/fit_{tag}_stars.parquet")

"""Calibrated error model of the Tycho-2 observed positions, with a companion mixture (harmonisation with TGCA v5.2, 2026-12-01).
usage: 34_tycho_calibration.py compare     fit every candidate form on 80% of the stars, held-out likelihood on the rest
       34_tycho_calibration.py final [FORM] fit the adopted form on all stars; per-entry products; null thresholds; spatial kernel

Datum per Tycho-2 entry (single Gaia source within 3", five/six-parameter solution; data/tycho_dr3_residuals.parquet):
  r = observed Tycho-2 position - Gaia back-propagated to the Tycho epochs (v_r = 0) - frame term - Gaia parallax x leak b
(frame term: the Hipparcos-Gaia frame model of the unified fit; b from 27_tycho_parallax_geometry.py, 0 for Hipparcos stars,
whose parallax was applied). Model:
  r ~ sum_j w[c, j] N(0, S + s_j^2 plx^2 I),   S = g^2 n^2 C_T + a^2 I + plx^2 Q + kG^2 C_G + (aG dt)^2 I   (v0.3: kG per star as in calmodel.gaia_scale; aG Gaia pm floor)
  C_T  the published error ellipse ROTATED by 90 deg (33_tycho_ellipse_test.py): RA*/Dec errors swapped, correlation negated
  g    multiplicative scale; form 'bins' (one per V_T bin) or 'smooth' (piecewise-linear in V_T + colour + blend flag +
       ecliptic latitude, the form of TGCA)            n  bright-neighbour inflation (15_neighbour_inflation.py), kept as is
  a    magnitude-independent additive error [mas] (TGCA: a short-scale correlated Tycho-2 error of ~4.6 mas^2)
  C_G  propagated Gaia covariance (kG from the unified fit)
  j    core (s = 0), parallax-scaled companion components (the Hipparcos model's scales) and a 1000 mas junk component
  c    marker class: RUWE (< 1.2, 1.2-1.4, 1.4-2, 2-4, 4-10, > 10, none); the mixture weights depend on it
Writes data/test_tycho_errmodel.csv (compare); data/tycho_model.json, data/tycho_calibrated.parquet,
data/tycho_spatial_covariance.csv (final)."""
import os, sys, json, time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import calmodel as cm, tycho_common as tc
mode=sys.argv[1] if len(sys.argv)>1 else "final"; ADOPTED=os.environ.get("TYCHO_FORM","smooth_add_satcol")      # v0.2 (PI, 2026-12-01 18:45 UTC; joint held-out +1,187 over smooth_add, NOTES)
SC=cm.SCALES; JUNK=1000.0
F=json.load(open("data/unified_final.json")); KG=F["par"]["kG"]; AG=float(F["par"].get("aG",0.0))
NSS=pd.read_parquet("data/nss_origin.parquet").query("nss_origin").source_id.values if os.path.exists("data/nss_origin.parquet") else np.array([],dtype=np.int64)
def load(path,clean=True):
    cols=["id","hip","is_hip","posflg","ra_deg","de_deg","vt_mag","bt_mag","e_ra_deg","e_de_deg","corr","dra","ddec","persp_dra","persp_ddec","dt","parallax","parallax_error",
          "ra_error","dec_error","pmra_error","pmdec_error","ra_pmra_corr","dec_pmdec_corr","ruwe","phot_g_mean_mag","bp_rp","source_id","number_of_neighbours","ep_ra1990","ep_de1990"]
    t=pd.read_parquet(path,columns=cols).drop_duplicates("id").reset_index(drop=True)
    if os.environ.get("TYCHO_SUB"): t=t.sample(int(os.environ["TYCHO_SUB"]),random_state=1).reset_index(drop=True)      # quick tests only
    t=t[np.isfinite(t.dra)&np.isfinite(t.ddec)&(t.e_ra_deg>0)&(t.e_de_deg>0)].reset_index(drop=True); N=len(t)
    fa,fd,*_=cm.frame_eval(F,np.zeros((len(F["beta"]),len(F["beta"]))),t.ra_deg.values,t.de_deg.values,t.phot_g_mean_mag.values,t.bp_rp.fillna(cm.fb.CK[cm.fb.CREF]).values)
    lk=pd.read_parquet("data/tycho_parallax_leak.parquet").set_index("id").reindex(t.id.values)
    La=np.where(t.is_hip,0.0,lk.plx_leak_ra.values); Ld=np.where(t.is_hip,0.0,lk.plx_leak_dec.values); p=t.parallax.values
    D=dict(t=t,N=N,fa=fa,fd=fd,La=La,Ld=Ld,src=lk.leak_source.values)
    Oa=np.where(t.is_hip,0.0,lk.plx_leak_offset_ra.values); Od=np.where(t.is_hip,0.0,lk.plx_leak_offset_dec.values)      # 0 unless the two-term leak estimator is chosen (27)
    D["r"]=np.column_stack([t.dra.values-fa-p*La-Oa,t.ddec.values-fd-p*Ld-Od])
    p2=np.where(t.is_hip,0.0,np.nan_to_num(p)**2); D["Q"]=(p2*lk.plx_leak_q_aa.values,p2*lk.plx_leak_q_ad.values,p2*lk.plx_leak_q_dd.values)      # leak-vector uncertainty at the Gaia parallax
    ea,ed,rho=t.e_ra_deg.values,t.e_de_deg.values,t["corr"].fillna(0).values
    D["CT"]=(ed**2,-rho*ea*ed,ea**2)      # rotated ellipse
    dt=t.dt.values; ga2=t.ra_error**2+(dt*t.pmra_error)**2-2*dt*t.ra_pmra_corr*t.ra_error*t.pmra_error; gd2=t.dec_error**2+(dt*t.pmdec_error)**2-2*dt*t.dec_pmdec_corr*t.dec_error*t.pmdec_error
    sp2=t.parallax_error.values**2
    nss=t.source_id.isin(NSS).values; kg2=cm.gaia_scale(F["par"],t.phot_g_mean_mag.values,nss)**2; fl=(AG*dt)**2      # (v0.3) per-star Gaia scale and Gaia proper-motion floor over the baseline
    D["CG"]=(kg2*ga2.values+fl+sp2*La**2,sp2*La*Ld,kg2*gd2.values+fl+sp2*Ld**2)      # Gaia: scaled propagated position + floor + its parallax through the leak
    D["nb"]=tc.neighbour_factor(t.id.values); D["cls"],D["ncls"]=tc.ruwe_class(t.ruwe.values)
    D["blend"]=t.posflg.fillna(" ").astype(str).str.strip().isin(["D","P"]).values.astype(float); D["col"]=(t.bt_mag-t.vt_mag).values; D["sb"]=tc.sin_ecl_lat(t.ra_deg.values,t.de_deg.values)
    D["ea"],D["ed"],D["rho"]=ea,ed,rho; D["G"]=t.phot_g_mean_mag.values; D["bprp"]=t.bp_rp.values
    D["e"]=np.r_[0.0,SC**2,0.0][:,None]*np.clip(np.nan_to_num(p),0,None)[None,:]**2; D["e"][-1]=JUNK**2
    return D
class TModel:
    def __init__(s,D,idx,form,additive,mixture=True,satcol=False):
        s.D=D; s.i=idx; s.form=form; s.add=additive; s.mix=mixture; s.names=tc.scale_names(form)+(["a"] if additive else [])+(tc.SATCOL_NAMES if satcol else [])
        s.par={n:0.0 for n in s.names}; s.par.update(dict(a=2.0) if additive else {}); s.par.update({n:tc.SATCOL_START[n] for n in s.names if n in tc.SATCOL_START})
        s.J=D["e"].shape[0] if mixture else 2; s.cls=D["cls"][idx] if mixture else np.zeros(len(idx),int); s.ncls=D["ncls"] if mixture else 1
        s.w=np.tile(np.r_[0.8,np.full(s.J-2,0.18/(s.J-2)),0.02] if mixture else np.r_[0.98,0.02],(s.ncls,1)); s.r=D["r"][idx]
        s.ej=D["e"][:,idx] if mixture else np.stack([D["e"][0,idx],D["e"][-1,idx]])
    def S(s,par,idx=None):
        D=s.D; i=s.i if idx is None else idx
        ta,tx,td=tc.tycho_cov(par,s.form,D["t"].vt_mag.values[i],D["col"][i],D["blend"][i],D["sb"][i],D["nb"][i],D["G"][i],D["bprp"][i],D["ea"][i],D["ed"][i],D["rho"][i],s.add)
        return (ta+D["Q"][0][i]+D["CG"][0][i],tx+D["Q"][1][i]+D["CG"][1][i],td+D["Q"][2][i]+D["CG"][2][i])
    def logp(s,par,idx=None,r=None,ej=None):
        caa,cad,cdd=s.S(par,idx); r=s.r if r is None else r; ej=s.ej if ej is None else ej; out=np.empty((ej.shape[0],len(caa)))
        for j in range(ej.shape[0]):
            a,d=caa+ej[j],cdd+ej[j]; det=a*d-cad**2; out[j]=-np.log(2*np.pi)-0.5*np.log(det)-0.5*(d*r[:,0]**2-2*cad*r[:,0]*r[:,1]+a*r[:,1]**2)/det
        return out
    def ll(s,lp,w=None,cls=None):
        w=s.w if w is None else w; cls=s.cls if cls is None else cls; t=lp+np.log(w.T+1e-300)[:,cls]; m=t.max(0); l=m+np.log(np.exp(t-m).sum(0)); return l,t
    def em(s,n=200):
        lp=s.logp(s.par); prev=-np.inf
        for _ in range(n):
            l,t=s.ll(lp); tot=l.sum()
            if tot-prev<1e-3: break
            prev=tot; g=np.exp(t-l)
            for c in range(s.ncls):
                k=s.cls==c
                if k.any(): s.w[c]=np.maximum(g[:,k].sum(1)/k.sum(),1e-12)
        return tot
    def fit(s,outer=4,verbose=True):
        last=-np.inf
        for it in range(outer):
            s.em()
            LG=("a","lp"); x0=np.array([s.par[n] if n not in LG else np.log(max(s.par[n],1e-2)) for n in s.names])
            def f(x):
                p=dict(s.par); p.update({n:(np.exp(v) if n in LG else v) for n,v in zip(s.names,x)}); return -s.ll(s.logp(p))[0].sum()
            o=minimize(f,x0,method="L-BFGS-B",options=dict(eps=1e-5,maxiter=60))
            s.par.update({n:(float(np.exp(v)) if n in LG else float(v)) for n,v in zip(s.names,o.x)}); tot=s.em()
            if verbose: print(f"   iter {it}: lnL {tot:.1f} "+" ".join(f"{n}={s.par[n]:.3f}" for n in s.names),flush=True)
            if tot-last<0.5: break
            last=tot
        s.lnL=tot; return s
    def heldout(s,idx):
        D=s.D; cls=D["cls"][idx] if s.mix else np.zeros(len(idx),int); ej=D["e"][:,idx] if s.mix else np.stack([D["e"][0,idx],D["e"][-1,idx]])
        lp=s.logp(s.par,idx,D["r"][idx],ej); l,t=s.ll(lp,cls=cls); return l.sum(),np.exp(t[0]-l)
def p_unperturbed(m,t,l,idx=None):
    """Posterior probability that the star is unperturbed AT TYCHO-2 PRECISION: the core plus the companion components whose
    extra variance is below a quarter of the core variance (they cannot be told apart from the core; for Tycho-2 errors of
    tens of mas the smallest parallax-scaled components always are)."""
    caa,cad,cdd=m.S(m.par,idx); v=0.5*(caa+cdd); ej=m.ej if idx is None else m.D["e"][:,idx]
    g=np.exp(t-l); keep=ej<0.25*v[None,:]; keep[0]=True; return (g*keep).sum(0)
def whitened_width(m,idx,pc):
    caa,cad,cdd=m.S(m.par,idx); r=m.D["r"][idx]; det=caa*cdd-cad**2; q=(cdd*r[:,0]**2-2*cad*r[:,0]*r[:,1]+caa*r[:,1]**2)/det
    return np.sqrt(np.sum(pc*q)/(2*np.sum(pc)))
VB=[0,8,9,10,10.5,11,11.5,12,14]
FORMS={"bins":("bins",False,True,False),"bins_add":("bins",True,True,False),"smooth":("smooth",False,True,False),"smooth_add":("smooth",True,True,False),"smooth_add_nomix":("smooth",True,False,False),
       "smooth_add_satcol":("smooth",True,True,True)}      # satcol: + saturation of large published errors + faint BP-RP colour term (v0.2)
t0=time.time(); D=load("data/tycho_dr3_residuals.parquet"); N=D["N"]; print("Tycho-2 entries in the calibration:",N,"; Hipparcos stars among them:",int(D["t"].is_hip.sum()),"; leak source:",pd.Series(D["src"]).value_counts().to_dict(),flush=True)
rng=np.random.default_rng(20261201); test=rng.random(N)<0.2; itr=np.flatnonzero(~test); ite=np.flatnonzero(test); vt=D["t"].vt_mag.values
if mode=="compare":
    rows=[]
    for name,(form,add,mix,sc) in FORMS.items():
        print("==",name,flush=True); m=TModel(D,itr,form,add,mix,sc).fit(); lt,pc=m.heldout(ite)
        row=dict(form=name,npar=len(m.names)+m.ncls*(m.J-1),lnL_train=round(m.lnL,1),lnL_heldout=round(lt,1),core_weight_ruwe_lt_1p2=round(float(m.w[0,0]),3),**{k:round(v,4) for k,v in m.par.items()})
        for a,b in zip(VB[:-1],VB[1:]):
            k=(vt[ite]>=a)&(vt[ite]<b); row[f"width_VT{a}-{b}"]=round(float(whitened_width(m,ite[k],pc[k])),3)
        rows.append(row); print(row,flush=True); json.dump(dict(form=name,par=m.par,w=m.w.tolist()),open(f"data/tycho_fit_{name}.json","w"))
    T=pd.DataFrame(rows); T["dlnL_heldout_vs_bins"]=T.lnL_heldout-T.lnL_heldout[T.form=="bins"].values[0]
    pd.set_option("display.width",300); print(T.T.to_string()); T.to_csv("data/test_tycho_errmodel.csv",index=False); raise SystemExit(0)
# ---------------- final ----------------
form,add,mix,satcol=FORMS[sys.argv[2] if len(sys.argv)>2 else ADOPTED]; print("adopted form:",sys.argv[2] if len(sys.argv)>2 else ADOPTED,flush=True)
# the scale parameters are fitted on a random subsample (TYCHO_FIT_N, default 1,000,000: the held-out comparison shows them
# stable at 400,000), then the mixture weights are re-estimated on all stars at those parameters
nfit=int(os.environ.get("TYCHO_FIT_N",1000000)); ifit=np.sort(rng.choice(N,nfit,replace=False)) if N>nfit else np.arange(N)
CK="data/tycho_fit_final_params.json"      # checkpoint: TYCHO_REUSE=1 skips the fit (for re-running the products only)
if os.environ.get("TYCHO_REUSE") and os.path.exists(CK): ck=json.load(open(CK)); m=TModel(D,np.arange(N),form,add,mix,satcol); m.par=ck["par"]; m.w=np.array(ck["w"]); m.lnL=m.em(); print("REUSED",CK,flush=True)
else:
    mf=TModel(D,ifit,form,add,mix,satcol).fit(); m=TModel(D,np.arange(N),form,add,mix,satcol); m.par=dict(mf.par); m.w=mf.w.copy(); m.lnL=m.em()
    json.dump(dict(par=m.par,w=m.w.tolist(),form=form,additive=add,mixture=mix,n_fit=int(len(ifit))),open(CK,"w"))
print(f"scale parameters fitted on {len(ifit)} stars; weights re-estimated on all {N}: lnL {m.lnL:.1f}",flush=True)
lp=m.logp(m.par); l,tt=m.ll(lp); pc=p_unperturbed(m,tt,l)
widths={f"{a}-{b}":round(float(whitened_width(m,np.flatnonzero((vt>=a)&(vt<b)),pc[(vt>=a)&(vt<b)])),3) for a,b in zip(VB[:-1],VB[1:])}
print("core-weighted whitened width by V_T:",widths,flush=True)
# null thresholds: chi2 of the position anomaly (2 dof) in the core covariance, on a held-out reference sample of quiet,
# distant stars (test split, RUWE < 1.4, parallax < 2 mas), per class; empirical quantiles = thresholds for false-alarm p
caa,cad,cdd=m.S(m.par,np.arange(N)); r=D["r"]; det=caa*cdd-cad**2; chi2=(cdd*r[:,0]**2-2*cad*r[:,0]*r[:,1]+caa*r[:,1]**2)/det
tq=D["t"]; ref=test&(tq.ruwe.values<1.4)&(tq.parallax.values<2)
def tclass(vt,is_hip,blend,nb):
    v=np.digitize(np.nan_to_num(vt,nan=11.0),[9,10.5,11.5]); out=np.array(["VT<9","VT9-10.5","VT10.5-11.5","VT>11.5"],dtype=object)[v]
    return (out+np.where(is_hip,"|hip","|tyc").astype(object)+np.where(blend>0,"|blend","").astype(object)+np.where(nb>1,"|bright_nb","").astype(object)).astype(str)
cl=tclass(vt,tq.is_hip.values,D["blend"],D["nb"]); P=[0.05,0.01,1e-3,1e-4]; thr={}
for c in np.unique(cl[ref]):
    x=np.sort(chi2[ref&(cl==c)]); thr[c]=dict(N=int(len(x)),**{f"p{p:g}":(float(np.quantile(x,1-p)) if len(x)*p>=5 else None) for p in P})
thr["chi2_2dof_reference"]={f"p{p:g}":float(-2*np.log(p)) for p in P}
print("empirical null thresholds of chi2 (2 dof; Gaussian: 6.0, 9.2, 13.8, 18.4):"); [print("  ",c,v) for c,v in thr.items()]
# short-scale correlated error: pair covariance of core residuals [mas^2] against separation (inverse-variance weighted mean of
# the products of the two stars' residuals, averaged over RA* and Dec), by V_T class of the pair
core=(pc>0.9)&(D["blend"]==0)&(D["nb"]==1); idx=np.flatnonzero(core); idx=rng.choice(idx,min(len(idx),400000),replace=False)
uv=lambda a,d:np.column_stack([np.cos(np.radians(d))*np.cos(np.radians(a)),np.cos(np.radians(d))*np.sin(np.radians(a)),np.sin(np.radians(d))])
X=uv(tq.ra_deg.values[idx],tq.de_deg.values[idx]); pr=cKDTree(X).query_pairs(2*np.sin(np.radians(2.0)/2),output_type="ndarray"); i,j=idx[pr[:,0]],idx[pr[:,1]]
sep=np.degrees(2*np.arcsin(np.linalg.norm(X[pr[:,0]]-X[pr[:,1]],axis=1)/2)); prod=0.5*(r[i,0]*r[j,0]+r[i,1]*r[j,1])
vv=0.5*(caa+cdd); wp=1/(vv[i]*vv[j])      # inverse-variance weights of the products (the faint stars would otherwise dominate the noise)
EDG=[0,0.1,0.2,0.3,0.45,0.6,0.8,1.0,1.3,1.6,2.0]; rows=[]
for lab,k0 in (("all",np.ones(len(i),bool)),("both VT<9.5",(vt[i]<9.5)&(vt[j]<9.5)),("both VT 9.5-11",(vt[i]>=9.5)&(vt[i]<11)&(vt[j]>=9.5)&(vt[j]<11)),("both VT>11",(vt[i]>=11)&(vt[j]>=11))):
    for a,b in zip(EDG[:-1],EDG[1:]):
        k=k0&(sep>=a)&(sep<b)
        if k.sum()>50:
            ww=wp[k]; mu=float(np.sum(ww*prod[k])/np.sum(ww)); er=float(np.sqrt(np.sum(ww**2*(prod[k]-mu)**2))/np.sum(ww)); rows.append((lab,f"{a}-{b}",0.5*(a+b),int(k.sum()),mu,er))
SCOV=pd.DataFrame(rows,columns=["pairs","sep_deg","sep_mid","N","cov_mas2","err"]); print(SCOV.to_string(index=False)); SCOV.to_csv("data/tycho_spatial_covariance.csv",index=False)
from scipy.optimize import curve_fit
try:      # the kernel is documentation for users, not an input of the catalogue: a failed fit is recorded, not fatal
    q=SCOV[SCOV.pairs=="all"]; (A,Lk),pcv=curve_fit(lambda x,A,L:A*np.exp(-x/L),q.sep_mid,q.cov_mas2,p0=(4,0.4),sigma=q.err); eA,eL=np.sqrt(np.diag(pcv))
    print(f"kernel fit (all pairs): {A:.2f} +- {eA:.2f} mas^2 x exp(-theta / {Lk:.3f} +- {eL:.3f} deg)   [TGCA: 4.6 mas^2, 0.45 deg]")
except Exception as e: print("WARNING: kernel fit failed:",e); A=Lk=eA=eL=float("nan")
try:      # with a constant for the slowly varying part out to 2 deg
    (A2,L2,c2),pc2=curve_fit(lambda x,A,L,c:A*np.exp(-x/L)+c,q.sep_mid,q.cov_mas2,p0=(4,0.4,1),sigma=q.err); e2=np.sqrt(np.diag(pc2)).tolist()
    print(f"kernel fit with a constant: {A2:.2f} mas^2 x exp(-theta / {L2:.3f} deg) + {c2:.2f} mas^2 (errors {np.round(e2,3).tolist()})")
except Exception as e: print("WARNING: two-component kernel fit failed:",e); A2=L2=c2=float("nan"); e2=[float("nan")]*3
kern={}
for lab in SCOV.pairs.unique():
    q=SCOV[SCOV.pairs==lab]
    try: (a1,l1),c1=curve_fit(lambda x,A,L:A*np.exp(-x/L),q.sep_mid,q.cov_mas2,p0=(4,0.4),sigma=q.err); kern[lab]=dict(amplitude_mas2=float(a1),scale_deg=float(l1),err=np.sqrt(np.diag(c1)).tolist())
    except Exception as e: kern[lab]=str(e)
print("kernel by magnitude class:",kern)
# products for EVERY Tycho-2 entry with a counterpart (all position flags, any number of Gaia neighbours)
A_=load("data/tycho_all_residuals.parquet"); ia=np.arange(A_["N"]); ma=TModel(A_,ia,form,add,mix,satcol); ma.par=dict(m.par); ma.w=m.w.copy()
lg=tc.log_scale(m.par,form,A_["t"].vt_mag.values,A_["col"],A_["blend"],A_["sb"])
ta_,tx_,td_=tc.tycho_cov(m.par,form,A_["t"].vt_mag.values,A_["col"],A_["blend"],A_["sb"],A_["nb"],A_["G"],A_["bprp"],A_["ea"],A_["ed"],A_["rho"],add)
sTa=ta_+A_["Q"][0]; sTx=tx_+A_["Q"][1]; sTd=td_+A_["Q"][2]      # Tycho-2 part, with plx_Gaia^2 Q
caa,cad,cdd=ma.S(ma.par); ra=A_["r"]; det=caa*cdd-cad**2; chi2a=(cdd*ra[:,0]**2-2*cad*ra[:,0]*ra[:,1]+caa*ra[:,1]**2)/det
lpa=ma.logp(ma.par); la,ta=ma.ll(lpa); pca=p_unperturbed(ma,ta,la)
cla=tclass(A_["t"].vt_mag.values,A_["t"].is_hip.values,A_["blend"],A_["nb"]); pemp=np.full(A_["N"],np.nan)
for c in np.unique(cla):
    if c in thr and thr[c]["N"]>=200: x=np.sort(chi2[ref&(cl==c)]); k=cla==c; pemp[k]=1-np.searchsorted(x,chi2a[k])/len(x)
OUT=pd.DataFrame(dict(id=A_["t"].id.values,sigma_ra=np.sqrt(sTa),sigma_dec=np.sqrt(sTd),corr_radec=sTx/np.sqrt(sTa*sTd),scale=np.sqrt(np.exp(2*lg)),neighbour_inflation=A_["nb"],
    marker_class=A_["cls"],blend=A_["blend"].astype(bool),p_core=pca,chi2_pos=chi2a,null_class=cla,p_null_emp=np.clip(pemp,1/len(chi2),1),
    tot_c_aa=caa,tot_c_ad=cad,tot_c_dd=cdd,frame_dra=A_["fa"],frame_ddec=A_["fd"],number_of_neighbours=A_["t"].number_of_neighbours.values))
OUT.to_parquet("data/tycho_calibrated.parquet")
json.dump(dict(form=sys.argv[2] if len(sys.argv)>2 else ADOPTED,kind=form,additive=add,mixture=mix,satcol=satcol,vt_knots_saturation=tc.VK5.tolist(),g_knots_colour=tc.GK5.tolist(),par=m.par,vt_knots=tc.VT_KNOTS.tolist(),ruwe_class_edges=tc.RUWE_EDGES,w=m.w.tolist(),
    companion_scales_mas_per_mas=SC.tolist(),junk_mas=JUNK,kG=KG,aG=AG,N=int(N),lnL=float(m.lnL),zwidth_by_VT=widths,null_thresholds=thr,
    correlated_error=dict(form="cov(theta) = amplitude x exp(-theta/scale) between the Tycho-2 position errors of two stars theta apart (mas^2, each coordinate); measured on core Tycho-only and Hipparcos stars, inverse-variance weighted, theta < 2 deg",amplitude_mas2=float(A),scale_deg=float(Lk),err=[float(eA),float(eL)],
        with_constant=dict(form="amplitude x exp(-theta/scale) + constant, for theta < 2 deg",amplitude_mas2=float(A2),scale_deg=float(L2),constant_mas2=float(c2),err=e2),by_class=kern),
    seconds=time.time()-t0),open("data/tycho_model.json","w"),indent=1)
print("written data/tycho_calibrated.parquet",len(OUT),"entries; data/tycho_model.json;",round(time.time()-t0),"s")

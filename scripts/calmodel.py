"""The calibration as ONE likelihood (proposed 2026-11-26; `25_unified_fit.py` runs it).

Datum per star: y = (d_ra*, d_dec at t*, d_parallax) = Hipparcos minus back-propagated Gaia, a 3-vector with a full 3x3
covariance (the earlier joint fits multiplied a 2-D position likelihood by an independent parallax likelihood).

  y_i ~ sum_j sum_o  w[c_i, j] pi_o  N( X_i beta,  S_i + diag(s_j^2 plx_i^2, s_j^2 plx_i^2, v_o) )
  S_i = kH^2 CH_i + sA^2 CA_i + aH^2 diag(1,1,0) + kG^2 CG_i + (aG T'_i)^2 diag(1,1,0) + CRV_i

  CH  catalogue covariance of (position at t*, parallax): operator covariance x unit-weight^2
  CA  the same solution's covariance for 1 mas of extra, unweighted noise on every abscissa (H H'): sA is an error
      floor PER ABSCISSA in mas (attitude noise); it acts on position and parallax through each star's own geometry
  aH  an isotropic position floor [mas];  CG  propagated Gaia 5-parameter covariance;  CRV  radial-velocity term
  aG  (v0.3) a Gaia-side isotropic proper-motion floor [mas/yr], propagated over the star's baseline T' = T - t*; kG may
      carry per-magnitude factors kGb*, and kGn multiplies kG for NSS-origin Gaia rows (data/nss_origin.parquet)
  j   companion components, scales s_j [mas per mas of parallax] (s_0 = 0 is the core) plus a 300 mas junk component
  o   parallax outlier component (v_1 = 9 mas^2)
  c_i marker class of the star (Gaia-internal evidence of acceleration): the mixture weights depend on it
  X   mean model: frame rotation as a function of G and colour, optionally vector spherical harmonics, and one
      column for the parallax offset

Fitting: EM for the weights and beta (closed form), Nelder-Mead for the few scale parameters, alternated to convergence."""
import os, numpy as np, pandas as pd
from scipy.optimize import minimize
import config as cfg
from calib import backprop_with_jac, gaia_cov5, offset_mas, propagate, rot_design, vsh, vsh_degree
import frame_basis as fb
SCALES=10**np.arange(-1.5,2.01,0.5); JUNK=300.0; VOUT=np.array([0.0,9.0])
GBINS=[6,7,8,9,10]                # magnitude bins of the earlier per-bin fits
MARKER_EDGES=[1,2,3,5,10,30]      # classes of the marker significance: <1, 1-2, 2-3, 3-5, 5-10, 10-30, >30, then "no marker"

RV_BAD=5.0      # km/s: a Gaia radial velocity with a larger uncertainty is replaced by the literature value, where there is one
def literature_rv(hip,rv,sig,release):
    """Radial velocity per star for EVALUATING the catalogue: the release's own (rv, sig; sig has the 0.5 km/s floor, 30 where there
    is none), or the value of literature_rv.csv for a star of that table whose own is missing or uncertain by more than RV_BAD.
    Returns rv, sig, source, reference. The calibration sample keeps the release's own velocities."""
    L=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),"literature_rv.csv"),comment="#").set_index("hip")
    q=L.reindex(pd.to_numeric(pd.Series(hip),errors="coerce").astype("Float64").to_numpy(dtype=float,na_value=np.nan)); rv=np.asarray(rv,float); has=np.isfinite(rv); use=np.isfinite(q.rv.values)&(~has|(np.asarray(sig)>RV_BAD))
    return (np.where(use,q.rv.values,rv),np.where(use,np.hypot(q.rv_error.values,0.5),sig),
            np.where(use,"literature",np.where(has,"gaia_"+release,"none")),np.where(use,q.reference.values.astype(object),""))

def load_sample(gmin=-99,gmax=99,legacy=False,calibration=True):
    """Calibration sample with the 3x3 covariance pieces. legacy=True drops the position-parallax covariances and fixes
    the Gaia parallax error at 1.3x catalogue, which reproduces the model of 07_fit_calibration.py (JOINT=1).
    calibration=False returns EVERY entry with a Gaia counterpart and an operator (all solution types), with a boolean
    column `in_calibration`, for evaluating a fitted model on the whole catalogue."""
    m=pd.read_parquet("data/hip_dr3_residuals.parquet"); O=pd.read_parquet("data/hip2_operators.parquet")[["hip","cov","cov_att","s_med"]]
    m=m.drop(columns=[c for c in ("cov","cov_att","s_med") if c in m.columns])      # operator columns come from O alone
    sel=(m.isol==5)&(m.sn==5)&(m.shift_max<0.1)&(m.astrometric_params_solved>3)&np.isfinite(m.dra)&np.isfinite(m.uw)&((m.n_cand==1)|(m.sep91_second>4000))&(m.parallax>0)&(m.phot_g_mean_mag>=gmin)&(m.phot_g_mean_mag<gmax)
    m["in_calibration"]=sel
    if not calibration: sel=np.isfinite(m.dra)&np.isfinite(m.uw)&np.isfinite(m.tstar)
    d=m[sel].merge(O,on="hip").reset_index(drop=True); N=len(d); ts=d.tstar.clip(-1.5,1.5).values
    if not calibration:      # evaluation of the catalogue: literature radial velocities where the release has none
        v,sv,d["rv_source"],d["rv_reference"]=literature_rv(d.hip.values,d.radial_velocity.values,d.sig_rv.values,cfg.RELEASE)
        x=[d[c].values for c in ("ra","dec","parallax","pmra","pmdec")]; r0,q0,*_=propagate(*x,d.radial_velocity.values,-cfg.T+ts); r1,q1,*_=propagate(*x,v,-cfg.T+ts)
        o=offset_mas(r0,q0,r1,q1); k=(d.rv_source=="literature").values
        d["dra"]+=np.where(k,o[0],0.0); d["ddec"]+=np.where(k,o[1],0.0); d["radial_velocity"]=v; d["sig_rv"]=sv
    P=np.zeros((N,3,5)); P[:,0,0]=1; P[:,0,3]=ts; P[:,1,1]=1; P[:,1,4]=ts; P[:,2,2]=1
    CH=np.einsum("nij,njk,nlk->nil",P,np.stack(d["cov"].values).reshape(N,5,5),P)*d.uw.values[:,None,None]**2
    CA=np.einsum("nij,njk,nlk->nil",P,np.stack(d["cov_att"].values).reshape(N,5,5),P)
    _,_,J,grv=backprop_with_jac(d,-cfg.T+ts,d.radial_velocity.values); J3=np.zeros((N,3,5)); J3[:,:2]=J; J3[:,2,2]=1
    CG=np.einsum("nij,njk,nlk->nil",J3,gaia_cov5(d),J3)
    g=np.zeros((N,3)); g[:,:2]=grv*d.sig_rv.values[:,None]; F=np.einsum("ni,nj->nij",g,g)
    if legacy:
        for M in (CH,CA,CG): M[:,2,:2]=0; M[:,:2,2]=0
        CH[:,2,2]=d.e_plx.values**2; F[:,2,2]+=(1.3*d.parallax_error.values)**2; CG[:,2,2]=0
    y=np.column_stack([d.dra,d.ddec,d.plx-d.parallax])
    d=d.drop(columns=["cov","cov_att"]); d["Tp"]=cfg.T-ts
    nf="data/nss_origin.parquet"      # (v0.3) source_id -> nss_origin (Gaia astrometry from an NSS solution in the release, refilled with AGIS)
    d["nss_origin"]=d.source_id.isin(pd.read_parquet(nf).query("nss_origin").source_id.values) if os.path.exists(nf) else False
    mk="data/accel_markers.parquet"
    if os.path.exists(mk): d=d.merge(pd.read_parquet(mk)[["hip","z_marker","rv_chisq_pvalue"]],on="hip",how="left",validate="one_to_one")
    return dict(d=d,N=N,y=y,CH=CH,CA=CA,CG=CG,F=F,plx=d.parallax.values)

def marker_classes(z):
    c=np.digitize(z,MARKER_EDGES); c[~np.isfinite(z)]=len(MARKER_EDGES)+1; return c,len(MARKER_EDGES)+2
def classes(d,options):
    """Mixture classes of the stars in d for a fit's options: the marker class (markers=1), and (v0.3, nsssplit=1) each
    class split in two by the NSS origin of the Gaia row (class = 2 x marker class + nss_origin)."""
    if options.get("markers","0") in ("1","2"): cls,ncls=marker_classes(d.z_marker.values)
    else: cls,ncls=np.zeros(len(d),int),1
    if options.get("nsssplit","0")=="1": cls=cls*2+np.asarray(d.nss_origin.values,bool).astype(int); ncls*=2
    return cls,ncls

def mean_design(d,kind="rotGC",L=0,bright_colour=None):
    """Mean-model design, rows (ra*, dec, parallax). 'rot': one rotation; 'rotGC': rotation components piecewise-linear in G
    and colour; L >= 2 adds vector spherical harmonics of degree 2..L. Last column: the parallax offset."""
    ra,dec=d.ra_p.values,d.dec_p.values
    if kind=="rot": Xa,Xd=rot_design(ra,dec); names=["rot_x","rot_y","rot_z"]
    else:
        Xa,Xd=fb.design(ra,dec,d.phot_g_mean_mag.values,d.bp_rp.fillna(fb.CK[fb.CREF]).values)
        bn=[f"G{g:g}" for g in fb.GK]+[f"C{c:g}" for i,c in enumerate(fb.CK) if i!=fb.CREF]; names=[f"rot_{a}:{b}" for a in "xyz" for b in bn]
    if L>=2:
        Va,Vd,nm=vsh(ra,dec,L); deg=vsh_degree(L); k=deg>=2; Xa=np.hstack([Xa,Va[:,k]]); Xd=np.hstack([Xd,Vd[:,k]]); names+=[f"{n[0]}(l={l},m={n[len(str(l))+1:-1]}){n[-1]}" for n,l,kk in zip(nm,deg,k) if kk]
    N,p=Xa.shape; X=np.zeros((3,N,p+1)); X[0,:,:p]=Xa; X[1,:,:p]=Xd; X[2,:,p]=1; return X,names+["plx_offset"]

def frame_eval(F,Cb,ra,dec,G,col,chunk=200000):
    """The fitted frame term (catalogue minus Gaia frame, mas) and its covariance from the fit, at any stars.
    F: stored fit (data/unified_*.json); Cb: covariance of beta. Returns fa, fd, var_aa, var_ad, var_dd."""
    kind=F["options"]["mean"]; L=int(F["options"]["L"]); beta=np.array(F["beta"])[:-1]; Cb=Cb[:-1,:-1]; out=[np.zeros(len(ra)) for _ in range(5)]
    for a in range(0,len(ra),chunk):
        k=slice(a,a+chunk); q=pd.DataFrame(dict(ra_p=ra[k],dec_p=dec[k],phot_g_mean_mag=G[k],bp_rp=col[k])); X,_=mean_design(q,kind,L); Xa,Xd=X[0][:,:-1],X[1][:,:-1]
        out[0][k]=Xa@beta; out[1][k]=Xd@beta; XaC=Xa@Cb; out[2][k]=np.einsum("ij,ij->i",XaC,Xa); out[3][k]=np.einsum("ij,ij->i",XaC,Xd); out[4][k]=np.einsum("ij,ij->i",Xd@Cb,Xd)
    return out

def gaia_scale(par,G,nss=None,gbin=None):
    """(v0.3) The multiplier of the formal Gaia covariance for each star: kG x the per-magnitude factor kGb* of its G bin
    (GBINS) x kGn if its Gaia row is of NSS origin. The Gaia-side floor aG [mas/yr] is separate: it adds aG^2 to the
    variance of each proper-motion component (so (aG x baseline)^2 to a propagated position)."""
    if gbin is None: gbin=np.digitize(np.asarray(G,float),GBINS)
    k=(par["kG"]*np.array([1.0]+[par.get(f"kGb{i}",1.0) for i in range(1,len(GBINS)+1)]))[gbin]
    return k*np.where(np.asarray(nss,bool),par.get("kGn",1.0),1.0) if nss is not None else k
class Model:
    """active: which of the scale parameters are fitted, e.g. ('kH','sA','kG'); the others stay at `fixed` (default
    kH = kG = 1, sA = aH = 0)."""
    def __init__(self,S,X,cls=None,ncls=1,active=("kH","sA","kG"),fixed=None,start=None):
        self.S=S; self.N=S["N"]; self.X=X; self.p=X.shape[2]; self.y=S["y"]
        self.gbin=np.digitize(S["d"].phot_g_mean_mag.values,GBINS)     # for the optional per-bin factors kHb*, kGb*
        self.cls=np.zeros(self.N,int) if cls is None else cls; self.ncls=ncls
        self.e=np.r_[0.0,SCALES**2,0.0][:,None]*S["plx"][None,:]**2; self.e[-1]=JUNK**2; self.J=len(self.e)
        self.Tp=S["d"]["Tp"].values if "Tp" in S["d"] else np.full(self.N,cfg.T); self.nss=S["d"]["nss_origin"].values.astype(bool) if "nss_origin" in S["d"] else np.zeros(self.N,bool)
        self.par=dict(kH=1.0,sA=0.0,aH=0.0,kG=1.0,aG=0.0,kGn=1.0); self.par.update({f"k{s}b{i}":1.0 for s in "HG" for i in range(1,len(GBINS)+1)})
        self.par.update(fixed or {}); self.active=list(active)
        st=dict(self.par); st.update(dict(kH=1.1,sA=2.0,aH=0.3,kG=1.5,aG=0.02,kGn=1.2)); st.update(start or {})
        for k in self.active: self.par[k]=st[k]
        w0=np.r_[0.65,np.full(self.J-2,0.34/(self.J-2)),0.01]; self.w=np.tile(w0,(ncls,1)); self.pi=np.array([0.99,0.01]); self.beta=np.zeros(self.p)
    def core(self,par):
        S=self.S; nb=len(GBINS)+1      # bin 0 carries kH, kG themselves; bins 1.. multiply them by kHb*, kGb*
        kH=(par["kH"]*np.array([1.0]+[par[f"kHb{i}"] for i in range(1,nb)]))[self.gbin]; kG=gaia_scale(par,None,self.nss,self.gbin); fG=(par.get("aG",0.0)*self.Tp)**2
        C=kH[:,None,None]**2*S["CH"]+par["sA"]**2*S["CA"]+kG[:,None,None]**2*S["CG"]+S["F"]; C[:,0,0]+=par["aH"]**2+fG; C[:,1,1]+=par["aH"]**2+fG; return C
    def logp(self,par=None,beta=None,want_prec=False):
        """log density of every (component j, outlier o) for every star: array (J,2,N); optionally the precisions."""
        C=self.core(par or self.par); r=self.y-np.einsum("anp,p->na",self.X,self.beta if beta is None else beta)
        b,c,f=C[:,0,1],C[:,0,2],C[:,1,2]; r0,r1,r2=r.T; out=np.empty((self.J,2,self.N)); prec=[] if want_prec else None
        for j in range(self.J):
            a=C[:,0,0]+self.e[j]; d=C[:,1,1]+self.e[j]
            for o in range(2):
                g=C[:,2,2]+VOUT[o]; A=d*g-f*f; B=c*f-b*g; D=b*f-c*d; det=a*A+b*B+c*D
                i00,i01,i02,i11,i12,i22=A/det,B/det,D/det,(a*g-c*c)/det,(b*c-a*f)/det,(a*d-b*b)/det
                q=r0*r0*i00+r1*r1*i11+r2*r2*i22+2*(r0*r1*i01+r0*r2*i02+r1*r2*i12)
                out[j,o]=-1.5*np.log(2*np.pi)-0.5*np.log(det)-0.5*q
                if want_prec: prec.append((i00,i01,i02,i11,i12,i22))
        return (out,prec) if want_prec else out
    def loglik(self,lp):
        t=lp+np.log(self.w.T[:,None,:]+1e-300)[:,:,self.cls]+np.log(self.pi+1e-300)[None,:,None]
        mx=t.max((0,1)); ll=mx+np.log(np.exp(t-mx).sum((0,1))); return ll,t
    def em(self,n=20,tol=1e-3,inner=200):
        """EM at fixed scale parameters. The weights are iterated to convergence on the stored densities (cheap) before
        each closed-form update of beta."""
        last=-np.inf
        for it in range(n):
            lp,prec=self.logp(want_prec=True); prev=-np.inf
            for _ in range(inner):
                ll,t=self.loglik(lp); tot=ll.sum()
                if tot-prev<1e-4: break
                prev=tot; gam=np.exp(t-ll)
                for c in range(self.ncls):
                    k=self.cls==c
                    if k.any(): self.w[c]=gam[:,:,k].sum((1,2))/k.sum()
                self.pi=gam.sum((0,2))/self.N
            ll,t=self.loglik(lp); gam=np.exp(t-ll); tot=ll.sum()
            W=np.zeros((6,self.N)); gf=gam.reshape(-1,self.N)
            for gk,pk in zip(gf,prec):
                for q in range(6): W[q]+=gk*pk[q]
            idx={(0,0):0,(0,1):1,(0,2):2,(1,1):3,(1,2):4,(2,2):5}; Nm=np.zeros((self.p,self.p)); bv=np.zeros(self.p)
            for a in range(3):
                for b_ in range(3):
                    Wab=W[idx[(min(a,b_),max(a,b_))]]; XW=self.X[a].T*Wab; Nm+=XW@self.X[b_]; bv+=XW@self.y[:,b_]
            self.Nm=Nm; self.Cb=np.linalg.pinv(Nm); self.beta=self.Cb@bv
            if tot-last<tol: break
            last=tot
        return self.loglik(self.logp())[0].sum()
    def fit(self,outer=12,tol=0.05,verbose=True):
        last=-np.inf
        for k in range(outer):
            self.em()
            if self.active:
                def f(th):
                    par=dict(self.par); par.update({n:np.exp(v) for n,v in zip(self.active,th)}); return -self.loglik(self.logp(par))[0].sum()
                x0=np.log([max(self.par[n],1e-3) for n in self.active])      # quasi-Newton on finite differences: ~n+1 evaluations per step
                o=minimize(f,x0,method="L-BFGS-B",bounds=[(-9,4)]*len(x0),options=dict(eps=1e-5,maxiter=40,ftol=1e-10))
                self.par.update({n:float(np.exp(v)) for n,v in zip(self.active,o.x)})
            tot=self.em(n=5)
            if verbose: print(f"  iter {k}: lnL {tot:.2f}  "+"  ".join(f"{n}={self.par[n]:.4g}" for n in ["kH","sA","aH","kG","aG","kGn"]+[a for a in self.active if "b" in a]),flush=True)
            if tot-last<tol: break
            last=tot
        self.lnL=tot; return self
    def restore(self,F):
        """Load a stored fit and recompute the covariance of beta at that solution (one E-step; nothing is refitted)."""
        self.par.update(F["par"]); self.w=np.array(F["w"]); self.pi=np.array(F["pi"]); b=np.array(F["beta"]); self.beta=b.copy()
        w,pi=self.w.copy(),self.pi.copy(); self.em(n=1,inner=0); self.w,self.pi,self.beta=w,pi,b; return self
    def npar(self): return len(self.active)+self.ncls*(self.J-1)+1+self.p
    def summary(self):
        lp=self.logp(); ll,t=self.loglik(lp); gam=np.exp(t-ll); C=self.core(self.par); r=self.y-np.einsum("anp,p->na",self.X,self.beta)
        L=np.linalg.cholesky(C); z=np.linalg.solve(L,r[:,:,None])[:,:,0]
        return dict(lnL=float(ll.sum()),npar=self.npar(),par=dict(self.par),w=self.w.tolist(),pi=self.pi.tolist(),beta=self.beta.tolist(),p_core=gam[0].sum(0),z=z,resid=r,core_cov=C)
    def simulate(self,rng):
        """A draw of y from the fitted model (same covariances, classes and mean)."""
        C=self.core(self.par); y=np.einsum("anp,p->na",self.X,self.beta).copy()
        for c in range(self.ncls):
            k=np.flatnonzero(self.cls==c)
            if len(k)==0: continue
            j=rng.choice(self.J,size=len(k),p=self.w[c]/self.w[c].sum()); o=rng.random(len(k))<self.pi[1]
            Ck=C[k].copy(); Ck[:,0,0]+=self.e[j,k]; Ck[:,1,1]+=self.e[j,k]; Ck[:,2,2]+=VOUT[o.astype(int)]
            y[k]+=np.einsum("nij,nj->ni",np.linalg.cholesky(Ck),rng.standard_normal((len(k),3)))
        return y

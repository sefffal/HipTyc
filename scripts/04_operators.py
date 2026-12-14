"""Per-star Hipparcos-2 operators from scan geometry only (epochs, scan angles, parallax factors, weights).
theta = H a,  H = (A'WA)^-1 A'W.  Residuals are used ONLY for a consistency check (A'W res ~ 0), never as data.
Outputs data/hip2_operators.parquet with, per star:
  cov5 (5x5 formal covariance at J1991.25, order ra*,dec,plx,pmra,pmdec; mas, mas/yr),
  ratio of operator-derived to catalogue errors, residual-orthogonality shift in sigma,
  tstar (epoch offset [yr from 1991.25] minimising the trace of the position covariance),
  parallax-leak vectors for position-only (2p) and position+PM (4p) fits that ignore parallax,
  cov_att (5x5): covariance of the solution for 1 mas of extra noise on every abscissa, independent of the formal
  weights, H H' with H = (A'WA)^-1 A'W. An error floor per abscissa (attitude noise) scales this matrix, not cov."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
if cfg.have("data/hip2_operators.parquet"): print("data/hip2_operators.parquet present (static cache) - skipping"); raise SystemExit(0)
import numpy as np, pandas as pd
R=pd.read_parquet("data/iad2_abscissae.parquet"); Hd=pd.read_parquet("data/iad2_header.parquet").set_index("hip")
def repair(t,c,sn,p,res,sres,n):
    """Port of htof.parse.find_epochs_to_reject_java (Brandt et al. 2021, App. A; via Octofitter), generalised to
    n = 1..3: the geometry columns carry n extra (rejected) records and the residual columns are shifted up, the
    last n residual records being repeats. Find the n geometry rows whose removal makes the chi2 gradient vanish.
    Exhaustive over all n-tuples, evaluated with prefix sums. (Octofitter's detect_corruption only recognises the
    n=3 signature; here every star that fails the orthogonality check is tried with n=1,2,3.)"""
    N=len(t); M=N-n
    F=np.column_stack([p,c,sn,t*c,t*sn]); rf=(res/sres**2)[:M]
    Cs=[np.vstack([np.zeros(5),np.cumsum(rf[:,None]*F[k:k+M],0)]) for k in range(n+1)]
    A=[Cs[k]-Cs[k+1] for k in range(n)]; const=Cs[n][M]
    best=(np.inf,None)
    if n==1:
        v=np.sum((A[0]+const)**2,1); k=int(np.argmin(v)); best=(v[k],(k,))
    elif n==2:
        for i in range(M+1):
            v=np.sum((A[0][i]+A[1][i:]+const)**2,1); k=int(np.argmin(v))
            if v[k]<best[0]: best=(v[k],(i,i+k+1))
    else:
        for i in range(M+1):
            ab=A[0][i]+A[1][i:]+const
            for jj in range(ab.shape[0]):
                v=np.sum((ab[jj]+A[2][i+jj:])**2,1); k=int(np.argmin(v))
                if v[k]<best[0]: best=(v[k],(i,i+jj+1,i+jj+k+2))
    keep=np.ones(N,bool); keep[list(best[1])]=False
    return keep
def solve(t,c,sn,p,res,sr,isol):
    ok=sr>0; t,c,sn,p,res=t[ok],c[ok],sn[ok],p[ok],res[ok]; w=1/sr[ok]**2
    cols=[c,sn,p,c*t,sn*t]
    if isol in(7,9): cols+=[c*(t*t-0.81)/2, sn*(t*t-0.81)/2]
    if isol==9: cols+=[c*(t*t-1.69)*t/6, sn*(t*t-1.69)*t/6]
    A=np.column_stack(cols); AW=A.T*w; Cv=np.linalg.inv(AW@A); d=Cv@(AW@res); sig=np.sqrt(np.diag(Cv))
    return dict(t=t,c=c,sn=sn,p=p,w=w,A=A,Cv=Cv,sig=sig,shift=np.max(np.abs(d[:5])/sig[:5]),n=ok.sum(),nrej=(~ok).sum())
out=[]
hips=R.hip.values; b=np.flatnonzero(np.diff(hips))+1; st=np.r_[0,b]; en=np.r_[b,len(hips)]
IORB=R.iorb.values; E_=R.epoch.values; P=R.parf.values; C=R.cpsi.values; S=R.spsi.values; RES=R.res.values; SR=R.sres.values
for s,e in zip(st,en):
    hip=hips[s]; isol=int(Hd.isol_n.get(hip,5))%10
    t=E_[s:e]; c=C[s:e]; sn=S[s:e]; p=P[s:e]; res=RES[s:e]; sr=SR[s:e]
    if (sr>0).sum()<10: continue
    try: r0=solve(t,c,sn,p,res,sr,isol)
    except np.linalg.LinAlgError: continue
    repaired=0; shift_raw=r0["shift"]
    if shift_raw>0.1 and isol in (5,7,9,1):
        for n in (1,2,3):
            keep=repair(t,c,sn,p,res,np.where(sr>0,sr,np.inf),n)
            try: r1=solve(t[keep],c[keep],sn[keep],p[keep],res[:-n],sr[:-n],isol)
            except np.linalg.LinAlgError: continue
            if r1["shift"]<0.02: r0=r1; repaired=n; break
    t,c,sn,p,w,A,Cv,sig,n=[r0[k] for k in ("t","c","sn","p","w","A","Cv","sig","n")]
    d_shift=r0["shift"]
    # epoch minimising trace of position covariance (5p block)
    ts=-(Cv[0,3]+Cv[1,4])/(Cv[3,3]+Cv[4,4])
    A2=A[:,:2]; B2=np.linalg.solve((A2.T*w)@A2,(A2.T*w)@p)
    A4=A[:,[0,1,3,4]]; B4=np.linalg.solve((A4.T*w)@A4,(A4.T*w)@p)[:2]
    h=Hd.loc[hip]; Catt=Cv@((A.T*w**2)@A)@Cv
    out.append(dict(hip=hip,repaired=repaired,shift_raw=shift_raw,n_used=n,n_rej=r0['nrej'],isol=isol,cov=Cv[:5,:5].ravel(),cov_att=Catt[:5,:5].ravel(),s_med=float(np.median(1/np.sqrt(w))),
        r_ra=sig[0]/h.e_ra,r_dec=sig[1]/h.e_dec,r_plx=sig[2]/h.e_plx,r_pmra=sig[3]/h.e_pmra,r_pmdec=sig[4]/h.e_pmdec,
        shift_max=d_shift,tstar=ts,b2_ra=B2[0],b2_dec=B2[1],b4_ra=B4[0],b4_dec=B4[1],
        tmean=np.sum(w*t)/np.sum(w)))
O=pd.DataFrame(out); O.to_parquet("data/hip2_operators.parquet")
print(len(O))
for i in (5,7,9,1,3):
    q=O[O.isol==i]
    if len(q): print(i,len(q),"err ratio med ra/dec/plx/pmra/pmdec",*[round(q[k].median(),3) for k in("r_ra","r_dec","r_plx","r_pmra","r_pmdec")],
       "| frac within 2%",round(((q.r_ra-1).abs()<0.02).mean(),3),"| resid shift>0.1sig",round((q.shift_max>0.1).mean(),4),(q.shift_max>0.1).sum())
print("failed raw check",(O.shift_raw>0.1).sum(),"| repaired by n=1/2/3:",[(O.repaired==k).sum() for k in (1,2,3)],"| still inconsistent",(O.shift_max>0.1).sum())

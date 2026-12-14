"""Why is the held-out rotation chi2/dof 1.40 (35_rotation_checks.py)? Tests asked for by the PI (2026-12-01); not part of run_all.
Same half fits and (G, colour) cells as 35. For each held-out half:
  (a) only the quietest stars: marker class 0 (marker significance < 1) and p_core > 0.95
  (b) robust cell estimates: Huber IRLS (c = 1.5) on the whitened residuals
  (a') marker class 0 with p_core > 0.5, p_core > 0.95 alone, and p_core 0.5-0.95 alone (a cut on p_core truncates the residuals)
  (c) errors from a sky-block bootstrap (HEALPix nside 16 blocks, 3.7 deg; 300 resamplings) instead of the formal ones
  (e) errors from a sandwich with each star's mixture-averaged covariance (core + posterior-weighted companion variance)
  (d) coherence of the two independent halves cell by cell: correlation of the pulls, and chi2 of the half-sum and half-difference
usage: CAL_WORKDIR=runs/dr3_v0.1 41_rotation_heldout_robustness.py"""
import os, sys, json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, healpy as hp
import calmodel as cm
from calib import rot_design
from scipy.stats import chi2 as chi2d
S0=cm.load_sample(); d0=S0["d"]; GB=[-9,5,6,7,8,9,10,11,20]; CBn=[-9,0.5,0.8,1.1,1.5,9]; rng=np.random.default_rng(41)
res={}
for half in (0,1):
    F=json.load(open(f"data/unified_final_half{half}.json")); ho=(d0.hip.values%2)==half
    S={k:(v[ho] if isinstance(v,np.ndarray) and len(v)==S0["N"] else v) for k,v in S0.items()}; S["d"]=d=d0[ho].reset_index(drop=True); S["N"]=len(d)
    X,_=cm.mean_design(d,F["options"]["mean"],int(F["options"]["L"])); cls,ncls=cm.classes(d,F["options"])
    M=cm.Model(S,X,cls,ncls,active=[]); M.par.update(F["par"]); M.w=np.array(F["w"]); M.pi=np.array(F["pi"]); M.beta=np.array(F["beta"]); s=M.summary()
    r=s["resid"][:,:2]; Ci=np.linalg.inv(s["core_cov"][:,:2,:2]); L=np.linalg.cholesky(Ci); pc=s["p_core"]
    _,tt=M.loglik(M.logp()); ll_=M.loglik(M.logp())[0]; gam=np.exp(tt-ll_).sum(1)      # (J, N): posterior of each companion component
    Cpost=s["core_cov"][:,:2,:2]+np.einsum("jn,jn->n",gam,M.e)[:,None,None]*np.eye(2)[None]      # mixture-averaged position covariance per star
    M0,M1=rot_design(d.ra_p.values,d.dec_p.values); Mr=np.stack([M0,M1],1); G=d.phot_g_mean_mag.values; c=d.bp_rp.values
    blk=hp.ang2pix(16,np.radians(90-d.dec_p.values),np.radians(d.ra_p.values))
    for i in range(len(GB)-1):
        for j in range(len(CBn)-1):
            cell=(G>=GB[i])&(G<GB[i+1])&(c>=CBn[j])&(c<CBn[j+1])
            for test,k in (("all p_core>0.5",cell&(pc>0.5)),("quiet",cell&(pc>0.95)&(cls==0)),("marker class 0, p_core>0.5",cell&(pc>0.5)&(cls==0)),("p_core>0.95",cell&(pc>0.95)),("p_core 0.5-0.95",cell&(pc>0.5)&(pc<=0.95))):
                if k.sum()<30: continue
                ix=np.flatnonzero(k)
                def est(idx,huber=False):
                    W=pc[idx,None,None]*Ci[idx]; w=np.ones(len(idx))
                    for _ in range(20 if huber else 1):
                        Wk=W*w[:,None,None]; Nm=np.einsum("nai,nab,nbj->ij",Mr[idx],Wk,Mr[idx]); e=np.linalg.solve(Nm,np.einsum("nai,nab,nb->i",Mr[idx],Wk,r[idx]))
                        if not huber: break
                        z=np.einsum("nba,nb->na",L[idx],r[idx]-np.einsum("nai,i->na",Mr[idx],e)); u=np.sqrt((z**2).sum(1)/2); w=np.where(u<1.5,1.0,1.5/u)
                    return e,np.linalg.inv(np.einsum("nai,nab,nbj->ij",Mr[idx],W,Mr[idx]))
                e,Cv=est(ix); eh,_=est(ix,True)
                W_=pc[ix,None,None]*Ci[ix]; Cs=Cv@np.einsum("nai,nab,nbc,ncd,ndj->ij",Mr[ix],W_,Cpost[ix],W_,Mr[ix])@Cv      # sandwich with the mixture-averaged covariance
                ub=np.unique(blk[ix]); bi={b:ix[blk[ix]==b] for b in ub}; boots=[]
                for _ in range(300):
                    pick=rng.choice(ub,len(ub),replace=True); idx=np.concatenate([bi[b] for b in pick]); boots.append(est(idx)[0])
                Cb=np.cov(np.array(boots).T)
                res[(half,test,i,j)]=dict(N=len(ix),e=e,eh=eh,Cv=Cv,Cb=Cb,Cs=Cs)
rows=[]
for test in ("all p_core>0.5","quiet","marker class 0, p_core>0.5","p_core>0.95","p_core 0.5-0.95"):
    keys=[k for k in res if k[1]==test]; dof=3*len(keys)
    x_f=sum(float(res[k]["e"]@np.linalg.solve(res[k]["Cv"],res[k]["e"])) for k in keys)
    x_h=sum(float(res[k]["eh"]@np.linalg.solve(res[k]["Cv"],res[k]["eh"])) for k in keys)
    x_b=sum(float(res[k]["e"]@np.linalg.solve(res[k]["Cb"],res[k]["e"])) for k in keys)
    x_s=sum(float(res[k]["e"]@np.linalg.solve(res[k]["Cs"],res[k]["e"])) for k in keys)
    ratio=np.median([np.sqrt(np.trace(res[k]["Cb"])/np.trace(res[k]["Cv"])) for k in keys])
    pairs=[(k,(1-k[0],)+k[1:]) for k in keys if k[0]==0 and (1-k[0],)+k[1:] in res]
    z0=np.concatenate([res[a]["e"]/np.sqrt(np.diag(res[a]["Cv"])) for a,b in pairs]); z1=np.concatenate([res[b]["e"]/np.sqrt(np.diag(res[b]["Cv"])) for a,b in pairs])
    xs=sum(float((res[a]["e"]+res[b]["e"])@np.linalg.solve(res[a]["Cv"]+res[b]["Cv"],res[a]["e"]+res[b]["e"])) for a,b in pairs)
    xd=sum(float((res[a]["e"]-res[b]["e"])@np.linalg.solve(res[a]["Cv"]+res[b]["Cv"],res[a]["e"]-res[b]["e"])) for a,b in pairs)
    rows.append(dict(test=test,cells=len(keys),dof=dof,chi2_dof_formal=round(x_f/dof,3),chi2_dof_huber=round(x_h/dof,3),chi2_dof_block_bootstrap=round(x_b/dof,3),chi2_dof_mixture_sandwich=round(x_s/dof,3),
        median_sigma_bootstrap_over_formal=round(float(ratio),3),half_pull_correlation=round(float(np.corrcoef(z0,z1)[0,1]),3),n_pairs=len(pairs),
        chi2_dof_half_sum=round(xs/(3*len(pairs)),3),chi2_dof_half_difference=round(xd/(3*len(pairs)),3)))
T=pd.DataFrame(rows); pd.set_option("display.width",250); print(T.T.to_string()); T.to_csv("data/test_rotation_heldout_robustness.csv",index=False)
print("chi2/dof expected 1 +- %.3f for 231 dof"%np.sqrt(2/231))
# cells whose rotation repeats in both halves (|pull| > 2.5 in the same axis with the same sign in both)
for a in [k for k in res if k[0]==0 and k[1]=="all p_core>0.5"]:
    b=(1,)+a[1:]
    if b not in res: continue
    za=res[a]["e"]/np.sqrt(np.diag(res[a]["Cv"])); zb=res[b]["e"]/np.sqrt(np.diag(res[b]["Cv"]))
    for ax in range(3):
        if abs(za[ax])>2.5 and abs(zb[ax])>2.5 and np.sign(za[ax])==np.sign(zb[ax]):
            print(f"  coherent: G {GB[a[2]]}-{GB[a[2]+1]}, BP-RP {CBn[a[3]]}-{CBn[a[3]+1]}, axis {'xyz'[ax]}: pulls {za[ax]:.1f}, {zb[ax]:.1f}; d_eps {res[a]['e'][ax]:.3f}, {res[b]['e'][ax]:.3f} mas")

"""Tests of the calibration's design decisions, runnable on any release (2026-11-26).
A. Is the spatial correlation of the position residuals a property of Hipparcos or of Gaia?
   A1 pair correlation of the Hipparcos-Gaia PARALLAX difference (Gaia parallax systematics are ~100x smaller than
      Hipparcos errors, so any correlation there is Hipparcos'); A2 pair covariance of the position residual in mas^2,
      split by magnitude (the Hipparcos formal variance changes by ~10x from G 6-7 to G > 10, the Gaia term does not).
B. The frame model is fitted once with core probabilities computed BEFORE it is removed: iterate to convergence.
C. Held-out test of the frame correction and of its stated uncertainty (5 folds): pulls of cell means on the sky.
D. Do the degree 2-6 harmonics alias the magnitude and colour terms? Refit them after the frame model, and compare
   the fields fitted independently on the bright and faint halves.
Writes data/test_design_*.csv and prints the tables."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json, glob
from scipy.spatial import cKDTree
from calib import rot_design, vsh
import importlib; fc=importlib.import_module("frame_basis")
pd.set_option("display.width",220)
m=pd.read_parquet("data/hip_dr3_residuals.parquet")
S=[]
for f in glob.glob("data/fit_L1_plx_uw_kG0_G*_joint.json"):
    F=json.load(open(f)); s=pd.read_parquet(f.replace(".json","_stars.parquet"))[["hip"]]
    s["kH"],s["aH"],s["kG"],s["plx_off"]=F["kH"],F["aH"],F["kG"],F["plx_offset"]; S.append(s)
GF=json.load(open("data/fit_L1_plx_uw_kG0.json"))
d=m.merge(pd.concat(S),on="hip").merge(pd.read_parquet("data/fit_L1_plx_uw_kG0_stars.parquet")[["hip","p_core"]],on="hip")
d=d[np.isfinite(d.bp_rp)].reset_index(drop=True); N=len(d)
def cov(d,kH,aH,kG):
    va=kH**2*d.ch_aa*d.uw**2+aH**2+kG**2*d.cg_aa+(d.grv_a*d.sig_rv)**2; vd=kH**2*d.ch_dd*d.uw**2+aH**2+kG**2*d.cg_dd+(d.grv_d*d.sig_rv)**2
    c=kH**2*d.ch_ad*d.uw**2+kG**2*d.cg_ad+d.grv_a*d.grv_d*d.sig_rv**2; return va.values,c.values,vd.values
va,cad,vd=cov(d,d.kH,d.aH,d.kG); det=va*vd-cad**2
def wls(Xa,Xd,ra,rd,w):
    Paa,Pdd,Pad=vd/det*w,va/det*w,-cad/det*w
    Nm=(Xa.T*Paa)@Xa+(Xd.T*Pdd)@Xd+(Xa.T*Pad)@Xd+(Xd.T*Pad)@Xa
    b=Xa.T@(Paa*ra+Pad*rd)+Xd.T@(Pdd*rd+Pad*ra); Cb=np.linalg.pinv(Nm); return Cb@b,Cb,Nm
def chi2(ra,rd,w): return float(np.sum(w*(vd*ra**2+va*rd**2-2*cad*ra*rd)/det))
def whiten(ra,rd):
    l11=np.sqrt(va); l21=cad/l11; l22=np.sqrt(vd-l21**2); z1=ra/l11; return z1,(rd-l21*z1)/l22
def uv(ra,dec):
    ra=np.radians(ra);dec=np.radians(dec);return np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
Xa,Xd=fc.design(d.ra_p.values,d.dec_p.values,d.phot_g_mean_mag.values,d.bp_rp.values)
r0a,r0d=d.dra.values,d.ddec.values; pc=d.p_core.values
beta0,Cb0,_=wls(Xa,Xd,r0a,r0d,pc); ra1,rd1=r0a-Xa@beta0,r0d-Xd@beta0
print(f"sample {N}; frame model as shipped: core-weighted chi2 {chi2(r0a,r0d,pc):.0f} -> {chi2(ra1,rd1,pc):.0f}")

# ---------------- A. whose spatial correlation? ----------------
print("\n== A1. pair correlation: position residual (whitened, frame model removed) vs Hipparcos-Gaia parallax difference")
z1,z2=whiten(ra1,rd1)
zp=((d.plx-d.parallax-d.plx_off)/np.sqrt((d.kH*d.e_plx)**2+(1.3*d.parallax_error)**2)).values
core=(pc>0.5)&(np.abs(zp)<4); X=uv(d.ra_p.values,d.dec_p.values)
ix=np.flatnonzero(core); tr=cKDTree(X[ix]); pr=tr.query_pairs(2*np.sin(np.radians(5)/2),output_type="ndarray"); i,j=ix[pr[:,0]],ix[pr[:,1]]
sep=np.degrees(np.arccos(np.clip((X[i]*X[j]).sum(1),-1,1)))
G=d.phot_g_mean_mag.values; sH2=0.5*(d.kH**2*(d.ch_aa+d.ch_dd)*d.uw**2).values; sG2=0.5*(d.kG**2*(d.cg_aa+d.cg_dd)).values
rows=[]; edges=((0,0.1),(0.1,0.25),(0.25,0.5),(0.5,1),(1,2),(2,3.5),(3.5,5))
for lo,hi in edges:
    k=(sep>=lo)&(sep<hi); n=k.sum(); a,b=i[k],j[k]
    cpos=0.5*(np.mean(z1[a]*z1[b])+np.mean(z2[a]*z2[b])); cplx=np.mean(zp[a]*zp[b])
    rows.append((f"{lo}-{hi}",n,round(cpos,4),round(1/np.sqrt(2*n),4),round(cplx,4),round(1/np.sqrt(n),4)))
A1=pd.DataFrame(rows,columns=["sep [deg]","pairs","corr position","1-sigma","corr parallax diff","1-sigma "]); print(A1.to_string(index=False)); A1.to_csv("data/test_design_paircorr.csv",index=False)
print("\n== A2. pair covariance of the position residual [mas^2] by magnitude class of BOTH stars (frame model removed)")
rows=[]
for lab,lo,hi in (("G<7",0,7),("G 7-8",7,8),("G 8-9",8,9),("G>9",9,99)):
    cl=(G[i]>=lo)&(G[i]<hi)&(G[j]>=lo)&(G[j]<hi)
    for slo,shi in ((0,0.5),(0.5,2),(2,5)):
        k=cl&(sep>=slo)&(sep<shi); n=k.sum(); a,b=i[k],j[k]
        if n<200: continue
        pr_=0.5*(ra1[a]*ra1[b]+rd1[a]*rd1[b]); c=np.mean(pr_); e=np.std(pr_)/np.sqrt(n)
        rows.append((lab,f"{slo}-{shi}",n,round(c,3),round(e,3),round(np.median(sH2[np.r_[a,b]]),2),round(np.median(sG2[np.r_[a,b]]),2),round(c/np.median(sH2[np.r_[a,b]]),3),round(c/np.median(sG2[np.r_[a,b]]),3)))
A2=pd.DataFrame(rows,columns=["class","sep [deg]","pairs","cov [mas2]","err","Hip var [mas2]","Gaia var [mas2]","cov/Hip var","cov/Gaia var"]); print(A2.to_string(index=False)); A2.to_csv("data/test_design_paircov.csv",index=False)

# ---------------- B. frame model iterated with the mixture ----------------
print("\n== B. frame model iterated: core probability recomputed after removing the frame term (global mixture parameters)")
w=np.array(GF["w"]); SC=np.array(GF["scales"]); plx=d.parallax.values
vaG,cG,vdG=cov(d,GF["kH"],GF["aH"],GF["kG"])
def pcore(ra,rd):
    lp=[]
    for wj,ej in zip(w,[np.zeros(N)]+[(s*plx)**2 for s in SC]+[np.full(N,300.0**2)]):
        a=vaG+ej; c=vdG+ej; dt=a*c-cG**2; lp.append(np.log(wj+1e-300)-0.5*np.log(dt)-0.5*(c*ra**2-2*cG*ra*rd+a*rd**2)/dt)
    lp=np.array(lp); return np.exp(lp[0]-np.logaddexp.reduce(lp,0))
print("  check: recomputed p_core (rotation only) vs stored, max abs diff:",f"{np.max(np.abs(pcore(r0a-pd.read_parquet('data/fit_L1_plx_uw_kG0_stars.parquet').set_index('hip').mean_a.reindex(d.hip).values,r0d-pd.read_parquet('data/fit_L1_plx_uw_kG0_stars.parquet').set_index('hip').mean_d.reindex(d.hip).values)-pc)):.2e}")
beta=beta0.copy(); p=pc.copy(); hist=[]
for it in range(8):
    p=pcore(r0a-Xa@beta,r0d-Xd@beta); bn,Cbn,_=wls(Xa,Xd,r0a,r0d,p); hist.append(float(np.max(np.abs(Xa@(bn-beta))))); beta=bn
print("  max change of the correction per iteration [mas]:",np.round(hist,4))
fa0,fd0,fa1,fd1=Xa@beta0,Xd@beta0,Xa@beta,Xd@beta; rows=[]
for lo,hi in ((0,4),(4,5),(5,6),(6,7),(7,10),(10,11),(11,20)):
    k=(G>=lo)&(G<hi); rows.append((f"{lo}-{hi}",k.sum(),round(np.median(np.hypot(fa0,fd0)[k]),3),round(np.median(np.hypot(fa1,fd1)[k]),3),round(np.median(np.hypot(fa1-fa0,fd1-fd0)[k]),3),round(np.max(np.hypot(fa1-fa0,fd1-fd0)[k]),3),round(pc[k].mean(),3),round(p[k].mean(),3)))
B=pd.DataFrame(rows,columns=["G","N","median |corr| once","iterated","median |change|","max |change|","mean p_core once","iterated "]); print(B.to_string(index=False)); B.to_csv("data/test_design_frame_iter.csv",index=False)

# ---------------- C. held-out test of the frame correction and its uncertainty ----------------
print("\n== C. held-out (5-fold) frame correction: pulls of cell means, cells = equal-area sky cells x magnitude class")
fold=d.hip.values%5; pa=np.zeros(N); pdd=np.zeros(N); pvar=np.zeros(N)
for f in range(5):
    tr_=fold!=f; te=~tr_
    Paa,Pdd,Pad=vd/det*pc,va/det*pc,-cad/det*pc
    Nm=(Xa[tr_].T*Paa[tr_])@Xa[tr_]+(Xd[tr_].T*Pdd[tr_])@Xd[tr_]+(Xa[tr_].T*Pad[tr_])@Xd[tr_]+(Xd[tr_].T*Pad[tr_])@Xa[tr_]
    b=Xa[tr_].T@(Paa[tr_]*r0a[tr_]+Pad[tr_]*r0d[tr_])+Xd[tr_].T@(Pdd[tr_]*r0d[tr_]+Pad[tr_]*r0a[tr_]); Cb=np.linalg.pinv(Nm); bt=Cb@b
    pa[te]=Xa[te]@bt; pdd[te]=Xd[te]@bt; pvar[te]=0.5*(np.einsum("ij,ij->i",Xa[te]@Cb,Xa[te])+np.einsum("ij,ij->i",Xd[te]@Cb,Xd[te]))
print(f"  core-weighted chi2: none {chi2(r0a,r0d,pc):.0f}; in-sample {chi2(ra1,rd1,pc):.0f}; held-out {chi2(r0a-pa,r0d-pdd,pc):.0f}  (42 parameters)")
M0,M1=rot_design(d.ra_p.values,d.dec_p.values); g0,_,_=wls(M0,M1,r0a,r0d,pc)
def cells(nside_ra,nband):
    return (np.floor((np.sin(np.radians(d.dec_p.values))+1)/2*nband).clip(0,nband-1)*nside_ra+np.floor(d.ra_p.values/360*nside_ra).clip(0,nside_ra-1)).astype(int)
rows=[]
for lab,(nr,nb) in (("48 cells (~29 deg)",(8,6)),("192 (~15 deg)",(16,12)),("768 (~7 deg)",(32,24)),("3072 (~3.7 deg)",(64,48))):
    c=cells(nr,nb)
    for glab,gk in (("all",np.ones(N,bool)),("G<6.5",G<6.5),("G 6.5-9",(G>=6.5)&(G<9)),("G>9",G>=9)):
        out=[lab,glab]
        for name,(xa,xd) in (("none",(r0a,r0d)),("global rotation",(r0a-M0@g0,r0d-M1@g0)),("frame model (held-out)",(r0a-pa,r0d-pdd))):
            # soft core weights (no cut) and a sandwich variance for the cell mean: unbiased for independent stars whatever
            # the error calibration, so a pull rms above 1 measures structure BETWEEN cells only
            k=gk; df=pd.DataFrame(dict(c=c[k],wa=(pc/va)[k],wd=(pc/vd)[k],xa=xa[k],xd=xd[k]))
            df["sa"]=df.wa*df.xa; df["sd"]=df.wd*df.xd; df["qa"]=df.sa**2; df["qd"]=df.sd**2
            g=df.groupby("c").agg(wa=("wa","sum"),wd=("wd","sum"),sa=("sa","sum"),sd=("sd","sum"),qa=("qa","sum"),qd=("qd","sum"),n=("xa","size")); g=g[g.n>=8]
            mean=np.r_[g.sa/g.wa,g.sd/g.wd]; evar=np.r_[g.qa/g.wa**2,g.qd/g.wd**2]; pull=mean/np.sqrt(evar)
            ex=np.mean(mean**2-evar)   # excess variance of the cell means over their noise [mas^2]
            out+=[round(float(np.sqrt(np.mean(pull**2))),2),round(float(np.sign(ex)*np.sqrt(abs(ex))),3)]
        out.append(len(g)); rows.append(out)
C=pd.DataFrame(rows,columns=["cells","mag","pull rms: none","excess [mas]","pull rms: rotation","excess [mas] ","pull rms: frame model","excess [mas]  ","cells used"]); print(C.to_string(index=False)); C.to_csv("data/test_design_frame_heldout.csv",index=False)
print(f"  median stated 1-sigma of the frame correction: {np.sqrt(np.median(pvar)):.3f} mas (excess columns: rms of the true cell means beyond noise; noise = sandwich variance, stars independent)")

# ---------------- D. harmonics after the magnitude/colour model ----------------
print("\n== D. degree 2-6 harmonics before and after the magnitude+colour frame model")
from calib import vsh_degree
Va,Vd,names=vsh(d.ra_p.values,d.dec_p.values,6); hi_=vsh_degree(6)>=2
def fit_h(ra,rd,wt):
    Paa,Pdd,Pad=vd/det*wt,va/det*wt,-cad/det*wt
    Nm=(Va.T*Paa)@Va+(Vd.T*Pdd)@Vd+(Va.T*Pad)@Vd+(Vd.T*Pad)@Va; b=Va.T@(Paa*ra+Pad*rd)+Vd.T@(Pdd*rd+Pad*ra); Cb=np.linalg.inv(Nm); bt=Cb@b
    c2=float(bt[hi_]@np.linalg.inv(Cb[np.ix_(hi_,hi_)])@bt[hi_]); k=wt>0
    return bt,Cb,c2,float(np.sqrt(np.mean((Va[k][:,hi_]@bt[hi_])**2+(Vd[k][:,hi_]@bt[hi_])**2)/1))
rows=[]
for lab,(xa,xd) in (("raw residual",(r0a,r0d)),("after frame model",(ra1,rd1))):
    bt,Cb,c2,rms=fit_h(xa,xd,pc); rows.append((lab,"all",int(hi_.sum()),round(c2),round(rms/np.sqrt(2),3)))
half={"bright half (G<8.2)":G<8.2,"faint half (G>=8.2)":G>=8.2}; H={}
for lab,k in half.items():
    bt,Cb,c2,rms=fit_h(ra1,rd1,pc*k); H[lab]=(bt[hi_],np.sqrt(np.diag(Cb))[hi_]); rows.append(("after frame model",lab,int(hi_.sum()),round(c2),round(rms/np.sqrt(2),3)))
D=pd.DataFrame(rows,columns=["residual","sample","terms l>=2","chi2 (expect ~terms)","field rms per coord [mas]"]); print(D.to_string(index=False))
(b1,e1),(b2,e2)=H.values(); wgt=1/(e1**2+e2**2)
r=np.sum(wgt*b1*b2)/np.sqrt(np.sum(wgt*b1**2)*np.sum(wgt*b2**2)); sl=np.sum(wgt*b1*b2)/np.sum(wgt*b2**2)
rng=np.random.default_rng(1); null=[np.sum(wgt*b1*q)/np.sqrt(np.sum(wgt*b1**2)*np.sum(wgt*q**2)) for q in (rng.permutation(b2) for _ in range(2000))]
print(f"  bright-half vs faint-half coefficients (90 terms): correlation {r:.2f} (permutation null sd {np.std(null):.2f}), slope bright-on-faint {sl:.2f}")
D.to_csv("data/test_design_harmonics.csv",index=False)

# ---------------- E. how much sky structure is predictable?  held-out chi2 against harmonic degree ----------------
print("\n== E. held-out (5-fold) core-weighted chi2 of a harmonic field of degree L fitted on top of the frame model")
rows=[]; base=chi2(r0a-pa,r0d-pdd,pc)
for L in (1,2,4,6,8,10,12,16,20):
    Va,Vd,_=vsh(d.ra_p.values,d.dec_p.values,L); ha=np.zeros(N); hd=np.zeros(N); Paa,Pdd,Pad=vd/det*pc,va/det*pc,-cad/det*pc
    for f in range(5):
        t=fold!=f; e=~t; xa,xd=r0a-pa,r0d-pdd
        Nm=(Va[t].T*Paa[t])@Va[t]+(Vd[t].T*Pdd[t])@Vd[t]+(Va[t].T*Pad[t])@Vd[t]+(Vd[t].T*Pad[t])@Va[t]
        b=Va[t].T@(Paa[t]*xa[t]+Pad[t]*xd[t])+Vd[t].T@(Pdd[t]*xd[t]+Pad[t]*xa[t]); bt=np.linalg.solve(Nm+1e-9*np.eye(len(b)),b); ha[e]=Va[e]@bt; hd[e]=Vd[e]@bt
    c2=chi2(r0a-pa-ha,r0d-pdd-hd,pc); rows.append((L,Va.shape[1],round(c2),round(base-c2),round(np.sqrt(np.mean(ha**2+hd**2)/2),3)))
E=pd.DataFrame(rows,columns=["L","terms","held-out chi2","gain vs frame model only","field rms per coord [mas]"]); print(E.to_string(index=False)); E.to_csv("data/test_design_harmonics_cv.csv",index=False)

# ---------------- F. Hipparcos error model from the parallax difference: scale per magnitude bin, or scale + floor? ----------------
print("\n== F. Hipparcos parallax error model (Hip - Gaia parallax; Gaia error x1.3; core + 3 mas outlier component)")
from scipy.optimize import minimize
dp=(d.plx-d.parallax).values; e2=d.e_plx.values**2; g2=(1.3*d.parallax_error.values)**2; hp=d.hp_mag.values
hb=np.digitize(hp,[5,6,7,8,9,10,11]); nb=8
def nll(v,off,fo):
    x=dp-off; n1=np.exp(-0.5*x*x/v)/np.sqrt(2*np.pi*v); v2=v+9.0; n2=np.exp(-0.5*x*x/v2)/np.sqrt(2*np.pi*v2); return -np.sum(np.log((1-fo)*n1+fo*n2+1e-300))
models={"k per Hp bin (8)":(lambda t:np.exp(t[:nb])[hb]**2*e2+g2,np.zeros(nb)),
        "global k + floor a":(lambda t:np.exp(t[0])**2*e2+np.exp(t[1])**2+g2,np.log([1.0,0.5])),
        "floor a only (k=1)":(lambda t:e2+np.exp(t[0])**2+g2,np.log([0.5])),
        "k per Hp bin + floor a":(lambda t:np.exp(t[:nb])[hb]**2*e2+np.exp(t[nb])**2+g2,np.r_[np.zeros(nb),np.log(0.3)]),
        "global k + floor per Hp bin":(lambda t:np.exp(t[0])**2*e2+np.exp(t[1:1+nb])[hb]**2+g2,np.r_[0.0,np.log(np.full(nb,0.5))])}
rows=[]; Z={}
for name,(vf,t0) in models.items():
    f=lambda t:nll(vf(t[:-2]),t[-2],1/(1+np.exp(-t[-1]))); o=minimize(f,np.r_[t0,0.08,-3.0],method="L-BFGS-B"); o=minimize(f,o.x,method="Nelder-Mead",options=dict(maxiter=20000,xatol=1e-5,fatol=1e-4))
    Z[name]=(dp-o.x[-2])/np.sqrt(vf(o.x[:-2])); rows.append((name,len(o.x),round(-o.fun,1),np.round(np.exp(o.x[:-2]),3).tolist(),round(o.x[-2],4),round(1/(1+np.exp(-o.x[-1])),4)))
Fm=pd.DataFrame(rows,columns=["model","npar","lnL","parameters (scales, then floors [mas])","offset [mas]","outlier frac"]); Fm["dlnL"]=Fm.lnL-Fm.lnL.iloc[0]; print(Fm.to_string(index=False)); Fm.to_csv("data/test_design_plx_errmodel.csv",index=False)
mad=lambda x:1.4826*np.median(np.abs(x-np.median(x)))
print("  robust width of the normalised parallax difference by Hp bin:")
print(pd.DataFrame({**{"Hp bin":["<5","5-6","6-7","7-8","8-9","9-10","10-11",">11"],"N":np.bincount(hb,minlength=nb),"median e_plx":[round(np.median(np.sqrt(e2[hb==b])),2) for b in range(nb)]},**{n:[round(mad(z[hb==b]),3) for b in range(nb)] for n,z in Z.items()}}).to_string(index=False))
print("\n== A3. pair covariance of the parallax difference [mas^2] by Hp class of both stars (is the correlated part a constant floor?)")
rows=[]; xp=dp-np.median(dp); okp=np.abs(zp)<4
for lab,lo,hi in (("Hp<7",0,7),("Hp 7-8",7,8),("Hp 8-9",8,9),("Hp>9",9,99)):
    cl=(hp[i]>=lo)&(hp[i]<hi)&(hp[j]>=lo)&(hp[j]<hi)
    for slo,shi in ((0,0.5),(0.5,1),(1,2),(2,5)):
        k=cl&(sep>=slo)&(sep<shi); n=k.sum()
        if n<200: continue
        a,b=i[k],j[k]; q=xp[a]*xp[b]; rows.append((lab,f"{slo}-{shi}",n,round(np.mean(q),3),round(np.std(q)/np.sqrt(n),3),round(np.median(e2[np.r_[a,b]]),2)))
A3=pd.DataFrame(rows,columns=["class","sep [deg]","pairs","cov [mas2]","err","median catalogue var [mas2]"]); print(A3.to_string(index=False)); A3.to_csv("data/test_design_plx_paircov.csv",index=False)

"""Is the published Tycho-2 error ellipse of the observed position rotated by 90 degrees? (TGCA v5.2 finding; comparison
note of 2026-11-30, item 1.) Rotated means: the RA* and Dec errors swapped and the sign of the correlation changed,
C_rot = R C R' with R a quarter turn.

Gaia-independent test: Tycho-2 observed position minus the Hipparcos (2007) position propagated to the Tycho epochs, for
plain single-star five-parameter Hipparcos stars with one Tycho-2 entry of normal treatment. The Hipparcos covariance at
the Tycho epoch (diagonal, catalogue errors) is added. Also the same with Gaia instead of Hipparcos for Tycho-only stars.
Robust widths of z = residual / sqrt(marginal variance), per V_T bin and for |sin(ecliptic latitude)| < 0.3, and the
2-D likelihood of each ellipse (core + broad outlier component, one free scale per V_T bin).
TGCA prediction: published widths 1.24/0.99 (RA*/Dec) overall and 1.47/0.87 at |sin b| < 0.3; rotated about 1.10/1.10.
Writes data/test_tycho_ellipse.csv."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd
mad=lambda x:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
EPS=np.radians(23.4392911)
def sinb(ra,dec):
    a,d=np.radians(ra),np.radians(dec); return np.sin(d)*np.cos(EPS)-np.cos(d)*np.sin(EPS)*np.sin(a)
# ---- Tycho-2 minus Hipparcos (no Gaia)
h=pd.read_csv("data/hip2.csv")[["hip","ra","dec","pm_ra","pm_de","e_ra_rad","e_de_rad","e_pm_ra","e_pm_de","sn"]]
t=pd.read_csv("data/tycho2_hip.csv"); t=t[np.isfinite(t.ra_deg)&np.isfinite(t.ep_ra1990)&np.isfinite(t.e_ra_deg)]
t=t[t.hip.map(t.groupby("hip").size())==1]; t=t[t.posflg.fillna(" ").astype(str).str.strip()==""]
x=t.drop(columns=["ra","dec","pm_ra","pm_de","e_pm_ra","e_pm_de"],errors="ignore").merge(h[h.sn==5],on="hip")
ta=x.ep_ra1990+1990-cfg.HIP_EPOCH; td=x.ep_de1990+1990-cfg.HIP_EPOCH
A=pd.DataFrame(dict(vt=x.vt_mag,sb=sinb(x.ra,x.dec),ea=x.e_ra_deg,ed=x.e_de_deg,rho=x["corr"].fillna(0),
  ra=((x.ra_deg-x.ra+180)%360-180)*np.cos(np.radians(x.dec))*3.6e6-x.pm_ra*ta, rd=(x.de_deg-x.dec)*3.6e6-x.pm_de*td,
  va=x.e_ra_rad**2+(ta*x.e_pm_ra)**2, vd=x.e_de_rad**2+(td*x.e_pm_de)**2))
# ---- Tycho-2 minus Gaia, Tycho-only stars
g=pd.read_parquet("data/tycho_dr3_residuals.parquet"); g=g[(~g.is_hip)&(g.posflg.fillna(" ").astype(str).str.strip()=="")]
em=(g.ep_ra1990+g.ep_de1990)/2+1990; dt=cfg.REF_EPOCH-em
B=pd.DataFrame(dict(vt=g.vt_mag,sb=sinb(g.ra_deg,g.de_deg),ea=g.e_ra_deg,ed=g.e_de_deg,rho=g["corr"].fillna(0),ra=g.dra,rd=g.ddec,
  va=g.ra_error**2+(dt*g.pmra_error)**2-2*dt*g.ra_pmra_corr*g.ra_error*g.pmra_error, vd=g.dec_error**2+(dt*g.pmdec_error)**2-2*dt*g.dec_pmdec_corr*g.dec_error*g.pmdec_error))
def cov(D,rot):
    a,d=(D.ed,D.ea) if rot else (D.ea,D.ed); c=(-1 if rot else 1)*D.rho*D.ea*D.ed
    return a**2+D.va, c, d**2+D.vd
def lnl(D,rot,bins):
    """max over one scale per bin of sum log [0.95 N(r; s^2 C) + 0.05 N(r; 25 s^2 C)]"""
    caa,cad,cdd=cov(D,rot); det=caa*cdd-cad**2; q=(cdd*D.ra**2-2*cad*D.ra*D.rd+caa*D.rd**2)/det; tot=0
    for k in np.unique(bins):
        m=(bins==k).values; best=-np.inf
        for s in np.arange(0.6,2.0,0.02):
            l=np.log(0.95*np.exp(-0.5*q[m]/s**2)/s**2+0.05*np.exp(-0.5*q[m]/(25*s**2))/(25*s**2))-0.5*np.log(det[m])-np.log(2*np.pi); best=max(best,l.sum())
        tot+=best
    return tot
rows=[]
VB=[0,7,8,9,10,10.5,11,11.5,12,14]
for lab,D in (("Tycho-Hipparcos (no Gaia)",A),("Tycho-Gaia, Tycho-only",B)):
    D=D[np.isfinite(D.ra)&np.isfinite(D.rd)&(D.ea>0)&(D.ed>0)].reset_index(drop=True); bins=pd.cut(D.vt,VB,labels=False)
    for rot in (False,True):
        caa,cad,cdd=cov(D,rot); za=D.ra/np.sqrt(caa); zd=D.rd/np.sqrt(cdd)
        def add(sub,k): rows.append((lab,"rotated" if rot else "published",sub,int(k.sum()),round(mad(za[k]),3),round(mad(zd[k]),3)))
        add("all",np.ones(len(D),bool)); add("|sin b|<0.3",(np.abs(D.sb)<0.3).values); add("|sin b|>0.7",(np.abs(D.sb)>0.7).values)
        for i in range(len(VB)-1):
            k=(bins==i).values
            if k.sum()>=300: add(f"VT {VB[i]}-{VB[i+1]}",k); add(f"VT {VB[i]}-{VB[i+1]}, |sin b|<0.3",k&(np.abs(D.sb)<0.3).values)
        rows.append((lab,"rotated" if rot else "published","lnL (core+outlier, scale per VT bin)",len(D),round(lnl(D,rot,bins),1),np.nan))
T=pd.DataFrame(rows,columns=["test","ellipse","subset","N","width_ra","width_dec"]); pd.set_option("display.width",200); pd.set_option("display.max_rows",500)
print(T.to_string(index=False)); T.to_csv("data/test_tycho_ellipse.csv",index=False)
for lab in T.test.unique():
    q=T[(T.test==lab)&T.subset.str.startswith("lnL")]; print(f"{lab}: lnL(rotated) - lnL(published) = {q.width_ra.values[1]-q.width_ra.values[0]:.1f}")
# the published ellipse: how anisotropic is it, and where does the correlation come from?
print("median e_ra/e_dec (published):",round(float(np.median(A.ea/A.ed)),3),"Hipparcos stars;",round(float(np.median(B.ea/B.ed)),3),"Tycho-only; |corr| median",round(float(np.median(np.abs(B.rho))),2))
# ---- short-scale correlated Tycho-2 error without Gaia (TGCA item 3): pair covariance of the Tycho-2 - Hipparcos residuals
# [mas^2, mean of the RA*-RA* and Dec-Dec products] against separation, for pairs of plain Hipparcos stars with |z| < 4
from scipy.spatial import cKDTree
D=A[np.isfinite(A.ra.values)&np.isfinite(A.rd.values)].reset_index(drop=True)
X0=x.loc[np.isfinite(A.ra.values)&np.isfinite(A.rd.values)].reset_index(drop=True)
caa,cad,cdd=cov(D,True); ok=(np.abs(D.ra/np.sqrt(caa))<4)&(np.abs(D.rd/np.sqrt(cdd))<4); D=D[ok.values].reset_index(drop=True); X0=X0[ok.values].reset_index(drop=True)
U=np.column_stack([np.cos(np.radians(X0.dec))*np.cos(np.radians(X0.ra)),np.cos(np.radians(X0.dec))*np.sin(np.radians(X0.ra)),np.sin(np.radians(X0.dec))])
pr=cKDTree(U).query_pairs(2*np.sin(np.radians(2.0)/2),output_type="ndarray"); i,j=pr[:,0],pr[:,1]; sep=np.degrees(2*np.arcsin(np.linalg.norm(U[i]-U[j],axis=1)/2))
prod=0.5*(D.ra.values[i]*D.ra.values[j]+D.rd.values[i]*D.rd.values[j]); vt=D.vt.values; rows=[]
for lab,k0 in (("all",np.ones(len(i),bool)),("both VT<8.5",(vt[i]<8.5)&(vt[j]<8.5)),("both VT>=8.5",(vt[i]>=8.5)&(vt[j]>=8.5))):
    for a,b in zip([0,0.1,0.2,0.3,0.45,0.6,0.8,1.0,1.3,1.6],[0.1,0.2,0.3,0.45,0.6,0.8,1.0,1.3,1.6,2.0]):
        k=k0&(sep>=a)&(sep<b)
        if k.sum()>100: rows.append((lab,f"{a}-{b}",0.5*(a+b),int(k.sum()),float(np.mean(prod[k])),float(np.std(prod[k])/np.sqrt(k.sum()))))
P=pd.DataFrame(rows,columns=["pairs","sep_deg","sep_mid","N","cov_mas2","err"]); print("Tycho-2 - Hipparcos (no Gaia): pair covariance [mas^2] by separation"); print(P.to_string(index=False)); P.to_csv("data/test_tycho_hip_paircov.csv",index=False)
from scipy.optimize import curve_fit
q=P[P.pairs=="all"]; (Ak,Lk),pc=curve_fit(lambda s,A,L:A*np.exp(-s/L),q.sep_mid,q.cov_mas2,p0=(4,0.4),sigma=q.err)
print(f"kernel fit, Tycho-2 - Hipparcos (no Gaia): {Ak:.2f} +- {np.sqrt(pc[0,0]):.2f} mas^2 x exp(-theta / ({Lk:.3f} +- {np.sqrt(pc[1,1]):.3f}) deg)   [TGCA: 4.6 mas^2, 0.45 deg]")

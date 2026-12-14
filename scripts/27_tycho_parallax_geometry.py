"""Neglected parallax in Tycho-2 positions: the leak vector of every Tycho-2 entry from its OWN star-mapper geometry.
The Tycho-2 reduction did not solve parallax for stars without a Hipparcos parallax, so the observed position of a
Tycho-only star is displaced by parallax x b, b = the leak of the parallax signal into a fit without parallax.

From a five-parameter solution of the same observations with covariance C (normal matrix N = C^-1), a fit that leaves the
parallax out is biased by  b = N_rr^-1 N_r,plx  per unit parallax (r = the parameters it keeps), i.e.  b = -C_r,plx / C_plx,plx
when r is everything else (partitioned inverse). Two forms:
  b2  position-only fit (r = alpha*, delta): N_xx^-1 N_x,plx, independent of the reference epoch
  b4  position + proper-motion fit, evaluated at the Tycho-2 epoch t: -(C_x,plx + (t - 1991.25) C_mu,plx) / C_plx,plx
Each star's own geometry comes from its Tycho-1 solution (ESA 1997, I/239, 1.02 M entries with a parallax; static
tycho1_main.parquet from 00b_fetch_tycho1.py), suggested by TGCA v5.2. Entries without one (mostly V_T > 11) take the
mean b of the Tycho-1 stars around them (the 16 nearest, within 1 deg; flagged). The formula is checked on Hipparcos stars
against the leak vectors computed directly from their abscissae (04_operators.py).
The earlier recipe (geometry of the nearest Hipparcos star's main-grid abscissae, star-mapper weighting kappa = 0.25)
is kept as a comparison. Prints the regression slope of the Tycho-only residuals on parallax x b (1 = fully explained)
and writes data/tycho_parallax_leak.parquet and data/test_tycho_parallax_geometry.csv."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, sys as _s
from scipy.spatial import cKDTree
def uv(ra,dec):
    ra=np.radians(ra);dec=np.radians(dec);return np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
NM=["ra","dec","plx","pmra","pmdec"]
def leaks_from_cov(C,t):
    """C: (N,5,5) covariance (alpha*, delta, plx, mu_a*, mu_d); t: (N,2) epochs of the two coordinates in years from the
    covariance's reference epoch. Returns b2 (N,2), b4 (N,2)."""
    Nm=np.linalg.inv(C); b2=np.linalg.solve(Nm[:,:2,:2],Nm[:,:2,2:3])[:,:,0]
    b4=np.stack([-(C[:,0,2]+t[:,0]*C[:,3,2])/C[:,2,2],-(C[:,1,2]+t[:,1]*C[:,4,2])/C[:,2,2]],1); return b2,b4
# ---- check of the formula on Hipparcos stars: covariance-based leaks against those computed from the abscissae
O=pd.read_parquet("data/hip2_operators.parquet"); O=O[(O.isol==5)&O["cov"].notna()].reset_index(drop=True)
CO=np.stack(O["cov"].values).reshape(-1,5,5); b2o,b4o=leaks_from_cov(CO,np.zeros((len(O),2)))
for nm,a,b in (("b2",b2o,O[["b2_ra","b2_dec"]].values),("b4 at J1991.25",b4o,O[["b4_ra","b4_dec"]].values)):
    print(f"check, Hipparcos operators ({len(O)} stars): {nm} from the covariance vs from the abscissae: max |difference| {np.nanmax(np.abs(a-b)):.2e}, rms {np.sqrt(np.nanmean((a-b)**2)):.2e} (rms size {np.sqrt(np.nanmean(b**2)):.3f})")
# ---- own geometry from Tycho-1
T1=pd.read_parquet(os.path.join(cfg.STATIC,"tycho1_main.parquet")); T1=T1[T1.e_plx.notna()&(T1.e_plx>0)&T1.source.isna()].reset_index(drop=True)   # Tycho's own astrometry (Source blank)
e=[T1["e_"+n].values for n in NM]; cn={(0,1):"c_de_ra",(0,2):"c_plx_ra",(1,2):"c_plx_de",(0,3):"c_pmra_ra",(1,3):"c_pmra_de",(2,3):"c_pmra_plx",(0,4):"c_pmde_ra",(1,4):"c_pmde_de",(2,4):"c_pmde_plx",(3,4):"c_pmde_pmra"}
C1=np.zeros((len(T1),5,5))
for i in range(5): C1[:,i,i]=e[i]**2
for (i,j),c in cn.items(): C1[:,i,j]=C1[:,j,i]=T1[c].values*e[i]*e[j]
ok=np.all(np.linalg.eigvalsh(C1)>0,axis=1); print(f"Tycho-1: {len(T1)} own five-parameter solutions, {(~ok).sum()} with a covariance that is not positive definite (rounded correlations) - dropped")
T1=T1[ok].reset_index(drop=True); C1=C1[ok]
T2=pd.read_parquet("data/tycho2_full.parquet",columns=["id","hip","ra_deg","de_deg","ep_ra1990","ep_de1990"]); T2=T2[np.isfinite(T2.ra_deg)].reset_index(drop=True)
pos=pd.Series(np.arange(len(T1)),index=T1.id.values); j=T2.id.map(pos)
own=j.notna().values; jj=j[own].astype(int).values
tep=np.column_stack([T2.ep_ra1990.values+1990-cfg.HIP_EPOCH,T2.ep_de1990.values+1990-cfg.HIP_EPOCH]); tep=np.nan_to_num(tep)
B2=np.full((len(T2),2),np.nan); B4=np.full((len(T2),2),np.nan)
B2[own],B4[own]=leaks_from_cov(C1[jj],tep[own])
# sanity: the Tycho-1 and Tycho-2 positions of the same entry agree
sep=np.hypot((T2.ra_deg.values[own]-T1.ra.values[jj])*np.cos(np.radians(T1.dec.values[jj])),T2.de_deg.values[own]-T1.dec.values[jj])*3.6e6
far=sep>2000; print(f"Tycho-2 entries with an own Tycho-1 solution: {own.sum()} of {len(T2)}; {far.sum()} of them more than 2 arcsec from the Tycho-1 position (not used)")
oi=np.flatnonzero(own)[far]; B2[oi]=np.nan; B4[oi]=np.nan; own[oi]=False
# ---- neighbours' mean for entries without (the 16 nearest Tycho-1 solutions within 1 deg)
src=np.flatnonzero(own); tr=cKDTree(uv(T2.ra_deg.values[src],T2.de_deg.values[src])); miss=np.flatnonzero(~own)
dd,ii=tr.query(uv(T2.ra_deg.values[miss],T2.de_deg.values[miss]),k=16,distance_upper_bound=np.radians(1.0)); good=np.isfinite(dd)
NB2=np.full((len(T2),2),np.nan); NB4=np.full((len(T2),2),np.nan); nbsep=np.full(len(T2),np.nan)
for B,NB in ((B2,NB2),(B4,NB4)):
    v=np.where(good[:,:,None],B[src[np.where(good,ii,0)]],0.0); NB[miss]=v.sum(1)/np.maximum(good.sum(1),1)[:,None]
nbsep[miss]=np.degrees(np.where(good,dd,np.nan).max(1)) if good.any() else np.nan
nb_n=np.zeros(len(T2),int); nb_n[miss]=good.sum(1)
# the same neighbour mean for the stars WITH their own solution (excluding themselves), to test the fallback where the truth is known
d2,i2=tr.query(uv(T2.ra_deg.values[src],T2.de_deg.values[src]),k=17,distance_upper_bound=np.radians(1.0)); g2=np.isfinite(d2); g2[:,0]=False
SB2=np.full((len(T2),2),np.nan); SB4=np.full((len(T2),2),np.nan)
for B,SB in ((B2,SB2),(B4,SB4)):
    v=np.where(g2[:,:,None],B[src[np.where(g2,i2,0)]],0.0); SB[src]=v.sum(1)/np.maximum(g2.sum(1),1)[:,None]
# ---- the earlier recipe: nearest Hipparcos star's main-grid abscissae, kappa = 0.25 (star mapper: vertical and inclined slits)
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
R=pd.read_parquet("data/iad2_abscissae.parquet"); R=R[R.sres>0]; h=pd.read_csv("data/hip2.csv")[["hip","ra","dec"]]
Oh=pd.read_parquet("data/hip2_operators.parquet")[["hip","isol","repaired"]]; h=h.merge(Oh,on="hip"); h=h[(h.isol==5)&(h.repaired==0)].reset_index(drop=True)
R=R[R.hip.isin(h.hip)].merge(h[["hip","ra","dec"]],on="hip")
jd=2448349.0625+365.25*R.epoch.values; E=get_body_barycentric("earth",Time(jd,format="jd",scale="tcb")); Xe,Ye,Ze=E.x.to_value("au"),E.y.to_value("au"),E.z.to_value("au")
a=np.radians(R.ra.values); dl=np.radians(R.dec.values); pa=Xe*np.sin(a)-Ye*np.cos(a); pd_=Xe*np.cos(a)*np.sin(dl)+Ye*np.sin(a)*np.sin(dl)-Ze*np.cos(dl)
c,s=R.cpsi.values,R.spsi.values; KB=0.25; BB=np.zeros((len(h),2)); BB0=np.zeros((len(h),2)); hp={x:i for i,x in enumerate(h.hip.values)}
for x,ix in R.groupby("hip").indices.items():
    n=np.column_stack([c[ix],s[ix]]); P=np.column_stack([pa[ix],pd_[ix]]); m=len(ix); nn=n.T@n; nP=n.T@np.einsum("ti,ti->t",n,P)
    BB[hp[x]]=np.linalg.solve(nn+KB*m*np.eye(2),nP+KB*P.sum(0)); BB0[hp[x]]=np.linalg.solve(nn,nP)
dh,ih=cKDTree(uv(h.ra.values,h.dec.values)).query(uv(T2.ra_deg.values,T2.de_deg.values)); BOR=BB[ih]; BOR0=BB0[ih]; borsep=np.degrees(dh)
# ---- tests on Tycho-only and Hipparcos stars with a large Gaia parallax (residuals of 10_tycho_dr3.py; errors as rotated)
t=pd.read_parquet("data/tycho_dr3_residuals.parquet",columns=["id","is_hip","posflg","parallax","dra","ddec","e_ra_deg","e_de_deg"]); t=t[t.posflg.fillna(" ").astype(str).str.strip()==""]
k=pd.Series(np.arange(len(T2)),index=T2.id.values); t=t[t.id.isin(k.index)]; ti=k[t.id.values].values
sigr=t.e_de_deg.values; sigd=t.e_ra_deg.values      # the published ellipse rotated by 90 degrees (33_tycho_ellipse_test.py)
def slope(m,B,raw=False,coord=None):
    b=B[ti[m]]; f=np.all(np.isfinite(b),1)
    if f.sum()==0: return (np.nan,np.nan) if raw else "-"
    y=np.r_[t.dra.values[m][f],t.ddec.values[m][f]]; x=np.r_[t.parallax.values[m][f]*b[f,0],t.parallax.values[m][f]*b[f,1]]
    w=1/np.r_[sigr[m][f]**2,sigd[m][f]**2]; ok=np.abs(y)*np.sqrt(w)<5
    if coord is not None: ok&=np.r_[np.full(f.sum(),coord==0),np.full(f.sum(),coord==1)]
    sl=np.sum(w[ok]*x[ok]*y[ok])/np.sum(w[ok]*x[ok]**2); er=1/np.sqrt(np.sum(w[ok]*x[ok]**2)); chi=np.sum(w[ok]*(y[ok]-sl*x[ok])**2)-np.sum(w[ok]*y[ok]**2); chi1=np.sum(w[ok]*(y[ok]-x[ok])**2)-np.sum(w[ok]*y[ok]**2)
    return (sl,er) if raw else f"{sl:.3f}+-{er:.3f} (N={f.sum()}, dchi2 {chi:.0f}; at slope 1: {chi1:.0f})"
oh=own[ti]; ih_=t.is_hip.values; p=t.parallax.values
rows=[]
for lab,m in (("Tycho-only, plx>10, own Tycho-1",(~ih_)&(p>10)&oh),("Tycho-only, plx>20, own Tycho-1",(~ih_)&(p>20)&oh),("Tycho-only, plx>10, no Tycho-1",(~ih_)&(p>10)&~oh),
              ("Hipparcos stars, plx>20, own Tycho-1 (control)",ih_&(p>20)&oh)):
    rows.append(dict(sample=lab,N=int(m.sum()),own_b2=slope(m,B2),own_b4=slope(m,B4),neighbours_b2=slope(m,np.where(np.isfinite(NB2),NB2,SB2)),neighbours_b4=slope(m,np.where(np.isfinite(NB4),NB4,SB4)),borrowed_hip=slope(m,BOR),borrowed_hip_kappa0=slope(m,BOR0),
              own_b2_ra_only=slope(m,B2,coord=0),own_b2_dec_only=slope(m,B2,coord=1)))
T=pd.DataFrame(rows); pd.set_option("display.width",300); pd.set_option("display.max_colwidth",70)
print("regression slope of the Tycho - Gaia offset on Gaia parallax x b (1 = fully explained; dchi2 relative to no correction):"); print(T.T.to_string()); T.to_csv("data/test_tycho_parallax_geometry.csv",index=False)
both=own&np.isfinite(BOR[:,0])
for nm,B in (("b2",B2),("b4",B4)):
    r=[np.sum(B[both,q]*BOR[both,q])/np.sum(BOR[both,q]**2) for q in (0,1)]; r2=[np.sum(SB4[both,q]*B[both,q])/np.sum(SB4[both,q]**2) if nm=="b4" else np.nan for q in (0,1)]
    r0=[np.sum(B[both,q]*BOR0[both,q])/np.sum(BOR0[both,q]**2) for q in (0,1)]
    print(f"regression of own {nm} on the borrowed (nearest Hipparcos) b: slope {r[0]:.2f} (RA*), {r[1]:.2f} (Dec) with the star-mapper weighting kappa=0.25; {r0[0]:.2f}, {r0[1]:.2f} with the main-grid geometry alone (kappa=0, the 2026-11-16 recipe)   [TGCA: 0.70, 0.55]")
print("regression of own b4 on the neighbours' mean b4: slope %.2f (RA*), %.2f (Dec); rms own %.3f, rms own - neighbours %.3f"%(
    np.sum(B4[src,0]*SB4[src,0])/np.sum(SB4[src,0]**2),np.sum(B4[src,1]*SB4[src,1])/np.sum(SB4[src,1]**2),np.sqrt(np.mean(B4[src]**2)),np.sqrt(np.nanmean((B4[src]-SB4[src])**2))))
# ---- the two-term estimator of TGCA (y = k plx b + c b, a parallax-independent offset c along b allowed) against the one-term
# y = k plx b, on the Tycho-only stars with their own geometry; held-out comparison (80/20 split of the stars, weighted chi2
# of the held-out offsets, |z| < 5). Physically, c is a displacement along the leak direction that does not scale with the
# Gaia parallax: c = -k plx0 if the Tycho-2 reduction applied one common parallax plx0 to every star.
def fit_terms(m,B,two):
    b=B[ti[m]]; f=np.all(np.isfinite(b),1); y=np.r_[t.dra.values[m][f],t.ddec.values[m][f]]; pp=t.parallax.values[m][f]
    X=[np.r_[pp*b[f,0],pp*b[f,1]]]+([np.r_[b[f,0],b[f,1]]] if two else []); X=np.stack(X,-1); w=1/np.r_[sigr[m][f]**2,sigd[m][f]**2]; ok=np.abs(y)*np.sqrt(w)<5
    H=X[ok].T@(X[ok]*w[ok,None]); be=np.linalg.solve(H,X[ok].T@(y[ok]*w[ok])); return be,np.sqrt(np.diag(np.linalg.inv(H)))
def heldout_chi2(m,B,be):
    b=B[ti[m]]; f=np.all(np.isfinite(b),1); y=np.r_[t.dra.values[m][f],t.ddec.values[m][f]]; pp=t.parallax.values[m][f]
    pred=be[0]*np.r_[pp*b[f,0],pp*b[f,1]]+(be[1]*np.r_[b[f,0],b[f,1]] if len(be)>1 else 0); w=1/np.r_[sigr[m][f]**2,sigd[m][f]**2]; ok=np.abs(y)*np.sqrt(w)<5
    return float(np.sum(w[ok]*(y[ok]-pred[ok])**2))
spl=np.random.default_rng(271).random(len(t))<0.2; LT={}
for lab,base in (("plx > 5",(~ih_)&(p>5)&oh),("plx > 10",(~ih_)&(p>10)&oh)):
    b1,e1=fit_terms(base,B2,False); b2_,e2=fit_terms(base,B2,True); b1t,_=fit_terms(base&~spl,B2,False); b2t,_=fit_terms(base&~spl,B2,True)
    x1=heldout_chi2(base&spl,B2,b1t); x2=heldout_chi2(base&spl,B2,b2t); x0=heldout_chi2(base&spl,B2,np.array([0.0]))
    LT[lab]=dict(one_term_k=float(b1[0]),one_term_k_err=float(e1[0]),two_term_k=float(b2_[0]),two_term_k_err=float(e2[0]),two_term_c_mas=float(b2_[1]),two_term_c_err=float(e2[1]),
                 heldout_chi2_no_correction=x0,heldout_chi2_one_term=x1,heldout_chi2_two_term=x2)
    print(f"leak estimator, Tycho-only, own Tycho-1, {lab}: one-term k = {b1[0]:.3f} +- {e1[0]:.3f}; two-term k = {b2_[0]:.3f} +- {e2[0]:.3f}, c = {b2_[1]:.2f} +- {e2[1]:.2f} mas;"
          f" held-out chi2 (20%): none {x0:.1f}, one-term {x1:.1f}, two-term {x2:.1f}",flush=True)
hc,hce=fit_terms(ih_&(p>20)&oh,B2,True); LT["hipparcos_control_two_term"]=dict(k=float(hc[0]),k_err=float(hce[0]),c_mas=float(hc[1]),c_err=float(hce[1]))
print(f"Hipparcos control (plx > 20, own Tycho-1), two-term: k = {hc[0]:.3f} +- {hce[0]:.3f}, c = {hc[1]:.2f} +- {hce[1]:.2f} mas",flush=True)
# ---- product. The position-only form b2 explains the offsets best (largest chi2 decrease; Tycho-2's observed positions
# are mean positions at their mean epochs). Its amplitude is NOT 1: the slope k is fitted on the Tycho-only stars with
# parallax > 10 mas (separately for own and neighbours' geometry) and the shipped leak is k x b, the raw geometry beside it.
# Estimator: LEAK_ESTIMATOR=one_term (default, decision of the PI until he has seen the two-term numbers) or two_term
# (k and c from the plx > 5 fit above; the offset c x b is shipped in plx_leak_offset_*, zero for the one-term estimator).
USE=os.environ.get("LEAK_FORM","b2"); Bo,NBo,SBo=(B4,NB4,SB4) if USE=="b4" else (B2,NB2,SB2); EST=os.environ.get("LEAK_ESTIMATOR","one_term")
k_own,e_own=slope((~ih_)&(p>10)&oh,Bo,raw=True); k_nb,e_nb=slope((~ih_)&(p>10),np.where(np.isfinite(NBo),NBo,SBo),raw=True); c_off=0.0
if EST=="two_term": k_own,e_own,c_off=LT["plx > 5"]["two_term_k"],LT["plx > 5"]["two_term_k_err"],LT["plx > 5"]["two_term_c_mas"]; k_nb,e_nb=k_own,e_own
elif EST!="one_term": raise SystemExit(f"LEAK_ESTIMATOR={EST!r}: one_term or two_term")
if not (np.isfinite(k_own) and np.isfinite(k_nb) and 0.3<k_own<1.5 and 0.3<k_nb<1.5): raise SystemExit(f"ERROR: fitted leak slopes k_own={k_own}, k_neighbours={k_nb} are not plausible")
print(f"adopted: form {USE}, estimator {EST}, slope k = {k_own:.3f} +- {e_own:.3f} (own Tycho-1), {k_nb:.3f} +- {e_nb:.3f} (neighbours' mean), offset c = {c_off:.2f} mas")
L=np.where(own[:,None],k_own*Bo,k_nb*NBo); raw=np.where(own[:,None],Bo,NBo); srcflag=np.where(own,"tycho1",np.where(nb_n>0,"tycho1_neighbours","none"))
nn_=srcflag=="none"; L[nn_]=BOR[nn_]; raw[nn_]=BOR[nn_]; srcflag[nn_]="nearest_hipparcos"
# ---- the leak vector's own uncertainty Q (2x2, per unit parallax^2; decision of the PI, 2026-12-01; TGCA's xv term). For an entry
# whose leak is the neighbours' mean: k^2 x the covariance of (own b - mean b of its 16 nearest own-solution neighbours, itself
# excluded) over the own-solution stars of the same V_T bin (TGCA's bins). For an own solution: the effect of the 0.01 rounding of
# the Tycho-1 correlations, k^2 x (0.0029, 0.0026)^2 (measured by jittering them; its real mismatch to the Tycho-2 geometry is
# not identifiable separately and is in the fitted k). The position variance it adds is plx^2 Q.
vt2=pd.read_parquet("data/tycho2_full.parquet",columns=["id","vt_mag"]).set_index("id").vt_mag.reindex(T2.id.values).values; vt2=np.nan_to_num(vt2,nan=11.0)
QB=[-5,8,9,9.5,10,10.5,11,30]; dlt=(B2-SB2)[src]; vts=vt2[src]; okq=np.all(np.isfinite(dlt),1); Qtab=[]
for a_,b_ in zip(QB[:-1],QB[1:]):
    kq=okq&(vts>=a_)&(vts<b_); Qtab.append(np.cov(dlt[kq].T))
Qtab=np.array(Qtab); qb=np.clip(np.digitize(vt2,QB[1:-1]),0,len(Qtab)-1)
Q=np.where(own[:,None,None],(k_own**2*np.diag([0.0029**2,0.0026**2]))[None],k_nb**2*Qtab[qb])
print("leak-geometry covariance Q per V_T bin (neighbours' mean, x k^2) [RA*-RA*, Dec-Dec, RA*-Dec]:",[(round(k_nb**2*q[0,0],4),round(k_nb**2*q[1,1],4),round(k_nb**2*q[0,1],5)) for q in Qtab],flush=True)
pd.DataFrame(dict(id=T2.id.values,plx_leak_ra=L[:,0],plx_leak_dec=L[:,1],leak_source=srcflag,leak_n_neighbours=nb_n,leak_sep_deg=np.where(own,0.0,np.where(nb_n>0,nbsep,borsep)),
    plx_leak_ra_geometric=raw[:,0],plx_leak_dec_geometric=raw[:,1],plx_leak_ra_borrowed=BOR[:,0],plx_leak_dec_borrowed=BOR[:,1],
    plx_leak_offset_ra=c_off*raw[:,0],plx_leak_offset_dec=c_off*raw[:,1],plx_leak_q_aa=Q[:,0,0],plx_leak_q_ad=Q[:,0,1],plx_leak_q_dd=Q[:,1,1])).to_parquet("data/tycho_parallax_leak.parquet")
import json; json.dump(dict(form=USE,estimator=EST,k_own=k_own,k_own_err=e_own,k_neighbours=k_nb,k_neighbours_err=e_nb,offset_c_mas=c_off,estimator_tests=LT,
    Q_vt_bins=QB,Q_neighbours_per_bin=(k_nb**2*Qtab).tolist(),Q_own=[0.0029**2*k_own**2,0.0026**2*k_own**2],n_neighbours=16,max_neighbour_deg=1.0,
    note="shipped leak = k x b; b from the star's own Tycho-1 five-parameter covariance (b2 = N_xx^-1 N_x,plx), else the mean b of the 16 nearest Tycho-1 solutions within 1 deg"),open("data/tycho_leak_model.json","w"),indent=1)
print("data/tycho_parallax_leak.parquet written for",len(T2),"entries:",pd.Series(srcflag).value_counts().to_dict())
print("rms |b| per unit parallax (geometric): own",round(float(np.sqrt(np.nanmean(np.sum(Bo[own]**2,1)))),3),"neighbours",round(float(np.sqrt(np.nanmean(np.sum(NBo[~own]**2,1)))),3),"borrowed",round(float(np.sqrt(np.mean(np.sum(BOR**2,1)))),3))

"""Validation against systems with independent (Gaia NSS) knowledge of the motion, and pair tests.
A. Gaia NSS astrometric ORBIT solutions: back-propagate the NSS barycentre (orbit removed) instead of the gaia_source
   5-parameter solution. The Hipparcos discrepancy should collapse.
B. Gaia NSS ACCELERATION solutions: predicted Hipparcos offset 0.5*a*T^2 (- j*T^3/6) vs the observed one.
C. Pairs: spatial correlation of whitened residuals (Hipparcos) and of normalised Tycho-2 residuals, for all pairs and for
   common-parallax/common-proper-motion pairs."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, sys, glob, json
from scipy.spatial import cKDTree
from calib import *
mad=lambda x:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
m=pd.read_parquet("data/hip_dr3_residuals.parquet")
KH=[(0,6,2.06),(6,7,1.52),(7,8,1.30),(8,9,1.17),(9,10,1.07),(10,99,1.03)]
m["kH"]=np.select([(m.phot_g_mean_mag>=a)&(m.phot_g_mean_mag<b) for a,b,_ in KH],[k for *_,k in KH],1.1)
T=cfg.T
def resid(q,ra,dec,plx,pmra,pmdec,e_pmra,e_pmdec,e_ra,e_dec):
    r0,d0,*_=propagate(ra,dec,plx,pmra,pmdec,q.radial_velocity.values,-T)
    oa,od=offset_mas(q.ra_h.values,q.dec_h.values,r0,d0)
    sa=np.sqrt((q.kH*q.e_ra_rad)**2+(2*T*e_pmra)**2+e_ra**2); sd=np.sqrt((q.kH*q.e_de_rad)**2+(2*T*e_pmdec)**2+e_dec**2)
    return oa,od,sa,sd
if not (os.path.exists("data/nss_orbits.parquet") and os.path.exists("data/nss_accel.parquet")):
    print("SKIP: 18_validation.py parts A and B (NSS orbits and accelerations) - data/nss_orbits.parquet, data/nss_accel.parquet not present (17 was skipped)")
else:
    print("== A. NSS astrometric orbit solutions")
    o=pd.read_parquet("data/nss_orbits.parquet"); o=o[o.nss_solution_type.isin(["Orbital","AstroSpectroSB1","OrbitalTargetedSearch","OrbitalTargetedSearchValidated"])].drop_duplicates("source_id")
    q=m.merge(o,on="source_id",suffixes=("","_n")); q=q[(q.isol==5)]
    a5,d5,sa5,sd5=resid(q,q.ra.values,q.dec.values,q.parallax.values,q.pmra.values,q.pmdec.values,q.pmra_error,q.pmdec_error,q.ra_error,q.dec_error)
    an,dn,san,sdn=resid(q,q.ra_n.values,q.dec_n.values,q.parallax_n.values,q.pmra_n.values,q.pmdec_n.values,q.pmra_error_n,q.pmdec_error_n,q.ra_error_n,q.dec_error_n)
    q["r5"]=np.hypot(a5,d5); q["rn"]=np.hypot(an,dn); q["z5"]=np.hypot(a5/sa5,d5/sd5); q["zn"]=np.hypot(an/san,dn/sdn)
    q["a0"]=np.sqrt((q.a_thiele_innes**2+q.b_thiele_innes**2+q.f_thiele_innes**2+q.g_thiele_innes**2)/2)
    q["dmu"]=np.hypot(q.pmra_n-q.pmra,q.pmdec_n-q.pmdec)
    rows=[]
    for lab,s in (("all",q),("single-flag 5p (Sn=5)",q[q.sn==5]),("P<400 d",q[(q.sn==5)&(q.period<400)]),("P 400-1200 d",q[(q.sn==5)&(q.period>=400)&(q.period<1200)]),("P>1200 d",q[(q.sn==5)&(q.period>=1200)]),("NSS PM differs by >1 mas/yr",q[(q.sn==5)&(q.dmu>1)])):
        rows.append((lab,len(s),round(s.r5.median(),2),round(s.rn.median(),2),round(100*np.mean(s.z5>3.44),1),round(100*np.mean(s.zn>3.44),1),round(mad(np.r_[s.z5])/1.0,2),round(np.median(s.zn),2),round(s.a0.median(),2),round(s.dmu.median(),3)))
    A=pd.DataFrame(rows,columns=["sample","N","median |r| 5p [mas]","median |r| NSS [mas]","pct>3sig 5p","pct>3sig NSS","-","median z NSS","median a0 [mas]","median |dPM| [mas/yr]"]).drop(columns="-")
    print(A.to_string(index=False)); A.to_csv("data/val_nss_orbits.csv",index=False)
    q[["hip","source_id","r5","rn","z5","zn","a0","period","dmu","phot_g_mean_mag","sn"]].to_parquet("data/val_nss_orbits_stars.parquet")
    print("(a 2-D Gaussian has median z = 1.18 and 0.27% beyond 3.44)")
    print("== B. NSS acceleration solutions")
    ac=pd.read_parquet("data/nss_accel.parquet").drop_duplicates("source_id")
    q=m.merge(ac,on="source_id",suffixes=("","_n")); q=q[q.isol==5]
    an,dn,san,sdn=resid(q,q.ra_n.values,q.dec_n.values,q.parallax_n.values,q.pmra_n.values,q.pmdec_n.values,q.pmra_error_n,q.pmdec_error_n,0.0,0.0)
    ja=np.where(q.nss_solution_type=="Acceleration9",q.deriv_accel_ra.fillna(0),0); jd=np.where(q.nss_solution_type=="Acceleration9",q.deriv_accel_dec.fillna(0),0)
    q["oa"],q["od"]=an,dn; q["pa"]=0.5*q.accel_ra*T**2-ja*T**3/6; q["pd"]=0.5*q.accel_dec*T**2-jd*T**3/6
    q["pa7"]=0.5*q.accel_ra*T**2; q["pd7"]=0.5*q.accel_dec*T**2
    rows=[]
    for lab,s,pa,pd_ in (("Acceleration7",q[q.nss_solution_type=="Acceleration7"],"pa7","pd7"),("Acceleration9, accel term only",q[q.nss_solution_type=="Acceleration9"],"pa7","pd7"),("Acceleration9, with jerk",q[q.nss_solution_type=="Acceleration9"],"pa","pd")):
        y=np.r_[s.oa,s.od]; x=np.r_[s[pa],s[pd_]]
        sl=np.sum(x*y)/np.sum(x*x); cosang=(s.oa*s[pa]+s.od*s[pd_])/(np.hypot(s.oa,s.od)*np.hypot(s[pa],s[pd_]))
        ratio=np.hypot(s.oa,s.od)/np.hypot(s[pa],s[pd_])
        rows.append((lab,len(s),round(np.median(np.hypot(s[pa],s[pd_])),0),round(np.median(np.hypot(s.oa,s.od)),0),round(np.median(cosang),3),round(100*np.mean(cosang>0),1),round(100*np.mean(cosang>0.866),1),round(np.median(ratio),3),round(np.corrcoef(np.sign(x)*np.log1p(abs(x)),np.sign(y)*np.log1p(abs(y)))[0,1],3)))
    B=pd.DataFrame(rows,columns=["sample","N","median predicted [mas]","median observed [mas]","median cos(angle)","pct same half-plane","pct within 30 deg","median obs/pred","signed-log corr"]); print(B.to_string(index=False)); B.to_csv("data/val_nss_accel.csv",index=False)
    q[["hip","source_id","nss_solution_type","oa","od","pa","pd","pa7","pd7","significance"]].to_parquet("data/val_nss_accel_stars.parquet")
print("== C1. Hipparcos: correlation of whitened core residuals between pairs of calibration stars vs separation")
S=pd.concat([pd.read_parquet(f) for f in glob.glob("data/fit_L1_plx_uw_kG0_G*_joint_stars.parquet")]).merge(m[["hip","ra_p","dec_p","parallax","pmra","pmdec"]],on="hip")
S=S[S.p_core>0.5].reset_index(drop=True)
def uv(ra,dec):
    ra=np.radians(ra);dec=np.radians(dec);return np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
X=uv(S.ra_p.values,S.dec_p.values); tr=cKDTree(X)
pr=tr.query_pairs(2*np.sin(np.radians(5)/2),output_type="ndarray"); sep=np.degrees(np.arccos(np.clip((X[pr[:,0]]*X[pr[:,1]]).sum(1),-1,1)))
# local residuals in RA/Dec (unwhitened-rotation-free): use z1 (RA) and z2' approx; use products of same-coordinate z
rows=[]
for lo,hi in ((0,0.1),(0.1,0.25),(0.25,0.5),(0.5,1),(1,2),(2,3.5),(3.5,5)):
    k=(sep>=lo)&(sep<hi); i,j=pr[k,0],pr[k,1]
    c=0.5*(np.mean(S.z1.values[i]*S.z1.values[j])+np.mean(S.z2.values[i]*S.z2.values[j])); rows.append((f"{lo}-{hi}",k.sum(),round(c,4),round(1/np.sqrt(2*k.sum()),4)))
C1=pd.DataFrame(rows,columns=["sep [deg]","pairs","correlation","1-sigma"]); print(C1.to_string(index=False)); C1.to_csv("data/val_hip_spatial_corr.csv",index=False)
print("== C2. Tycho-2: correlation of normalised residuals between pairs (VT<10.5, isolated from brighter neighbours)")
t=pd.read_parquet("data/tycho_dr3_residuals.parquet"); t=t[(t.posflg==" ")&(t.vt_mag<10.5)].reset_index(drop=True)
t["vb"]=pd.cut(t.vt_mag,[0,8,9,9.5,10,10.5]); 
for c in ("za","zd"): t[c+"n"]=t[c]/t.groupby("vb",observed=True)[c].transform(mad)
t=t[(np.hypot(t.zan,t.zdn)<4)].reset_index(drop=True)
X=uv(t.ra_deg.values,t.de_deg.values); tr=cKDTree(X)
pr=tr.query_pairs(2*np.sin(np.radians(1.0)/2),output_type="ndarray"); sep=np.degrees(np.arccos(np.clip((X[pr[:,0]]*X[pr[:,1]]).sum(1),-1,1)))*3600
i,j=pr[:,0],pr[:,1]
phys=(np.abs(t.parallax.values[i]-t.parallax.values[j])<3*np.hypot(t.parallax_error.values[i],t.parallax_error.values[j]))&(t.parallax.values[i]>2)&(np.hypot(t.pmra.values[i]-t.pmra.values[j],t.pmdec.values[i]-t.pmdec.values[j])<0.05*np.hypot(t.pmra.values[i],t.pmdec.values[i])+0.3)&(np.hypot(t.pmra.values[i],t.pmdec.values[i])>10)
rows=[]
for lo,hi in ((60,120),(120,300),(300,600),(600,1200),(1200,2400),(2400,3600)):
    k=(sep>=lo)&(sep<hi)
    c=0.5*(np.mean(t.zan.values[i[k]]*t.zan.values[j[k]])+np.mean(t.zdn.values[i[k]]*t.zdn.values[j[k]]))
    kp=k&phys; dz=np.r_[t.zan.values[i[kp]]-t.zan.values[j[kp]],t.zdn.values[i[kp]]-t.zdn.values[j[kp]]]
    rows.append((f"{lo}-{hi}",k.sum(),round(c,4),round(1/np.sqrt(2*k.sum()),4),kp.sum(),round(mad(dz)/np.sqrt(2),3) if kp.sum()>30 else np.nan))
C2=pd.DataFrame(rows,columns=["sep [arcsec]","pairs","correlation","1-sigma","co-moving pairs","width of difference /sqrt2 (co-moving)"]); print(C2.to_string(index=False)); C2.to_csv("data/val_tycho_spatial_corr.csv",index=False)

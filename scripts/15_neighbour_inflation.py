"""Bright-neighbour effect on Tycho-2 (and Hipparcos) positions.
For every Tycho-2 star with a normal-treatment position, find the nearest other Tycho-2 entry within 90 arcsec
(from the Tycho-DR3 table, so neighbours are Tycho-detected stars). Measure the robust width of the normalised
Tycho - DR3 residual and the offset component along the line to the neighbour, vs separation and magnitude difference."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, glob, json
from scipy.spatial import cKDTree
mad=lambda x:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
t=pd.read_parquet("data/tycho_dr3_residuals.parquet").reset_index(drop=True)
def uv(ra,dec):
    ra=np.radians(ra);dec=np.radians(dec);return np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
X=uv(t.ra_deg.values,t.de_deg.values); tr=cKDTree(X)
dd,ii=tr.query(X,k=2,distance_upper_bound=2*np.sin(np.radians(90/3600)/2)); d=dd[:,1]; j=ii[:,1]; has=np.isfinite(d)
jj=np.where(has,j,0)
t["nb_sep"]=np.where(has,np.degrees(d)*3600,np.inf)
t["nb_dm"]=np.where(has,t.vt_mag.values[jj]-t.vt_mag.values,np.nan)      # negative = neighbour brighter
dra=((t.ra_deg.values[jj]-t.ra_deg.values+180)%360-180)*np.cos(np.radians(t.de_deg.values))*3600; dde=(t.de_deg.values[jj]-t.de_deg.values)*3600
nrm=np.hypot(dra,dde); ua=np.where(has,dra/np.where(nrm>0,nrm,1),0); ud=np.where(has,dde/np.where(nrm>0,nrm,1),0)
t["rad"]=t.dra*ua+t.ddec*ud; t["tan"]=-t.dra*ud+t.ddec*ua     # rad>0 = displaced toward neighbour
n=t[(t.posflg==" ")&(t.vt_mag<11)].copy()
ref=n[~np.isfinite(n.nb_sep)]; z0=mad(np.r_[ref.za,ref.zd]); print("isolated reference: N",len(ref),"z width",round(z0,3))
rows=[]
for lo,hi in ((2,5),(5,8),(8,12),(12,16),(16,20),(20,25),(25,30),(30,40),(40,60),(60,90)):
    for dlo,dhi,dl in ((-9,-1.5,"nb brighter by >1.5"),(-1.5,-0.5,"brighter 0.5-1.5"),(-0.5,0.5,"similar"),(0.5,9,"nb fainter")):
        q=n[(n.nb_sep>=lo)&(n.nb_sep<hi)&(n.nb_dm>=dlo)&(n.nb_dm<dhi)]
        if len(q)<60: continue
        z=np.r_[q.za,q.zd]
        rows.append((f"{lo}-{hi}",dl,len(q),round(mad(z)/z0,2),round(np.median(q.rad),1),round(mad(q.rad),1),round(mad(q.tan),1),round(np.median(q.rad/np.hypot(q.e_ra_deg,q.e_de_deg)*1.414),2),round(100*np.mean(np.hypot(q.za,q.zd)>3.44*z0),1)))
T=pd.DataFrame(rows,columns=["sep [arcsec]","neighbour","N","inflation vs isolated","median radial offset [mas] (+ = toward nb)","radial scatter","tangential scatter","radial offset / err","pct > 3 sigma"])
HIP_ONLY=sys.argv[1:]==["hipparcos"]      # only the Hipparcos part below (run_all.sh: after the per-bin fits; the tables above feed the catalogue and come first)
if not HIP_ONLY:
    print(T.to_string(index=False)); T.to_csv("data/tycho_neighbour_inflation.csv",index=False)
    t[["id","nb_sep","nb_dm","rad","tan"]].to_parquet("data/tycho_neighbours.parquet")
# Hipparcos positions: whitened residual width vs nearest Tycho-2 neighbour (reads the per-bin fits of 07)
fits=glob.glob("data/fit_L1_plx_uw_kG0_G*_joint_stars.parquet")
if not fits:
    if HIP_ONLY: raise SystemExit("ERROR: no data/fit_L1_plx_uw_kG0_G*_joint_stars.parquet (07_fit_calibration.py, JOINT=1)")
    print("(Hipparcos part not run here: the per-bin fits of 07 do not exist yet; run_all.sh runs '15_neighbour_inflation.py hipparcos' after them)"); raise SystemExit(0)
S=pd.concat([pd.read_parquet(f) for f in fits])
m=pd.read_parquet("data/hip_dr3_residuals.parquet",columns=["hip","source_id","ra_h","dec_h","hp_mag"]).merge(S,on=["hip","source_id"])
dd,ii=tr.query(uv(m.ra_h.values,m.dec_h.values),k=3,distance_upper_bound=2*np.sin(np.radians(90/3600)/2))
sep=np.degrees(dd)*3600; sep[sep<1.5]=np.inf   # drop the star itself
m["nb_sep"]=sep.min(1)
print("== Hipparcos calibration stars: whitened residual width (MAD) vs nearest Tycho-2 neighbour")
for lo,hi in ((1.5,10),(10,20),(20,30),(30,60),(60,90),(90,np.inf)):
    q=m[(m.nb_sep>=lo)&(m.nb_sep<hi)]
    if len(q)>50: print(f"  {lo}-{hi}\": N={len(q):6d} width={mad(np.r_[q.z1,q.z2]):.2f} pct>3sig={100*np.mean(q.z1**2+q.z2**2>11.8):.1f}")

"""Side tests on the calibration sample: (A) parallax null test, (B) Hip1/Hip2 blend weight vs magnitude,
(C) Tycho-2 observed positions vs Hipparcos on the overlap, including the neglected-parallax offset."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd
mad=lambda x: 1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
m=pd.read_parquet("data/hip_dr3_residuals.parquet")
sel=(m.isol==5)&(m.sn==5)&(m.shift_max<0.1)&(m.astrometric_params_solved>3)&((m.n_cand==1)|(m.sep91_second>4000))&(m.parallax>0)
d=m[sel].copy(); bins=[0,5,6,7,8,9,10,11,14]; d["hb"]=pd.cut(d.hp_mag,bins)
print("== A. parallax null test: (plx_Hip - plx_DR3)/sqrt(e_H^2+e_G^2), robust width and median offset [mas]")
rows=[]
for b,q in d.groupby("hb",observed=True):
    z2=(q.plx-q.parallax)/np.hypot(q.e_plx,q.parallax_error); z1=(q.h1_plx-q.parallax)/np.hypot(q.h1_e_plx,q.parallax_error)
    zo=(q.plx-q.parallax)/np.hypot(q.e_plx/q.uw,q.parallax_error)
    rows.append((str(b),len(q),mad(z2),mad(zo),np.median(q.plx-q.parallax),mad(z1),np.nanmedian(q.h1_plx-q.parallax)))
A=pd.DataFrame(rows,columns=["Hp","N","width_hip2_cat","width_hip2_operator","offset_hip2","width_hip1","offset_hip1"]); print(A.round(3).to_string(index=False)); A.to_csv("data/test_parallax.csv",index=False)
print("== B. blend r(f)=f*Hip2+(1-f)*Hip1 at J1991.25: robust scatter [mas] of position residual vs f")
fs=np.linspace(0,1,21); rows=[]
for lab,dd in (("all",d),("plx<3mas",d[d.parallax<3])):
    for b,q in dd.groupby("hb",observed=True):
        if len(q)<300: continue
        sc=[np.hypot(mad(f*q.dra91_h2+(1-f)*q.dra91_h1),mad(f*q.ddec91_h2+(1-f)*q.ddec91_h1))/np.sqrt(2) for f in fs]
        i=int(np.argmin(sc)); rows.append((lab,str(b),len(q),fs[i],sc[i],sc[-1],sc[0],sc[12],1-sc[i]/sc[-1]))
B=pd.DataFrame(rows,columns=["sample","Hp","N","f_best","scatter_best","scatter_hip2_only","scatter_hip1_only","scatter_f0.6","gain_vs_hip2"]); print(B.round(3).to_string(index=False)); B.to_csv("data/test_blend.csv",index=False)
print("== C. Tycho-2 observed position minus Hipparcos-2 (propagated to the Tycho epochs)")
t=pd.read_csv("data/tycho2_hip.csv"); t=t[np.isfinite(t.ra_deg)&np.isfinite(t.ep_ra1990)]
t=t[t.groupby("hip").hip.transform("size")==1]
h=pd.read_csv("data/hip2.csv"); O=pd.read_parquet("data/hip2_operators.parquet").drop(columns=["cov"])
x=t.merge(h,on="hip",suffixes=("_t","")).merge(O,on="hip")
x=x[(x.sn==5)&(x.isol==5)]
ta=x.ep_ra1990+1990-1991.25; td=x.ep_de1990+1990-1991.25
x["dra"]=((x.ra_deg-x.ra+180)%360-180)*np.cos(np.radians(x.dec))*3.6e6-x.pm_ra*ta
x["ddec"]=(x.de_deg-x.dec)*3.6e6-x.pm_de*td
x["posflg"]=x.posflg.fillna(" ")
print("N",len(x),"posflg",x.posflg.value_counts().to_dict(),"median Tycho epochs",x.ep_ra1990.median()+1990,x.ep_de1990.median()+1990)
x=x[x.posflg==" "]; x["vb"]=pd.cut(x.vt_mag,[0,6,7,8,9,10,11,13])
rows=[]
for b,q in x.groupby("vb",observed=True):
    rows.append((str(b),len(q),np.median(q.e_ra_deg),mad(q.dra),mad(q.dra/np.hypot(q.e_ra_deg,q.e_ra_rad)),mad(q.ddec/np.hypot(q.e_de_deg,q.e_de_rad)),np.median(q.dra),np.median(q.ddec)))
C=pd.DataFrame(rows,columns=["VT","N","median_e_ra_tyc","scatter_ra_mas","zwidth_ra","zwidth_dec","med_dra","med_ddec"]); print(C.round(2).to_string(index=False)); C.to_csv("data/test_tycho_overlap.csv",index=False)
def slope(y,xx,w):
    return np.sum(w*xx*y)/np.sum(w*xx*xx), 1/np.sqrt(np.sum(w*xx*xx))
print("regression of (Tycho - Hip) on parallax x leak vector; slope 1 = parallax fully neglected with that fit model")
for lab,q in (("all",x),("plx>20 mas",x[x.plx>20]),("plx>50 mas",x[x.plx>50])):
    for nm,ba,bd in (("2-param (position only)","b2_ra","b2_dec"),("4-param (position+PM)","b4_ra","b4_dec")):
        y=np.r_[q.dra,q.ddec]; xx=np.r_[q.plx*q[ba],q.plx*q[bd]]; w=1/np.r_[q.e_ra_deg**2+q.e_ra_rad**2,q.e_de_deg**2+q.e_de_rad**2]
        ok=np.abs(y)<5*np.sqrt(1/w)
        s,e=slope(y[ok],xx[ok],w[ok]); print(f"  {lab:12s} {nm:26s} N={ok.sum():6d} slope={s:6.3f} +- {e:.3f}   rms predicted offset={np.sqrt(np.mean(xx**2)):.2f} mas")
x[["hip","dra","ddec","e_ra_deg","e_de_deg","vt_mag","plx","b2_ra","b2_dec","b4_ra","b4_dec"]].to_parquet("data/tycho_hip_overlap.parquet")

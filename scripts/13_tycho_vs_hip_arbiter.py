"""Tycho-2 as an arbiter at the Hipparcos epoch. Tycho-2 and Hipparcos observed at the same time, so a
Tycho - Hipparcos discrepancy cannot be orbital motion: it is a position error or a blending/reference-point
difference in one of them. For stars whose Hipparcos position disagrees with back-propagated DR3, regress
t = (Tycho - Hip) on g = (DR3_backprop - Hip):  slope 0 -> Tycho sides with Hipparcos (the anomaly is real motion),
slope 1 -> Tycho sides with DR3 (the Hipparcos position is off)."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd
mad=lambda x:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
m=pd.read_parquet("data/hip_dr3_residuals.parquet")
t=pd.read_csv("data/tycho2_hip.csv"); t=t[np.isfinite(t.ra_deg)&np.isfinite(t.ep_ra1990)]
ntyc=t.groupby("hip").size(); t=t[t.hip.map(ntyc)==1]
x=m.merge(t[["hip","ra_deg","de_deg","ep_ra1990","ep_de1990","e_ra_deg","e_de_deg","posflg","vt_mag","bt_mag"]],on="hip")
ta=x.ep_ra1990+1990-1991.25; td=x.ep_de1990+1990-1991.25
x["ta"]=((x.ra_deg-x.ra_h+180)%360-180)*np.cos(np.radians(x.dec_h))*3.6e6-x.pm_ra*ta
x["td"]=(x.de_deg-x.dec_h)*3.6e6-x.pm_de*td
x["ga"]=-x.dra91_h2; x["gd"]=-x.ddec91_h2          # DR3 back-propagated minus Hip2, at 1991.25
x["gnorm"]=np.hypot(x.ga,x.gd); x["etyc"]=np.hypot(x.e_ra_deg,x.e_de_deg)/np.sqrt(2)
x["mf"]=x.h1_multflag.fillna("-").astype(str).str.strip().replace("","-")
x["cls"]=np.where(x.sn==5,"single 5p",np.where(x.isol==7,"7p accel",np.where(x.isol==9,"9p accel",np.where(x.isol==1,"stochastic",np.where(x.sn%10==5,"double-flag 5p","other")))))
def slope(q):
    y=np.r_[q.ta,q.td]; g=np.r_[q.ga,q.gd]; w=1/np.r_[q.e_ra_deg**2,q.e_de_deg**2]
    return np.sum(w*g*y)/np.sum(w*g*g),1/np.sqrt(np.sum(w*g*g))
print("stars with Tycho-2 + Hip2 + DR3:",len(x))
print("== slope by Hipparcos class and size of the Hip-DR3 discrepancy (only stars where it exceeds 2x the Tycho error)")
rows=[]
for cls,q0 in x.groupby("cls"):
    for lo,hi in ((5,15),(15,50),(50,200),(200,1500)):
        q=q0[(q0.gnorm>lo)&(q0.gnorm<=hi)&(q0.gnorm>2*q0.etyc)]
        if len(q)<25: continue
        s,e=slope(q); 
        # per-star projection, robust
        pr=(q.ta*q.ga+q.td*q.gd)/q.gnorm**2
        rows.append((cls,f"{lo}-{hi}",len(q),round(s,3),round(e,3),round(np.median(pr),3),round(100*np.mean(pr>0.5),1)))
T=pd.DataFrame(rows,columns=["class","|Hip-DR3| mas","N","slope","err","median_projection","pct_Tycho_sides_with_DR3"]); print(T.to_string(index=False)); T.to_csv("data/test_tycho_arbiter.csv",index=False)
print("== 1997 MultFlag view (C component, G accel, O orbit, V, X), discrepancy 15-1500 mas")
rows=[]
for mf,q0 in x.groupby("mf"):
    q=q0[(q0.gnorm>15)&(q0.gnorm>2*q0.etyc)]
    if len(q)<25: continue
    pr=(q.ta*q.ga+q.td*q.gd)/q.gnorm**2; s,e=slope(q); rows.append((mf,len(q0),len(q),round(s,3),round(e,3),round(np.median(pr),3),round(100*np.mean(pr>0.5),1)))
print(pd.DataFrame(rows,columns=["MultFlag","N_all","N_disc","slope","err","median_proj","pct_sides_with_DR3"]).to_string(index=False))
print("== Tycho - Hip scatter itself, by class (VT<9): robust scatter [mas] and normalised width")
for cls,q in x[x.vt_mag<9].groupby("cls"):
    print(f"  {cls:16s} N={len(q):6d} scatter={mad(np.r_[q.ta,q.td]):6.2f}  zwidth={mad(np.r_[q.ta/np.hypot(q.e_ra_deg,q.e_ra_rad),q.td/np.hypot(q.e_de_deg,q.e_de_rad)]):.2f}  frac |t|>30 mas={100*np.mean(np.hypot(q.ta,q.td)>30):.2f}%")
s5=x[(x.cls=="single 5p")&(x.vt_mag<9)]
print("single 5p, VT<9: Tycho-Hip width vs RUWE / ipd_frac_multi_peak")
for lab,q in (("ruwe<1.2",s5[s5.ruwe<1.2]),("ruwe 1.4-3",s5[(s5.ruwe>1.4)&(s5.ruwe<3)]),("ruwe>3",s5[s5.ruwe>3]),("ipd_multi>10",s5[s5.ipd_frac_multi_peak>10]),("second DR3 source <4\"",s5[s5.sep91_second<4000])):
    print(f"  {lab:22s} N={len(q):6d} scatter={mad(np.r_[q.ta,q.td]):6.2f} frac>30mas={100*np.mean(np.hypot(q.ta,q.td)>30):.2f}%")

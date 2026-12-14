"""Empirical Tycho-2 blending response for close pairs, using Hipparcos DMSA/C geometry.
For C entries whose Hipparcos position refers to component A, with separation rho, position angle theta
and magnitude difference dHp, the linear photocentre lies beta*rho from A toward B, beta = f/(1+f), f = 10^(-0.4 dHp).
Measure the projection of (Tycho - Hip_A) on the A->B direction, in units of beta*rho, vs rho.
1 = linear photocentre, 0 = Tycho tracks the primary."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd
h1=pd.read_csv("data/hip1.csv",low_memory=False)
for k in ("rho","theta","dhp","ncomp"): h1[k]=pd.to_numeric(h1[k],errors="coerce")
h1["mf"]=h1.multflag.astype(str).str.strip(); h1["ar"]=h1.astroref.astype(str).str.strip()
t=pd.read_csv("data/tycho2_hip.csv",low_memory=False); t=t[np.isfinite(t.ra_deg)&np.isfinite(t.ep_ra1990)]
t["posflg"]=t.posflg.fillna("N").replace(" ","N"); n=t.groupby("hip").size(); t=t[t.hip.map(n)==1]
x=h1[(h1.mf=="C")&np.isfinite(h1.rho)&np.isfinite(h1.theta)&np.isfinite(h1.dhp)].merge(t,on="hip",suffixes=("","_t"))
print("C entries with rho/theta/dHp and one Tycho entry:",len(x),"astroref:",x.ar.value_counts().head(5).to_dict())
ta=x.ep_ra1990+1990-1991.25; td=x.ep_de1990+1990-1991.25
x["oa"]=((x.ra_deg-x.ra+180)%360-180)*np.cos(np.radians(x.de))*3.6e6-x.pmra*ta
x["od"]=(x.de_deg-x.de)*3.6e6-x.pmde*td
th=np.radians(x.theta); ua=np.sin(th); ud=np.cos(th)      # unit vector A->B (PA east of north)
f=10**(-0.4*x.dhp); x["beta"]=f/(1+f); x["pred"]=x.beta*x.rho*1000
x["par"]=x.oa*ua+x.od*ud; x["perp"]=-x.oa*ud+x.od*ua; x["etyc"]=np.hypot(x.e_ra_deg,x.e_de_deg)/np.sqrt(2)
def run(q,lab):
    rows=[]
    for lo,hi in ((0.1,0.2),(0.2,0.3),(0.3,0.45),(0.45,0.6),(0.6,0.8),(0.8,1.1),(1.1,1.5),(1.5,2.5),(2.5,5)):
        s=q[(q.rho>=lo)&(q.rho<hi)&(q.pred>3*q.etyc)]
        if len(s)<15: continue
        w=1/s.etyc**2; sl=np.sum(w*s.pred*s.par)/np.sum(w*s.pred**2); e=1/np.sqrt(np.sum(w*s.pred**2))
        rows.append((lab,f"{lo}-{hi}",len(s),round(sl,3),round(e,3),round(np.median(s.par/s.pred),3),round(np.median(s.perp),1),round(1.4826*np.median(np.abs(s.perp-np.median(s.perp))),1),round(s.etyc.median(),1)))
    return rows
R=[]
for ar,lab in (("A","Hip ref = A"),("*","Hip ref = photocentre")):
    for pf in ("N","P","D"):
        q=x[(x.ar==ar)&(x.posflg==pf)]
        R+=run(q,f"{lab}, Tycho flag {pf}")
T=pd.DataFrame(R,columns=["sample","rho [arcsec]","N","slope (1=photocentre)","err","median ratio","perp median mas","perp scatter mas","tycho err mas"]); print(T.to_string(index=False)); T.to_csv("data/test_tycho_blend.csv",index=False)
# dependence on flux ratio at fixed rho
q=x[(x.ar=="A")&(x.posflg.isin(["N","P"]))&(x.rho>0.3)&(x.rho<0.8)&(x.pred>3*x.etyc)]
for lo,hi in ((0,0.5),(0.5,1.5),(1.5,4)):
    s=q[(q.dhp>=lo)&(q.dhp<hi)]
    if len(s)>15: print(f"rho 0.3-0.8, dHp {lo}-{hi}: N={len(s)} median ratio={np.median(s.par/s.pred):.3f}")

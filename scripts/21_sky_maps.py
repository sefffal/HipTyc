"""Sky maps (equatorial, Mollweide) of the net shift and uncertainty inflation of each catalogue against Gaia,
in the style of the HGCA / G23H calibration figures.
For each HEALPix pixel: median (catalogue - back-propagated Gaia DR3) in alpha* and delta [mas], and the robust
width of the residual normalised by the *catalogue* errors plus the propagated Gaia error (the empirical inflation).
Rows: Hipparcos 2007 (core calibration stars), the fitted degree-6 harmonic model for Hipparcos, Tycho-2 (VT<11)."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, healpy as hp, glob, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
mad=lambda x:1.4826*np.median(np.abs(x-np.median(x)))
def pix(ns,ra,dec): return hp.ang2pix(ns,np.radians(90-dec),np.radians(ra))
def binmap(ns,ra,dec,val,fn,minn=8):
    p=pix(ns,ra,dec); o=np.argsort(p); p=p[o]; v=np.asarray(val)[o]; m=np.full(hp.nside2npix(ns),hp.UNSEEN)
    b=np.flatnonzero(np.diff(p))+1; st=np.r_[0,b]; en=np.r_[b,len(p)]
    for s,e in zip(st,en):
        if e-s>=minn: m[p[s]]=fn(v[s:e])
    return m
m=pd.read_parquet("data/hip_dr3_residuals.parquet")
S=pd.concat([pd.read_parquet(f) for f in glob.glob("data/fit_L1_plx_uw_kG0_G*_joint_stars.parquet")])
h=m.merge(S[["hip","p_core"]],on="hip"); hc=h[h.p_core>0.5]
za=hc.dra/np.sqrt(hc.ch_aa*hc.uw**2+1.37**2*hc.cg_aa); zd=hc.ddec/np.sqrt(hc.ch_dd*hc.uw**2+1.37**2*hc.cg_dd)
NH=8
H=[binmap(NH,hc.ra_p.values,hc.dec_p.values,hc.dra.values,np.median,20),binmap(NH,hc.ra_p.values,hc.dec_p.values,hc.ddec.values,np.median,20),
   binmap(NH,np.r_[hc.ra_p,hc.ra_p],np.r_[hc.dec_p,hc.dec_p],np.r_[za,zd],mad,40)]
L=pd.read_parquet("data/fit_L6_plx_uw_kG0_stars.parquet").merge(m[["hip","ra_p","dec_p"]],on="hip")
M=[binmap(NH,L.ra_p.values,L.dec_p.values,L.mean_a.values,np.median,5),binmap(NH,L.ra_p.values,L.dec_p.values,L.mean_d.values,np.median,5),None]
t=pd.read_parquet("data/tycho_dr3_residuals.parquet"); t=t[(t.posflg==" ")&(t.vt_mag<11)&(np.hypot(t.za,t.zd)<6)]
NT=16
tb=t[t.vt_mag<10.5]   # shifts from the precise stars only, at nside 8 (about 300 stars per pixel)
T=[binmap(8,tb.ra_deg.values,tb.de_deg.values,tb.dra.values,np.median,40),binmap(8,tb.ra_deg.values,tb.de_deg.values,tb.ddec.values,np.median,40),
   binmap(NT,np.r_[t.ra_deg,t.ra_deg],np.r_[t.de_deg,t.de_deg],np.r_[t.za,t.zd],mad,40)]
try: cm=plt.get_cmap("berlin").copy()
except Exception: cm=plt.get_cmap("RdBu_r").copy()
cm2=plt.get_cmap("magma").copy()
for c in (cm,cm2): c.set_bad("0.6"); c.set_under("0.6")
fig=plt.figure(figsize=(11,8.2))
rows=[("Hipparcos 2007 $-$ Gaia DR3 (core stars)",H,0.6,(0.9,2.2)),("fitted degree-6 harmonic field (Hipparcos)",M,0.6,None),("Tycho-2 observed position $-$ Gaia DR3 (shifts: $V_T<10.5$; inflation: $V_T<11$)",T,2.5,(0.8,1.8))]
for r,(lab,maps,lim,ir) in enumerate(rows):
    for c,(mp,ttl) in enumerate(zip(maps,(r"$\Delta\alpha*$",r"$\Delta\delta$","uncertainty inflation"))):
        if mp is None: continue
        if c<2: hp.mollview(mp,fig=fig.number,sub=(3,3,3*r+c+1),min=-lim,max=lim,cmap=cm,title=ttl,unit="mas",flip="astro",margins=(0.01,0.03,0.01,0.05),badcolor="0.6")
        else: hp.mollview(mp,fig=fig.number,sub=(3,3,3*r+c+1),min=ir[0],max=ir[1],cmap=cm2,title=ttl,unit="",flip="astro",margins=(0.01,0.03,0.01,0.05),badcolor="0.6")
        hp.graticule(dpar=30,dmer=60,color="w",alpha=0.3,lw=0.5,verbose=False) if "verbose" in hp.graticule.__code__.co_varnames else hp.graticule(dpar=30,dmer=60,color="w",alpha=0.3,lw=0.5)
    fig.text(0.01,1.005-r*0.333,lab,fontsize=10,weight="bold",va="top")
fig.savefig("paper/figures/sky_maps.pdf",bbox_inches="tight"); fig.savefig("figures/sky_maps.png",dpi=110,bbox_inches="tight")
ok=lambda a:a[a!=hp.UNSEEN]
print("Hip: rms dra,ddec map",np.std(ok(H[0])).round(3),np.std(ok(H[1])).round(3),"infl median",np.median(ok(H[2])).round(2),"| model rms",np.std(ok(M[0])).round(3),np.std(ok(M[1])).round(3))
print("Tycho: rms dra,ddec map",np.std(ok(T[0])).round(2),np.std(ok(T[1])).round(2),"infl median",np.median(ok(T[2])).round(2),"pct",np.percentile(ok(T[2]),[5,95]).round(2))

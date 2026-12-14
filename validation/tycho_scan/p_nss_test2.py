# validation (v): Gaia DR4 NSS orbits with P ~ 4-16 yr: predicted Tycho-2 offset, instant vs design, against the observed residual
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts, pyarrow.parquet as pq
r=0.2
m=pd.read_parquet("nss_tycho.parquet").drop_duplicates("tyc")
cols=["tyc","ra_obs","dec_obs","d_ra","d_dec","frame_dra","frame_ddec","frame_var_aa","frame_var_dd","sigma_ra","sigma_dec","corr_radec","plx_leak_ra","plx_leak_dec","persp_dra","persp_ddec","epoch_ra","epoch_dec","pos_flag","n_gaia_within_3arcsec"]
T=pq.read_table("../../catalogues/dr4/v0.3.1/tycho2.parquet",columns=cols).to_pandas().set_index("tyc").loc[m.tyc.values].reset_index()
A=pq.read_table(__import__("os").environ.get("DR4_WORKDIR","../../runs/dr4")+"/data/tycho_all_residuals.parquet",columns=["id","ra","dec","pmra","pmdec","parallax"]).to_pandas().drop_duplicates("id").set_index("id").loc[m.tyc.values]
m=m.reset_index(drop=True); ok=(T.pos_flag.str.strip()=="").values&(T.n_gaia_within_3arcsec.fillna(1).values<=1); m=m[ok].reset_index(drop=True); T=T[ok].reset_index(drop=True); A=A[ok]
t2=pd.read_parquet("../../static/tycho2_full.parquet",columns=["id","pm_ra","pm_de"]).set_index("id"); h1=pd.read_csv("../../static/hip1.csv",usecols=["hip","plx","pmra","pmde"]).set_index("hip")
O=pd.read_parquet("orbits_w_all.parquet"); pw=np.load("wfit_NB12.npy"); WB=dict(flat=np.ones(len(O)),bins12=pw[13:25][np.clip(np.digitize(O.epoch.values,pw[:13])-1,0,11)],perorbit=O.w_tycho_all.values,sres_orbit=O.w_sres.values); Opos=pd.Series(np.arange(len(O)),index=O.iorb.values); orb={c:O[c].values for c in O.columns}; orb["h_deg"]=0.45; Oi=O.set_index("iorb")
R=pd.read_parquet("../../static/iad2_abscissae.parquet",columns=["hip","iorb","epoch","cpsi","spsi"]); R=R[R.hip.isin(m.hip.dropna().astype(int))]; g=R.groupby("hip").indices
def orbit(t,row):   # photocentre offset (alpha*, delta) [mas] at epochs t [yr]
    P=row.period/365.25; tp=2017.5+row.t_periastron/365.25; e=row.eccentricity
    M=2*np.pi*(t-tp)/P; E=M.copy()
    for _ in range(30): E=E-(E-e*np.sin(E)-M)/(1-e*np.cos(E))
    X=np.cos(E)-e; Y=np.sqrt(1-e*e)*np.sin(E)
    return np.stack([row.b_thiele_innes*X+row.g_thiele_innes*Y,row.a_thiele_innes*X+row.f_thiele_innes*Y],-1)
cosd=np.cos(np.radians(m.dec.values))
dA=np.c_[(A.ra.values-m.ra.values)*cosd*3.6e6,(A.dec.values-m.dec.values)*3.6e6]; dmu=np.c_[A.pmra.values-m.pmra.values,A.pmdec.values-m.pmdec.values]
tp=np.c_[T.epoch_ra,T.epoch_dec]
gaia_diff=dA+dmu*(tp-2017.5)          # AGIS minus NSS barycentre at the Tycho epochs
ish=m.hip.notna().values
lk_cat=np.where(ish[:,None],0.0,m.parallax.values[:,None]*np.c_[T.plx_leak_ra,T.plx_leak_dec])
y=np.c_[T.d_ra-T.frame_dra+T.persp_dra,T.d_dec-T.frame_ddec+T.persp_ddec]+gaia_diff
s2=np.c_[T.sigma_ra**2+T.frame_var_aa,T.sigma_dec**2+T.frame_var_dd]
inst=np.zeros((len(m),2)); des=np.zeros((len(m),2)); alt={k:np.zeros((len(m),2)) for k in WB}; lk_des=np.zeros((len(m),2)); mut=np.zeros((len(m),2)); src=[]
for i in range(len(m)):
    row=m.iloc[i]
    o=orbit(tp[i],row); inst[i]=[o[0,0],o[1,1]]
    if ish[i] and int(row.hip) in g:
        a=R.iloc[g[int(row.hip)]]; t=a.epoch.values+ts.HIP_EPOCH; W,_=ts.weights(a.cpsi.values,a.spsi.values,np.ones(len(a)),r); jj=Opos[a.iorb.values].values; cs,sn,ww=a.cpsi.values,a.spsi.values,np.ones(len(a)); ea=Oi.loc[a.iorb.values,["earth_x","earth_y","earth_z"]].values; src.append("iad")
        plx_sub=h1.plx.get(int(row.hip),np.nan); mu_ap=np.array([h1.pmra.get(int(row.hip),np.nan),h1.pmde.get(int(row.hip),np.nan)])
    else:
        p=ts.passes(T.ra_obs.values[i],T.dec_obs.values[i],orb); t=p["epoch"]+ts.HIP_EPOCH; W,_=ts.weights(p["cpsi"],p["spsi"],p["w"],r); jj=Opos[p["iorb"]].values; cs,sn,ww=p["cpsi"],p["spsi"],p["w"]; ea=p["earth"]; src.append("generator")
        plx_sub=0.0; mu_ap=np.array([t2.pm_ra.get(row.tyc,np.nan),t2.pm_de.get(row.tyc,np.nan)])
    des[i]=ts.predict(W,orbit(t,row))
    for k,wb in WB.items(): alt[k][i]=ts.predict(ts.weights(cs,sn,ww*wb[jj],r)[0],orbit(t,row))
    P=ts.parallax_vectors(T.ra_obs.values[i],T.dec_obs.values[i],ea); b=np.einsum("kij,kj->i",W,P)
    lk_des[i]=(m.parallax.values[i]-(plx_sub if np.isfinite(plx_sub) else m.parallax.values[i]))*b
    Em=np.einsum("kij,k->ij",W,t); mut[i]=(Em-np.diag(tp[i]))@(np.r_[m.pmra.values[i],m.pmdec.values[i]]-np.nan_to_num(mu_ap))
src=np.array(src); a0=np.sqrt(0.5*(m.a_thiele_innes**2+m.b_thiele_innes**2+m.f_thiele_innes**2+m.g_thiele_innes**2)).values
print(len(m),"NSS orbits (P 4.1-16.4 yr) with a clean Tycho-2 datum;",(src=="iad").sum(),"Hipparcos (own scan records)")
print("median |design - instant| / a0:",np.median(np.hypot(*(des-inst).T)/a0)," rms design-instant",np.sqrt(np.mean((des-inst)**2)),"mas")
def chi(pred,sel): d=(y-pred)[sel]; return np.sum(d**2/s2[sel])
def kfit(pred,sel):
    x=pred[sel].ravel(); yy=(y[sel]).ravel(); w=1/s2[sel].ravel(); return np.sum(w*x*yy)/np.sum(w*x*x),1/np.sqrt(np.sum(w*x*x))
Pyr=m.period.values/365.25
for lab,sel0 in (("all",np.ones(len(m),bool)),("a0 > 5 mas",a0>5),("a0 > 10 mas",a0>10),("a0 > 10, P < 8 yr",(a0>10)&(Pyr<8))):
    z0=np.abs(y-lk_cat)/np.sqrt(s2); sel=sel0&np.all(z0<6,1)&np.all(np.isfinite(y),1)
    c0=chi(lk_cat,sel); ci=chi(lk_cat+inst,sel); cd=chi(lk_cat+des,sel); cdd=chi(lk_des+des+mut,sel)
    ki=kfit(inst,sel); kd=kfit(des,sel)
    print("   alt weightings dchi2:",{k:round(chi(lk_cat+v,sel)-c0,1) for k,v in alt.items()},"amplitudes",{k:np.round(kfit(v,sel),2).tolist() for k,v in alt.items()})
    print(f"{lab:18s} N={sel.sum():5d}: chi2 no orbit {c0:.1f} | instant {ci-c0:+.1f} | design {cd-c0:+.1f} | design + design leak + mu_ap term {cdd-c0:+.1f};  fitted amplitude instant {ki[0]:.2f}+-{ki[1]:.2f}, design {kd[0]:.2f}+-{kd[1]:.2f}")
for lo,hi in ((4,6),(6,8),(8,11),(11,17)):
    sel=(Pyr>=lo)&(Pyr<hi)&np.all(np.abs(y-lk_cat)/np.sqrt(s2)<6,1)&np.all(np.isfinite(y),1)
    print(f"P {lo}-{hi} yr N={sel.sum()}: amplitude instant {np.round(kfit(inst,sel),2)}, design {np.round(kfit(des,sel),2)}; dchi2 instant {chi(lk_cat+inst,sel)-chi(lk_cat,sel):.1f} design {chi(lk_cat+des,sel)-chi(lk_cat,sel):.1f}; median |des|/|inst| {np.median(np.hypot(*des[sel].T)/np.hypot(*inst[sel].T)):.2f}")
pd.DataFrame(dict(tyc=m.tyc,hip=m.hip,src=src,P=Pyr,a0=a0,y_ra=y[:,0],y_de=y[:,1],s_ra=np.sqrt(s2[:,0]),s_de=np.sqrt(s2[:,1]),inst_ra=inst[:,0],inst_de=inst[:,1],des_ra=des[:,0],des_de=des[:,1],lkc_ra=lk_cat[:,0],lkc_de=lk_cat[:,1])).to_parquet("nss_test.parquet")

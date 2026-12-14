"""Frame correction for EVERY Hipparcos and Tycho-2 entry (not only the calibration sample).
Model: (catalogue - back-propagated Gaia) = R(sky) . [ f(G) + g(colour) ], a small rotation whose three components are
continuous piecewise-linear functions of G plus of BP-RP (hat functions on fixed knots; g = 0 at the reference colour).
Fitted by weighted least squares on the calibration sample (weights: core probability x inverse calibrated covariance).
Outputs, per entry:
  frame_dra, frame_ddec          the correction [mas] (catalogue minus Gaia frame, at the catalogue epoch)
  frame_var_aa, _ad, _dd         its covariance [mas^2] from the fit -- ADD to the position covariance
  ra_gaiaframe, dec_gaiaframe    catalogue position with the correction applied (i.e. in the Gaia frame)
  err_scale, err_add             error scale (Hipparcos kH(G) / Tycho-2 k(VT) x neighbour inflation) and additive term
  frame_inputs                   'gaia' (G and colour from Gaia), 'gaia_nocolour', or 'proxy' (from Hp,B-V / VT,BT-VT)
Writes data/hip_frame_correction.parquet, data/tycho_frame_correction.parquet, data/frame_model.json."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json, glob
from calib import rot_design
from frame_basis import GK,CK,CREF,hats,basis,design
m=pd.read_parquet("data/hip_dr3_residuals.parquet")
S=[];
for f in glob.glob("data/fit_L1_plx_uw_kG0_G*_joint.json"):
    F=json.load(open(f)); s=pd.read_parquet(f.replace(".json","_stars.parquet"))[["hip"]]; s["kH"],s["aH"],s["kG"]=F["kH"],F["aH"],F["kG"]; S.append(s)
# error scales from the per-bin joint fits; core probability from the GLOBAL fit (the brightest bin's own core weight is degenerate)
S=pd.concat(S).merge(pd.read_parquet("data/fit_L1_plx_uw_kG0_stars.parquet")[["hip","p_core"]],on="hip"); d=m.merge(S,on="hip"); d=d[np.isfinite(d.bp_rp)]
va=d.kH**2*d.ch_aa*d.uw**2+d.aH**2+d.kG**2*d.cg_aa+(d.grv_a*d.sig_rv)**2; vd=d.kH**2*d.ch_dd*d.uw**2+d.aH**2+d.kG**2*d.cg_dd+(d.grv_d*d.sig_rv)**2
cad=d.kH**2*d.ch_ad*d.uw**2+d.kG**2*d.cg_ad+d.grv_a*d.grv_d*d.sig_rv**2; det=va*vd-cad**2
Paa,Pdd,Pad=vd/det*d.p_core,va/det*d.p_core,-cad/det*d.p_core
Xa,Xd=design(d.ra_p.values,d.dec_p.values,d.phot_g_mean_mag.values,d.bp_rp.values)
N=(Xa.T*Paa.values)@Xa+(Xd.T*Pdd.values)@Xd+(Xa.T*Pad.values)@Xd+(Xd.T*Pad.values)@Xa
b=Xa.T@(Paa.values*d.dra.values+Pad.values*d.ddec.values)+Xd.T@(Pdd.values*d.ddec.values+Pad.values*d.dra.values)
Cb=np.linalg.inv(N); beta=Cb@b
ra_=d.dra.values-Xa@beta; rd_=d.ddec.values-Xd@beta
chi0=np.sum(Paa*d.dra**2+Pdd*d.ddec**2+2*Pad*d.dra*d.ddec); chi1=np.sum(Paa*ra_**2+Pdd*rd_**2+2*Pad*ra_*rd_)
print(f"frame model: {len(beta)} parameters on {len(d)} stars; core-weighted chi2 {chi0:.0f} -> {chi1:.0f} (delta {chi0-chi1:.0f})")
json.dump(dict(release=cfg.RELEASE,g_knots=GK.tolist(),colour_knots=CK.tolist(),colour_ref_index=CREF,beta=beta.tolist(),cov=Cb.tolist(),
  note="eps components (x,y,z) [mas] = sum_k beta[c*14+k]*basis_k(G,colour); basis = 9 G hats then 5 colour hats (reference knot removed)"),open("data/frame_model.json","w"))
def evaluate(ra,dec,G,col):
    Xa,Xd=design(ra,dec,G,col); fa,fd=Xa@beta,Xd@beta
    XaC=Xa@Cb; XdC=Xd@Cb; return fa,fd,np.einsum("ij,ij->i",XaC,Xa),np.einsum("ij,ij->i",XaC,Xd),np.einsum("ij,ij->i",XdC,Xd)
# ---------- every Hipparcos entry ----------
h=pd.read_csv("data/hip2.csv")[["hip","ra","dec","hp_mag","b_v","sn"]]
g=m[["hip","source_id","phot_g_mean_mag","bp_rp"]]; h=h.merge(g,on="hip",how="left")
ok=np.isfinite(d.b_v)&np.isfinite(d.hp_mag); pG=np.polyfit(d.b_v[ok].clip(-0.3,2),(d.phot_g_mean_mag-d.hp_mag)[ok],3); pC=np.polyfit(d.b_v[ok].clip(-0.3,2),d.bp_rp[ok],3)
bv=h.b_v.fillna(0.6).clip(-0.3,2)
h["frame_inputs"]=np.where(np.isfinite(h.phot_g_mean_mag)&np.isfinite(h.bp_rp),"gaia",np.where(np.isfinite(h.phot_g_mean_mag),"gaia_nocolour","proxy"))
Gv=np.where(np.isfinite(h.phot_g_mean_mag),h.phot_g_mean_mag,h.hp_mag+np.polyval(pG,bv)); Cv=np.where(np.isfinite(h.bp_rp),h.bp_rp,np.polyval(pC,bv))
fa,fd,vaa,vad,vdd=evaluate(h.ra.values,h.dec.values,Gv,Cv)
# proxies carry extra uncertainty: scatter of the proxy relations propagated through the model (finite difference)
sG=float(np.std((d.phot_g_mean_mag-d.hp_mag)[ok]-np.polyval(pG,d.b_v[ok].clip(-0.3,2)))); sC=float(np.std(d.bp_rp[ok]-np.polyval(pC,d.b_v[ok].clip(-0.3,2))))
fa2,fd2,*_=evaluate(h.ra.values,h.dec.values,Gv+sG,Cv); fa3,fd3,*_=evaluate(h.ra.values,h.dec.values,Gv,Cv+sC)
px=(h.frame_inputs!="gaia").values; vaa=vaa+px*((fa2-fa)**2+(fa3-fa)**2); vdd=vdd+px*((fd2-fd)**2+(fd3-fd)**2)
KH=json.load(open("data/fit_L1_plx_uw_kG0_G0-6_joint.json")); 
bins=[("0-6",0,6),("6-7",6,7),("7-8",7,8),("8-9",8,9),("9-10",9,10),("10-14",10,99)]
ks=np.zeros(len(h)); ka=np.zeros(len(h))
for tag,a,bb in bins:
    F=json.load(open(f"data/fit_L1_plx_uw_kG0_G{tag}_joint.json")); k=(Gv>=a)&(Gv<bb); ks[k]=F["kH"]; ka[k]=F["aH"]
out=pd.DataFrame(dict(hip=h.hip,source_id=h.source_id,frame_dra=fa,frame_ddec=fd,frame_var_aa=vaa,frame_var_ad=vad,frame_var_dd=vdd,
  ra_gaiaframe=h.ra-fa/3.6e6/np.cos(np.radians(h.dec)),dec_gaiaframe=h.dec-fd/3.6e6,err_scale=ks,err_add=ka,frame_inputs=h.frame_inputs,g_used=Gv,colour_used=Cv))
out.to_parquet("data/hip_frame_correction.parquet")
print("Hipparcos entries:",len(out),out.frame_inputs.value_counts().to_dict())
q=np.hypot(out.frame_dra,out.frame_ddec); e=np.sqrt((out.frame_var_aa+out.frame_var_dd)/2)
for lo,hi in ((0,5),(5,6),(6,7),(7,10),(10,11),(11,20)):
    k=(out.g_used>=lo)&(out.g_used<hi); print(f"  G {lo}-{hi}: N={k.sum():6d} median |correction|={q[k].median():.3f} mas, median 1-sigma={e[k].median():.3f} mas, max |correction|={q[k].max():.2f}")
# ---------- every Tycho-2 entry ----------
if os.path.exists("data/tycho2_full.parquet"):
    T=pd.read_parquet("data/tycho2_full.parquet")[["id","hip","ra_deg","de_deg","vt_mag","bt_mag","posflg"]]
    tg=pd.read_parquet("data/tycho_dr3_residuals.parquet",columns=["id","source_id","phot_g_mean_mag","bp_rp","dra","ddec","e_ra_deg","e_de_deg","za","zd"]) if os.path.exists("data/tycho_dr3_residuals.parquet") else pd.DataFrame(columns=["id","source_id","phot_g_mean_mag","bp_rp"])
    T=T.merge(tg,on="id",how="left"); T=T[np.isfinite(T.ra_deg)]
    okk=np.isfinite(T.phot_g_mean_mag)&np.isfinite(T.bp_rp)&np.isfinite(T.bt_mag)&np.isfinite(T.vt_mag); btv=(T.bt_mag-T.vt_mag).clip(-0.3,2.2)
    qG=np.polyfit(btv[okk],(T.phot_g_mean_mag-T.vt_mag)[okk],3); qC=np.polyfit(btv[okk],T.bp_rp[okk],3); btv=btv.fillna(0.7); vt=T.vt_mag.fillna(T.bt_mag)
    Gt=np.where(np.isfinite(T.phot_g_mean_mag),T.phot_g_mean_mag,vt+np.polyval(qG,btv)); Ct=np.where(np.isfinite(T.bp_rp),T.bp_rp,np.polyval(qC,btv))
    fa,fd,vaa,vad,vdd=evaluate(T.ra_deg.values,T.de_deg.values,Gt,Ct)
    inp=np.where(np.isfinite(T.phot_g_mean_mag)&np.isfinite(T.bp_rp),"gaia",np.where(np.isfinite(T.phot_g_mean_mag),"gaia_nocolour","proxy"))
    # Tycho-2 error scale by VT (from the Tycho-DR3 test) and neighbour inflation lookup
    sc=np.ones(len(T))
    if os.path.exists("data/test_tycho_dr3.csv"):
        tt=pd.read_csv("data/test_tycho_dr3.csv"); tt=tt[tt["sample"]=="Tycho-only"]; mid=[np.mean([float(x) for x in v.strip("(]").split(",")]) for v in tt.VT]
        sc=np.interp(vt.fillna(11),mid,np.sqrt((tt.zwidth_ra**2+tt.zwidth_dec**2)/2).clip(lower=1))
    nbf=np.ones(len(T))
    if os.path.exists("data/tycho_neighbours.parquet") and os.path.exists("data/tycho_neighbour_inflation.csv"):
        nb=pd.read_parquet("data/tycho_neighbours.parquet")[["id","nb_sep","nb_dm"]]; tab=pd.read_csv("data/tycho_neighbour_inflation.csv")
        x=T[["id"]].merge(nb,on="id",how="left"); cls=np.select([x.nb_dm<-1.5,x.nb_dm<-0.5,x.nb_dm<0.5],["nb brighter by >1.5","brighter 0.5-1.5","similar"],"nb fainter")
        for _,r in tab.iterrows():
            lo,hi=[float(v) for v in r["sep [arcsec]"].split("-")]; k=(x.nb_sep>=lo)&(x.nb_sep<hi)&(cls==r["neighbour"]); nbf[k.values]=max(1.0,r["inflation vs isolated"])
    to=pd.DataFrame(dict(id=T.id.values,source_id=T.source_id.values,frame_dra=fa,frame_ddec=fd,frame_var_aa=vaa,frame_var_ad=vad,frame_var_dd=vdd,
      ra_gaiaframe=T.ra_deg.values-fa/3.6e6/np.cos(np.radians(T.de_deg.values)),dec_gaiaframe=T.de_deg.values-fd/3.6e6,err_scale=sc*nbf,neighbour_inflation=nbf,frame_inputs=inp,g_used=Gt,colour_used=Ct))
    to.to_parquet("data/tycho_frame_correction.parquet"); print("Tycho-2 entries:",len(to),pd.Series(inp).value_counts().to_dict())
    # does the Hipparcos-derived frame model also describe Tycho-2?  weighted mean residual along the model direction
    k=np.isfinite(T.dra.values)&(T.posflg.fillna(" ").values==" ")&(np.hypot(T.za.values,T.zd.values)<5)
    w=1/np.r_[T.e_ra_deg.values[k]**2,T.e_de_deg.values[k]**2]; y=np.r_[T.dra.values[k],T.ddec.values[k]]; x=np.r_[fa[k],fd[k]]
    sl=np.sum(w*x*y)/np.sum(w*x*x); print(f"Tycho-2 residuals regressed on the Hipparcos-derived frame model: slope {sl:.2f} +- {1/np.sqrt(np.sum(w*x*x)):.2f} (1 = same frame term applies)")

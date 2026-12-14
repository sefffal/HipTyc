"""Figures for the write-up (paper/figures/*.pdf). Reads only products of scripts 01-18.
Each figure is an independent part (figparts.py): one whose inputs are missing is SKIPPED with a message naming them.
Panels that need DR3-only products (the HGCA comparison of 12) or the optional NSS validation (17, 18) are left blank."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json, glob, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figparts import part, finish
from scipy.spatial import cKDTree
plt.rcParams.update({"font.size":9,"axes.grid":True,"grid.alpha":0.25,"savefig.bbox":"tight","lines.markersize":4})
mad=lambda x:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
mid=lambda s:[np.mean([float(x) for x in str(v).strip("(]").split(",")]) for v in s]
OUT="paper/figures/"
GB=['0-6','6-7','7-8','8-9','9-10','10-14']; GX=[5.3,6.5,7.5,8.5,9.5,10.6]
O=pd.read_parquet("data/hip2_operators.parquet"); R=pd.read_parquet("data/iad2_abscissae.parquet"); R=R[R.sres>0]; R["z2"]=(R.res/R.sres)**2
g=R.groupby("hip").z2.agg(["sum","size"]); O=O.set_index("hip"); O["u"]=np.sqrt(g["sum"]/(g["size"]-5)); q=O[(O.isol==5)&(O.repaired==0)]
del R
# --- F1 operator
@part("operator.pdf",[])
def _():
    fig,ax=plt.subplots(1,3,figsize=(10,2.9))
    ax[0].hist(q.r_ra,bins=np.linspace(0.5,1.5,101),color="C0"); ax[0].set_xlabel(r"$\sigma_{\rm operator}/\sigma_{\rm catalogue}$ ($\alpha*$)"); ax[0].set_ylabel("stars"); ax[0].set_title("geometry only")
    ax[1].hist(q.r_ra*q.u,bins=np.linspace(0.97,1.03,101),color="C2"); ax[1].set_xlabel(r"$u\,\sigma_{\rm operator}/\sigma_{\rm catalogue}$"); ax[1].set_title("times unit-weight error $u$")
    b=np.logspace(-4,1.2,80); ax[2].hist(O.shift_raw.clip(1e-4),bins=b,histtype="step",color="C3",label="as published"); ax[2].hist(O.shift_max.clip(1e-4),bins=b,histtype="step",color="k",label="after repair")
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].axvline(0.1,ls=":",color="gray"); ax[2].set_xlabel(r"max parameter shift from residuals [$\sigma$]"); ax[2].legend(fontsize=7); ax[2].set_title("residual orthogonality")
    fig.savefig(OUT+"operator.pdf"); plt.close(fig)

# --- F2 rotation
@part("rotation.pdf",['data/diag_L1_plx_uw_kG0_phot_g_mean_mag.csv', 'data/diag_L1_plx_uw_kG0_bp_rp.csv'])
def _():
    tag="L1_plx_uw_kG0"; G=pd.read_csv(f"data/diag_{tag}_phot_g_mean_mag.csv"); C=pd.read_csv(f"data/diag_{tag}_bp_rp.csv")
    fig,ax=plt.subplots(1,3,figsize=(10,3))
    for a,T,x,xl in ((ax[0],G,mid(G.G),"$G$ [mag]"),(ax[1],C,mid(C["BP-RP"]),r"$G_{\rm BP}-G_{\rm RP}$ [mag]")):
        for k,c in zip(("eps_x","eps_y","eps_z"),("C0","C1","C2")): a.errorbar(x,T[k],T.eps_err,fmt="o-",color=c,label=r"$\epsilon_%s$"%k[-1])
        a.axhline(0,color="k",lw=.5); a.set_xlabel(xl); a.set_ylabel("rotation at 1991.25 [mas]")
    ax[0].set_ylim(-1,3); ax[0].legend(fontsize=7); ax[0].set_title("this work (relative to global fit)")
    s2=ax[0].secondary_yaxis("right",functions=(lambda v:v/cfg.T*1000,lambda v:v*cfg.T/1000)); s2.set_ylabel(r"spin equivalent [$\mu$as/yr]")
    if os.path.exists("data/compare_hgca_rotation.csv"):
        H=pd.read_csv("data/compare_hgca_rotation.csv"); Hg=H[H.by=="phot_g_mean_mag"]; x=mid(Hg.bin)
        ax[2].plot(x,np.sqrt(Hg.hgca_x**2+Hg.hgca_y**2+Hg.hgca_z**2),"s-",color="C3",label="left in HGCA vEDR3"); ax[2].plot(x,np.sqrt(Hg.ours_x**2+Hg.ours_y**2+Hg.ours_z**2),"o-",color="k",label="raw Hip$-$DR3")
        ax[2].set_xlabel("$G$ [mag]"); ax[2].set_ylabel(r"$|\epsilon|$ [mas over %g yr]"%cfg.T); ax[2].set_yscale("log"); ax[2].legend(fontsize=7)
    else: print("SKIP: rotation.pdf panel 3 (rotation left in HGCA vEDR3) - needs data/compare_hgca_rotation.csv (12_compare_hgca.py, DR3 only)"); ax[2].set_axis_off()
    fig.tight_layout(); fig.savefig(OUT+"rotation.pdf"); plt.close(fig)

# --- F3 error scales
@part("error_scales.pdf",['data/fit_L1_plx_uw_kG0_G0-6_joint.json', 'data/fit_L1_plx_uw_kG0_G6-7_joint.json', 'data/fit_L1_plx_uw_kG0_G7-8_joint.json', 'data/fit_L1_plx_uw_kG0_G8-9_joint.json', 'data/fit_L1_plx_uw_kG0_G9-10_joint.json', 'data/fit_L1_plx_uw_kG0_G10-14_joint.json', 'data/fit_L1_plx_uw_kG1_G0-6_joint_pm.json', 'data/fit_L1_plx_uw_kG1_G6-7_joint_pm.json', 'data/fit_L1_plx_uw_kG1_G7-8_joint_pm.json', 'data/fit_L1_plx_uw_kG1_G8-9_joint_pm.json', 'data/fit_L1_plx_uw_kG1_G9-10_joint_pm.json', 'data/fit_L1_plx_uw_kG1_G10-14_joint_pm.json', 'data/test_parallax.csv'])
def _():
    J=[json.load(open(f"data/fit_L1_plx_uw_kG0_G{g}_joint.json")) for g in GB]; P=[json.load(open(f"data/fit_L1_plx_uw_kG1_G{g}_joint_pm.json")) for g in GB]; A=pd.read_csv("data/test_parallax.csv")
    fig,ax=plt.subplots(1,3,figsize=(10,2.9))
    ax[0].plot(GX,[j["kH"] for j in J],"o-",label="position + parallax"); ax[0].plot(GX,[p["kH"] for p in P],"s--",label="proper motion + parallax"); ax[0].plot(mid(A.Hp),A.width_hip2_cat,"^:",color="gray",label="parallax width alone (vs $Hp$)")
    ax[0].axhline(1,color="k",lw=.5); ax[0].set_xlabel("$G$ [mag]"); ax[0].set_ylabel(r"Hipparcos error scale $k_H$"); ax[0].legend(fontsize=7)
    ax[1].plot(GX,[j["kG"] for j in J],"o-",color="C3"); ax[1].axhline(1.37,ls=":",color="gray"); ax[1].text(5.4,1.40,"HGCA 1.37",fontsize=7); ax[1].set_xlabel("$G$ [mag]"); ax[1].set_ylabel(r"DR3 propagated-position scale $k_G$")
    ax[2].plot(mid(A.Hp),A.width_hip2_cat,"o-",label="2007 reduction"); ax[2].plot(mid(A.Hp),A.width_hip1,"s-",label="1997 reduction"); ax[2].axhline(1,color="k",lw=.5); ax[2].set_xlabel("$Hp$ [mag]"); ax[2].set_ylabel(r"width of $(\varpi_{\rm Hip}-\varpi_{\rm DR3})/\sigma$"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT+"error_scales.pdf"); plt.close(fig)

# --- F4 mixture / whitened residuals
@part("mixture.pdf",['data/fit_L1_plx_uw_kG0.json', 'data/fit_L1_plx_uw_kG0_G0-6_joint_stars.parquet', 'data/fit_L1_plx_uw_kG0_G6-7_joint_stars.parquet', 'data/fit_L1_plx_uw_kG0_G7-8_joint_stars.parquet', 'data/fit_L1_plx_uw_kG0_G8-9_joint_stars.parquet', 'data/fit_L1_plx_uw_kG0_G9-10_joint_stars.parquet', 'data/fit_L1_plx_uw_kG0_G10-14_joint_stars.parquet'])
def _():
    S=pd.concat([pd.read_parquet(f) for f in glob.glob("data/fit_L1_plx_uw_kG0_G*_joint_stars.parquet")])
    F=json.load(open("data/fit_L1_plx_uw_kG0.json"))
    fig,ax=plt.subplots(1,2,figsize=(7.5,2.9))
    z=np.r_[S.z1,S.z2]; b=np.linspace(-8,8,161); ax[0].hist(z,bins=b,density=True,histtype="step",color="k",label="all calibration stars")
    zc=np.r_[S.z1[S.p_core>0.5],S.z2[S.p_core>0.5]]; wcore=np.mean(S.p_core); ax[0].plot(b,wcore*np.exp(-b*b/2)/np.sqrt(2*np.pi),color="C3",label=f"core, weight {wcore:.2f}")
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-4,1); ax[0].set_xlabel("whitened position residual"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=7)
    sc=np.r_[0,F["scales"],np.nan]; ax[1].bar(range(len(F["scales"])),F["w"][1:1+len(F["scales"])],color="C0"); ax[1].set_xticks(range(len(F["scales"]))); ax[1].set_xticklabels([f"{s:.2g}" for s in F["scales"]],fontsize=7)
    ax[1].set_xlabel(r"companion scale [mas per mas of $\varpi$]"); ax[1].set_ylabel("mixture weight"); ax[1].set_title(f"core weight {F['w'][0]:.2f}",fontsize=8)
    fig.tight_layout(); fig.savefig(OUT+"mixture.pdf"); plt.close(fig)

# --- F5 HGCA
@part("hgca.pdf (HGCA vEDR3: 12_compare_hgca.py, DR3 only)",['data/compare_hgca.csv'])
def _():
    Hc=pd.read_csv("data/compare_hgca.csv"); x=GX
    fig,ax=plt.subplots(1,3,figsize=(10,2.9))
    ax[0].plot(x,Hc.zwidth_hgca,"s-",color="C3",label="HGCA vEDR3"); ax[0].plot(x,Hc.zwidth_ours,"o-",color="k",label="this work"); ax[0].set_xlabel("$G$ [mag]"); ax[0].set_ylabel("robust width of normalised residual"); ax[0].legend(fontsize=7)
    ax[1].plot(x,Hc.hgca_err_uas_yr,"s-",color="C3",label="HGCA"); ax[1].plot(x,Hc.our_err_uas_yr,"o-",color="k",label="this work"); ax[1].set_xlabel("$G$ [mag]"); ax[1].set_ylabel(r"median error [$\mu$as/yr]"); ax[1].legend(fontsize=7)
    ax[2].plot(x,Hc.pct_3sig_hgca,"s-",color="C3",label="HGCA"); ax[2].plot(x,Hc.pct_3sig_ours,"o-",color="k",label="this work"); ax[2].plot(x,Hc.pct_both,"x:",color="gray",label="both"); ax[2].set_xlabel("$G$ [mag]"); ax[2].set_ylabel(r"stars beyond $3\sigma$ [%]"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT+"hgca.pdf"); plt.close(fig)

# --- F6 Tycho sensitivity/calibration
@part("tycho.pdf",['data/test_tycho_dr3.csv'])
def _():
    T=pd.read_csv("data/test_tycho_dr3.csv"); fig,ax=plt.subplots(1,2,figsize=(7.5,2.9))
    for s,mk in (("Tycho-only","o-"),("Hipparcos","s--")):
        qq=T[T["sample"]==s]; xx=mid(qq.VT); ax[0].plot(xx,qq.pm_equiv_mas_yr,mk,label=f"{s}: position baseline")
        ax[1].plot(xx,qq.zwidth_ra,mk,color="C0",label=f"{s} RA"); ax[1].plot(xx,qq.zwidth_dec,mk,color="C1",label=f"{s} Dec")
    ax[0].plot([8,9.5,10.25,10.75,11.25,11.75,13],[1.61,1.9,2.33,2.66,2.98,3.39,3.88],"x:",color="gray",label="Tycho-2 catalogue PM (measured scatter)")
    ax[0].set_yscale("log"); ax[0].set_xlabel("$V_T$ [mag]"); ax[0].set_ylabel("proper-motion equivalent [mas/yr]"); ax[0].legend(fontsize=6.5)
    ax[1].axhline(1,color="k",lw=.5); ax[1].set_xlabel("$V_T$ [mag]"); ax[1].set_ylabel("width of normalised residual"); ax[1].legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(OUT+"tycho.pdf"); plt.close(fig)

# --- F7 Tycho parallax leak
@part("tycho_parallax.pdf",['data/tycho_dr3_residuals.parquet', 'data/hip2.csv'])
def _():
    t=pd.read_parquet("data/tycho_dr3_residuals.parquet"); t=t[t.posflg==" "]
    Op=O.reset_index()[["hip","b2_ra","b2_dec","isol"]]; h=pd.read_csv("data/hip2.csv")[["hip","ra","dec"]].merge(Op,on="hip"); h=h[h.isol==5]
    uv=lambda ra,dec:np.column_stack([np.cos(np.radians(dec))*np.cos(np.radians(ra)),np.cos(np.radians(dec))*np.sin(np.radians(ra)),np.sin(np.radians(dec))])
    _,ix=cKDTree(uv(h.ra.values,h.dec.values)).query(uv(t.ra_deg.values,t.de_deg.values))
    t=t.assign(pa=t.parallax.values*h.b2_ra.values[ix],pd_=t.parallax.values*h.b2_dec.values[ix])
    fig,ax=plt.subplots(figsize=(3.8,3))
    for hip,lab,c in ((False,"Tycho-only","C0"),(True,"Hipparcos stars","C3")):
        qq=t[(t.is_hip==hip)&(t.parallax>8)&(t.vt_mag<10.5)]; x=np.r_[qq.pa,qq.pd_]; y=np.r_[qq.dra,qq.ddec]; bb=np.linspace(-12,12,13); k=np.digitize(x,bb)
        xm=[np.median(x[k==i]) for i in range(1,len(bb)) if (k==i).sum()>40]; ym=[np.median(y[k==i]) for i in range(1,len(bb)) if (k==i).sum()>40]; ye=[mad(y[k==i])/np.sqrt((k==i).sum()) for i in range(1,len(bb)) if (k==i).sum()>40]
        ax.errorbar(xm,ym,ye,fmt="o-",color=c,label=lab)
    ax.plot([-12,12],[-12,12],":",color="gray",label="parallax fully neglected"); ax.axhline(0,color="k",lw=.5)
    ax.set_xlabel("predicted offset if parallax neglected [mas]"); ax.set_ylabel("median Tycho $-$ DR3 [mas]"); ax.legend(fontsize=7)
    fig.savefig(OUT+"tycho_parallax.pdf"); plt.close(fig)

# --- F8 blend response + F9 neighbour inflation
@part("tycho_blend_neighbour.pdf",['data/test_tycho_blend.csv', 'data/tycho_neighbour_inflation.csv'])
def _():
    Bl=pd.read_csv("data/test_tycho_blend.csv"); Nb=pd.read_csv("data/tycho_neighbour_inflation.csv")
    fig,ax=plt.subplots(1,2,figsize=(7.8,3))
    for s,mk,lab in (("Hip ref = A, Tycho flag P","o-","Tycho flag P"),("Hip ref = A, Tycho flag N","s--","Tycho normal")):
        qq=Bl[Bl["sample"]==s]; ax[0].plot(mid(qq["rho [arcsec]"].str.replace("-",",")),qq["median ratio"],mk,label=lab)
    ax[0].axhline(1,color="gray",ls=":"); ax[0].axhline(0,color="k",lw=.5); ax[0].set_xscale("log"); ax[0].set_xlabel(r"separation $\rho$ [arcsec]"); ax[0].set_ylabel("Tycho offset / linear photocentre"); ax[0].legend(fontsize=7); ax[0].set_title("blending response",fontsize=8)
    for nb,c in zip(["nb brighter by >1.5","brighter 0.5-1.5","similar","nb fainter"],["C3","C1","C2","C0"]):
        qq=Nb[Nb.neighbour==nb]; ax[1].plot(mid(qq["sep [arcsec]"].str.replace("-",",")),qq["inflation vs isolated"],"o-",color=c,label=nb.replace("nb ","neighbour "))
    ax[1].axhline(1,color="k",lw=.5); ax[1].set_xscale("log"); ax[1].set_xlabel("distance to nearest Tycho-2 star [arcsec]"); ax[1].set_ylabel("error inflation"); ax[1].legend(fontsize=7); ax[1].set_title("bright neighbours",fontsize=8)
    fig.tight_layout(); fig.savefig(OUT+"tycho_blend_neighbour.pdf"); plt.close(fig)

# --- F10 arbiter + NSS orbits
@part("validation.pdf",['data/test_tycho_arbiter.csv'])
def _():
    Ar=pd.read_csv("data/test_tycho_arbiter.csv")
    fig,ax=plt.subplots(1,2,figsize=(7.8,3))
    for cls,c in (("single 5p","k"),("7p accel","C0"),("stochastic","C2"),("double-flag 5p","C3")):
        qq=Ar[Ar["class"]==cls]; ax[0].errorbar(range(len(qq)),qq.slope,qq.err,fmt="o-",color=c,label=cls)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["5-15","15-50","50-200","200-1500"]); ax[0].axhline(0,color="k",lw=.5); ax[0].set_xlabel("|Hip $-$ DR3| [mas]"); ax[0].set_ylabel("slope (0: Tycho sides with Hipparcos)"); ax[0].legend(fontsize=7)
    if os.path.exists("data/val_nss_orbits_stars.parquet"):
        V=pd.read_parquet("data/val_nss_orbits_stars.parquet"); b=np.logspace(-1,3,60); ax[1].hist(V.r5,bins=b,histtype="step",color="C3",label="DR3 5-parameter solution"); ax[1].hist(V.rn,bins=b,histtype="step",color="k",label="NSS barycentre (orbit removed)")
        ax[1].set_xscale("log"); ax[1].set_xlabel("|Hipparcos $-$ back-propagated Gaia| [mas]"); ax[1].set_ylabel("stars"); ax[1].legend(fontsize=7)
    else: print("SKIP: validation.pdf panel 2 (NSS orbits) - needs data/val_nss_orbits_stars.parquet (17, 18: optional NSS validation)"); ax[1].set_axis_off()
    fig.tight_layout(); fig.savefig(OUT+"validation.pdf"); plt.close(fig)

# --- F11 spatial correlation
@part("spatial_corr.pdf",['data/val_hip_spatial_corr.csv', 'data/val_tycho_spatial_corr.csv'])
def _():
    C1=pd.read_csv("data/val_hip_spatial_corr.csv"); C2=pd.read_csv("data/val_tycho_spatial_corr.csv")
    fig,ax=plt.subplots(figsize=(3.8,3))
    ax.errorbar(mid(C1["sep [deg]"].str.replace("-",",")),C1.correlation,C1["1-sigma"],fmt="o-",color="k",label="Hipparcos $-$ DR3 (core)")
    ax.errorbar(np.array(mid(C2["sep [arcsec]"].str.replace("-",",")))/3600,C2.correlation,C2["1-sigma"],fmt="s--",color="C0",label="Tycho-2 $-$ DR3")
    ax.set_xscale("log"); ax.axhline(0,color="k",lw=.5); ax.set_xlabel("pair separation [deg]"); ax.set_ylabel("correlation of normalised residuals"); ax.legend(fontsize=7)
    fig.savefig(OUT+"spatial_corr.pdf"); plt.close(fig)

print("figures written:",sorted(glob.glob(OUT+"*.pdf")))
finish("19_paper_figures.py")

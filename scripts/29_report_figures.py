"""Figures of the model report (paper/model.tex) -> paper/figures/m_*.pdf of the working folder, and the table rows and
numbers of that report -> paper/model_*.tex. Reads products of 23-28, 30-32 and the DR2 catalogue/comparison when present.
Every series also differs by marker shape; legends are always shown for two or more series.

Each figure and table is an independent part (figparts.py): a part whose inputs do not exist is SKIPPED with a message that
names them, and the rest is still made. Inputs that run_all.sh does not produce: the design-study fits of the report
(unified_A_bins_legacy ... unified_J_att_markers_rv, unified_sim*, unified_final_kG137; commands in README, "Report fits")
and, for releases other than DR3, the HGCA comparison (28)."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import minimize
import calmodel as cm
from figparts import part, finish
C1,C2,C3,C4="#2a78d6","#eb6834","#1baf7a","#eda100"; INK,MUTED,GRID="#0b0b0b","#52514e","#e4e3df"; MK=("o","s","^","D")
plt.rcParams.update({"font.size":8.5,"axes.edgecolor":MUTED,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":MUTED,"axes.grid":True,"grid.color":GRID,"grid.linewidth":0.6,
  "axes.spines.top":False,"axes.spines.right":False,"lines.linewidth":1.6,"lines.markersize":5.5,"lines.markeredgecolor":"white","lines.markeredgewidth":0.9,"errorbar.capsize":0,"legend.frameon":False,"legend.fontsize":8,
  "savefig.bbox":"tight","axes.titlesize":9,"axes.titleweight":"bold","axes.titlelocation":"left","figure.facecolor":"white","axes.axisbelow":True})
OUT="paper/figures/"; REPO=cfg.REPO; mad=lambda x:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
def ref(a,y=1.0): a.axhline(y,color=MUTED,lw=0.8,zorder=1)
def save(fig,name): fig.tight_layout(); fig.savefig(OUT+name); plt.close(fig); print("saved",name)
if not os.path.exists("data/unified_final.json"): raise SystemExit("ERROR: data/unified_final.json not found (25_unified_fit.py final ...): nothing to report")
S=cm.load_sample(); d=S["d"]; N=S["N"]; G=d.phot_g_mean_mag.values; hp=d.hp_mag.values
F=json.load(open("data/unified_final.json")); VER=os.environ.get("CAL_VERSION","v0"); pc=os.path.join(REPO,"comparison","dr2_vs_dr3")

# ---- 1. the Hipparcos error floor: parallax difference
@part("m_floor.pdf (Hipparcos error floor)",['data/test_design_plx_paircov.csv'])
def _():
    dp=S["y"][:,2]; e2=d.e_plx.values**2; g2=(1.3*d.parallax_error.values)**2; vatt=S["CA"][:,2,2]; edges=[5,6,7,8,9,10,11]; hb=np.digitize(hp,edges); xb=[4.5,5.5,6.5,7.5,8.5,9.5,10.5,11.6]
    def nll(v,off,fo):
        x=dp-off; return -np.sum(np.log((1-fo)*np.exp(-0.5*x*x/v)/np.sqrt(2*np.pi*v)+fo*np.exp(-0.5*x*x/(v+9))/np.sqrt(2*np.pi*(v+9))+1e-300))
    W={}
    for nm,vf,t0 in (("catalogue errors as published",lambda t:e2+g2,[]),("one scale + isotropic floor",lambda t:np.exp(t[0])**2*e2+np.exp(t[1])**2+g2,np.log([1,0.5])),("one scale + floor per abscissa",lambda t:np.exp(t[0])**2*e2+np.exp(t[1])**2*vatt+g2,np.log([1,2.0]))):
        f=lambda t:nll(vf(t[:-2]),t[-2],1/(1+np.exp(-t[-1]))); o=minimize(f,np.r_[t0,0.08,-3.0],method="Nelder-Mead",options=dict(maxiter=20000,xatol=1e-5,fatol=1e-4))
        z=(dp-o.x[-2])/np.sqrt(vf(o.x[:-2])); W[nm]=[mad(z[hb==b]) for b in range(8)]
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
    for (nm,w),c,mk in zip(W.items(),(C1,C2,C3),MK): ax[0].plot(xb,w,marker=mk,color=c,label=nm)
    ref(ax[0]); ax[0].set_xlabel("Hp [mag]"); ax[0].set_ylabel("width of (Hip $-$ Gaia parallax) / error"); ax[0].set_title("Parallax difference: three error models"); ax[0].legend(loc="upper right")
    P=pd.read_csv("data/test_design_plx_paircov.csv"); xs={"0-0.5":0.25,"0.5-1":0.75,"1-2":1.5,"2-5":3.5}
    for (cl,q),c,mk in zip(P.groupby("class",sort=False),(C1,C2,C3,C4),MK): ax[1].errorbar([xs[s] for s in q["sep [deg]"]],q["cov [mas2]"],q.err,marker=mk,color=c,label=f"{cl}  (catalogue variance {q['median catalogue var [mas2]'].iloc[0]:.2f})",capsize=0,elinewidth=0.9)
    ref(ax[1],0); ax[1].set_xlabel("separation of the two stars [deg]"); ax[1].set_ylabel("parallax covariance of a pair [mas$^2$]"); ax[1].set_title("Shared error of neighbouring stars"); ax[1].legend(loc="upper right")
    save(fig,"m_floor.pdf")

# ---- 2. scales by magnitude: before and after
@part("m_scales.pdf (scales by magnitude)",['data/unified_A_bins_legacy.json', 'data/unified_H_att_kHb.json'])
def _():
    A=json.load(open("data/unified_A_bins_legacy.json"))["par"]; Hf=json.load(open("data/unified_H_att_kHb.json"))["par"]; gx=[5.3,6.5,7.5,8.5,9.5,10.6]
    kb=lambda p:[p["kH"]]+[p["kH"]*p[f"kHb{i}"] for i in range(1,6)]
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
    ax[0].plot(gx,kb(A),marker=MK[0],color=C1,label="scale per bin, no floor"); ax[0].plot(gx,kb(Hf),marker=MK[1],color=C2,label="scale per bin WITH the floor per abscissa")
    ref(ax[0]); ax[0].set_xlabel("G [mag]"); ax[0].set_ylabel("Hipparcos covariance multiplier $k_H$"); ax[0].set_title("$k_H$ by magnitude, without and with the floor"); ax[0].legend()
    zw=F["zwidth_by_G"]; ax[1].plot([4.5,5.5,6.5,7.5,8.5,9.5,10.5,11.6],list(zw.values()),marker=MK[0],color=C1); ref(ax[1]); ax[1].set_ylim(0.8,1.2)
    ax[1].set_xlabel("G [mag]"); ax[1].set_ylabel("core-weighted whitened width"); ax[1].set_title("Final fit: calibration by magnitude")
    save(fig,"m_scales.pdf")

# ---- 3. the marker
@part("m_marker.pdf (the marker)",['data/accel_markers.parquet', 'data/unified_C_att_stars.parquet', 'data/unified_F_att_markers_stars.parquet'])
def _():
    m=pd.read_parquet("data/accel_markers.parquet")[["hip","z_marker"]]; lab=["<1","1-2","2-3","3-5","5-10","10-30",">30","none"]
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
    cw=F["core_weight_by_class"]; n=F["class_counts"]; b=ax[0].bar(range(8),cw,width=0.55,color=C1)
    for i,(v,k) in enumerate(zip(cw,n)): ax[0].text(i,v+0.02,f"{v:.2f}",ha="center",color=INK,fontsize=8)
    ax[0].set_xticks(range(8)); ax[0].set_xticklabels(lab); ax[0].set_xlabel("marker significance class"); ax[0].set_ylabel("fraction of stars in the core"); ax[0].set_ylim(0,0.9); ax[0].grid(axis="x",visible=False); ax[0].set_title("Core fraction by marker class")
    for nm,c,mk,l in (("C_att",C2,MK[1],"one set of weights"),("F_att_markers",C1,MK[0],"weights per class")):
        s=pd.read_parquet(f"data/unified_{nm}_stars.parquet").merge(m,on="hip"); cl,_=cm.marker_classes(s.z_marker.values)
        w=[np.sqrt(np.sum(s.p_core[cl==k]*(s.z1[cl==k]**2+s.z2[cl==k]**2))/(2*np.sum(s.p_core[cl==k]))) for k in range(7)]; ax[1].plot(range(7),w,marker=mk,color=c,label=l)
    ref(ax[1]); ax[1].set_xticks(range(7)); ax[1].set_xticklabels(lab[:7]); ax[1].set_xlabel("marker significance class"); ax[1].set_ylabel("core-weighted width, position"); ax[1].set_title("Core width, without and with the marker"); ax[1].legend()
    save(fig,"m_marker.pdf")

# ---- 4. frame model
@part("m_frame.pdf (frame model)",['data/test_design_harmonics_cv.csv', 'data/unified_final_stars.parquet', 'data/hip_dr3_residuals.parquet'])
def _():
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.7))
    for r,c,mk in [("dr2",C2,MK[1]),("dr3",C1,MK[0])]+([(cfg.RELEASE,C3,MK[2])] if cfg.RELEASE not in ("dr2","dr3") else []):
        p=os.path.join(cfg.catalogue_dir(VER if r==cfg.RELEASE else "v0",r),"model.json")
        if not os.path.exists(p): continue
        M=json.load(open(p)); bb=dict(zip(M["mean_model"]["names"],M["mean_model"]["beta"])); T=M["ref_epoch"]-1991.25
        ax[0].plot(M["mean_model"]["g_knots"],[1e3*np.linalg.norm([bb[f"rot_{a}:G{g:g}"] for a in "xyz"])/T for g in M["mean_model"]["g_knots"]],marker=mk,color=c,label=f"Gaia {r.upper()}")
    ax[0].set_yscale("log"); ax[0].set_xlabel("G [mag]"); ax[0].set_ylabel("frame spin [$\\mu$as/yr]"); ax[0].set_title("Rotation by magnitude"); ax[0].legend()
    E=pd.read_csv("data/test_design_harmonics_cv.csv"); ax[1].plot(E.L,E["gain vs frame model only"],marker=MK[0],color=C1); ax[1].axvline(10,color=MUTED,lw=0.8); ax[1].text(10.4,300,"adopted",color=MUTED,fontsize=8)
    ax[1].set_xlabel("harmonic degree L"); ax[1].set_ylabel("held-out $\\chi^2$ gain"); ax[1].set_title("Harmonics: gain flattens")
    mm=pd.read_parquet("data/hip_dr3_residuals.parquet",columns=["hip","ra_p","dec_p"]); cells=((8,6,29),(16,12,15),(32,24,7.3),(64,48,3.7))
    for nm,c,mk,l in (("F_att_markers",C2,MK[1],"rotation(G, colour)"),("final",C1,MK[0],"+ harmonics L=10")):
        if not os.path.exists(f"data/unified_{nm}_stars.parquet"): print(f"SKIP: m_frame.pdf series '{l}' - needs data/unified_{nm}_stars.parquet"); continue
        s=pd.read_parquet(f"data/unified_{nm}_stars.parquet").merge(mm,on="hip"); ex=[]
        for nr,nb,_ in cells:
            c_=(np.floor((np.sin(np.radians(s.dec_p))+1)/2*nb).clip(0,nb-1)*nr+np.floor(s.ra_p/360*nr).clip(0,nr-1)).astype(int)
            df=pd.DataFrame(dict(c=c_,wa=s.p_core/s.c_aa,wd=s.p_core/s.c_dd)); df["sa"]=df.wa*s.res_a; df["sd"]=df.wd*s.res_d; df["qa"]=df.sa**2; df["qd"]=df.sd**2
            g=df.groupby("c").sum(); g=g[df.groupby("c").size()>=8]; mean=np.r_[g.sa/g.wa,g.sd/g.wd]; ev=np.r_[g.qa/g.wa**2,g.qd/g.wd**2]; ex.append(np.sqrt(max(np.mean(mean**2-ev),0)))
        ax[2].plot([c[2] for c in cells],ex,marker=mk,color=c,label=l)
    ax[2].set_xscale("log"); ax[2].set_xticks([3.7,7.3,15,29]); ax[2].set_xticklabels(["3.7","7","15","29"]); ax[2].minorticks_off(); ax[2].set_xlabel("cell size [deg]"); ax[2].set_ylabel("unmodelled cell mean, rms [mas]"); ax[2].set_title("What the model leaves"); ax[2].legend()
    save(fig,"m_frame.pdf")

# ---- 5. spatial covariance
@part("m_spatial.pdf (spatial covariance)",['data/hip_spatial_covariance.csv'])
def _():
    T_=pd.read_csv("data/hip_spatial_covariance.csv"); fig,ax=plt.subplots(figsize=(3.6,2.8))
    ax.errorbar(T_.sep_mean,T_.plx_rho_floor,T_.plx_rho_err,marker=MK[0],color=C1,label="parallax (Hipparcos only)",capsize=0,elinewidth=0.9); ax.errorbar(T_.sep_mean,T_.pos_rho_floor,T_.pos_rho_err,marker=MK[1],color=C2,label="position",capsize=0,elinewidth=0.9)
    ref(ax,0); ax.axvline(0.9,color=MUTED,lw=0.8); ax.text(0.95,1.25,"Hipparcos field of view",color=MUTED,fontsize=8); ax.set_xlabel("separation [deg]"); ax.set_ylabel("fraction of the floor in common"); ax.set_title("The floor is shared by neighbours"); ax.legend(loc="center right")
    save(fig,"m_spatial.pdf")

# ---- 6. two releases
@part("m_releases.pdf (DR2 against DR3)",[pc+"/precision.csv",pc+"/gaia_only_difference.csv"])
def _():
    P_=pd.read_csv(pc+"/precision.csv"); Q=pd.read_csv(pc+"/gaia_only_difference.csv"); x=[5.3,6.5,7.5,8.5,9.5,10.6]; fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
    for col,c,mk,l in (("sigma_tot_a",C2,MK[1],"total, Gaia DR2"),("sigma_tot_b",C1,MK[0],"total, Gaia DR3"),("sigma_hip",C3,MK[2],"Hipparcos part (same in both)")): ax[0].plot(x,P_[col],marker=mk,color=c,label=l)
    ax[0].set_yscale("log"); ax[0].set_xlabel("Hp [mag]"); ax[0].set_ylabel("1$\\sigma$ of the 1991 position difference [mas]"); ax[0].set_title("Precision by release"); ax[0].legend()
    ax[1].plot(x,Q.z_nested,marker=MK[0],color=C1); ref(ax[1]); ax[1].set_ylim(0.7,1.4); ax[1].set_xlabel("Hp [mag]"); ax[1].set_ylabel("width of (DR2 $-$ DR3 at 1991) / predicted"); ax[1].set_title("Gaia scales agree without Hipparcos")
    save(fig,"m_releases.pdf")

# ---- 7. HGCA
@part("m_hgca.pdf (HGCA vEDR3; DR3 only)",['data/compare_hgca_unified.csv', 'data/compare_hgca_unified_quiet.csv'])
def _():
    A_=pd.read_csv("data/compare_hgca_unified.csv"); B_=pd.read_csv("data/compare_hgca_unified_quiet.csv"); B_=B_[B_.G!="all"]; mid=lambda s:[np.mean([float(v) for v in str(t).strip("(]").split(",")]) for t in s]
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.7))
    ax[0].plot(mid(A_.G),A_["total ours"],marker=MK[0],color=C1,label="this work"); ax[0].plot(mid(A_.G),A_["total HGCA"],marker=MK[1],color=C2,label="HGCA vEDR3"); ax[0].set_yscale("log"); ax[0].set_xlabel("G [mag]"); ax[0].set_ylabel("median 1$\\sigma$ [$\\mu$as/yr]"); ax[0].set_title("Size of the errors"); ax[0].legend()
    for col,c,mk,l in (("ratio Hipparcos",C3,MK[2],"Hipparcos part"),("ratio Gaia",C4,MK[3],"Gaia part"),("ratio total",C1,MK[0],"total")): ax[1].plot(mid(A_.G),A_[col],marker=mk,color=c,label=l)
    ref(ax[1]); ax[1].set_ylim(0.95,1.3); ax[1].set_xlabel("G [mag]"); ax[1].set_ylabel("this work / HGCA"); ax[1].set_title("Ratio of the errors"); ax[1].legend()
    ax[2].plot(mid(B_.G),B_["width ours"],marker=MK[0],color=C1,label="this work"); ax[2].plot(mid(B_.G),B_["width HGCA"],marker=MK[1],color=C2,label="HGCA vEDR3"); ref(ax[2]); ax[2].set_ylim(0.95,1.35); ax[2].set_xlabel("G [mag]"); ax[2].set_ylabel("width of normalised residual"); ax[2].set_title("Quiet, distant stars"); ax[2].legend()
    save(fig,"m_hgca.pdf")

# ---- 8. perspective term and Tycho-2 parallax geometry
@part("m_persp_tycho.pdf (perspective term, Tycho-2 parallax geometry)",[os.path.join(cfg.catalogue_dir(VER),"hipparcos.parquet")])
def _():
    Hc=pd.read_parquet(os.path.join(cfg.catalogue_dir(VER),"hipparcos.parquet"),columns=["persp_dra","persp_ddec","rv_used"]); t=np.hypot(Hc.persp_dra,Hc.persp_ddec)[Hc.rv_used.notna()].values; xs_=np.logspace(-2,2.7,60)
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.7)); ax[0].plot(xs_,[np.sum(t>x) for x in xs_],color=C1,marker=""); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("perspective term in the 1991 position [mas]"); ax[0].set_ylabel("stars with a larger term"); ax[0].set_title("Size of the perspective term")
    for xv,lb in ((0.1,"0.1 mas"),(1,"1 mas"),(20,"20 mas")): ax[0].annotate(f"{np.sum(t>xv):,}",(xv,np.sum(t>xv)),textcoords="offset points",xytext=(5,4),color=INK,fontsize=8); ax[0].plot([xv],[np.sum(t>xv)],marker="o",color=C1)
    if os.path.exists("data/test_tycho_parallax_geometry.csv"):
        Y=pd.read_csv("data/test_tycho_parallax_geometry.csv").iloc[0]; ks=[c for c in Y.index if c.startswith("kappa") or c=="isotropic"]; v=[float(Y[k].split("+-")[0]) for k in ks]; e=[float(Y[k].split("+-")[1].split()[0]) for k in ks]
        ax[1].errorbar(range(len(ks)),v,e,marker=MK[0],color=C1,capsize=0,elinewidth=0.9); ref(ax[1]); ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels([k.replace("kappa=","") for k in ks]); ax[1].set_ylim(0.5,1.1)
        ax[1].set_xlabel("weight of the inclined slits, $\\kappa$"); ax[1].set_ylabel("fraction of the offset explained"); ax[1].set_title("Tycho-2 neglected parallax")
    save(fig,"m_persp_tycho.pdf")

# ---- numbers and table rows for paper/model.tex (so that no fitted number is typed by hand)
def J(n): return json.load(open(f"data/unified_{n}.json"))
mac={}; Ff=F; p=Ff["par"]
mac.update(fN=f"{Ff['N']:,}",flnL=f"{Ff['lnL']:,.1f}",fkH=f"{p['kH']:.3f}",fsA=f"{p['sA']:.2f}",fkG=f"{p['kG']:.2f}",fplx=f"{Ff['beta'][-1]:+.3f}",fplxerr=f"{Ff['beta_err'][-1]:.3f}",fnpar=str(Ff["npar"]),fnmean=str(len(Ff["beta"])),
  floorplx=f"{p['sA']*np.sqrt(np.median(S['CA'][:,2,2])):.2f}",floorpos=f"{p['sA']*np.sqrt(np.median(0.5*(S['CA'][:,0,0]+S['CA'][:,1,1]))):.2f}",
  zmin=f"{min(Ff['zwidth_by_G'].values()):.2f}",zmax=f"{max(Ff['zwidth_by_G'].values()):.2f}")
if os.path.exists("data/unified_final_kG137.json"):
    K=J("final_kG137"); mac.update(gdlnL=f"{Ff['lnL']-K['lnL']:,.0f}",gkH=f"{K['par']['kH']:.3f}",gsA=f"{K['par']['sA']:.2f}")
num=lambda x,f:format(x,f).replace(",","{,}")      # thousands separator that TeX's math mode does not space
names=[("A_bins_legacy","A","as before: $k_H$, $k_G$ per $G$ bin, isotropic floor; position and parallax independent",13),("B_bins_3x3","B","A with the full $3\\times3$ covariance",13),("C_att","C","one $k_H$, floor per abscissa, one $k_G$",3),
       ("H_att_kHb","H","C $+$ $k_H$ per bin",8),("D_att_kGb","D","C $+$ $k_G$ per bin",8),("E_att_aH_kGb","E","D $+$ isotropic floor",9),("F_att_markers","F","C $+$ mixture weights per mEVA class",3),
       ("G_att_kGb_markers","G","F $+$ $k_G$ per bin",8),("J_att_markers_rv","J","F $\\times$ RV-variability class",3),("final","K","\\textbf{F $+$ harmonics of degree 2--10 (adopted)}",3)]
@part("model_fits.tex (table of the design-study fits)",['data/unified_A_bins_legacy.json', 'data/unified_B_bins_3x3.json', 'data/unified_C_att.json', 'data/unified_H_att_kHb.json', 'data/unified_D_att_kGb.json', 'data/unified_E_att_aH_kGb.json', 'data/unified_F_att_markers.json', 'data/unified_G_att_kGb_markers.json', 'data/unified_J_att_markers_rv.json'])
def _():
    base=J("A_bins_legacy")["lnL"]; rows=[]
    def rng(pp,k):
        v=[pp[k]]+[pp[k]*pp[f"{k}b{i}"] for i in range(1,6)]; return f"{pp[k]:.2f}" if max(v)-min(v)<1e-9 else f"{min(v):.2f}--{max(v):.2f}"
    for n,l,desc,ns in names:
        q=J(n); pp=q["par"]; rows.append(f"{l} & {desc} & {ns} & ${num(q['lnL'],',.1f')}$ & ${num(q['lnL']-base,'+,.0f')}$ & {rng(pp,'kH')} & {('%.2f'%pp['sA']) if pp['sA']>0 else '--'} & {rng(pp,'kG')}\\\\")
    open("paper/model_fits.tex","w").write(("\n".join(rows)+"\n")+"\\bottomrule\n")

@part("model_marker.tex, model_widths.tex",[])
def _():
    lab=["$<1$","1--2","2--3","3--5","5--10","10--30","$>30$","none"]
    open("paper/model_marker.tex","w").write(("significance & "+" & ".join(lab)+"\\\\\\midrule\nstars & "+" & ".join(f"{c:,}" for c in Ff["class_counts"])+"\\\\\ncore weight & "+" & ".join(f"{c:.3f}" for c in Ff["core_weight_by_class"])+"\\\\\n")+"\\bottomrule\n")
    open("paper/model_widths.tex","w").write(("$G$ & "+" & ".join(k.replace("0-5","$<5$").replace("11-20","$>11$").replace("-","--") for k in Ff["zwidth_by_G"])+"\\\\\\midrule\nwidth & "+" & ".join(f"{v:.2f}" for v in Ff["zwidth_by_G"].values())+"\\\\\n")+"\\bottomrule\n")

@part("model_sims.tex (simulated data sets)",['data/unified_sim1_C.json', 'data/unified_sim2_C_aH.json', 'data/unified_sim3_F.json'])
def _():
    sims=[J(n) for n in ("sim1_C","sim2_C_aH","sim3_F")]
    open("paper/model_sims.tex","w").write(("\n".join(f"{i+1} & {q['truth']['par']['kH']:.3f} & {q['par']['kH']:.3f} & {q['truth']['par']['sA']:.2f} & {q['par']['sA']:.2f} & {q['truth']['par']['kG']:.3f} & {q['par']['kG']:.3f}\\\\" for i,q in enumerate(sims))+"\n")+"\\bottomrule\n")

@part("model_spatial.tex",['data/hip_spatial_covariance.csv'])
def _():
    sp=pd.read_csv("data/hip_spatial_covariance.csv")
    open("paper/model_spatial.tex","w").write(("\n".join(f"{r.sep_lo:g}--{r.sep_hi:g} & {int(r.pairs):,} & ${r.plx_cov_mas2:.3f}\\pm{r.plx_cov_err:.3f}$ & ${r.plx_rho_floor:.2f}\\pm{r.plx_rho_err:.2f}$ & ${r.pos_rho_floor:.2f}\\pm{r.pos_rho_err:.2f}$\\\\" for r in sp.itertuples())+"\n")+"\\bottomrule\n")

@part("model_hgca*.tex (DR3 only)",['data/compare_hgca_unified.csv', 'data/compare_hgca_unified_quiet.csv', 'data/compare_hgca_unified_core.csv'])
def _():
    A_=pd.read_csv("data/compare_hgca_unified.csv"); gl=lambda g:str(g).strip("(]").replace(", ","--")
    open("paper/model_hgca.tex","w").write(("\n".join(f"{gl(r.G)} & {int(r.N):,} & {r[3]:.0f} & {r[4]:.0f} & {r[9]:.2f} & {r[10]:.2f} & {r[11]:.2f} & {r[12]:.1f} & {r[13]:.1f}\\\\" for r in A_.itertuples())+"\n")+"\\bottomrule\n")
    B_=pd.read_csv("data/compare_hgca_unified_quiet.csv"); Cc=pd.read_csv("data/compare_hgca_unified_core.csv").set_index("G")
    open("paper/model_hgca_quiet.tex","w").write(("\n".join(f"{gl(r.G)} & {int(r.N):,} & {r[3]:.2f} & {r[8]:.2f} & {r[4]:.2f} & {r[9]:.2f} & {r[7]:.1f} & {r[12]:.1f}\\\\" for r in B_.itertuples())+"\n")+"\\bottomrule\n")
    open("paper/model_hgca_core.tex","w").write(("$G$ & "+" & ".join(str(g).replace("-","--") for g in Cc.index)+"\\\\\\midrule\nthis work & "+" & ".join(f"{v:.2f}" for v in Cc["width ours"])+"\\\\\nHGCA errors & "+" & ".join(f"{v:.2f}" for v in Cc["width in HGCA errors"])+"\\\\\n")+"\\bottomrule\n")
    allq=B_[B_.G=="all"].iloc[0]; mac.update(hq=f"{int(allq.N):,}",hwo=f"{allq[2]:.2f}",hwh=f"{allq[7]:.2f}",hmo=f"{allq[3]:.2f}",hmh=f"{allq[8]:.2f}",hcore=f"{Cc.loc['all','width in HGCA errors']:.2f}",hrmin=f"{A_['ratio total'].min():.2f}",hrmax=f"{A_['ratio total'].max():.2f}")

@part("model_releases.tex, model_spin.tex (DR2 against DR3)",[pc+"/summary.json",pc+"/precision.csv",pc+"/gaia_only_difference.csv"]+[os.path.join(REPO,"catalogues",r,"v0","model.json") for r in ("dr2","dr3")])
def _():
    MA=json.load(open(os.path.join(REPO,"catalogues","dr2","v0","model.json"))); sm=json.load(open(pc+"/summary.json")); P_=pd.read_csv(pc+"/precision.csv"); Q=pd.read_csv(pc+"/gaia_only_difference.csv")
    mac.update(dN=f"{MA['N_calibration']:,}",dkH=f"{MA['scale_parameters']['kH']:.3f}",dsA=f"{MA['scale_parameters']['sA']:.2f}",dkG=f"{MA['scale_parameters']['kG']:.2f}",dplx=f"{MA['parallax_offset_hip_minus_gaia']:+.3f}",
      rrank=f"{sm['rank_pcore']:.2f}",rmove=f"{100*sm['pcore_moves']:.1f}",rN=f"{sm['N']:,}")
    open("paper/model_releases.tex","w").write(("\n".join(f"{int(a.hp_lo)}--{int(a.hp_hi)} & {int(a.N):,} & {a.sigma_hip:.2f} & {a.sigma_tot_a:.2f} & {a.sigma_tot_b:.2f} & {1e3*a.sigma_tot_a/24.25:.0f} & {1e3*a.sigma_tot_b/24.75:.0f} & {b.z_nested:.2f} & {b.z_independent:.2f}\\\\" for a,b in zip(P_.itertuples(),Q.itertuples()))+"\n")+"\\bottomrule\n")
    rows=[]
    for r in ("dr2","dr3"):
        M=json.load(open(os.path.join(REPO,"catalogues",r,"v0","model.json"))); bb=dict(zip(M["mean_model"]["names"],M["mean_model"]["beta"])); T=M["ref_epoch"]-1991.25
        for g in (6.5,7.5,8.5,9.5):
            v=np.array([bb[f"rot_{a}:G{g:g}"] for a in "xyz"])/T; rows.append(f"{r.upper()} & {g:g} & ${v[0]:+.3f}$ & ${v[1]:+.3f}$ & ${v[2]:+.3f}$ & {np.linalg.norm(v):.3f}\\\\")
    open("paper/model_spin.tex","w").write(("\n".join(rows)+"\n")+"\\bottomrule\n")

# ---- Hipparcos proper motions (32_hip_pm_calibration.py): table rows for the report
@part("model_pm.tex, model_pm_widths.tex (Hipparcos proper motions)",['data/hip_pm_catalogue.json', 'data/hip_pm_bins.json', 'data/hip_pm_bins_floor.json', 'data/hip_pm_predicted.json', 'data/hip_pm_free.json', 'data/hip_pm_free_floor.json'])
def _():
    R={n:json.load(open(f"data/hip_pm_{n}.json")) for n in ("catalogue","bins","bins_floor","predicted","free","free_floor")}; b0=R["bins"]["lnL"]; rows=[]
    for n,desc in (("catalogue","published covariance, nothing fitted"),("bins","one multiplier per $G$ bin"),("bins_floor","the same, plus an isotropic floor"),
                   ("predicted","\\textbf{$k_H$ and $\\sigma_A$ taken from the position and parallax fit}"),("free","$k_H$ and $\\sigma_A$ fitted to the proper motions"),("free_floor","the same, plus an isotropic floor")):
        q=R[n]; pp=q["par"]; kb=q["kH_by_bin"]; kh=f"{pp['kH']:.3f}" if max(kb)-min(kb)<1e-9 else f"{min(kb):.2f}--{max(kb):.2f}"
        rows.append(f"{desc} & {len(q['active'])} & ${num(q['lnL']-b0,'+,.0f')}$ & {kh} & {('%.2f'%pp['sA']) if pp['sA']>0 else '--'} & {('%.2f'%pp['aH']) if pp['aH']>1e-3 else '--'}\\\\")
    open("paper/model_pm.tex","w").write("\n".join(rows)+"\n\\bottomrule\n")
    q=R["predicted"]; ks=list(q["zwidth_by_G"]); hd=" & ".join(k.replace("0-5","$<5$").replace("11-20","$>11$").replace("-","--") for k in ks)
    open("paper/model_pm_widths.tex","w").write("$G$ & "+hd+"\\\\\\midrule\npublished $1\\sigma$ [mas/yr] & "+" & ".join(f"{q['sigma_catalogue_by_G'][k]:.2f}" for k in ks)+"\\\\\nmodel $1\\sigma$ [mas/yr] & "+" & ".join(f"{q['sigma_model_by_G'][k]:.2f}" for k in ks)
      +"\\\\\ncore width, predicted & "+" & ".join(f"{q['zwidth_by_G'][k]:.2f}" for k in ks)+"\\\\\ncore width, fitted & "+" & ".join(f"{R['free']['zwidth_by_G'][k]:.2f}" for k in ks)+"\\\\\n\\bottomrule\n")
    sp=q["spin_mas_yr"]; pmac=dict(pmdl=num(q["lnL"]-b0,",.0f"),pmsA=f"{R['free']['par']['sA']:.2f}",pmkH=f"{R['free']['par']['kH']:.3f}",pmfloor=f"{R['free_floor']['par']['aH']:.2f}",pmcat=num(b0-R["catalogue"]["lnL"],",.0f"),
      pmspin=", ".join(f"${np.mean([sp[g][i] for g in sp]):+.2f}$" for i in range(3)),pmspinabs=f"{np.mean([np.linalg.norm(sp[g]) for g in sp]):.2f}")
    mac.update(pmac); print("proper-motion rows written")

open("paper/model_numbers.tex","w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k,v in mac.items())); print("numbers written:",len(mac),"macros")
finish("29_report_figures.py")

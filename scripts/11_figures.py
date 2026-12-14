"""Summary figure for the DR3 dry run."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, os
tag="L1_plx_uw_kG0"
G=pd.read_csv(f"data/diag_{tag}_phot_g_mean_mag.csv"); C=pd.read_csv(f"data/diag_{tag}_bp_rp.csv")
A=pd.read_csv("data/test_parallax.csv"); B=pd.read_csv("data/test_blend.csv"); B=B[B["sample"]=="all"]
mid=lambda s:[np.mean([float(x) for x in v.strip("(]").split(",")]) for v in s]
fig,ax=plt.subplots(2,3,figsize=(15,8.5))
a=ax[0,0]; x=mid(G.G); 
for k,c in zip(("eps_x","eps_y","eps_z"),("C0","C1","C2")): a.errorbar(x,G[k],G.eps_err,fmt="o-",color=c,label=k.replace("eps_","rotation "))
a.axhline(0,color="k",lw=.5); a.set_xlabel("G [mag]"); a.set_ylabel("frame rotation at 1991.25 [mas]"); a.set_title("Hipparcos − DR3 rotation vs magnitude"); a.legend(); a.set_ylim(-1,3)
a2=a.secondary_yaxis("right",functions=(lambda v:v/cfg.T*1000,lambda v:v*cfg.T/1000)); a2.set_ylabel("DR3 spin equivalent [µas/yr]")
a=ax[0,1]; x=mid(C["BP-RP"])
for k,c in zip(("eps_x","eps_y","eps_z"),("C0","C1","C2")): a.errorbar(x,C[k],C.eps_err,fmt="o-",color=c)
a.axhline(0,color="k",lw=.5); a.set_xlabel("BP − RP [mag]"); a.set_ylabel("frame rotation at 1991.25 [mas]"); a.set_title("Rotation vs colour")
a=ax[0,2]; x=mid(A.Hp)
a.plot(x,A.width_hip2_cat,"o-",label="2007 reduction"); a.plot(x,A.width_hip1,"s-",label="1997 reduction"); a.axhline(1,color="k",lw=.5)
a.set_xlabel("Hp [mag]"); a.set_ylabel("width of (ϖ_Hip − ϖ_DR3)/σ"); a.set_title("Parallax null test"); a.legend()
a=ax[1,0]; x=mid(B.Hp)
a.plot(x,B.scatter_hip2_only,"o-",label="2007 only"); a.plot(x,B.scatter_hip1_only,"s-",label="1997 only"); a.plot(x,B.scatter_best,"k^-",label="best blend")
for xi,yi,f in zip(x,B.scatter_best,B.f_best): a.annotate(f"f={f:.2f}",(xi,yi),textcoords="offset points",xytext=(0,-14),ha="center",fontsize=8)
a.set_yscale("log"); a.set_xlabel("Hp [mag]"); a.set_ylabel("robust scatter of position residual [mas]"); a.set_title("Blend of the two reductions"); a.legend()
if os.path.exists("data/test_tycho_dr3.csv"):
    T=pd.read_csv("data/test_tycho_dr3.csv")
    a=ax[1,1]
    for s,m in (("Tycho-only","o-"),("Hipparcos","s--")):
        q=T[T["sample"]==s]; x=mid(q.VT); a.plot(x,q.pm_equiv_mas_yr,m,label=f"{s}: position baseline"); 
        if s=="Tycho-only": a.plot(x,q.tycho2_cat_pm_err,"x:",color="gray",label="Tycho-2 catalogue PM error")
    a.set_yscale("log"); a.set_xlabel("VT [mag]"); a.set_ylabel("proper-motion equivalent [mas/yr]"); a.set_title("Tycho-2 position vs DR3: sensitivity"); a.legend(fontsize=8)
    a=ax[1,2]
    for s,m in (("Tycho-only","o-"),("Hipparcos","s--")):
        q=T[T["sample"]==s]; x=mid(q.VT); a.plot(x,q.zwidth_ra,m,color="C0",label=f"{s} RA"); a.plot(x,q.zwidth_dec,m,color="C1",label=f"{s} Dec")
    a.axhline(1,color="k",lw=.5); a.set_xlabel("VT [mag]"); a.set_ylabel("width of normalised residual"); a.set_title("Tycho-2 error calibration"); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/dry_run_summary.png",dpi=130); print("saved")

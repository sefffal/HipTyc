"""Tables asked for in the TGCA v5.2 comparison note (items 2 and 4), written next to the catalogue in for_tgca/:
  hip_leak_vectors.csv.gz  per Hipparcos entry with scan records: solution type, t_star, mean epoch, the parallax-leak vectors
                           b2 (position-only fit) and b4 (position + proper-motion fit, position at J1991.25), the unit-weight
                           error u, and the operator covariance (A'WA)^-1 (15 elements, order alpha*, delta, plx, mu_a*, mu_d)
  NORMALISATION.md         how the operator is normalised against the Hipparcos-2 catalogue, and the check of the published
                           weight matrix U
usage: 36_tgca_exports.py VERSION"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import numpy as np, pandas as pd
ver=sys.argv[1] if len(sys.argv)>1 else "v0"; out=os.path.join(cfg.catalogue_dir(ver),"for_tgca"); os.makedirs(out,exist_ok=True)
O=pd.read_parquet("data/hip2_operators.parquet"); h=pd.read_csv("data/hip2.csv")
O=O[O["cov"].notna()].merge(h[["hip","sn","e_ra_rad","e_de_rad","e_plx","e_pm_ra","e_pm_de"]+[f"u{i}" for i in range(1,16)]+["f2","ntr"]],on="hip",how="left").reset_index(drop=True)
C=np.stack(O["cov"].values).reshape(-1,5,5); N=len(O); nm=["ra","dec","plx","pmra","pmdec"]
# unit-weight error u = sqrt(chi2/(n-p)) of the published residuals (05_select_and_residuals.py); where 05 has no row (no Gaia
# counterpart) the ratio catalogue error / operator error is given instead (flag unit_weight_from_residuals = False)
uw5=pd.read_parquet("data/hip_dr3_residuals.parquet",columns=["hip","uw"]).drop_duplicates("hip").set_index("hip").uw.reindex(O.hip.values).values
uwr=np.nanmedian(np.column_stack([O.e_ra_rad,O.e_de_rad,O.e_plx,O.e_pm_ra,O.e_pm_de])/np.sqrt(np.einsum("nii->ni",C)),1); fromres=np.isfinite(uw5); uw=np.where(fromres,uw5,uwr)
T=pd.DataFrame(dict(hip=O.hip,solution_type=O.sn,isol=O.isol,records_repaired=O.repaired,records_consistent=O.shift_max<0.1,t_star=O.tstar,t_mean=O.tmean,
    b2_ra=O.b2_ra,b2_dec=O.b2_dec,b4_ra=O.b4_ra,b4_dec=O.b4_dec,unit_weight=uw,unit_weight_from_residuals=fromres))
for i in range(5):
    for j in range(i,5): T[f"opcov_{nm[i]}_{nm[j]}"]=C[:,i,j]
T.to_csv(os.path.join(out,"hip_leak_vectors.csv.gz"),index=False,float_format="%.6g")
# the published weight matrix U (I/311, 15 elements, column-wise upper triangle): does inv(U'U) give the catalogue covariance?
k=(O.sn==5)&(O.shift_max<0.1)&fromres; u=O.loc[k,[f"u{i}" for i in range(1,16)]].values; Ck=C[k.values]; s=np.sqrt(np.einsum("nii->ni",Ck))
U=np.zeros((len(u),5,5))
for q,(i,j) in enumerate([(i,j) for j in range(5) for i in range(j+1)]): U[:,i,j]=u[:,q]
e=O.loc[k,["e_ra_rad","e_de_rad","e_plx","e_pm_ra","e_pm_de"]].values; r1=np.median(np.sqrt(np.einsum("nii->ni",np.linalg.inv(np.einsum("nji,njk->nik",U,U))))/e,0)
R=Ck/s[:,:,None]/s[:,None,:]; X=np.transpose(np.linalg.cholesky(np.linalg.inv(R)),(0,2,1)); iu=np.triu_indices(5,1); cc=np.corrcoef(U[:,iu[0],iu[1]].ravel(),X[:,iu[0],iu[1]].ravel())[0,1]
dg=np.median(np.abs(np.einsum("nii->ni",U)-np.einsum("nii->ni",X)))
ru=np.median(np.sqrt(np.einsum("nii->ni",Ck))*uw[k.values][:,None]/e,0)
open(os.path.join(out,"NORMALISATION.md"),"w").write(f"""# Normalisation of the Hipparcos-2 operator (reply to TGCA comparison note, item 4)

The calibration never uses the weight matrix U published with the Hipparcos-2 catalogue. Each star's operator is built from its
own intermediate astrometric data (2014 Java-tool residual records, after the repair of shifted records):

  A = design matrix of the abscissae (rows cpsi, spsi, parf, t cpsi, t spsi; 7/9-parameter solutions add the acceleration columns),
  W = diag(1 / sres^2)   (sres = formal abscissa error of the record),
  operator H = (A'WA)^-1 A'W,   operator covariance C_op = (A'WA)^-1   (column `opcov_*` of hip_leak_vectors.csv.gz).

The catalogue covariance is u^2 C_op with u = sqrt(chi2 / (n - p)) of the published residuals (the unit-weight error, column
`unit_weight`). Check on {int(k.sum()):,} plain five-parameter stars with consistent records: sqrt(diag(u^2 C_op)) / catalogue
error = {', '.join(f'{x:.4f}' for x in ru)} (alpha*, delta, plx, mu_a*, mu_d; medians).

The calibrated Hipparcos covariance of the catalogue is kH^2 u^2 C_op + sA^2 H H' (hipparcos.parquet, `hip_cov_*`; kH, sA in model.json).

**The published U.** Read as the column-wise upper triangle (U11, U12, U22, U13, U23, U33, ...), taken literally inv(U'U) gives
sqrt(diag) / catalogue error = {', '.join(f'{x:.2f}' for x in r1)} (medians), which is the factor ~1.6 in RA that the note reports.
Its diagonal is ~1, so U is normalised; the closest convention we found is the upper Cholesky factor of the inverse CORRELATION
matrix of the solution: the diagonals agree (median |difference| {dg:.3f}) but the off-diagonal elements only correlate at
{cc:.2f} with it (they are larger by factors 1.2-1.9). We could not identify an exact convention, and recommend using the
IAD-based operator covariance above instead of U.

**Leak vectors.** b2 = (A2'WA2)^-1 A2'W parf with A2 = the two position columns (position-only fit); b4 = the position part of
the same with the two proper-motion columns as well (position at J1991.25). Equivalently, from the five-parameter covariance,
b4 = -C[x, plx] / C[plx, plx] and b2 = N_xx^-1 N_x,plx with N = C^-1 (checked to 1e-14 on all Hipparcos stars,
27_tycho_parallax_geometry.py). A fit that neglects the parallax displaces the position by parallax x b. t_star is the epoch
(years from J1991.25) that minimises the Hipparcos position variance; t_mean the weighted mean epoch of the abscissae.
""")
print("written",out,":",len(T),"Hipparcos entries; U check:",np.round(r1,2),"; operator x u / catalogue:",np.round(ru,4))

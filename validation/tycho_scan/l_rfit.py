# r from (a) Tycho-1 position-block shape, (b) leak regression chi2, (c) the published (rotated) Tycho-2 ellipse shape
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
O=pd.read_parquet("orbits_w_all.parquet"); orb={c:O[c].values for c in O.columns}; orb["h_deg"]=0.45
T1=pd.read_parquet("../../static/tycho1_main.parquet"); T1=T1[T1.e_plx.notna()&(T1.e_plx>0)&T1.source.isna()&T1.hip.isna()].sample(4000,random_state=3).reset_index(drop=True)
NM=["ra","dec","plx","pmra","pmdec"]; e=[T1["e_"+n].values for n in NM]
cn={(0,1):"c_de_ra",(0,2):"c_plx_ra",(1,2):"c_plx_de",(0,3):"c_pmra_ra",(1,3):"c_pmra_de",(2,3):"c_pmra_plx",(0,4):"c_pmde_ra",(1,4):"c_pmde_de",(2,4):"c_pmde_plx",(3,4):"c_pmde_pmra"}
C1=np.zeros((len(T1),5,5))
for i in range(5): C1[:,i,i]=e[i]**2
for (i,j),c in cn.items(): C1[:,i,j]=C1[:,j,i]=T1[c].values*e[i]*e[j]
ok=np.all(np.linalg.eigvalsh(C1)>0,axis=1); T1=T1[ok].reset_index(drop=True); C1=C1[ok]; N1=np.linalg.inv(C1); X1=np.linalg.inv(N1[:,:2,:2])
def shape(C):
    th=0.5*np.degrees(np.arctan2(2*C[:,0,1],C[:,0,0]-C[:,1,1])); tr=C[:,0,0]+C[:,1,1]; dt=np.sqrt((C[:,0,0]-C[:,1,1])**2+4*C[:,0,1]**2); return th,np.sqrt((tr-dt)/(tr+dt))
th1,q1=shape(X1)
PS=[ts.passes(T1.ra.values[i],T1.dec.values[i],orb) for i in range(len(T1))]
for r in (0.0,0.05,0.1,0.2,0.3,0.5,0.75,1.0):
    Xd=np.array([np.linalg.inv(ts.weights(p["cpsi"],p["spsi"],p["w"],r)[1]) for p in PS]); thd,qd=shape(Xd)
    el=q1<0.7; dth=(th1-thd+90)%180-90
    print(f"r={r:4.2f}: Tycho-1 N_xx^-1 axis ratio median {np.median(q1):.3f} design {np.median(qd):.3f}; corr {np.corrcoef(q1,qd)[0,1]:.3f}; orientation median|d| {np.median(np.abs(dth[el])):.1f} deg (N={el.sum()})")

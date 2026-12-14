# validation (iii): normal-matrix blocks implied by the generator design vs Tycho-1 five-parameter solutions (N = C^-1)
# usage: i_tycho1.py ORBITS_PARQUET WCOL R
import sys; sys.path.insert(0, "../../scripts")
import numpy as np, pandas as pd, tycho_scan as ts
O=pd.read_parquet(sys.argv[1]); wcol=sys.argv[2]; r=float(sys.argv[3])
orb={c:O[c].values for c in O.columns}; orb["h_deg"]=0.45
if wcol!="none": orb["rate"]=orb["rate"]*O[wcol].values
T1=pd.read_parquet("../../static/tycho1_main.parquet"); T1=T1[T1.e_plx.notna()&(T1.e_plx>0)&T1.source.isna()&T1.hip.isna()].reset_index(drop=True)
T1=T1.sample(6000,random_state=2).reset_index(drop=True)
NM=["ra","dec","plx","pmra","pmdec"]; e=[T1["e_"+n].values for n in NM]
cn={(0,1):"c_de_ra",(0,2):"c_plx_ra",(1,2):"c_plx_de",(0,3):"c_pmra_ra",(1,3):"c_pmra_de",(2,3):"c_pmra_plx",(0,4):"c_pmde_ra",(1,4):"c_pmde_de",(2,4):"c_pmde_plx",(3,4):"c_pmde_pmra"}
C1=np.zeros((len(T1),5,5))
for i in range(5): C1[:,i,i]=e[i]**2
for (i,j),c in cn.items(): C1[:,i,j]=C1[:,j,i]=T1[c].values*e[i]*e[j]
ok=np.all(np.linalg.eigvalsh(C1)>0,axis=1); T1=T1[ok].reset_index(drop=True); C1=C1[ok]; N1=np.linalg.inv(C1)
def blocks(N):
    Nxx=N[...,:2,:2]; b=np.linalg.solve(Nxx,N[...,:2,2:3])[...,0]; E=np.linalg.solve(Nxx,N[...,:2,3:5])
    S=np.linalg.solve(Nxx,N[...,3:5,3:5])-E@E      # epoch spread (yr^2) in the position metric
    return b,E,S
b1,E1,S1=blocks(N1)
Nd=[]
for i in range(len(T1)):
    p=ts.passes(T1.ra.values[i],T1.dec.values[i],orb)
    u=np.stack([p["cpsi"],p["spsi"]],-1); v=np.stack([-p["spsi"],p["cpsi"]],-1); M=p["w"][:,None,None]*(u[:,:,None]*u[:,None,:]+r*v[:,:,None]*v[:,None,:])
    P=ts.parallax_vectors(T1.ra.values[i],T1.dec.values[i],p["earth"]); t=p["epoch"]
    J=np.zeros((len(t),2,5)); J[:,0,0]=J[:,1,1]=1; J[:,:,2]=P; J[:,0,3]=J[:,1,4]=t
    Nd.append(np.einsum("kai,kab,kbj->ij",J,M,J))
Nd=np.array(Nd); bd,Ed,Sd=blocks(Nd)
def rep(lab,A,B):
    A=A.reshape(len(A),-1); B=B.reshape(len(B),-1)
    for q in range(A.shape[1]):
        sl=np.sum(A[:,q]*B[:,q])/np.sum(B[:,q]**2); print(f"  {lab}[{q}]: rms Tycho-1 {np.std(A[:,q]):.4f}  rms(design - Tycho-1) {np.std(B[:,q]-A[:,q]):.4f}  corr {np.corrcoef(A[:,q],B[:,q])[0,1]:.3f}  slope Tycho-1 on design {sl:.3f}  medians {np.median(A[:,q]):+.4f} / {np.median(B[:,q]):+.4f}")
print(f"orbits {sys.argv[1]} weights {wcol} r={r}: {len(T1)} Tycho-1 own solutions (no HIP)")
rep("leak b (a*,d)",b1,bd); rep("epoch matrix E (aa,ad,da,dd)",E1,Ed); rep("epoch spread S (aa,ad,da,dd)",S1,Sd)
np.savez("i_tycho1_last.npz",b1=b1,bd=bd,E1=E1,Ed=Ed,S1=S1,Sd=Sd,ra=T1.ra.values,dec=T1.dec.values,vt=T1.vt.values)

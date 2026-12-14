"""Shared helpers for the Hipparcos/Tycho-2 vs Gaia calibration dry run."""
import numpy as np
from scipy.special import lpmv as _lpmv
AV=4.740470446  # km/s per au/yr
MAS=np.radians(1/3.6e6)

def propagate(ra,dec,plx,pmra,pmdec,rv,dt):
    """Rigorous space-motion propagation (ESA SP-1200 Vol.1 sec.1.5.5).
    ra,dec deg; plx mas; pm mas/yr (pmra includes cos dec); rv km/s; dt yr. Returns ra,dec,plx,pmra,pmdec."""
    a=np.radians(ra); d=np.radians(dec)
    ca,sa,cd,sd=np.cos(a),np.sin(a),np.cos(d),np.sin(d)
    p=np.stack([-sa,ca,np.zeros_like(a)]); q=np.stack([-sd*ca,-sd*sa,cd]); r=np.stack([cd*ca,cd*sa,sd])
    mu=(p*pmra+q*pmdec)*MAS; zeta=np.nan_to_num(rv)*plx/AV*MAS
    mu2=(mu**2).sum(0)
    f=1/np.sqrt(1+2*zeta*dt+(mu2+zeta**2)*dt**2)
    u=(r*(1+zeta*dt)+mu*dt)*f
    mu1=(mu*(1+zeta*dt)-r*mu2*dt)*f**3
    a1=np.arctan2(u[1],u[0]); d1=np.arcsin(np.clip(u[2],-1,1))
    ca,sa,cd,sd=np.cos(a1),np.sin(a1),np.cos(d1),np.sin(d1)
    p1=np.stack([-sa,ca,np.zeros_like(a1)]); q1=np.stack([-sd*ca,-sd*sa,cd])
    return np.degrees(a1)%360,np.degrees(d1),plx*f,(p1*mu1).sum(0)/MAS,(q1*mu1).sum(0)/MAS

def offset_mas(ra1,dec1,ra0,dec0):
    """Tangent-plane offset (mas) of point 1 from point 0: (d_ra*cos dec, d_dec)."""
    dra=(ra1-ra0+180)%360-180
    return dra*np.cos(np.radians(dec0))*3.6e6,(dec1-dec0)*3.6e6

def gaia_cov5(g):
    """5x5 DR3 covariance (ra*,dec,plx,pmra,pmdec) from a gaia_source dataframe."""
    n=["ra","dec","parallax","pmra","pmdec"]; N=len(g); C=np.zeros((N,5,5))
    for i,a in enumerate(n):
        C[:,i,i]=g[a+"_error"].values**2
        for j in range(i+1,5):
            C[:,i,j]=C[:,j,i]=g[f"{a}_{n[j]}_corr"].values*g[a+"_error"].values*g[n[j]+"_error"].values
    return C

def backprop_with_jac(g,dt,rv):
    """Propagate DR3 rows by dt (array or scalar) and return position, the 2x5 Jacobian of the
    propagated tangent-plane position w.r.t. the DR3 5 parameters, and d(pos)/d(rv) [mas per km/s]."""
    x=[g.ra.values,g.dec.values,g.parallax.values,g.pmra.values,g.pmdec.values]
    ra0,dec0,*_=propagate(*x,rv,dt)
    J=np.zeros((len(g),2,5)); eps=[1e-3,1e-3,1e-3,1e-4,1e-4]  # mas, mas/yr
    for k in range(5):
        y=[v.copy() for v in x]
        if k==0: y[0]=y[0]+eps[k]/3.6e6/np.cos(np.radians(x[1]))
        elif k==1: y[1]=y[1]+eps[k]/3.6e6
        else: y[k]=y[k]+eps[k]
        r1,d1,*_=propagate(*y,rv,dt); o=offset_mas(r1,d1,ra0,dec0)
        J[:,0,k]=o[0]/eps[k]; J[:,1,k]=o[1]/eps[k]
    r1,d1,*_=propagate(*x,np.nan_to_num(rv)+1.0,dt); o=offset_mas(r1,d1,ra0,dec0)
    return ra0,dec0,J,np.column_stack(o)

def rot_design(ra,dec):
    """Design rows for a small frame rotation eps=(x,y,z): d_ra* = M0@eps, d_dec = M1@eps."""
    a=np.radians(ra); d=np.radians(dec)
    M0=np.column_stack([-np.sin(d)*np.cos(a),-np.sin(d)*np.sin(a),np.cos(d)])
    M1=np.column_stack([np.sin(a),-np.cos(a),np.zeros_like(a)])
    return M0,M1

_VSH_NORM={}
def _vsh_raw(ra,dec,L):
    a=np.radians(ra); x=np.sin(np.radians(dec)); cd=np.cos(np.radians(dec)); cols=[];names=[]
    h=1e-5
    for l in range(1,L+1):
        for mm in range(0,l+1):
            P=_lpmv(mm,l,x); dP=(_lpmv(mm,l,np.clip(x+h,-1,1))-_lpmv(mm,l,np.clip(x-h,-1,1)))/(2*h)*cd  # dP/d(dec)
            for trig,dtrig,nm in ((np.cos(mm*a),-mm*np.sin(mm*a),"c"),(np.sin(mm*a),mm*np.cos(mm*a),"s")):
                if mm==0 and nm=="s": continue
                Ya=P*dtrig/cd; Yd=dP*trig
                cols.append((Ya,Yd)); names.append(f"S{l}{mm}{nm}")
                cols.append((Yd,-Ya)); names.append(f"T{l}{mm}{nm}")
    return np.column_stack([c[0] for c in cols]),np.column_stack([c[1] for c in cols]),names
def vsh_degree(L):
    """Degree l of every column returned by vsh(ra, dec, L), in the same order. (The names alone are ambiguous: 'S10c' is
    l = 1, m = 0, and 'S100c' is l = 10, m = 0; selecting l = 1 by name prefix also removed l = 10.)"""
    return np.array([l for l in range(1,L+1) for mm in range(0,l+1) for nm in ("c","s") if not (mm==0 and nm=="s") for _ in (0,1)])
def vsh(ra,dec,L):
    """Vector spherical harmonics to degree L, as design columns for (d_ra*, d_dec): spheroidal S and toroidal T
    (T1* = frame rotation). Each column has unit rms over the SPHERE (fixed grid), so coefficients are in mas and the
    same field can be evaluated at any other set of stars. Returns Xa, Xd, names."""
    if L not in _VSH_NORM:
        n=20000; i=np.arange(n)+0.5; gd=np.degrees(np.arcsin(1-2*i/n)); ga=(i*137.50776405)%360      # Fibonacci sphere
        A,D,_=_vsh_raw(ga,gd,L); _VSH_NORM[L]=np.sqrt(np.mean(A**2+D**2,0))
    Xa,Xd,names=_vsh_raw(ra,dec,L); return Xa/_VSH_NORM[L],Xd/_VSH_NORM[L],names

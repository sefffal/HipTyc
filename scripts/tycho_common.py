"""Pieces of the Tycho-2 error model shared by 34_tycho_calibration.py and 30_build_catalogue.py."""
import numpy as np, pandas as pd
RUWE_EDGES=[1.2,1.4,2.0,4.0,10.0]       # marker classes of the Tycho-2 branch: RUWE < 1.2, 1.2-1.4, 1.4-2, 2-4, 4-10, > 10, then "no RUWE"
VT_KNOTS=np.array([6.0,7.0,8.0,9.0,10.0,10.5,11.0,11.5,12.0,13.0])
def ruwe_class(ruwe):
    r=np.asarray(ruwe,float); c=np.digitize(r,RUWE_EDGES); c[~np.isfinite(r)]=len(RUWE_EDGES)+1; return c,len(RUWE_EDGES)+2
def neighbour_factor(ids,nbfile="data/tycho_neighbours.parquet",tabfile="data/tycho_neighbour_inflation.csv"):
    """Multiplicative bright-neighbour inflation (15_neighbour_inflation.py): 1 for isolated entries."""
    nb=pd.read_parquet(nbfile)[["id","nb_sep","nb_dm"]].drop_duplicates("id"); tab=pd.read_csv(tabfile)
    x=pd.DataFrame(dict(id=np.asarray(ids))).merge(nb,on="id",how="left"); f=np.ones(len(x))
    cl=np.select([x.nb_dm<-1.5,x.nb_dm<-0.5,x.nb_dm<0.5],["nb brighter by >1.5","brighter 0.5-1.5","similar"],"nb fainter")
    for _,rw in tab.iterrows():
        lo,hi=[float(v) for v in rw["sep [arcsec]"].split("-")]; k=((x.nb_sep>=lo)&(x.nb_sep<hi)&(cl==rw["neighbour"])).values; f[k]=max(1.0,rw["inflation vs isolated"])
    return f
def hats(x,knots):
    x=np.clip(np.asarray(x,float),knots[0],knots[-1]); H=np.zeros((len(x),len(knots)))
    j=np.clip(np.searchsorted(knots,x,side="right")-1,0,len(knots)-2); w=(x-knots[j])/(knots[j+1]-knots[j])
    H[np.arange(len(x)),j]=1-w; H[np.arange(len(x)),j+1]=w; return H
EPS=np.radians(23.4392911)
def sin_ecl_lat(ra,dec):
    a,d=np.radians(ra),np.radians(dec); return np.sin(d)*np.cos(EPS)-np.cos(d)*np.sin(EPS)*np.sin(a)
def log_scale(par,form,vt,col,blend,sb):
    """log of the multiplicative scale g of the (rotated) Tycho-2 covariance.
    form 'bins': one value per V_T bin (edges VT_KNOTS[1:-1]); 'smooth': piecewise-linear in V_T at VT_KNOTS + colour
    slope (B_T - V_T - 0.8) + blend term (position flag D or P) + ecliptic term (sin^2 b - 1/3)."""
    vt=np.nan_to_num(np.asarray(vt,float),nan=11.0)
    if form=="bins":
        b=np.digitize(vt,VT_KNOTS[1:-1]); return np.array([par[f"g{i}"] for i in range(len(VT_KNOTS)-1)])[b]
    H=hats(vt,VT_KNOTS); v=H@np.array([par[f"g{i}"] for i in range(len(VT_KNOTS))])
    return v+par.get("colour",0.0)*np.clip(np.nan_to_num(col,nan=0.8)-0.8,-0.6,1.4)+par.get("blend",0.0)*blend+par.get("ecl",0.0)*(sb**2-1/3)
def scale_names(form,extras=("colour","blend","ecl")):
    return [f"g{i}" for i in range(len(VT_KNOTS)-1 if form=="bins" else len(VT_KNOTS))]+(list(extras) if form=="smooth" else [])
# ---- v0.2 (decision of the PI, 2026-12-01 18:45 UTC): soft saturation of large published errors and a faint BP-RP colour term (TGCA)
VK5=np.array([6.0,8.0,10.0,11.5,13.0])      # V_T knots of the saturation level m (log)
GK5=np.array([9.0,10.0,11.0,12.0,13.0])     # G knots of the colour coefficient c(G) on (BP-RP - 0.9)
SATCOL_NAMES=[f"m{i}" for i in range(5)]+["lp"]+[f"cG{i}" for i in range(5)]
SATCOL_START=dict(**{f"m{i}":float(np.log(v)) for i,v in enumerate([60.0,58.0,34.0,132.0,198.0])},lp=50.0,**{f"cG{i}":0.0 for i in range(5)})
def tycho_cov(par,kind,vt,col,blend,sb,nb,G,bprp,e_ra,e_de,rho,additive=True):
    """Calibrated Tycho-2 covariance of the observed position (no Gaia, frame or leak-geometry terms): (caa, cad, cdd) [mas^2].
    x_c = g n sigma_rot,c (sigma_rot: the published ellipse rotated by 90 deg), saturated as x [1 + (x/m(V_T))^p]^(-1/p) when the
    parameters m0..m4, lp (p = 1 + lp) are present; log g gets c(G)(BP-RP - 0.9) when cG0..cG4 are present; + a^2 on the diagonal;
    correlation -rho_published on the saturated x."""
    vt=np.nan_to_num(np.asarray(vt,float),nan=11.0); lg=log_scale(par,kind,vt,col,blend,sb)
    if "cG0" in par:
        Gg=np.nan_to_num(np.asarray(G,float),nan=11.0); bp=np.clip(np.nan_to_num(np.asarray(bprp,float),nan=0.9),-0.5,4.0)
        lg=lg+hats(Gg,GK5)@np.array([par[f"cG{i}"] for i in range(5)])*(bp-0.9)
    f=np.exp(lg)*nb; xa=f*np.asarray(e_de,float); xd=f*np.asarray(e_ra,float)
    if "m0" in par:
        m=np.exp(hats(vt,VK5)@np.array([par[f"m{i}"] for i in range(5)])); p=1.0+par["lp"]
        xa=xa*np.exp(-np.logaddexp(0.0,p*np.log(xa/m))/p); xd=xd*np.exp(-np.logaddexp(0.0,p*np.log(xd/m))/p)
    a2=par.get("a",0.0)**2 if additive else 0.0
    return xa**2+a2,-np.asarray(rho,float)*xa*xd,xd**2+a2

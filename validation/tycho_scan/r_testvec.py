# step F of the scan design: test vectors for a port of scripts/tycho_scan.py
import sys, os, json; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd, pyarrow.parquet as pq, tycho_scan as ts
OUT="catalogues/tycho2_scan_design/v1"; R=0.2
orb=ts.load_orbits(f"{OUT}/orbits.parquet"); g=pq.read_table(f"{OUT}/hip_transits.parquet").to_pandas()
T=pd.read_parquet("static/tycho2_full.parquet",columns=["id","hip","ra_deg","de_deg","ep_ra1990","ep_de1990"])
cat=pq.read_table("catalogues/dr4/v0.3.1/tycho2.parquet",columns=["tyc","hip","plx_gaia","recommended_for_hip"]).to_pandas()
to=cat[cat.hip.isna()&(cat.plx_gaia>100)].tyc.values[:1]
def path(t,ra,de,earth):
    """test path: proper motion (100, -50) mas/yr from J1991.25, parallax 50 mas, circular orbit P = 5 yr radii (3, 2) mas"""
    P=ts.parallax_vectors(ra,de,earth); x=np.stack([100*(t-1991.25),-50*(t-1991.25)],-1)+50*P
    return x+np.stack([3*np.cos(2*np.pi*(t-1991)/5),2*np.sin(2*np.pi*(t-1991)/5)],-1)
vec=[]
for key in [("hip",104214),("hip",91772),("hip",63721),("tyc",to[0])]:
    if key[0]=="hip":
        tyc=cat[(cat.hip==key[1])&cat.recommended_for_hip].tyc.values[0]; a=g[g.hip==key[1]]
        t=a.epoch.values; c,s,w=a.cpsi.values,a.spsi.values,a.n_transits.values.astype(float); earth=a[["earth_x","earth_y","earth_z"]].values; src="hipparcos_scan_records"
    else:
        tyc=key[1]
    row=T[T.id==tyc].iloc[0]; ra,de=row.ra_deg,row.de_deg
    if key[0]=="tyc":
        p=ts.passes(ra,de,orb); t,c,s,w,earth=p["epoch"],p["cpsi"],p["spsi"],p["w"],p["earth"]; src="scan_law"
    W,N=ts.weights(c,s,w,R); tt=t+ts.HIP_EPOCH; E,b=ts.design_summary(tt,W,ts.parallax_vectors(ra,de,earth))
    y=path(tt,ra,de,earth); pred=ts.predict(W,y); tp=np.array([row.ep_ra1990,row.ep_de1990])+1990
    vec.append(dict(id=str(key[1]),tyc=tyc,source=src,ra_deg=ra,dec_deg=de,r=R,epoch_ra=tp[0],epoch_dec=tp[1],
        transits=dict(epoch_from_J1991_25=t.tolist(),cpsi=c.tolist(),spsi=s.tolist(),w=w.tolist(),earth_au=earth.tolist()),
        W_first3=W[:3].tolist(),N=N.tolist(),E=E.tolist(),b=b.tolist(),test_path_doc=path.__doc__,prediction_mas=pred.tolist()))
    print(key,tyc,src,len(t),"E diag",np.round(np.diag(E),3),"t_pub",tp,"b",np.round(b,3),"pred",np.round(pred,3))
json.dump(vec,open(f"{OUT}/test_vectors.json","w"),indent=0)

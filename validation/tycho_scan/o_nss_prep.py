import numpy as np, pandas as pd, pyarrow.dataset as ds, pyarrow.parquet as pq, pyarrow.compute as pc
d=ds.dataset(__import__("os").environ["DR4_NSS_TWO_BODY_ORBIT"],format="parquet")
cols=["source_id","solution_type","period","period_error","t_periastron","eccentricity","a_thiele_innes","b_thiele_innes","f_thiele_innes","g_thiele_innes","a_thiele_innes_error","ra","dec","parallax","parallax_error","pmra","pmdec","significance","flux_factor_cms_vim"]
t=d.to_table(columns=cols,filter=(pc.field("period")>1500)&(pc.field("period")<6000)&pc.field("a_thiele_innes").is_valid()).to_pandas()
print(len(t)); print(t.solution_type.value_counts())
T=pq.read_table("../../catalogues/dr4/v0.3.1/tycho2.parquet",columns=["tyc","hip","source_id","d_ra"]).to_pandas()
T=T[T.source_id.notna()&np.isfinite(T.d_ra)]
m=t.merge(T,on="source_id"); print("with a Tycho-2 datum:",len(m),"Hipparcos",m.hip.notna().sum())
a0=np.sqrt(0.5*(m.a_thiele_innes**2+m.b_thiele_innes**2+m.f_thiele_innes**2+m.g_thiele_innes**2)); print("photocentre scale (mas) percentiles",np.percentile(a0,[10,50,90,99]))
m.to_parquet("nss_tycho.parquet")

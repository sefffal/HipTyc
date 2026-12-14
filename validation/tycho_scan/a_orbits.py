"""Build the per-orbit scan-circle table from the Hipparcos scan records (poles z = s x u per record, from p0)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../scripts"))
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
import tycho_scan as ts
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
W = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(W, "../..")
R = pd.read_parquet(os.path.join(REPO, "static/iad2_abscissae.parquet"), columns=["hip", "iorb", "epoch", "cpsi", "spsi", "parf"])
h = pd.read_csv(os.path.join(REPO, "static/hip2.csv"), usecols=["hip", "ra", "dec"]); R = R.merge(h, on="hip")
s = ts.unitvec(R.ra.values, R.dec.values); ea, ed = ts.local_axes(R.ra.values, R.dec.values)
u = R.cpsi.values[:, None] * ea + R.spsi.values[:, None] * ed; z = np.cross(s, u); z /= np.linalg.norm(z, axis=1)[:, None]
rows = []
order = np.argsort(R.iorb.values, kind="stable"); io = R.iorb.values[order]; cut = np.flatnonzero(np.diff(io)) + 1
for ix in np.split(order, cut):
    Z = z[ix]; S = s[ix]; m = Z.mean(0); m /= np.linalg.norm(m)
    P = Z - np.outer(Z @ m, m); _, _, Vt = np.linalg.svd(P, full_matrices=False); e1 = Vt[0]
    lam = P @ e1; se = np.abs(S @ e1)
    good = se < 0.3            # records whose own across-scan offset does not move lam (the per-record pole error lies along s)
    lg = lam[good] if good.sum() > 20 else lam
    lo, hi = np.quantile(lg, [0.002, 0.998])
    # orient e1 with time? no timing inside an orbit: keep the sign of the SVD
    perp = P @ np.cross(m, e1)
    rows.append(dict(iorb=int(R.iorb.values[ix[0]]), epoch=float(R.epoch.values[ix[0]]), n_records=len(ix), n_stars=int(len(np.unique(R.hip.values[ix]))),
                     mx=m[0], my=m[1], mz=m[2], ex=e1[0], ey=e1[1], ez=e1[2], lam_lo=lo, lam_hi=hi, perp_rms_deg=float(np.degrees(np.std(perp)))))
O = pd.DataFrame(rows)
E = get_body_barycentric("earth", Time(ts.JD_HIP + 365.25 * O.epoch.values, format="jd", scale="tcb"))
O["earth_x"], O["earth_y"], O["earth_z"] = E.x.to_value("au"), E.y.to_value("au"), E.z.to_value("au")
# check the parallax convention on the records: parf = u . P
k = np.random.default_rng(1).choice(len(R), 200000, replace=False); om = O.set_index("iorb").reindex(R.iorb.values[k])
Pv = np.stack([ts.parallax_vectors(R.ra.values[k][i:i+1], R.dec.values[k][i:i+1], om[["earth_x", "earth_y", "earth_z"]].values[i:i+1])[0] for i in range(2000)])
pf = R.cpsi.values[k][:2000] * Pv[:, 0] + R.spsi.values[k][:2000] * Pv[:, 1]
print("parallax-factor check (2000 records): rms(parf - u.P) =", np.sqrt(np.mean((pf - R.parf.values[k][:2000]) ** 2)), " rms parf", np.sqrt(np.mean(R.parf.values[k][:2000] ** 2)))
O.to_parquet(os.path.join(W, "orbits_raw.parquet")); print(O.describe().T[["mean", "min", "max"]].to_string())

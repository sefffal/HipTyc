"""Tycho-2 scan design (2026-12-02): the transit geometry of every Tycho-2 observed position, so that a fit can forward-model
the datum as a linear functional of the star's path (scripts/tycho_scan.py is the estimator; SPEC.md in the output folder).
usage: 46_tycho_scan_design.py [OUTDIR]      (default catalogues/tycho2_scan_design/v1; Gaia-release independent except
                                             the optional nearby-star pass table, which selects on the DR4 v0.3.1 plx_gaia)
Steps (no calibration fit is touched):
  A  per-orbit scan-circle table from the Hipparcos scan records of all 117,950 stars (pole z = s x u of every record)
  B  per-orbit transit rate: field transits per radian of pole motion, from the records of a 25% sample of Hipparcos stars
  C  per-orbit transit rows of every Hipparcos star with scan records (own geometry)
  D  design summary for every Tycho-2 entry (epoch matrix, leak, shape, the constant of what Tycho-2 removed), 6 processes
  E  per-orbit pass table of the Tycho-only entries with plx_gaia > 5 mas (generator output, for checking a port)
  F  test vectors (HIP 104214, 91772, 63721 and one Tycho-only star)
Adopted constants (validated in runs/tycho_scan, see SPEC.md): field half width H = 0.45 deg, across-scan information
ratio R = 0.20, equal weight per field transit (full mission)."""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
import tycho_scan as ts
from multiprocessing import Pool
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ST = os.path.join(REPO, "static")
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(REPO, "catalogues", "tycho2_scan_design", "v1")
H_DEG, R = 0.45, 0.20
os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(*a, flush=True)

# ---------------- A: orbit table
Rr = pd.read_parquet(os.path.join(ST, "iad2_abscissae.parquet"), columns=["hip", "iorb", "epoch", "cpsi", "spsi"])
h2 = pd.read_csv(os.path.join(ST, "hip2.csv"), usecols=["hip", "ra", "dec"]); Rr = Rr.merge(h2, on="hip")
s = ts.unitvec(Rr.ra.values, Rr.dec.values); ea, ed = ts.local_axes(Rr.ra.values, Rr.dec.values)
u = Rr.cpsi.values[:, None] * ea + Rr.spsi.values[:, None] * ed; z = np.cross(s, u); z /= np.linalg.norm(z, axis=1)[:, None]
rows = []; order = np.argsort(Rr.iorb.values, kind="stable"); cut = np.flatnonzero(np.diff(Rr.iorb.values[order])) + 1
for ix in np.split(order, cut):
    Z = z[ix]; S_ = s[ix]; m = Z.mean(0); m /= np.linalg.norm(m)
    P = Z - np.outer(Z @ m, m); e1 = np.linalg.svd(P, full_matrices=False)[2][0]
    lam = P @ e1; good = np.abs(S_ @ e1) < 0.3      # a record's pole error lies along its star direction: these do not move lam
    lo, hi = np.quantile(lam[good] if good.sum() > 20 else lam, [0.002, 0.998])
    rows.append(dict(iorb=int(Rr.iorb.values[ix[0]]), epoch=float(Rr.epoch.values[ix[0]]), n_records=len(ix), mx=m[0], my=m[1], mz=m[2], ex=e1[0], ey=e1[1], ez=e1[2], lam_lo=lo, lam_hi=hi))
O = pd.DataFrame(rows)
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
E_ = get_body_barycentric("earth", Time(ts.JD_HIP + 365.25 * O.epoch.values, format="jd", scale="tcb"))
O["earth_x"], O["earth_y"], O["earth_z"] = E_.x.to_value("au"), E_.y.to_value("au"), E_.z.to_value("au")
log("A: orbits", len(O))
# ---------------- B: rate
orb = {c: O[c].values for c in O.columns}; orb["rate"] = np.ones(len(O)); orb["h_deg"] = H_DEG
hh = h2[h2.hip.isin(Rr.hip.unique())]; hs = hh.hip.values[np.random.default_rng(7).random(len(hh)) < 0.25]; Hs = hh.set_index("hip").loc[hs]
opos = pd.Series(np.arange(len(O)), index=O.iorb.values); ovsum = np.zeros(len(O)); nsum = np.zeros(len(O))
cnt = Rr[Rr.hip.isin(hs)].groupby(["hip", "iorb"]).size()
for hp, (ra, de) in Hs[["ra", "dec"]].iterrows():
    p = ts.passes(ra, de, orb); np.add.at(ovsum, opos[p["iorb"]].values, p["w"])
    a = cnt.loc[hp]; np.add.at(nsum, opos[a.index].values, a.values)
O["rate"] = nsum / np.maximum(ovsum, 1e-9)
tab = pa.Table.from_pandas(O, preserve_index=False).replace_schema_metadata({"h_deg": str(H_DEG), "r": str(R), "epoch_unit": "Julian years from J1991.25 (TT), one per orbit (Hipparcos scan records)"})
pq.write_table(tab, os.path.join(OUT, "orbits.parquet")); log("B: rate median", np.median(O.rate))
orb = ts.load_orbits(os.path.join(OUT, "orbits.parquet"))

# ---------------- C: own scan records per orbit
g = Rr.groupby(["hip", "iorb"], sort=True).agg(epoch=("epoch", "first"), cpsi=("cpsi", "mean"), spsi=("spsi", "mean"), n_transits=("cpsi", "size")).reset_index()
nrm = np.hypot(g.cpsi, g.spsi); g["cpsi"] /= nrm; g["spsi"] /= nrm
Wc = np.zeros((len(g), 4), np.float64); starts = np.r_[0, np.flatnonzero(np.diff(g.hip.values)) + 1, len(g)]
for a0, a1 in zip(starts[:-1], starts[1:]):
    W, _ = ts.weights(g.cpsi.values[a0:a1], g.spsi.values[a0:a1], g.n_transits.values[a0:a1].astype(float), R); Wc[a0:a1] = W.reshape(-1, 4)
for k, n in enumerate(("w_aa", "w_ad", "w_da", "w_dd")): g[n] = Wc[:, k]
g = g.merge(O[["iorb", "earth_x", "earth_y", "earth_z"]], on="iorb", how="left")
pq.write_table(pa.Table.from_pandas(g, preserve_index=False).replace_schema_metadata({"r": str(R)}), os.path.join(OUT, "hip_transits.parquet")); log("C: hip_transits", len(g))
HG = {hp: (a0, a1) for hp, a0, a1 in zip(g.hip.values[starts[:-1]], starts[:-1], starts[1:])}

# ---------------- D: design summary for every Tycho-2 entry
T = pd.read_parquet(os.path.join(ST, "tycho2_full.parquet"), columns=["id", "hip", "ra_deg", "de_deg", "ep_ra1990", "ep_de1990", "pm_ra", "pm_de"])
h1 = pd.read_csv(os.path.join(ST, "hip1.csv"), usecols=["hip", "plx", "pmra", "pmde"]).set_index("hip")
hipn = pd.to_numeric(T.hip, errors="coerce").values
G_ = {c: g[c].values for c in ("epoch", "cpsi", "spsi", "n_transits", "earth_x", "earth_y", "earth_z")}
def one(i):
    ra, de = T.ra_deg.values[i], T.de_deg.values[i]; hp = hipn[i]
    if np.isfinite(hp) and int(hp) in HG:
        a0, a1 = HG[int(hp)]; t = G_["epoch"][a0:a1]; c, s_, w = G_["cpsi"][a0:a1], G_["spsi"][a0:a1], G_["n_transits"][a0:a1].astype(float)
        earth = np.stack([G_["earth_x"][a0:a1], G_["earth_y"][a0:a1], G_["earth_z"][a0:a1]], -1); src = 1
    else:
        p = ts.passes(ra, de, orb); t, c, s_, w, earth = p["epoch"], p["cpsi"], p["spsi"], p["w"], p["earth"]; src = 2
    if len(t) < 2: return [src, len(t)] + [np.nan] * 14
    W, N = ts.weights(c, s_, w, R); P = ts.parallax_vectors(ra, de, earth); tt = t + ts.HIP_EPOCH
    E = np.einsum("kij,k->ij", W, tt); b = np.einsum("kij,kj->i", W, P)
    Sd = np.einsum("kii,k->i", W, (tt - np.diag(E)[0]) ** 2), np.einsum("kii,k->i", W, (tt - np.diag(E)[1]) ** 2)
    C = np.linalg.inv(N); C /= np.trace(C)
    return [src, len(t), w.sum(), E[0, 0], E[0, 1], E[1, 0], E[1, 1], b[0], b[1], np.sqrt(max(Sd[0][0], 0)), np.sqrt(max(Sd[1][1], 0)), C[0, 0], C[0, 1], C[1, 1], 0.0, 0.0]
if __name__ == "__main__":
    with Pool(6) as pool: res = np.array(pool.map(one, range(len(T)), chunksize=2000), dtype=float)
    D = pd.DataFrame(dict(tyc=T.id.values, hip=pd.array(np.where(np.isfinite(hipn), hipn, np.nan), dtype="Float64").astype("Int64")))
    D["design_source"] = np.where(res[:, 0] == 1, "hipparcos_scan_records", "scan_law")
    for k, n in enumerate(["n_orbits", "n_transits", "E_aa", "E_ad", "E_da", "E_dd", "b_ra", "b_dec", "epoch_rms_ra", "epoch_rms_dec", "shape_aa", "shape_ad", "shape_dd"], start=1): D[n] = res[:, k]
    D["n_orbits"] = D.n_orbits.astype(int)
    D["epoch_ra"] = T.ep_ra1990.values + 1990; D["epoch_dec"] = T.ep_de1990.values + 1990
    ish = D.design_source.eq("hipparcos_scan_records").values | np.isfinite(hipn)
    hp_ = np.where(np.isfinite(hipn), hipn, -1).astype(int)
    D["plx_removed"] = np.where(np.isfinite(hipn), h1.plx.reindex(hp_).values, 0.0)
    D["pm_ap_ra"] = np.where(np.isfinite(hipn), h1.pmra.reindex(hp_).values, T.pm_ra.values); D["pm_ap_dec"] = np.where(np.isfinite(hipn), h1.pmde.reindex(hp_).values, T.pm_de.values)
    D["pm_ap_source"] = np.where(np.isfinite(hipn), "hipparcos_1997", np.where(np.isfinite(T.pm_ra.values), "tycho2", "none"))
    pa_, pd_ = np.nan_to_num(D.pm_ap_ra.values), np.nan_to_num(D.pm_ap_dec.values); pl = np.nan_to_num(D.plx_removed.values)
    D["const_ra"] = -pl * D.b_ra + (D.epoch_ra - D.E_aa) * pa_ - D.E_ad * pd_
    D["const_dec"] = -pl * D.b_dec - D.E_da * pa_ + (D.epoch_dec - D.E_dd) * pd_
    pq.write_table(pa.Table.from_pandas(D, preserve_index=False).replace_schema_metadata({"r": str(R), "h_deg": str(H_DEG)}), os.path.join(OUT, "tycho2_design.parquet"))
    log("D: tycho2_design", len(D), D.design_source.value_counts().to_dict())
    # ---------------- E: pass table of nearby Tycho-only entries
    cat = pq.read_table(os.path.join(REPO, "catalogues/dr4/v0.3.1/tycho2.parquet"), columns=["tyc", "hip", "plx_gaia"]).to_pandas()
    near = cat[cat.hip.isna() & (cat.plx_gaia > 5)].tyc.values; Ti = T.set_index("id").loc[near]
    parts = []
    for tyc, ra, de in zip(near, Ti.ra_deg.values, Ti.de_deg.values):
        p = ts.passes(ra, de, orb); parts.append(pd.DataFrame(dict(tyc=tyc, iorb=p["iorb"], epoch=p["epoch"], cpsi=p["cpsi"], spsi=p["spsi"], w=p["w"])))
    pq.write_table(pa.Table.from_pandas(pd.concat(parts, ignore_index=True), preserve_index=False), os.path.join(OUT, "tycho_only_passes_plx5.parquet")); log("E: nearby passes", len(near), "stars")

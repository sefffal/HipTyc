"""v0.3 (2026-12-02): rigid spin of the catalogue's Hipparcos proper-motion anomaly dpm_h_hg = pm_h - pm_hg (review item F).
usage: 43_pm_spin_check.py CATALOGUE_DIR [CATALOGUE_DIR ...]
Least-squares rotation omega (mas/yr) of (dpm_h_hg_ra, dpm_h_hg_dec) over the stars with a Gaia counterpart, weighted by the
inverse calibrated proper-motion-anomaly variance, with |chi2| clipping at the 99th percentile (companions); also the
spin of frame_dra/(T - t_star) for reference. No work-dir state is read."""
import sys, json, numpy as np, pandas as pd
def rot_rows(ra, dec):
    a, d = np.radians(ra), np.radians(dec); sa, ca, sd, cd = np.sin(a), np.cos(a), np.sin(d), np.cos(d)
    Ma = np.stack([-sd * ca, -sd * sa, cd], 1); Md = np.stack([sa, -ca, np.zeros_like(a)], 1); return Ma, Md
def spin(ra, dec, ua, ud, w):
    Ma, Md = rot_rows(ra, dec); A = np.concatenate([Ma, Md]); y = np.concatenate([ua, ud]); W = np.concatenate([w, w])
    N = A.T @ (A * W[:, None]); om = np.linalg.solve(N, A.T @ (y * W)); return om, np.sqrt(np.diag(np.linalg.inv(N)))
for c in sys.argv[1:]:
    h = pd.read_parquet(f"{c}/hipparcos.parquet"); m = json.load(open(f"{c}/model.json")); T = m["ref_epoch"] - 1991.25
    g = h[h.source_id.notna() & h.dpm_h_hg_ra.notna() & h.dpm_h_hg_dec.notna()].copy()
    ra = g.ra_hip.values; dec = g.dec_hip.values; ua, ud = g.dpm_h_hg_ra.values, g.dpm_h_hg_dec.values
    w = 2.0 / (g.hip_cov_pmra_pmra.values + g.hip_cov_pmdec_pmdec.values)      # Hipparcos pm variance (dominates the anomaly)
    r2 = ua ** 2 + ud ** 2; keep = np.isfinite(w) & (r2 < np.nanpercentile(r2, 99))
    om, se = spin(ra[keep], dec[keep], ua[keep], ud[keep], w[keep])
    Tp = T - g.t_star.clip(-1.5, 1.5).values
    of, _ = spin(ra[keep], dec[keep], (g.frame_dra.values / Tp)[keep], (g.frame_ddec.values / Tp)[keep], w[keep])
    print(f"{c}: N {keep.sum()}  spin of dpm_h_hg = ({om[0]:+.4f},{om[1]:+.4f},{om[2]:+.4f}) +- ({se[0]:.4f},{se[1]:.4f},{se[2]:.4f}) mas/yr;"
          f"  frame eps/T' = ({of[0]:+.4f},{of[1]:+.4f},{of[2]:+.4f})")

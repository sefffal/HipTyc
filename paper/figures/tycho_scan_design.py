"""Figure tycho_scan_design.pdf for catalogue.tex (Tycho-2 scan design).
Left: E_diag - published epoch (design mean epoch minus epoch_ra/epoch_dec) for all Tycho-2 entries.
Right: fitted amplitude of the predicted orbital offset (1 = fully recovered) by period, instant vs design, on the
Gaia DR4 NSS orbit test (runs/tycho_scan/nss_test.parquet, written by runs/tycho_scan/p_nss_test2.py).
Reads only on-disk products. usage: python3 paper/figures/tycho_scan_design.py   (from the repository root)"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(R, "paper", "figures")
COL = {"dr3": "#d95f02", "dr4": "#1b6ca8", "hip": "#2a9d55"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight", "figure.dpi": 150})

D = pd.read_parquet(os.path.join(R, "catalogues", "tycho2_scan_design", "v1", "tycho2_design.parquet"),
                    columns=["E_aa", "E_dd", "epoch_ra", "epoch_dec"])
off = 1991.25 if np.nanmedian(D.E_aa) < 100 else 0.0      # E in years from J1991.25, published epochs in Julian years
da = (D.E_aa + off - D.epoch_ra).values; dd = (D.E_dd + off - D.epoch_dec).values
print("median E - t_pub:", np.nanmedian(da), np.nanmedian(dd))

m = pd.read_parquet(os.path.join(R, "runs", "tycho_scan", "nss_test.parquet"))
y = m[["y_ra", "y_de"]].values; s2 = m[["s_ra", "s_de"]].values ** 2; lk = m[["lkc_ra", "lkc_de"]].values
pred = {"instant": m[["inst_ra", "inst_de"]].values, "design": m[["des_ra", "des_de"]].values}
clean = np.all(np.abs(y - lk) / np.sqrt(s2) < 6, 1) & np.all(np.isfinite(y), 1)
def kfit(x, sel):                     # weighted LS amplitude of the prediction (as in p_nss_test2.py)
    x = x[sel].ravel(); yy = y[sel].ravel(); w = 1 / s2[sel].ravel()
    return np.sum(w * x * yy) / np.sum(w * x * x), 1 / np.sqrt(np.sum(w * x * x))
bins = [(4, 6), (6, 8), (8, 11), (11, 17)]; xc = np.array([5, 7, 9.5, 14]); xe = np.array([1, 1, 1.5, 3])
K = {k: np.array([kfit(v, clean & (m.P >= lo) & (m.P < hi)) for lo, hi in bins]) for k, v in pred.items()}
for k in K: print(k, np.round(K[k], 2).tolist())

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
h = np.linspace(-0.9, 0.3, 61)
ax[0].hist(da[np.isfinite(da)], h, histtype="step", color=COL["dr4"], label=r"$\alpha^*$")
ax[0].hist(dd[np.isfinite(dd)], h, histtype="step", color=COL["dr3"], label=r"$\delta$")
ax[0].axvline(0, c="k", lw=0.6)
ax[0].set_xlabel("design mean epoch $-$ published epoch [yr]"); ax[0].set_ylabel("Tycho-2 entries"); ax[0].legend(fontsize=7)
for k, mk, c, dx in (("instant", "o", COL["dr3"], -0.15), ("design", "s", COL["dr4"], 0.15)):
    ax[1].errorbar(xc + dx, K[k][:, 0], yerr=K[k][:, 1], xerr=xe, fmt=mk, c=c, ms=4, lw=0.8, capsize=0,
                   label="orbit at published epoch" if k == "instant" else "orbit through the scan design")
ax[1].axhline(1, c="k", lw=0.6); ax[1].set_ylim(0, 1.15)
ax[1].set_xlabel("period of the DR4 NSS orbit [yr]"); ax[1].set_ylabel("recovered amplitude"); ax[1].legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "tycho_scan_design.pdf")); plt.close()
print("done")

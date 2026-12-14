"""Numbers and figures for the DR4 catalogue manuscript (paper/catalogue.tex).

Reads the catalogues (catalogues/{dr3,dr4}/<CAL_VERSION>), the per-release work folders they were built from
(CAL_WORKDIR_DR3, CAL_WORKDIR_DR4; default runs/{dr3,dr4}), the DR3-vs-DR4 comparison (comparison/dr3_vs_dr4) and HGCA vEDR3
(HGCA_FITS). Writes
paper/tables/*.csv, paper/numbers.json and paper/figures/*.pdf. Nothing upstream is modified.
usage: python3 paper/analysis.py   (from the repository root)"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.table import Table

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "paper"); TAB = os.path.join(OUT, "tables"); FIG = os.path.join(OUT, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
VER = os.environ.get("CAL_VERSION", "v0.4")
CAT = {r: os.path.join(R, "catalogues", r, VER) for r in ("dr3", "dr4")}
RUN = {r: os.path.join(os.environ.get(f"CAL_WORKDIR_{r.upper()}", os.path.join(R, "runs", r)), "data") for r in ("dr3", "dr4")}
REF = {"dr3": 2016.0, "dr4": 2017.5}
COL = {"dr3": "#d95f02", "dr4": "#1b6ca8", "hip": "#2a9d55"}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight", "figure.dpi": 150})
mad = lambda x: 1.4826 * np.nanmedian(np.abs(np.asarray(x) - np.nanmedian(x)))
N = {}

def load_hip(r):
    h = pd.read_parquet(os.path.join(CAT[r], "hipparcos.parquet"))
    a = pd.read_parquet(os.path.join(RUN[r], "hip_dr3_residuals.parquet"),
                        columns=["hip", "phot_g_mean_mag", "bp_rp", "parallax", "ruwe"]).drop_duplicates("hip")
    # RV constancy for the quiet-star sample: DR4 gaia_source has no rv_chisq_pvalue, so both editions use DR3's (a property
    # of the star, used only to select the comparison sample, never by the calibration)
    mk = pd.read_parquet(os.path.join(RUN["dr3"], "accel_markers.parquet"), columns=["hip", "rv_chisq_pvalue"]).drop_duplicates("hip")
    h = h.merge(a, on="hip", how="left").merge(mk, on="hip", how="left")
    h["nss"] = h.nss_origin.astype("boolean").fillna(False).astype(bool)
    return h, json.load(open(os.path.join(CAT[r], "model.json")))

H, M = {}, {}
for r in ("dr3", "dr4"):
    H[r], M[r] = load_hip(r)

# ---------------------------------------------------------------- counts
for r in ("dr3", "dr4"):
    h = H[r]; c = h[h.in_calibration]
    N[r] = dict(counterpart=int(h.source_id.notna().sum()), calibration=int(len(c)),
                calibration_nss=int(c.nss.sum()), multi_candidate=int((h.n_candidates > 1).sum()),
                early_epoch_use={k: int(v) for k, v in h.early_epoch_use.value_counts().items()},
                rv_used=int(h.rv_used.notna().sum()),
                persp_gt=[int((np.hypot(h.persp_dra, h.persp_ddec) > t).sum()) for t in (0.1, 1, 20)],
                mean_pcore=float(c.p_core.mean()))

# ---------------------------------------------------------------- core-weighted width by G
gb = [-5, 5, 6, 7, 8, 9, 10, 11, 20]; glab = ["<5", "5-6", "6-7", "7-8", "8-9", "9-10", "10-11", ">11"]
rows = []
for r in ("dr3", "dr4"):
    c = H[r][H[r].in_calibration]
    for lab, (lo, hi) in zip(glab, zip(gb[:-1], gb[1:])):
        q = c[(c.phot_g_mean_mag >= lo) & (c.phot_g_mean_mag < hi)]
        rows.append((r, lab, len(q), np.sqrt(np.sum(q.p_core * q.chi2_pos) / (2 * q.p_core.sum()))))
W = pd.DataFrame(rows, columns=["release", "G", "N", "width"]); W.to_csv(f"{TAB}/width_by_G.csv", index=False)

# ---------------------------------------------------------------- Gaia factor per magnitude
def kmag(m):
    s = m["scale_parameters"]; return [s["kG"] * f for f in (1, s["kGb1"], s["kGb2"], s["kGb3"], s["kGb4"], s["kGb5"])]
K = pd.DataFrame({"G": ["<6", "6-7", "7-8", "8-9", "9-10", ">10"], "dr3": kmag(M["dr3"]), "dr4": kmag(M["dr4"])})
K.to_csv(f"{TAB}/gaia_k_mag.csv", index=False)

# ---------------------------------------------------------------- NSS origin x RUWE (DR4)
c = H["dr4"][H["dr4"].in_calibration].copy()
# whitened 2-D chi2 with the per-magnitude factor only (kGn removed): tot_c - (gaia_k^2 - gaia_k_mag^2) gaia_c
dk = (c.gaia_k ** 2 - c.gaia_k_mag ** 2)
ra_ = c.d_ra + c.persp_dra - c.frame_dra; de_ = c.d_dec + c.persp_ddec - c.frame_ddec
def chi2(caa, cad, cdd):
    caa = caa + (c.rv_sigma_used * c.rv_sens_ra) ** 2; cdd = cdd + (c.rv_sigma_used * c.rv_sens_dec) ** 2
    cad = cad + c.rv_sigma_used ** 2 * c.rv_sens_ra * c.rv_sens_dec
    det = caa * cdd - cad ** 2; return (cdd * ra_ ** 2 - 2 * cad * ra_ * de_ + caa * de_ ** 2) / det
c["chi2_nokgn"] = chi2(c.tot_c_aa - dk * c.gaia_c_aa, c.tot_c_ad - dk * c.gaia_c_ad, c.tot_c_dd - dk * c.gaia_c_dd)
c["chi2_full"] = chi2(c.tot_c_aa, c.tot_c_ad, c.tot_c_dd)
rb = [0, 1.1, 1.2, 1.4, 2, 3, 4, 8, 1e9]; rlab = ["<1.1", "1.1-1.2", "1.2-1.4", "1.4-2", "2-3", "3-4", "4-8", ">8"]
rows = []
for nss in (False, True):
    for lab, (lo, hi) in zip(rlab, zip(rb[:-1], rb[1:])):
        q = c[(c.nss == nss) & (c.ruwe >= lo) & (c.ruwe < hi)]
        if len(q) < 30: continue
        w = q.p_core
        rows.append((nss, lab, len(q), float(w.sum()), np.sqrt(np.sum(w * q.chi2_full) / (2 * w.sum())),
                     np.sqrt(np.sum(w * q.chi2_nokgn) / (2 * w.sum())), float(q.p_core.mean())))
NR = pd.DataFrame(rows, columns=["nss", "ruwe", "N", "core_weight", "width_with_kGn", "width_without_kGn", "mean_pcore"])
NR.to_csv(f"{TAB}/nss_ruwe.csv", index=False)
N["dr4"]["mean_pcore_nss"] = float(c[c.nss].p_core.mean()); N["dr4"]["mean_pcore_single"] = float(c[~c.nss].p_core.mean())
N["dr4"]["check_chi2_full_vs_catalogue"] = float(np.nanmedian(np.abs(c.chi2_full - c.chi2_pos)))

# ---------------------------------------------------------------- HGCA vEDR3
hg = Table.read(os.environ["HGCA_FITS"]).to_pandas().rename(columns=dict(hip_id="hip"))
hg["h_a"] = hg.pmra_hg - hg.pmra_gaia; hg["h_d"] = hg.pmdec_hg - hg.pmdec_gaia
ca = hg.pmra_hg_error ** 2 + hg.pmra_gaia_error ** 2; cd = hg.pmdec_hg_error ** 2 + hg.pmdec_gaia_error ** 2
cx = hg.pmra_pmdec_hg * hg.pmra_hg_error * hg.pmdec_hg_error + hg.pmra_pmdec_gaia * hg.pmra_gaia_error * hg.pmdec_gaia_error
hg["chi2_h"] = (cd * hg.h_a ** 2 - 2 * cx * hg.h_a * hg.h_d + ca * hg.h_d ** 2) / (ca * cd - cx ** 2)
hg["hz_a"] = hg.h_a / np.sqrt(ca); hg["hz_d"] = hg.h_d / np.sqrt(cd); hg["h_tot"] = np.sqrt(0.5 * (ca + cd))
hg = hg[["hip", "chi2_h", "hz_a", "hz_d", "h_tot"]]
hb = [0, 5, 6, 7, 8, 9, 10, 14]; hlab = ["<5", "5-6", "6-7", "7-8", "8-9", "9-10", "10-14"]
rows, qrows = [], []
for r in ("dr3", "dr4"):
    d = H[r][H[r].source_id.notna()].merge(hg, on="hip"); T = REF[r] - 1991.25 - d.t_star
    rv2a = (d.rv_sigma_used * d.rv_sens_ra) ** 2; rv2d = (d.rv_sigma_used * d.rv_sens_dec) ** 2
    d["o_tot"] = np.sqrt(0.5 * (d.tot_c_aa + rv2a + d.tot_c_dd + rv2d)) / T
    d["oz_a"] = (d.d_ra + d.persp_dra - d.frame_dra) / np.sqrt(d.tot_c_aa + rv2a)
    d["oz_d"] = (d.d_dec + d.persp_ddec - d.frame_ddec) / np.sqrt(d.tot_c_dd + rv2d)
    N[r]["hgca_common"] = int(len(d)); N[r]["rank_chi2_vs_hgca"] = float(d[["chi2_pos", "chi2_h"]].corr(method="spearman").iloc[0, 1])
    for lab, (lo, hi) in zip(hlab, zip(hb[:-1], hb[1:])):
        q = d[(d.phot_g_mean_mag >= lo) & (d.phot_g_mean_mag < hi)]
        rows.append((r, lab, len(q), 1e3 * np.median(q.o_tot), 1e3 * np.median(q.h_tot), np.median(q.o_tot / q.h_tot),
                     100 * np.mean(q.chi2_pos > 11.83), 100 * np.mean(q.chi2_h > 11.83)))
    q0 = d[d.in_calibration & (d.marker_z < 1) & (d.rv_chisq_pvalue > 1e-3) & (d.parallax < 2.5)]
    for lab, (lo, hi) in list(zip(hlab, zip(hb[:-1], hb[1:]))) + [("all", (0, 14))]:
        q = q0[(q0.phot_g_mean_mag >= lo) & (q0.phot_g_mean_mag < hi)]
        if len(q) < 150: continue
        qrows.append((r, lab, len(q), mad(np.r_[q.oz_a, q.oz_d]), mad(np.r_[q.hz_a, q.hz_d]),
                      np.median(q.chi2_pos) / 1.386, np.median(q.chi2_h) / 1.386,
                      100 * np.mean(q.chi2_pos > 11.83), 100 * np.mean(q.chi2_h > 11.83)))
HG = pd.DataFrame(rows, columns=["release", "G", "N", "ours_uasyr", "hgca_uasyr", "ratio", "pct3_ours", "pct3_hgca"])
HQ = pd.DataFrame(qrows, columns=["release", "G", "N", "width_ours", "width_hgca", "medchi2_ours", "medchi2_hgca", "pct3_ours", "pct3_hgca"])
HG.to_csv(f"{TAB}/hgca_precision.csv", index=False); HQ.to_csv(f"{TAB}/hgca_quiet.csv", index=False)

# ---------------------------------------------------------------- Tycho-2 by V_T
vb = [0, 8, 9, 10, 10.5, 11, 11.5, 12, 14]; vlab = ["<8", "8-9", "9-10", "10-10.5", "10.5-11", "11-11.5", "11.5-12", ">12"]
rows = []
for r in ("dr3", "dr4"):
    t = pd.read_parquet(os.path.join(CAT[r], "tycho2.parquet"),
                        columns=["tyc", "hip", "source_id", "e_ra", "e_dec", "sigma_ra", "sigma_dec", "d_ra", "d_dec", "persp_dra", "persp_ddec",
                                 "frame_dra", "frame_ddec", "plx_leak_ra", "plx_leak_dec", "epoch_ra", "epoch_dec", "p_core"])
    a = pd.read_parquet(os.path.join(RUN[r], "tycho_all_residuals.parquet"), columns=["id", "vt_mag", "parallax"]).drop_duplicates("id").rename(columns=dict(id="tyc"))
    cal = pd.read_parquet(os.path.join(RUN[r], "tycho_calibrated.parquet"), columns=["id", "chi2_pos"])
    t = t.merge(a, on="tyc", how="left")
    t = t[t.source_id.notna() & t.hip.isna() & t.d_ra.notna()]
    plx = t.parallax.fillna(0)
    ra_ = t.d_ra + t.persp_dra - t.frame_dra - plx * t.plx_leak_ra; de_ = t.d_dec + t.persp_ddec - t.frame_ddec - plx * t.plx_leak_dec
    T = REF[r] - 0.5 * (t.epoch_ra + t.epoch_dec)
    for lab, (lo, hi) in zip(vlab, zip(vb[:-1], vb[1:])):
        k = ((t.vt_mag >= lo) & (t.vt_mag < hi)).values
        rows.append((r, lab, int(k.sum()), np.median(0.5 * (t.e_ra[k] + t.e_dec[k])), np.median(0.5 * (t.sigma_ra[k] + t.sigma_dec[k])),
                     mad(np.r_[ra_[k], de_[k]]), np.median(0.5 * (t.sigma_ra[k] + t.sigma_dec[k]) / T[k])))
    N[r]["tycho_counterpart"] = int(len(t))
TY = pd.DataFrame(rows, columns=["release", "VT", "N", "e_published", "sigma_calibrated", "scatter", "sigma_pm"])
TY.to_csv(f"{TAB}/tycho_by_vt.csv", index=False)

# ---------------------------------------------------------------- named stars
named = {87937: "Barnard's star", 29295: "GJ 229", 108870: r"$\varepsilon$ Ind A", 1475: "GJ 15 A", 79248: "14 Her",
         24205: "HD 33632 A", 27321: r"$\beta$ Pic", 99770: "HIP 99770", 8102: r"$\tau$ Cet", 21547: "51 Eri", 16537: r"$\varepsilon$ Eri"}
rows = []
for hip, nm in named.items():
    rr = [hip, nm]
    for r in ("dr3", "dr4"):
        s = H[r].set_index("hip").loc[hip]; rr += [float(s.chi2_pos), float(s.p_core), float(s.chi2_dpm_g_hg)]
    rows.append(rr)
NM = pd.DataFrame(rows, columns=["hip", "name", "chi2_dr3", "pcore_dr3", "chi2dpm_dr3", "chi2_dr4", "pcore_dr4", "chi2dpm_dr4"])
NM.to_csv(f"{TAB}/named.csv", index=False)

# ---------------------------------------------------------------- raw frame rotation per Hp bin (core stars)
def rot_rows(ra, dec):
    a, d = np.radians(ra), np.radians(dec); sa, ca, sd, cd = np.sin(a), np.cos(a), np.sin(d), np.cos(d)
    return np.stack([-sd * ca, -sd * sa, cd], 1), np.stack([sa, -ca, np.zeros_like(a)], 1)
def rigid(q, ua, ud):
    Ma, Md = rot_rows(q.ra_hip.values, q.dec_hip.values); A = np.concatenate([Ma, Md]); y = np.concatenate([ua, ud])
    w = np.concatenate([1 / q.tot_c_aa.values, 1 / q.tot_c_dd.values]); Nm = A.T @ (A * w[:, None])
    return np.linalg.solve(Nm, A.T @ (y * w)), np.sqrt(np.diag(np.linalg.inv(Nm)))
rows = []
for r in ("dr3", "dr4"):
    q = H[r][H[r].in_calibration & (H[r].p_core > 0.5)]
    for lab, lo, hi in (("all", -5, 20), ("<6", -5, 6), ("6-8", 6, 8), ("8-10", 8, 10), (">10", 10, 20)):
        s = q[(q.hp_mag >= lo) & (q.hp_mag < hi)]
        e_raw, se = rigid(s, (s.d_ra + s.persp_dra).values, (s.d_dec + s.persp_ddec).values)
        e_aft, _ = rigid(s, (s.d_ra + s.persp_dra - s.frame_dra).values, (s.d_dec + s.persp_ddec - s.frame_ddec).values)
        rows.append((r, lab, len(s), *e_raw, *se, *e_aft))
FR = pd.DataFrame(rows, columns=["release", "Hp", "N", "ex", "ey", "ez", "sx", "sy", "sz", "ex_after", "ey_after", "ez_after"])
FR.to_csv(f"{TAB}/frame_rigid.csv", index=False)

json.dump(N, open(f"{OUT}/numbers.json", "w"), indent=1, default=float)

# ================================================================ figures
cmp_dir = os.environ.get("CAL_COMPARISON_DIR", os.path.join(R, "comparison", "dr3_vs_dr4"))
P = pd.read_csv(f"{cmp_dir}/precision.csv"); D = pd.read_csv(f"{cmp_dir}/gaia_only_difference.csv")
hpmid = lambda df: 0.5 * (df.hp_lo.clip(lower=4) + df.hp_hi.clip(upper=11.5))

# Fig: precision by release + Gaia-only test
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
x = hpmid(P)
ax[0].semilogy(x, P.sigma_tot_a, "o-", c=COL["dr3"], label="total, Gaia DR3")
ax[0].semilogy(x, P.sigma_tot_b, "s-", c=COL["dr4"], label="total, Gaia DR4")
ax[0].semilogy(x, P.sigma_hip, "^-", c=COL["hip"], label="Hipparcos part (both)")
ax[0].set_xlabel(r"$Hp$ [mag]"); ax[0].set_ylabel(r"median $1\sigma$ of the 1991 position difference [mas]"); ax[0].legend(fontsize=7)
ax[0].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[0].set_yticks([0.5, 1, 2, 3])
sec = ax[0].secondary_yaxis("right", functions=(lambda y: 1e3 * y / 26.0, lambda y: y * 26.0 / 1e3)); sec.set_ylabel(r"[$\mu$as yr$^{-1}$]"); sec.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); sec.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); sec.set_yticks([20, 40, 60, 100])
x = hpmid(D)
ax[1].plot(x, D.z_nested, "o-", c="k", label="nested: var(DR3) $-$ var(DR4)")
ax[1].plot(x, D.z_independent, "s--", c="0.5", label="independent: var(DR3) + var(DR4)")
ax[1].axhline(1, c="k", lw=0.6); ax[1].set_ylim(0.6, 1.2)
ax[1].set_xlabel(r"$Hp$ [mag]"); ax[1].set_ylabel("robust width of DR3 $-$ DR4 at 1991"); ax[1].legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.savefig(f"{FIG}/releases.pdf"); plt.close()

# Fig: Gaia factor + width by G
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
edges = [4, 6, 7, 8, 9, 10, 13]
for r in ("dr3", "dr4"):
    ax[0].stairs(K[r].values, edges, baseline=None, color=COL[r], lw=1.8, label=f"Gaia {r.upper()}, per-magnitude factor")
ax[0].axhline(M["dr4"]["scale_parameters"]["kG"] * 0 + 1.37, c="0.5", ls=":", lw=1); ax[0].text(4.2, 1.40, "HGCA (EDR3): 1.37", fontsize=7, color="0.4")
ax[0].set_xlabel(r"$G$ [mag]"); ax[0].set_ylabel(r"multiplier of the formal Gaia errors"); ax[0].set_ylim(1, 3.2); ax[0].legend(fontsize=7, loc="upper left")
gx = np.array([4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5])
for r, m in (("dr3", "o"), ("dr4", "s")):
    ax[1].plot(gx, W[W.release == r].width.values, m + "-", c=COL[r], label=f"Gaia {r.upper()}")
ax[1].axhline(1, c="k", lw=0.6); ax[1].set_ylim(0.9, 1.1)
ax[1].set_xlabel(r"$G$ [mag]"); ax[1].set_ylabel("core-weighted whitened width"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/gaia_factor.pdf"); plt.close()

# Fig: NSS origin x RUWE
fig, ax = plt.subplots(figsize=(3.6, 2.8))
for nss, cc, lab in ((False, COL["dr4"], "single-star solution"), (True, "#c0392b", "NSS origin (AGIS refill)")):
    q = NR[NR.nss == nss]; xx = np.arange(len(q))
    ax.plot(q.ruwe, q.width_with_kGn, "o-", c=cc, label=lab + (r", with $k_{G,\rm NSS}$" if nss else ""))
    if nss: ax.plot(q.ruwe, q.width_without_kGn, "o--", c=cc, mfc="none", label=lab + r", without")
ax.axhline(1, c="k", lw=0.6); ax.set_xlabel("RUWE of the single-star solution"); ax.set_ylabel("core-weighted whitened width")
ax.tick_params(axis="x", labelrotation=45, labelsize=7); ax.legend(fontsize=6.5)
plt.tight_layout(); plt.savefig(f"{FIG}/nss_ruwe.pdf"); plt.close()

# Fig: mixture core weights by marker class
labs = ["<1", "1-2", "2-3", "3-5", "5-10", "10-30", ">30", "none"]
w4 = np.array(M["dr4"]["mixture_weights_by_class"])[:, 0]; w3 = np.array(M["dr3"]["mixture_weights_by_class"])[:, 0]
fig, ax = plt.subplots(figsize=(3.6, 2.6)); xx = np.arange(8); bw = 0.27
ax.bar(xx - bw, w3, bw, color=COL["dr3"], label="DR3")
ax.bar(xx, w4[0::2], bw, color=COL["dr4"], label="DR4, single-star solution")
ax.bar(xx + bw, w4[1::2], bw, color="#c0392b", label="DR4, NSS origin")
ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=7); ax.set_xlabel("marker class (standardised RUWE of the release)")
ax.set_ylabel("prior weight of the core"); ax.legend(fontsize=6.5)
plt.tight_layout(); plt.savefig(f"{FIG}/marker.pdf"); plt.close()

# Fig: frame rotation by G and colour (relative to G 7-10), DR3 vs DR4
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for r, m in (("dr3", "o"), ("dr4", "s")):
    rv = pd.read_csv(os.path.join(CAT[r], "rotation_vectors.csv"))
    g = rv[rv.kind == "G"]; gm = [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 12]
    amp = g.omega_amplitude_uas_yr.values; err = np.sqrt(g.omega_x_err ** 2 + g.omega_y_err ** 2 + g.omega_z_err ** 2).values / np.sqrt(3)
    ax[0].errorbar(gm, amp, err, fmt=m + "-", c=COL[r], ms=4, capsize=2, label=f"Gaia {r.upper()}")
    b = rv[rv.kind != "G"]; bm = [0.0, 0.35, 0.65, 0.95, 1.3, 1.75, 2.4]
    amp = b.omega_amplitude_uas_yr.values; err = np.sqrt(b.omega_x_err ** 2 + b.omega_y_err ** 2 + b.omega_z_err ** 2).values / np.sqrt(3)
    ax[1].errorbar(bm, amp, err, fmt=m + "-", c=COL[r], ms=4, capsize=2, label=f"Gaia {r.upper()}")
ax[0].set_xlabel(r"$G$ [mag]"); ax[0].set_ylabel(r"$|\omega|$ relative to $G=7$–10 [$\mu$as yr$^{-1}$]"); ax[0].legend(fontsize=7)
ax[1].set_xlabel(r"$G_{\rm BP}-G_{\rm RP}$ ($6<G<10$)"); ax[1].set_ylabel(r"$|\omega|$ relative to $G=7$–10 [$\mu$as yr$^{-1}$]")
plt.tight_layout(); plt.savefig(f"{FIG}/rotation.pdf"); plt.close()

# Fig: sky maps of DR4 cell medians, raw and after the frame term (Hipparcos core stars)
import healpy as hp
q = H["dr4"][H["dr4"].in_calibration & (H["dr4"].p_core > 0.5)]
pix = hp.ang2pix(4, q.ra_hip.values, q.dec_hip.values, lonlat=True)
fig = plt.figure(figsize=(7.2, 4.0))
panels = [((q.d_ra + q.persp_dra).values, r"raw $\Delta\alpha^*$"), ((q.d_dec + q.persp_ddec).values, r"raw $\Delta\delta$"),
          ((q.d_ra + q.persp_dra - q.frame_dra).values, r"$\Delta\alpha^*$ after the frame term"),
          ((q.d_dec + q.persp_ddec - q.frame_ddec).values, r"$\Delta\delta$ after the frame term")]
for i, (v, t) in enumerate(panels):
    m = np.full(hp.nside2npix(4), hp.UNSEEN)
    s_ = pd.Series(v).groupby(pix).median(); m[s_.index.values] = s_.values
    hp.mollview(m, fig=fig.number, sub=(2, 2, i + 1), title=t, min=-1.5, max=1.5, cmap="RdBu_r", cbar=False, notext=True,
                margins=(0.01, 0.06, 0.01, 0.02))
cax = fig.add_axes([0.3, 0.05, 0.4, 0.025])
fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-1.5, 1.5), cmap="RdBu_r"), cax=cax, orientation="horizontal",
             label="median of Hipparcos $-$ Gaia DR4 per cell [mas]")
plt.savefig(f"{FIG}/frame_maps_dr4.pdf"); plt.close()

# Fig: HGCA comparison
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8)); hx = np.array([4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 11])
for r, m in (("dr3", "o"), ("dr4", "s")):
    q = HG[HG.release == r]; ax[0].semilogy(hx, q.ours_uasyr, m + "-", c=COL[r], label=f"this work, Gaia {r.upper()}")
ax[0].semilogy(hx, HG[HG.release == "dr3"].hgca_uasyr, "k^--", label="HGCA vEDR3")
ax[0].set_xlabel(r"$G$ [mag]"); ax[0].set_ylabel(r"median $1\sigma$ of $\mu_{HG}-\mu_G$ [$\mu$as yr$^{-1}$]"); ax[0].legend(fontsize=7)
for r, m in (("dr3", "o"), ("dr4", "s")):
    q = HQ[(HQ.release == r) & (HQ.G != "all")]; xq = [dict(zip(hlab, hx))[g] for g in q.G]
    ax[1].plot(xq, q.width_ours, m + "-", c=COL[r], label=f"this work, Gaia {r.upper()}")
q = HQ[(HQ.release == "dr3") & (HQ.G != "all")]; ax[1].plot([dict(zip(hlab, hx))[g] for g in q.G], q.width_hgca, "k^--", label="HGCA vEDR3")
ax[1].axhline(1, c="k", lw=0.6); ax[1].set_xlabel(r"$G$ [mag]"); ax[1].set_ylabel("robust width, quiet distant stars"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/hgca.pdf"); plt.close()

# Fig: Tycho-2 precision
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8)); vx = np.array([7.5, 8.5, 9.5, 10.25, 10.75, 11.25, 11.75, 12.5])
for r, m in (("dr3", "o"), ("dr4", "s")):
    q = TY[TY.release == r]
    ax[0].semilogy(vx, q.scatter, m + "-", c=COL[r], label=f"measured scatter vs {r.upper()}")
q = TY[TY.release == "dr4"]
ax[0].semilogy(vx, q.e_published, "k:", label="published error"); ax[0].semilogy(vx, q.sigma_calibrated, "k-", lw=0.8, label="calibrated error")
ax[0].set_xlabel(r"$V_T$ [mag]"); ax[0].set_ylabel("Tycho-2 position [mas]"); ax[0].legend(fontsize=7)
zw = M["dr4"]["tycho2"]["zwidth_by_VT"]; zw3 = M["dr3"]["tycho2"]["zwidth_by_VT"]
ax[1].plot(vx, list(zw3.values()), "o-", c=COL["dr3"], label="Gaia DR3"); ax[1].plot(vx, list(zw.values()), "s-", c=COL["dr4"], label="Gaia DR4")
ax[1].axhline(1, c="k", lw=0.6); ax[1].set_ylim(0.95, 1.05); ax[1].set_xlabel(r"$V_T$ [mag]"); ax[1].set_ylabel("core-weighted whitened width"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/tycho.pdf"); plt.close()
print("done")

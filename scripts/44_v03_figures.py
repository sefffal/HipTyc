"""v0.3 (2026-12-02): the figures a reader needs to judge what changed in model v0.3. Run from the repo root:
  python3 scripts/44_v03_figures.py OUTDIR
Reads only catalogues/, runs/gterm_results/ (held-out comparison, script 42), runs/review_dr4/calstars_agis.parquet (RUWE, G).
Writes OUTDIR/v03_a_gaia_factor.png, v03_b_model_comparison.md, v03_d_pm_spin.png, v03_e_nss_ruwe.png
(the after-model sky maps (c) come from runs/v03_frame_maps.py)."""
import sys, os, json, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
CAT = dict(dr4_v02="catalogues/dr4/v0.2-agis-refill", dr4_v03="catalogues/dr4/v0.3", dr3_v02="catalogues/dr3/v0.2", dr3_v03="catalogues/dr3/v0.3")
CAT = {k: v for k, v in CAT.items() if os.path.exists(f"{v}/model.json")}
EDGES = [4, 6, 7, 8, 9, 10, 13]
def kmag(m):
    p = m["scale_parameters"]; return np.array([p["kG"] * (1 if i == 0 else p.get(f"kGb{i}", 1.0)) for i in range(6)])
# ---- held-out results (2 folds summed / averaged)
R = {}
for f in glob.glob("runs/gterm_results/*.json"):
    j = json.load(open(f)); rel = os.path.basename(f)[:3]; R.setdefault((rel, j["form"]), {})[j["fold"]] = j
R = {k: v for k, v in R.items() if len(v) == 2}
def gain(rel, form): return sum(R[(rel, form)][k]["lnL_test"] for k in (0, 1)) - sum(R[(rel, "kG")][k]["lnL_test"] for k in (0, 1))
def widths(rel, form): a, b = R[(rel, form)][0]["zwidth_test_by_G"], R[(rel, form)][1]["zwidth_test_by_G"]; return list(a), np.array([(a[k] + b[k]) / 2 for k in a])
# ---- (a) Gaia factor vs G, and held-out widths before/after
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5)); x = np.array(EDGES)
for k, st in (("dr4_v03", dict(color="C0", lw=2, label="DR4 v0.3 (per-magnitude part, gaia_k_mag)")), ("dr3_v03", dict(color="C1", lw=2, label="DR3 v0.3"))):
    if k in CAT: ax[0].stairs(kmag(json.load(open(f"{CAT[k]}/model.json"))), x, **st)
for k, c, lab in (("dr4_v02", "C0", "DR4 v0.2 global kG"), ("dr3_v02", "C1", "DR3 v0.2 global kG")):
    if k in CAT: ax[0].axhline(json.load(open(f"{CAT[k]}/model.json"))["scale_parameters"]["kG"], c=c, ls="--", label=lab)
if "dr4_v03" in CAT: kn = json.load(open(f"{CAT['dr4_v03']}/model.json"))["scale_parameters"]["kGn"]; ax[0].text(4.2, 3.05, f"NSS-origin rows: x kGn = {kn:.2f} (DR4)", fontsize=9)
ax[0].set(xlabel="G", ylabel="multiplier of the formal Gaia covariance (sigma scale)", ylim=(1, 3.3), title="(a) Gaia-side factor"); ax[0].legend(fontsize=8)
for rel, c in (("dr4", "C0"), ("dr3", "C1")):
    if (rel, "kG") not in R: continue
    lab, w0 = widths(rel, "kG"); ax[1].plot(range(len(lab)), w0, "o--", c=c, label=f"{rel.upper()} global kG (v0.2 form)")
    best = "kGbins_kGn_split" if rel == "dr4" else "kGbins_kGn"
    if (rel, best) in R: _, w1 = widths(rel, best); ax[1].plot(range(len(lab)), w1, "o-", c=c, label=f"{rel.upper()} v0.3 form ({best})")
ax[1].axhline(1, c="k", lw=0.5); ax[1].set_xticks(range(len(lab))); ax[1].set_xticklabels(lab); ax[1].set(xlabel="G bin", ylabel="held-out core-weighted whitened width", title="calibration by magnitude (2-fold held-out)")
ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/v03_a_gaia_factor.png", dpi=110); plt.close(fig)
# ---- (b) model-comparison table
rows = ["kG", "kGbins", "kG_aH", "kG_aG", "kG_aGfix02", "aG", "kG_kGn", "kG_aG_kGn", "kGbins_aG", "kGbins_kGn", "kG_split", "kG_aG_split", "kGbins_split", "kG_kGn_split", "kGbins_kGn_split"]
desc = dict(kG="global kG (v0.2)", kGbins="per-magnitude kG", kG_aH="kG + additive position floor", kG_aG="kG + Gaia pm floor aG x dt", kG_aGfix02="kG + aG fixed 0.02 mas/yr (reviewer's 0.56 mas)",
            aG="pm floor alone, kG = 1", kG_kGn="kG x NSS-origin factor kGn", kG_aG_kGn="kG + aG, x kGn", kGbins_aG="per-magnitude kG + aG", kGbins_kGn="**per-magnitude kG x kGn (adopted)**",
            kG_split="kG, NSS split of marker classes", kG_aG_split="kG + aG, NSS split", kGbins_split="per-magnitude kG, NSS split", kG_kGn_split="kG x kGn, NSS split", kGbins_kGn_split="**per-magnitude kG x kGn, NSS split (adopted on DR4)**")
def cell(rel, f):
    if (rel, f) not in R: return "-", "-"
    p = R[(rel, f)]; kh = np.mean([p[k]["par"]["kH"] for k in (0, 1)]); sa = np.mean([p[k]["par"]["sA"] for k in (0, 1)])
    return f"{gain(rel, f):+.0f}", f"{kh:.3f} / {sa:.2f}"
L = ["# v0.3 Gaia-term comparison (2-fold held-out by HIP parity; script 42; runs/gterm_results)", "",
     "Gain = held-out lnL summed over both folds, minus that of the global kG. kH / sA = fold-averaged Hipparcos-side values.",
     "Gaia-independent reference (proper-motion check, step 32): kH 1.009, sA 2.54 mas on both releases (v0.2).", "",
     "| form | DR4 gain | DR4 kH / sA | DR3 gain | DR3 kH / sA |", "|---|---|---|---|---|"]
for f in rows:
    g4, h4 = cell("dr4", f); g3, h3 = cell("dr3", f)
    if g4 == "-" and g3 == "-": continue
    L.append(f"| {desc[f]} | {g4} | {h4} | {g3} | {h3} |")
L += ["", "Additive floors: with kG free, aG and the position floor go to 0. Fixing aG at the reviewer's 0.02 mas/yr costs 3,581,",
      "so the per-magnitude rise of kG is not an additive floor. NSS split: DR4 only (it lowers the held-out lnL on DR3)."]
open(f"{OUT}/v03_b_model_comparison.md", "w").write("\n".join(L) + "\n")
# ---- (d) pm spin before/after the step-32 fix
sys.path.insert(0, "scripts"); from importlib import import_module
def spin_of(c):
    h = pd.read_parquet(f"{c}/hipparcos.parquet", columns=["source_id", "ra_hip", "dec_hip", "dpm_h_hg_ra", "dpm_h_hg_dec", "hip_cov_pmra_pmra", "hip_cov_pmdec_pmdec"])
    g = h[h.source_id.notna() & h.dpm_h_hg_ra.notna()]; ua, ud = g.dpm_h_hg_ra.values, g.dpm_h_hg_dec.values; w = 2 / (g.hip_cov_pmra_pmra.values + g.hip_cov_pmdec_pmdec.values)
    r2 = ua ** 2 + ud ** 2; k = np.isfinite(w) & (r2 < np.nanpercentile(r2, 99)); a, d = np.radians(g.ra_hip.values[k]), np.radians(g.dec_hip.values[k])
    Ma = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], 1); Md = np.stack([np.sin(a), -np.cos(a), 0 * a], 1)
    A = np.vstack([Ma, Md]); y = np.r_[ua[k], ud[k]]; W = np.r_[w[k], w[k]]; N = A.T @ (A * W[:, None]); return np.linalg.solve(N, A.T @ (y * W)), np.sqrt(np.diag(np.linalg.inv(N)))
fig, ax = plt.subplots(figsize=(7, 4)); ks = list(CAT)
for i, k in enumerate(ks):
    om, se = spin_of(CAT[k]); ax.errorbar(np.arange(3) + (i - len(ks) / 2) * 0.15, om, se, fmt="o", label=k.replace("_", " ").replace("v0", "v0."), capsize=3)
ax.axhline(0, c="k", lw=0.5); ax.set_xticks(range(3)); ax.set_xticklabels(["omega_x", "omega_y", "omega_z"]); ax.set_ylabel("spin of dpm_h_hg [mas/yr]")
ax.set_title("(d) Hipparcos pm spin vs the long-baseline motion: v0.2 (before) and v0.3 (after the step-32 fix)", fontsize=9); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/v03_d_pm_spin.png", dpi=110); plt.close(fig)
# ---- (e) NSS-origin stars: whitened width vs RUWE with and without kGn (DR4 v0.3 catalogue)
h = pd.read_parquet(f"{CAT['dr4_v03']}/hipparcos.parquet", columns=["hip", "in_calibration", "nss_origin", "d_ra", "d_dec", "persp_dra", "persp_ddec", "frame_dra", "frame_ddec", "tot_c_aa", "tot_c_ad", "tot_c_dd", "gaia_c_aa", "gaia_c_ad", "gaia_c_dd", "gaia_k", "gaia_k_mag", "p_core"])
c = pd.read_parquet("runs/review_dr4/calstars_agis.parquet", columns=["hip", "ruwe_in", "ruwe"]); h = h[h.in_calibration.fillna(False).astype(bool)].merge(c, on="hip")
ra_ = (h.d_ra + h.persp_dra - h.frame_dra).values; rd_ = (h.d_dec + h.persp_ddec - h.frame_ddec).values; ru = h.ruwe_in.fillna(h.ruwe).values
def chi2(caa, cad, cdd): return (cdd * ra_ ** 2 - 2 * cad * ra_ * rd_ + caa * rd_ ** 2) / (caa * cdd - cad ** 2)
f = (h.gaia_k ** 2 - h.gaia_k_mag ** 2).values
x_with = chi2(h.tot_c_aa.values, h.tot_c_ad.values, h.tot_c_dd.values); x_wo = chi2(h.tot_c_aa.values - f * h.gaia_c_aa.values, h.tot_c_ad.values - f * h.gaia_c_ad.values, h.tot_c_dd.values - f * h.gaia_c_dd.values)
bins = np.array([0.8, 1.1, 1.2, 1.4, 2, 3, 4, 8, 100]); mid = np.arange(len(bins) - 1)
fig, ax = plt.subplots(figsize=(7.5, 4.5)); nss = h.nss_origin.fillna(False).astype(bool).values
for sel, lab, c_ in ((nss, "NSS-origin", "C3"), (~nss, "single-star origin", "C0")):
    for x, ls, l2 in ((x_with, "-", "with kGn (v0.3 catalogue)"), (x_wo, "--", "without kGn (gaia_k_mag only)")):
        if not sel.any(): continue
        pc = h.p_core.values; wv = [np.sqrt(np.sum((pc * x)[m]) / (2 * np.sum(pc[m]))) if m.sum() > 30 else np.nan for m in (sel & (ru >= a) & (ru < b) & np.isfinite(x) for a, b in zip(bins[:-1], bins[1:]))]
        ax.plot(mid, wv, ls, marker="o", c=c_, label=f"{lab}, {l2}")
ax.axhline(1, c="k", lw=0.5); ax.set_xticks(mid); ax.set_xticklabels([f"{a:g}-{b:g}" for a, b in zip(bins[:-1], bins[1:])], fontsize=8)
ax.set(xlabel="RUWE (single-star AGIS solution)", ylabel="core-weighted whitened width (2-D position, weights p_core)", title="(e) DR4 calibration stars: width of the unperturbed component vs RUWE"); ax.text(0.02, 0.95, "single-star rows: kGn does not apply (dashed = solid)", transform=ax.transAxes, fontsize=8, va="top")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/v03_e_nss_ruwe.png", dpi=110); plt.close(fig)
print("written", sorted(os.listdir(OUT)))

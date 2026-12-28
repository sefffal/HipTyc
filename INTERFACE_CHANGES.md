# Catalogue interface changes

Changes of columns, of their meaning, or of the fitted numbers between catalogue versions, for code that reads the
catalogue. Each catalogue's own `README.md` defines every column of that version.

## v0.5 (2026-12-28): proper motions ready to use; Tycho-2 perspective sign corrected

The proper motions, some radial velocities and the Tycho-2 perspective columns have new values. The calibration (`model.json`), the
cross-match, the position datum (`d_*`, `tot_c_*`, `hip_c_*`, `frame_*`) and the calibrated errors are those of v0.4, except where noted below.

**Correction: sign of the Tycho-2 perspective columns.** In `tycho2.parquet` of v0.4 (both editions) `persp_dra`, `persp_ddec`,
`rv_sens_ra` and `rv_sens_dec` had the wrong sign, so that following their documentation doubled the effect instead of
removing it. `chi2_pm`, `p_core` and `p_null_emp` of that file were computed with it. The error matters for the
nearest, fastest stars: it exceeds 1 sigma for 38 rows of the DR4 edition and 37 of the DR3 edition. Barnard's star had
`chi2_pm` = 1603 and has 1.3 now; Kapteyn's star 2983 and 5.8. If you keep using v0.4, change the sign of these four columns. `hipparcos.parquet` had
the right sign. The Tycho-2 calibration was fitted without this term and does not change.

**Changed: the proper motions include the perspective acceleration**, as those of the HGCA do, and are all given at the *Gaia*
epoch and in its coordinate basis, so that they can be subtracted from each other directly:

| column | v0.4 | v0.5 |
|---|---|---|
| `dpm_g_hg_*`, `dpm_h_hg_*`, `dpm_g_tg_*`, `pm_tg_*` | zero radial velocity | perspective acceleration for `rv_used` included |
| `pm_hg_*` | zero radial velocity, coordinate basis at J1991.25 + `t_star` | included, at the *Gaia* epoch |
| `pm_h_*` | at J1991.25 | included, at the *Gaia* epoch |
| `*_c_*` of these | without the radial-velocity uncertainty | with it |
| `chi2_dpm_g_hg` | perspective term applied, its uncertainty left out | both included (Recipe A of the write-up) |

The position datum for orbit models (`d_ra`, `d_dec`, `d_pmra`, `d_pmdec`, with `persp_*` and `rv_sens_*` to add) keeps its
definition: zero radial velocity, nothing applied.

**Added:** `persp_included_pm_hg_*`, `persp_included_pm_h_*` (Hipparcos) and `persp_included_pm_tg_*` (Tycho-2): the
perspective acceleration contained in the proper motion of that name [mas/yr]; subtract it to undo it. `rv_source`
(`gaia_dr4` or `gaia_dr3`, `literature`, `none`) and `rv_reference` in both files; `rv_used` and `rv_sigma_used` in `tycho2.parquet`.

**Removed** (so that code written for v0.4 stops instead of applying the correction twice): `persp_dpm_g_hg_*` (now included in
`dpm_g_hg_*`) and `pm_hg_gaiaepoch_*` (now `pm_hg_*`). **`tycho2.parquet` has no removed column to warn you**: code that added the
perspective term to `dpm_g_tg_*` or `pm_tg_*` itself must stop doing so.

**Changed: radial velocities for nearby stars that *Gaia* lacks.** Some of the nearest bright stars (tau Cet, eps Eri, del Pav,
bet Hyi) have no *Gaia* radial velocity. `scripts/literature_rv.csv` gives one for 247 Hipparcos stars, with references; it is used
for 175 stars in the DR4 edition and 173 in the DR3 edition, whose own release has none or one uncertain by more than 5 km/s. `rv_used`, `rv_sigma_used`,
`persp_*`, `chi2_*` and `p_core` of those stars change (and `gaia_c_*`, `tot_c_*` by less than 0.2%). The largest effects on `chi2_dpm_g_hg` in the DR4
edition: tau Cet 13.8 to 0.9, del Pav 21.4 to 0.5, bet Hyi 7.2 to 0.6. Stars with no radial velocity at all keep 0 +- 30 km/s, and that
uncertainty is now in the covariances.

Rows with chi2 > 11.8, v0.4 to v0.5:

| | DR4 | DR3 |
|---|---|---|
| `hipparcos.parquet`, `chi2_dpm_g_hg` | 32,125 to 32,120 | 32,759 to 32,756 |
| `tycho2.parquet`, `chi2_pm` | 85,910 to 85,896 | 87,682 to 87,672 |

## v0.4 (2026-12-07): initial public release

`catalogues/dr4/v0.4` and `catalogues/dr3/v0.4`, attached to the GitHub release `v0.4`, with the Tycho-2 scan design
`tycho2_scan_design_v1` (independent of the *Gaia* release). Described in `paper/catalogue.pdf`.

Columns that are most likely to change in later versions, as the model develops:

* `marker_z`, `marker_class`, `mixture_class`: the *Gaia*-internal acceleration marker is each release's own RUWE,
  standardised per magnitude bin. A marker built from the DR4 epoch astrometry may replace it.
* The cross-match (`source_id`, `candidates.parquet`): a counterpart is adopted only when the *Gaia* source has a proper
  motion, and only one per Hipparcos entry. A non-unique match for pairs resolved by *Gaia* but not by Hipparcos is planned.
* `gaia_k*`, `tot_c_*`, `chi2_*`, `p_core`: they follow every change of the fitted model.

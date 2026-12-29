# The HipTyc Catalogue: Hipparcos and Tycho-2 calibrated against Gaia DR4 (and DR3)

This repository presents a calibration of Hipparcos against the Gaia DR4 reference frame, in the spirit of the HGCA (vDR2 and vEDR3) by Tim Brandt (2018, 2021) and the catalogues by Pierre Kervella (2019, 2023).
As within those works, here we calibrate Hipparcos positions and proper motions against the Gaia DR4 reference frame, as well uncertainty inflations for Gaia solutions. 
Beyond those works, this catalogue is extended to Tycho-2 (Høg et al., 2000). Tycho-2 catalogues the positions of approximately 2.5 million stars using data from the Hipparcos satellite's star mapper (proper motions were derived through comparisons to ground based surveys and are not considered here). Since Gaia DR4 contains useful epoch astrometry on fainter sources, Tycho-2 positions and this derived long-term proper motion between Tycho-2 and DR4 may help constrain astrometric solutions around stars not included in the Hipparcos catalogue. 

We present near-identical versions of this catalogue calibrated against Gaia DR4, and against DR3 (for validation and comparison with Brandt 2021 & Kervella+ 2023), differing only in how we flag accelerators using within-Gaia data.

**AI Disclosure**

This project was substantially completed by Claude Fable 5.2 & Opus 5.5 under guidance from William Thompson and Dori Blakely. The results have been reviewed, but not the underlying code. The authors intend to provide a more thorough human-written exposition in time. As such, no journal publication is currently planned, though the catalogue has a DOI. 

* **Write-up:** [`paper/catalogue.pdf`](paper/catalogue.pdf): context, method, results, validation, and how to
  use the catalogue (Sect. "Using the catalogue": files, conventions, Recipe A with a *Gaia* catalogue solution, Recipe B
  with *Gaia* modelled at the epoch level).
* **Catalogues:** attached to the [GitHub releases](../../releases) of this repository (below), and archived on Zenodo:
  [doi:10.5281/zenodo.25732223](https://doi.org/10.5281/zenodo.25732223) (v0.5).
* **Status:** **v0.5** (2026 December): ready-to-use proper motions, radial velocities for nearby stars that *Gaia* lacks, and a sign
  error in the Tycho-2 perspective columns of v0.4 corrected. The catalogue has not been peer reviewed;
  column names and calibrated numbers may still change. Changes between versions are listed in
  [`INTERFACE_CHANGES.md`](INTERFACE_CHANGES.md). Comments and issues are very welcome.

## The catalogue files

Each release (`dr4`, `dr3`) has these attachments:

| file | content |
|---|---|
| `<release>_v0.5_hipparcos.parquet` | one row per Hipparcos entry (117,955): the three proper motions `pm_h_*` (Hipparcos), `pm_hg_*` (position difference over the baseline) and `pm_g_*` (*Gaia*) with calibrated covariances, and the position-space datum for orbit models |
| `<release>_v0.5_tycho2.parquet` | one row per Tycho-2 entry (2,539,913): observed position and epochs, calibrated errors, neglected-parallax term, frame term, comparison with *Gaia* |
| `<release>_v0.5_extras.tar.gz` | `README.md` (definition of every column), `model.json` (every fitted number, with covariances), `candidates.parquet` (all *Gaia* candidates of each Hipparcos entry), `rotation_vectors.csv`, `MANIFEST.json` (provenance and SHA-256 checksums) |

and, independent of the *Gaia* release, `tycho2_scan_design_v1.tar`: the scan design of every Tycho-2 entry, so that an
orbit can be forward-modelled through the Tycho-2 position (write-up, Sect. "The Tycho-2 scan-design files").

Units are mas, mas/yr and km/s. There are two sets of columns; use one or the other.

### The proper motions: ready to use

If you have used the HGCA, start here. `pm_h_*`, `pm_hg_*` and `pm_g_*` are three proper motions of the same star at the *Gaia*
epoch, in the *Gaia* frame. **Everything is already applied**: the frame terms, the change of coordinate basis and the
perspective acceleration. For a star without a companion they agree within their errors, and their differences are the
proper-motion anomalies:

```python
import pandas as pd
h = pd.read_parquet("dr4_v0.5_hipparcos.parquet").set_index("hip")
s = h.loc[27321]                                    # beta Pic
s.pm_g_ra - s.pm_hg_ra, s.pm_g_dec - s.pm_hg_dec    # = s.dpm_g_hg_ra, s.dpm_g_hg_dec [mas/yr]; covariance s.dpm_g_hg_c_aa, _ad, _dd
s.chi2_dpm_g_hg                                     # their chi^2, 2 degrees of freedom
```

| HGCA | HipTyc | |
|---|---|---|
| `pmra_hip`, `pmra_hg`, `pmra_gaia` (and `pmdec_*`) | `pm_h_ra`, `pm_hg_ra`, `pm_g_ra` (and `_dec`) | proper motions, corrections applied |
| `*_error`, `pmra_pmdec_*` | `pm_h_c_aa`, `_ad`, `_dd`, and the same for `pm_hg`, `pm_g` | calibrated covariances [mas²/yr²], not errors and correlations |
| `nonlinear_dpmra`, `nonlinear_dpmdec` | `persp_included_pm_hg_ra`, `_dec` | correction already in `pm_hg`. Ours is the part that depends on the radial velocity; subtract it to undo it |
| `radial_velocity`, `_error`, `_source` | `rv_used`, `rv_sigma_used`, `rv_source`, `rv_reference` | velocity the correction was computed for |
| `chisq` | `chi2_dpm_g_hg` | |

`rv_used` is the *Gaia* radial velocity. For some 175 nearby Hipparcos stars where the correction matters and that *Gaia* release has none, or only a poor
one, a value from a table of other velocities is used ([`scripts/literature_rv.csv`](scripts/literature_rv.csv)). Stars with no velocity at all get no
correction, and an uncertainty of 30 km/s in the covariances. A few very nearby white dwarfs are among them (for example HIP 57367), so
always use the covariances. For Tycho-2 stars, use `pm_tg_*` and `dpm_g_tg_*` of the Tycho-2 file in the same way.

Check `early_epoch_use` first: it says whether to use a star's Hipparcos row, its Tycho-2 row, or neither.

### The position-space datum: for orbit models with their own radial velocity

`d_ra`, `d_dec` are Hipparcos minus *Gaia* positions near 1991. **Nothing is applied to them**: subtract the frame term
`frame_d*`, and add the perspective term, either `persp_d*` (for `rv_used`) or `rv_sens_*` times your own radial velocity. Do not
add `persp_*` to the proper motions above. Read the write-up's "Files and conventions" before use. A minimal example of Recipe A:

```python
import numpy as np, pandas as pd
h = pd.read_parquet("dr4_v0.5_hipparcos.parquet")
h = h[h.early_epoch_use == "hipparcos"]
d = np.column_stack([h.d_ra - h.frame_dra + h.persp_dra, h.d_dec - h.frame_ddec + h.persp_ddec])   # mas, at t_star
g = np.column_stack([h.rv_sens_ra, h.rv_sens_dec]); s2 = h.rv_sigma_used.values[:, None, None] ** 2
C = np.stack([[h.tot_c_aa + h.frame_var_aa, h.tot_c_ad + h.frame_var_ad],
              [h.tot_c_ad + h.frame_var_ad, h.tot_c_dd + h.frame_var_dd]]).transpose(2, 0, 1) + s2 * g[:, :, None] * g[:, None, :]
chi2 = np.einsum("ni,nij,nj->n", d, np.linalg.inv(C), d)      # = chi2_dpm_g_hg; without frame_var_* it is chi2_pos
```

For an orbit model, the prediction of `d` and Recipe B (*Gaia* fitted at the epoch level, Hipparcos-only covariance) are
in the write-up.

## Reproducing the catalogue

Starting with Python 3.9:

```bash
pip install -r requirements.txt
CAL_ROUTE=flathub GAIA_RELEASE=dr3 ./run_all.sh                                   # DR3
CAL_ROUTE=bulk CAL_BULK_DIR=/path/to/bright_agis GAIA_RELEASE=dr4 ./run_all.sh    # DR4
```

`./run_all.sh --preflight` checks that a run can start. Each release writes a
work folder `runs/<release>/` (`CAL_WORKDIR` to change; step logs in `data/logs/`, time and memory per step in
`data/timing.log`) and its catalogue to `catalogues/<release>/v0.5/`. The DR4 run compares itself with the DR3 catalogue
if that exists (`comparison/dr3_vs_dr4/`).

**Required Inputs** (everything else is fetched from the ESA archive and CDS on the first run and cached in `static/`):

| input | provide via |
|---|---|
| Hipparcos 2007 intermediate data: the Java-tool residual records (`ResRec_JavaTool_2014/H*/H*.d`, [ESA](https://www.cosmos.esa.int/web/hipparcos/hipparcos-2)) | `HIP2_IAD_DIR=<dir>`; default `~/.julia/datadeps/Hipparcos_IAD/ResRec_JavaTool_2014`, where Octofitter.jl downloads the same files |
| *Gaia* DR3 bright sky (G < 13.5) | fetched from [FlatHUB](https://flathub.flatironinstitute.org) with `CAL_ROUTE=flathub` (~13 min) |
| *Gaia* DR4 bright sky, with the AGIS solution of NSS-origin sources | cut from the DR4 bulk `gaia_source` and `all_source_astrometry` files with [`tools/dr4_bright_sky/`](tools/dr4_bright_sky/README.md); `CAL_ROUTE=bulk CAL_BULK_DIR=<dir>` |
| optional: HGCA vEDR3 FITS file (Brandt 2021) | `HGCA_FITS=<file>`: the DR3 run then compares with the HGCA |
| optional: *Gaia* NSS tables | `CAL_NSS_DIR=<dir of parquet>` or `GAIA_TAP=<url>`: validation against orbit and acceleration solutions |

Everything release-specific is in `scripts/config.py`; a JSON file named by `CAL_CONFIG_OVERRIDE` can correct it
(the preflight prints a ready-made one when the data do not match the configuration).

**Layout**

| path | content |
|---|---|
| `run_all.sh` | the whole pipeline for one release; the order of the steps and the fit options are here |
| `scripts/` | the steps, numbered roughly in pipeline order; the model is in `calmodel.py`, fitted by `25_unified_fit.py`; `30_build_catalogue.py` writes the catalogue, `31_compare_releases.py` compares two releases |
| `tools/dr4_bright_sky/` | how the DR4 input table is cut from the bulk files |
| `paper/` | the write-up (LaTeX source, figures, `analysis.py` for its numbers) |
| `INTERFACE_CHANGES.md` | column and meaning changes between versions, for readers of the catalogue |

**Pipeline steps**

1. **Cross-match** (`00`–`02c`, `05`): Hipparcos and Tycho-2 entries are matched by position to the *Gaia* bright sky;
   a non-unique candidate table is kept.
2. **Hipparcos operator** (`03`, `04`): a per-star linear operator from the scan geometry of the intermediate data, with
   the corrupted Java-tool records repaired.
3. **Acceleration marker** (`24`): the release's own unit-weight error of the AGIS solution, standardised per
   magnitude; with the NSS origin of the *Gaia* astrometry it sets the class of each star's companion-mixture weights.
4. **Calibration** (`calmodel.py`, `25`): one likelihood for the position and parallax difference with its full 3×3
   covariance. Hipparcos error = catalogue covariance × k_H + a floor per abscissa propagated through the operator;
   *Gaia* error = propagated covariance × a factor per magnitude bin (and for NSS-origin rows); a parallax-scaled
   companion mixture with marker-dependent weights; frame rotation as a function of magnitude and colour plus vector
   spherical harmonics, all fitted together.
5. **Hipparcos proper motions** (`32`): calibrated with the same two Hipparcos parameters, as a test on data not used in
   the fit, and shipped.
6. **Tycho-2** (`06`, `10`, `13`–`15`, `27`, `33`, `34`, `46`): observed positions against *Gaia* with the published
   error ellipse rotated by 90° (tested without *Gaia*), the neglected parallax from each star's own Tycho-1 geometry,
   an error model with its own companion mixture, the blending response of close pairs, and the scan design.
7. **Catalogue, comparisons, figures** (`30`, `31`, `35`, `36`, then diagnostics and figures).

## Authors and licence

For copyright purposes, the authors are William Thompson (NRC HAA; UVic) and Dori Blakely (MPIA).
The code is under the MIT licence (`LICENSE`); the catalogue files are under
[CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/). If you use the catalogue, please cite [doi:10.5281/zenodo.25732223](https://doi.org/10.5281/zenodo.25732223) and state
the version (`CITATION.cff`).

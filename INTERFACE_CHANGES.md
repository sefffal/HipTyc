# Catalogue interface changes

Changes of columns, of their meaning, or of the fitted numbers between catalogue versions, for code that reads the
catalogue. Each catalogue's own `README.md` defines every column of that version.

## v0.4 (2026-12-07): initial public release

`catalogues/dr4/v0.4` and `catalogues/dr3/v0.4`, attached to the GitHub release `v0.4`, with the Tycho-2 scan design
`tycho2_scan_design_v1` (independent of the *Gaia* release). Described in `paper/catalogue.pdf`.

Columns that are most likely to change in later versions, as the model develops:

* `marker_z`, `marker_class`, `mixture_class`: the *Gaia*-internal acceleration marker is each release's own RUWE,
  standardised per magnitude bin. A marker built from the DR4 epoch astrometry may replace it.
* The cross-match (`source_id`, `candidates.parquet`): a counterpart is adopted only when the *Gaia* source has a proper
  motion, and only one per Hipparcos entry. A non-unique match for pairs resolved by *Gaia* but not by Hipparcos is planned.
* `gaia_k*`, `tot_c_*`, `chi2_*`, `p_core`: they follow every change of the fitted model.

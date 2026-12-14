# Validation of the Tycho-2 scan design

The scripts behind the numbers of `SPEC.md` (in the `tycho2_scan_design_v1` attachment) and of the write-up's section on
the scan design, kept as they were run, with their logs. They are research scripts, not part of `run_all.sh`. Run them
from this folder after `scripts/46_tycho_scan_design.py`: they expect the repository's `static/` two levels up, the DR4
work folder in `DR4_WORKDIR` (default `../../runs/dr4`), and, for the NSS orbit test (`o`, `p`), the DR4
`nss_two_body_orbit` parquet files in `DR4_NSS_TWO_BODY_ORBIT`. Letters follow `SPEC.md`: a orbits, b field width,
c/q generator against own records, d rate, e/f/g published epochs, h ellipse, i Tycho-1 blocks, j/m leak, k/n reduction
to the epoch, l r from Tycho-1, o/p NSS orbit test, r test vectors.

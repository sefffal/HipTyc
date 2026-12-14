# The DR4 bright sky (input of `CAL_ROUTE=bulk`)

The calibration reads one table of every Gaia DR4 source with G < 13.5 (11,125,277 rows). DR4 was not on FlatHUB when this
was written, and an ADQL query of that size does not finish within the ESA archive's job limits, so the table is cut from
the bulk files. You need the DR4 `GaiaSource` and `AllSourceAstrometry` Parquet trees (ESA bulk download or a mirror;
about 2 billion rows each) on a machine with many cores.

For about 1.6 million of these sources, DR4 `gaia_source` holds astrometry from a non-single-star (NSS) solution
(`astrometry_origin` = `nss_*`). The calibration uses the AGIS (single-star, 5- or 6-parameter) solution for every star,
which is what DR3's `gaia_source` held. These rows are refilled from `all_source_astrometry` and flagged; the pipeline
models them with their own Gaia error scale (`kGn`) and their own mixture classes.

```bash
python -P cut_bulk.py   <GaiaSource dir>          bright/  cols.txt 96    # 1. G < 13.5 rows, one file per region
python -P cut_asa.py    <AllSourceAstrometry dir> bright/  asa/     64    # 2. the ASA rows of those sources
python    refill_agis.py bright/ asa/ bright_agis/                       # 3. NSS-origin rows take their AGIS solution
```

`refill_agis.py` stops on the first failed check (every NSS-origin row has a 6-parameter ASA row at epoch 2017.5, the
row count is 11,125,277). Then run the calibration with

```bash
CAL_ROUTE=bulk CAL_BULK_DIR=$PWD/bright_agis GAIA_RELEASE=dr4 ./run_all.sh
```

On trillium (Alliance Canada), steps 1 and 2 took a few minutes on one 192-core node; step 3 runs anywhere (a few GB of memory).

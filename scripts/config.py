"""Release configuration. Switching Gaia data release is a change of GAIA_RELEASE (plus, if the names differ from the
guesses below, an override file with the corrected entries: `{"dr4": {"flathub": "...", "ref_epoch": ..., "colmap": {...}}}`).

Environment:
  GAIA_RELEASE         dr3 (default) | dr4 | dr2
  CAL_WORKDIR          working directory holding data/, figures/, paper/figures/ (default: <repo>/runs/<release>)
  CAL_STATIC           cache of release-independent inputs (default: <repo>/static); linked into <workdir>/data on import
  CAL_CONFIG_OVERRIDE  override file (default: <repo>/config_override.json, used if it exists). An entry "rehearsal": "<text>"
                       marks a run on stand-in data: it is written into the catalogue's MANIFEST and README, and the catalogue
                       then refuses to go to catalogues/<release>/ (CAL_CATALOGUE_DIR is required)
  CAL_CATALOGUE_DIR    where 30_build_catalogue.py writes (default: <repo>/catalogues/<release>/<version>)
  CAL_ROUTE            flathub | bulk | (unset: TAP).  With CAL_ROUTE=bulk, CAL_BULK_DIR=<dir of gaia_source files already
                       on disk> builds the same bright-sky table from them instead of from FlatHUB.
  GAIA_TAP             TAP endpoint. Only the TAP route and the optional NSS validation (17) use it.
  CAL_NSS_DIR          directory holding the NSS tables as parquet (nss_two_body_orbit*, nss_acceleration_astro*)
"""
import os, json, sys
REPO=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE=os.environ.get("GAIA_RELEASE","dr3").lower()
HIP_EPOCH=1991.25
_R={
 "dr2":dict(ref_epoch=2015.5,                                        # an EARLIER release, used to rehearse the comparison of two releases
    gaia_source="gaiadr2.gaia_source",
    hip_neighbourhood="gaiadr2.hipparcos2_neighbourhood",
    tycho_best_neighbour="gaiadr2.tycho2_best_neighbour", tycho_ext_id="original_ext_source_id",
    flathub="gaiadr2",
    nss_orbit=None, nss_accel=None, prev_release_neighbourhood=None, prev_id_col=None, this_id_col=None,
    bulk_url="http://cdn.gea.esac.esa.int/Gaia/gdr2/gaia_source/csv/", bulk_pattern=r"GaiaSource_(\d+)_(\d+)\.csv\.gz",
    colmap={"pseudocolour":"astrometric_pseudo_colour"},
    missing=["ruwe","ipd_frac_multi_peak","ipd_gof_harmonic_amplitude","nu_eff_used_in_astrometry","non_single_star","rv_chisq_pvalue",
             "astrometry_origin","tentative_parallax_bias"]),   # canonical columns this release lacks (returned as NaN)
 "dr3":dict(ref_epoch=2016.0,
    gaia_source="gaiadr3.gaia_source",
    # Cross-match tables are None: the Hipparcos and Tycho-2 counterparts are found by position in the bright-sky table
    # (CAL_ROUTE=flathub or bulk), so no TAP service is needed. Name the archive tables in an override file to use them
    # (gaiadr3.hipparcos2_neighbourhood, gaiadr3.tycho2tdsc_merge_best_neighbour).
    hip_neighbourhood=None, tycho_best_neighbour=None, tycho_ext_id="original_ext_source_id",
    nss_orbit="gaiadr3.nss_two_body_orbit", nss_accel="gaiadr3.nss_acceleration_astro",   # only read if GAIA_TAP or CAL_NSS_DIR is set
    prev_release_neighbourhood=None,                                 # table mapping the previous release's source_id to this one
    prev_id_col=None, this_id_col=None,
    flathub="gaiadr3",
    bulk_url="http://cdn.gea.esac.esa.int/Gaia/gdr3/gaia_source/",   # bulk gaia_source files, HEALPix level-8 ranges in the names
    bulk_pattern=r"GaiaSource_(\d+)-(\d+)\.csv\.gz",
    colmap={},                                                       # canonical column -> column name in this release
    missing=["astrometry_origin","tentative_parallax_bias"]),        # DR4-only columns
 "dr4":dict(ref_epoch=2017.5,                                        # checked on the data (every bright row) on 2026-12-02
    gaia_source="gaiadr4.gaia_source",
    # As for DR3, counterparts are found by position in the bright-sky table (CAL_ROUTE=bulk: FlatHUB had no DR4 when this
    # was written). The bulk files are expected to carry the AGIS refill of NSS-origin rows: see tools/dr4_bright_sky/.
    hip_neighbourhood=None, tycho_best_neighbour=None, tycho_ext_id="original_ext_source_id",
    prev_release_neighbourhood=None, prev_id_col="dr3_source_id", this_id_col="source_id",
    nss_orbit="gaiadr4.nss_two_body_orbit", nss_accel="gaiadr4.nss_acceleration_astro",   # only read if GAIA_TAP or CAL_NSS_DIR is set
    flathub="gaiadr4",                                              # catalogue name at FlatHUB, if it is ever served there
    bulk_url="http://cdn.gea.esac.esa.int/Gaia/gdr4/gaia_source/",
    bulk_pattern=r"GaiaSource_(\d+)-(\d+)\.csv\.gz",
    colmap={"astrometric_params_solved":"astrometric_params"},      # DR4 name; same codes as DR3 for AGIS (3/31/95)
    missing=["duplicated_source","non_single_star","rv_chisq_pvalue"]),   # not in DR4 gaia_source (duplicated_source is in all_source_astrometry; unused)
}
if RELEASE not in _R: raise SystemExit(f"GAIA_RELEASE={RELEASE!r} is not one of {sorted(_R)}")
C=dict(_R[RELEASE])
OVERRIDE=os.environ.get("CAL_CONFIG_OVERRIDE") or os.path.join(REPO,"config_override.json"); OVERRIDDEN={}
if os.environ.get("CAL_CONFIG_OVERRIDE") and not os.path.exists(OVERRIDE): raise SystemExit(f"CAL_CONFIG_OVERRIDE={OVERRIDE} does not exist")
if os.path.exists(OVERRIDE):
    OVERRIDDEN=json.load(open(OVERRIDE)).get(RELEASE,{}); _bad=sorted(set(OVERRIDDEN)-set(C)-{"missing","rehearsal"})
    if _bad: raise SystemExit(f"{OVERRIDE}: unknown key(s) {_bad} for release {RELEASE}; known keys: {sorted(set(C)|{'missing','rehearsal'})}")
    C.update(OVERRIDDEN)
else: OVERRIDE=None
REF_EPOCH=float(C["ref_epoch"]); T=REF_EPOCH-HIP_EPOCH          # baseline [yr] from the Hipparcos catalogue epoch
TAP_SYNC=os.environ.get("GAIA_TAP","https://gea.esac.esa.int/tap-server/tap/sync")
ROUTE=os.environ.get("CAL_ROUTE",""); BULK_DIR=os.environ.get("CAL_BULK_DIR")
if ROUTE not in ("","flathub","bulk"): raise SystemExit(f"CAL_ROUTE={ROUTE!r}: use flathub, bulk, or leave it unset (TAP)")
if BULK_DIR and ROUTE!="bulk": raise SystemExit("CAL_BULK_DIR is set but CAL_ROUTE is not 'bulk'")
LOCAL_ROUTE=ROUTE=="flathub" or (ROUTE=="bulk" and bool(BULK_DIR))      # Gaia rows come from a local bright-sky table: no TAP at all
def override_hint(key,value):
    """Text telling the user how to set one entry of the release configuration."""
    f=os.environ.get("CAL_CONFIG_OVERRIDE") or os.path.join(REPO,"config_override.json")
    return f'set it in {f} (or point CAL_CONFIG_OVERRIDE at a file):  {json.dumps({RELEASE:{key:value}})}'
def catalogue_dir(version="v0",release=None):
    """Directory of a catalogue. CAL_CATALOGUE_DIR redirects the catalogue of the CONFIGURED release (rehearsals)."""
    release=release or RELEASE
    if release==RELEASE and os.environ.get("CAL_CATALOGUE_DIR"): return os.path.abspath(os.path.join(_CWD0,os.environ["CAL_CATALOGUE_DIR"]))
    if release==RELEASE and C.get("rehearsal"):      # a rehearsal must never land where the real catalogue of the release goes
        raise SystemExit(f"ERROR: the configuration of {RELEASE} is marked as a rehearsal ({C['rehearsal']!r}): set CAL_CATALOGUE_DIR to a folder outside catalogues/")
    return os.path.join(REPO,"catalogues",release,version)
_CWD0=os.getcwd()
# canonical gaia_source columns used by the pipeline
GAIA_COLS=("source_id ref_epoch ra dec parallax pmra pmdec ra_error dec_error parallax_error pmra_error pmdec_error "
 "ra_dec_corr ra_parallax_corr ra_pmra_corr ra_pmdec_corr dec_parallax_corr dec_pmra_corr dec_pmdec_corr "
 "parallax_pmra_corr parallax_pmdec_corr pmra_pmdec_corr astrometric_params_solved ruwe astrometric_excess_noise "
 "astrometric_n_good_obs_al visibility_periods_used ipd_frac_multi_peak ipd_gof_harmonic_amplitude duplicated_source "
 "phot_g_mean_mag phot_bp_mean_mag phot_rp_mean_mag bp_rp nu_eff_used_in_astrometry pseudocolour "
 "radial_velocity radial_velocity_error rv_nb_transits non_single_star ecl_lat ecl_lon l b "
 "astrometric_chi2_al astrometric_matched_transits rv_chisq_pvalue astrometry_origin tentative_parallax_bias").split()
# astrometric_chi2_al, astrometric_n_good_obs_al: the acceleration marker (24). non_single_star (DR3) / astrometry_origin
# (DR4, a string): NSS origin of the astrometry (24). tentative_parallax_bias (DR4): reported, not applied (30).
STRING_COLS=("astrometry_origin",)
def select_cols(prefix="",cols=GAIA_COLS):
    """SELECT list with release-specific names aliased back to the canonical ones."""
    m=C["colmap"]; return ",".join(f"{prefix}{m[c]} as {c}" if c in m else f"{prefix}{c}" for c in cols if c not in C.get("missing",()))
WORK=os.environ.get("CAL_WORKDIR",os.path.join(REPO,"runs",RELEASE)); STATIC=os.environ.get("CAL_STATIC",os.path.join(REPO,"static"))
STATIC_FILES=["hip1.csv","hip2.csv","iad2_header.parquet","iad2_abscissae.parquet","hip2_operators.parquet","tycho2_full.parquet","tycho2_hip.csv","tycho1_main.parquet"]
CATALOGUE_VERSION="v0.5"        # default label of the catalogue a run writes (CAL_VERSION overrides)
CATALOGUE_DOI="10.5281/zenodo.25732223"      # DOI of that version, written into its README and MANIFEST (step 30)
for d in ("data","figures","paper/figures"): os.makedirs(os.path.join(WORK,d),exist_ok=True)
os.chdir(WORK)
for f in STATIC_FILES:   # release-independent inputs: link from the cache so they are never re-fetched
    s=os.path.join(STATIC,f); t=os.path.join("data",f)
    if os.path.islink(t) and not os.path.exists(t): os.remove(t)          # dead link (the repository was moved)
    if os.path.exists(s) and not os.path.lexists(t): os.symlink(os.path.relpath(s,"data"),t)   # relative: survives a move
def have(path):
    """True if a product already exists (used to skip release-independent steps)."""
    return os.path.exists(path) and not os.environ.get("CAL_FORCE")

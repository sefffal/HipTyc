"""Release-day preflight: checks, in well under a minute and without changing anything, every assumption the run makes
about the new release and about this machine.   usage:  [CAL_ROUTE=flathub] GAIA_RELEASE=dr4 python3 scripts/preflight.py
(or ./run_all.sh --preflight). Exit status 0 = ready; 1 = something must be fixed first (each problem is listed, with a
ready-to-paste override file when the fix belongs there).
  * the release configuration in effect (and the override file, if any)
  * CAL_ROUTE=flathub: the catalogue exists at FlatHUB, every field asked for is returned, the magnitude filter is applied,
    the reference epoch of a sample of rows, the number of sources with G < 13.5 from /stats
  * CAL_ROUTE=bulk with CAL_BULK_DIR: files found, sky coverage from the file names, column names, reference epoch
  * static inputs (or the Hipparcos intermediate data to build them), the DR3 catalogue for the comparison (DR4)
  * Python packages, free disk space and memory, what is already in the work folder and the catalogue folder"""
import os, sys, json, time, shutil, glob; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
t0=time.time(); import config as cfg
prob=[]; sug={}; warn=[]
def say(*a): print(*a,flush=True)
say(f"== preflight: release {cfg.RELEASE}, route {cfg.ROUTE or 'TAP (default)'}, work folder {cfg.WORK}")
say("override file:",cfg.OVERRIDE or "none","->",json.dumps(cfg.OVERRIDDEN) if cfg.OVERRIDDEN else "no entries for this release")
say("configuration in effect:",json.dumps(cfg.C))
# ---- Python
miss=[]
for mod in "numpy scipy pandas pyarrow astropy requests matplotlib healpy".split():
    try: __import__(mod)
    except Exception as e: miss.append(f"{mod} ({type(e).__name__})")
say("python:",sys.executable,sys.version.split()[0],"- packages","ok" if not miss else "MISSING "+", ".join(miss))
if miss: prob.append("Python packages missing: "+", ".join(miss)+" (pip install -r requirements.txt)")
import gaia_fetch as gf
gmax=float(os.environ.get("GMAX",13.5))
# ---- Gaia rows
if cfg.ROUTE=="bulk" and cfg.BULK_DIR:
    fs=gf.bulk_local_files(cfg.BULK_DIR); say(f"bulk route: {len(fs)} files under {cfg.BULK_DIR}")
    if not fs: prob.append(f"no bulk files under CAL_BULK_DIR={cfg.BULK_DIR}")
    else:
        cov=gf.bulk_coverage(fs)
        if cov is None: say("  file names carry no DR3-style HEALPix ranges (DR4 regions?): the sky coverage is checked from the data when the table is assembled")
        else:
            say(f"  sky coverage: {cov[0]} of 786432 level-8 pixels, {len(cov[1])} gap(s)"+(f", first {cov[1][:3]}" if cov[1] else ""))
            if cov[1]: (warn if os.environ.get("CAL_BULK_PARTIAL") else prob).append(f"the bulk files do not cover the sky ({len(cov[1])} gaps; transfer incomplete?)")
        if True:      # column names and reference epoch of the first file (Parquet schema or CSV header)
            names=gf.bulk_columns(fs[0]); cols,rel=gf._release_cols(); lack=[(c,r) for c,r in zip(cols,rel) if r not in names]; say(f"  {os.path.basename(fs[0])}: {len(names)} columns")
            if lack:
                import difflib
                cm=dict(cfg.C["colmap"]); ms=list(cfg.C.get("missing",()))
                for c,r in lack:
                    g=difflib.get_close_matches(c,names,3,0.6); prob.append(f"column '{r}' (canonical '{c}') is not in the bulk files; closest: {g or 'none'}"+("" if g or c not in gf.OPTIONAL_COLS else " (optional: can go in 'missing')"))
                    if g: cm[c]=g[0]
                    elif c in gf.OPTIONAL_COLS: ms.append(c)
                if cm!=cfg.C["colmap"]: sug["colmap"]=cm
                if ms!=list(cfg.C.get("missing",())): sug["missing"]=ms
            ecol=cfg.C["colmap"].get("ref_epoch","ref_epoch")
            if ecol in names:
                e=gf.bulk_ref_epoch_sample(fs[0],ecol); say("  ref_epoch in the first 2000 rows:",e)
                if len(e)!=1: prob.append(f"ref_epoch is not single-valued: {e}")
                elif abs(e[0]-cfg.REF_EPOCH)>1e-6: prob.append(f"ref_epoch is {e[0]} in the data but {cfg.REF_EPOCH} in the configuration"); sug["ref_epoch"]=float(e[0])
elif cfg.ROUTE=="bulk": prob.append("CAL_ROUTE=bulk without CAL_BULK_DIR cuts ESA's bulk files by id and needs TAP for the ids: set CAL_BULK_DIR to the local directory of gaia_source files")
elif cfg.ROUTE=="flathub":
    rep,p,s=gf.flathub_check(gmax); prob+=p; sug.update(s)
    say("FlatHUB:",gf.FLATHUB,"- Gaia catalogues there:",rep.get("flathub_gaia_catalogues"))
    if "rows_total" in rep: say(f"  catalogue '{rep['flathub_catalogue']}': {rep['rows_total']:,} rows; fields asked {rep.get('fields_requested')}, returned {rep.get('fields_returned')}; rejected: {rep.get('rejected_fields') or 'none'}")
    if rep.get("bright_count") is not None: say(f"  sources with G < {gmax}: {rep['bright_count']:,} (DR2 11,074,939; DR3 11,193,276); brightest-limit check: max G = {rep.get('bright_g_max')}")
    if "ref_epoch_sample" in rep: say("  ref_epoch in a sample of rows:",rep["ref_epoch_sample"],"- configured:",cfg.REF_EPOCH)
else:
    warn.append(f"CAL_ROUTE is not set: Gaia rows would come from TAP at {cfg.TAP_SYNC} (slow, and unreliable on release day). Use CAL_ROUTE=flathub.")
if cfg.LOCAL_ROUTE:
    tabs={k:cfg.C.get(k) for k in ("hip_neighbourhood","tycho_best_neighbour","prev_release_neighbourhood") if cfg.C.get(k)}
    if tabs: warn.append(f"cross-match tables are configured ({tabs}): 02b and 06 will query TAP at {cfg.TAP_SYNC} for them; set them to null for a run with no archive access")
    else: say("cross-match tables: none configured - Hipparcos and Tycho-2 are matched by position, no TAP")
nss=os.environ.get("CAL_NSS_DIR") or (os.environ.get("GAIA_TAP") and cfg.C.get("nss_orbit"))
say("NSS validation (17, 18 A/B):",f"from {os.environ.get('CAL_NSS_DIR') or os.environ.get('GAIA_TAP')}" if nss else "will be SKIPPED (set CAL_NSS_DIR=<parquet dir> or GAIA_TAP=<TAP url> to run it)")
if os.environ.get("CAL_NSS_DIR") and not os.path.isdir(os.environ["CAL_NSS_DIR"]): prob.append(f"CAL_NSS_DIR={os.environ['CAL_NSS_DIR']} is not a directory")
# ---- static inputs, markers, comparison
lack=[f for f in cfg.STATIC_FILES if not (os.path.exists(os.path.join(cfg.STATIC,f)) and os.path.getsize(os.path.join(cfg.STATIC,f))>0)]
say("static inputs in",cfg.STATIC,":","all present" if not lack else "MISSING "+", ".join(lack))
if lack: warn.append(f"static inputs not yet in {cfg.STATIC}: {lack}. Steps 00, 00b, 01, 03, 04 fetch them (ESA archive, CDS) or build them from HIP2_IAD_DIR on the first run")
if lack and not glob.glob(os.environ.get("HIP2_IAD_DIR",os.path.expanduser("~/.julia/datadeps/Hipparcos_IAD/ResRec_JavaTool_2014"))+"/H*/H*.d"):
    prob.append("the Hipparcos 2007 intermediate data (Java-tool residual records, ResRec_JavaTool_2014/H*/H*.d) are not at HIP2_IAD_DIR: 03_parse_iad.py needs them once")
if cfg.RELEASE=="dr4":
    c3=os.path.join(cfg.catalogue_dir(os.environ.get("CAL_COMPARE_DR3",os.environ.get("CAL_VERSION",cfg.CATALOGUE_VERSION)),"dr3"),"hipparcos.parquet"); say("DR3 catalogue for the comparison (31):",c3,"present" if os.path.exists(c3) else "missing")
    if not os.path.exists(c3): warn.append("no DR3 catalogue: 31_compare_releases.py will be skipped")
# ---- this machine, existing products
du=shutil.disk_usage(cfg.WORK); say(f"free disk at the work folder: {du.free/2**30:,.0f} GB (the run writes ~5 GB)")
if du.free<10*2**30: prob.append(f"less than 10 GB free at {cfg.WORK}")
try:      # the container's own limit where there is one (cgroup v2, then v1), else the host's
    lim=use=None
    for fl,fu in (("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        if os.path.exists(fl) and open(fl).read().strip().isdigit() and int(open(fl).read())<2**60:
            lim,use=int(open(fl).read()),int(open(fu).read()); st=dict(l.split()[:2] for l in open(os.path.join(os.path.dirname(fl),"memory.stat")))
            use-=int(st.get("file",st.get("total_cache",st.get("cache",0)))); break      # the page cache is counted in the usage but is given back on demand
    if lim is None: mem={l.split(":")[0]:int(l.split()[1]) for l in open("/proc/meminfo")}; free=mem["MemAvailable"]/2**20; what="host"
    else: free=(lim-use)/2**30; what=f"container limit {lim/2**30:.0f} GB"
    say(f"memory free: {free:.0f} GB ({what}); cores usable: {len(os.sched_getaffinity(0))} (the run starts up to 16 processes)")
    if free<16: warn.append(f"only {free:.0f} GB of memory free: the largest step needs ~14 GB and the parallel fits ~1.3 GB each. run_all.sh waits for memory before each step rather than push the container over its limit")
except Exception as e: say("memory: could not be read",type(e).__name__)
old=sorted(f for f in os.listdir(os.path.join(cfg.WORK,"data")) if not os.path.islink(os.path.join(cfg.WORK,"data",f)) and f not in ("logs","timing.log"))
if old: warn.append(f"the work folder already holds {len(old)} product(s) in data/ (e.g. {old[:4]}): fetch steps REUSE gaia_bright.parquet and tycho_gaia_ids.parquet if present. For a clean run remove {os.path.join(cfg.WORK,'data')} or set CAL_WORKDIR")
cat=cfg.catalogue_dir(os.environ.get("CAL_VERSION",cfg.CATALOGUE_VERSION)); say("catalogue will be written to:",cat,"(EXISTS: will be overwritten)" if os.path.exists(os.path.join(cat,"hipparcos.parquet")) else "")
for w in warn: say("WARNING:",w)
if prob:
    say(f"\n== NOT READY ({len(prob)} problem(s), {time.time()-t0:.1f} s):")
    for x in prob: say("  -",x)
    if sug:
        new={cfg.RELEASE:dict(cfg.OVERRIDDEN,**sug)}; f=os.environ.get("CAL_CONFIG_OVERRIDE") or os.path.join(cfg.REPO,"config_override.json")
        say(f"\nSuggested content of {f} (check each entry, then run the preflight again):\n{json.dumps(new,indent=1)}")
    raise SystemExit(1)
say(f"\n== READY ({time.time()-t0:.1f} s)"+(f", {len(warn)} warning(s)" if warn else ""))

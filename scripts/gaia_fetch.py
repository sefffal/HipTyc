"""Gaia archive access used by the pipeline. Three routes to gaia_source rows, none of which uploads a table:
  fetch_by_ids   sync TAP, `source_id IN (...)` lists (fast: ~10 min per 100k ids)
  cone_ids       per-target cone query (position re-seed; ~3 s per target)
  bulk_cut       filter the bulk gaia_source files by id list (no TAP at all; downloads every file an id falls in)
plus map_prev_ids (previous-release source_id -> this release, when the archive provides a neighbourhood table).
A fourth route needs neither TAP nor any cross-match table: flathub_bright pulls EVERY source brighter than a limit from
FlatHUB (Flatiron Institute; ~4,000 full rows per second per stream, 11 million sources at G < 13.5), after which
Hipparcos and Tycho-2 are matched by position locally and rows_for_ids serves the rows. bulk_bright_local builds the
same table from bulk gaia_source files that are already on disk (CAL_BULK_DIR), with no network at all.

FlatHUB does NOT reject what it does not know: an unknown field is dropped from the answer and an unknown FILTER is
ignored (the query then returns the whole strip). flathub_check and the per-strip checks below turn both into errors."""
import io, os, re, glob, json, time, gzip, difflib, requests, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import config as cfg

def tap(q,tries=6,timeout=600):
    """Run a sync ADQL query; returns a DataFrame, or None if the archive rejects it."""
    for k in range(tries):
        try:
            r=requests.post(cfg.TAP_SYNC,data=dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",MAXREC=-1,QUERY=q),timeout=timeout)
            if r.status_code==200 and not r.text.lstrip().startswith("<"): return pd.read_csv(io.StringIO(r.text),low_memory=False)
            if r.status_code in (400,404) or "not found" in r.text.lower() or "does not exist" in r.text.lower(): return None
        except Exception: pass
        time.sleep(5*(k+1))
    return None

def table_exists(name):
    """False without touching the network when no table is configured (None / empty)."""
    if not name: return False
    d=tap(f"select top 1 * from {name}",tries=2,timeout=120); return d is not None

def fetch_by_ids(ids,cols=None,table=None,threads=4,chunk=1500,idcol="source_id"):
    table=table or cfg.C["gaia_source"]; sel=cfg.select_cols(cols=cols or cfg.GAIA_COLS) if (cols is None or isinstance(cols,(list,tuple))) else cols
    ids=np.unique(np.asarray(ids,dtype=np.int64)); chunks=[ids[i:i+chunk] for i in range(0,len(ids),chunk)]
    def get(ch):
        d=tap(f"select {sel} from {table} where {idcol} in ({','.join(map(str,ch))})")
        if d is None: raise RuntimeError(f"fetch_by_ids failed on {table}")
        return d
    with ThreadPoolExecutor(threads) as ex: res=list(ex.map(get,chunks))
    d=pd.concat(res,ignore_index=True) if res else pd.DataFrame()
    for c in cfg.C.get("missing",()):          # canonical columns this release does not have
        if isinstance(cols,(list,tuple,type(None))) and c in (cols or cfg.GAIA_COLS) and c not in d.columns: d[c]=np.nan
    return d

def map_prev_ids(prev_ids,threads=4):
    """Previous-release source_id -> this release's source_id(s). Returns None if no neighbourhood table is available."""
    t=cfg.C.get("prev_release_neighbourhood")
    if not table_exists(t): return None
    p,c=cfg.C["prev_id_col"],cfg.C["this_id_col"]
    d=fetch_by_ids(prev_ids,cols=f"{p} as prev_source_id,{c} as source_id",table=t,idcol=p,threads=threads)
    return d

def cone_ids(targets,radius_arcsec=6.0,gmax=16.0,threads=8):
    """targets: DataFrame with key, ra, dec [deg] at the release epoch. Returns (key, source_id) rows and the failed keys."""
    gs=cfg.C["gaia_source"]; m=cfg.C["colmap"]; ra,dec,g=m.get("ra","ra"),m.get("dec","dec"),m.get("phot_g_mean_mag","phot_g_mean_mag")
    def one(row):
        d=tap(f"select source_id from {gs} where 1=contains(point('ICRS',{ra},{dec}),circle('ICRS',{row.ra},{row.dec},{radius_arcsec}/3600)) and {g}<{gmax}",tries=4,timeout=120)
        return row.key,d
    with ThreadPoolExecutor(threads) as ex: res=list(ex.map(one,list(targets.itertuples())))
    ok=[d.assign(key=k) for k,d in res if d is not None and len(d)]; bad=[k for k,d in res if d is None]
    return (pd.concat(ok,ignore_index=True) if ok else pd.DataFrame(columns=["source_id","key"])),bad

# ---------------- bulk files ----------------
def bulk_index():
    """List of (lo, hi, filename): HEALPix level-8 index ranges of the bulk gaia_source files."""
    txt=requests.get(cfg.C["bulk_url"]+"_MD5SUM.txt",timeout=120).text; out=[]
    for line in txt.splitlines():
        mm=re.search(cfg.C["bulk_pattern"],line)
        if mm: out.append((int(mm.group(1)),int(mm.group(2)),mm.group(0)))
    return sorted(out)

def bulk_files_for_ids(ids,index=None):
    """source_id >> 43 is the level-8 nested HEALPix index used in the bulk file names."""
    index=index or bulk_index(); hp8=np.unique(np.asarray(ids,dtype=np.int64)>>43); lo=np.array([a for a,_,_ in index]); hi=np.array([b for _,b,_ in index])
    k=np.searchsorted(lo,hp8,side="right")-1; ok=(k>=0)&(hp8<=hi[np.clip(k,0,None)]); k=np.unique(k[ok])
    return [index[i][2] for i in k]

def bulk_cut(ids,cols=None,threads=4,cache=None,index=None,log=None):
    """Filter the bulk files by source_id. `cache` (dir) keeps one small parquet per bulk file so the cut is resumable."""
    cols=list(cols or cfg.GAIA_COLS); m=cfg.C["colmap"]; rel=[m.get(c,c) for c in cols]; ids=np.unique(np.asarray(ids,dtype=np.int64)); idset=ids
    files=bulk_files_for_ids(ids,index); cache=cache or "data/bulk_cache"; os.makedirs(cache,exist_ok=True)
    def one(fn):
        out=os.path.join(cache,fn.split(".")[0]+".parquet")
        if os.path.exists(out): return pd.read_parquet(out)
        t0=time.time(); r=requests.get(cfg.C["bulk_url"]+fn,timeout=3600); r.raise_for_status(); nb=len(r.content)
        parts=[]
        for ch in pd.read_csv(io.BytesIO(r.content),compression="gzip",comment="#",usecols=rel,chunksize=200000,low_memory=False,na_values=["null"]):
            ch=ch[np.isin(ch[m.get("source_id","source_id")].values,idset)]
            if len(ch): parts.append(ch)
        d=(pd.concat(parts) if parts else pd.DataFrame(columns=rel)).rename(columns={v:k for k,v in m.items()})
        d.to_parquet(out)
        if log: log(fn,nb,time.time()-t0,len(d))
        return d
    with ThreadPoolExecutor(threads) as ex: res=list(ex.map(one,files))
    return pd.concat(res,ignore_index=True)[cols] if res else pd.DataFrame(columns=cols)

# ---------------- checks shared by every route ----------------
OPTIONAL_COLS=("ruwe","ipd_frac_multi_peak","ipd_gof_harmonic_amplitude","nu_eff_used_in_astrometry","non_single_star","rv_chisq_pvalue","astrometry_origin","tentative_parallax_bias")   # the pipeline has run without these (DR2); any other column is required
def check_ref_epoch(values,where):
    """The reference epoch of the fetched rows must be single-valued and equal to the configured one: every propagation
    in the pipeline uses the configured value."""
    u=np.unique(np.asarray(values,dtype=float)); u=u[np.isfinite(u)]
    if len(u)!=1: raise SystemExit(f"ERROR ({where}): the ref_epoch column is not single-valued: {u[:10].tolist()} - the pipeline assumes one reference epoch per release")
    if abs(u[0]-cfg.REF_EPOCH)>1e-6:
        raise SystemExit(f"ERROR ({where}): the data have ref_epoch = {u[0]} but the configuration of {cfg.RELEASE} says {cfg.REF_EPOCH}.\n  To fix, "+cfg.override_hint("ref_epoch",float(u[0])))
    return float(u[0])

# ---------------- FlatHUB (Flatiron Institute) ----------------
FLATHUB=os.environ.get("FLATHUB","https://flathub.flatironinstitute.org/api"); BRIGHT="data/gaia_bright.parquet"
def _fh_get(url,params=None,tries=8,timeout=3600,stream=False):
    """GET with retries. 400/404 are final (wrong catalogue or malformed query); anything else is retried with a growing pause."""
    last=""
    for k in range(tries):
        try:
            r=requests.get(url,params=params,timeout=timeout,stream=stream)
            if r.status_code==200: return r
            last=f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (400,404): raise RuntimeError(f"FlatHUB rejected {url}: {last}")
        except requests.RequestException as e: last=f"{type(e).__name__}: {e}"
        time.sleep(min(60,5*(k+1)))
    raise RuntimeError(f"FlatHUB did not answer after {tries} tries: {url} ({last})")
def flathub_catalogues(tries=3):
    return [c["name"] for c in _fh_get(FLATHUB,tries=tries,timeout=60).json()]
def flathub_fields(cat,tries=3):
    """Catalogue metadata -> (list of field names the server accepts, total row count)."""
    j=_fh_get(f"{FLATHUB}/{cat}",tries=tries,timeout=60).json()
    def flat(fs,pre=""):
        out=[]
        for f in fs:
            n=pre+f["name"]
            if "sub" in f: out+=flat(f["sub"],n+"_" if n else "")
            else: out.append(n)
        return out
    return flat(j["fields"]),j.get("count")
def _release_cols(cols=None):
    m=cfg.C["colmap"]; cols=[c for c in (cols or cfg.GAIA_COLS) if c not in cfg.C.get("missing",())]; return cols,[m.get(c,c) for c in cols]
def flathub_check(gmax=13.5,cols=None,tries=3,sample=2000):
    """Cheap checks of every release-day assumption of the FlatHUB route (a few small requests, seconds in total).
    Returns (report, problems, suggestion): report = facts found, problems = list of texts (empty when all is well),
    suggestion = entries for the override file that would fix the problems that can be fixed there."""
    cat=cfg.C.get("flathub"); rep={"flathub_catalogue":cat}; prob=[]; sug={}
    if not cat: return rep,[f"no FlatHUB catalogue configured for {cfg.RELEASE}"],sug
    try: cats=flathub_catalogues(tries)
    except Exception as e: return rep,[f"FlatHUB is not reachable at {FLATHUB}: {e}"],sug
    gaia=[c for c in cats if "gaia" in c.lower()]; rep["flathub_gaia_catalogues"]=gaia
    if cat not in cats:
        guess=[c for c in gaia if cfg.RELEASE in c.lower().replace("_","").replace("-","")]      # never a look-alike of ANOTHER release
        if guess: sug["flathub"]=guess[0]
        return rep,[f"FlatHUB has no catalogue named '{cat}' (Gaia catalogues there now: {gaia or 'none'})"+(f"; '{guess[0]}' looks like it" if guess else "; the release may not be loaded yet - use the bulk route")],sug
    names,total=flathub_fields(cat,tries); rep["rows_total"]=total
    cols,rel=_release_cols(cols); bad=[(c,r) for c,r in zip(cols,rel) if r not in names]
    if bad:
        cm=dict(cfg.C["colmap"]); miss=list(cfg.C.get("missing",()))
        for c,r in bad:
            g=difflib.get_close_matches(c,names,3,0.6); rep.setdefault("rejected_fields",{})[r]=g
            if g: cm[c]=g[0]
            elif c in OPTIONAL_COLS: miss.append(c)
            prob.append(f"field '{r}' (canonical '{c}') is not in the catalogue; "+(f"closest names: {g} - CHECK the meaning before accepting the suggested colmap" if g else ("no similar name; it is optional, so it can go in 'missing' (returned as NaN)" if c in OPTIONAL_COLS else "no similar name and the pipeline REQUIRES it: look at the field list")))
        if cm!=cfg.C["colmap"]: sug["colmap"]=cm
        if miss!=list(cfg.C.get("missing",())): sug["missing"]=miss
    ok=[r for c,r in zip(cols,rel) if r in names]; m=cfg.C["colmap"]; gcol=m.get("phot_g_mean_mag","phot_g_mean_mag"); racol=m.get("ra","ra"); ecol=m.get("ref_epoch","ref_epoch")
    if gcol not in names or racol not in names: return rep,prob+[f"cannot test the magnitude filter: '{gcol}' or '{racol}' is not a field"],sug
    flt={gcol:f"-5,{gmax}"}
    # the server silently drops unknown fields: ask for every field on a tiny cell and compare the header it sends back
    r=_fh_get(f"{FLATHUB}/{cat}/data/csv",dict(flt,**{racol:"10,10.2"},fields=",".join(ok)),tries=tries,timeout=120); hdr=r.text.split("\n",1)[0].strip().split(",")
    dropped=[f for f in ok if f not in hdr]; rep["fields_requested"]=len(rel); rep["fields_returned"]=len(hdr)
    if dropped: prob.append(f"the server dropped field(s) {dropped} although they are in its field list")
    # the server silently ignores unknown filters: the magnitude filter must reduce the count and bound the maximum
    st=_fh_get(f"{FLATHUB}/{cat}/stats",dict(flt,fields=f"{racol},{gcol}"),tries=tries,timeout=300).json(); n=st.get(racol,{}).get("count"); gmx=st.get(gcol,{}).get("max")
    rep["bright_count"]=n; rep["bright_g_max"]=gmx
    if n is None or gmx is None: prob.append(f"/stats returned no statistics for '{racol}'/'{gcol}' under the magnitude filter: {st}")
    else:
        if gmx>gmax+1e-6 or (total and n>=total): prob.append(f"the magnitude filter {gcol} < {gmax} is NOT applied by the server (max {gmx}, {n} of {total} rows): the pull would be the whole release")
        elif not 8e6<n<2.5e7 and abs(gmax-13.5)<1e-9: prob.append(f"{n:,} sources with {gcol} < {gmax}: DR2 has 11,074,939 and DR3 11,193,276, so this is not a complete all-sky catalogue (still loading?) or the magnitude column means something else")
    # reference epoch from a sample of bright rows (the full column is checked again after the pull)
    if ecol in names:
        e=np.unique([row[0] for row in _fh_get(f"{FLATHUB}/{cat}/data",dict(flt,fields=ecol,count=sample),tries=tries,timeout=120).json()]); rep["ref_epoch_sample"]=e.tolist()
        if len(e)!=1: prob.append(f"ref_epoch is not single-valued in a sample of {sample} rows: {e.tolist()}")
        elif abs(float(e[0])-cfg.REF_EPOCH)>1e-6: prob.append(f"ref_epoch is {e[0]} in the data but {cfg.REF_EPOCH} in the configuration"); sug["ref_epoch"]=float(e[0])
    return rep,prob,sug

def flathub_bright(gmax=13.5,cols=None,threads=8,step=5.0,cache="data/flathub_cache"):
    """Every source of the release brighter than gmax, in right-ascension strips, one parquet per strip in `cache`
    (resumable); returns the list of strip files and the server's count, for assemble_bright. Before the pull the
    assumptions are checked (flathub_check); each strip's header is compared with the fields asked for, its row count with
    the server's own count for the same filter (a truncated download is an error, not a short table), and its ref_epoch
    with the configuration."""
    cat=cfg.C.get("flathub"); m=cfg.C["colmap"]; cols,rel=_release_cols(cols)
    if not cat: raise RuntimeError("no FlatHUB catalogue configured for "+cfg.RELEASE)
    rep,prob,sug=flathub_check(gmax,cols)
    print("FlatHUB check:",json.dumps(rep),flush=True)
    if prob: raise SystemExit("ERROR: FlatHUB route not usable as configured:\n  - "+"\n  - ".join(prob)+(f"\n  Suggested override ({cfg.override_hint('...','...').split(':  ')[0]}):\n  "+json.dumps({cfg.RELEASE:sug}) if sug else "")+"\n  Run scripts/preflight.py for the full report.")
    gcol=m.get("phot_g_mean_mag","phot_g_mean_mag"); racol=m.get("ra","ra"); os.makedirs(cache,exist_ok=True); t0=time.time(); done=[0,0]
    def one(a):
        out=os.path.join(cache,f"ra{a:05.1f}.parquet")
        if not os.path.exists(out):
            flt={racol:f"{a},{a+step}",gcol:f"-5,{gmax}"}
            n=_fh_get(f"{FLATHUB}/{cat}/stats",dict(flt,fields=racol)).json()[racol]["count"]
            d=pd.read_csv(io.StringIO(_fh_get(f"{FLATHUB}/{cat}/data/csv",dict(flt,fields=",".join(rel))).text),low_memory=False)
            if set(d.columns)!=set(rel): raise SystemExit(f"ERROR: FlatHUB strip ra {a}-{a+step}: columns differ from the request; not returned: {[c for c in rel if c not in d.columns]}")
            if len(d)!=n: raise RuntimeError(f"FlatHUB strip ra {a}-{a+step}: {len(d)} rows received, {n} expected")
            d=d[rel].rename(columns={v:k for k,v in m.items()})
            if len(d): check_ref_epoch(d.ref_epoch.values,f"FlatHUB strip ra {a}-{a+step}")
            d.to_parquet(out+".tmp"); os.replace(out+".tmp",out); done[1]+=len(d)
        done[0]+=1
        if done[0]%8==0 or done[0]==int(round(360/step)): print(f"  {done[0]}/{int(round(360/step))} strips, {done[1]:,} rows downloaded, {round(time.time()-t0)} s",flush=True)
        return out
    one(0.0); done[0]=0      # the first strip alone: a wrong assumption stops the run after seconds, not after eight parallel downloads
    with ThreadPoolExecutor(threads) as ex: files=list(ex.map(one,np.arange(0,360,step)))
    return files,rep["bright_count"]

def assemble_bright(files,out,gmax,expect=None):
    """Concatenate per-strip / per-file parquet pieces into the bright-sky table `out` with pyarrow (peak memory about one
    copy of the table, ~4 GB at G < 13.5; pandas needed four), after checking: one reference epoch equal to the
    configured one, nothing fainter than gmax, no source twice, and (FlatHUB) the server's count."""
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pcu
    ts=[pq.read_table(f) for f in files]; ts=[t.replace_schema_metadata(None) for t in ts if t.num_rows]
    if not ts: raise SystemExit("ERROR: the bright-sky table is empty")
    t=pa.concat_tables(ts,promote_options="permissive") if hasattr(pa,"concat_tables") and "promote_options" in pa.concat_tables.__doc__ else pa.concat_tables(ts,promote=True)
    del ts
    if "__index_level_0__" in t.column_names: t=t.drop(["__index_level_0__"])
    n=t.num_rows; nd=pcu.count_distinct(t["source_id"]).as_py()
    if nd!=n:      # a source exactly on a strip boundary is returned by both strips: keep one
        print(f"  {n-nd} duplicated source(s) across pieces removed",flush=True); idx=pd.Series(t["source_id"].to_numpy()).drop_duplicates().index.values; t=t.take(pa.array(idx)); n=t.num_rows
    check_ref_epoch(pcu.unique(t["ref_epoch"]).to_numpy(zero_copy_only=False),"bright-sky table")
    # sky coverage from the data, whatever the file names: every HEALPix level-5 pixel (3.4 deg^2) holds sources brighter
    # than 13.5 (DR3: at least 172 per pixel), so an empty pixel means a missing file or strip
    occ=np.bincount((t["source_id"].to_numpy()>>(35+2*7)).astype(np.int64),minlength=12288)
    nempty=int((occ[:12288]==0).sum()); print(f"  sky coverage: {12288-nempty} of 12288 HEALPix level-5 pixels hold sources (fewest in a pixel: {occ[:12288].min()})",flush=True)
    if nempty and gmax>=13 and not os.environ.get("CAL_BULK_PARTIAL"):
        raise SystemExit(f"ERROR: {nempty} HEALPix level-5 pixels of the bright-sky table are empty (first: {np.flatnonzero(occ[:12288]==0)[:5].tolist()}): part of the sky is missing (an incomplete transfer?). CAL_BULK_PARTIAL=1 only for a test")
    if expect is None and gmax>=13.5 and n<0.95*11193276 and not os.environ.get("CAL_BULK_PARTIAL"):
        raise SystemExit(f"ERROR: only {n:,} sources brighter than {gmax} (DR3: 11,193,276): the input is incomplete")
    gmx=pcu.max(t["phot_g_mean_mag"]).as_py()
    if not gmx<=gmax: raise SystemExit(f"ERROR: the bright-sky table holds sources fainter than {gmax} (max G {gmx}): the magnitude filter was not applied")
    if expect is not None and n!=expect: raise SystemExit(f"ERROR: {n} distinct sources assembled, but the server counts {expect} brighter than {gmax}")
    for c in cfg.C.get("missing",()): t=t.append_column(c,pa.array(np.full(n,np.nan)))
    pq.write_table(t,out+".tmp",row_group_size=500000); os.replace(out+".tmp",out); return n      # small row groups: rows_for_ids reads one at a time

# ---------------- bulk gaia_source files already on disk (CAL_BULK_DIR) ----------------
INT_COLS=("astrometric_params_solved","astrometric_n_good_obs_al","visibility_periods_used","rv_nb_transits","ipd_frac_multi_peak","non_single_star")   # integer in the FlatHUB table too (when no value is missing)
def bulk_local_files(root):
    """Bulk files under root (searched recursively): ESA-layout ECSV/CSV, plain or gzip-compressed, or parquet."""
    fs=sorted(f for pat in ("*.csv.gz","*.csv","*.ecsv.gz","*.ecsv","*.parquet") for f in glob.glob(os.path.join(root,"**",pat),recursive=True))
    return [f for f in fs if not os.path.basename(f).startswith(("_","."))]
def bulk_coverage(files):
    """HEALPix level-8 ranges in DR3-style file names (GaiaSource_<lo>-<hi>.csv[.gz]): returns (covered pixels, list of
    gaps), or None when the names do not carry such ranges (e.g. the DR4 Parquet "region" partitions, named after
    multi-level HEALPix tiles). The full sky is pixels 0..786431. Whatever the names, assemble_bright checks the sky
    coverage again from the data themselves (HEALPix level 5 from source_id)."""
    rg=sorted((int(a),int(b)) for a,b in (mm.groups() for mm in (re.match(r"GaiaSource_(\d{6})[-_](\d{6})\.(csv|ecsv)",os.path.basename(f)) for f in files) if mm))
    if len(rg)!=len(files) or not rg: return None
    gaps=[]; nxt=0
    for a,b in rg:
        if a>nxt: gaps.append((nxt,a-1))
        nxt=max(nxt,b+1)
    if nxt<=786431: gaps.append((nxt,786431))
    return sum(b-a+1 for a,b in rg),gaps
def bulk_columns(fn):
    """Column names of one bulk file (Parquet schema, or the ECSV/CSV header line)."""
    if fn.endswith(".parquet"):
        import pyarrow.parquet as pq; return pq.read_schema(fn).names
    return _bulk_header(fn)[1]
def bulk_ref_epoch_sample(fn,ecol,n=2000):
    """Distinct values of the reference-epoch column in the first rows of one bulk file."""
    if fn.endswith(".parquet"):
        import pyarrow.parquet as pq
        b=next(pq.ParquetFile(fn).iter_batches(batch_size=n,columns=[ecol])); return np.unique(b.column(0).to_numpy(zero_copy_only=False)).tolist()
    return pd.read_csv(fn,comment="#",usecols=[ecol],nrows=n)[ecol].unique().tolist()
def _bulk_header(fn):
    """(number of leading comment lines, column names) of an ECSV/CSV file; ECSV starts with '#' lines of YAML."""
    op=gzip.open if fn.endswith(".gz") else open; n=0
    with op(fn,"rt") as f:
        for line in f:
            if line.startswith("#"): n+=1; continue
            return n,[c.strip().strip('"') for c in line.rstrip("\n").split(",")]
    return n,[]
def _bulk_one(a):
    """One bulk file -> a small parquet of its rows brighter than gmax (canonical column names). Streaming: one block of
    the file is in memory at a time, whatever the size of the file."""
    fn,out,cols,rel,gcol,gmax=a
    if os.path.exists(out): return out,None
    import pyarrow as pa, pyarrow.csv as pc, pyarrow.parquet as pq, pyarrow.compute as pcu
    typ={r:(pa.int64() if c=="source_id" else pa.bool_() if c=="duplicated_source" else pa.string() if c in cfg.STRING_COLS else pa.float64()) for c,r in zip(cols,rel)}; nrow=0; parts=[]
    if fn.endswith(".parquet"):      # any row-group layout; one batch of at most 200k rows of the needed columns at a time
        names=pq.read_schema(fn).names; lack=[r for r in rel if r not in names]
        if lack: raise RuntimeError(f"{fn}: column(s) {lack} not in the file")
        it=pq.ParquetFile(fn).iter_batches(batch_size=200000,columns=rel)
    else:
        nskip,names=_bulk_header(fn); lack=[r for r in rel if r not in names]
        if lack: raise RuntimeError(f"{fn}: column(s) {lack} not in the file")
        it=pc.open_csv(fn,read_options=pc.ReadOptions(skip_rows=nskip,block_size=64<<20,use_threads=False),
            convert_options=pc.ConvertOptions(include_columns=rel,column_types=typ,null_values=["","null","NULL","nan","NaN"],strings_can_be_null=True,true_values=["true","True","TRUE","1"],false_values=["false","False","FALSE","0"]))
    for b in it:
        nrow+=b.num_rows; t=pa.Table.from_batches([b]); g=pcu.cast(t[gcol],pa.float64()); t=t.filter(pcu.fill_null(pcu.less(g,gmax),False))
        if t.num_rows: parts.append(t.select(rel))
    sch=pa.schema([(r,typ[r]) for r in rel]); t=(pa.concat_tables([p.cast(sch) for p in parts]) if parts else sch.empty_table()).rename_columns(cols)
    for c in INT_COLS:      # integer where the FlatHUB table has integers (a column with a missing value stays float, as there)
        if c in cols and t[c].null_count==0: t=t.set_column(cols.index(c),c,pcu.cast(t[c],pa.int64()))
    pq.write_table(t,out+".tmp"); os.replace(out+".tmp",out); return out,nrow
def bulk_bright_local(root,gmax=13.5,cols=None,procs=8,cache="data/bulk_bright_cache",partial=False):
    """The pieces of the bright-sky table (same content as flathub_bright; for assemble_bright) from bulk gaia_source
    files that are already on disk. Bounded memory: `procs` worker processes, each streaming one file. Resumable: one
    small parquet per file in `cache`.
    The sky coverage is taken from the HEALPix ranges in the file names and must be complete unless partial=True."""
    from concurrent.futures import ProcessPoolExecutor
    files=bulk_local_files(root); m=cfg.C["colmap"]; cols,rel=_release_cols(cols); gcol=m.get("phot_g_mean_mag","phot_g_mean_mag")
    if not files: raise SystemExit(f"ERROR: no bulk files (*.csv.gz, *.csv, *.ecsv[.gz], *.parquet) under CAL_BULK_DIR={root}")
    cov=bulk_coverage(files); md5=os.path.join(root,"_MD5SUM.txt")
    if os.path.exists(md5):
        want=[l.split()[-1] for l in open(md5) if l.strip()]; have={os.path.basename(f) for f in files}; lack=[w for w in want if w not in have]
        print(f"_MD5SUM.txt lists {len(want)} files; {len(lack)} are not on disk",flush=True)
        if lack and not partial: raise SystemExit(f"ERROR: {len(lack)} bulk files listed in {md5} are missing (first: {lack[:5]}). Set CAL_BULK_PARTIAL=1 only for a test on part of the sky.")
    if cov is None: print(len(files),"bulk files; their names carry no DR3-style HEALPix ranges: the sky coverage is checked from the data when the table is assembled",flush=True)
    else:
        print(f"{len(files)} bulk files covering {cov[0]} of 786432 level-8 pixels; gaps: {len(cov[1])}",flush=True)
        if cov[1] and not partial: raise SystemExit(f"ERROR: the bulk files under {root} do not cover the sky: {len(cov[1])} gap(s), first {cov[1][:5]} (level-8 pixel ranges). Set CAL_BULK_PARTIAL=1 only for a test on part of the sky.")
    if True:      # fail before starting the pool if the column names are not what the configuration says (CSV header or Parquet schema)
        names=bulk_columns(files[0]); lack=[(c,r) for c,r in zip(cols,rel) if r not in names]
        if lack:
            sug={c:(difflib.get_close_matches(c,names,1,0.6) or ["?"])[0] for c,_ in lack}
            raise SystemExit(f"ERROR: {files[0]} has no column(s) {[r for _,r in lack]}. Closest names: {sug}. To fix, "+cfg.override_hint("colmap",dict(m,**sug))+"  (or list optional ones under \"missing\")")
    os.makedirs(cache,exist_ok=True); t0=time.time(); done=0; nrows=0
    jobs=[(f,os.path.join(cache,re.sub(r"\.(csv|ecsv|parquet)(\.gz)?$","",os.path.basename(f))+".parquet"),cols,rel,gcol,gmax) for f in files]
    if len({j[1] for j in jobs})!=len(jobs): raise SystemExit("ERROR: two bulk files have the same base name")
    with ProcessPoolExecutor(procs) as ex:
        for out,n in ex.map(_bulk_one,jobs):
            done+=1; nrows+=n or 0
            if done%50==0 or done==len(jobs): print(f"  {done}/{len(jobs)} files, {nrows:,} rows read, {round(time.time()-t0)} s",flush=True)
    return [j[1] for j in jobs]

def rows_for_ids(ids,cols=None,threads=4):
    """gaia_source rows for a list of ids: from the local bright-sky table when it exists. Ids that are not in it are
    fetched by TAP (or cut from the bulk files on ESA's server) - except on the bright-table routes (CAL_ROUTE=flathub, or
    bulk with CAL_BULK_DIR), which never open a connection to the archive: there the leftover is only counted."""
    cols=list(cols or cfg.GAIA_COLS); ids=np.unique(np.asarray(ids,dtype=np.int64)); parts=[]
    if os.path.exists(BRIGHT):
        import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pcu      # filtered one row group at a time: the 4 GB table is never in memory
        pf=pq.ParquetFile(BRIGHT); vs=pa.array(ids); tabs=[]
        for i in range(pf.num_row_groups):
            t=pf.read_row_group(i,columns=cols); tabs.append(t.filter(pcu.is_in(t["source_id"],value_set=vs)))
        b=pa.concat_tables(tabs).to_pandas(); del tabs,t
        parts.append(b); ids=ids[~np.isin(ids,b.source_id.values)]; print("rows from the local bright table:",len(b),"; remaining:",len(ids),flush=True)
    elif cfg.LOCAL_ROUTE: raise SystemExit(f"ERROR: CAL_ROUTE={cfg.ROUTE} but {BRIGHT} does not exist (02f_bright_flathub.py makes it)")
    if len(ids) and cfg.LOCAL_ROUTE: print(f"NOTE: {len(ids)} ids are not in the bright table (fainter than its limit, or from another id list); not fetched on CAL_ROUTE={cfg.ROUTE}",flush=True)
    elif len(ids): parts.append(bulk_cut(ids,cols=cols,threads=threads) if cfg.ROUTE=="bulk" else fetch_by_ids(ids,cols=cols,threads=threads))
    return pd.concat(parts,ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)

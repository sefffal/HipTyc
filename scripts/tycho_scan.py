"""Tycho-2 scan design: reference implementation (pure numpy; the functions a Julia port is checked against).

The Tycho-2 observed position of an entry is modelled as a position-only least-squares fit to its star-mapper transits.
Transit k (time t_k, along-scan unit vector u_k = (cos psi_k, sin psi_k) in (alpha*, delta), across-scan v_k = (-sin psi_k,
cos psi_k)) carries information  w_k (u_k u_k' + r v_k v_k')  on the position: the vertical slits measure along scan, the
+-45 deg inclined slits add an across-scan measurement with relative information r. The estimator is then

    x_T = sum_k W_k y_k ,    W_k = N^-1 w_k (u_k u_k' + r v_k v_k'),   N = sum_k w_k (u_k u_k' + r v_k v_k'),  sum_k W_k = I

where y_k is the star's position at t_k minus what the Tycho-2 reduction subtracted at that transit (see SPEC.md:
the Hipparcos parallax for Hipparcos entries, nothing for Tycho-only entries). Positions are tangent-plane offsets
(alpha*, delta) in mas from any fixed reference near the star.

Transit lists: for Hipparcos entries, the star's own Hipparcos scan records (one row per orbit, w = number of field
transits in that orbit); for any other position, `passes()` predicts them from the per-orbit scan-circle table
(orbits.parquet), reconstructed from the scan records of all 117,950 Hipparcos stars.
"""
import numpy as np

HIP_EPOCH = 1991.25
JD_HIP = 2448349.0625          # J1991.25 (TT/TCB as in the Hipparcos epochs)


def unitvec(ra_deg, dec_deg):
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)


def local_axes(ra_deg, dec_deg):
    """East (alpha*) and north (delta) unit vectors at (ra, dec)."""
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    ea = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    ed = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], -1)
    return ea, ed


def parallax_vectors(ra_deg, dec_deg, earth_xyz):
    """Displacement (alpha*, delta) per unit parallax at each epoch; earth_xyz (K,3) barycentric Earth position [au].
    Returns (K,2): position(t) = barycentric position + parallax x this."""
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    X, Y, Z = earth_xyz[:, 0], earth_xyz[:, 1], earth_xyz[:, 2]
    pa = X * np.sin(a) - Y * np.cos(a)
    pd = X * np.cos(a) * np.sin(d) + Y * np.sin(a) * np.sin(d) - Z * np.cos(d)
    return np.stack([pa, pd], -1)


def weights(cpsi, spsi, w, r):
    """W_k (K,2,2) and N (2,2) of the position-only estimator. cpsi, spsi: along-scan direction; w: transit weights;
    r: across-scan / along-scan information ratio of one transit."""
    u = np.stack([cpsi, spsi], -1); v = np.stack([-spsi, cpsi], -1)
    M = w[:, None, None] * (u[:, :, None] * u[:, None, :] + r * v[:, :, None] * v[:, None, :])
    N = M.sum(0)
    return np.linalg.solve(N, M.transpose(1, 0, 2).reshape(2, -1)).reshape(2, len(w), 2).transpose(1, 0, 2), N


def predict(W, y):
    """x_T = sum_k W_k y_k ; W (K,2,2), y (K,2) -> (2,)"""
    return np.einsum("kij,kj->i", W, y)


def design_summary(t, W, P):
    """Quantities implied by the design: epoch matrix E = sum W_k t_k (2x2; its diagonal is the mean epoch per coordinate
    when the off-diagonal is small), leak vector b = sum W_k P_k (position displacement per unit parallax not removed),
    and the epoch spread S = sum W_k (t_k - E)^2 diagonal (second moment, years^2)."""
    E = np.einsum("kij,k->ij", W, t)
    b = np.einsum("kij,kj->i", W, P)
    return E, b


# ---------------------------------------------------------------- transit prediction from the orbit table
def passes(ra_deg, dec_deg, orb, h_deg=None, fill=None):
    """Predicted scan passes of a sky position (one row per Hipparcos orbit that crossed it).
    orb: dict of arrays from orbits.parquet (columns described in SPEC.md); h_deg: half width of the field across scan
    (default orb's attribute); returns dict(iorb, epoch, cpsi, spsi, w) with w = expected number of field transits.

    In orbit j the scan-circle pole moves along z(lam) = normalise(m_j + lam e_j), lam in [lam_lo_j, lam_hi_j] (radians);
    a star s is in the field while |s . z(lam)| < sin(h). Expected field transits = rate_j x (length of that lam interval),
    rate_j = field transits per radian of pole motion per star (fitted, column rate). Along-scan direction at the star
    u = z x s (Hipparcos convention: psi measured from east (alpha*) towards north)."""
    h = np.sin(np.radians(orb["h_deg"] if h_deg is None else h_deg))
    s = unitvec(ra_deg, dec_deg)
    m = np.stack([orb["mx"], orb["my"], orb["mz"]], -1); e = np.stack([orb["ex"], orb["ey"], orb["ez"]], -1)
    g0 = m @ s; g1 = e @ s
    # |g0 + lam g1| < h  (normalisation of z ignored: |lam| < 0.03)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (-h - g0) / g1; b = (h - g0) / g1
    lo = np.minimum(a, b); hi = np.maximum(a, b)
    flat = np.abs(g1) < 1e-12; lo[flat] = np.where(np.abs(g0[flat]) < h, -np.inf, np.inf); hi[flat] = np.where(np.abs(g0[flat]) < h, np.inf, -np.inf)
    ov = np.clip(np.minimum(hi, orb["lam_hi"]) - np.maximum(lo, orb["lam_lo"]), 0, None)
    k = ov > 0
    lam = np.clip(-g0[k] / np.where(flat[k], 1, g1[k]), orb["lam_lo"][k], orb["lam_hi"][k])
    z = m[k] + lam[:, None] * e[k]; z /= np.linalg.norm(z, axis=1)[:, None]
    u = np.cross(z, s); u /= np.linalg.norm(u, axis=1)[:, None]
    ea, ed = local_axes(ra_deg, dec_deg)
    return dict(iorb=orb["iorb"][k], epoch=orb["epoch"][k], cpsi=u @ ea, spsi=u @ ed, w=orb["rate"][k] * ov[k],
                earth=np.stack([orb["earth_x"][k], orb["earth_y"][k], orb["earth_z"][k]], -1))


def load_orbits(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    d = {c: t.column(c).to_numpy() for c in t.column_names}
    md = t.schema.metadata or {}
    d["h_deg"] = float(md.get(b"h_deg", b"0.45"))
    return d

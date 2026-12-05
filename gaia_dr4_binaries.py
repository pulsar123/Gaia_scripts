#!/usr/bin/env python3
"""
Find resolved binary stars from the Gaia DR4 archive and write
  1) a Siril annotation CSV   (columns: name, ra, dec)
  2) a detailed CSV           (source_id_primary, source_id_secondary,
                               g_primary, g_secondary, separation_arcsec)

Search area, either
  * a cone:      --ra (hours) --dec (degrees) --radius (degrees), or
  * a FITS image: --fits image.fits  -> the polygon through the four image
    corners. If the header has no valid celestial WCS, the image is plate
    solved first with the ASTAP command-line solver (path: ASTAP_PATH below
    or --astap), using  -update  so the solution is written into the FITS
    header (the file is modified in place).

Step 1  search area + separation range  -> gaiadr4.nss_resolved_pair
Step 2  G magnitudes of both stars -> gaiadr4.gaia_source  (filtered server side
        on the magnitude range; the |G1 - G2| cut is applied locally)

Speed / timeout precautions
  * every query runs as an asynchronous TAP job (no sync-mode 60 s limit),
    with automatic retries;
  * step 1 is pre-filtered on source_id ranges derived from the HEALPix
    index that Gaia encodes in every source_id (an indexed primary key), so
    the server never scans the whole 22.8M-row pair table;
  * step 2 only looks up source_ids by primary key, in chunks, and lets the
    server drop stars outside the magnitude range before sending anything.

Column names of nss_resolved_pair are read from the archive's own table
metadata at run time (use --show-columns to inspect them); every detected
column can be overridden on the command line.

Example
  python gaia_dr4_binaries.py --ra "05h35m17.3s" --dec "-05d23m28s" \
      --radius 1.0 --sep-min 1 --sep-max 10 \
      --gmin 6 --gmax 13 --dmag-max 2 --out orion_binaries

  python gaia_dr4_binaries.py --fits M42_stack.fits \
      --sep-min 1 --sep-max 10 --gmin 6 --gmax 13 --dmag-max 2 --out m42

Requirements:  pip install astroquery astropy numpy
Optional (faster step 1): pip install astropy-healpix
"""

import argparse
import csv
import math
import os
import re
import shlex
import subprocess
import sys
import time

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astroquery.gaia import Gaia
import warnings

# ---- ASTAP command-line solver ---------------------------------------------
# Edit this to point at your ASTAP executable (GUI 'astap' or 'astap_cli').
#   Windows: r"C:\Program Files\astap\astap_cli.exe"
#   macOS:   "/Applications/ASTAP.app/Contents/MacOS/astap"
#   Linux:   "/opt/astap/astap_cli"
ASTAP_PATH = "/cygdrive/c/Program Files/astap/astap_cli.exe"
ASTAP_TIMEOUT = 600          # seconds

SCHEMA = "gaiadr4"
PAIR_TABLE = f"{SCHEMA}.nss_resolved_pair"
SOURCE_TABLE = f"{SCHEMA}.gaia_source"

# Gaia source_id = HEALPix level-12 (nested) index * 2**35 + running number
SID_PER_L12_PIX = 2 ** 35
MAX_SID_RANGES = 48          # keep the WHERE clause short
ID_CHUNK = 1000              # source_ids per IN (...) list in step 2


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def log(msg):
    print(msg, file=sys.stderr, flush=True)


def parse_center(ra_txt, dec_txt):
    """RA in hours (e.g. '05h35m17.3s', '05:35:17.3', '05 35 17.3', '5.588'),
    Dec in degrees (e.g. '-05d23m28s', '-05:23:28', '-5.391')."""
    c = SkyCoord(ra_txt, dec_txt, unit=(u.hourangle, u.deg), frame="icrs")
    return c.ra.deg, c.dec.deg


def run_query(adql, label, retries=3):
    """Run an ADQL query as an async job, retrying on transient failures."""
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            job = Gaia.launch_job_async(adql, verbose=False)
            tab = job.get_results()
            log(f"  [{label}] {len(tab)} rows in {time.time() - t0:.1f} s")
            return tab
        except Exception as exc:  # network hiccups, 5xx, job errors
            if attempt == retries:
                log(f"  [{label}] failed. Query was:\n{adql}")
                raise
            wait = 10 * attempt
            log(f"  [{label}] attempt {attempt} failed ({exc}); retry in {wait} s")
            time.sleep(wait)


def sig3(x):
    """Format a positive number with exactly 3 significant digits, no exponent."""
    if x is None or not np.isfinite(x) or x <= 0:
        return "nan"
    r = float(f"{x:.3g}")
    decimals = max(0, 2 - int(math.floor(math.log10(r))))
    return f"{r:.{decimals}f}"


# ----------------------------------------------------------------------------
# column discovery on nss_resolved_pair
# ----------------------------------------------------------------------------
def table_columns(table):
    meta = Gaia.load_table(table)
    return [(c.name.lower(), (c.unit or "").strip(), (c.description or ""))
            for c in meta.columns]


def detect_columns(cols, args):
    names = [c[0] for c in cols]
    units = {c[0]: c[1] for c in cols}

    def pick(override, candidates, pattern=None, exclude=None):
        if override:
            if override.lower() not in names:
                sys.exit(f"Column '{override}' not in {PAIR_TABLE}. "
                         f"Available: {', '.join(names)}")
            return override.lower()
        for cand in candidates:
            if cand in names:
                return cand
        if pattern:
            for n in names:
                if re.search(pattern, n) and not (exclude and re.search(exclude, n)):
                    return n
        return None

    prim = pick(args.col_primary,
                ["source_id", "source_id_primary", "primary_source_id", "source_id_1"],
                r"source_id", r"secondary|_2$|companion")
    sec = pick(args.col_secondary,
               ["source_id_secondary", "secondary_source_id", "source_id_2",
                "companion_source_id"],
               r"(secondary|companion).*source_id|source_id.*(secondary|_2$)")
    ra = pick(args.col_ra, ["ra", "ra_primary"])
    dec = pick(args.col_dec, ["dec", "dec_primary"])
    sep = pick(args.col_sep,
               ["separation", "sep", "rho", "angular_separation", "separation_arcsec",
                "separation_mas"],
               r"(^|_)(sep|separation|rho)(_|$)", r"error|_err|corr|sig")

    if not prim or not sec:
        sys.exit("Could not identify the primary/secondary source_id columns of "
                 f"{PAIR_TABLE}. Run with --show-columns and pass "
                 "--col-primary / --col-secondary.")

    # separation unit -> factor to convert column value into arcsec
    unit = (args.sep_unit or units.get(sep, "") or "").lower() if sep else ""
    if unit in ("mas", "milliarcsec", "milliarcsecond"):
        sep_to_arcsec = 1e-3
    elif unit in ("deg", "degree", "degrees"):
        sep_to_arcsec = 3600.0
    elif unit in ("arcsec", "arcsecond", "\"", "asec", ""):
        sep_to_arcsec = 1.0 if not (sep and sep.endswith("_mas")) else 1e-3
    else:
        sys.exit(f"Unknown unit '{unit}' for separation column '{sep}'; "
                 "pass --sep-unit arcsec|mas|deg")

    return dict(prim=prim, sec=sec, ra=ra, dec=dec, sep=sep,
                sep_to_arcsec=sep_to_arcsec, sep_unit=unit or "arcsec")


# ----------------------------------------------------------------------------
# FITS image: WCS, ASTAP plate solving, corner polygon
# ----------------------------------------------------------------------------
def image_hdu_index(path):
    """Index of the first HDU holding a >= 2-D image (handles .fz files)."""
    with fits.open(path) as hdul:
        for i, h in enumerate(hdul):
            if h.is_image and h.header.get("NAXIS", 0) >= 2:
                return i
    sys.exit(f"No 2-D image found in {path}")


def read_wcs(path):
    """Return (WCS, nx, ny) if the image has a usable celestial WCS, else None."""
    idx = image_hdu_index(path)
    with fits.open(path) as hdul:
        hdr = hdul[idx].header
    nx, ny = hdr.get("ZNAXIS1", hdr["NAXIS1"]), hdr.get("ZNAXIS2", hdr["NAXIS2"])
    if not str(hdr.get("CTYPE1", "")).upper().startswith("RA"):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        try:
            w = WCS(hdr, naxis=2)
        except Exception:
            return None
    if not w.has_celestial:
        return None
    try:   # degenerate matrices (e.g. CDELT=0) make this fail
        ra, dec = w.all_pix2world([[nx / 2, ny / 2]], 1)[0]
        if not (np.isfinite(ra) and np.isfinite(dec)):
            return None
        if np.linalg.det(w.pixel_scale_matrix) == 0:
            return None
    except Exception:
        return None
    return w, int(nx), int(ny)


def astap_solve(path, astap, extra_args):
    """Plate solve `path` with ASTAP, writing the solution into its header."""
    if not (os.path.isfile(astap) and os.access(astap, os.X_OK)):
        sys.exit(f"ASTAP executable not found or not executable: {astap}\n"
                 "Set ASTAP_PATH at the top of this script or pass --astap.")
    # The file name is passed exactly as given (not made absolute): ASTAP may be
    # a Windows binary called from WSL, which would not understand /home/... or
    # /mnt/c/... paths, while a relative name resolves fine in the shared cwd.
    cmd = [astap, "-f", path, "-update"] + extra_args
    log("  running: " + " ".join(shlex.quote(c) for c in cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=ASTAP_TIMEOUT)
    except subprocess.TimeoutExpired:
        sys.exit(f"ASTAP did not finish within {ASTAP_TIMEOUT} s")
    out = (proc.stdout + proc.stderr).strip()
    if out:
        log("  ASTAP: " + out.replace("\n", "\n  ASTAP: "))
    if proc.returncode != 0:
        sys.exit(f"ASTAP failed to solve {path} (exit code {proc.returncode}). "
                 "Try --astap-args '-r 180 -fov 0' for a blind solve, or give "
                 "the field height with -fov.")


def fits_search_area(path, args):
    """Solve if needed; return (corners [(ra,dec)x4], centre (ra,dec), radius_deg)."""
    if not os.path.isfile(path):
        sys.exit(f"FITS file not found: {path}")
    sol = None if args.force_solve else read_wcs(path)
    if sol is None:
        if args.no_solve:
            sys.exit(f"{path} has no valid celestial WCS and --no-solve was given")
        log(f"{path}: {'re-solving' if args.force_solve else 'no valid WCS'}"
            " -> plate solving with ASTAP")
        astap_solve(path, args.astap, shlex.split(args.astap_args or ""))
        sol = read_wcs(path)
        if sol is None:
            sys.exit("ASTAP reported success but no valid WCS was found in the header")
    else:
        log(f"{path}: already plate solved")
    w, nx, ny = sol

    # Outer pixel edges (FITS 1-based: pixel centres 1..N, edges 0.5..N+0.5),
    # in order around the image so they form a proper polygon.
    pix = np.array([[0.5, 0.5], [nx + 0.5, 0.5],
                    [nx + 0.5, ny + 0.5], [0.5, ny + 0.5]])
    corners = [tuple(map(float, c)) for c in w.all_pix2world(pix, 1)]
    cra, cdec = map(float, w.all_pix2world([[(nx + 1) / 2, (ny + 1) / 2]], 1)[0])
    centre = SkyCoord(cra * u.deg, cdec * u.deg)
    radius = max(centre.separation(SkyCoord(r * u.deg, d * u.deg)).deg
                 for r, d in corners)
    for k, (r, d) in enumerate(corners, 1):
        log(f"  corner {k}: RA={r:.6f} Dec={d:.6f}")
    log(f"  image {nx}x{ny} px, centre RA={cra:.6f} Dec={cdec:.6f}, "
        f"circumscribed radius {radius:.4f} deg")
    return corners, (cra, cdec), radius


# ----------------------------------------------------------------------------
# HEALPix -> source_id range pre-filter
# ----------------------------------------------------------------------------
def source_id_ranges(ra0, dec0, radius_deg):
    """List of (lo, hi) source_id ranges covering the cone, or None."""
    try:
        from astropy_healpix import HEALPix
    except ImportError:
        log("  astropy-healpix not installed: skipping source_id pre-filter "
            "(pip install astropy-healpix for faster queries)")
        return None
    if radius_deg > 30:
        return None  # pre-filter brings little for huge cones

    # Start at the level where a pixel is ~ radius/4, go coarser if too many ranges.
    level = 12
    while level > 0 and HEALPix(nside=2 ** level).pixel_resolution.to_value(u.deg) < radius_deg / 4:
        level -= 1
    pad = radius_deg + 2.0 / 3600  # small margin for sources near the edge

    for lev in range(level, -1, -1):
        hp = HEALPix(nside=2 ** lev, order="nested", frame="icrs")
        pix = np.unique(hp.cone_search_lonlat(ra0 * u.deg, dec0 * u.deg, pad * u.deg))
        # merge consecutive pixel numbers into ranges
        ranges = []
        start = prev = int(pix[0])
        for p in pix[1:]:
            p = int(p)
            if p != prev + 1:
                ranges.append((start, prev))
                start = p
            prev = p
        ranges.append((start, prev))
        if len(ranges) <= MAX_SID_RANGES:
            scale = SID_PER_L12_PIX * 4 ** (12 - lev)
            return [(a * scale, (b + 1) * scale - 1) for a, b in ranges]
    return None


# ----------------------------------------------------------------------------
# step 1: pairs in the cone with separation in range
# ----------------------------------------------------------------------------
def query_pairs(c, ra0, dec0, radius, sep_min, sep_max, use_healpix=True,
                polygon=None):
    """ra0/dec0/radius: search cone, or the circle circumscribing `polygon`
    (list of (ra, dec) vertices) when one is given; the circle then only
    feeds the source_id pre-filter and the polygon is the exact region."""
    if polygon:
        region = "POLYGON('ICRS', " + ", ".join(
            f"{r:.8f}, {d:.8f}" for r, d in polygon) + ")"
    else:
        region = f"CIRCLE('ICRS', {ra0:.8f}, {dec0:.8f}, {radius:.8f})"
    circle = region
    where = []

    if c["sep"]:
        lo = sep_min / c["sep_to_arcsec"]
        hi = sep_max / c["sep_to_arcsec"]
        where.append(f"p.{c['sep']} BETWEEN {lo!r} AND {hi!r}")

    ranges = source_id_ranges(ra0, dec0, radius) if use_healpix else None
    if ranges:
        where.append("(" + " OR ".join(
            f"p.{c['prim']} BETWEEN {a} AND {b}" for a, b in ranges) + ")")
        log(f"  source_id pre-filter: {len(ranges)} range(s)")

    sep_sel = f", p.{c['sep']} AS sep_raw" if c["sep"] else ""

    if c["ra"] and c["dec"]:
        # positions are in the pair table itself
        where.append(f"1 = CONTAINS(POINT('ICRS', p.{c['ra']}, p.{c['dec']}), {circle})")
        adql = (f"SELECT p.{c['prim']} AS sid1, p.{c['sec']} AS sid2, "
                f"p.{c['ra']} AS ra, p.{c['dec']} AS dec{sep_sel} "
                f"FROM {PAIR_TABLE} AS p WHERE " + " AND ".join(where))
    else:
        # take primary position from gaia_source (spatially indexed)
        where.append(f"1 = CONTAINS(POINT('ICRS', g.ra, g.dec), {circle})")
        adql = (f"SELECT p.{c['prim']} AS sid1, p.{c['sec']} AS sid2, "
                f"g.ra AS ra, g.dec AS dec{sep_sel} "
                f"FROM {PAIR_TABLE} AS p JOIN {SOURCE_TABLE} AS g "
                f"ON g.source_id = p.{c['prim']} WHERE " + " AND ".join(where))

    tab = run_query(adql, "step 1: pairs")
    out = []
    seen = set()
    for row in tab:
        s1, s2 = int(row["sid1"]), int(row["sid2"])
        if (s1, s2) in seen:      # a pair can have several solution rows
            continue
        seen.add((s1, s2))
        sep = float(row["sep_raw"]) * c["sep_to_arcsec"] if c["sep"] else np.nan
        out.append(dict(sid1=s1, sid2=s2, ra=float(row["ra"]),
                        dec=float(row["dec"]), sep=sep))
    return out


# ----------------------------------------------------------------------------
# step 2: G magnitudes
# ----------------------------------------------------------------------------
def query_mags(source_ids, gmin, gmax, need_pos=False):
    """Return {source_id: (G, ra, dec)} for ids with gmin <= G <= gmax."""
    ids = sorted(set(source_ids))
    result = {}
    nchunks = (len(ids) + ID_CHUNK - 1) // ID_CHUNK
    for k in range(nchunks):
        chunk = ids[k * ID_CHUNK:(k + 1) * ID_CHUNK]
        adql = (f"SELECT source_id, phot_g_mean_mag"
                f"{', ra, dec' if need_pos else ''} "
                f"FROM {SOURCE_TABLE} "
                f"WHERE source_id IN ({','.join(map(str, chunk))}) "
                f"AND phot_g_mean_mag BETWEEN {gmin!r} AND {gmax!r}")
        tab = run_query(adql, f"step 2: magnitudes {k + 1}/{nchunks}")
        for row in tab:
            result[int(row["source_id"])] = (
                float(row["phot_g_mean_mag"]),
                float(row["ra"]) if need_pos else None,
                float(row["dec"]) if need_pos else None)
    return result


def angsep_arcsec(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    h = (np.sin((d2 - d1) / 2) ** 2
         + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2)
    return float(np.degrees(2 * np.arcsin(np.sqrt(h))) * 3600)


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------
def write_outputs(rows, prefix):
    siril = f"{prefix}_siril.csv"
    detail = f"{prefix}_detailed.csv"
    with open(siril, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "ra", "dec"])
        for r in rows:
            w.writerow([sig3(r["sep"]), f"{r['ra']:.7f}", f"{r['dec']:.7f}"])
    with open(detail, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_id_primary", "source_id_secondary",
                    "g_primary", "g_secondary", "separation_arcsec"])
        for r in rows:
            w.writerow([r["sid1"], r["sid2"], f"{r['g1']:.4f}",
                        f"{r['g2']:.4f}", f"{r['sep']:.4f}"])
    return siril, detail


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Resolved binaries from Gaia DR4 -> Siril annotation CSV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ra", help="cone centre RA, in HOURS (e.g. 05h35m17.3s, 05:35:17.3)")
    ap.add_argument("--dec", help="cone centre Dec, in DEGREES (e.g. -05d23m28s, -05:23:28)")
    ap.add_argument("--radius", type=float, help="cone radius [deg]")
    ap.add_argument("--sep-min", type=float, default=0.0, help="min separation [arcsec]")
    ap.add_argument("--sep-max", type=float, default=60.0, help="max separation [arcsec]")
    ap.add_argument("--gmin", type=float, default=-5.0, help="brightest allowed G [mag]")
    ap.add_argument("--gmax", type=float, default=21.0, help="faintest allowed G [mag]")
    ap.add_argument("--dmag-max", type=float, default=99.0,
                    help="keep pairs with |G1 - G2| < this value [mag]")
    ap.add_argument("--out", default="gaia_binaries", help="output file prefix")
    ap.add_argument("--no-healpix-prefilter", action="store_true",
                    help="disable the source_id range pre-filter in step 1")
    ap.add_argument("--show-columns", action="store_true",
                    help=f"list the columns of {PAIR_TABLE} and exit")
    f = ap.add_argument_group("FITS image as search area (instead of --ra/--dec/--radius)")
    f.add_argument("--fits", help="FITS image; its four corners define the search area")
    f.add_argument("--astap", default=ASTAP_PATH, help="ASTAP executable")
    f.add_argument("--astap-args", default="",
                   help="extra ASTAP options, e.g. \"-r 30 -fov 1.2 -z 0\" "
                        "(use -r 180 -fov 0 for a blind solve)")
    f.add_argument("--force-solve", action="store_true",
                   help="plate solve with ASTAP even if the header already has a WCS")
    f.add_argument("--no-solve", action="store_true",
                   help="never run ASTAP; fail if the image is not plate solved")
    g = ap.add_argument_group("column overrides for nss_resolved_pair")
    g.add_argument("--col-primary")
    g.add_argument("--col-secondary")
    g.add_argument("--col-ra")
    g.add_argument("--col-dec")
    g.add_argument("--col-sep")
    g.add_argument("--sep-unit", help="arcsec | mas | deg (default: from metadata)")
    # allow negative values such as  --dec -05:23:28  (argparse would take them
    # for options): glue them to their flag as  --dec=-05:23:28
    argv = list(sys.argv[1:] if argv is None else argv)
    fixed, i = [], 0
    while i < len(argv):
        if argv[i] in ("--ra", "--dec") and i + 1 < len(argv) \
                and argv[i + 1].startswith("-"):
            fixed.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            fixed.append(argv[i])
            i += 1
    args = ap.parse_args(fixed)

    Gaia.ROW_LIMIT = -1

    if args.show_columns:
        for n, unit, desc in table_columns(PAIR_TABLE):
            print(f"{n:40s} {unit:10s} {desc[:90]}")
        return
    cone_given = any(v is not None for v in (args.ra, args.dec, args.radius))
    if args.fits and cone_given:
        ap.error("use either --fits or --ra/--dec/--radius, not both")
    if not args.fits and (args.ra is None or args.dec is None or args.radius is None):
        ap.error("give --fits, or all of --ra, --dec and --radius")
    if args.force_solve and args.no_solve:
        ap.error("--force-solve and --no-solve are mutually exclusive")
    if args.sep_min > args.sep_max or args.gmin > args.gmax:
        ap.error("min values must not exceed max values")

    # search area (FITS handled first, so solve problems show up before any query)
    polygon = None
    if args.fits:
        polygon, (ra0, dec0), radius = fits_search_area(args.fits, args)
    else:
        ra0, dec0 = parse_center(args.ra, args.dec)
        radius = args.radius
        log(f"Cone centre RA={ra0:.6f} deg, Dec={dec0:.6f} deg, radius={radius} deg")

    c = detect_columns(table_columns(PAIR_TABLE), args)
    log("Using nss_resolved_pair columns: "
        f"primary={c['prim']}, secondary={c['sec']}, ra={c['ra']}, dec={c['dec']}, "
        f"separation={c['sep']} [{c['sep_unit']}]")
    if not c["sep"]:
        log("  no separation column found: separation will be computed from "
            "gaia_source positions")

    # ---- step 1
    pairs = query_pairs(c, ra0, dec0, radius, args.sep_min, args.sep_max,
                        use_healpix=not args.no_healpix_prefilter,
                        polygon=polygon)
    log(f"Step 1: {len(pairs)} resolved pairs in the "
        f"{'image footprint' if polygon else 'cone'}")
    if not pairs:
        write_outputs([], args.out)
        log("Nothing found; empty output files written.")
        return

    # ---- step 2
    need_pos = not c["sep"]
    mags = query_mags([p["sid1"] for p in pairs] + [p["sid2"] for p in pairs],
                      args.gmin, args.gmax, need_pos=need_pos)

    kept = []
    for p in pairs:
        if p["sid1"] not in mags or p["sid2"] not in mags:
            continue  # a component is outside the magnitude range (or has no G)
        g1, ra1, de1 = mags[p["sid1"]]
        g2, ra2, de2 = mags[p["sid2"]]
        if need_pos:
            p["sep"] = angsep_arcsec(ra1, de1, ra2, de2)
            if not (args.sep_min <= p["sep"] <= args.sep_max):
                continue
        if abs(g1 - g2) < args.dmag_max:
            kept.append(dict(p, g1=g1, g2=g2))

    kept.sort(key=lambda r: r["sep"])
    siril, detail = write_outputs(kept, args.out)
    log(f"Step 2: {len(kept)} pairs pass the magnitude cuts")
    log(f"Wrote {siril} and {detail}")


if __name__ == "__main__":
    main()

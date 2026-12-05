#!/usr/bin/env python3
"""
Find all Gaia DR4 stars within a G-magnitude range in a sky area and write a
Siril annotation CSV with the columns  ra, dec, name  (name = G magnitude,
rounded to 0.001 mag).

Search area, either
  * a cone:      --ra (hours) --dec (degrees) --radius (degrees), or
  * a FITS image: --fits image.fits  -> the polygon through the four image
    corners. If the header has no valid celestial WCS, the image is plate
    solved first with the ASTAP command-line solver (path: ASTAP_PATH below
    or --astap), using  -update  so the solution is written into the FITS
    header (the file is modified in place). The file name is passed to ASTAP
    exactly as given, so a Windows ASTAP can be used from WSL.

Speed / timeout precautions
  * queries run as asynchronous TAP jobs (no sync-mode 60 s limit), with
    automatic retries;
  * the area is turned into source_id ranges (Gaia encodes a HEALPix index in
    every source_id, an indexed primary key) and the search is split into
    several small jobs, one per group of ranges, so a large or dense field
    never becomes one huge job;
  * the magnitude cut is applied on the server, only ra, dec and G are sent.

Examples
  python gaia_dr4_stars.py --ra "05h35m17.3s" --dec "-05d23m28s" \
      --radius 0.5 --gmin 6 --gmax 14 --out orion_stars

  python gaia_dr4_stars.py --fits M42_stack.fits --gmin 6 --gmax 14 --out m42

Requirements:  pip install astroquery astropy numpy
Optional (faster, split queries): pip install astropy-healpix
"""

import argparse
import csv
import os
import shlex
import subprocess
import sys
import time
import warnings

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astroquery.gaia import Gaia

# ---- ASTAP command-line solver ---------------------------------------------
# Edit this to point at your ASTAP executable (GUI 'astap' or 'astap_cli').
#   Windows binary used from WSL: "/mnt/c/Program Files/astap/astap_cli.exe"
#   macOS:   "/Applications/ASTAP.app/Contents/MacOS/astap"
#   Linux:   "/opt/astap/astap_cli"
ASTAP_PATH = "/cygdrive/c/Program Files/astap/astap_cli.exe"
ASTAP_TIMEOUT = 600          # seconds

SOURCE_TABLE = "gaiadr4.gaia_source"

# Gaia source_id = HEALPix level-12 (nested) index * 2**35 + running number
SID_PER_L12_PIX = 2 ** 35
MAX_SID_RANGES = 48          # total source_id ranges covering the area
RANGES_PER_QUERY = 8         # ranges per async job (splits big fields)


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
# star query
# ----------------------------------------------------------------------------
def query_stars(ra0, dec0, radius, gmin, gmax, use_healpix=True, polygon=None):
    """Stars with gmin <= G <= gmax in the cone (ra0, dec0, radius), or in
    `polygon` (list of (ra, dec)) when given; the circle around the polygon is
    then only used to build the source_id ranges. Returns (ra, dec, G) arrays."""
    if polygon:
        region = "POLYGON('ICRS', " + ", ".join(
            f"{r:.8f}, {d:.8f}" for r, d in polygon) + ")"
    else:
        region = f"CIRCLE('ICRS', {ra0:.8f}, {dec0:.8f}, {radius:.8f})"
    base = (f"SELECT source_id, ra, dec, phot_g_mean_mag FROM {SOURCE_TABLE} "
            f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), {region}) "
            f"AND phot_g_mean_mag BETWEEN {gmin!r} AND {gmax!r}")

    ranges = source_id_ranges(ra0, dec0, radius) if use_healpix else None
    if ranges:
        batches = [ranges[i:i + RANGES_PER_QUERY]
                   for i in range(0, len(ranges), RANGES_PER_QUERY)]
        log(f"  {len(ranges)} source_id range(s) -> {len(batches)} query job(s)")
        queries = [base + " AND (" + " OR ".join(
            f"source_id BETWEEN {a} AND {b}" for a, b in batch) + ")"
            for batch in batches]
    else:
        queries = [base]

    seen, ra, dec, mag = set(), [], [], []
    for k, q in enumerate(queries, 1):
        tab = run_query(q, f"stars {k}/{len(queries)}")
        for row in tab:
            sid = int(row["source_id"])
            if sid in seen:   # ranges are disjoint, but be safe
                continue
            seen.add(sid)
            ra.append(float(row["ra"]))
            dec.append(float(row["dec"]))
            mag.append(float(row["phot_g_mean_mag"]))
    return np.array(ra), np.array(dec), np.array(mag)


def write_siril(path, ra, dec, mag):
    order = np.argsort(mag)              # brightest first
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ra", "dec", "name"])
        for i in order:
            w.writerow([f"{ra[i]:.7f}", f"{dec[i]:.7f}", f"{mag[i]:.3f}"])


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Gaia DR4 stars in a G-magnitude range -> Siril annotation CSV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ra", help="cone centre RA, in HOURS (e.g. 05h35m17.3s, 05:35:17.3)")
    ap.add_argument("--dec", help="cone centre Dec, in DEGREES (e.g. -05d23m28s, -05:23:28)")
    ap.add_argument("--radius", type=float, help="cone radius [deg]")
    ap.add_argument("--gmin", type=float, required=True, help="brightest G [mag]")
    ap.add_argument("--gmax", type=float, required=True, help="faintest G [mag]")
    ap.add_argument("--out", default="gaia_stars",
                    help="output file prefix (writes <prefix>_siril.csv)")
    ap.add_argument("--no-healpix-prefilter", action="store_true",
                    help="single query without source_id ranges")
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

    # allow negative values such as  --dec -05:23:28  (argparse would take them
    # for options): glue them to their flag as  --dec=-05:23:28
    argv = list(sys.argv[1:] if argv is None else argv)
    fixed, i = [], 0
    while i < len(argv):
        if argv[i] in ("--ra", "--dec", "--gmin", "--gmax") and i + 1 < len(argv) \
                and argv[i + 1].startswith("-"):
            fixed.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            fixed.append(argv[i])
            i += 1
    args = ap.parse_args(fixed)

    cone_given = any(v is not None for v in (args.ra, args.dec, args.radius))
    if args.fits and cone_given:
        ap.error("use either --fits or --ra/--dec/--radius, not both")
    if not args.fits and (args.ra is None or args.dec is None or args.radius is None):
        ap.error("give --fits, or all of --ra, --dec and --radius")
    if args.force_solve and args.no_solve:
        ap.error("--force-solve and --no-solve are mutually exclusive")
    if args.gmin > args.gmax:
        ap.error("--gmin must not exceed --gmax")

    Gaia.ROW_LIMIT = -1

    polygon = None
    if args.fits:
        polygon, (ra0, dec0), radius = fits_search_area(args.fits, args)
    else:
        ra0, dec0 = parse_center(args.ra, args.dec)
        radius = args.radius
        log(f"Cone centre RA={ra0:.6f} deg, Dec={dec0:.6f} deg, radius={radius} deg")

    ra, dec, mag = query_stars(ra0, dec0, radius, args.gmin, args.gmax,
                               use_healpix=not args.no_healpix_prefilter,
                               polygon=polygon)
    out = f"{args.out}_siril.csv"
    write_siril(out, ra, dec, mag)
    log(f"{len(mag)} stars with {args.gmin} <= G <= {args.gmax} "
        f"in the {'image footprint' if polygon else 'cone'}; wrote {out}")


if __name__ == "__main__":
    main()

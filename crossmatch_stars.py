#!/usr/bin/env python3
"""
Cross-match Gaia stars (ground truth, Siril annotation CSV: ra, dec, name=G mag)
with stars detected by ASTAP (CSV: x, y, hdf, snr, flux, ra[0..360], dec[0..360]),
and estimate the limiting magnitude at a given completeness.

Coordinate columns are found by name: 'ra' / 'dec', or names that start with
'ra[' / 'dec[' such as ASTAP's 'ra[0..360]' and 'dec[0..360]'. All are degrees.

Matching (greedy, in the order of the Gaia file):
  for each Gaia star, find the closest ASTAP star that has not been used yet;
  if its angular distance is < --max-dist arcsec, it is accepted and masked
  out so it cannot be matched again.

Output CSV (sorted numerically by magnitude, brightest first):
  ra, dec, name, x, y, hdf, snr, flux, ra[0..360], dec[0..360], dist_arcsec
  (ASTAP columns keep their original names; they and dist_arcsec are "" when
  a Gaia star has no match)

Limiting magnitude (main result): the Gaia stars are split into magnitude bins
of --bin-width; going faintwards from the brightest bin, the limit is the faint
edge of the last bin whose matched fraction is >= --completeness (bins with
fewer than 10 stars are reported but do not decide the limit). Per bin, the
mean match distance (arcsec) is printed as well.
For reference, the cumulative variant is also printed: the faintest magnitude
at which the matched fraction of all stars down to it is still >= --completeness
(this is inflated by the many well-detected bright stars).

False positives (printed only, no CSV): the ASTAP list is gone through line by
line; for each detection the closest not-yet-used Gaia star within --max-dist
is searched (same greedy matching, roles swapped). Detections without one are
false positives. A false positive has no Gaia magnitude, so it is given one
from its ASTAP flux, G = ZP - 2.5 log10(flux), with ZP calibrated (median,
3-sigma clipped) on the matched detections; matched detections keep the G of
their Gaia star. Detections are binned by G with --bin-width; going
faintwards, the false-positive limiting magnitude is the bright edge of the
first bin (>= 10 detections) whose false-positive fraction exceeds
--false-positive. The Gaia list should go deeper than the image, otherwise
real faint stars missing from it are counted as false positives.

Example
  python crossmatch_stars.py gaia_stars_siril.csv image.csv \
      --max-dist 2.0 --completeness 0.75 --bin-width 0.5 \
      --false-positive 0.05 --out matched.csv

Requirements: numpy (scipy optional: much faster for large lists)
"""

import argparse
import csv
import math
import re
import sys

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:          # brute-force fallback below
    cKDTree = None


# ----------------------------------------------------------------------------
def read_csv(path):
    """Return (header, rows); header names are stripped but otherwise kept as
    in the file. The field delimiter (',', ';' or tab) is detected."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(f, dialect)
        header = [h.strip() for h in next(reader)]
        rows = [[v.strip() for v in r] for r in reader if r and any(v.strip() for v in r)]
    return header, rows


def find_col(header, base, path):
    """Index of column `base` (case-insensitive): exact name first, then a
    name like 'base[...]' or 'base(...)', e.g. 'ra[0..360]'."""
    low = [h.lower() for h in header]
    if base in low:
        return low.index(base)
    for k, h in enumerate(low):
        if re.match(rf"^{base}\s*[\[(]", h):
            return k
    sys.exit(f"{path}: no '{base}' column (columns: {', '.join(header)})")


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def unit_vectors(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack((np.cos(dec) * np.cos(ra),
                            np.cos(dec) * np.sin(ra),
                            np.sin(dec)))


def chord_to_arcsec(chord):
    """Straight-line distance between unit vectors -> angle in arcsec."""
    return np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))) * 3600.0


# ----------------------------------------------------------------------------
def greedy_match(gaia_xyz, astap_xyz, max_dist_arcsec):
    """For each Gaia star (in order) return (index of matched ASTAP star or -1,
    distance in arcsec or nan). Matched ASTAP stars are masked out."""
    n = len(gaia_xyz)
    match = np.full(n, -1, dtype=int)
    dist = np.full(n, np.nan)
    if len(astap_xyz) == 0:
        return match, dist
    used = np.zeros(len(astap_xyz), dtype=bool)
    # chord length equivalent of max_dist (search radius for the tree)
    max_chord = 2.0 * math.sin(math.radians(max_dist_arcsec / 3600.0) / 2.0)
    tree = cKDTree(astap_xyz) if cKDTree is not None else None

    for i, v in enumerate(gaia_xyz):
        if not np.all(np.isfinite(v)):
            continue
        if tree is not None:
            cand = np.asarray(tree.query_ball_point(v, max_chord), dtype=int)
        else:
            cand = np.arange(len(astap_xyz))
        if cand.size == 0:
            continue
        cand = cand[~used[cand]]                 # masked stars are skipped
        if cand.size == 0:
            continue
        d = chord_to_arcsec(np.linalg.norm(astap_xyz[cand] - v, axis=1))
        k = int(np.nanargmin(d)) if np.any(np.isfinite(d)) else -1
        if k >= 0 and d[k] < max_dist_arcsec:   # closest available star
            match[i] = cand[k]
            dist[i] = d[k]
            used[cand[k]] = True
    return match, dist


def limiting_magnitude(mags_sorted, matched_sorted, completeness):
    """Walk the magnitude-sorted list; return (mag, n_stars, fraction) for the
    faintest star at which the cumulative matched fraction is >= completeness,
    or None if it never is."""
    ok = np.isfinite(mags_sorted)
    mags, hit = mags_sorted[ok], matched_sorted[ok]
    if mags.size == 0:
        return None
    frac = np.cumsum(hit) / np.arange(1, mags.size + 1)
    idx = np.nonzero(frac >= completeness)[0]
    if idx.size == 0:
        return None
    j = idx[-1]
    return float(mags[j]), int(j + 1), float(frac[j])


def binned_completeness(mags, matched, dist, width, completeness, min_stars=10):
    """Per magnitude bin: (lo, hi, N, N matched, fraction, mean distance ["]).
    Returns (table rows, limit), where limit is the faint edge of the last bin
    (going faintwards from the brightest) before the first bin with at least
    min_stars stars whose matched fraction drops below completeness."""
    ok = np.isfinite(mags)
    mags, matched, dist = mags[ok], matched[ok], dist[ok]
    if mags.size == 0:
        return [], None
    # integer bin numbers avoid floating-point drift of the edges
    b = np.floor(mags / width + 1e-9).astype(int)
    rows, limit, stopped = [], None, False
    for k in range(b.min(), b.max() + 1):
        sel = b == k
        n = int(sel.sum())
        if n == 0:
            continue
        nm = int(matched[sel].sum())
        frac = nm / n
        mean_d = float(np.mean(dist[sel & matched])) if nm else math.nan
        lo, hi = k * width, (k + 1) * width
        rows.append((lo, hi, n, nm, frac, mean_d))
        if n < min_stars or stopped:
            continue
        if frac >= completeness:
            limit = hi
        else:
            stopped = True
    return rows, limit


def flux_zero_point(g_mag, flux):
    """Robust zero point ZP of  G = ZP - 2.5 log10(flux)  from matched pairs.
    Returns (ZP, scatter [mag], N used) or None."""
    ok = np.isfinite(g_mag) & np.isfinite(flux) & (flux > 0)
    if ok.sum() < 3:
        return None
    zp = g_mag[ok] + 2.5 * np.log10(flux[ok])
    med = float(np.median(zp))
    for _ in range(3):                          # iterative 3-sigma clipping
        sig = 1.4826 * float(np.median(np.abs(zp - med)))
        keep = np.abs(zp - med) <= 3 * max(sig, 1e-3)
        med = float(np.median(zp[keep]))
    sig = 1.4826 * float(np.median(np.abs(zp[keep] - med)))
    return med, sig, int(keep.sum())


def binned_false_positives(mags, is_fp, width, max_fp, min_stars=10):
    """Per magnitude bin of ASTAP detections: (lo, hi, N, N false, fraction).
    Returns (table rows, limit), where limit is the bright edge of the first
    bin (going faintwards, bins with >= min_stars detections) whose false
    positive fraction is larger than max_fp."""
    ok = np.isfinite(mags)
    mags, is_fp = mags[ok], is_fp[ok]
    if mags.size == 0:
        return [], None
    b = np.floor(mags / width + 1e-9).astype(int)
    rows, limit = [], None
    for k in range(b.min(), b.max() + 1):
        sel = b == k
        n = int(sel.sum())
        if n == 0:
            continue
        nf = int(is_fp[sel].sum())
        rows.append((k * width, (k + 1) * width, n, nf, nf / n))
        if limit is None and n >= min_stars and nf / n > max_fp:
            limit = k * width
    return rows, limit


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Cross-match Gaia (Siril CSV) and ASTAP star lists",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("gaia_csv", nargs="?", default="gaia_stars_siril.csv",
                    help="ground-truth CSV with ra, dec, name (= magnitude)")
    ap.add_argument("astap_csv",
                    help="ASTAP CSV with x, y, hdf, snr, flux, ra[0..360], dec[0..360]")
    ap.add_argument("--max-dist", type=float, default=2.0,
                    help="maximum match distance [arcsec]")
    ap.add_argument("--completeness", type=float, default=0.75,
                    help="completeness fraction for the limiting magnitude")
    ap.add_argument("--bin-width", type=float, default=0.5,
                    help="magnitude bin width for the limiting magnitude [mag]")
    ap.add_argument("--false-positive", type=float, default=0.05,
                    help="false-positive fraction per bin that defines the "
                         "false-positive limiting magnitude")
    ap.add_argument("--out", default="crossmatch.csv", help="output CSV file")
    args = ap.parse_args(argv)
    if not 0 <= args.false_positive < 1:
        ap.error("--false-positive must be in [0, 1)")
    if args.max_dist <= 0:
        ap.error("--max-dist must be > 0")
    if not 0 < args.completeness <= 1:
        ap.error("--completeness must be in (0, 1]")
    if args.bin_width <= 0:
        ap.error("--bin-width must be > 0")

    g_head, g_rows = read_csv(args.gaia_csv)
    a_head, a_rows = read_csv(args.astap_csv)
    g_ra, g_dec = find_col(g_head, "ra", args.gaia_csv), find_col(g_head, "dec", args.gaia_csv)
    g_name = find_col(g_head, "name", args.gaia_csv)
    a_ra, a_dec = find_col(a_head, "ra", args.astap_csv), find_col(a_head, "dec", args.astap_csv)
    print(f"ASTAP coordinate columns: '{a_head[a_ra]}', '{a_head[a_dec]}'")

    def col(rows, k):
        return np.array([to_float(r[k]) if k < len(r) else math.nan for r in rows])

    g_xyz = unit_vectors(col(g_rows, g_ra), col(g_rows, g_dec))
    a_xyz = unit_vectors(col(a_rows, a_ra), col(a_rows, a_dec))
    good = np.all(np.isfinite(a_xyz), axis=1)       # ignore ASTAP rows without coords
    a_index = np.nonzero(good)[0]

    m, dist = greedy_match(g_xyz, a_xyz[good], args.max_dist)
    match = np.full(len(g_rows), -1, dtype=int)
    match[m >= 0] = a_index[m[m >= 0]]

    # output columns: all Gaia columns, then ASTAP columns with their original
    # names (a name that clashes with a Gaia column, e.g. a plain 'ra', gets a
    # '1' suffix: ra1)
    g_low = {h.lower() for h in g_head}
    a_out = [h + "1" if h.lower() in g_low else h for h in a_head]
    header = g_head + a_out + ["dist_arcsec"]
    out_rows = []
    for i, row in enumerate(g_rows):
        row = (row + [""] * len(g_head))[:len(g_head)]
        if match[i] >= 0:
            arow = (a_rows[match[i]] + [""] * len(a_head))[:len(a_head)]
            out_rows.append(row + arow + [f"{dist[i]:.3f}"])
        else:
            out_rows.append(row + [""] * len(a_head) + [""])

    # sort numerically by magnitude (non-numeric names go last)
    mag = np.array([to_float(r[g_name]) for r in out_rows])
    order = sorted(range(len(out_rows)),
                   key=lambda k: (not np.isfinite(mag[k]), mag[k] if np.isfinite(mag[k]) else 0))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for k in order:
            w.writerow(out_rows[k])

    n_match = int((match >= 0).sum())
    print(f"Gaia stars: {len(g_rows)}   ASTAP stars: {len(a_rows)}   "
          f"matched: {n_match} (max distance {args.max_dist}\")")
    if n_match:
        d = dist[match >= 0]
        print(f"Match distance: median {np.median(d):.3f}\"  max {d.max():.3f}\"")
    if cKDTree is None:
        print("(scipy not installed: brute-force search was used)")

    # ---- main result: binned completeness
    rows, blim = binned_completeness(mag, match >= 0, dist, args.bin_width,
                                     args.completeness)
    print(f"\nPer {args.bin_width:g} mag bin:")
    print("    G range         N  matched  fraction  mean dist [\"]")
    for a, b, n, k, fr, md in rows:
        mds = f"{md:8.3f}" if np.isfinite(md) else "       -"
        print(f"  {a:6.2f}-{b:6.2f} {n:7d} {k:8d}   {fr:6.1%}   {mds}")
    print()
    if blim is None:
        print(f"LIMITING MAGNITUDE: none - the brightest bin with >= 10 stars "
              f"is already below {args.completeness:.0%} completeness")
    else:
        print(f"LIMITING MAGNITUDE ({args.completeness:.0%} completeness per "
              f"{args.bin_width:g} mag bin): G = {blim:.2f}")

    # ---- for reference: cumulative variant
    res = limiting_magnitude(mag[order], (match >= 0)[order], args.completeness)
    if res is None:
        print(f"(cumulative match fraction never reaches {args.completeness:.0%})")
    else:
        lim, n, frac = res
        print(f"(cumulative variant: G = {lim:.3f}, {n} Gaia stars down to it, "
              f"{frac:.1%} matched - overestimates the depth)")
    print(f"Wrote {args.out}")

    # ======================================================================
    # False positives: go through the ASTAP list, line by line; for each
    # detection find the closest not-yet-used Gaia star within --max-dist
    # (same greedy matching, roles swapped). Unmatched = false positive.
    # ======================================================================
    print("\n" + "=" * 70)
    print("FALSE POSITIVES (ASTAP detections without a Gaia star within "
          f"{args.max_dist}\")")
    g_ok = np.all(np.isfinite(g_xyz), axis=1)
    g_index = np.nonzero(g_ok)[0]
    rm, rdist = greedy_match(a_xyz[good], g_xyz[g_ok], args.max_dist)
    is_fp = rm < 0                                   # per good ASTAP row
    gaia_of = np.full(len(rm), -1, dtype=int)
    gaia_of[~is_fp] = g_index[rm[~is_fp]]

    # A false positive has no Gaia magnitude: estimate one from the ASTAP flux,
    # calibrated on the ASTAP->Gaia matches (G = ZP - 2.5 log10 flux).
    a_flux_col = None
    for k, h in enumerate(a_head):
        if h.strip().lower() == "flux" or re.match(r"^flux\s*[\[(]", h.strip().lower()):
            a_flux_col = k
            break
    det_mag = np.full(len(rm), np.nan)
    det_mag[~is_fp] = mag[gaia_of[~is_fp]]           # true Gaia G for real stars
    est_note = ""
    if a_flux_col is None:
        print("No 'flux' column in the ASTAP file: false positives cannot be "
              "given a magnitude and are only counted in total.")
    else:
        flux = col(a_rows, a_flux_col)[good]
        cal = flux_zero_point(det_mag, flux)
        if cal is None:
            print("Too few matched stars with flux > 0 to calibrate magnitudes.")
        else:
            zp, sig, ncal = cal
            with np.errstate(divide="ignore", invalid="ignore"):
                est = np.where(flux > 0, zp - 2.5 * np.log10(flux), np.nan)
            det_mag[is_fp] = est[is_fp]
            est_note = (f"False positives get G = ZP - 2.5 log10(flux), "
                        f"ZP = {zp:.3f} (scatter {sig:.3f} mag, {ncal} matched stars)")
            print(est_note)
            g_faint = np.nanmax(mag) if np.any(np.isfinite(mag)) else np.nan
            n_deep = int(np.sum(is_fp & (det_mag > g_faint)))
            if n_deep:
                print(f"WARNING: {n_deep} false positives have estimated G > "
                      f"{g_faint:.2f}, the faintest star in the Gaia list. They "
                      "may be real stars missing from it: make the Gaia list "
                      "deeper (larger --gmax) than the detection limit.")

    n_fp = int(is_fp.sum())
    n_nomag = int(np.sum(~np.isfinite(det_mag)))
    print(f"ASTAP detections: {len(rm)}   false positives: {n_fp} "
          f"({n_fp / max(len(rm), 1):.1%})"
          + (f"   without magnitude (flux <= 0): {n_nomag}" if n_nomag else ""))

    rows_fp, fp_lim = binned_false_positives(det_mag, is_fp, args.bin_width,
                                             args.false_positive)
    print(f"\nPer {args.bin_width:g} mag bin (ASTAP detections):")
    print("    G range         N    false  fraction")
    for a, b, n, nf, fr in rows_fp:
        flag = "  <-- > limit" if (n >= 10 and fr > args.false_positive) else ""
        print(f"  {a:6.2f}-{b:6.2f} {n:7d} {nf:8d}   {fr:6.1%}{flag}")
    print()
    if fp_lim is None:
        print(f"FALSE-POSITIVE LIMITING MAGNITUDE: none - no bin with >= 10 "
              f"detections has more than {args.false_positive:.0%} false positives")
    else:
        print(f"FALSE-POSITIVE LIMITING MAGNITUDE (> {args.false_positive:.0%} "
              f"false positives per {args.bin_width:g} mag bin): G = {fp_lim:.2f}")


if __name__ == "__main__":
    main()

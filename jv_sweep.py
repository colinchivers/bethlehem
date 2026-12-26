#!/usr/bin/env python3
"""
jv_sweep.py

Sweep a JPL ephemeris (default DE422, ~3000 BC – 3000 AD) for every
Jupiter–Venus conjunction whose closest approach as seen from a chosen
city is below a configurable separation threshold and which is visible
from that city.

Usage:
  python jv_sweep.py                           # default: Jerusalem, 2′
  python jv_sweep.py babylon
  python jv_sweep.py --threshold 0.5           # 0.5 arcminutes
  python jv_sweep.py --list                    # show available cities
  python jv_sweep.py --lat 41.9 --lon 12.5 --name Rome
  python jv_sweep.py --ephem de441.bsp --start -5000 --end -2000

Visibility criteria (both must hold):
  1. Solar elongation of Jupiter > 11° at closest approach
     (Jupiter's arcus visionis — same threshold as heliacal risings)
  2. The sub-threshold window overlaps with a moment when the Sun is
     below −6° (astronomical twilight or darker) AND Jupiter is above
     the horizon

Algorithm — three phases:
  Phase 1  Daily geometric geocentric scan — finds candidate windows
  Phase 2  Refine the apparent geocentric minimum in each window and
           discard it unless it could fall below threshold once
           topocentric parallax (< 0.6′) is accounted for
  Phase 3  Topocentric scan (10-min, then 1-min around the minimum),
           5-second refinement of entry/exit, visibility check, print

Results are printed immediately as each qualifying event is found.
"""

import argparse
import numpy as np
from skyfield import almanac
from skyfield.api import load, wgs84, N, E
from skyfield.framelib import ecliptic_frame
from skyfield.functions import angle_between
from bethlehem import hip_star, REGULUS

# ── City database ─────────────────────────────────────────────────────────────
# (lat °N, lon °E, display name)
CITIES = {
    "alexandria": (31.2001, 29.9187, "Alexandria"),
    "antioch": (36.2021, 36.1601, "Antioch"),
    "athens": (37.9838, 23.7275, "Athens"),
    "avignon": (43.9493, 4.8055, "Avignon"),
    "babylon": (32.5427, 44.4215, "Babylon"),
    "beijing": (39.9042, 116.4074, "Beijing"),
    "carthage": (36.8527, 10.3233, "Carthage"),
    "jerusalem": (31.7683, 35.2137, "Jerusalem"),
    "memphis": (29.8511, 31.2521, "Memphis (Egypt)"),
    "nineveh": (36.3590, 43.1527, "Nineveh"),
    "persepolis": (29.9350, 52.8905, "Persepolis"),
    "rome": (41.9028, 12.4964, "Rome"),
    "sydney": (-33.8688, 151.2093, "Sydney"),
    "ur": (30.9625, 46.1035, "Ur"),
}

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Sweep a JPL ephemeris for Jupiter–Venus conjunctions below a separation threshold, visible from an ancient city.",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="Available cities:\n"
    + "\n".join(
        f"  {k:<12}  {v[2]}  ({v[0]:.4f}°N, {v[1]:.4f}°E)" for k, v in CITIES.items()
    )
    + "\n  geocenter     Earth's centre — elongation check only, no night check",
)
parser.add_argument(
    "location",
    nargs="?",
    default="jerusalem",
    metavar="CITY",
    help="Observation city name (default: jerusalem)",
)
parser.add_argument(
    "--lat", type=float, metavar="DEG", help="Custom latitude in degrees N"
)
parser.add_argument(
    "--lon", type=float, metavar="DEG", help="Custom longitude in degrees E"
)
parser.add_argument(
    "--name",
    type=str,
    metavar="NAME",
    default="Custom site",
    help="Display name for a custom location",
)
parser.add_argument(
    "--threshold",
    type=float,
    metavar="ARCMIN",
    # Calibrated from Gersonides' observation of 28 September 1339
    default=4.254,
    help="Separation threshold in arcminutes (default: 4.254)",
)
parser.add_argument(
    "--regulus",
    type=float,
    metavar="DEG",
    help="Only report conjunctions whose midpoint is within DEG degrees of Regulus",
)
parser.add_argument(
    "--min-elong",
    type=float,
    metavar="DEG",
    help="Minimum solar elongation of Jupiter (default: 11; 0 disables)",
)
parser.add_argument(
    "--full-moon",
    type=float,
    nargs="?",
    const=1.0,
    metavar="DAYS",
    help="Only report conjunctions within DAYS of a full moon (default if given: 1)",
)
parser.add_argument(
    "--ephem",
    metavar="FILE",
    default="de422.bsp",
    help="JPL ephemeris file, e.g. de441.bsp (default: de422.bsp)",
)
parser.add_argument(
    "--start",
    type=int,
    metavar="YEAR",
    help="First year to scan, astronomical numbering (0 = 1 BC, -1 = 2 BC);"
    " default: start of ephemeris",
)
parser.add_argument(
    "--end",
    type=int,
    metavar="YEAR",
    help="Scan up to 1 Jan of this year, astronomical numbering;"
    " default: end of ephemeris",
)

args = parser.parse_args()

# "geocenter" observes from Earth's centre: no horizon, so no visibility checks
GEOCENTRIC = args.lat is None and args.lon is None and args.location.lower() == "geocenter"

if GEOCENTRIC:
    obs_lat = obs_lon = None
    obs_name = "Earth's centre"
elif args.lat is not None or args.lon is not None:
    if args.lat is None or args.lon is None:
        parser.error("--lat and --lon must both be supplied together")
    obs_lat = args.lat
    obs_lon = args.lon
    obs_name = args.name
else:
    key = args.location.lower()
    if key not in CITIES:
        parser.error(
            f"Unknown city '{args.location}'. "
            f"Run with --list to see available cities."
        )
    obs_lat, obs_lon, obs_name = CITIES[key]

# ── Load ephemeris ────────────────────────────────────────────────────────────
if GEOCENTRIC:
    print(f"Observer   : {obs_name}  (geocentric)")
else:
    print(f"Observer   : {obs_name}  ({obs_lat:.4f}°N, {obs_lon:.4f}°E)")
print(f"Loading {args.ephem} (downloaded on first run)…", flush=True)
eph = load(args.ephem)
ts = load.timescale()
print("Loaded.\n", flush=True)

sun = eph["sun"]
earth = eph["earth"]
jup = eph["jupiter barycenter"]
ven = eph["venus barycenter"]
regulus = hip_star(REGULUS)

if GEOCENTRIC:
    obs = earth
else:
    obs_site = wgs84.latlon(obs_lat * N, obs_lon * E)
    obs = earth + obs_site

# ── Formatting helpers ────────────────────────────────────────────────────────
MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


def era(y: int) -> str:
    return f"{-y+1} BC" if y <= 0 else f"{y} AD"


def fmt(t, hhmm: bool = False) -> str:
    y, mo, d, H, Mi, S = t.tt_calendar()
    s = f"{int(d):2d} {MONTHS[mo-1]} {era(y)}"
    if hhmm:
        s += f"  {H + Mi/60 + S/3600:05.2f}h TT"
    return s


def lst_str(t) -> str:
    """Local mean solar time at the observer site (HH:MM)."""
    h = ((t.ut1 + 0.5) % 1.0 * 24.0 + obs_lon / 15.0) % 24.0
    return f"{int(h):02d}:{int((h % 1) * 60):02d}"


# ── Vectorised position helpers ───────────────────────────────────────────────
def geo_sep_geometric(jd_arr: np.ndarray) -> np.ndarray:
    """Geometric geocentric Jupiter–Venus separation (°). No light-time,
    aberration or deflection — errors are ~1′, fine for the degree-level
    coarse scan and much cheaper than observe().apparent()."""
    t = ts.tt_jd(jd_arr)
    e = earth.at(t).position.au
    pJ = jup.at(t).position.au - e
    pV = ven.at(t).position.au - e
    return np.degrees(angle_between(pJ, pV))


def geo_sep(jd_arr: np.ndarray) -> np.ndarray:
    """Apparent geocentric Jupiter–Venus angular separation (°)."""
    e = earth.at(ts.tt_jd(jd_arr))
    aJ = e.observe(jup).apparent()
    aV = e.observe(ven).apparent()
    return aJ.separation_from(aV).degrees


def site_sep(jd_arr: np.ndarray) -> np.ndarray:
    """Topocentric Jupiter–Venus angular separation (°) from obs_site."""
    o = obs.at(ts.tt_jd(jd_arr))
    aJ = o.observe(jup).apparent()
    aV = o.observe(ven).apparent()
    return aJ.separation_from(aV).degrees


def site_sun_alt(jd_arr: np.ndarray) -> np.ndarray:
    """Altitude of Sun from obs_site (°)."""
    t = ts.tt_jd(jd_arr)
    aS = obs.at(t).observe(sun).apparent()
    alt, _, _ = aS.altaz()
    return alt.degrees


def site_jup_alt(jd_arr: np.ndarray) -> np.ndarray:
    """Altitude of Jupiter from obs_site (°)."""
    t = ts.tt_jd(jd_arr)
    aJ = obs.at(t).observe(jup).apparent()
    alt, _, _ = aJ.altaz()
    return alt.degrees


def grid(jd_lo: float, jd_hi: float, step_min: float) -> np.ndarray:
    """Evenly spaced JDs from jd_lo to jd_hi inclusive, step ≤ step_min."""
    n = int(np.ceil((jd_hi - jd_lo) * 1440.0 / step_min)) + 1
    return np.linspace(jd_lo, jd_hi, max(n, 2))


# ── Threshold-crossing refinement ────────────────────────────────────────────
ARCMIN = 1.0 / 60.0  # unit conversion: 1 arcminute in degrees


def refine_crossing(
    jd_lo: float, jd_hi: float, entering: bool, threshold: float = ARCMIN
) -> float:
    """Locate to ~5-second precision the moment site_sep crosses threshold,
    using one vectorised evaluation on a 5-second grid.
    entering=True  → sep going from above to below threshold.
    entering=False → sep going from below to above threshold.
    Returns JD (TT) of crossing.
    """
    jd = grid(jd_lo, jd_hi, 5.0 / 60.0)
    below = site_sep(jd) < threshold
    if entering:
        i = int(np.argmax(below))  # first sample below
        return (jd[max(i - 1, 0)] + jd[i]) / 2.0
    i = len(below) - 1 - int(np.argmax(below[::-1]))  # last sample below
    return (jd[i] + jd[min(i + 1, len(jd) - 1)]) / 2.0


# ── Moon phase ────────────────────────────────────────────────────────────────
moon_phase_fn = almanac.moon_phases(eph)


def nearest_full_moon(jd: float) -> float:
    """JD (TT) of the full moon nearest jd, or nan if none is in range.
    A ±16-day search always contains one (synodic month 29.53 d)."""
    t, phase = almanac.find_discrete(
        ts.tt_jd(max(jd - 16.0, JD_START)),
        ts.tt_jd(min(jd + 16.0, JD_END)),
        moon_phase_fn,
    )
    full = t.tt[phase == 2]
    if len(full) == 0:
        return np.nan
    return float(full[np.argmin(np.abs(full - jd))])


# ── Scan parameters ───────────────────────────────────────────────────────────
def coverage(*bodies) -> tuple:
    """(start, end) JD covered by every segment the bodies depend on.
    Handles bodies split across several segments, e.g. DE441's at 1969."""
    lo, hi = -np.inf, np.inf
    for b in bodies:
        for vf in getattr(b, "vector_functions", [b]):
            segs = getattr(vf, "segments", [vf])
            lo = max(lo, min(s.spk_segment.start_jd for s in segs))
            hi = min(hi, max(s.spk_segment.end_jd for s in segs))
    return lo, hi


# 2-day margin keeps light-time lookups and refinement scans inside the file
EPH_LO, EPH_HI = coverage(sun, earth, jup, ven)
JD_START = EPH_LO + 2.0
JD_END = EPH_HI - 2.0
if args.start is not None:
    JD_START = max(JD_START, float(ts.tt(args.start, 1, 1).tt))
if args.end is not None:
    JD_END = min(JD_END, float(ts.tt(args.end, 1, 1).tt))
if JD_START >= JD_END:
    parser.error(f"--start/--end leave nothing to scan within {args.ephem}")
YEAR_START = ts.tt_jd(JD_START).tt_calendar()[0]
YEAR_END = ts.tt_jd(JD_END).tt_calendar()[0]

THRESH_FINE = args.threshold * ARCMIN  # deg — reporting threshold
THRESH_LABEL = f"{args.threshold:g}′"  # display string, e.g. "1′" or "0.5′"
# Daily-scan pre-filter. Jupiter–Venus relative motion is ≤ 1.3°/day
# (measured over all of DE422), so the nearest daily sample is within ~0.65° of closest approach;
# 1° also covers the geometric-position error and parallax.
THRESH_COARSE = THRESH_FINE + 1.0  # deg
# Jupiter arcus visionis. Elongation is observer- and ΔT-independent, so it
# applies geocentrically too.
AV_JUP = 11.0 if args.min_elong is None else args.min_elong  # deg
NIGHT_ALT = -6.0  # deg — Sun must reach this to count as night

# Topocentric and geocentric separations differ by at most the sum of the
# horizontal parallaxes: Venus ≤ 33″ (at 0.264 AU), Jupiter ≤ 2.3″.
# 0.6′ covers that; +0.15′ covers sampling error in the geocentric minimum.
GEO_MARGIN = 0.75 * ARCMIN
GEO_REFINE_HALF = 1.5  # days — hourly geocentric scan around daily minimum
SITE_HALF = 1.0  # days — topocentric scan around geocentric minimum
SITE_STEP = 10.0  # min — coarse topocentric step (rel. motion ≲ 0.06′/min)

total_days = int(JD_END - JD_START)
print(
    f"Scan range : {era(YEAR_START)} to {era(YEAR_END)}"
    f"  (~{total_days:,} days, {args.ephem})"
)
if not GEOCENTRIC and (
    min(YEAR_START, YEAR_END) < -3000 or max(YEAR_START, YEAR_END) > 3000
):
    # Separations are frame-independent, but altitudes and local times rely on
    # IAU 2006 precession and extrapolated ΔT, both meant for recent millennia.
    print(
        "Caution    : outside 3000 BC – 3000 AD; altitudes, local times and"
        " the night-visibility check are increasingly uncertain"
    )
print(f"Target     : closest approach < {THRESH_LABEL} as seen from {obs_name}")
if GEOCENTRIC and AV_JUP > 0:
    print(f"Visibility : elongation > {AV_JUP:g}° only (geocentric)", flush=True)
elif GEOCENTRIC:
    print("Visibility : not checked (geocentric)", flush=True)
else:
    print(
        f"Visibility : elongation > {AV_JUP}°  AND  night overlap (sun < {NIGHT_ALT}°,"
        f" Jupiter > 0°)",
        flush=True,
    )
if args.regulus is not None:
    print(f"Regulus    : conjunction midpoint within {args.regulus:g}° of Regulus")
if args.full_moon is not None:
    print(f"Full moon  : closest approach within {args.full_moon:g} d of full moon")
print(flush=True)

# ── Phase 1: Daily geocentric scan ───────────────────────────────────────────
print("Phase 1: Daily geocentric scan…", flush=True)

CHUNK = 200_000
jd_all = np.arange(JD_START, JD_END, 1.0)
n = len(jd_all)
all_seps = np.empty(n)

for ci in range(0, n, CHUNK):
    end = min(ci + CHUNK, n)
    all_seps[ci:end] = geo_sep_geometric(jd_all[ci:end])
    yr = ts.tt_jd(jd_all[end - 1]).tt_calendar()[0]
    print(f"  … {end:>7,}/{n:,} days  ({era(yr)})", flush=True)

# Vectorised window detection
padded = np.concatenate([[False], all_seps < THRESH_COARSE, [False]])
diff = np.diff(padded.astype(np.int8))
starts = np.where(diff == 1)[0]
ends = np.where(diff == -1)[0]

# 2-day buffer so the fine scan doesn't clip the true minimum
windows = [
    (jd_all[max(0, s - 2)], jd_all[min(n - 1, e + 1)], s + int(np.argmin(all_seps[s:e])))
    for s, e in zip(starts, ends)
]
print(
    f"\nFound {len(windows)} candidate windows"
    f" (pre-filter: geocentric sep < {THRESH_COARSE:.2f}°).\n",
    flush=True,
)

# ── Phase 2: Geocentric minimum + parallax-margin prune ──────────────────────
print("Phase 2: Refining geocentric minima…", flush=True)

survivors = []
for jd_lo, jd_hi, k in windows:
    # Hourly scan around the daily minimum, then 2-minute scan around that
    jd_h = grid(
        max(float(jd_all[k]) - GEO_REFINE_HALF, JD_START),
        min(float(jd_all[k]) + GEO_REFINE_HALF, JD_END),
        60.0,
    )
    jd_h0 = jd_h[int(np.argmin(geo_sep(jd_h)))]
    jd_m = grid(max(jd_h0 - 1 / 24, JD_START), min(jd_h0 + 1 / 24, JD_END), 2.0)
    s_m = geo_sep(jd_m)
    mi = int(np.argmin(s_m))
    if s_m[mi] < THRESH_FINE + GEO_MARGIN:
        survivors.append((jd_lo, jd_hi, jd_m[mi]))

print(
    f"{len(survivors)} windows could reach < {THRESH_LABEL} from {obs_name}.\n",
    flush=True,
)

# ── Phase 3: Topocentric refinement, print qualifying events ─────────────────
DIVIDER = "═" * 72
print("Phase 3: Topocentric refinement + visibility check…")
print("(Events appear below as they are found)\n", flush=True)
print(DIVIDER)

found = 0

for jd_lo, jd_hi, jd_g in survivors:
    # ── Coarse topocentric scan around the geocentric minimum ──────────────
    jd_f = grid(max(jd_g - SITE_HALF, jd_lo), min(jd_g + SITE_HALF, jd_hi), SITE_STEP)
    s_f = site_sep(jd_f)
    below = s_f < THRESH_FINE
    if below[0] or below[-1]:
        # Slow relative motion: interval spills past ±SITE_HALF, use whole window
        jd_f = grid(jd_lo, jd_hi, SITE_STEP)
        s_f = site_sep(jd_f)

    # ── 1-minute scan around the coarse minimum, merged into the grid ──────
    mi = int(np.argmin(s_f))
    jd_1 = grid(jd_f[max(mi - 1, 0)], jd_f[min(mi + 1, len(jd_f) - 1)], 1.0)
    jd_f = np.concatenate([jd_f, jd_1])
    s_f = np.concatenate([s_f, site_sep(jd_1)])
    order = np.argsort(jd_f)
    jd_f, s_f = jd_f[order], s_f[order]
    mi = int(np.argmin(s_f))

    if s_f[mi] >= THRESH_FINE:
        continue  # minimum doesn't reach threshold

    # Find first/last indices where sep < threshold
    below = s_f < THRESH_FINE
    i_en = int(np.argmax(below))
    i_ex = len(below) - 1 - int(np.argmax(below[::-1]))

    # Refine precise entry and exit
    jd_en = (
        refine_crossing(jd_f[i_en - 1], jd_f[i_en], entering=True, threshold=THRESH_FINE)
        if i_en > 0
        else jd_f[0]
    )
    jd_ex = (
        refine_crossing(jd_f[i_ex], jd_f[i_ex + 1], entering=False, threshold=THRESH_FINE)
        if i_ex < len(jd_f) - 1
        else jd_f[-1]
    )

    dur_min = (jd_ex - jd_en) * 1440.0
    jd_c = jd_f[mi]
    sep_c = s_f[mi]

    t1 = ts.tt_jd(np.array([jd_c]))
    o1 = obs.at(t1)
    aJ = o1.observe(jup).apparent()
    aV = o1.observe(ven).apparent()
    aS = o1.observe(sun).apparent()

    # ── Regulus filter: midpoint of Jupiter and Venus vs Regulus ──────────
    uJ = aJ.position.au / np.linalg.norm(aJ.position.au, axis=0)
    uV = aV.position.au / np.linalg.norm(aV.position.au, axis=0)
    pR = o1.observe(regulus).apparent().position.au
    reg_sep = float(np.degrees(angle_between(uJ + uV, pR))[0])

    if args.regulus is not None and reg_sep > args.regulus:
        continue

    # ── Full-moon filter: offset from the nearest full moon ──────────────
    jd_fm = nearest_full_moon(jd_c)
    fm_offset = jd_c - jd_fm  # days; positive = after full moon

    if args.full_moon is not None and abs(fm_offset) > args.full_moon:
        continue

    # ── Elongation check (visibility criterion 1) ─────────────────────────
    elong = float(aJ.separation_from(aS).degrees[0])

    if elong < AV_JUP:
        continue

    # ── Night-overlap check (visibility criterion 2) ──────────────────────
    # Require at least one moment during the sub-threshold window where
    # sun < −6° AND Jupiter > 0° simultaneously.
    if not GEOCENTRIC:
        n_samp = max(int(dur_min / 30) + 2, 4)
        jd_samp = np.linspace(jd_en, jd_ex, n_samp)
        sun_alt = site_sun_alt(jd_samp)
        jup_alt = site_jup_alt(jd_samp)

        if not np.any((sun_alt < NIGHT_ALT) & (jup_alt > 0.0)):
            continue

    # ── Full detail at closest approach ───────────────────────────────────
    lat_j, lon_j, _ = aJ.frame_latlon(ecliptic_frame)
    lat_v, lon_v, _ = aV.frame_latlon(ecliptic_frame)
    lat_s, lon_s, _ = aS.frame_latlon(ecliptic_frame)

    t_obj = ts.tt_jd(jd_c)
    delta_lon = (float(lon_j.degrees[0]) - float(lon_s.degrees[0])) % 360.0
    skypos = "morning (W of Sun)" if delta_lon > 180 else "evening (E of Sun)"

    t_en_obj = ts.tt_jd(jd_en)
    t_ex_obj = ts.tt_jd(jd_ex)

    found += 1
    print()
    print(f"  EVENT #{found}  ──  {fmt(t_obj)}")
    print(f"    Closest approach : {fmt(t_obj, hhmm=True)}")
    if not GEOCENTRIC:
        print(f"    Local solar time : {lst_str(t_obj)}")
    print(f"    Separation       : {sep_c * 60:.3f}′  ({sep_c:.5f}°)")
    print(f"    Midpoint–Regulus : {reg_sep:.3f}°")
    moon_illum = float(almanac.fraction_illuminated(eph, "moon", t_obj)) * 100
    if np.isfinite(jd_fm):
        print(
            f"    Nearest full moon: {fmt(ts.tt_jd(jd_fm), hhmm=True)}"
            f"  ({fm_offset:+.2f} d; moon {moon_illum:.0f}% lit)"
        )
    print(
        f"    Jupiter ecl lon  : {float(lon_j.degrees[0]):.3f}°"
        f"   lat: {float(lat_j.degrees[0]):+.3f}°"
    )
    print(
        f"    Venus   ecl lon  : {float(lon_v.degrees[0]):.3f}°"
        f"   lat: {float(lat_v.degrees[0]):+.3f}°"
    )
    print(f"    Solar elongation : {elong:.2f}°  ({skypos})")
    if GEOCENTRIC:
        print(f"    Within {THRESH_LABEL} of separation:")
        print(f"      Enter  : {fmt(t_en_obj, hhmm=True)}")
        print(f"      Leave  : {fmt(t_ex_obj, hhmm=True)}")
    else:
        alt_j, az_j, _ = aJ.altaz(temperature_C=20, pressure_mbar=1013)
        alt_v, az_v, _ = aV.altaz(temperature_C=20, pressure_mbar=1013)
        alt_sun_c = float(aS.altaz()[0].degrees[0])
        sky_cond = (
            "night"
            if alt_sun_c < NIGHT_ALT
            else f"daytime (sun alt {alt_sun_c:+.1f}°)"
        )
        print(f"    Altitude at closest approach ({obs_name}):")
        print(
            f"      Jupiter : alt {float(alt_j.degrees[0]):+6.2f}°"
            f"   az {float(az_j.degrees[0]):6.2f}°"
        )
        print(
            f"      Venus   : alt {float(alt_v.degrees[0]):+6.2f}°"
            f"   az {float(az_v.degrees[0]):6.2f}°"
        )
        print(f"    Sky at closest approach  : {sky_cond}")
        print(f"    Within {THRESH_LABEL} of separation:")
        print(
            f"      Enter  : {fmt(t_en_obj, hhmm=True)}"
            f"  (local {lst_str(t_en_obj)})"
        )
        print(
            f"      Leave  : {fmt(t_ex_obj, hhmm=True)}"
            f"  (local {lst_str(t_ex_obj)})"
        )
    print(f"      Duration : {dur_min:.1f} min")
    print(DIVIDER, flush=True)

# ── Summary ───────────────────────────────────────────────────────────────────
print()
seen = "as seen from" if GEOCENTRIC else "visible from"
print(f"TOTAL Jupiter–Venus conjunctions < {THRESH_LABEL} {seen} {obs_name} : {found}")
print(
    f"  Range      : {era(YEAR_START)} to {era(YEAR_END)}"
    f"  (~{total_days // 365} years, {args.ephem})"
)
if GEOCENTRIC and AV_JUP > 0:
    print(f"  Visibility : elongation > {AV_JUP:g}° only (geocentric)")
elif GEOCENTRIC:
    print("  Visibility : not checked (geocentric)")
else:
    print(
        f"  Visibility : elongation > {AV_JUP}°,"
        f" night overlap with sun < {NIGHT_ALT}° and Jupiter above horizon"
    )
if args.regulus is not None:
    print(f"  Regulus    : midpoint within {args.regulus:g}° of Regulus")
if args.full_moon is not None:
    print(f"  Full moon  : within {args.full_moon:g} d of full moon")
print()

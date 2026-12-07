#!/usr/bin/env python3
"""
jv_sweep.py

Sweep the full DE422 ephemeris (~3000 BC – 3000 AD) for every
Jupiter–Venus conjunction whose closest approach as seen from a chosen
city is below a configurable separation threshold and which is visible
from that city.

Usage:
  python jv_sweep.py                           # default: Jerusalem, 2′
  python jv_sweep.py babylon
  python jv_sweep.py --threshold 0.5           # 0.5 arcminutes
  python jv_sweep.py --list                    # show available cities
  python jv_sweep.py --lat 41.9 --lon 12.5 --name Rome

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
from skyfield.api import load, wgs84, N, E
from skyfield.framelib import ecliptic_frame
from skyfield.functions import angle_between

# ── City database ─────────────────────────────────────────────────────────────
# (lat °N, lon °E, display name)
CITIES = {
    "jerusalem": (31.7683, 35.2137, "Jerusalem"),
    "babylon": (32.5427, 44.4215, "Babylon"),
    "alexandria": (31.2001, 29.9187, "Alexandria"),
    "antioch": (36.2021, 36.1601, "Antioch"),
    "athens": (37.9838, 23.7275, "Athens"),
    "rome": (41.9028, 12.4964, "Rome"),
    "carthage": (36.8527, 10.3233, "Carthage"),
    "nineveh": (36.3590, 43.1527, "Nineveh"),
    "memphis": (29.8511, 31.2521, "Memphis (Egypt)"),
    "ur": (30.9625, 46.1035, "Ur"),
    "persepolis": (29.9350, 52.8905, "Persepolis"),
}

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Sweep DE422 for Jupiter–Venus conjunctions below a separation threshold, visible from an ancient city.",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="Available cities:\n"
    + "\n".join(
        f"  {k:<12}  {v[2]}  ({v[0]:.4f}°N, {v[1]:.4f}°E)" for k, v in CITIES.items()
    ),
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
    default=2.0,
    help="Separation threshold in arcminutes (default: 2.0)",
)

args = parser.parse_args()

if args.lat is not None or args.lon is not None:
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
print(f"Observer   : {obs_name}  ({obs_lat:.4f}°N, {obs_lon:.4f}°E)")
print("Loading DE422 ephemeris (will download ~623 MB on first run)…", flush=True)
eph = load("de422.bsp")
ts = load.timescale()
print("Loaded.\n", flush=True)

sun = eph["sun"]
earth = eph["earth"]
jup = eph["jupiter barycenter"]
ven = eph["venus barycenter"]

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


# ── Scan parameters ───────────────────────────────────────────────────────────
JD_START = ts.tt(-3000, 11, 14).tt  # inside DE422 lower bound
JD_END = ts.tt(3000, 1, 1).tt  # inside DE422 upper bound

THRESH_COARSE = args.threshold  # geocentric pre-filter, always 60x wider than fine
THRESH_FINE = THRESH_COARSE * ARCMIN  # deg — configurable fine threshold
THRESH_LABEL = f"{args.threshold:g}′"  # display string, e.g. "1′" or "0.5′"
AV_JUP = 11.0  # deg — Jupiter arcus visionis
NIGHT_ALT = -6.0  # deg — Sun must reach this to count as night

# Topocentric and geocentric separations differ by at most the sum of the
# horizontal parallaxes: Venus ≤ 33″ (at 0.264 AU), Jupiter ≤ 2.3″.
# 0.6′ covers that; +0.15′ covers sampling error in the geocentric minimum.
GEO_MARGIN = 0.75 * ARCMIN
GEO_REFINE_HALF = 1.5  # days — hourly geocentric scan around daily minimum
SITE_HALF = 1.0  # days — topocentric scan around geocentric minimum
SITE_STEP = 10.0  # min — coarse topocentric step (rel. motion ≲ 0.06′/min)

total_days = int(JD_END - JD_START)
print(f"Scan range : {era(-3000)} to {era(3000)}  (~{total_days:,} days)")
print(f"Target     : closest approach < {THRESH_LABEL} as seen from {obs_name}")
print(
    f"Visibility : elongation > {AV_JUP}°  AND  night overlap (sun < {NIGHT_ALT}°,"
    f" Jupiter > 0°)\n",
    flush=True,
)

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
    f"\nFound {len(windows)} candidate windows (geocentric sep < {THRESH_COARSE}°).\n",
    flush=True,
)

# ── Phase 2: Geocentric minimum + parallax-margin prune ──────────────────────
print("Phase 2: Refining geocentric minima…", flush=True)

survivors = []
for jd_lo, jd_hi, k in windows:
    # Hourly scan around the daily minimum, then 2-minute scan around that
    jd_h = grid(
        max(jd_all[k] - GEO_REFINE_HALF, JD_START),
        min(jd_all[k] + GEO_REFINE_HALF, JD_END),
        60.0,
    )
    jd_h0 = jd_h[int(np.argmin(geo_sep(jd_h)))]
    jd_m = grid(max(jd_h0 - 1 / 24, JD_START), min(jd_h0 + 1 / 24, JD_END), 2.0)
    s_m = geo_sep(jd_m)
    mi = int(np.argmin(s_m))
    if s_m[mi] < THRESH_FINE + GEO_MARGIN:
        survivors.append((jd_lo, jd_hi, jd_m[mi]))

print(
    f"{len(survivors)} windows could reach < {THRESH_LABEL} topocentrically.\n",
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

    # ── Elongation check (visibility criterion 1) ─────────────────────────
    t1 = ts.tt_jd(np.array([jd_c]))
    aJ = obs.at(t1).observe(jup).apparent()
    aS = obs.at(t1).observe(sun).apparent()
    elong = float(aJ.separation_from(aS).degrees[0])

    if elong < AV_JUP:
        continue

    # ── Night-overlap check (visibility criterion 2) ──────────────────────
    # Require at least one moment during the < 1′ window where
    # sun < −6° AND Jupiter > 0° simultaneously.
    n_samp = max(int(dur_min / 30) + 2, 4)
    jd_samp = np.linspace(jd_en, jd_ex, n_samp)
    sun_alt = site_sun_alt(jd_samp)
    jup_alt = site_jup_alt(jd_samp)

    if not np.any((sun_alt < NIGHT_ALT) & (jup_alt > 0.0)):
        continue

    # ── Full detail at closest approach ───────────────────────────────────
    aV = obs.at(t1).observe(ven).apparent()

    lat_j, lon_j, _ = aJ.frame_latlon(ecliptic_frame)
    lat_v, lon_v, _ = aV.frame_latlon(ecliptic_frame)
    lat_s, lon_s, _ = aS.frame_latlon(ecliptic_frame)

    alt_j, az_j, _ = aJ.altaz(temperature_C=20, pressure_mbar=1013)
    alt_v, az_v, _ = aV.altaz(temperature_C=20, pressure_mbar=1013)
    alt_sun_c = float(aS.altaz()[0].degrees[0])

    t_obj = ts.tt_jd(jd_c)
    delta_lon = (float(lon_j.degrees[0]) - float(lon_s.degrees[0])) % 360.0
    skypos = "morning (W of Sun)" if delta_lon > 180 else "evening (E of Sun)"
    sky_cond = (
        "night" if alt_sun_c < NIGHT_ALT else f"daytime (sun alt {alt_sun_c:+.1f}°)"
    )

    t_en_obj = ts.tt_jd(jd_en)
    t_ex_obj = ts.tt_jd(jd_ex)

    found += 1
    print()
    print(f"  EVENT #{found}  ──  {fmt(t_obj)}")
    print(f"    Closest approach : {fmt(t_obj, hhmm=True)}")
    print(f"    Local solar time : {lst_str(t_obj)}")
    print(f"    Separation       : {sep_c * 60:.3f}′  ({sep_c:.5f}°)")
    print(
        f"    Jupiter ecl lon  : {float(lon_j.degrees[0]):.3f}°"
        f"   lat: {float(lat_j.degrees[0]):+.3f}°"
    )
    print(
        f"    Venus   ecl lon  : {float(lon_v.degrees[0]):.3f}°"
        f"   lat: {float(lat_v.degrees[0]):+.3f}°"
    )
    print(f"    Solar elongation : {elong:.2f}°  ({skypos})")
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
    print(f"      Enter  : {fmt(t_en_obj, hhmm=True)}" f"  (local {lst_str(t_en_obj)})")
    print(f"      Leave  : {fmt(t_ex_obj, hhmm=True)}" f"  (local {lst_str(t_ex_obj)})")
    print(f"      Duration : {dur_min:.1f} min")
    print(DIVIDER, flush=True)

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print(f"TOTAL Jupiter–Venus conjunctions < {THRESH_LABEL} visible from {obs_name} : {found}")
print(
    f"  Range      : {era(-3000)} to {era(3000)}"
    f"  (~{total_days // 365} years, DE422 ephemeris)"
)
print(
    f"  Visibility : elongation > {AV_JUP}°,"
    f" night overlap with sun < {NIGHT_ALT}° and Jupiter above horizon"
)
print()

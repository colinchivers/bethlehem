#!/usr/bin/env python3
"""
virgo_scan.py

Scans a configurable date range for dates when the Sun is "clothing" the
body of Virgo (head to hips, not the feet) and the Moon is near the "feet" of Virgo,
as seen from a chosen location.  The combination is associated with the sign
described in Revelation 12:1.

Coordinate system: ICRS (J2000.0) RA/Dec — star-fixed, so constellation
boundaries are stable regardless of epoch.  IAU Virgo boundaries are
defined at B1875.0 but are accurate to within ~1° for our purposes.

Astronomical year -2 = 3 BC.
"""

import argparse
import numpy as np
from skyfield import almanac
from skyfield.api import load, wgs84, N, E
from skyfield.framelib import ecliptic_frame

# ── CLI ───────────────────────────────────────────────────────────────────────
CITIES = {
    "jerusalem": (31.7683, 35.2137, "Jerusalem"),
    "babylon": (32.5427, 44.4215, "Babylon"),
    "alexandria": (31.2001, 29.9187, "Alexandria"),
    "antioch": (36.2021, 36.1601, "Antioch"),
    "athens": (37.9838, 23.7275, "Athens"),
    "rome": (41.9028, 12.4964, "Rome"),
    "fatima": (39.6284, -8.6718, "Fátima"),
}

parser = argparse.ArgumentParser(
    description="Scan a date range for Sun-on-body-of-Virgo + Moon-at-feet-of-Virgo.",
    epilog="Available cities: " + ", ".join(CITIES),
)
parser.add_argument(
    "location",
    nargs="?",
    default="jerusalem",
    metavar="CITY",
    help="Observation city (default: jerusalem)",
)
parser.add_argument("--lat", type=float, metavar="DEG", help="Custom latitude °N")
parser.add_argument("--lon", type=float, metavar="DEG", help="Custom longitude °E")
parser.add_argument("--name", type=str, metavar="NAME", default="Custom site")
parser.add_argument(
    "--start", type=int, metavar="YEAR", default=-2,
    help="Start year, from 1 Jan (astronomical year, default: -2 = 3 BC)",
)
parser.add_argument(
    "--end", type=int, metavar="YEAR",
    help="End year, through 31 Dec (astronomical year, default: same as --start)",
)
parser.add_argument(
    "--min-moon-age", type=float, metavar="DAYS", default=1.0,
    help="Min days since conjunction for the crescent to be visible (default: 1.0)",
)
parser.add_argument(
    "--max-moon-age", type=float, metavar="DAYS", default=2.0,
    help="Max days since conjunction for the start of the lunar month (default: 2.0)",
)

args = parser.parse_args()

if args.lat is not None or args.lon is not None:
    if args.lat is None or args.lon is None:
        parser.error("--lat and --lon must both be supplied together")
    obs_lat, obs_lon, obs_name = args.lat, args.lon, args.name
else:
    key = args.location.lower()
    if key not in CITIES:
        parser.error(f"Unknown city '{args.location}'. Available: {', '.join(CITIES)}")
    obs_lat, obs_lon, obs_name = CITIES[key]

start_year = args.start
end_year = args.end if args.end is not None else start_year
if start_year > end_year:
    parser.error("--start must not be later than --end")

# ── Constellation boundary approximations (ICRS/J2000, degrees) ───────────────
#
# Virgo (IAU approximate rectangle):
#   RA  11h 36m – 15h 12m  →  174.0° – 228.0°
#   Dec  −22°  –  +14°
#
# "Feet of Virgo" — the lower/southern portion of the stick figure.
# In traditional star-atlas drawings, Virgo's feet point south-west and
# lie in roughly the lower third of the constellation figure, around:
#   RA  13h 00m – 15h 00m  →  195° – 225°
#   Dec  −20°  –   0°
# The moon being "at/under her feet" is satisfied when it is in this
# region, or just south of it (Dec just below −20°).
#
# "Clothed with the sun" — the Sun must be on Virgo's body, not her feet.
# The figure runs from the head (β Vir, RA ≈ 177.7°) through the torso
# (γ, δ Vir ≈ 190–194°) to the hips (ζ Vir ≈ 203.7°, with Spica ≈ 201.3°
# in her hand).  The feet stars (ι, κ, λ Vir ≈ 213–214°, μ Vir ≈ 220.8°)
# lie further east, so the body region is capped at RA 205°.
#
# The Moon must also be east of the Sun (greater RA): Virgo's feet point
# east of her body, so a Moon west of the Sun sits above her, not beneath.

VIRGO_RA_MIN = 174.0  # 11h 36m
VIRGO_RA_MAX = 228.0  # 15h 12m
VIRGO_DEC_MIN = -22.0
VIRGO_DEC_MAX = 14.0

# Feet sub-region (southern portion of Virgo figure)
FEET_RA_MIN = 195.0  # 13h 00m
FEET_RA_MAX = 225.0  # 15h 00m
FEET_DEC_MIN = -20.0
FEET_DEC_MAX = 0.0

# Body sub-region for the Sun (head → hips)
BODY_RA_MIN = VIRGO_RA_MIN  # 11h 36m
BODY_RA_MAX = 205.0  # 13h 40m


def in_virgo(ra: float, dec: float) -> bool:
    return VIRGO_RA_MIN <= ra <= VIRGO_RA_MAX and VIRGO_DEC_MIN <= dec <= VIRGO_DEC_MAX


def in_body(ra: float, dec: float) -> bool:
    return in_virgo(ra, dec) and BODY_RA_MIN <= ra <= BODY_RA_MAX


def in_feet(ra: float, dec: float) -> bool:
    return FEET_RA_MIN <= ra <= FEET_RA_MAX and FEET_DEC_MIN <= dec <= FEET_DEC_MAX


def phase_name(deg: float) -> str:
    """Approximate lunar phase label from elongation angle.

    "new" is limited to within ~10° of the Sun, roughly where the Moon
    becomes invisible to the naked eye.
    """
    d = deg % 360
    if d < 10 or d > 350:
        return "new"
    if 10 <= d < 68:
        return "waxing crescent"
    if 68 <= d < 112:
        return "first quarter"
    if 112 <= d < 158:
        return "waxing gibbous"
    if 158 <= d < 202:
        return "full"
    if 202 <= d < 248:
        return "waning gibbous"
    if 248 <= d < 292:
        return "last quarter"
    return "waning crescent"


# ── Load ephemeris ────────────────────────────────────────────────────────────
print("Loading DE422 ephemeris (will download ~623 MB on first run)…", flush=True)
eph = load("de422.bsp")
ts = load.timescale()
print("Loaded.\n")

earth = eph["earth"]
sun_b = eph["sun"]
moon_b = eph["moon"]

obs = earth + wgs84.latlon(obs_lat * N, obs_lon * E)

# ── Date helpers ──────────────────────────────────────────────────────────────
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


def fmt(t) -> str:
    y, mo, d, *_ = t.tt_calendar()
    return f"{int(d):2d} {MONTHS[mo-1]} {era(y)}"


# Julian calendar offset relative to proleptic Gregorian in 3 BC.
# Going forward from 3 BC to 1582 AD, 12 century years (not divisible by 400)
# each give Julian an extra leap day, so Julian falls 12 days behind Gregorian
# by 1582.  But in 1582 it was only 10 days behind → in 3 BC Julian was
# 10 − 12 = −2 days behind, i.e. 2 days AHEAD of Gregorian.
# Proleptic Julian date = Proleptic Gregorian date + 2 days.
JULIAN_OFFSET = 2  # days to add to Gregorian to get proleptic Julian


def fmt_julian(t) -> str:
    """Return the proleptic Julian calendar date corresponding to t."""
    y, mo, d, H, Mi, S = t.tt_calendar()
    # Advance by JULIAN_OFFSET days using JD arithmetic
    jd_julian = t.tt + JULIAN_OFFSET
    t2 = ts.tt_jd(jd_julian)
    y2, mo2, d2, *_ = t2.tt_calendar()
    return f"{int(d2):2d} {MONTHS[mo2-1]} {era(y2)} (Julian)"


# ── Build list of days to scan ────────────────────────────────────────────────
def _days_in_month(year: int, month: int) -> int:
    is_leap = (year % 4 == 0) and (year % 100 != 0 or year % 400 == 0)
    return [0, 31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month]


def _era(y: int) -> str:
    return f"{-y+1} BC" if y <= 0 else f"{y} AD"


scan_days = [
    (yr, mo, da)
    for yr in range(start_year, end_year + 1)
    for mo in range(1, 13)
    for da in range(1, _days_in_month(yr, mo) + 1)
]

print(f"Observer  : {obs_name}  ({obs_lat:.4f}°N, {obs_lon:.4f}°E)")
print(
    f"Scan range: 1 Jan {_era(start_year)} – 31 Dec {_era(end_year)}"
    f"  ({len(scan_days)} days, noon TT each day)"
)
print()
print(
    f"Virgo boundary (ICRS J2000): RA {VIRGO_RA_MIN:.0f}°–{VIRGO_RA_MAX:.0f}°"
    f"  Dec {VIRGO_DEC_MIN:+.0f}°–{VIRGO_DEC_MAX:+.0f}°"
)
print(
    f"Body sub-region (Sun)     : RA {BODY_RA_MIN:.0f}°–{BODY_RA_MAX:.0f}°"
)
print(
    f"Feet sub-region (Moon)    : RA {FEET_RA_MIN:.0f}°–{FEET_RA_MAX:.0f}°"
    f"  Dec {FEET_DEC_MIN:+.0f}°–{FEET_DEC_MAX:+.0f}°"
)
print(
    f"Lunar month start         : Moon age {args.min_moon_age:.1f}–{args.max_moon_age:.1f} d"
    " since conjunction"
)
print()

# ── New moons (conjunctions), for Moon age ────────────────────────────────────
# Pad the search window so the conjunction preceding the first scan day is found.
y0, m0, d0 = scan_days[0]
y1, m1, d1 = scan_days[-1]
t_phases, phases = almanac.find_discrete(
    ts.tt(y0, m0, d0 - 35), ts.tt(y1, m1, d1 + 1), almanac.moon_phases(eph)
)
new_moon_jds = t_phases.tt[phases == 0]


def moon_age(t) -> float:
    """Days since the most recent conjunction."""
    return t.tt - new_moon_jds[np.searchsorted(new_moon_jds, t.tt) - 1]


# ── Column headers ────────────────────────────────────────────────────────────
H1 = (
    f"{'Date (Gregorian)':<15}  {'(Julian)':>15}  "
    f"{'Sun RA°':>7}  {'Sun Dec°':>8}  {'On body':>8}    "
    f"{'Moon RA°':>8}  {'Moon Dec°':>9}  {'Phase':>7}  {'Elng°':>5}  {'Age d':>5}  {'Feet?':>5}  "
    f"{'Moon ecl lon°':>13}"
)
print(H1)
print("─" * len(H1))

# ── Day loop ──────────────────────────────────────────────────────────────────
matches = []

for yr, mo, da in scan_days:
    t = ts.tt(yr, mo, da, 12)  # noon TT

    # Sun — ICRS RA/Dec
    sun_app = obs.at(t).observe(sun_b).apparent()
    sun_ra, sun_dec, _ = sun_app.radec()  # ICRS (J2000), star-fixed
    sun_ra_d = sun_ra.hours * 15.0
    sun_dec_d = sun_dec.degrees
    _, sun_ecl_lon, _ = sun_app.frame_latlon(ecliptic_frame)
    sun_lon_d = sun_ecl_lon.degrees

    # Moon — ICRS RA/Dec
    moon_app = obs.at(t).observe(moon_b).apparent()
    moon_ra, moon_dec, _ = moon_app.radec()
    moon_ra_d = moon_ra.hours * 15.0
    moon_dec_d = moon_dec.degrees
    _, moon_ecl_lon, _ = moon_app.frame_latlon(ecliptic_frame)
    moon_lon_d = moon_ecl_lon.degrees

    # Lunar phase: elongation of moon from sun (ecliptic longitude difference)
    elong_d = (moon_lon_d - sun_lon_d) % 360.0
    ph = phase_name(elong_d)
    age_d = moon_age(t)
    month_start = args.min_moon_age <= age_d <= args.max_moon_age

    sun_in_v = in_body(sun_ra_d, sun_dec_d)
    moon_feet = in_feet(moon_ra_d, moon_dec_d) and moon_ra_d > sun_ra_d
    is_match = sun_in_v and moon_feet and month_start
    flag = "  ◄◄◄ MATCH" if is_match else ""

    # Julian date label (same JD, calendar shifted by JULIAN_OFFSET)
    jd_julian = t.tt + JULIAN_OFFSET
    t_jul = ts.tt_jd(jd_julian)
    yj, moj, dj, *_ = t_jul.tt_calendar()
    jul_label = f"{int(dj):2d} {MONTHS[moj-1]} (Jul)"

    print(
        f"{fmt(t):<15}  {jul_label:<15}  "
        f"{sun_ra_d:7.2f}  {sun_dec_d:+8.2f}  {str(sun_in_v):>8}    "
        f"{moon_ra_d:8.2f}  {moon_dec_d:+9.2f}  {ph:>15}  {elong_d:5.1f}  {age_d:5.2f}  {str(moon_feet):>5}  "
        f"{moon_lon_d:13.2f}{flag}"
    )

    if is_match:
        matches.append(
            (
                fmt(t),
                fmt_julian(t),
                sun_ra_d,
                sun_dec_d,
                moon_ra_d,
                moon_dec_d,
                elong_d,
                ph,
                age_d,
                moon_lon_d,
            )
        )

# ── Summary ───────────────────────────────────────────────────────────────────
DIV = "═" * 100
print()
print(DIV)
print(f"\nSun-on-body-of-Virgo ∧ Moon-in-feet-of-Virgo ∧ start of lunar month : {len(matches)} day(s) found\n")
if matches:
    for date, julian_date, sra, sdec, mra, mdec, el, ph, age, mlon in matches:
        print(f"  {date}  =  {julian_date}")
        print(f"    Sun  : RA {sra:.2f}°  Dec {sdec:+.2f}°")
        print(f"    Moon : RA {mra:.2f}°  Dec {mdec:+.2f}°  ecl lon {mlon:.2f}°")
        print(f"    Phase: {ph}  (elongation {el:.1f}°, age {age:.2f} d)")
        print()

# ── Also report all Sun-on-body-of-Virgo days, for reference ─────────────────────────
print(DIV)
print("\nAll Sun-on-body-of-Virgo days in the scan period:\n")

in_virgo_run = []
prev_virgo = False
for yr, mo, da in scan_days:
    t = ts.tt(yr, mo, da, 12)
    sun_app = obs.at(t).observe(sun_b).apparent()
    sun_ra, sun_dec, _ = sun_app.radec()
    sun_ra_d = sun_ra.hours * 15.0
    sun_dec_d = sun_dec.degrees
    cur_virgo = in_body(sun_ra_d, sun_dec_d)
    if cur_virgo and not prev_virgo:
        in_virgo_run.append([fmt(t), None])
    if not cur_virgo and prev_virgo:
        in_virgo_run[-1][1] = fmt(ts.tt(yr, mo, da - 1 if da > 1 else 1, 12))
    prev_virgo = cur_virgo

if in_virgo_run and in_virgo_run[-1][1] is None:
    in_virgo_run[-1][1] = fmt(ts.tt(end_year, 12, 31, 12))

for start, end in in_virgo_run:
    print(f"  {start}  –  {end}")
print()

#!/usr/bin/env python3
"""
hebrew_calendar.py

Reconstructs the observation-based Hebrew lunisolar calendar
for the period covering 1 Jan 3 BC – 1 Jan 1 BC (proleptic Gregorian),
with extended context to cover complete Jewish years.

Method
------
Lunar conjunctions (new moons) are found with Skyfield / JPL DE422.
The first visible crescent after each conjunction is determined using the
Yallop (1997) criterion, computed for Jerusalem (31.77°N, 35.22°E).

The Yallop q-factor is evaluated at the moment the sun reaches –5° altitude
(best naked-eye crescent-watching window) each candidate evening:

    q = ARCV – (11.8371 – 6.3226√W + 0.7319W³ – 0.1018W⁴)

where ARCV = moon altitude – sun altitude (degrees) and W = crescent width
(arcminutes) = SD × (1 – cos ARCL), with SD = moon topocentric semi-diameter
in arcminutes and ARCL = topocentric elongation.

  Category  q range         Ancient naked-eye visibility
  ───────── ──────────────  ────────────────────────────
  A         q > 0.216       Easily visible
  B         0.216 ≥ q > –0.014  Visible under good conditions
  C        –0.014 ≥ q > –0.160  Uncertain — experienced observer might see it
  D        –0.160 ≥ q > –0.232  Not visible naked-eye
  E         q ≤ –0.232     Definitely not visible

Month-start rules applied here:
  A, B → month begins on the evening of that date (firm)
  C    → month begins that evening or the next (flagged ±1 day)
  D, E → crescent not seen; try next evening

No Hebrew month is shorter than 29 days or longer than 30 days.

Month naming
------------
Intercalation follows the two-out-of-three rule of Tosefta Sanhedrin 2:2:
"The year is intercalated on account of three signs: the ripening of the
grain, the fruit of the trees, and the equinox.  On account of two they
intercalate, but on account of one they do not intercalate."  Each sign is
read as a constraint on one pilgrimage festival.  For a candidate 1 Nisan, a
sign calls for intercalation when its constraint fails:

  grain   (aviv; Passover)       — Passover (14 Nisan) must fall on or after
          the spring equinox, i.e. the equinox must come before the sunset
          that ends 14 Nisan.  (Shavuot is still counted from 16 Nisan.)
  fruit   (first fruits; Pentecost) — Shavuot (the 50th day counted from
          16 Nisan) must fall on or after a fixed proleptic Gregorian date,
          15 May by default (``pentecost_earliest``).
  equinox (tekufah; Sukkot)      — b. Sanhedrin 13a, Ravina's reading of
          Aherim: all of Sukkot, including the festival day of 15 Tishri,
          must fall in the new (autumn) season, so the autumn equinox must
          come before the sunset that begins 15 Tishri.

Starting from the earliest month whose Passover could be at most one month
before the equinox, the first candidate on which fewer than two signs fire
becomes 1 Nisan; otherwise an Adar II is inserted and the next month is
tried.  The Pentecost date stands in for the agricultural state of the
orchards, which varied from year to year; whenever the fruit sign decides
the outcome (the other two signs disagree), the intercalation is flagged as
agriculturally uncertain.

Optional Sabbatical-year transfer (Tosefta Sanhedrin 2:9; cf. b. Sanh. 12a):
a Sabbatical year and the year after it are not intercalated; the usual
practice was to intercalate the year preceding the Sabbatical instead.  With
``sabbatical_transfer=True`` an Adar II that the equinox rule would place in a
Sabbatical or post-Sabbatical year is moved to the pre-Sabbatical year, which
delays 1 Nisan by one month in the intervening year(s).  If the pre-Sabbatical
year is already intercalary, the Adar II goes instead to the year two years
after the Sabbatical, which brings 1 Nisan one month earlier in the
intervening year(s).  The Sabbatical cycle is selectable (``sabbatical_cycle``):
  zuckermann (default) — Zuckermann (1857, *Ueber Sabbathjahrcyclus und
      Jobelperiode*): Sabbatical years begin Tishri 68 CE ± 7n
      (e.g. 38/37 BC, 3/2 BC).
  wacholder — Wacholder (HUCA 44, 1973): one year later, Tishri 69 CE ± 7n
      (e.g. 37/36 BC, 2/1 BC).

The Jewish civil year begins with Tishri (month 7 from Nisan).
Jewish AM years follow the convention AM = astronomical_year + 3760.

Date convention
---------------
Dates reported are the proleptic Gregorian evening on which the crescent was
first sighted (or would have been sighted). The Hebrew day began at that
sunset. In common Western notation this is sometimes written as the *next*
Gregorian calendar day; this script uses the sunset evening date.

Error bars
----------
±1 day is shown for category-C months (borderline visibility).
The ΔT uncertainty rarely shifts crescent sightings across a day boundary, so no
separate ΔT error bar is given. Intercalation uncertainty (whether the Sanhedrin
actually intercalated in a given year) is noted where the decision was close.
"""

import json
from dataclasses import dataclass, asdict, field, fields
from pathlib import Path

import numpy as np
from skyfield.api import load, wgs84, N, E
from skyfield import almanac

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

LOCATIONS = {
    "jerusalem": ("Jerusalem", 31.7683, 35.2137),
    "avaris": ("Avaris (Tell el-Dabʿa)", 30.787, 31.823),
    "babylon": ("Babylon", 32.5364, 44.4208),
    "rome": ("Rome", 41.9028, 12.4964),
}

MONTHS_GR = [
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


# ─────────────────────────────────────────────────────────────────────────────
# Date formatting helpers (module-level; used by both classes)
# ─────────────────────────────────────────────────────────────────────────────


def era(y: int) -> str:
    return f"{-y+1} BC" if y <= 0 else f"{y} AD"


def fmt_date(t) -> str:
    y, mo, d = t.tt_calendar()[:3]
    return f"{int(d):2d} {MONTHS_GR[mo-1]} {era(y)}"


def fmt_datetime(t) -> str:
    y, mo, d, H, Mi, S = t.tt_calendar()
    fh = H + Mi / 60 + S / 3600
    return f"{int(d):2d} {MONTHS_GR[mo-1]} {era(y)} {fh:05.2f}h TT"


# ─────────────────────────────────────────────────────────────────────────────
# CalendarEntry
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class CalendarEntry:
    """One Hebrew month as determined by first-crescent observation."""

    mi: int
    """Index of this month in the raw month_starts list produced by the engine."""

    hname: str
    """Hebrew month name (e.g. 'Nisan', 'Tishri', 'Adar II')."""

    am_yr: int
    """Jewish Anno Mundi year this month belongs to (astronomical year + 3761 for Tishri-anchored years)."""

    evening_jd: float
    """TT Julian Day of the sunset evening on which the crescent was first sighted (or would have been)."""

    greg_d: int
    """Proleptic Gregorian day-of-month of the crescent evening."""

    greg_mo: int
    """Proleptic Gregorian month number (1–12) of the crescent evening."""

    greg_yr: int
    """Proleptic Gregorian astronomical year (0 = 1 BC, -1 = 2 BC, etc.) of the crescent evening."""

    greg_str: str
    """Human-readable Gregorian date string, e.g. '14 Apr 3 BC'."""

    cat: str
    """Yallop visibility category: A (easily visible) through E (definitely not visible)."""

    q: float
    """Yallop q-factor: q = ARCV − f(W). Positive values indicate a visible crescent."""

    arcl: float
    """Topocentric moon–sun elongation in degrees at the moment of observation."""

    arcv: float
    """Arc of vision: moon altitude minus sun altitude (degrees) at the moment of observation."""

    W: float
    """Crescent width in arcminutes: SD × (1 − cos ARCL), where SD is the moon's topocentric semi-diameter."""

    moon_alt: float
    """Moon altitude above the horizon in degrees at the moment of observation."""

    moon_age_h: float
    """Hours elapsed since the astronomical new moon (conjunction) at the moment of observation."""

    lag_min: float
    """Moonset lag after sunset in minutes — a proxy for the window of naked-eye crescent visibility."""

    uncertain: bool
    """True when the Yallop category is C (borderline); the month start carries a ±1-day uncertainty."""

    note: str
    """Free-text annotation explaining any uncertainty or special condition for this month start."""

    days: int | None = field(default=None)
    """Length of this month in days (difference to the next month's evening_jd); None for the last entry."""

    fm_hday: int | None = field(default=None)
    """Hebrew day-of-month on which the full moon falls (1-indexed from evening_jd); None if not found."""

    fm_local_h: float | None = field(default=None)
    """Local solar time (UT1 + longitude offset, 0–24 h) of the full moon; None if not found."""

    intercalation_uncertain: bool = field(default=False)
    """True when this month is 1 Nisan and an astronomical sign (grain/Passover or
    equinox/Sukkot) that decided the two-out-of-three vote was within one day of its
    threshold, making the intercalation decision (add Adar II or not) genuinely ambiguous.
    In such years every subsequent month carries a ±1-month placement uncertainty."""

    sabbatical_transfer: bool = field(default=False)
    """True when this month is 1 Nisan and it was moved by one month (delayed or
    advanced) because an intercalation was transferred out of a Sabbatical or post-Sabbatical year
    (Tosefta Sanhedrin 2:9)."""

    intercalation_signs: list[str] = field(default_factory=list)
    """When this month is 1 Nisan and the month before it was rejected as Nisan (an
    Adar II was inserted), the signs of Tosefta Sanhedrin 2:2 that called for
    intercalating: any of "grain", "fruit", "equinox".  Empty otherwise."""

    pentecost_decisive: bool = field(default=False)
    """True when this month is 1 Nisan and the fruit/Pentecost sign decided the
    two-out-of-three vote (the grain and equinox signs disagreed).  The outcome then
    depends on the state of the harvest, which the fixed Pentecost date only
    approximates, so the intercalation is agriculturally uncertain."""


# ─────────────────────────────────────────────────────────────────────────────
# Sabbatical cycles
# ─────────────────────────────────────────────────────────────────────────────

# Astronomical year of a Tishri that began a Sabbatical year, per cycle.
#   Zuckermann (1857): Tishri 68 CE (so also 38/37 BC, Herod's siege).
#   Wacholder (1973):  Tishri 69 CE, one year later.
SABBATICAL_EPOCHS = {
    "zuckermann": 68,
    "wacholder": 69,
}
SABBATICAL_CYCLE_LABELS = {
    "zuckermann": "Zuckermann",
    "wacholder": "Wacholder",
}


def is_sabbatical_year(tishri_astro_year: int, cycle: str = "zuckermann") -> bool:
    """
    True if the Jewish year beginning at Tishri of the given astronomical year
    is a Sabbatical year in the given cycle (a key of SABBATICAL_EPOCHS), e.g.
    -2 → Tishri 3 BC – Tishri 2 BC (Zuckermann), -1 → 2 BC – 1 BC (Wacholder).
    """
    return (tishri_astro_year - SABBATICAL_EPOCHS[cycle]) % 7 == 0


def apply_sabbatical_transfer(
    nisan_starts: dict[int, int], n_months: int, cycle: str = "zuckermann"
) -> tuple[dict[int, int], dict[int, int], list[str]]:
    """
    Move intercalations out of Sabbatical and post-Sabbatical years
    (Tosefta Sanhedrin 2:9), using the given Sabbatical cycle.

    nisan_starts maps astronomical year → index of its 1 Nisan in month_starts.
    The Jewish year beginning at Tishri of year y is a leap year when
    nisan_starts[y+1] − nisan_starts[y] == 13.  For a Sabbatical year S, an
    Adar II in year S or S+1 is moved to the pre-Sabbatical year S−1 (delaying
    1 Nisan by a month in the years in between).  If S−1 is already a leap
    year, it is moved instead to year S+2, two years after the Sabbatical
    (advancing 1 Nisan by a month in the years in between).  If S+2 is also
    already a leap year, the intercalation is left in place.  n_months is the
    length of month_starts, bounding the shifted indices.

    Returns (new nisan_starts, {year: +1 delayed / −1 advanced Nisan}, log lines).
    """
    ns = dict(nisan_starts)
    shifted: dict[int, int] = {}
    log: list[str] = []

    def leap(y):
        return y in ns and y + 1 in ns and ns[y + 1] - ns[y] == 13

    def move(src: int, dst: int) -> list[int] | None:
        """Move the leap month from Tishri year src to dst; return shifted Nisan years."""
        if dst < src:
            years, delta = list(range(dst + 1, src + 1)), +1
        else:
            years, delta = list(range(src + 1, dst + 1)), -1
        if any(not (0 <= ns[y] + delta < n_months) for y in years):
            return None
        for y in years:
            ns[y] += delta
            shifted[y] = shifted.get(y, 0) + delta
        return years

    def name(y):
        return f"Tishri {era(y)} – Tishri {era(y + 1)}"

    for S in sorted(y for y in nisan_starts if is_sabbatical_year(y, cycle)):
        label = f"Sabbatical year {name(S)}"
        if not all(y in ns for y in range(S - 1, S + 4)):
            log.append(
                f"{label}: 1 Nisan of {era(S - 1)}–{era(S + 3)} not all computed; "
                f"cycle skipped"
            )
            continue
        for src, kind in ((S, "Sabbatical"), (S + 1, "post-Sabbatical")):
            if not leap(src):
                continue
            if not leap(S - 1):
                dst, dst_kind = S - 1, "pre-Sabbatical year"
            elif not leap(S + 2):
                dst, dst_kind = S + 2, "two years after the Sabbatical"
            else:
                log.append(
                    f"{label}: years before and two after the Sabbatical already "
                    f"intercalated; Adar II left in {kind} year"
                )
                continue
            years = move(src, dst)
            if years is None:
                log.append(f"{label}: transfer runs past computed months; skipped")
                continue
            verb = "delayed" if dst < src else "advanced"
            log.append(
                f"{label}: Adar II moved from {kind} year to {dst_kind} "
                f"({name(dst)}); Nisan {verb} in {', '.join(era(y) for y in years)}"
            )
    shifted = {y: d for y, d in shifted.items() if d != 0}
    return ns, shifted, log


# ─────────────────────────────────────────────────────────────────────────────
# HebrewCalendarEngine
# ─────────────────────────────────────────────────────────────────────────────


class HebrewCalendarEngine:
    """
    Owns the Skyfield ephemeris, observer, and all astronomical computations.
    Call build_calendar() to run the full pipeline and get a HebrewCalendarResult.
    """

    MOON_RADIUS_KM = 1737.4
    AU_KM = 149_597_870.7
    NISAN_WINDOW_DAYS = 40.0  # latest plausible Nisan start after spring equinox
    INTERCALATION_BOUNDARY_DAYS = 1.0  # flag intercalation as uncertain if a deciding equinox sign is within this many days of its threshold
    SYNODIC_MONTH_DAYS = 29.530589
    # Signs of Tosefta Sanhedrin 2:2, each read as a constraint on one festival.
    SIGNS = ("grain", "fruit", "equinox")
    SIGN_LABELS = {
        "grain": "grain/Passover",
        "fruit": "fruit/Pentecost",
        "equinox": "equinox/Sukkot",
    }
    SEQ_FROM_NISAN = [
        "Nisan",
        "Iyar",
        "Sivan",
        "Tammuz",
        "Av",
        "Elul",
        "Tishri",
        "Cheshvan",
        "Kislev",
        "Tevet",
        "Shevat",
        "Adar",
    ]
    # Leap-year sequence (from Nisan):
    # Nisan Iyar Sivan Tammuz Av Elul Tishri Cheshvan Kislev Tevet Shevat Adar-I Adar-II

    def __init__(
        self,
        location_key: str,
        start_year: int,
        end_year: int,
        equinox_buffer_days: float = 0.0,
        sabbatical_transfer: bool = False,
        sabbatical_cycle: str = "zuckermann",
        pentecost_earliest: tuple[int, int] = (5, 15),
    ):
        """
        Parameters
        ----------
        location_key : str
            Key into LOCATIONS (e.g. ``"jerusalem"``).
        start_year, end_year : int
            Astronomical years (0 = 1 BC) of the period of interest.
        equinox_buffer_days : float
            Ancient observers could not pinpoint the equinox to the hour; they
            used shadow lengths, star risings, or tradition, and may have placed
            the tekufah a day or two late.  Setting this to *n* allows a month
            whose full moon falls up to *n* days **before** the astronomical
            equinox to still qualify as Nisan — equivalent to assuming the
            ancient calendar reckoned the equinox that many days later than it
            actually occurred.  Default 0 (pure astronomical equinox rule).
        sabbatical_transfer : bool
            Move any intercalation that would fall in a Sabbatical or
            post-Sabbatical year to the preceding year, or to the year two
            years after the Sabbatical if the preceding year is already
            intercalary, per Tosefta Sanhedrin 2:9.  Default False.
        sabbatical_cycle : str
            Which Sabbatical cycle the transfer uses: ``"zuckermann"`` (default)
            or ``"wacholder"`` (one year later).
            The buffer applies to the grain/Passover sign (the spring equinox
            threshold moves ``equinox_buffer_days`` earlier) and to the
            equinox/Sukkot sign (the autumn equinox is reckoned
            ``equinox_buffer_days`` later, which makes that sign stricter).
        pentecost_earliest : (month, day)
            Earliest proleptic Gregorian date on which Shavuot may fall
            without the fruit sign of Tosefta Sanhedrin 2:2 calling for
            intercalation.  Default ``(5, 15)``, i.e. 15 May.
        """
        if sabbatical_cycle not in SABBATICAL_EPOCHS:
            raise ValueError(
                f"unknown sabbatical_cycle {sabbatical_cycle!r}; "
                f"choose from {sorted(SABBATICAL_EPOCHS)}"
            )
        self.start_year = start_year
        self.end_year = end_year
        self.equinox_buffer_days = equinox_buffer_days
        self.sabbatical_transfer = sabbatical_transfer
        self.sabbatical_cycle = sabbatical_cycle
        self.pentecost_earliest = tuple(pentecost_earliest)

        loc_name, loc_lat, loc_lon = LOCATIONS[location_key]
        self.loc_name = loc_name
        self.loc_lat = loc_lat
        self.loc_lon = loc_lon

        self.eph = load("de422.bsp")
        self.ts = load.timescale()
        self.sun = self.eph["sun"]
        self.moon = self.eph["moon"]
        self.earth = self.eph["earth"]

        obs_site = wgs84.latlon(loc_lat * N, loc_lon * E)
        self.observer = self.earth + obs_site

        # scan range: one extra year each side to get complete Hebrew years
        # (also the range of years whose 1 Nisan is computed)
        self._scan_y0 = start_year - 1
        self._scan_y1 = end_year + 1
        if sabbatical_transfer:
            # A Sabbatical year S can move 1 Nisan of years S..S+2, and deciding
            # it needs 1 Nisan of years S-1..S+3.  Widen the scan so every cycle
            # that can touch the displayed Nisans (start-1..end+1) is complete.
            relevant = [
                S
                for S in range(start_year - 3, end_year + 2)
                if is_sabbatical_year(S, sabbatical_cycle)
            ]
            if relevant:
                self._scan_y0 = min(self._scan_y0, min(relevant) - 1)
                self._scan_y1 = max(self._scan_y1, max(relevant) + 3)
        # Jan 1 so the first year's earliest Nisan candidate (up to a month
        # before the equinox month) is found.
        self._t_scan_start = self.ts.tt(self._scan_y0, 1, 1)
        # Nov 1 so the last year's Tishri (needed by the equinox sign) is found.
        self._t_scan_end = self.ts.tt(self._scan_y1, 11, 1)

        # (body target id, horizon_deg) → (cache_start_jd, cache_end_jd, setting_jds)
        self._setting_cache = {}

    # ── Low-level setting-time helpers ────────────────────────────────────────

    # Padding (days) around the scan range for the cached setting times, so
    # lookups near either end of the scan (crescent evenings up to 3 days after
    # the last new moon, plus a 1.5-day search window) stay inside the cache.
    _SETTING_CACHE_PAD_DAYS = 10.0

    def _settings_in(self, body, horizon_deg, jd_start, jd_end):
        """TT JDs of every setting of body through horizon_deg in [jd_start, jd_end]."""
        t, real = almanac.find_settings(
            self.observer,
            body,
            self.ts.tt_jd(jd_start),
            self.ts.tt_jd(jd_end),
            horizon_degrees=horizon_deg,
        )
        return t.tt[real]

    def _first_setting(self, body, horizon_deg, jd_start, jd_end):
        """
        First setting of body through horizon_deg (geometric altitude, no
        refraction) in [jd_start, jd_end].  Settings over the whole scan range
        are computed once per (body, horizon) with one vectorised
        almanac.find_settings call and cached; windows outside the cached
        range fall back to a direct search.  Returns a Skyfield Time or None.
        """
        key = (body.target, horizon_deg)
        cache = self._setting_cache.get(key)
        if cache is None:
            c0 = self._t_scan_start.tt - self._SETTING_CACHE_PAD_DAYS
            c1 = self._t_scan_end.tt + self._SETTING_CACHE_PAD_DAYS
            cache = (c0, c1, self._settings_in(body, horizon_deg, c0, c1))
            self._setting_cache[key] = cache
        c0, c1, jds = cache

        if not (c0 <= jd_start and jd_end <= c1):
            jds = self._settings_in(body, horizon_deg, jd_start, jd_end)

        i = np.searchsorted(jds, jd_start)
        if i < len(jds) and jds[i] <= jd_end:
            return self.ts.tt_jd(jds[i])
        return None

    # ── Astronomical event finders ────────────────────────────────────────────

    # NOTE on JD convention: floor(JD) is *noon* TT of that Julian Day.
    # Jerusalem sunset in TT depends strongly on ΔT: for 3 BC (ΔT≈3.5h) it falls
    # near d0+0.28, but for 1200 BC (ΔT≈10.3h) it falls near d0+0.58, and for
    # earlier dates it can exceed d0+1.0.  We search a full 1.5-day window from
    # noon TT.  Settings (descending crossings) naturally skip sunrise.

    def find_sunset(self, date_jd: float):
        """Sunset TT on the evening of the Julian Day containing date_jd."""
        d0 = np.floor(date_jd)
        return self._first_setting(self.sun, 0.0, d0, d0 + 1.5)

    def find_sun_at_minus5(self, date_jd: float):
        """When sun descends through –5° on the evening of date_jd."""
        d0 = np.floor(date_jd)
        return self._first_setting(self.sun, -5.0, d0, d0 + 1.5)

    def find_moonset(self, after_jd: float):
        """First moonset at or after after_jd (a TT JD, e.g. sunset time)."""
        return self._first_setting(self.moon, 0.0, after_jd - 0.01, after_jd + 0.35)

    def spring_equinox(self, astro_year: int):
        """Return the spring equinox time for an astronomical year."""
        t0 = self.ts.tt(astro_year, 2, 15)
        t1 = self.ts.tt(astro_year, 5, 15)
        times, events = almanac.find_discrete(t0, t1, almanac.seasons(self.eph))
        eq_times = times[events == 0]
        return eq_times[0] if len(eq_times) > 0 else None

    def autumn_equinox(self, astro_year: int):
        """Return the autumn equinox time for an astronomical year."""
        t0 = self.ts.tt(astro_year, 8, 15)
        t1 = self.ts.tt(astro_year, 11, 15)
        times, events = almanac.find_discrete(t0, t1, almanac.seasons(self.eph))
        eq_times = times[events == 2]
        return eq_times[0] if len(eq_times) > 0 else None

    def sukkot_margin_days(self, nisan_idx: int, month_starts: list, astro_year: int):
        """
        Days from the (buffered) autumn equinox to the sunset beginning 15 Tishri,
        if month_starts[nisan_idx] is 1 Nisan.  Positive means the equinox falls
        by 14 Tishri (Sukkot rule satisfied).  None if it cannot be evaluated.
        """
        tishri_idx = nisan_idx + 6
        if tishri_idx >= len(month_starts):
            return None
        eq = self.autumn_equinox(astro_year)
        if eq is None:
            return None
        # 15 Tishri begins at sunset on the 14th evening after the crescent evening.
        sunset = self.find_sunset(month_starts[tishri_idx]["evening_jd"] + 14)
        if sunset is None:
            return None
        return sunset.tt - (eq.tt + self.equinox_buffer_days)

    def passover_margin_days(self, nisan_idx: int, month_starts: list, eq_jd: float):
        """
        Days from the (buffered) spring equinox to the sunset ending 14 Nisan,
        if month_starts[nisan_idx] is 1 Nisan.  Positive means Passover falls on
        or after the equinox (grain sign satisfied).  None if not evaluable.
        """
        # 14 Nisan ends at sunset on the 14th evening after the crescent evening.
        sunset = self.find_sunset(month_starts[nisan_idx]["evening_jd"] + 14)
        if sunset is None:
            return None
        return sunset.tt - (eq_jd - self.equinox_buffer_days)

    def pentecost_jd(self, nisan_idx: int, month_starts: list) -> float:
        """
        Noon TT JD of the daytime of Shavuot, if month_starts[nisan_idx] is
        1 Nisan: the 50th day counting the omer from 16 Nisan.  evening_jd is
        noon TT of the crescent evening's civil date, so 1 Nisan's daytime is
        evening_jd + 1, 16 Nisan's is evening_jd + 16, and Shavuot's is
        evening_jd + 16 + 49.
        """
        return month_starts[nisan_idx]["evening_jd"] + 65

    def pentecost_margin_days(self, nisan_idx: int, month_starts: list) -> int:
        """
        Whole days from ``pentecost_earliest`` to Shavuot (proleptic Gregorian
        civil dates), if month_starts[nisan_idx] is 1 Nisan.  Zero or positive
        means Shavuot is on or after that date (fruit sign satisfied).
        """
        jd = self.pentecost_jd(nisan_idx, month_starts)
        y = self.ts.tt_jd(jd).tt_calendar()[0]
        m, d = self.pentecost_earliest
        return round(jd - self.ts.tt(y, m, d, 12).tt)

    def intercalation_signs(
        self, nisan_idx: int, month_starts: list, astro_year: int, eq_jd: float
    ) -> dict:
        """
        Evaluate the three signs of Tosefta Sanhedrin 2:2 for month_starts[nisan_idx]
        as a candidate 1 Nisan.  Returns {sign: (margin, fires)}, where margin is in
        days (None if it cannot be evaluated) and fires is True when the sign calls
        for intercalation.  A sign that cannot be evaluated does not fire.
        """
        grain = self.passover_margin_days(nisan_idx, month_starts, eq_jd)
        fruit = self.pentecost_margin_days(nisan_idx, month_starts)
        equinox = self.sukkot_margin_days(nisan_idx, month_starts, astro_year)
        return {
            "grain": (grain, grain is not None and grain <= 0),
            "fruit": (fruit, fruit < 0),
            "equinox": (equinox, equinox is not None and equinox <= 0),
        }

    # ── Yallop crescent-visibility criterion ──────────────────────────────────

    def yallop(self, t_obs) -> dict:
        """
        Yallop (1997) q-factor at observation time t_obs.
        Returns dict with q, cat, arcl, arcv, W, moon_alt, sun_alt.
        """
        obs = self.observer.at(t_obs)
        a_moon = obs.observe(self.moon).apparent()
        a_sun = obs.observe(self.sun).apparent()

        alt_m, _, dist_m = a_moon.altaz()
        alt_s, _, _ = a_sun.altaz()

        arcl = a_moon.separation_from(a_sun).degrees
        arcv = alt_m.degrees - alt_s.degrees

        sd_arcmin = (
            np.degrees(np.arctan(self.MOON_RADIUS_KM / (dist_m.au * self.AU_KM))) * 60
        )
        W = sd_arcmin * (1.0 - np.cos(np.radians(arcl)))  # crescent width, arcmin

        # Yallop (1997) q-factor.  The polynomial in W is the empirical "best-fit
        # arc of vision" (ARCV_min) derived by Yallop from Ilyas's (1994) dataset of
        # 295 historical crescent observations.  Its coefficients — 11.8371, 6.3226,
        # 0.7319, 0.1018 — are published constants from NAO Technical Note 69 (1997),
        # Table 1, and should not be adjusted.  q > 0 means the actual arc of vision
        # (ARCV) exceeds the minimum needed for naked-eye visibility at crescent width W.
        q = arcv - (11.8371 - 6.3226 * np.sqrt(W) + 0.7319 * W**3 - 0.1018 * W**4)

        if q > 0.216:
            cat = "A"
        elif q > -0.014:
            cat = "B"
        elif q > -0.160:
            cat = "C"
        elif q > -0.232:
            cat = "D"
        else:
            cat = "E"

        return {
            "q": q,
            "cat": cat,
            "arcl": arcl,
            "arcv": arcv,
            "W": W,
            "moon_alt": alt_m.degrees,
            "sun_alt": alt_s.degrees,
        }

    # ── First-crescent finder ─────────────────────────────────────────────────

    def first_crescent(self, nm_t) -> dict | None:
        """
        Given a new-moon Skyfield Time nm_t, find the first evening when the
        crescent is visible from the observer location.

        Returns a dict:
          evening_jd  – TT JD of the observing evening (floor of calendar date)
          evening_t   – Skyfield Time of the –5° sun moment
          day_offset  – days after conjunction (1, 2, or 3)
          yallop      – Yallop result dict for that evening
          moon_age_h  – hours since conjunction
          lag_min     – moonset lag after sunset (minutes)
          uncertain   – True if category C (±1 day)
          note        – human-readable note
        """
        nm_jd = nm_t.tt
        best = None
        second = None  # next day, for uncertainty

        for offset in range(1, 4):
            cand_jd = np.floor(nm_jd) + offset

            # Preferred observation time: sun at –5° (best crescent window)
            t_obs = self.find_sun_at_minus5(cand_jd)
            if t_obs is None:
                t_obs = self.find_sunset(cand_jd)
            if t_obs is None:
                continue

            moon_age_h = (t_obs.tt - nm_jd) * 24.0

            # Danjon limit: moon rarely visible if age < 13.5 h
            if moon_age_h < 13.5:
                continue

            v = self.yallop(t_obs)

            # Moon must be above horizon
            if v["moon_alt"] < 0:
                continue

            rec = {
                "evening_jd": cand_jd,
                "evening_t": t_obs,
                "day_offset": offset,
                "yallop": v,
                "moon_age_h": moon_age_h,
                "lag_min": None,  # filled in only for the returned record
                "uncertain": False,
                "note": "",
            }

            if v["cat"] in ("A", "B"):
                rec["lag_min"] = self._lag_minutes(cand_jd)
                return rec  # definite visibility
            elif v["cat"] == "C":
                if best is None:
                    best = rec
                    best["uncertain"] = True
                    best["note"] = "±1 day (borderline)"
                elif second is None:
                    second = rec
                # Continue to check if next day is firmer (A/B)
            else:
                # D or E: not visible; continue to next evening
                if best is None:
                    best = rec
                    best["uncertain"] = True
                    best["note"] = "visibility doubtful – possible ±1 day"

        # If best is C, check whether second (next day) is A/B → first day remains possible
        if best and best["yallop"]["cat"] == "C":
            best["note"] = "±1 day (borderline Yallop C)"
        if best:
            best["lag_min"] = self._lag_minutes(best["evening_jd"])
        return best

    def _lag_minutes(self, evening_jd: float) -> float:
        """Moonset lag after sunset (minutes) on the given evening; 0 if either is not found."""
        t_ss = self.find_sunset(evening_jd)
        t_ms = self.find_moonset(t_ss.tt) if t_ss is not None else None
        if t_ss is None or t_ms is None:
            return 0.0
        return (t_ms.tt - t_ss.tt) * 1440

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def _am_year_for_tishri(self, tishri_jd: float) -> int:
        """Jewish AM year that begins with this Tishri."""
        y = self.ts.tt_jd(tishri_jd).tt_calendar()[0]
        return y + 3761  # Tishri of astronomical year y → AM y+3761

    def build_calendar(self) -> "HebrewCalendarResult":
        """
        Run the full pipeline:
          1. Find all new/full moons in the scan range.
          2. Determine first-crescent date for each new moon.
          3. Compute spring equinoxes and identify 1 Nisan for each year.
          4. Assign Hebrew month names and AM years.
          5. Attach month lengths and full-moon dates.
        Returns a HebrewCalendarResult.
        """
        ts = self.ts

        # ── 1. New and full moons ─────────────────────────────────────────────
        print(
            f"Finding new moons ({era(self._scan_y0)} Jan → {era(self._scan_y1)} Nov)…",
            flush=True,
        )
        phase_times, phase_idx = almanac.find_discrete(
            self._t_scan_start, self._t_scan_end, almanac.moon_phases(self.eph)
        )
        new_moons = phase_times[phase_idx == 0]
        full_moons = phase_times[phase_idx == 2]
        full_moon_jds = full_moons.tt
        print(f"  Found {len(new_moons)} new moons.\n")

        # ── 2. First-crescent date per new moon ───────────────────────────────
        n_moons = len(new_moons)
        print(f"Computing first-crescent visibility for {n_moons} new moons…", flush=True)
        month_starts = []
        for i, nm in enumerate(new_moons):
            print(
                f"\r  [{i+1:{len(str(n_moons))}d}/{n_moons}]"
                f"  {100*(i+1)/n_moons:5.1f}%  {fmt_date(nm)}  ",
                end="",
                flush=True,
            )
            fc = self.first_crescent(nm)
            if fc:
                month_starts.append(fc)
        print(f"\r  Done — {len(month_starts)} months found.{' ' * 40}")

        # ── 3. Spring equinoxes ───────────────────────────────────────────────
        print("Computing spring equinoxes…", flush=True)
        equinoxes = {}
        for astro_yr in range(self._scan_y0, self._scan_y1 + 1):
            eq = self.spring_equinox(astro_yr)
            if eq is not None:
                equinoxes[astro_yr] = eq
                print(
                    f"  Spring equinox {astro_yr:+d} ({era(astro_yr)}): {fmt_datetime(eq)}"
                )
        print()

        # ── 4. Identify 1 Nisan for each year (Tosefta Sanhedrin 2:2) ───────
        print(
            "Choosing 1 Nisan by the two-out-of-three signs (Tosefta Sanhedrin 2:2; "
            f"Pentecost on/after {self.pentecost_earliest[1]} "
            f"{MONTHS_GR[self.pentecost_earliest[0] - 1]})…"
        )
        nisan_starts = {}           # astro_year → index into month_starts[]
        nisan_intercalation_uncertain = set()  # astro years with a borderline deciding sign
        nisan_signs: dict[int, list[str]] = {}  # astro year → signs that rejected the prior month
        pentecost_decisive = set()  # astro years where the fruit sign decided a vote

        def fmt_sign(name, margin, fires):
            mark = "✗" if fires else "✓"
            if margin is None:
                return f"{self.SIGN_LABELS[name]} n/a"
            if name == "fruit":
                return f"{mark} {self.SIGN_LABELS[name]} {margin:+d}d"
            return f"{mark} {self.SIGN_LABELS[name]} {margin:+.1f}d"

        prev_nisan = None
        for astro_yr, eq_t in sorted(equinoxes.items()):
            eq_jd = eq_t.tt
            if prev_nisan is not None:
                # The ordinary (non-intercalated) candidate is 12 months after the
                # previous 1 Nisan; rejecting it means inserting Adar II.
                idx0 = prev_nisan + 12
            else:
                # First year: no previous Nisan, so start from the first month
                # whose Passover (14 Nisan) ends less than a synodic month before
                # the (buffered) equinox.  Whether rejecting it amounts to an
                # intercalation is unknown, so no signs or flags are recorded.
                earliest = eq_jd - self.equinox_buffer_days - self.SYNODIC_MONTH_DAYS
                idx0 = next(
                    (i for i, ms in enumerate(month_starts) if ms["evening_jd"] + 14 >= earliest),
                    None,
                )
            if idx0 is None or idx0 >= len(month_starts):
                continue
            record = prev_nisan is not None
            chosen = None
            uncertain = False
            rejected_by: list[str] = []
            lines = []
            for idx in range(idx0, len(month_starts)):
                if month_starts[idx]["evening_jd"] > eq_jd + self.NISAN_WINDOW_DAYS:
                    break
                signs = self.intercalation_signs(idx, month_starts, astro_yr, eq_jd)
                if signs["equinox"][0] is None:
                    print(
                        f"  WARNING: equinox/Sukkot sign not evaluated for {era(astro_yr)} "
                        f"(Tishri or autumn equinox outside scan range)"
                    )
                fired = [n for n in self.SIGNS if signs[n][1]]
                # A sign decides the vote when the other two disagree.
                for n in self.SIGNS:
                    others = [signs[o][1] for o in self.SIGNS if o != n]
                    if others[0] == others[1]:
                        continue
                    margin = signs[n][0]
                    if not record:
                        continue
                    if n == "fruit":
                        pentecost_decisive.add(astro_yr)
                    elif margin is not None and abs(margin) < self.INTERCALATION_BOUNDARY_DAYS:
                        uncertain = True
                verdict = "intercalate" if len(fired) >= 2 else "accept"
                lines.append(
                    f"    candidate {fmt_date(ts.tt_jd(month_starts[idx]['evening_jd']))}:  "
                    + "  ".join(fmt_sign(n, *signs[n]) for n in self.SIGNS)
                    + f"  → {verdict}"
                )
                if len(fired) < 2:
                    chosen = idx
                    break
                rejected_by = fired
            if chosen is None:
                print(f"  WARNING: no acceptable 1 Nisan found for {era(astro_yr)}")
                for line in lines:
                    print(line)
                continue
            nisan_starts[astro_yr] = chosen
            prev_nisan = chosen
            if rejected_by and record:
                nisan_signs[astro_yr] = rejected_by
            if uncertain:
                nisan_intercalation_uncertain.add(astro_yr)
            flag = ""
            if uncertain:
                flag += (
                    f"  ⚠ intercalation uncertain (deciding equinox sign within "
                    f"{self.INTERCALATION_BOUNDARY_DAYS:.0f}d of threshold)"
                )
            if astro_yr in pentecost_decisive:
                flag += "  ⚠ Pentecost decisive: agricultural uncertainty"
            print(
                f"  1 Nisan {astro_yr} ({era(astro_yr)}): "
                f"{fmt_date(ts.tt_jd(month_starts[chosen]['evening_jd']))}  "
                f"(equinox {fmt_date(eq_t)}  buf {self.equinox_buffer_days:+.1f}d){flag}"
            )
            for line in lines:
                print(line)
        print()

        # ── 4b. Sabbatical-year transfer (Tosefta Sanhedrin 2:9) ──────────────
        sabbatical_shifted: dict[int, int] = {}
        if self.sabbatical_transfer:
            print(
                "Applying Sabbatical-year intercalation transfer "
                f"({SABBATICAL_CYCLE_LABELS[self.sabbatical_cycle]} cycle)…"
            )
            nisan_starts, sabbatical_shifted, log = apply_sabbatical_transfer(
                nisan_starts, len(month_starts), self.sabbatical_cycle
            )
            for line in log or ["no intercalation needed moving"]:
                print(f"  {line}")
            for y in sorted(sabbatical_shifted):
                # The equinox-boundary flag no longer describes the moved Nisan.
                nisan_intercalation_uncertain.discard(y)
                nisan_signs.pop(y, None)
                pentecost_decisive.discard(y)
                print(
                    f"  1 Nisan {y} ({era(y)}) now: "
                    f"{fmt_date(ts.tt_jd(month_starts[nisan_starts[y]]['evening_jd']))}"
                )
            print()

        # ── 5. Assign Hebrew month names ──────────────────────────────────────
        sorted_nisans = sorted(nisan_starts.items())
        name_map = {}  # month_index → {"name": str, "nisan_yr": int}

        for astro_yr, nisan_idx in sorted_nisans:
            for i, hname in enumerate(self.SEQ_FROM_NISAN):
                mi = nisan_idx + i
                if 0 <= mi < len(month_starts) and mi not in name_map:
                    name_map[mi] = {"name": hname, "nisan_yr": astro_yr}

        # Leap-year Adar II: if 13 months between consecutive Nisans
        for k in range(len(sorted_nisans) - 1):
            yr0, idx0 = sorted_nisans[k]
            yr1, idx1 = sorted_nisans[k + 1]
            n_months = idx1 - idx0
            if n_months == 13:
                adar2_idx = idx0 + 12
                if 0 <= adar2_idx < len(month_starts):
                    name_map[adar2_idx] = {"name": "Adar II", "nisan_yr": yr0}
            elif n_months != 12:
                print(f"  NOTE: {n_months} months between Nisan {yr0} and Nisan {yr1}")

        # ── 6. Assign AM years via Tishri anchors ─────────────────────────────
        tishri_indices = sorted(
            mi for mi, v in name_map.items() if v["name"] == "Tishri"
        )

        def am_year_for_month(mi: int) -> int:
            prev = [t for t in tishri_indices if t <= mi]
            if prev:
                return self._am_year_for_tishri(month_starts[max(prev)]["evening_jd"])
            nyr = name_map[mi]["nisan_yr"]
            return nyr + 3760  # Nisan of astro_yr nyr → AM nyr+3760 (approx)

        # ── 7. Build calendar list ────────────────────────────────────────────
        calendar: list[CalendarEntry] = []
        for mi in sorted(name_map.keys()):
            ms = month_starts[mi]
            ev_jd = ms["evening_jd"]
            ev_t = ts.tt_jd(ev_jd)
            y, mo, d = ev_t.tt_calendar()[:3]
            calendar.append(
                CalendarEntry(
                    mi=mi,
                    hname=name_map[mi]["name"],
                    am_yr=am_year_for_month(mi),
                    evening_jd=ev_jd,
                    greg_d=int(d),
                    greg_mo=mo,
                    greg_yr=y,
                    greg_str=fmt_date(ev_t),
                    cat=ms["yallop"]["cat"],
                    q=ms["yallop"]["q"],
                    arcl=ms["yallop"]["arcl"],
                    arcv=ms["yallop"]["arcv"],
                    W=ms["yallop"]["W"],
                    moon_alt=ms["yallop"]["moon_alt"],
                    moon_age_h=ms["moon_age_h"],
                    lag_min=ms["lag_min"],
                    uncertain=ms["uncertain"],
                    note=ms["note"],
                    intercalation_uncertain=(
                        name_map[mi]["name"] == "Nisan"
                        and name_map[mi]["nisan_yr"] in nisan_intercalation_uncertain
                    ),
                    sabbatical_transfer=(
                        name_map[mi]["name"] == "Nisan"
                        and name_map[mi]["nisan_yr"] in sabbatical_shifted
                    ),
                    intercalation_signs=(
                        list(nisan_signs.get(name_map[mi]["nisan_yr"], []))
                        if name_map[mi]["name"] == "Nisan"
                        else []
                    ),
                    pentecost_decisive=(
                        name_map[mi]["name"] == "Nisan"
                        and name_map[mi]["nisan_yr"] in pentecost_decisive
                    ),
                )
            )

        # Month lengths (days until next month start)
        for i in range(len(calendar) - 1):
            calendar[i].days = round(
                calendar[i + 1].evening_jd - calendar[i].evening_jd
            )

        # Full-moon day within each month
        for entry in calendar:
            ev_jd = entry.evening_jd
            window = entry.days if entry.days is not None else 17
            mask = (full_moon_jds >= ev_jd) & (full_moon_jds < ev_jd + window)
            hits = np.where(mask)[0]
            if len(hits):
                fm_jd = full_moon_jds[hits[0]]
                fm_t = ts.tt_jd(fm_jd)
                entry.fm_hday = int(fm_jd - ev_jd) + 1
                lon_offset_h = self.loc_lon / 15.0
                ut1_h = (fm_t.ut1 % 1) * 24
                entry.fm_local_h = (ut1_h + lon_offset_h) % 24

        return HebrewCalendarResult(
            calendar=calendar,
            loc_name=self.loc_name,
            loc_lat=self.loc_lat,
            loc_lon=self.loc_lon,
            start_year=self.start_year,
            end_year=self.end_year,
            sabbatical_transfer=self.sabbatical_transfer,
            sabbatical_cycle=self.sabbatical_cycle,
            pentecost_earliest=self.pentecost_earliest,
        )


# ─────────────────────────────────────────────────────────────────────────────
# HebrewCalendarResult
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class HebrewCalendarResult:
    """
    Holds the computed Hebrew calendar and handles all output formatting.
    """

    calendar: list[CalendarEntry]
    loc_name: str
    loc_lat: float
    loc_lon: float
    start_year: int
    end_year: int
    sabbatical_transfer: bool = False
    sabbatical_cycle: str = "zuckermann"
    pentecost_earliest: tuple[int, int] = (5, 15)

    SEP = "=" * 117

    def save(self, path: str | Path):
        """
        Save the calendar to a JSON file.
        The Skyfield timescale is not serialised; all other fields are included.
        Numpy scalars are coerced to native Python types.
        """

        def _default(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            raise TypeError(f"Not JSON serialisable: {type(obj)}")

        data = {
            "location": self.loc_name,
            "lat": self.loc_lat,
            "lon": self.loc_lon,
            "start_year": self.start_year,
            "end_year": self.end_year,
            "sabbatical_transfer": self.sabbatical_transfer,
            "sabbatical_cycle": self.sabbatical_cycle,
            "pentecost_earliest": list(self.pentecost_earliest),
            "calendar": [asdict(e) for e in self.calendar],
        }
        Path(path).write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=_default),
            encoding="utf-8",
        )
        print(f"Saved {len(self.calendar)} months → {path}")

    @classmethod
    def from_file(cls, path: str | Path) -> "HebrewCalendarResult":
        """
        Load a HebrewCalendarResult from a JSON file previously written by save().
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        # Ignore fields from older file versions (e.g. sukkot_intercalation).
        names = {f.name for f in fields(CalendarEntry)}
        return cls(
            calendar=[
                CalendarEntry(**{k: v for k, v in e.items() if k in names})
                for e in data["calendar"]
            ],
            loc_name=data["location"],
            loc_lat=data["lat"],
            loc_lon=data["lon"],
            start_year=data["start_year"],
            end_year=data["end_year"],
            sabbatical_transfer=data.get("sabbatical_transfer", False),
            sabbatical_cycle=data.get("sabbatical_cycle", "zuckermann"),
            pentecost_earliest=tuple(data.get("pentecost_earliest", (5, 15))),
        )

    def hebrew_date_for_jd(self, event_jd: float):
        """
        Return (month_name, AM_year, day_number) for a given TT JD,
        or (None, None, None) if outside the calendar's range.
        """
        cal = self.calendar
        for i in range(len(cal) - 1):
            if cal[i].evening_jd <= event_jd < cal[i + 1].evening_jd:
                day_num = int(event_jd - cal[i].evening_jd) + 1
                return cal[i].hname, cal[i].am_yr, day_num
        if cal and event_jd >= cal[-1].evening_jd:
            day_num = int(event_jd - cal[-1].evening_jd) + 1
            return cal[-1].hname, cal[-1].am_yr, day_num
        return None, None, None

    def print_calendar(self):
        """Print the full annotated calendar table."""
        SEP = self.SEP
        print(SEP)
        print(
            f"OBSERVATION-BASED HEBREW CALENDAR  ·  "
            f"~{era(self.start_year)} – {era(self.end_year)}  ·  "
            f"Observer: {self.loc_name}"
        )
        print("All dates proleptic Gregorian (evening of first crescent sighting).")
        print(
            "Jewish day begins at that sunset; Western date of same civil day is one day later."
        )
        print(SEP)
        print()

        # Only show AM years within the requested range.
        # Nisan(start_year) sits in AM start_year+3760;
        # Tishri(end_year) starts AM end_year+3761.
        am_first = self.start_year + 3760
        am_last = self.end_year + 3761
        current_am = None

        for row in self.calendar:
            if not (am_first <= row.am_yr <= am_last):
                continue

            if row.am_yr != current_am:
                current_am = row.am_yr
                astro_yr = current_am - 3761
                sab = (
                    f"  · Sabbatical year "
                    f"({SABBATICAL_CYCLE_LABELS[self.sabbatical_cycle]})"
                    if self.sabbatical_transfer
                    and is_sabbatical_year(astro_yr, self.sabbatical_cycle)
                    else ""
                )
                print()
                print(
                    f"  ── Jewish Year AM {current_am}  "
                    f"({era(astro_yr)} / {era(astro_yr+1)}){sab} ──"
                )
                print()
                print(
                    f"  {'Month':<14} {'Evening of first crescent':>26}  "
                    f"{'Full moon (d  LST)':>18}  "
                    f"{'Cat':>3}  {'q':>6}  {'ARCL':>6}  {'ARCV':>6}  "
                    f"{'W′':>5}"
                )
                print("  " + "─" * 88)

            eb = "±1d" if row.uncertain else "   "
            special = ""
            if row.hname == "Tishri":
                special = " ← civil new year"
            elif row.hname == "Nisan":
                special = " ← religious new year"
                if row.sabbatical_transfer:
                    special += " [moved: Sabbatical transfer]"
                if row.intercalation_signs:
                    special += f" [intercalated: {'+'.join(row.intercalation_signs)}]"
                if row.intercalation_uncertain:
                    special += " ⚠ uncertain"
                if row.pentecost_decisive:
                    special += " ⚠ Pentecost decisive"
            elif row.hname == "Adar II":
                special = " ← intercalary month (leap year)"

            if row.fm_hday is not None:
                fm_str = f"d{row.fm_hday:2d}  {row.fm_local_h:5.2f}h LST"
            else:
                fm_str = "        ??       "

            print(
                f"  1 {row.hname:<12} {row.greg_str:>26}  "
                f"{fm_str:>18}  "
                f"{row.cat:>3}  "
                f"{row.q:>6.3f}  "
                f"{row.arcl:>6.2f}°  "
                f"{row.arcv:>6.2f}°  "
                f"{row.W:>5.2f}  "
                f"{eb}{special}"
            )

    def print_notes(self):
        """Print the methodology and error-bar notes."""
        SEP = self.SEP
        print()
        print(SEP)
        print("NOTES")
        print(SEP)
        sab_note = (
            "\nSabbatical transfer (Tosefta Sanhedrin 2:9): ON.  An Adar II that would\n"
            "  fall in a Sabbatical or post-Sabbatical year is moved to the year before\n"
            "  the Sabbatical, or, if that year is already intercalary, to the year two\n"
            f"  years after it ({SABBATICAL_CYCLE_LABELS[self.sabbatical_cycle]} cycle: "
            f"Sabbatical years begin Tishri "
            f"{SABBATICAL_EPOCHS[self.sabbatical_cycle]} CE ± 7n).\n"
            if self.sabbatical_transfer else ""
        )
        pm, pd = self.pentecost_earliest
        am_first = self.start_year + 3760
        am_last = self.end_year + 3761
        decisive = [
            row for row in self.calendar
            if row.pentecost_decisive and am_first <= row.am_yr <= am_last
        ]
        if decisive:
            years = ", ".join(f"Nisan {row.greg_str.split(' ', 2)[2]}" for row in decisive)
            agri_note = (
                "\nAgricultural uncertainty: the fruit/Pentecost sign decided the vote for\n"
                f"  {years}.\n"
                f"  The fixed {pd} {MONTHS_GR[pm - 1]} threshold only approximates the state of the\n"
                "  orchards, which depended on each year's weather, so these intercalation\n"
                "  decisions could have gone either way; every later month carries a\n"
                "  ±1-month placement uncertainty.\n"
            )
        else:
            agri_note = ""
        print(f"""
Visibility criterion: Yallop (1997) NAO Technical Note 69.
  Evaluated at the moment the sun reaches –5° altitude (best crescent window).
  ARCL = topocentric moon–sun elongation.
  ARCV = moon altitude – sun altitude at that moment.
  W    = crescent width in arcminutes = SD × (1 – cos ARCL).
  q    = ARCV – (11.8371 – 6.3226√W + 0.7319W³ – 0.1018W⁴).

Intercalation rule used: Tosefta Sanhedrin 2:2 — "On account of two [signs]
  they intercalate, but on account of one they do not."  For a candidate
  1 Nisan each sign calls for intercalation when its festival would be early:
    grain/Passover   14 Nisan falls before the spring equinox (the equinox
                     comes on or after the sunset ending 14 Nisan).
    fruit/Pentecost  Shavuot (50th day from 16 Nisan) falls before {pd} {MONTHS_GR[pm - 1]}
                     (proleptic Gregorian).
    equinox/Sukkot   the autumn equinox comes on or after the sunset that
                     begins 15 Tishri (b. Sanhedrin 13a, Ravina on Aherim:
                     all of Sukkot must be in the new season).
  If two or three signs fire, Adar II is inserted and the next month is
  tried.  If 13 months intervene between consecutive Nisan starts, an
  Adar II is inserted before Nisan.
{agri_note}{sab_note}
Error bars:
  ±1 day   — Yallop category C (borderline crescent).  In practice the
              Sanhedrin would have received witness testimony; a ±1 day
              uncertainty means the crescent was either just detectable or
              just below the threshold.
  Firm     — Category A or B; crescent clearly visible or reliably so.

Observer: {self.loc_name} ({self.loc_lat:.4f}°N, {self.loc_lon:.4f}°E), sea level.
Ephemeris: JPL DE422.
""")

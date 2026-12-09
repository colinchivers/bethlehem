#!/usr/bin/env python3
"""exodus_search.py

Search the second millennium BC (2000–1001 BCE) for year pairs (Y, Y+W) where:
  • 15 Iyar of year Y begins on Shabbat (Friday evening)   ← manna (Exod 16:1)
  • 14 Nisan of year Y+W begins on Shabbat                 ← Passover in Canaan (Josh 5:10)

W is the length of the wilderness period in years. The traditional reading of
"40 years" (Num 14:33-34) may be a round/symbolic figure rather than a precise
count, so W can be searched over a range (--wilderness-min/--wilderness-max)
rather than fixed at 40.

Uses the same observation-based Hebrew calendar as HebrewCalendarEngine:
  Yallop (1997) crescent visibility criterion from Jerusalem, JPL DE422 ephemeris.

Runtime note
-----------
Building an observational calendar for ~1000 years takes ~15–40 minutes and
~900 MB RAM. Results are cached under exodus_cache/, one file per scan range
(and per EQUINOX_BUFFER_DAYS setting). A run reuses any cached file whose
range covers the requested --start/--end, so widening the range only forces
a rebuild the first time; subsequent runs at the same or a narrower range
load instantly. Previously built ranges are never overwritten.

Day-of-week convention
----------------------
JDN 0 = noon Monday.  JDN n % 7 == 4 → Friday noon/evening → start of Shabbat.
Hebrew day 15 of Iyar begins at evening_jd + 14; day 14 of Nisan at evening_jd + 13.

AM year convention
------------------
Iyar of spring Y BCE has am_yr = 3761 − Y.
Nisan W years later has am_yr = (3761 − Y) + W.
"""

import argparse
from pathlib import Path

from bethlehem import HebrewCalendarEngine, HebrewCalendarResult

CACHE_DIR = Path("exodus_cache")
LEGACY_CACHE_FILE = Path("exodus_calendar.json")

# Second millennium BC: 2000–1001 BCE = astronomical years -1999 to -1000.
# Canaan entry 40 years after the latest Exodus year reaches 961 BCE = -960.
DEFAULT_START_BCE = 1600
DEFAULT_END_BCE = 1200

# Ancient observers could not pinpoint the spring equinox precisely; their
# reckoning may have lagged the true equinox by a day or two.  Setting this
# to n allows the Nisan full moon to fall up to n days before the astronomical
# equinox and still qualify.  This value is baked into the cache filename, so
# changing it naturally invalidates old caches without needing a manual delete.
EQUINOX_BUFFER_DAYS = 0.0


# ── Build or load ─────────────────────────────────────────────────────────────


def _buf_tag() -> str:
    return f"{EQUINOX_BUFFER_DAYS:g}"


def _cache_path(scan_start: int, scan_end: int) -> Path:
    return CACHE_DIR / f"calendar_{scan_start}_{scan_end}_buf{_buf_tag()}.json"


def _find_usable_cache(scan_start: int, scan_end: int) -> Path | None:
    """Return the smallest cached calendar whose range covers [scan_start, scan_end]
    at the current EQUINOX_BUFFER_DAYS, or None if no such cache exists."""
    if not CACHE_DIR.exists():
        return None

    suffix = f"_buf{_buf_tag()}.json"
    best = None
    for path in CACHE_DIR.glob(f"calendar_*{suffix}"):
        stem = path.name[len("calendar_") : -len(suffix)]
        try:
            cached_start_s, cached_end_s = stem.split("_")
            cached_start, cached_end = int(cached_start_s), int(cached_end_s)
        except ValueError:
            continue
        if cached_start <= scan_start and cached_end >= scan_end:
            if best is None or (cached_end - cached_start) < (best[1] - best[0]):
                best = (cached_start, cached_end, path)
    return best[2] if best else None


def _migrate_legacy_cache() -> None:
    """One-time move of the old flat exodus_calendar.json into exodus_cache/."""
    if not LEGACY_CACHE_FILE.exists():
        return
    result = HebrewCalendarResult.from_file(LEGACY_CACHE_FILE)
    CACHE_DIR.mkdir(exist_ok=True)
    dest = _cache_path(result.start_year, result.end_year)
    if not dest.exists():
        LEGACY_CACHE_FILE.rename(dest)
        print(f"Migrated {LEGACY_CACHE_FILE} → {dest}")
    else:
        LEGACY_CACHE_FILE.unlink()


def build_or_load(scan_start: int, scan_end: int) -> HebrewCalendarResult:
    _migrate_legacy_cache()

    cached_path = _find_usable_cache(scan_start, scan_end)
    if cached_path is not None:
        print(f"Loading cached calendar from {cached_path} …")
        return HebrewCalendarResult.from_file(cached_path)

    dest = _cache_path(scan_start, scan_end)
    print(f"Building observational Hebrew calendar for astronomical years {scan_start}–{scan_end} …")
    print(f"Result will be cached to {dest} for future runs.")
    print("Expect ~15–40 minutes and ~900 MB RAM for a ~1000-year span.\n")

    CACHE_DIR.mkdir(exist_ok=True)
    engine = HebrewCalendarEngine(
        "avaris", scan_start, scan_end, equinox_buffer_days=EQUINOX_BUFFER_DAYS
    )
    result = engine.build_calendar()
    result.save(dest)
    return result


# ── Day-of-week helpers ───────────────────────────────────────────────────────


def is_shabbat_start(evening_jd: float) -> bool:
    """True if this evening is a Friday evening (= start of Shabbat).

    JDN 0 = noon Monday; JDN % 7 == 4 → Friday.  The evening of a Friday JD
    is the moment Shabbat begins.
    """
    return round(evening_jd) % 7 == 4


# ── Search ────────────────────────────────────────────────────────────────────


def search(
    result: HebrewCalendarResult, wilderness_min: int, wilderness_max: int
) -> list[dict]:
    """Return Exodus-year groups where 15 Iyar falls on Shabbat, each carrying
    the list of wilderness durations W in [wilderness_min, wilderness_max]
    for which 14 Nisan of year (Iyar + W) also falls on Shabbat."""
    # Build O(1) lookup by (am_yr, hname)
    index: dict[tuple[int, str], object] = {
        (e.am_yr, e.hname): e for e in result.calendar
    }

    groups = []
    for iyar in result.calendar:
        if iyar.hname != "Iyar":
            continue

        # 15 Iyar = day 15; day 1 starts at evening_jd, so day 15 at evening_jd + 14
        if not is_shabbat_start(iyar.evening_jd + 14):
            continue

        # BC year: am_yr = 3761 − BC_year  →  BC_year = 3761 − am_yr
        exodus_bc = 3761 - iyar.am_yr

        # Look up the Nisan of the Exodus year (2 months before Iyar in the
        # same AM year) to check whether its intercalation was uncertain.
        exodus_nisan = index.get((iyar.am_yr, "Nisan"))
        exodus_intercalation_uncertain = (
            exodus_nisan is not None and exodus_nisan.intercalation_uncertain
        )

        candidates = []
        for wilderness_years in range(wilderness_min, wilderness_max + 1):
            nisan_am = iyar.am_yr + wilderness_years
            nisan = index.get((nisan_am, "Nisan"))
            if nisan is None:
                continue

            # 14 Nisan = evening_jd + 13
            if not is_shabbat_start(nisan.evening_jd + 13):
                continue

            candidates.append(
                dict(
                    wilderness_years=wilderness_years,
                    canaan_bc=3761 - nisan_am,
                    nisan_am=nisan_am,
                    nisan1_greg=nisan.greg_str,
                    nisan_cat=nisan.cat,
                    nisan_uncertain=nisan.uncertain,
                    canaan_intercalation_uncertain=nisan.intercalation_uncertain,
                )
            )

        if not candidates:
            continue

        groups.append(
            dict(
                exodus_bc=exodus_bc,
                iyar_am=iyar.am_yr,
                iyar1_greg=iyar.greg_str,
                iyar_cat=iyar.cat,
                iyar_uncertain=iyar.uncertain,
                exodus_intercalation_uncertain=exodus_intercalation_uncertain,
                candidates=candidates,
            )
        )

    return groups


# ── Output ────────────────────────────────────────────────────────────────────


def print_results(
    groups: list[dict],
    exodus_bc_min: int,
    exodus_bc_max: int,
    wilderness_min: int,
    wilderness_max: int,
) -> None:
    filtered = [
        g for g in groups if exodus_bc_min <= g["exodus_bc"] <= exodus_bc_max
    ]

    wild_label = (
        f"{wilderness_min} years"
        if wilderness_min == wilderness_max
        else f"{wilderness_min}–{wilderness_max} years"
    )

    print()
    print("═" * 85)
    print("SHABBAT PAIRS  ·  15 Iyar (Exodus year) + 14 Nisan (Canaan entry)")
    print(
        f"{exodus_bc_max}–{exodus_bc_min} BC  ·  wilderness period: {wild_label}"
        "  ·  Jerusalem crescent calendar (DE422)"
    )
    print("═" * 85)

    if not filtered:
        print("\n  No pairs found.\n")
        return

    total_candidates = 0
    for g in filtered:
        exodus_flags = []
        if g["exodus_intercalation_uncertain"]:
            exodus_flags.append("Exodus yr ±1 month")
        if g["iyar_uncertain"]:
            exodus_flags.append(f"Iyar ±1d [{g['iyar_cat']}]")
        flag_str = f"   [{', '.join(exodus_flags)}]" if exodus_flags else ""

        print(f"\n  Exodus {g['exodus_bc']} BCE   ·   1 Iyar = {g['iyar1_greg']}{flag_str}")

        for c in g["candidates"]:
            total_candidates += 1
            cand_flags = []
            if c["canaan_intercalation_uncertain"]:
                cand_flags.append("Canaan yr ±1 month")
            if c["nisan_uncertain"]:
                cand_flags.append(f"Nisan ±1d [{c['nisan_cat']}]")
            cflag_str = f"   [{', '.join(cand_flags)}]" if cand_flags else ""

            print(
                f"      +{c['wilderness_years']:>2} yr  →  Canaan entry {c['canaan_bc']:>6} BCE"
                f"   ·   1 Nisan = {c['nisan1_greg']}{cflag_str}"
            )

    print(
        f"\n  Found {len(filtered)} Exodus year(s) with {total_candidates} possible "
        f"wilderness-entry date(s) in {exodus_bc_min}–{exodus_bc_max} BCE.\n"
    )

    # Also report any groups outside the filter (useful if the range needs extending)
    outside = [g for g in groups if g not in filtered]
    if outside:
        print(
            f"  ({len(outside)} additional Exodus year(s) found outside "
            f"{exodus_bc_min}–{exodus_bc_max} BCE — widen --start/--end to include them.)"
        )
    print()


# ── Entry point ───────────────────────────────────────────────────────────────


DEFAULT_WILDERNESS_YEARS = 40


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search for (Exodus, Canaan-entry) year pairs where 15 Iyar "
        "and 14 Nisan (wilderness_years later) both fall on Shabbat."
    )
    parser.add_argument(
        "--start",
        type=int,
        default=DEFAULT_START_BCE,
        help=f"earliest Exodus year to scan, in BCE (default: {DEFAULT_START_BCE})",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=DEFAULT_END_BCE,
        help=f"latest Exodus year to scan, in BCE (default: {DEFAULT_END_BCE})",
    )
    parser.add_argument(
        "--wilderness-min",
        type=int,
        default=DEFAULT_WILDERNESS_YEARS,
        help="shortest wilderness period to test, in years — the traditional "
        f"'40 years' may be symbolic rather than exact (default: {DEFAULT_WILDERNESS_YEARS})",
    )
    parser.add_argument(
        "--wilderness-max",
        type=int,
        default=DEFAULT_WILDERNESS_YEARS,
        help=f"longest wilderness period to test, in years (default: {DEFAULT_WILDERNESS_YEARS})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_bce, end_bce = args.start, args.end
    if start_bce <= end_bce:
        raise SystemExit(f"--start ({start_bce}) must be a larger BCE year than --end ({end_bce})")

    wilderness_min, wilderness_max = args.wilderness_min, args.wilderness_max
    if wilderness_min > wilderness_max:
        raise SystemExit(
            f"--wilderness-min ({wilderness_min}) must not exceed "
            f"--wilderness-max ({wilderness_max})"
        )
    if wilderness_min < 1:
        raise SystemExit(f"--wilderness-min ({wilderness_min}) must be at least 1")

    result = build_or_load(-start_bce, -end_bce)
    print(f"\nCalendar loaded: {len(result.calendar)} months.\n")

    print("Searching for Shabbat pairs …")
    groups = search(result, wilderness_min, wilderness_max)
    print_results(groups, end_bce, start_bce, wilderness_min, wilderness_max)


if __name__ == "__main__":
    main()

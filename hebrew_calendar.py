import argparse

from bethlehem import (
    HebrewCalendarEngine,
    HebrewCalendarResult,
    LOCATIONS,
    SABBATICAL_EPOCHS,
    fmt_date,
)

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def parse_month_day(text: str) -> tuple[int, int]:
    """Parse 'MM-DD' into (month, day)."""
    try:
        m, d = (int(x) for x in text.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected MM-DD, got {text!r}")
    if not (1 <= m <= 12 and 1 <= d <= 31):
        raise argparse.ArgumentTypeError(f"invalid month/day {text!r}")
    return m, d


def parse_args():
    p = argparse.ArgumentParser(
        description="Reconstruct the observation-based Hebrew lunisolar calendar.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Years use astronomical year numbering:
  3 BC = -2,  2 BC = -1,  1 BC = 0,  1 AD = 1,  2 AD = 2, ...
  3 AD = 3,   etc.

Examples:
  python hebrew_calendar.py                               # default: -3 to 0 (4 BC – 1 BC)
  python hebrew_calendar.py --start -5 --end 0
  python hebrew_calendar.py --location babylon
  python hebrew_calendar.py --location avaris --start -5 --end 0
  python hebrew_calendar.py --equinox-buffer 2            # equinox reckoning off by 2 days
  python hebrew_calendar.py --sabbatical-transfer         # no Adar II in Sabbatical/post-Sabbatical years
  python hebrew_calendar.py --sabbatical-transfer --sabbatical-cycle wacholder
  python hebrew_calendar.py --pentecost-earliest 05-20    # Shavuot must fall on/after 20 May
""",
    )
    p.add_argument(
        "--start",
        type=int,
        default=-3,
        metavar="ASTRO_YEAR",
        help="first equinox year to include (astronomical, default: -3 = 4 BC)",
    )
    p.add_argument(
        "--end",
        type=int,
        default=0,
        metavar="ASTRO_YEAR",
        help="last equinox year to include (astronomical, default: 0 = 1 BC)",
    )
    p.add_argument(
        "--location",
        choices=LOCATIONS.keys(),
        default="jerusalem",
        help="observation site (default: jerusalem)",
    )
    p.add_argument(
        "--equinox-buffer",
        type=float,
        default=0.0,
        metavar="DAYS",
        help=(
            "allow Passover to precede the spring equinox, and require the autumn "
            "equinox to precede 15 Tishri, by this many days (accounts for imprecise "
            "ancient equinox reckoning; default: 0)"
        ),
    )
    p.add_argument(
        "--sabbatical-transfer",
        action="store_true",
        help=(
            "move an intercalation from a Sabbatical or post-Sabbatical year to the "
            "year preceding the Sabbatical (or, if that year is already intercalary, "
            "to two years after the Sabbatical) (Tosefta Sanhedrin 2:9)"
        ),
    )
    p.add_argument(
        "--sabbatical-cycle",
        choices=SABBATICAL_EPOCHS.keys(),
        default="zuckermann",
        help=(
            "Sabbatical cycle used by --sabbatical-transfer: zuckermann "
            "(Sabbatical years begin Tishri 68 CE ± 7n, e.g. 3/2 BC) or wacholder "
            "(one year later, Tishri 69 CE ± 7n, e.g. 2/1 BC); default: zuckermann"
        ),
    )
    p.add_argument(
        "--pentecost-earliest",
        type=parse_month_day,
        default=(5, 15),
        metavar="MM-DD",
        help=(
            "earliest proleptic Gregorian date for Shavuot before the fruit sign "
            "(Tosefta Sanhedrin 2:2) calls for intercalation; default: 05-15"
        ),
    )
    p.add_argument(
        "--output",
        metavar="FILE",
        help="save results to a JSON file (e.g. calendar.json)",
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Key-events cross-reference (Star of Bethlehem)
# ─────────────────────────────────────────────────────────────────────────────


def print_key_events(result: "HebrewCalendarResult", ts) -> None:
    """
    Cross-reference key Star-of-Bethlehem candidate events against a computed
    HebrewCalendarResult.  Only printed when the result range covers 3–2 BC.
    ts is a Skyfield timescale (engine.ts).
    """
    if not (result.start_year <= -2 and result.end_year >= -1):
        return

    SEP = HebrewCalendarResult.SEP
    print(SEP)
    print("KEY ASTRONOMICAL EVENTS AND THEIR HEBREW CALENDAR DATES")
    print(SEP)
    print()

    events = [
        ("Jupiter heliacal rising", ts.tt(-2, 7, 28)),
        ("1st Jupiter–Regulus conjunction", ts.tt(-2, 9, 11)),
        ("2nd Jupiter–Regulus conjunction", ts.tt(-1, 2, 16)),
        ("3rd Jupiter–Regulus conjunction", ts.tt(-1, 5, 6)),
        ("Jupiter–Venus conjunction", ts.tt(-1, 6, 15)),
        ("Jupiter heliacal rising", ts.tt(-1, 8, 29)),
        ("Jupiter 1st station (retrograde)", ts.tt(-1, 12, 25)),
    ]

    for label, t_event in events:
        hmo, am_yr, hday = result.hebrew_date_for_jd(t_event.tt)
        greg_str = fmt_date(t_event)
        if hmo:
            print(f"  {label:<40} {greg_str}  →  {hday} {hmo} AM {am_yr}")
        else:
            print(f"  {label:<40} {greg_str}  →  (outside computed range)")
    print()


def main():
    args = parse_args()
    engine = HebrewCalendarEngine(
        args.location, args.start, args.end,
        equinox_buffer_days=args.equinox_buffer,
        sabbatical_transfer=args.sabbatical_transfer,
        sabbatical_cycle=args.sabbatical_cycle,
        pentecost_earliest=args.pentecost_earliest,
    )
    result = engine.build_calendar()
    result.print_calendar()
    result.print_notes()
    print_key_events(result, engine.ts)
    if args.output:
        result.save(args.output)


if __name__ == "__main__":
    main()

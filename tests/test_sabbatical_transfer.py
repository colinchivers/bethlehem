"""
Tests for the Sabbatical-year intercalation transfer (Tosefta Sanhedrin 2:9).
"""

from bethlehem import apply_sabbatical_transfer, is_sabbatical_year


def test_zuckermann_cycle():
    # Zuckermann: Sabbatical years begin Tishri 68 CE, Tishri 3 BC (astro -2), etc.
    assert is_sabbatical_year(68)
    assert is_sabbatical_year(-2)
    assert is_sabbatical_year(-37)  # 38/37 BC
    assert is_sabbatical_year(-163)  # 164/163 BC
    assert not is_sabbatical_year(69)  # Wacholder's year
    assert not is_sabbatical_year(-1)


def test_wacholder_cycle():
    # Wacholder: one year later than Zuckermann
    assert is_sabbatical_year(69, "wacholder")
    assert is_sabbatical_year(-1, "wacholder")  # 2/1 BC
    assert is_sabbatical_year(-36, "wacholder")  # 37/36 BC
    assert not is_sabbatical_year(68, "wacholder")
    assert not is_sabbatical_year(-2, "wacholder")


def _nisans(year0, gaps):
    """nisan_starts dict from a first year and a list of months between Nisans."""
    ns, idx = {year0: 0}, 0
    for k, g in enumerate(gaps, 1):
        idx += g
        ns[year0 + k] = idx
    return ns


S = -2  # Sabbatical year Tishri 3 BC – Tishri 2 BC


def test_leap_in_sabbatical_moved_back():
    # Tishri years S-1 .. S+2: lengths 12, 13, 12, 12
    ns = _nisans(S - 1, [12, 13, 12, 12])
    new, shifted, log = apply_sabbatical_transfer(ns, 100)
    assert shifted == {S: +1}
    assert [new[S], new[S + 1], new[S + 2], new[S + 3]] == [13, 25, 37, 49]
    assert len(log) == 1


def test_leap_in_post_sabbatical_moved_back():
    ns = _nisans(S - 1, [12, 12, 13, 12])
    new, shifted, _ = apply_sabbatical_transfer(ns, 100)
    assert shifted == {S: +1, S + 1: +1}
    assert [new[S], new[S + 1], new[S + 2], new[S + 3]] == [13, 25, 37, 49]


def test_no_leap_unchanged():
    ns = _nisans(S - 1, [13, 12, 12, 12])
    new, shifted, log = apply_sabbatical_transfer(ns, 100)
    assert new == ns and not shifted and not log


def test_sabbatical_leap_moved_forward_when_pre_sabbatical_leap():
    # S-1 and S both leap → S's Adar II goes to S+2
    ns = _nisans(S - 1, [13, 13, 12, 12])
    new, shifted, log = apply_sabbatical_transfer(ns, 100)
    assert shifted == {S + 1: -1, S + 2: -1}
    gaps = [new[y + 1] - new[y] for y in range(S - 1, S + 3)]
    assert gaps == [13, 12, 12, 13]
    assert "two years after" in log[0]


def test_post_sabbatical_leap_moved_forward_when_pre_sabbatical_leap():
    ns = _nisans(S - 1, [13, 12, 13, 12])
    new, shifted, _ = apply_sabbatical_transfer(ns, 100)
    assert shifted == {S + 2: -1}
    gaps = [new[y + 1] - new[y] for y in range(S - 1, S + 3)]
    assert gaps == [13, 12, 12, 13]


def test_left_in_place_when_both_targets_leap():
    ns = _nisans(S - 1, [13, 13, 12, 13])
    new, shifted, log = apply_sabbatical_transfer(ns, 100)
    assert new == ns and not shifted
    assert "left in Sabbatical year" in log[0]


def test_incomplete_range_skipped():
    ns = _nisans(S - 1, [12, 13, 12])  # Nisan S+3 missing
    new, shifted, log = apply_sabbatical_transfer(ns, 100)
    assert new == ns and not shifted
    assert "cycle skipped" in log[0]


def test_cycle_selects_sabbatical_year():
    # Leap year in Tishri 2 BC – 1 BC: Sabbatical under Wacholder, the
    # post-Sabbatical year under Zuckermann (S = -2).  Both move it to 3/2 BC
    # or 4/3 BC respectively.
    ns = _nisans(-3, [12, 12, 13, 12, 12])  # Tishri years -3 .. 1
    zk, zk_shift, _ = apply_sabbatical_transfer(ns, 100, "zuckermann")
    wa, wa_shift, _ = apply_sabbatical_transfer(ns, 100, "wacholder")
    assert zk_shift == {-2: +1, -1: +1}  # moved to 4/3 BC (Tishri year -3)
    assert wa_shift == {-1: +1}  # moved to 3/2 BC (Tishri year -2)
    assert zk[-2] - zk[-3] == 13
    assert wa[-1] - wa[-2] == 13

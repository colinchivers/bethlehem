"""
hip_stars.py

Fixed stars straight from the Hipparcos catalogue (ESA 1997, epoch J1991.25),
including proper motion and parallax. Proper motion matters over our time
spans: Regulus (~0.25″/yr) moves ~8′ by 1 BC and ~21′ by 3000 BC.

skyfield's hipparcos.URL (CDS) returns 404, so we fetch the identical file
from the CfA VizieR mirror instead (SHA-256 verified against China-VO).
Cached as hip_main.dat (~53 MB) next to the ephemerides.
"""

from skyfield.api import load, Star
from skyfield.data import hipparcos

HIPPARCOS_URL = "https://vizier.cfa.harvard.edu/ftp/cats/I/239/hip_main.dat"

# HIP numbers for the stars we use
REGULUS = 49669
SPICA = 65474

_df = None


def hip_star(hip_id: int) -> Star:
    """Return a skyfield Star for the given HIP number."""
    global _df
    if _df is None:
        print("Loading Hipparcos catalogue (will download ~53 MB on first run)…", flush=True)
        with load.open(HIPPARCOS_URL) as f:
            _df = hipparcos.load_dataframe(f)
    return Star.from_dataframe(_df.loc[hip_id])

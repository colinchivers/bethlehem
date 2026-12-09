#!/usr/bin/env python3
"""
Export daily RA/Dec positions of Sun, Moon, Jupiter, Venus, Mercury, Mars
from Jerusalem, 3 BC – Jan 1 BC, as JSON for interactive.html.

Coordinate system: equatorial RA/Dec (J2000), apparent from Jerusalem.
The HTML canvas maps RA → x (right-to-left, since east is left on sky charts)
and Dec → y.
"""

import json
import numpy as np
from skyfield.api import load, wgs84, N, E
from bethlehem import hip_star, REGULUS, SPICA


print("Loading DE422…", flush=True)
eph = load("de422.bsp")
ts = load.timescale()
print("Loaded.\n")

earth = eph["earth"]
sun   = eph["sun"]
moon  = eph["moon"]
jup   = eph["jupiter barycenter"]
ven   = eph["venus barycenter"]
mer   = eph["mercury barycenter"]
mar   = eph["mars barycenter"]

regulus = hip_star(REGULUS)
spica   = hip_star(SPICA)

# Virgo constellation stars — Hipparcos catalogue (HIP numbers)
VIRGO_STARS = {
    "spica":        hip_star(65474),
    "zavijava":     hip_star(57757),
    "porrima":      hip_star(61941),
    "auva":         hip_star(63090),
    "vindemiatrix": hip_star(63608),
    "heze":         hip_star(66249),
    "zaniah":       hip_star(60129),
    "syrma":        hip_star(69701),
    "mu_vir":       hip_star(71957),
    "tau_vir":      hip_star(68520),
    "109_vir":      hip_star(72220),
}

# Hydra constellation stars — Hipparcos catalogue (HIP numbers)
HYDRA_STARS = {
    "delta_hya":   hip_star(42313),
    "sigma_hya":   hip_star(42402),  # Minchir
    "eta_hya":     hip_star(42799),
    "epsilon_hya": hip_star(43109),  # Ashlesha
    "rho_hya":     hip_star(43234),
    "zeta_hya":    hip_star(43813),  # Hydrobius
    "theta_hya":   hip_star(45336),
    "alphard":     hip_star(46390),  # α Hya
    "iota_hya":    hip_star(47431),
    "lambda_hya":  hip_star(49841),
    "mu_hya":      hip_star(51069),
    "nu_hya":      hip_star(52943),
    "xi_hya":      hip_star(56343),
    "beta_hya":    hip_star(57936),
    "gamma_hya":   hip_star(64962),  # Naga
    "pi_hya":      hip_star(68895),
}

jerusalem = wgs84.latlon(31.7683 * N, 35.2137 * E)

# ---------------------------------------------------------------------------
# Date range: 1 Jan 3 BC (astro year -2) to 31 Jan 1 BC (astro year 0)
# We export one entry per day at midnight TT.
# ---------------------------------------------------------------------------
START = ts.tt(-2, 1, 1)   # 1 Jan 3 BC
END   = ts.tt(0, 1, 31)   # 31 Jan 1 BC

# Build list of integer JD values
import math
start_jd = math.floor(START.tt + 0.5)
end_jd   = math.floor(END.tt + 0.5)

days = list(range(start_jd, end_jd + 1))
print(f"Exporting {len(days)} days…")

times = ts.tt_jd(days)
observer = earth + jerusalem

def apparent_radec(body):
    astrometric = observer.at(times).observe(body)
    apparent = astrometric.apparent()
    ra, dec, _ = apparent.radec()
    return ra.hours, dec.degrees

# Compute for each body
bodies = {
    "sun":     sun,
    "moon":    moon,
    "jupiter": jup,
    "venus":   ven,
    "mercury": mer,
    "mars":    mar,
    "regulus": regulus,
    "spica":   spica,
}

results = {}
for name, body in bodies.items():
    print(f"  {name}…", flush=True)
    ra_h, dec_d = apparent_radec(body)
    # Round to 4 decimal places to keep file size reasonable
    results[name] = {
        "ra":  [round(float(v), 4) for v in ra_h],
        "dec": [round(float(v), 4) for v in dec_d],
    }

# Fixed Virgo stars — one apparent position at midpoint of date range
t_mid = ts.tt(-1, 7, 1)  # ~Jul 2 BC
virgo_positions = {}
for name, star in VIRGO_STARS.items():
    print(f"  {name} (fixed)…", flush=True)
    app = observer.at(t_mid).observe(star).apparent()
    ra, dec, _ = app.radec()
    virgo_positions[name] = {
        "ra":  round(float(ra.hours),   4),
        "dec": round(float(dec.degrees), 4),
    }

hydra_positions = {}
for name, star in HYDRA_STARS.items():
    print(f"  {name} (fixed)…", flush=True)
    app = observer.at(t_mid).observe(star).apparent()
    ra, dec, _ = app.radec()
    hydra_positions[name] = {
        "ra":  round(float(ra.hours),   4),
        "dec": round(float(dec.degrees), 4),
    }

# Moon illumination fraction (geocentric elongation → (1 - cos θ) / 2)
print("  moon_phase…", flush=True)
_moon_app = earth.at(times).observe(moon).apparent()  # type: ignore[union-attr]
_sun_app  = earth.at(times).observe(sun).apparent()   # type: ignore[union-attr]
_elong    = _moon_app.separation_from(_sun_app).degrees
moon_phase = list(np.round((1 - np.cos(np.radians(_elong))) / 2, 3).tolist())

# Also export the JD and calendar date for each day
def jd_to_calendar(jd):
    # Proleptic Gregorian via algorithm
    z = int(jd + 0.5)
    a = z + 32044
    b = (4*a + 3) // 146097
    c = a - (146097*b)//4
    d = (4*c + 3) // 1461
    e = c - (1461*d)//4
    m = (5*e + 2) // 153
    day   = e - (153*m + 2)//5 + 1
    month = m + 3 - 12*(m//10)
    year  = 100*b + d - 4800 + m//10
    return year, month, day

month_names = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

dates = []
for jd in days:
    y, m, d = jd_to_calendar(jd)
    # Convert astronomical year to BC label
    if y <= 0:
        label = f"{1 - y} B.C."
    else:
        label = f"A.D. {y}"
    dates.append(f"{d} {month_names[m-1]} {label}")

output = {
    "startJD": days[0],
    "dates": dates,
    "bodies": results,
    "moon_phase": moon_phase,
    "virgo_stars": virgo_positions,
    "hydra_stars": hydra_positions,
}

out_path = "ephemeris_data.json"
with open(out_path, "w") as f:
    json.dump(output, f, separators=(",", ":"))

import os
size_mb = os.path.getsize(out_path) / 1e6
print(f"\nWrote {out_path} ({size_mb:.1f} MB, {len(days)} days)")

# Build standalone HTML with JSON embedded
import re
with open("interactive.html") as f:
    html = f.read()

json_str = json.dumps(output, separators=(",", ":"))
inline_script = f"<script>const EPH_INLINE={json_str};</script>"

# Replace the fetch(...) block with direct assignment from the inline data
html = re.sub(
    r"fetch\('ephemeris_data\.json'\)\s*\n"
    r"\s*\.then\(r=>r\.json\(\)\)\s*\n"
    r"\s*\.then\(data=>\{EPH=data;.*?\}\)\s*\n"
    r"\s*\.catch\(e=>console\.error\('Failed to load ephemeris:',e\)\);",
    "setTimeout(()=>{EPH=EPH_INLINE;if(EPH.virgo_stars)buildVirgo(EPH.virgo_stars);if(EPH.hydra_stars)buildHydra(EPH.hydra_stars);setT(209);},0);",
    html,
)

# Inject the data script just before the closing </head>
html = html.replace("</head>", f"{inline_script}\n</head>", 1)

standalone_path = "interactive_standalone.html"
with open(standalone_path, "w") as f:
    f.write(html)

standalone_mb = os.path.getsize(standalone_path) / 1e6
print(f"Wrote {standalone_path} ({standalone_mb:.1f} MB)")

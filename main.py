import gc
import os

# Single-threaded computation for numexpr/MKL/OpenMP: with multithreading enabled,
# FLORIS returned non-repeatable results in this environment (a different AEP at each
# run and sometimes NaN speeds and powers, i.e. AEP = 0). It must be set before
# importing numpy/numexpr.
for _var in ("NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import glob
import json
import re
import datetime
import warnings
from pathlib import Path
from math import pi, gamma
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")
from scipy.optimize import brentq
from scipy.interpolate import griddata
from pyproj import Transformer

# Ignore the numerical warnings (divisions by zero) raised by FLORIS and numpy
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide='ignore', invalid='ignore')

# --- WISDEM ---
import openmdao.api as om
from wisdem.nrelcsm.nrel_csm_mass_2015 import nrel_csm_2015
from wisdem.plant_financese.plant_finance import PlantFinance
from wisdem.landbosse.landbosse_omdao.landbosse import LandBOSSE

# --- FLORIS 4 ---
from floris import FlorisModel, WindRose


# ==============================================================================
# PART 1: WIND RESOURCE, COORDINATES AND TURBINE MODEL FOR FLORIS
# ==============================================================================
def get_utm_epsg_from_lonlat(lon, lat):
    """EPSG code of the UTM zone (WGS84) that contains the point: 326xx North, 327xx South."""
    utm_zone = int((lon + 180) / 6) + 1
    epsg = 32600 + utm_zone
    if lat < 0:
        epsg = 32700 + utm_zone
    return str(epsg)


def calculate_air_density_isa(site_elevation_m, hub_height_m=0.0):
    """
    Air density [kg/m3] as a function of the total altitude, using the
    International Standard Atmosphere (ISA / IEC 61400-12-1).
    """
    z_total = max(0.0, float(site_elevation_m) + float(hub_height_m))
    rho_0 = 1.225       # kg/m3 at sea level
    T_0 = 288.15        # K (15 °C)
    L = 0.0065          # K/m vertical temperature gradient
    g = 9.80665         # m/s2
    R = 287.058         # J/(kg*K)
    exponent = (g / (R * L)) - 1.0
    return rho_0 * (1.0 - (L * z_total) / T_0) ** exponent


def parse_wasp_lib(path):
    """Reads a .lib file (Generalized Wind Climate of the Global Wind Atlas, WAsP format):
    roughness classes, heights and, for each roughness, sector frequencies and Weibull
    parameters A and k at each height."""
    with open(path, "r", encoding="utf-8") as f:
        raw_lines = [row.strip() for row in f.readlines() if row.strip() != ""]
    header_idx = None
    for i, line in enumerate(raw_lines):
        parts = line.split()
        if len(parts) == 3:
            try:
                int(parts[0])
                int(parts[1])
                int(parts[2])
                header_idx = i
                break
            except ValueError:
                continue
    if header_idx is None:
        raise ValueError("Could not locate header in .lib file")

    n_rough, n_heights, n_sectors = map(int, raw_lines[header_idx].split())
    roughness_classes = np.array(list(map(float, raw_lines[header_idx + 1].split())))
    heights = np.array(list(map(float, raw_lines[header_idx + 2].split())))

    data_lines = raw_lines[header_idx + 3:]
    freq = np.zeros((n_rough, n_sectors))
    A = np.zeros((n_rough, n_heights, n_sectors))
    k = np.zeros((n_rough, n_heights, n_sectors))

    idx = 0
    for ir in range(n_rough):
        freq[ir, :] = list(map(float, data_lines[idx].split()))
        idx += 1
        for ih in range(n_heights):
            A[ir, ih, :] = list(map(float, data_lines[idx].split()))
            idx += 1
            k[ir, ih, :] = list(map(float, data_lines[idx].split()))
            idx += 1

    return {"roughness_classes": roughness_classes, "heights": heights,
            "n_sectors": n_sectors, "freq": freq, "A": A, "k": k}


def interpolate_at_height(lib_data, roughness, hub_height):
    """Frequency, A and k of each sector for the .lib roughness class closest to z0,
    linearly interpolated to the requested height (outside the .lib heights the nearest
    height is used)."""
    roughness_classes = lib_data["roughness_classes"]
    heights = lib_data["heights"]
    ir = int(np.argmin(np.abs(roughness_classes - roughness)))
    freq = lib_data["freq"][ir, :]

    if hub_height <= heights[0]:
        ih0, ih1, w = 0, 0, 0.0
    elif hub_height >= heights[-1]:
        ih0, ih1, w = len(heights) - 1, len(heights) - 1, 0.0
    else:
        ih1 = int(np.searchsorted(heights, hub_height))
        ih0 = ih1 - 1
        w = (hub_height - heights[ih0]) / (heights[ih1] - heights[ih0])

    A = (1 - w) * lib_data["A"][ir, ih0, :] + w * lib_data["A"][ir, ih1, :]
    k = (1 - w) * lib_data["k"][ir, ih0, :] + w * lib_data["k"][ir, ih1, :]
    return freq, A, k


def weibull_pdf(ws, A, k):
    """Weibull probability density with scale parameter A [m/s] and shape parameter k."""
    ws = np.maximum(ws, 1e-6)
    return (k / A) * (ws / A) ** (k - 1) * np.exp(-((ws / A) ** k))


def build_wind_rose_table(freq_sector, A_sector, k_sector, n_sectors, ws_bin_width=1.0, ws_max=27.0):
    """Frequency table (direction x speed) for FLORIS: the frequency of each sector is
    spread over the speed bins (centres 0.5 ... 26.5 m/s) with the Weibull of the sector.
    Returns the normalised table (sum 1), the directions and the bins."""
    sector_width = 360.0 / n_sectors
    wind_directions = np.arange(0, 360, sector_width)
    ws_bins = np.arange(ws_bin_width / 2, ws_max, ws_bin_width)
    freq_table = np.zeros((len(wind_directions), len(ws_bins)))
    for i_sec in range(len(wind_directions)):
        sector_freq = freq_sector[i_sec] / 100.0
        pdf = weibull_pdf(ws_bins, A_sector[i_sec], k_sector[i_sec])
        freq_table[i_sec, :] = sector_freq * (pdf / pdf.sum())
    return freq_table / freq_table.sum(), wind_directions, ws_bins


# Empirical correction of the Ct reconstructed with actuator disc theory.
# The Ct obtained by inverting Cp = 4a(1-a)^2 systematically underestimates the real one
# (tip losses, airfoil drag, "electrical" Cp < aerodynamic Cp).
# The factor is least-squares calibrated on the 8 library turbines that
# provide both Cp and Ct (NREL 5MW, IEA 3.4/10/15 MW, DTU 10MW, LEANWIND 8MW,
# NREL Bespoke 6MW, Vestas V82): ratio Ct_real/Ct_AD between 1.35 and 1.50,
# RMS error from 0.17 (without correction) to 0.064 (with correction).
CT_AD_CORRECTION = 1.39
CT_MAX = 0.95


def solve_induction_from_cp(cp):
    """Axial induction factor a (between 0 and 1/3) with Cp = 4a(1-a)^2 (actuator disc).
    Cp above the Betz limit is capped at 16/27; returns 0 if Cp <= 0."""
    if cp <= 0:
        return 0.0
    cp_clip = min(cp, 16.0 / 27.0)
    try:
        return brentq(lambda a: 4 * a * (1 - a) ** 2 - cp_clip, 0, 1 / 3)
    except ValueError:
        return 0.0


def build_turbine_dict(csv_path, rotor_diameter, hub_height, ws_max_table):
    """FLORIS turbine definition from the library .csv: power curve and Ct (from the Ct
    column of the file or, if it is missing, reconstructed from Cp with the actuator disc
    and the CT_AD_CORRECTION factor). The curves are extended with zero power and Ct up to
    the maximum speed of the wind rose. The '_curves' and '_ct_source' keys are only used
    for the output and must be removed before the dictionary is passed to FLORIS."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    ws = df["Wind Speed [m/s]"].values.astype(float)
    power_kw = df["Power [kW]"].values.astype(float)

    cp_col = df["Cp [-]"].values.astype(float) if "Cp [-]" in df.columns else np.full(len(ws), np.nan)
    ct_cols = [c for c in df.columns if c.lower() in ["ct [-]", "ct", "c_t"]]
    if ct_cols:
        ct = df[ct_cols[0]].values.astype(float)
        ct_ad = np.full(len(ws), np.nan)
        ct_source = "file"
    else:
        a = np.array([solve_induction_from_cp(c) for c in cp_col])
        ct_ad = np.clip(4 * a * (1 - a), 0.0, 1.0)                 # pure actuator disc
        ct = np.clip(CT_AD_CORRECTION * ct_ad, 0.0, CT_MAX)        # with empirical correction
        ct_source = f"actuator_disk_x{CT_AD_CORRECTION}"

    sort_idx = np.argsort(ws)
    ws = ws[sort_idx]
    power_kw = power_kw[sort_idx]
    ct = ct[sort_idx]
    # Curves for the output (before they are extended to the maximum speed of the table)
    curves = pd.DataFrame({
        "Wind Speed [m/s]": ws,
        "Power [kW]": power_kw,
        "Cp [-]": cp_col[sort_idx],
        "Ct used in FLORIS [-]": ct,
        "Ct actuator disk (uncorrected) [-]": ct_ad[sort_idx],
    })

    if ws_max_table > ws[-1]:
        ws = np.append(ws, ws_max_table)
        power_kw = np.append(power_kw, 0.0)
        ct = np.append(ct, 0.0)

    return {
        "_curves": curves,
        "_ct_source": ct_source,
        "turbine_type": "User_Defined_Turbine",
        "rotor_diameter": rotor_diameter,
        "hub_height": hub_height,
        "TSR": 8.0,
        "operation_model": "cosine-loss",
        "power_thrust_table": {
            "ref_air_density": 1.225,
            "ref_tilt": 5.0,
            "cosine_loss_exponent_yaw": 1.88,
            "cosine_loss_exponent_tilt": 1.88,
            "wind_speed": ws.tolist(),
            "power": power_kw.tolist(),
            "thrust_coefficient": ct.tolist(),
        },
    }


def latlon_to_utm(coords_latlon, epsg_code):
    """Converts a list of (lat, lon) into x, y coordinates [m] in the given UTM zone."""
    lats = [c[0] for c in coords_latlon]
    lons = [c[1] for c in coords_latlon]
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg_code}", always_xy=True)
    x, y = transformer.transform(lons, lats)
    return np.array(x), np.array(y)


# ------------------------------------------------------------------------------
# SIMPLIFIED LAYOUTS FOR AUTONOMOUS DESIGN
# ------------------------------------------------------------------------------
# Instead of entering the latitude and longitude of every turbine, a regular
# layout is generated around the plant centre. The turbine rows are
# perpendicular to the prevailing wind axis and the spacings are given in
# rotor diameters D: "along the wind" is the distance between one row and the
# next, "across the wind" the distance between turbines of the same row.
LAYOUT_OPTIONS = [
    ("grid", "Regular grid (rows and columns aligned)"),
    ("staggered", "Staggered grid (every other row shifted by half a spacing)"),
    ("row", "Single row perpendicular to the prevailing wind (ridges, coastlines)"),
    ("manual", "Coordinates of each turbine typed by hand (latitude and longitude)"),
]
DEFAULT_LAYOUT_CHOICE = 2               # staggered grid
DEFAULT_SPACING_ALONG_D = 7.0           # spacing between rows, along the wind [D]
DEFAULT_SPACING_CROSS_D = 4.0           # spacing between turbines of the same row [D]


def prevailing_wind_direction(freq_sector, A_sector, k_sector):
    """Direction the prevailing wind blows from [degrees from North], weighted on energy.

    The energy of each sector is proportional to f * A^3 * Gamma(1 + 3/k). For wakes
    only the axis matters, not the sense (wind from 270 or from 90 degrees lines up the
    turbines in the same way), so the doubled angles are averaged; of the two senses of
    the axis, the one on the side of the most energetic sector is returned."""
    n = len(freq_sector)
    theta = np.deg2rad(np.arange(n) * 360.0 / n)
    energy = np.array([f * A ** 3 * gamma(1.0 + 3.0 / k) for f, A, k in zip(freq_sector, A_sector, k_sector)])
    axis = (0.5 * np.degrees(np.arctan2(np.sum(energy * np.sin(2 * theta)),
                                        np.sum(energy * np.cos(2 * theta))))) % 180.0
    main_dir = np.degrees(theta[np.argmax(energy)])
    if abs((main_dir - axis + 180.0) % 360.0 - 180.0) > 90.0:
        axis += 180.0
    return float(axis % 360.0)


def generate_layout_local(layout_type, n_turb, rotor_diam, spacing_along_d, spacing_cross_d, n_rows):
    """Positions [m] in a local frame centred on the plant: u across the wind, v along the
    wind. If the turbines do not fill the last row, that row is centred on the columns
    of the others. Returns u, v, number of rows and number of columns."""
    s_along = spacing_along_d * rotor_diam
    s_cross = spacing_cross_d * rotor_diam
    n_rows = 1 if layout_type == "row" else max(1, min(int(n_rows), n_turb))
    n_cols = int(np.ceil(n_turb / n_rows))
    u, v = [], []
    rows_used = 0
    for r in range(n_rows):
        n_in_row = min(n_cols, n_turb - r * n_cols)
        if n_in_row <= 0:
            break
        rows_used += 1
        first_col = (n_cols - n_in_row) // 2
        shift = 0.5 * s_cross if (layout_type == "staggered" and r % 2 == 1) else 0.0
        for c in range(first_col, first_col + n_in_row):
            u.append(c * s_cross + shift)
            v.append(r * s_along)
    u, v = np.array(u), np.array(v)
    u -= 0.5 * (u.min() + u.max())
    v -= 0.5 * (v.min() + v.max())
    return u, v, rows_used, n_cols


def local_layout_to_latlon(u, v, wind_from_deg, center_lat, center_lon):
    """Rotates the local layout so that the v axis is aligned with the prevailing wind and
    converts it to (lat, lon) through the UTM coordinates of the centre."""
    a = np.deg2rad(wind_from_deg)
    east = u * np.cos(a) + v * np.sin(a)
    north = -u * np.sin(a) + v * np.cos(a)
    epsg = get_utm_epsg_from_lonlat(center_lon, center_lat)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_geo = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    x0, y0 = to_utm.transform(center_lon, center_lat)
    lons, lats = to_geo.transform(x0 + east, y0 + north)
    return [(float(la), float(lo)) for la, lo in zip(np.atleast_1d(lats), np.atleast_1d(lons))]


# ------------------------------------------------------------------------------
# EXISTING PLANTS (USWTDB) AND LOCAL TURBINE LIBRARY
# ------------------------------------------------------------------------------
def build_turbine_groups(farm_df):
    """
    Groups the turbines of a USWTDB plant by model (manufacturer, model, rated
    power, diameter, hub height), keeping for each group the indices of its
    positions in the order of the extracted coordinates.

    The groups are sorted by decreasing number of turbines (the first is the dominant one).
    Records with missing power, diameter or height (NaN in the .csv) are assigned
    to the dominant group, so that their position is not lost.

    Returns (groups, group_of_turbine, n_incomplete), or (None, None, 0) if
    no record has complete data.
    """
    cols = ['t_manu', 't_model', 't_cap', 't_rd', 't_hh']
    df = farm_df.reset_index(drop=True)
    complete = df[['t_cap', 't_rd', 't_hh']].notna().all(axis=1)
    if not complete.any():
        return None, None, 0

    # map(str) also turns NaN into text ("nan"), whatever the pandas version
    keys = df[cols].apply(lambda col: col.map(str)).agg(' | '.join, axis=1)
    counts = keys[complete].value_counts()   # sorted by decreasing frequency

    groups, key_to_gid = [], {}
    for key in counts.index:
        first = df[complete & (keys == key)].iloc[0]
        key_to_gid[key] = len(groups)
        groups.append({
            't_manu': first['t_manu'], 't_model': first['t_model'],
            't_cap': float(first['t_cap']), 't_rd': float(first['t_rd']), 't_hh': float(first['t_hh']),
            'indices': [],
        })

    group_of_turbine, n_incomplete = [], 0
    for i in range(len(df)):
        if complete.iloc[i]:
            gid = key_to_gid[keys.iloc[i]]
        else:
            gid = 0
            n_incomplete += 1
        groups[gid]['indices'].append(i)
        group_of_turbine.append(gid)

    for g in groups:
        g['count'] = len(g['indices'])
    return groups, np.array(group_of_turbine, dtype=int), n_incomplete


def print_turbine_groups(groups):
    """Prints the turbine models of the plant (the first is the dominant one) and the total power."""
    print("\n   --- TURBINE MODELS IN THE PLANT ---")
    for gi, g in enumerate(groups):
        tag = "DOMINANT" if gi == 0 else f"group {gi + 1}"
        print(f"   [{tag}] {g['count']:>3} x {g['t_manu']} {g['t_model']} "
              f"({g['t_cap']:.0f} kW, D={g['t_rd']:.1f} m, H={g['t_hh']:.1f} m)")
    tot_kw = sum(g['t_cap'] * g['count'] for g in groups)
    print(f"   Total installed power (USWTDB): {tot_kw / 1000:.1f} MW")


def extract_uswtdb_project_data(uswtdb_csv_path, farm_name):
    """
    Extracts coordinates and turbine models from the USWTDB database with a smart
    search (exact match, otherwise partial match).

    Returns (coords, groups, group_of_turbine): coords is the list of (lat, lon) of
    all turbines, groups the list of the models present (the first is the dominant
    one) and group_of_turbine the group index of each position in coords.
    """
    try:
        df = pd.read_csv(uswtdb_csv_path, low_memory=False)
        df['p_name'] = df['p_name'].astype(str).str.strip().str.lower()
        farm_name_clean = farm_name.strip().lower()

        # 1. Look for an EXACT match first (finds the 71-turbine "Indiana Crossroads")
        exact_df = df[df['p_name'] == farm_name_clean]
        if not exact_df.empty:
            farm_df = exact_df
        else:
            # 2. Otherwise use the partial search (e.g. "Foote Creek" -> "Foote Creek II, III, IV...")
            farm_df = df[df['p_name'].str.contains(farm_name_clean, regex=False, na=False)]

        if farm_df.empty:
            print(f"  [!] No plant matching '{farm_name}' found in the database.")
            return [], None, None

        # Print the actual names found, so that the user can check them
        matched_names = farm_df['p_name'].unique()
        matched_names_str = ", ".join([name.title() for name in matched_names])
        print(f"  [i] Matching projects found: {matched_names_str}")

        farm_df = farm_df.reset_index(drop=True)
        coords = list(zip(farm_df['ylat'], farm_df['xlong']))
        print(f"  [+] Found {len(coords)} turbines for the search '{farm_name.upper()}'.")

        groups, group_of_turbine, n_incomplete = build_turbine_groups(farm_df)
        if groups is None:
            print("  [!] No turbine of the plant has power, diameter and hub height defined.")
            return [], None, None
        if n_incomplete:
            print(f"  [!] {n_incomplete} turbines have incomplete data in the database: "
                  f"they are assigned to the dominant model and keep their position.")
        return coords, groups, group_of_turbine
    except Exception as e:
        print(f"  [!] Error while reading the USWTDB file: {e}")
        return [], None, None


def suggerisci_turbina_uswtdb(csv_path, target_kw, target_rotor_m, target_hub_m, top_n=3):
    """Prints the commercial USWTDB models closest to the target values (Euclidean distance
    on the relative deviations of power, diameter and hub height)."""
    try:
        df = pd.read_csv(csv_path, low_memory=False)
        cols = ['t_manu', 't_model', 't_cap', 't_rd', 't_hh']
        df_turbines = df[cols].dropna()
        df_unique = df_turbines.drop_duplicates(subset=['t_manu', 't_model']).copy()

        df_unique['distanza'] = np.sqrt(
            ((df_unique['t_cap'] - target_kw) / target_kw)**2 +
            ((df_unique['t_rd'] - target_rotor_m) / target_rotor_m)**2 +
            ((df_unique['t_hh'] - target_hub_m) / target_hub_m)**2
        )

        best_matches = df_unique.sort_values(by='distanza').head(top_n)
        print("\n   --- CLOSEST COMMERCIAL TURBINES (USWTDB) ---")
        for i, row in enumerate(best_matches.itertuples(), 1):
            match_score = max(0, (1 - row.distanza) * 100)
            print(f"   {i}. {row.t_manu} {row.t_model} "
                  f"({row.t_cap:.0f} kW, D={row.t_rd:.1f}m, H={row.t_hh:.1f}m) - Match: {match_score:.1f}%")
        return best_matches.iloc[0]
    except Exception as e:
        print(f"  [!] Error while suggesting turbines: {e}")
        return None


def suggerisci_file_turbina_locale(turb_base_dir, target_kw, target_rotor_m, target_hub_m, top_n=3):
    """Library .yaml files (onshore or offshore folder) closest to the target values, with
    the same distance used for the USWTDB; files without power, diameter or hub height
    are left out."""
    yaml_files = glob.glob(os.path.join(turb_base_dir, "*.yaml"))
    suggestions = []

    for yf in yaml_files:
        params = parse_turbine_yaml(yf)
        kw = params.get('rated_power', 0.0)
        rd = params.get('rotor_diameter', 0.0)
        hh = params.get('hub_height', 0.0)

        if kw == 0 or rd == 0 or hh == 0:
            continue

        if kw < 100.0:
            kw *= 1000.0
        kw_targ = target_kw * 1000.0 if target_kw < 100.0 else target_kw

        dist = np.sqrt(
            ((kw - kw_targ) / kw_targ)**2 +
            ((rd - target_rotor_m) / target_rotor_m)**2 +
            ((hh - target_hub_m) / target_hub_m)**2
        )
        suggestions.append({
            'file_path': yf, 'file_name': os.path.basename(yf),
            'dist': dist, 'kw': kw, 'rd': rd, 'hh': hh
        })

    if not suggestions:
        return []
    suggestions.sort(key=lambda x: x['dist'])
    return suggestions[:top_n]


def list_library_turbines(turb_base_dir):
    """Turbines of the local library (onshore or offshore folder) with power, diameter and
    hub height defined, sorted by power and diameter. The normalised curves of the
    generic IEC classes, which have no geometry, are left out as in the closest-match
    suggestions."""
    turbines = []
    for yf in glob.glob(os.path.join(turb_base_dir, "*.yaml")):
        params = parse_turbine_yaml(yf)
        kw = params.get('rated_power', 0.0)
        rd = params.get('rotor_diameter', 0.0)
        hh = params.get('hub_height', 0.0)
        if kw == 0 or rd == 0 or hh == 0:
            continue
        if kw < 100.0:
            kw *= 1000.0
        turbines.append({'file_path': yf, 'name': get_base_name(yf), 'kw': kw, 'rd': rd, 'hh': hh})
    turbines.sort(key=lambda t: (t['kw'], t['rd']))
    return turbines


# ==============================================================================
# PART 2: MASSES AND COSTS (WISDEM)
# ==============================================================================
def get_financial_parameters(turb_env):
    """Sets the financial and operational parameters according to the environment.

    Real fixed charge rate of the reference projects of the NREL Cost of Wind
    Energy Review, 2024 edition (NREL/TP-5000-91775): 6.50% land-based,
    6.76% offshore fixed-bottom."""
    if turb_env == 'offshore':
        return {
            "soft_cost_frac": 0.12,        # 12% for complex marine permits and environmental studies
            "opex_usd_kw_yr": 110.0,       # Marine logistics costs (SOV, helicopters, weather)
            "fixed_charge_rate": 0.0676    # NREL Cost of Wind Energy Review 2024, offshore fixed-bottom
        }
    else:
        return {
            "soft_cost_frac": 0.08,        # standard onshore 8%
            "opex_usd_kw_yr": 43.0,        # standard onshore O&M
            "fixed_charge_rate": 0.065     # NREL Cost of Wind Energy Review 2024, land-based
        }


def scalar(x):
    """Scalar value of an OpenMDAO output (array with a single element)."""
    return np.asarray(x).item()


def safe_set_openmdao(prob, name, val):
    """Sets an input of the OpenMDAO model; if the model has no such input, it is skipped."""
    try:
        prob.set_val(name, val)
    except Exception:
        try:
            prob[name] = val
        except Exception:
            pass


def turbine_cost_wisdem(rating_kw, rotor_m, hub_m, rated_rpm, t_class=2, blades=3):
    """Component masses [kg] and turbine capital cost (TCC, $/kW) with the NREL Cost and
    Scaling Model 2015 in WISDEM, for IEC class t_class. Tip speed and rotor torque are
    derived from rated power, diameter and rated RPM."""
    prob = om.Problem(reports=False)
    prob.model = nrel_csm_2015()
    prob.setup()

    max_tip_speed = (rated_rpm * pi * rotor_m) / 60.0
    rotor_torque = (rating_kw * 1000.0) / (rated_rpm * pi / 30.0)

    defaults = {
        "machine_rating": rating_kw,
        "rotor_diameter": rotor_m,
        "hub_height": hub_m,
        "tower_length": hub_m,
        "blade_number": blades,
        "turbine_class": t_class,
        "rated_rpm": rated_rpm,
        "rotor_speed": rated_rpm,
        "max_tip_speed": max_tip_speed,
        "rotor_torque": rotor_torque,
        "drivetrain_efficiency": 0.95,
        "max_efficiency": 0.94,
        "crane": True,
    }

    for name, val in defaults.items():
        safe_set_openmdao(prob, name, val)

    subcomponents = [
        "nrel_csm_mass.rotor_diameter", "nrel_csm_mass.bearing.rotor_diameter",
        "nrel_csm_mass.bedplate.rotor_diameter", "nrel_csm_mass.blade.rotor_diameter",
        "nrel_csm_mass.spinner.rotor_diameter", "nrel_csm_mass.torque.rotor_diameter",
        "nrel_csm_mass.yaw.rotor_diameter", "nrel_csm_mass.brake.rotor_torque",
        "nrel_csm_mass.gearbox.rotor_torque", "nrel_csm_mass.cover.machine_rating",
        "nrel_csm_mass.generator.machine_rating", "nrel_csm_mass.hss.machine_rating",
        "nrel_csm_mass.hvac.machine_rating", "nrel_csm_mass.lss.machine_rating",
        "nrel_csm_mass.torque.machine_rating", "nrel_csm_mass.transformer.machine_rating",
        "nrel_csm_mass.torque.max_tip_speed", "nrel_csm_mass.torque.max_efficiency",
        "nrel_csm_mass.tower.tower_length"
    ]

    for path in subcomponents:
        try:
            param_name = path.split(".")[-1]
            if param_name in defaults:
                prob.set_val(path, defaults[param_name])
        except Exception:
            pass

    prob.run_model()

    masses = {
        "blade_mass_kg": float(scalar(prob["blade_mass"])),
        "hub_system_mass_kg": float(scalar(prob["hub_system_mass"])),
        "rotor_mass_kg": float(scalar(prob["rotor_mass"])),
        "nacelle_mass_kg": float(scalar(prob["nacelle_mass"])),
        "tower_mass_kg": float(scalar(prob["tower_mass"])),
        "turbine_mass_kg": float(scalar(prob["turbine_mass"])),
    }

    tcc = float(scalar(prob["turbine_cost_kW"]))
    return masses, tcc


def calculate_bos_landbosse(rating_kw, rotor_m, hub_m, n_turbines, turbine_mass_kg):
    """Onshore Balance of System [$/kW] with LandBOSSE (WISDEM), which takes the power in MW
    and the mass in t. If the calculation fails, a fixed value of 386 $/kW is used."""
    prob = om.Problem(reports=False)
    prob.model = LandBOSSE()
    prob.setup()

    safe_set_openmdao(prob, "num_turbines", int(n_turbines))
    safe_set_openmdao(prob, "machine_rating", rating_kw / 1000.0)
    safe_set_openmdao(prob, "rotor_diameter", rotor_m)
    safe_set_openmdao(prob, "hub_height", hub_m)
    safe_set_openmdao(prob, "turbine_mass_total", turbine_mass_kg / 1000.0)

    try:
        prob.run_model()
        bos_usd_per_kw = float(scalar(prob.get_val("bos_capex_kW")))
    except Exception as e:
        print(f"[WARNING] LandBOSSE calculation failed: {e}. Using fallback BOS value.")
        bos_usd_per_kw = 386.0

    return bos_usd_per_kw


def calculate_bos_offshore(rating_kw, rotor_m, hub_m, n_turbines, water_depth, dist_shore_km):
    """
    Offshore Balance of System [$/kW] and substructure mass of each turbine [kg].
    Simplified model of the workflow, used in place of the ORBIT module of WISDEM: base
    cost per foundation type (monopile up to 60 m water depth, semi-submersible floater
    beyond) plus linear terms in water depth and distance to shore.
    """
    if water_depth <= 60.0:
        # Monopile + transition piece
        substructure_mass_kg = (1.3 * water_depth + 300.0) * (rotor_m / 100.0)**2 * 1000.0
        substructure_type = "Monopile"
        base_bos_usd_kw = 1200.0  # $/kW
    else:
        # Floating (semi-submersible)
        substructure_mass_kg = (20.0 * water_depth + 1500.0) * (rating_kw / 5000.0) * 1000.0
        substructure_type = "Floating Semi-Submersible"
        base_bos_usd_kw = 2100.0  # $/kW

    # Effect of water depth and distance to shore
    depth_penalty = water_depth * 12.0          # +12 $/kW per metre of depth
    distance_penalty = dist_shore_km * 15.0     # +15 $/kW per km of cable

    bos_usd_per_kw = base_bos_usd_kw + depth_penalty + distance_penalty

    return bos_usd_per_kw, substructure_mass_kg, substructure_type


def calculate_lcoe_wisdem(rating_kw, tcc, bos, aep_gwh, n_turbines, fin_params):
    """LCOE [$/MWh] with WISDEM PlantFinance. The soft costs (fraction of the direct CAPEX)
    are added to the BOS. The AEP is already net (wakes computed by FLORIS and losses
    applied), hence wake_loss_factor = 0."""
    prob = om.Problem(reports=False)
    g = om.Group()
    g.add_subsystem("plantfinance", PlantFinance(), promotes=["*"])
    prob.model = g
    prob.setup()

    direct_capex = tcc + bos
    soft_cost_kw = fin_params["soft_cost_frac"] * direct_capex
    bos_with_soft = bos + soft_cost_kw

    prob.set_val("machine_rating", rating_kw)
    prob.set_val("tcc_per_kW", tcc)
    prob.set_val("bos_per_kW", bos_with_soft)
    prob.set_val("opex_per_kW", fin_params["opex_usd_kw_yr"])
    prob.set_val("turbine_number", n_turbines)
    prob.set_val("plant_aep_in", aep_gwh * 1e6)                  # GWh -> kWh
    prob.set_val("fixed_charge_rate", fin_params["fixed_charge_rate"])
    prob.set_val("wake_loss_factor", 0.0)

    prob.run_model()
    return scalar(prob["lcoe"]) * 1000                           # $/kWh -> $/MWh


# ------------------------------------------------------------------------------
# TURBINE FILES AND TERMINAL INPUT
# ------------------------------------------------------------------------------
def parse_turbine_yaml(yaml_path):
    """Reads from the turbine .yaml the parameters used by the program (rated power,
    diameter, hub height, rated wind speed, tip speed, IEC class, ...), also accepting
    alternative key names. The file is read line by line, without a YAML library."""
    params = {}
    params['drivetrain'] = 'Geared'
    params['drivetrain_efficiency'] = 0.95

    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '#' in line:
                    line = line.split('#')[0].strip()
                if ':' in line:
                    key, val = [x.strip() for x in line.split(':', 1)]
                    if not val or val.lower() in ['#n/a', 'n/a', 'none', 'null', '']:
                        continue
                    try:
                        key_lower = key.lower()
                        if key_lower in ['rated_power', 'machine_rating', 'power_rated']:
                            params['rated_power'] = float(val)
                        elif key_lower in ['rotor_diameter', 'rotor_diam']:
                            params['rotor_diameter'] = float(val)
                        elif key_lower in ['hub_height', 'tower_length']:
                            params['hub_height'] = float(val)
                        elif key_lower in ['rated_wind_speed', 'v_rated']:
                            params['rated_wind_speed'] = float(val)
                        elif key_lower in ['max_tip_speed', 'tip_speed']:
                            params['max_tip_speed'] = float(val)
                        elif key_lower in ['rated_rpm', 'rotor_speed_rated', 'max_rotor_speed', 'rated_rotor_speed']:
                            params['rated_rpm'] = float(val)
                        elif key_lower in ['tsr', 'tsr_operational', 'tsr_rated', 'rated_tsr']:
                            params['tsr'] = float(val)
                        elif key_lower in ['iec_class', 'turbine_class']:
                            try:
                                params['iec_class'] = int(val)
                            except ValueError:
                                params['iec_class'] = val
                        elif key_lower == 'drivetrain':
                            params['drivetrain'] = val
                    except ValueError:
                        pass
    except Exception as e:
        print(f'Error reading YAML file: {e}')
    return params


def get_rated_ws_from_csv(csv_path, rated_power_kw):
    """Rated wind speed: first speed of the power curve at which 99% of the rated power
    is reached; None if there is none."""
    try:
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        ws = df["Wind Speed [m/s]"].values.astype(float)
        power = df["Power [kW]"].values.astype(float)
        for i in range(len(ws)):
            if power[i] >= rated_power_kw * 0.99:
                return ws[i]
    except Exception:
        pass
    return None


def prompt_float_with_fallback(prompt_msg, default_val=None):
    """Asks for a number. Enter returns default_val; without a default the question is repeated."""
    while True:
        user_input = input(prompt_msg).strip()
        if user_input == "":
            if default_val is not None:
                return default_val
            else:
                print("       [!] This field is required. Please enter a valid number.")
                continue
        try:
            return float(user_input)
        except ValueError:
            print("       [!] Invalid input. Please enter a valid number.")


def prompt_lat_lon(prompt_lat, prompt_lon):
    """Asks for latitude and longitude in decimal degrees until they are valid (latitude
    between -90 and 90, longitude between -180 and 180), warning if the two are swapped."""
    while True:
        lat = prompt_float_with_fallback(prompt_lat)
        lon = prompt_float_with_fallback(prompt_lon)
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            return lat, lon
        if -90.0 <= lon <= 90.0 and -180.0 <= lat <= 180.0:
            print(f"       [!] Latitude must be between -90 and 90: the two values may be swapped "
                  f"(latitude {lon:g}, longitude {lat:g}). Please enter them again.")
        else:
            print("       [!] Invalid coordinates: latitude between -90 and 90, longitude between -180 and 180. Please enter them again.")


def prompt_int_with_fallback(prompt_msg, default_val=None, min_val=1):
    """Like prompt_float_with_fallback, but only accepts integers >= min_val."""
    while True:
        val = prompt_float_with_fallback(prompt_msg, default_val)
        if float(val).is_integer() and val >= min_val:
            return int(val)
        print(f"       [!] Enter an integer greater than or equal to {min_val}.")


def prompt_generated_layout(wind_lib_path, site_roughness, rotor_diam, hub_height):
    """Autonomous design: asks for the layout type and its parameters.
    Returns (coords, layout_info), or (None, None) if the user chooses to type the
    coordinates of every turbine by hand."""
    print("\n   Turbine layout:")
    for i, (_, descr) in enumerate(LAYOUT_OPTIONS, 1):
        print(f"   [{i}] {descr}")
    while True:
        tok = input(f"   Choose the layout (Enter = {DEFAULT_LAYOUT_CHOICE}): ").strip() or str(DEFAULT_LAYOUT_CHOICE)
        if tok.isdigit() and 1 <= int(tok) <= len(LAYOUT_OPTIONS):
            break
        print("       [!] Invalid choice.")
    layout_type, layout_descr = LAYOUT_OPTIONS[int(tok) - 1]
    if layout_type == "manual":
        return None, None

    n_turb = prompt_int_with_fallback("   Number of turbines: ")
    center_lat, center_lon = prompt_lat_lon("   Latitude of the plant centre  (degrees, e.g. 38.5): ",
                                            "   Longitude of the plant centre (degrees, e.g. -102.3): ")

    # Prevailing wind from the .lib wind rose at the target hub height
    lib_data = parse_wasp_lib(wind_lib_path)
    f_sec, A_sec, k_sec = interpolate_at_height(lib_data, site_roughness, hub_height)
    wind_from_calc = prevailing_wind_direction(f_sec, A_sec, k_sec)
    print(f"   [i] Prevailing wind (energy-weighted, wind rose at {hub_height:.0f} m): "
          f"from {wind_from_calc:.0f} degrees")
    wind_from = prompt_float_with_fallback(
        f"   Prevailing wind direction [degrees from North] (Enter = {wind_from_calc:.0f}): ", wind_from_calc) % 360.0

    print(f"\n   Spacings in target rotor diameters (D = {rotor_diam:.0f} m). Typical values: 5-10 D between rows,")
    print("   along the wind, and 3-5 D between turbines of the same row; offshore spacings are usually larger.")
    if layout_type == "row":
        spacing_along_d, n_rows = 0.0, 1
    else:
        spacing_along_d = prompt_float_with_fallback(
            f"   Spacing between rows, along the wind [D] (Enter = {DEFAULT_SPACING_ALONG_D:g}): ", DEFAULT_SPACING_ALONG_D)
    spacing_cross_d = prompt_float_with_fallback(
        f"   Spacing between turbines of the same row [D] (Enter = {DEFAULT_SPACING_CROSS_D:g}): ", DEFAULT_SPACING_CROSS_D)
    if layout_type != "row":
        # by default the plant covers a roughly square area; fewer rows = fewer waked turbines
        rows_default = int(max(1, min(n_turb, round(np.sqrt(n_turb * spacing_cross_d / spacing_along_d)))))
        n_rows = prompt_int_with_fallback(
            f"   Number of rows perpendicular to the wind (Enter = {rows_default}): ", rows_default)

    u, v, rows_used, n_cols = generate_layout_local(layout_type, n_turb, rotor_diam,
                                                    spacing_along_d, spacing_cross_d, n_rows)
    coords = local_layout_to_latlon(u, v, wind_from, center_lat, center_lon)
    width_km = (u.max() - u.min()) / 1000.0
    depth_km = (v.max() - v.min()) / 1000.0
    print(f"   [+] {layout_descr}: {n_turb} turbines in {rows_used} rows of at most {n_cols} turbines")
    print(f"       Rows {spacing_along_d * rotor_diam:.0f} m apart, turbines {spacing_cross_d * rotor_diam:.0f} m apart "
          f"in a row | footprint {width_km:.2f} km (across the wind) x {depth_km:.2f} km (along the wind)")

    layout_info = {
        "source": "Generated",
        "type": layout_type,
        "description": layout_descr,
        "center_lat_lon": [center_lat, center_lon],
        "wind_from_deg": wind_from,
        "wind_from_deg_from_wind_rose": wind_from_calc,
        "rotor_diameter_for_spacing_m": rotor_diam,
        "spacing_between_rows_D": spacing_along_d,
        "spacing_in_row_D": spacing_cross_d,
        "n_rows": rows_used,
        "max_turbines_per_row": n_cols,
    }
    return coords, layout_info


# ------------------------------------------------------------------------------
# EDITABLE LAYOUT PROPOSAL (autonomous design)
# ------------------------------------------------------------------------------
# Before the simulation the script saves the layout proposal in the output folder
# (image with the numbered turbines and table with the model and position of each
# one). By giving the turbine numbers, their model can be changed (chosen by closeness
# to the target values or from the full library list), or their position;
# the proposal is updated after every change.
PROPOSAL_PNG = "layout_proposal.png"
PROPOSAL_CSV = "layout_proposal.csv"
MIN_SPACING_WARNING_D = 3.0     # warning if a turbine is closer than 3 D to another one


def save_with_fallback(save_fn, path):
    """Saves with save_fn(path). If the file is open in another program and cannot be
    overwritten (on Windows image viewers keep the file memory-mapped -> OSError 22,
    Excel locks it -> PermissionError), saves under a numbered name (_2, _3, ...).
    Returns the path actually written."""
    path = Path(path)
    candidates = [path] + [path.with_name(f"{path.stem}_{k}{path.suffix}") for k in range(2, 100)]
    for candidate in candidates:
        try:
            save_fn(candidate)
            return candidate
        except OSError:
            continue
    raise OSError(f"Cannot save {path.name}: close the programs that keep the proposal files open.")


def parse_turbine_selection(text, n_turb):
    """'5', 'T5', '3,7', '10-14', '1-3, 8' -> sorted 0-based indices; None if not valid."""
    selected = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        m = re.fullmatch(r"[Tt]?(\d+)(?:-[Tt]?(\d+))?", part)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        a, b = min(a, b), max(a, b)
        if a < 1 or b > n_turb:
            return None
        selected.update(range(a - 1, b))
    return sorted(selected) or None


def regroup_turbines(groups, group_of_turbine):
    """Removes the models left without turbines, sorts the groups by number of turbines
    (the first is the dominant one) and updates indices and counts."""
    counts = np.bincount(group_of_turbine, minlength=len(groups))
    order = [int(gi) for gi in np.argsort(-counts, kind="stable") if counts[gi] > 0]
    remap = {old: new for new, old in enumerate(order)}
    new_groups = [groups[gi] for gi in order]
    new_got = np.array([remap[int(g)] for g in group_of_turbine], dtype=int)
    for gi, g in enumerate(new_groups):
        g['indices'] = [int(i) for i in np.where(new_got == gi)[0]]
        g['count'] = len(g['indices'])
    return new_groups, new_got


def nearest_turbine_distances(coords, epsg_code):
    """Distance [m] from each turbine to the nearest one, and the index of the latter."""
    x, y = latlon_to_utm(coords, epsg_code)
    if len(x) < 2:
        return np.array([np.inf]), np.array([0])
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    np.fill_diagonal(d, np.inf)
    nearest = np.argmin(d, axis=1)
    return d[np.arange(len(x)), nearest], nearest


def write_layout_proposal(coords, groups, group_of_turbine, epsg_code, wind_from, out_dir, project_name):
    """Saves the layout proposal: image with the turbines numbered and coloured by model,
    table (CSV for Excel with Italian settings) with model, position and distance to the
    nearest turbine. Returns the paths of the image and of the table actually written."""
    x, y = latlon_to_utm(coords, epsg_code)
    x, y = x - x.min(), y - y.min()
    dist, nearest = nearest_turbine_distances(coords, epsg_code)

    rows = []
    for i, (lat, lon) in enumerate(coords):
        g = groups[group_of_turbine[i]]
        rows.append({
            "Turbine": f"T{i + 1}",
            "Group": f"G{group_of_turbine[i] + 1}",
            "Model": get_base_name(g['yaml_path']),
            "Power [kW]": round(g['rating_kw'], 0),
            "Rotor diameter [m]": round(g['rotor_diam'], 1),
            "Hub height [m]": round(g['hub_height'], 1),
            "Latitude": round(lat, 6),
            "Longitude": round(lon, 6),
            "X [m]": round(float(x[i]), 1),
            "Y [m]": round(float(y[i]), 1),
            "Nearest turbine": f"T{nearest[i] + 1}" if np.isfinite(dist[i]) else "",
            "Distance [m]": round(float(dist[i]), 1) if np.isfinite(dist[i]) else None,
            "Distance [D]": round(float(dist[i]) / g['rotor_diam'], 2) if np.isfinite(dist[i]) else None,
        })
    df_prop = pd.DataFrame(rows)
    csv_path = save_with_fallback(
        lambda p: df_prop.to_csv(p, index=False, sep=';', decimal=',', encoding="utf-8-sig"),
        Path(out_dir) / PROPOSAL_CSV)

    fig, ax = plt.subplots(figsize=(9, 9))
    colors = plt.cm.tab10.colors
    for gi, g in enumerate(groups):
        m = group_of_turbine == gi
        ax.scatter(x[m], y[m], s=120, color=colors[gi % len(colors)], edgecolor="black", zorder=3,
                   label=f"G{gi + 1}: {g['count']} x {get_base_name(g['yaml_path'])} "
                         f"({g['rating_kw']:.0f} kW, D {g['rotor_diam']:.0f} m, hub {g['hub_height']:.0f} m)")
    for i in range(len(coords)):
        ax.annotate(f"T{i + 1}", (x[i], y[i]), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9, fontweight="bold")
    span = max(float(x.max()), float(y.max()), 200.0)
    pad = 0.08 * span
    ax.set_xlim(-pad, x.max() + pad)
    ax.set_ylim(-pad, y.max() + pad + 0.25 * span)      # space at the top for the wind arrow
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xlabel("X towards East [m]")
    ax.set_ylabel("Y towards North [m]")
    ax.set_title(f"Layout proposal - {project_name}\n"
                 f"{len(coords)} turbines: give the number (T1...T{len(coords)}) to change the model or the position",
                 fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, frameon=False)
    if wind_from is not None:
        ins = ax.inset_axes([0.84, 0.82, 0.15, 0.15])
        ins.set_xlim(-1.3, 1.3)
        ins.set_ylim(-1.3, 1.3)
        ins.set_aspect("equal")
        ins.axis("off")
        a = np.deg2rad(wind_from)
        # the arrow points the way the prevailing wind blows
        ins.annotate("", xy=(-0.9 * np.sin(a), -0.9 * np.cos(a)), xytext=(0.9 * np.sin(a), 0.9 * np.cos(a)),
                     arrowprops=dict(arrowstyle="-|>", lw=2.5, color="tab:red"))
        ins.text(0, -1.3, f"wind from {wind_from:.0f}°", ha="center", va="top", fontsize=8)
    plt.tight_layout()
    try:
        png_path = save_with_fallback(lambda p: fig.savefig(str(p), dpi=200), Path(out_dir) / PROPOSAL_PNG)
    finally:
        plt.close(fig)
    return png_path, csv_path


def edit_layout_proposal(coords, groups, group_of_turbine, epsg_code, wind_from, out_dir, project_name,
                         turb_base_dir, turb_env, uswtdb_csv=None):
    """Editing loop of the proposal: the chosen turbines get a different model (one already
    present or a new one from the library) or a new position. Enter confirms.
    Returns coordinates, groups, group of each turbine and names of the proposal files."""
    coords = list(coords)
    group_of_turbine = np.array(group_of_turbine, dtype=int)
    print("\n3b. LAYOUT PROPOSAL")
    print("   You can keep the image and the table open while editing: if a file is open in another")
    print("   program, the updated proposal is saved under a numbered name (e.g. layout_proposal_2.png).")
    while True:
        groups, group_of_turbine = regroup_turbines(groups, group_of_turbine)
        png_path, csv_path = write_layout_proposal(coords, groups, group_of_turbine, epsg_code, wind_from,
                                                   out_dir, project_name)
        dist, nearest = nearest_turbine_distances(coords, epsg_code)
        print(f"\n   [+] Proposal saved: {png_path}")
        print(f"       Table with the model and position of each turbine: {csv_path.name}")
        for saved, default in ((png_path, PROPOSAL_PNG), (csv_path, PROPOSAL_CSV)):
            if saved.name != default:
                print(f"   [!] {default} is open in another program: the updated version is {saved.name}")
        for gi, g in enumerate(groups):
            print(f"       G{gi + 1}: {g['count']} x {get_base_name(g['yaml_path'])} "
                  f"({g['rating_kw']:.0f} kW, D {g['rotor_diam']:.0f} m, hub {g['hub_height']:.0f} m)")
        if np.isfinite(dist.min()):
            i_min = int(np.argmin(dist))
            print(f"       Minimum distance between turbines: {dist[i_min]:.0f} m (T{i_min + 1} - T{nearest[i_min] + 1})")

        sel = input("\n   Numbers of the turbines to change (e.g. 5, 3,7 or 10-14), Enter to confirm: ").strip()
        if not sel:
            print(f"   [+] Proposal confirmed ({png_path.name}, {csv_path.name}).")
            return coords, groups, group_of_turbine, [png_path.name, csv_path.name]
        idx = parse_turbine_selection(sel, len(coords))
        if idx is None:
            print(f"       [!] Invalid selection: use numbers between 1 and {len(coords)}, separated by commas or a hyphen.")
            continue
        for i in idx[:10]:
            g = groups[group_of_turbine[i]]
            near = (f"nearest turbine T{nearest[i] + 1} at {dist[i]:.0f} m ({dist[i] / g['rotor_diam']:.1f} D)"
                    if np.isfinite(dist[i]) else "")
            print(f"   T{i + 1}: {get_base_name(g['yaml_path'])} | {coords[i][0]:.5f}, {coords[i][1]:.5f} | {near}")
        if len(idx) > 10:
            print(f"   ... and {len(idx) - 10} more turbines")

        action = input("   [m] change model   [p] change position   (Enter = cancel): ").strip().lower()
        if action == "m":
            # Numbered list of the library turbines of the chosen environment (onshore or offshore folder)
            library = list_library_turbines(turb_base_dir)
            used = {os.path.normcase(os.path.abspath(g['yaml_path'])): gi for gi, g in enumerate(groups)}
            print(f"\n   Library turbines ({turb_env}):")
            for k, t in enumerate(library, 1):
                gi = used.get(os.path.normcase(os.path.abspath(t['file_path'])))
                tag = f"  <- G{gi + 1}, {groups[gi]['count']} turbines in the proposal" if gi is not None else ""
                print(f"   [{k:2d}] {t['name']:<40s} {t['kw']:6.0f} kW | D {t['rd']:5.1f} m | hub {t['hh']:5.1f} m{tag}")
            choice = input("   Number of the turbine to use (v = closest matches to a target power, diameter "
                           "and hub height; Enter = cancel): ").strip().lower()
            new_g = None
            if choice.isdigit() and 1 <= int(choice) <= len(library):
                t = library[int(choice) - 1]
                new_g = {'t_manu': 'Library', 't_model': t['name'], 't_cap': t['kw'], 't_rd': t['rd'],
                         't_hh': t['hh'], 'indices': list(idx), 'count': len(idx)}
                apply_turbine_file(new_g, t['file_path'], turb_base_dir)
            elif choice == "v":
                kw = prompt_float_with_fallback("   Target power (kW): ")
                if kw < 100.0:
                    kw *= 1000.0
                rd = prompt_float_with_fallback("   Target rotor diameter (m): ")
                hh = prompt_float_with_fallback("   Target hub height (m): ")
                if uswtdb_csv is not None and Path(uswtdb_csv).exists():
                    suggerisci_turbina_uswtdb(uswtdb_csv, kw, rd, hh)
                new_g = {'t_manu': 'Manual', 't_model': f'target {len(groups) + 1}', 't_cap': kw, 't_rd': rd,
                         't_hh': hh, 'indices': list(idx), 'count': len(idx)}
                select_turbine_file_for_group(new_g, len(groups), groups, turb_base_dir, turb_env, ask_reuse=False)
            else:
                print("   Change cancelled.")
                continue
            same = used.get(os.path.normcase(os.path.abspath(new_g['yaml_path'])))
            if same is not None:
                target_gi = same              # model already present: the turbines move to that group
            else:
                groups.append(new_g)
                target_gi = len(groups) - 1
            group_of_turbine[idx] = target_gi
            print(f"   [+] Turbine {', '.join(f'T{i + 1}' for i in idx)} -> {get_base_name(groups[target_gi]['yaml_path'])}")

        elif action == "p":
            mode = "1"
            if len(idx) == 1:
                mode = input("   [1] shift in metres towards East and North   [2] new coordinates (Enter = 1): ").strip() or "1"
            else:
                print("   All the selected turbines are moved by the same distance.")
            if mode == "2":
                coords[idx[0]] = prompt_lat_lon("   New latitude : ", "   New longitude: ")
            else:
                d_east = prompt_float_with_fallback("   Shift towards East [m] (negative = towards West, Enter = 0): ", 0.0)
                d_north = prompt_float_with_fallback("   Shift towards North [m] (negative = towards South, Enter = 0): ", 0.0)
                to_geo = Transformer.from_crs(f"EPSG:{epsg_code}", "EPSG:4326", always_xy=True)
                xs, ys = latlon_to_utm([coords[i] for i in idx], epsg_code)
                lons, lats = to_geo.transform(xs + d_east, ys + d_north)
                for i, la, lo in zip(idx, np.atleast_1d(lats), np.atleast_1d(lons)):
                    coords[i] = (float(la), float(lo))
            print(f"   [+] Position updated for {', '.join(f'T{i + 1}' for i in idx)}")
            dist, nearest = nearest_turbine_distances(coords, epsg_code)
            for i in idx:
                d_rot = groups[group_of_turbine[i]]['rotor_diam']
                if dist[i] < MIN_SPACING_WARNING_D * d_rot:
                    print(f"   [!] T{i + 1} is {dist[i]:.0f} m ({dist[i] / d_rot:.1f} D) from T{nearest[i] + 1}: "
                          f"below {MIN_SPACING_WARNING_D:.0f} D wakes and loads increase sharply.")
        else:
            print("   Change cancelled.")


# ==============================================================================
# PART 3: FILE SELECTION AND PLOTS
# ==============================================================================
def select_file_from_dir(directory, extension):
    """Lists the files with the given extension and returns the one chosen by number;
    exits the program if the folder does not exist or holds no suitable file."""
    if not os.path.exists(directory):
        print(f"\nERROR: Directory '{directory}' does not exist.")
        exit(1)

    files = glob.glob(os.path.join(directory, f"*{extension}"))
    if not files:
        print(f"\nNo {extension} files found in '{directory}'.")
        exit(1)

    print(f"\nAvailable files in '{directory}':")
    for i, f in enumerate(files):
        print(f"[{i}] {os.path.basename(f)}")

    while True:
        try:
            idx = int(input("\nEnter selection index: "))
            if 0 <= idx < len(files):
                return files[idx]
            else:
                print("Invalid index. Please try again.")
        except ValueError:
            print("Please enter a valid integer.")


def get_base_name(filename):
    """File name without folder and extension."""
    return os.path.splitext(os.path.basename(filename))[0]


def plot_wind_rose(wind_directions, freq_table, output_path):
    """Wind rose: frequency of each sector in %."""
    freq_per_sector = freq_table.sum(axis=1) * 100
    theta = np.deg2rad(wind_directions)
    width = (2 * pi) / len(wind_directions)

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    ax.bar(theta, freq_per_sector, width=width, bottom=0.0, alpha=0.7, edgecolor='black')
    ax.set_title("Wind Rose (Sector Frequency %)", va='bottom', fontsize=14)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300)
    plt.close(fig)


def plot_layout(x_coords, y_coords, output_path, groups=None, group_of_turbine=None):
    """Plant layout in relative UTM coordinates, with the turbines numbered and, if there
    are several models, coloured by model."""
    fig, ax = plt.subplots(figsize=(8, 8))

    if groups is None or len(groups) <= 1:
        ax.scatter(x_coords, y_coords, s=100, c='blue', marker='o', label='Turbine')
    else:
        colors = plt.cm.tab10.colors
        for gi, g in enumerate(groups):
            mask = group_of_turbine == gi
            label = f"{g['count']} x {g['t_model']}"
            if 'yaml_path' in g:
                label += f" -> {get_base_name(g['yaml_path'])}"
            ax.scatter(x_coords[mask], y_coords[mask], s=100, color=colors[gi % len(colors)],
                       marker='o', label=label)

    for i, (x, y) in enumerate(zip(x_coords, y_coords)):
        ax.annotate(f"T{i+1}", (x, y), textcoords="offset points", xytext=(5, 5), ha='center')

    ax.set_title("Wind Farm Layout (Relative UTM Coordinates)", fontsize=14)
    ax.set_xlabel("X [meters]")
    ax.set_ylabel("Y [meters]")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_aspect('equal', 'box')
    plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300)
    plt.close(fig)


def plot_turbine_curves(groups, output_path):
    """Power curve (top) and Cp/Ct (bottom) for each model used in FLORIS."""
    colors = plt.cm.tab10.colors
    fig, (ax_p, ax_c) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    for gi, g in enumerate(groups):
        c = g['curves']
        col = colors[gi % len(colors)]
        name = get_base_name(g['yaml_path'])
        ws = c["Wind Speed [m/s]"]
        ax_p.plot(ws, c["Power [kW]"], color=col, lw=2, label=f"G{gi + 1}: {name}")
        ax_c.plot(ws, c["Cp [-]"], color=col, lw=2, ls='-', label=f"G{gi + 1} $C_p$")
        ax_c.plot(ws, c["Ct used in FLORIS [-]"], color=col, lw=2, ls='--',
                  label=f"G{gi + 1} $C_t$ ({'file' if g['ct_source'] == 'file' else 'reconstructed, corrected'})")
        if g['ct_source'] != "file":
            ax_c.plot(ws, c["Ct actuator disk (uncorrected) [-]"], color=col, lw=1, ls=':',
                      label=f"G{gi + 1} $C_t$ actuator disk (uncorrected)")
    ax_p.set_ylabel("Power [kW]")
    ax_p.set_title("Turbine curves used in FLORIS", fontsize=14)
    ax_p.grid(True, linestyle='--', alpha=0.6)
    ax_p.legend(fontsize=8)
    ax_c.set_xlabel("Wind speed [m/s]")
    ax_c.set_ylabel("$C_p$, $C_t$ [-]")
    ax_c.set_ylim(0, 1.05)
    ax_c.grid(True, linestyle='--', alpha=0.6)
    ax_c.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=300)
    plt.close(fig)


def set_floris_reference_height(fmodel, reference_height):
    """
    With a single hub height, the hub height is used as reference height (FLORIS
    default setting). With different heights FLORIS does not allow this: the wind stays
    defined at the reference height and is brought to each hub with the shear profile
    of the model (exponent 0.12 in the default configuration).
    """
    hub_heights = np.unique(np.round(np.asarray(fmodel.core.farm.hub_heights), 6))
    if len(hub_heights) == 1:
        fmodel.assign_hub_height_to_ref_height()
    else:
        fmodel.core.flow_field.reference_wind_height = reference_height


def plot_wakes_top_wind_speeds(x_turb, y_utm_norm, turbine_types, reference_height, ws_bins, wind_directions, freq_table, output_dir):
    """Wake maps on the horizontal plane at the reference height, for the most frequent
    direction and the speed bins closest to 5.5, 7.5, 9.5, 11.5 and 13.5 m/s
    (one file per speed)."""
    print("   Generating wake velocity flow field plots (Wind Speeds)...")
    plt.close('all')

    dominant_dir_idx = np.argmax(freq_table.sum(axis=1))
    dominant_wd = wind_directions[dominant_dir_idx]

    target_ws_list = [5.5, 7.5, 9.5, 11.5, 13.5]
    selected_ws = []
    for target in target_ws_list:
        closest_ws = min(ws_bins, key=lambda x: abs(x - target))
        if closest_ws not in selected_ws:
            selected_ws.append(closest_ws)

    gx_min, gx_max = float(x_turb.min()) - 1000.0, float(x_turb.max()) + 1000.0
    gy_min, gy_max = float(y_utm_norm.min()) - 1000.0, float(y_utm_norm.max()) + 3500.0

    res_x, res_y = 300, 300
    x_lin = np.linspace(gx_min, gx_max, res_x)
    y_lin = np.linspace(gy_min, gy_max, res_y)
    X, Y = np.meshgrid(x_lin, y_lin)

    for ws in selected_ws:
        try:
            temp_model = FlorisModel(configuration="defaults")
            temp_model.set(
                layout_x=x_turb,
                layout_y=y_utm_norm,
                wind_speeds=np.array([ws]),
                wind_directions=np.array([dominant_wd]),
                turbulence_intensities=np.array([0.06]),
                turbine_type=turbine_types,
                reference_wind_height=reference_height
            )
            set_floris_reference_height(temp_model, reference_height)
            temp_model.run()

            horizontal_plane = temp_model.calculate_horizontal_plane(
                height=reference_height,
                x_resolution=res_x,
                y_resolution=res_y
            )

            df = horizontal_plane.df
            points = np.column_stack((df['x1'].values, df['x2'].values))
            values = df['u'].values

            U_grid = griddata(points, values, (X, Y), method='nearest')

            fig, ax = plt.subplots(figsize=(10, 8), dpi=200)

            min_v = max(0.0, float(ws) * 0.35)
            max_v = float(ws)
            c = ax.pcolormesh(X, Y, U_grid, cmap='turbo', shading='auto', vmin=min_v, vmax=max_v)

            ax.scatter(x_turb, y_utm_norm, color='black', s=40, zorder=5)
            for i, (xt, yt) in enumerate(zip(x_turb, y_utm_norm)):
                ax.annotate(f"T{i+1}", (xt, yt), textcoords="offset points", xytext=(5, 5), fontsize=9, color='black', weight='bold', zorder=6)

            cbar = fig.colorbar(c, ax=ax, extend='both', location='left', pad=0.08)
            cbar.set_label('Wind Speed [m/s]', rotation=90, labelpad=12, fontsize=12)

            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("right")

            ax.set_title(f"Plant Wakes - Wind Speed: {ws:.1f} m/s (Dir: {dominant_wd:.1f}°)", fontsize=14)
            ax.set_xlabel("X [meters]", fontsize=12)
            ax.set_ylabel("Y [meters]", fontsize=12)

            ax.set_xlim(gx_min + 500, gx_max - 500)
            ax.set_ylim(gy_min + 500, gy_max - 500)

            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, linestyle=':', alpha=0.5)

            plot_path = Path(output_dir) / f"wake_map_ws_{ws:.1f}ms.png"
            plt.savefig(str(plot_path), bbox_inches='tight')

            plt.close(fig)
            del temp_model, horizontal_plane, df, U_grid
            gc.collect()

            print(f"       -> Saved wake map: {plot_path.name}")
        except Exception as e:
            print(f"       [!] Failed to plot wake for {ws} m/s: {e}")
            plt.close('all')


def plot_wakes_top_directions(x_turb, y_utm_norm, turbine_types, reference_height, ws_bins, wind_directions, freq_table, output_dir):
    """Wake maps for the four most frequent directions at the median wind speed:
    one file per direction and a 2x2 comparison grid."""
    print("   Generating wake flow plots for TOP 4 dominant wind directions...")
    plt.close('all')

    sector_frequencies = freq_table.sum(axis=1) * 100.0
    top4_indices = np.argsort(sector_frequencies)[::-1][:4]
    top4_dirs = wind_directions[top4_indices]
    top4_freqs = sector_frequencies[top4_indices]

    ws_freq = freq_table.sum(axis=0)
    cdf = np.cumsum(ws_freq) / np.sum(ws_freq)
    median_idx = np.searchsorted(cdf, 0.5)
    closest_ws = float(ws_bins[median_idx])

    pad = 2000.0
    gx_min, gx_max = float(x_turb.min()) - pad, float(x_turb.max()) + pad
    gy_min, gy_max = float(y_utm_norm.min()) - pad, float(y_utm_norm.max()) + pad

    res_x, res_y = 300, 300
    x_lin = np.linspace(gx_min, gx_max, res_x)
    y_lin = np.linspace(gy_min, gy_max, res_y)
    X, Y = np.meshgrid(x_lin, y_lin)

    fig_grid, axes = plt.subplots(2, 2, figsize=(16, 14), dpi=200)
    axes_flat = axes.flatten()

    for idx, (wd, freq) in enumerate(zip(top4_dirs, top4_freqs)):
        ax = axes_flat[idx]
        try:
            temp_model = FlorisModel(configuration="defaults")
            temp_model.set(
                layout_x=x_turb,
                layout_y=y_utm_norm,
                wind_speeds=np.array([closest_ws]),
                wind_directions=np.array([wd]),
                turbulence_intensities=np.array([0.06]),
                turbine_type=turbine_types,
                reference_wind_height=reference_height
            )
            set_floris_reference_height(temp_model, reference_height)
            temp_model.run()

            horizontal_plane = temp_model.calculate_horizontal_plane(
                height=reference_height,
                x_resolution=res_x,
                y_resolution=res_y
            )

            df = horizontal_plane.df
            points = np.column_stack((df['x1'].values, df['x2'].values))
            values = df['u'].values

            U_grid = griddata(points, values, (X, Y), method='nearest')

            min_v = max(0.0, float(closest_ws) * 0.35)
            max_v = float(closest_ws)

            c = ax.pcolormesh(X, Y, U_grid, cmap='turbo', shading='auto', vmin=min_v, vmax=max_v)

            ax.scatter(x_turb, y_utm_norm, color='black', s=35, zorder=5)
            for i, (xt, yt) in enumerate(zip(x_turb, y_utm_norm)):
                ax.annotate(f"T{i+1}", (xt, yt), textcoords="offset points", xytext=(4, 4), fontsize=8, color='black', weight='bold', zorder=6)

            cbar = fig_grid.colorbar(c, ax=ax, extend='both', pad=0.03)
            cbar.set_label('Wind Speed [m/s]', fontsize=10)

            ax.set_title(f"Dir: {wd:.1f}° (Freq: {freq:.1f}%) - Speed: {closest_ws:.1f} m/s", fontsize=12, fontweight='bold')
            ax.set_xlabel("X [meters]", fontsize=10)
            ax.set_ylabel("Y [meters]", fontsize=10)
            ax.set_xlim(gx_min + 500, gx_max - 500)
            ax.set_ylim(gy_min + 500, gy_max - 500)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(True, linestyle=':', alpha=0.5)

            fig_single, ax_s = plt.subplots(figsize=(10, 8), dpi=200)
            c_s = ax_s.pcolormesh(X, Y, U_grid, cmap='turbo', shading='auto', vmin=min_v, vmax=max_v)
            ax_s.scatter(x_turb, y_utm_norm, color='black', s=40, zorder=5)
            for i, (xt, yt) in enumerate(zip(x_turb, y_utm_norm)):
                ax_s.annotate(f"T{i+1}", (xt, yt), textcoords="offset points", xytext=(5, 5), fontsize=9, color='black', weight='bold', zorder=6)

            cbar_s = fig_single.colorbar(c_s, ax=ax_s, extend='both', location='left', pad=0.08)
            cbar_s.set_label('Wind Speed [m/s]', rotation=90, labelpad=12, fontsize=12)
            ax_s.yaxis.tick_right()
            ax_s.yaxis.set_label_position("right")
            ax_s.set_title(f"Wake Field - Direction: {wd:.1f}° (Freq: {freq:.1f}%) @ {closest_ws:.1f} m/s", fontsize=13)
            ax_s.set_xlabel("X [meters]", fontsize=12)
            ax_s.set_ylabel("Y [meters]", fontsize=12)
            ax_s.set_xlim(gx_min + 500, gx_max - 500)
            ax_s.set_ylim(gy_min + 500, gy_max - 500)
            ax_s.set_aspect('equal', adjustable='box')
            ax_s.grid(True, linestyle=':', alpha=0.5)

            single_path = Path(output_dir) / f"wake_map_dir_{wd:.0f}deg_ws_{closest_ws:.1f}ms.png"
            plt.savefig(str(single_path), bbox_inches='tight')
            plt.close(fig_single)

            del temp_model, horizontal_plane, df, U_grid
            gc.collect()

        except Exception as e:
            print(f"       [!] Error plotting direction {wd}°: {e}")

    fig_grid.suptitle(f"Wake Interaction across Top 4 Dominant Directions (Speed: {closest_ws:.1f} m/s)", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    grid_path = Path(output_dir) / f"wake_map_top4_directions_{closest_ws:.1f}ms.png"
    fig_grid.savefig(str(grid_path), bbox_inches='tight')
    plt.close(fig_grid)
    print(f"       -> Saved 2x2 comparison grid: {grid_path.name}")


# ==============================================================================
# PART 4: FILE, IEC CLASS AND RPM OF EACH TURBINE MODEL (GROUPS)
# ==============================================================================
def select_turbine_file_for_group(group, gi, groups, turb_base_dir, turb_env, ask_reuse=True):
    """
    Asks the user for the .yaml/.csv file of the local library to assign to a
    turbine group, suggesting the files closest to the USWTDB data of the group.
    For secondary groups the file of the dominant group can be reused
    (ask_reuse=False skips this question, e.g. for a new model chosen
    in the layout proposal).
    """
    tag = "DOMINANT" if gi == 0 else f"GROUP {gi + 1}"
    print("\n" + "-" * 75)
    print(f"   TURBINE {tag}: {group['count']} x {group['t_manu']} {group['t_model']} "
          f"({group['t_cap']:.0f} kW, D={group['t_rd']:.1f} m, H={group['t_hh']:.1f} m)")
    print("-" * 75)

    turbine_yaml_path = None
    if gi > 0 and ask_reuse:
        riuso = input(f"   Press Enter to choose a dedicated file, or type 'u' to use the same file "
                      f"as the dominant group ({os.path.basename(groups[0]['yaml_path'])}): ").strip().lower()
        if riuso == 'u':
            turbine_yaml_path = groups[0]['yaml_path']

    if not turbine_yaml_path:
        migliori_file = suggerisci_file_turbina_locale(turb_base_dir, group['t_cap'], group['t_rd'], group['t_hh'])
        if migliori_file:
            print(f"\n   --- LOCAL .YAML FILES IN '{turb_env.upper()}' CLOSEST TO THIS MODEL ---")
            for i, match in enumerate(migliori_file):
                affinita = max(0, (1 - match['dist']) * 100)
                print(f"   [{i}] {match['file_name']} (Power: {match['kw']:.0f}kW, D:{match['rd']}m, H:{match['hh']}m) - Match: {affinita:.1f}%")
            scelta = input("\n   Enter the number of the file to use (or press Enter for the full list): ").strip()
            if scelta.isdigit() and 0 <= int(scelta) < len(migliori_file):
                turbine_yaml_path = migliori_file[int(scelta)]['file_path']
                print(f"   [+] Selected: {os.path.basename(turbine_yaml_path)}")

    if not turbine_yaml_path:
        print("\n   Select the turbine .yaml file:")
        turbine_yaml_path = select_file_from_dir(turb_base_dir, ".yaml")

    apply_turbine_file(group, turbine_yaml_path, turb_base_dir)


def apply_turbine_file(group, turbine_yaml_path, turb_base_dir):
    """Assigns to the group the chosen .yaml file and the .csv with the same name (power
    curves), reading rated power, diameter and hub height of the reference turbine."""
    base_name = get_base_name(turbine_yaml_path)
    turbine_csv_path = os.path.join(turb_base_dir, f"{base_name}.csv")
    if not os.path.exists(turbine_csv_path):
        print("Select the CSV file manually:")
        turbine_csv_path = select_file_from_dir(turb_base_dir, ".csv")
    else:
        print(f"   Matching CSV file found automatically: {os.path.basename(turbine_csv_path)}")

    yaml_params = parse_turbine_yaml(turbine_yaml_path)
    rating_kw = yaml_params.get('rated_power', group['t_cap'])
    if rating_kw < 100.0:
        rating_kw *= 1000.0
    group.update({
        'yaml_path': turbine_yaml_path,
        'csv_path': turbine_csv_path,
        'yaml_params': yaml_params,
        'rating_kw': float(rating_kw),
        'rotor_diam': float(yaml_params.get('rotor_diameter', group['t_rd'])),
        'hub_height': float(yaml_params.get('hub_height', group['t_hh'])),
    })
    print(f"   [+] Assigned parameters: {group['rating_kw']:.0f} kW | D = {group['rotor_diam']:.1f} m | "
          f"Hub = {group['hub_height']:.1f} m")


# ------------------------------------------------------------------------------
# IEC 61400-1 CLASS OF THE SITE
# ------------------------------------------------------------------------------
# The class used by the Cost and Scaling Model is the class of the SITE, not the one
# written in the .yaml of the reference turbine (which describes the site the model
# was designed for, not the simulated plant). Order of priority:
#   1. IEC_CLASS_FILE, with the classes read from the GASP layers of the Global Wind Atlas
#      ("IEC Class - Extreme Loads" and "IEC Class - Fatigue Loads incl. Wake"):
#      the more severe of the two is used, as required by IEC 61400-1 ed. 4;
#   2. if the plant is not in the file, the user is asked for the two classes read
#      from the GASP maps (Enter with no value -> class II, with a warning). If the
#      DATA_DIR folder contains the GASP_EXTREME_TIF and GASP_FATIGUE_WAKE_TIF rasters,
#      the classes are read at the turbine positions and proposed as default values:
#      the user accepts them with Enter or types another class.
# The .lib file is not enough to estimate the class: it holds no information on
# turbulence, and the tail of the Weibull distributions does not describe the 50-year extreme winds.
IEC_CLASS_FILE = "classi_iec_gasp.txt"

# GASP rasters (DTU) at 100 m, 250 m cells, worldwide coverage, no legend.
# Optional: if they are missing (or the rasterio library is) the classes are asked as before.
# "IEC Class - Extreme Loads": code 0..4 = class III, II, I, T, S; 255 = no data.
GASP_EXTREME_TIF = "gasp_ulsclass_100m.tif"
GASP_EXTREME_CLASSES = ("III", "II", "I", "T", "S")          # from the least to the most severe
# "IEC Class - Fatigue Loads incl. Wake": code c = 0..11 means class 1 + c // 4
# with turbulence category A+, A, B, C = c % 4; 12 = class S; 255 = no data.
GASP_FATIGUE_WAKE_TIF = "gasp_flsclasswake_100m.tif"
GASP_TURB_CATEGORIES = ("A+", "A", "B", "C")


def _decode_gasp_fatigue_code(code):
    """GASP raster code -> class as text ('2B', '1A+', 'S'); None if there is no data."""
    code = int(code)
    if 0 <= code <= 11:
        return f"{1 + code // 4}{GASP_TURB_CATEGORIES[code % 4]}"
    if code == 12:
        return "S"
    return None


def _gasp_severity_key(cls):
    """Severity order (most severe first): class 1 < 2 < 3, then A+ < A < B < C; S first."""
    if cls == "S":
        return (0, 0)
    return (int(cls[0]), GASP_TURB_CATEGORIES.index(cls[1:]))


def _decode_gasp_extreme_code(code):
    """GASP extreme-load raster code -> 'III', 'II', 'I', 'T', 'S'; None if there is no data."""
    code = int(code)
    return GASP_EXTREME_CLASSES[code] if 0 <= code < len(GASP_EXTREME_CLASSES) else None


def _read_raster_at_turbines(tif_path, coords, what):
    """Raster values at the (lat, lon) turbine positions; None if the file or rasterio is missing."""
    if not os.path.exists(tif_path):
        return None
    try:
        import rasterio
    except ImportError:
        print(f"   [i] {os.path.basename(tif_path)} found, but the rasterio library is not installed: "
              f"{what} not read from the raster.")
        return None
    with rasterio.open(tif_path) as ds:
        return [int(v[0]) for v in ds.sample([(lon, lat) for lat, lon in coords])]


def suggest_fatigue_class_from_raster(tif_path, coords):
    """Reads the GASP fatigue-with-wake class raster at the turbine positions.
    Returns (proposed class, count per class), with the most frequent class among the
    turbines (the more severe one in case of a tie); (None, count) if no turbine falls
    in a cell with data; None if the file or the rasterio library is missing."""
    from collections import Counter
    values = _read_raster_at_turbines(tif_path, coords, "fatigue class")
    if values is None:
        return None
    counts = Counter(c for c in (_decode_gasp_fatigue_code(v) for v in values) if c is not None)
    if not counts:
        return None, counts
    proposal = sorted(counts, key=lambda c: (-counts[c], _gasp_severity_key(c)))[0]
    return proposal, counts


def suggest_extreme_class_from_raster(tif_path, coords):
    """Reads the GASP extreme-load class raster at the turbine positions.
    Returns (proposed class, count per class), with the most severe class among the
    turbines: the extreme wind is a strength limit that every turbine must meet at its
    own position. Special return values as in suggest_fatigue_class_from_raster."""
    from collections import Counter
    values = _read_raster_at_turbines(tif_path, coords, "extreme-load class")
    if values is None:
        return None
    counts = Counter(c for c in (_decode_gasp_extreme_code(v) for v in values) if c is not None)
    if not counts:
        return None, counts
    return max(counts, key=GASP_EXTREME_CLASSES.index), counts


def _normalize_project_name(name):
    return " ".join(str(name).strip().lower().split())


def _parse_iec_token(token):
    """'1', 'I', 'IEC II', '3', 'S', 'T' -> (class for the CSM, original text).
    Classes S and T (special sites / tropical cyclones) are treated as class 1,
    the most severe class available in the Cost and Scaling Model."""
    raw = str(token).strip().upper().replace("IEC", "").replace("CLASSE", "").replace("CLASS", "").replace(" ", "")
    # The GASP fatigue class includes the turbulence category (A+, A, B, C), e.g. "2B" or "1A+":
    # for the Cost and Scaling Model only the wind class matters; the letter stays in the original text.
    m = re.fullmatch(r"(III|II|I|[123]|S|T)(A\+|A|B|C)?", raw)
    if not m:
        return None, raw
    base = m.group(1)
    if base in ("1", "I"):
        return 1, raw
    if base in ("2", "II"):
        return 2, raw
    if base in ("3", "III"):
        return 3, raw
    return 1, raw                                          # S, T


def load_gasp_iec_classes(path):
    """Reads the file with lines 'project ; extreme class ; fatigue-with-wake class'
    (lines starting with # are skipped)."""
    classes = {}
    if not os.path.exists(path):
        return classes
    with open(path, encoding="utf-8-sig") as fh:
        for n_line, line in enumerate(fh, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 2:
                print(f"   [!] {os.path.basename(path)}, line {n_line}: invalid format, skipped.")
                continue
            entry = {}
            for key, tok in zip(("extreme", "fatigue_wake"), parts[1:3]):
                if tok:
                    val, raw = _parse_iec_token(tok)
                    if val is None:
                        print(f"   [!] {os.path.basename(path)}, line {n_line}: class '{tok}' not recognised, skipped.")
                    else:
                        entry[key] = (val, raw)
            if entry:
                classes[_normalize_project_name(parts[0])] = entry
    return classes


def prompt_gasp_classes(project_name, raster_hints=None):
    """Asks the user for the GASP classes (extreme, fatigue with wake) of a plant not in the file.
    raster_hints = {'extreme': hint, 'fatigue_wake': hint}, with hint = (proposed class,
    count per class) read from the GASP rasters: the proposed class becomes the default
    value of the matching question, which the user accepts with Enter or changes."""
    print(f"   [!] Plant '{project_name}' not found in {IEC_CLASS_FILE}.")
    raster_hints = raster_hints or {}
    proposals = {}
    extreme_hint = raster_hints.get("extreme")
    if extreme_hint is not None:
        proposal, counts = extreme_hint
        if proposal:
            proposals["extreme"] = proposal
            ordered = sorted(counts, key=GASP_EXTREME_CLASSES.index, reverse=True)
            print(f"   [i] Extreme-load class from {GASP_EXTREME_TIF} at the turbine positions (turbines per class): "
                  + ", ".join(f"{c} = {counts[c]}" for c in ordered))
            print(f"       Proposal: {proposal} (the most severe class among the turbines).")
        else:
            print(f"   [i] {GASP_EXTREME_TIF}: no data at the turbine positions.")
    fatigue_hint = raster_hints.get("fatigue_wake")
    if fatigue_hint is not None:
        proposal, counts = fatigue_hint
        if proposal:
            proposals["fatigue_wake"] = proposal
            ordered = sorted(counts, key=lambda c: (-counts[c], _gasp_severity_key(c)))
            print(f"   [i] Fatigue class with wake from {GASP_FATIGUE_WAKE_TIF} at the turbine positions (turbines per class): "
                  + ", ".join(f"{c} = {counts[c]}" for c in ordered))
            print(f"       Proposal: {proposal} (the most frequent class among the turbines).")
            n_more_severe = sum(n for c, n in counts.items()
                                if _gasp_severity_key(c)[0] < _gasp_severity_key(proposal)[0])
            if n_more_severe:
                print(f"   [!] Turbines in a more severe class than the proposal: {n_more_severe}.")
        else:
            print(f"   [i] {GASP_FATIGUE_WAKE_TIF}: no data at the turbine positions.")
    if proposals:
        print("       The proposals are only default values: press Enter to accept them, or type another class.")
    print("       Enter the classes read from the GASP layers of the Global Wind Atlas (e.g. 3, 2B, 1A+, S, T).")
    entry = {}
    for key, label in (("extreme", "IEC Class - Extreme Loads"), ("fatigue_wake", "IEC Class - Fatigue Loads incl. Wake")):
        default = proposals.get(key)
        hint = f"Enter = {default}, from the GASP raster" if default else "Enter to skip"
        while True:
            tok = input(f"   Class '{label}' ({hint}): ").strip()
            if not tok:
                if default:
                    val, raw = _parse_iec_token(default)
                    entry[key] = (val, f"{raw} from raster")
                break
            val, raw = _parse_iec_token(tok)
            if val is not None:
                entry[key] = (val, raw)
                break
            print(f"   [!] Class '{tok}' not recognised, try again.")
    return entry


def configure_group_operation(group, gi, wind_lib_path, site_roughness, turb_env, project_name="", gasp_classes=None,
                              raster_hints=None):
    """IEC class, rated wind speed, RPM and TSR of a turbine group."""
    tag = "dominant" if gi == 0 else f"group {gi + 1}"
    hub_height = group['hub_height']
    rotor_diam = group['rotor_diam']
    rating_kw = group['rating_kw']
    yaml_params = group['yaml_params']
    print(f"\n   >>> Turbine ({tag}): {get_base_name(group['yaml_path'])}")

    # Mean annual hub-height wind speed from the Global Wind Atlas .lib (for information only,
    # saved in the results; not used for the IEC class)
    v_ave = None
    try:
        temp_lib = parse_wasp_lib(wind_lib_path)
        f_sec, A_sec, k_sec = interpolate_at_height(temp_lib, site_roughness, hub_height)
        f_norm = np.asarray(f_sec, dtype=float) / np.sum(f_sec)
        v_ave = float(sum(f * A * gamma(1.0 + 1.0 / k) for f, A, k in zip(f_norm, A_sec, k_sec)))
        print(f"   [+] Mean annual wind speed at {hub_height:.0f} m (GWA): {v_ave:.2f} m/s")
    except Exception as e:
        print(f"   [!] Cannot compute the mean wind speed from the .lib file: {e}")

    # GASP classes from the text file; if the plant is not there, the user is asked for them
    # (with the classes read from the GASP rasters, if available, as proposals)
    entry = (gasp_classes or {}).get(_normalize_project_name(project_name))
    if not entry:
        entry = prompt_gasp_classes(project_name, raster_hints)
        if entry and gasp_classes is not None:
            gasp_classes[_normalize_project_name(project_name)] = entry   # reused for the other groups
    if entry:
        found = {k: v for k, v in entry.items()}
        t_class = min(v[0] for v in found.values())          # lower number = more severe class
        descr = ", ".join(f"{'extreme' if k == 'extreme' else 'fatigue with wake'} = {v[1]}" for k, v in found.items())
        iec_source = "GASP (" + descr + ")"
        print(f"   [+] IEC class (GASP): {descr} -> class used {t_class}")
        if any(v[1][:1] in ("S", "T") for v in found.values()):
            print("   [!] Class S/T: the Cost and Scaling Model only accepts I-III, class I is used.")
        if len(found) < 2:
            print("   [!] One of the two classes (extreme / fatigue) is missing: only the available one is used.")
    else:
        t_class = 2
        iec_source = "default"
        print("   [!] No GASP class available: class II is used.")

    if 'iec_class' in yaml_params:
        print(f"       (class given in the .yaml of the reference turbine: {yaml_params['iec_class']} - for information only)")

    rated_ws = get_rated_ws_from_csv(group['csv_path'], rating_kw)
    if not rated_ws:
        rated_ws = yaml_params.get('rated_wind_speed', 11.0)

    tip_speed = yaml_params.get('max_tip_speed', 80.0 if turb_env == 'onshore' else 90.0)
    rated_rpm_calc = (tip_speed * 60.0) / (pi * rotor_diam)
    tsr_calc = tip_speed / rated_ws

    print(f"   [+] Rotational parameters (computed from physics):")
    print(f"       - Rated RPM        : {rated_rpm_calc:.2f} RPM (Tip Speed: {tip_speed} m/s)")
    print(f"       - Optimal TSR      : {tsr_calc:.2f}")

    scelta_rpm = prompt_float_with_fallback(
        "   Press Enter to accept the computed RPM, or type a new value: ",
        default_val=rated_rpm_calc)
    if scelta_rpm != rated_rpm_calc:
        rated_rpm = scelta_rpm
        tip_speed_new = (rated_rpm * pi * rotor_diam) / 60.0
        tsr_calc = tip_speed_new / rated_ws
        print(f"     -> RPM updated. New tip speed: {tip_speed_new:.2f} m/s | New TSR: {tsr_calc:.2f}")
    else:
        rated_rpm = rated_rpm_calc

    group.update({'t_class': t_class, 'iec_source': iec_source, 'v_ave_hub': v_ave,
                  'rated_ws': float(rated_ws), 'rated_rpm': float(rated_rpm), 'tsr': float(tsr_calc)})


# ==============================================================================
# PART 5: MAIN PROGRAM
# ==============================================================================
# Input data, in the DATA_DIR subfolder of the folder the program is run from:
#   wind_resource/   Global Wind Atlas .lib files
#   turbines/        turbine models (.yaml + .csv), in onshore/ and offshore/
#   USWTDB_FILE, IEC_CLASS_FILE and the GASP rasters (*.tif)
DATA_DIR = "data"
USWTDB_FILE = "uswtdb_V9_1_20260928.csv"


def main():
    """Interactive program: wind data, layout, turbine files, IEC class, energy with
    FLORIS, masses and costs with WISDEM, saving of the results."""
    print("==========================================================")
    print(" FLORIS & WISDEM INTEGRATOR - WIND FARM ANALYSIS ")
    print("==========================================================\n")

    base_dir = Path.cwd()
    data_dir = base_dir / DATA_DIR
    wind_dir = data_dir / "wind_resource"
    aero_dir = data_dir / "turbines"
    # Output folder ("output" by default; it can be changed with the WIND_OUTPUT_DIR
    # environment variable, e.g. to keep separate series of simulations)
    output_dir = base_dir / os.environ.get("WIND_OUTPUT_DIR", "output")

    # 1. WIND DATA (.lib file and site roughness)
    print("1. WIND DATA SELECTION")
    wind_lib_path = select_file_from_dir(wind_dir, ".lib")

    print("\n" + "="*75)
    print("         SURFACE ROUGHNESS INDEX GUIDE (WAsP / GWA)")
    print("="*75)
    print("  z0 [m]    | Terrain Description and Land Use")
    print("-" * 75)
    print("  0.0002 m  | Open sea / Water (Offshore)")
    print("  0.005 m   | Smooth terrain, sand, snow, airport taxiways")
    print("  0.030 m   | Open agricultural land, few obstacles (Onshore standard)")
    print("  0.100 m   | Fields with hedges, scattered trees or farm buildings")
    print("  0.400 m   | Forests, woods, industrial or suburban areas")
    print("  1.500 m   | Urban centers / Cities with tall buildings")
    print("="*75)

    site_roughness = prompt_float_with_fallback("\n   Enter site surface roughness z0 [m] (e.g., 0.03): ", 0.03)

    # 2. LAYOUT AND TURBINE MODEL SELECTION (USWTDB)
    print("\n2. LAYOUT AND TURBINE MODEL SELECTION (USWTDB)")
    coords = []
    groups, group_of_turbine = None, None
    nome_parco = "Custom_Project"
    layout_info = {"source": "Manual"}

    scelta_layout = input("   Extract the plant and turbine data from the USWTDB database? (yes/no): ").strip().lower()

    if scelta_layout in ['si', 's', 'yes', 'y']:
        print("   Select the CSV file of the USWTDB database (e.g. uswtdb_V9...):")
        uswtdb_path = select_file_from_dir(data_dir, ".csv")

        while True:
            nome_parco_input = input("   Enter the exact plant name (or type 'no' to cancel): ").strip()

            if nome_parco_input.lower() in ['no', 'n', 'annulla', 'exit', 'quit']:
                print("   Switching to manual input...")
                break

            coords, groups, group_of_turbine = extract_uswtdb_project_data(uswtdb_path, nome_parco_input)

            if coords and groups:
                nome_parco = nome_parco_input
                layout_info = {"source": "USWTDB"}
                print_turbine_groups(groups)
                break
            else:
                riprova = input("   [?] Search again with a different name? (yes/no): ").strip().lower()
                if riprova not in ['si', 's', 'yes', 'y']:
                    print("   Switching to manual input...")
                    break

    if not coords:
        nome_parco = input("   Enter a name for this project: ").strip()
        rating_kw = prompt_float_with_fallback("   Enter the target power (in kW, e.g. 2820): ")
        if rating_kw < 100.0:                 # values below 100 are read as MW
            rating_kw *= 1000.0
        rotor_diam = prompt_float_with_fallback("   Enter the target rotor diameter (m): ")
        hub_height = prompt_float_with_fallback("   Enter the target hub height (m): ")

        uswtdb_default = data_dir / USWTDB_FILE
        if uswtdb_default.exists():
            suggerisci_turbina_uswtdb(uswtdb_default, rating_kw, rotor_diam, hub_height)

        # Simplified layout (grid, staggered grid, single row) or coordinates typed by hand
        coords, generated_info = prompt_generated_layout(wind_lib_path, site_roughness, rotor_diam, hub_height)
        if coords:
            layout_info = generated_info
        else:
            coords = []
            print("\n   Manual coordinate input:")
            while True:
                num = len(coords) + 1
                print(f"\n   --- Turbine {num} ---")
                lat, lon = prompt_lat_lon("   Latitude : ", "   Longitude: ")
                coords.append((lat, lon))
                aggiungi = input("\n   Add another turbine? (yes/no): ").strip().lower()
                if aggiungi in ["no", "n"]:
                    break

        # With manual input all turbines belong to a single group
        groups = [{'t_manu': 'Manual', 't_model': 'target', 't_cap': rating_kw, 't_rd': rotor_diam,
                   't_hh': hub_height, 'indices': list(range(len(coords))), 'count': len(coords)}]
        group_of_turbine = np.zeros(len(coords), dtype=int)

    n_turb = len(coords)
    first_lat, first_lon = coords[0]
    epsg_code = get_utm_epsg_from_lonlat(first_lon, first_lat)
    print(f"\n   [+] UTM zone computed automatically (EPSG: {epsg_code}).")

    # 3. ENVIRONMENT, SITE DATA AND TURBINE FILES (one for each model present)
    print("\n3. TURBINE FILE SELECTION (YAML/CSV)")

    while True:
        turb_env = input("   Environment ('onshore' or 'offshore'): ").strip().lower()
        if turb_env in ["onshore", "offshore"]:
            break
        print("   Error: type 'onshore' or 'offshore'.")
    water_depth = 0.0
    distance_to_shore = 0.0
    site_elevation = 0.0

    if turb_env == 'offshore':
        print("\n   --- OFFSHORE SITE PARAMETERS ---")
        water_depth = prompt_float_with_fallback("   • Water depth [m] (e.g. 30.0): ", default_val=30.0)
        distance_to_shore = prompt_float_with_fallback("   • Distance to shore [km] (e.g. 15.0): ", default_val=15.0)
    else:
        site_elevation = prompt_float_with_fallback("   • Site elevation above sea level [m] (e.g. 0 for lowland, 1400 for a plateau): ", default_val=0.0)

    turb_base_dir = aero_dir / turb_env
    if len(groups) > 1:
        print(f"\n   [i] The plant has {len(groups)} turbine models: a file is asked for each of them, "
              f"starting from the dominant model. The positions of each model are those of the USWTDB database.")
    for gi, g in enumerate(groups):
        select_turbine_file_for_group(g, gi, groups, turb_base_dir, turb_env)

    # OUTPUT FOLDER, WITH A TIMESTAMP IF IT ALREADY EXISTS
    # (created here because the layout proposal is saved before the simulation)
    safe_folder_name = "".join([c if c.isalnum() or c in ('_', '-') else '_' for c in nome_parco.strip().replace(' ', '_')]).strip('_')
    if not safe_folder_name:
        safe_folder_name = "Custom_Project"

    project_output_dir = output_dir / safe_folder_name

    if project_output_dir.exists():
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        project_output_dir = output_dir / f"{safe_folder_name}_{timestamp}"
        print(f"\n   [!] Folder already exists. Creating a new folder: {project_output_dir.name}")

    project_output_dir.mkdir(parents=True, exist_ok=True)

    # 3b. LAYOUT PROPOSAL (autonomous design only): model and position editable by turbine number
    if layout_info["source"] != "USWTDB":
        wind_from = layout_info.get("wind_from_deg")
        if wind_from is None:
            f_sec, A_sec, k_sec = interpolate_at_height(parse_wasp_lib(wind_lib_path), site_roughness, groups[0]['hub_height'])
            wind_from = prevailing_wind_direction(f_sec, A_sec, k_sec)
        coords, groups, group_of_turbine, proposal_files = edit_layout_proposal(
            coords, groups, group_of_turbine, epsg_code, wind_from, project_output_dir, nome_parco,
            turb_base_dir, turb_env, uswtdb_csv=data_dir / USWTDB_FILE)
        layout_info["proposal_files"] = proposal_files

    # Reference height of the wind: mean of the hub heights of all turbines
    hub_heights_all = np.array([groups[gid]['hub_height'] for gid in group_of_turbine])
    reference_height = float(np.mean(hub_heights_all))
    total_capacity_kw = float(sum(g['rating_kw'] * g['count'] for g in groups))

    print(f"\n   [+] Final parameters passed to FLORIS/WISDEM:")
    for gi, g in enumerate(groups):
        print(f"       Group {gi + 1}: {g['count']} x {get_base_name(g['yaml_path'])} | "
              f"{g['rating_kw']:.0f} kW | D = {g['rotor_diam']:.1f} m | Hub = {g['hub_height']:.1f} m")
    print(f"       Total simulated power: {total_capacity_kw / 1000:.2f} MW")
    if len(np.unique(hub_heights_all)) > 1:
        print(f"       Different hub heights: reference wind at {reference_height:.1f} m "
              f"(brought to each hub with the FLORIS shear profile)")
    site_air_density = calculate_air_density_isa(site_elevation, reference_height)
    print(f"       Total altitude (site + hub): {site_elevation + reference_height:.1f} m | Air density: {site_air_density:.4f} kg/m³")

    # 4. IEC CLASS AND ROTATIONAL PARAMETERS (for each model)
    print("\n4. IEC CLASS AND ROTATIONAL PARAMETERS (RPM/TSR)")
    gasp_classes = load_gasp_iec_classes(data_dir / IEC_CLASS_FILE)
    if gasp_classes:
        print(f"   [i] File {IEC_CLASS_FILE}: GASP classes available for {len(gasp_classes)} plants.")
    else:
        print(f"   [i] File {IEC_CLASS_FILE} missing or empty: the GASP classes will be asked in the terminal.")
    # Plant not in the file: classes read from the GASP rasters (if present) as proposals
    raster_hints = None
    if _normalize_project_name(nome_parco) not in gasp_classes:
        raster_hints = {
            "extreme": suggest_extreme_class_from_raster(data_dir / GASP_EXTREME_TIF, coords),
            "fatigue_wake": suggest_fatigue_class_from_raster(data_dir / GASP_FATIGUE_WAKE_TIF, coords),
        }
    for gi, g in enumerate(groups):
        configure_group_operation(g, gi, wind_lib_path, site_roughness, turb_env,
                                  project_name=nome_parco, gasp_classes=gasp_classes, raster_hints=raster_hints)

    # 5. ENERGY PRODUCTION WITH FLORIS
    print("\n==> 5. Simulating AEP with FLORIS Native Engine...")
    lib_data = parse_wasp_lib(wind_lib_path)
    freq_sector, A_sec, k_sec = interpolate_at_height(lib_data, site_roughness, reference_height)
    freq_table, wind_directions, ws_bins = build_wind_rose_table(freq_sector, A_sec, k_sec, lib_data["n_sectors"])

    wind_rose = WindRose(
        wind_directions=wind_directions,
        wind_speeds=ws_bins,
        ti_table=0.06,
        freq_table=freq_table
    )

    x_utm, y_utm = latlon_to_utm(coords, epsg_code)
    x_turb, y_utm_norm = x_utm - x_utm.min(), y_utm - y_utm.min()

    # One FLORIS definition per model; each position gets the one of its group
    for gi, g in enumerate(groups):
        tdict = build_turbine_dict(g['csv_path'], g['rotor_diam'], g['hub_height'], ws_bins.max())
        tdict["turbine_type"] = f"G{gi + 1}_{get_base_name(g['yaml_path'])}"
        g['curves'] = tdict.pop("_curves")        # not FLORIS keys: only used for the output
        g['ct_source'] = tdict.pop("_ct_source")
        g['turbine_dict'] = tdict
        if g['ct_source'] != "file":
            print(f"   [i] Group {gi + 1}: no Ct in the file, reconstructed with the actuator disc "
                  f"and corrected x{CT_AD_CORRECTION} (max {CT_MAX}).")
    turbine_types = [groups[gid]['turbine_dict'] for gid in group_of_turbine]

    fmodel = FlorisModel(configuration="defaults")
    fmodel.set(
        layout_x=x_turb,
        layout_y=y_utm_norm,
        wind_data=wind_rose,
        turbine_type=turbine_types,
        reference_wind_height=reference_height,
        air_density=site_air_density
    )
    set_floris_reference_height(fmodel, reference_height)
    fmodel.run()

    aep_gross_gwh = fmodel.get_farm_AEP() / 1e9

    # --- OPERATIONAL LOSSES ---
    # Typical values for a utility-scale plant, the same for all sites
    loss_electrical = 0.025      # collection network and transformers
    loss_parasitic = 0.020       # auxiliary consumption (yaw, pitch, control, SCADA), subtracted in the EIA-923 net data
    loss_yaw_lag = 0.035         # dynamic misalignment of the rotor with the instantaneous wind direction
    loss_availability = 0.045    # turbine unavailability due to maintenance and faults
    loss_curtailment = 0.025     # grid and environmental curtailment (also at negative prices)
    loss_degradation = 0.015     # progressive aerodynamic degradation of the blades

    # Loss waterfall: each loss applies to the energy left after the previous ones (total 15.43%)
    loss_factor = (1 - loss_electrical) * (1 - loss_parasitic) * (1 - loss_yaw_lag) * \
                  (1 - loss_availability) * (1 - loss_curtailment) * (1 - loss_degradation)

    aep_net_gwh = aep_gross_gwh * loss_factor
    capacity_factor = (aep_net_gwh * 1e6) / (total_capacity_kw * 8760) * 100

    print(f"   Calculated Gross AEP: {aep_gross_gwh:.2f} GWh")
    print(f"   Estimated Net AEP   : {aep_net_gwh:.2f} GWh")
    print(f"   Net Capacity Factor : {capacity_factor:.2f} %")

    # 6. MASSES AND COSTS WITH WISDEM
    print("\n==> 6. Mass and Cost Analysis with WISDEM...")
    P_plant = total_capacity_kw / 1000.0

    # Masses and turbine capital cost (TCC) computed separately for each model
    for gi, g in enumerate(groups):
        g_masses, g_tcc = turbine_cost_wisdem(g['rating_kw'], g['rotor_diam'], g['hub_height'], g['rated_rpm'], t_class=g['t_class'])
        g['masses'] = g_masses
        g['tcc_usd_per_kw'] = g_tcc
        print(f"   [+] Group {gi + 1}: TCC = {g_tcc:,.1f} $/kW | Turbine mass = {g_masses['turbine_mass_kg']:,.0f} kg")

    # Plant TCC: average weighted on the installed capacity of each group
    tcc = sum(g['tcc_usd_per_kw'] * g['rating_kw'] * g['count'] for g in groups) / total_capacity_kw

    if turb_env == 'offshore':
        bos_weighted = 0.0
        for g in groups:
            g_bos, sub_mass_kg, sub_type = calculate_bos_offshore(
                g['rating_kw'], g['rotor_diam'], g['hub_height'], n_turb, water_depth, distance_to_shore
            )
            g['masses']["substructure_mass_kg"] = sub_mass_kg
            g['masses']["substructure_type"] = sub_type
            g['masses']["turbine_mass_kg"] = g['masses'].get("turbine_mass_kg", 0.0) + sub_mass_kg
            bos_weighted += g_bos * g['rating_kw'] * g['count']
            print(f"   [+] Foundation {sub_type} ({get_base_name(g['yaml_path'])}): {sub_mass_kg:,.0f} kg")
        bos_cost = bos_weighted / total_capacity_kw
    else:
        # LandBOSSE describes the plant with one equivalent turbine: mean power
        # (so that the total power is right) and mean diameter, hub height and mass of the turbines.
        rating_eq = total_capacity_kw / n_turb
        rotor_eq = float(np.mean([groups[gid]['rotor_diam'] for gid in group_of_turbine]))
        hub_eq = float(np.mean(hub_heights_all))
        mass_eq = float(np.mean([groups[gid]['masses']['turbine_mass_kg'] for gid in group_of_turbine]))
        bos_cost = calculate_bos_landbosse(rating_eq, rotor_eq, hub_eq, n_turb, mass_eq)

    # Mean masses per turbine (weighted on the number of turbines of each group) for the summaries
    mass_keys = ["blade_mass_kg", "hub_system_mass_kg", "rotor_mass_kg", "nacelle_mass_kg",
                 "tower_mass_kg", "turbine_mass_kg", "substructure_mass_kg"]
    masses = {}
    for key in mass_keys:
        if all(key in g['masses'] for g in groups):
            masses[key] = sum(g['masses'][key] * g['count'] for g in groups) / n_turb
    if turb_env == 'offshore':
        masses["substructure_type"] = ", ".join(sorted({g['masses']['substructure_type'] for g in groups}))

    # Financial parameters of the environment (onshore or offshore)
    fin_params = get_financial_parameters(turb_env)

    # LCOE: the mean power per turbine x the number of turbines gives the total power
    lcoe = calculate_lcoe_wisdem(total_capacity_kw / n_turb, tcc, bos_cost, aep_net_gwh, n_turb, fin_params)

    # Total CAPEX with the soft cost fraction
    direct_per_kw = tcc + bos_cost
    soft_per_kw = fin_params["soft_cost_frac"] * direct_per_kw
    allin_per_kw = direct_per_kw + soft_per_kw
    total_plant_cost_usd = allin_per_kw * total_capacity_kw

    wind_rose_path = project_output_dir / "wind_rose.png"
    layout_path = project_output_dir / "plant_layout.png"

    plot_wind_rose(wind_directions, freq_table, wind_rose_path)
    plot_layout(x_turb, y_utm_norm, layout_path, groups, group_of_turbine)

    # Power, Cp and Ct curves used in FLORIS (one table and one plot for each model)
    for gi, g in enumerate(groups):
        g['curves'].to_csv(project_output_dir / f"turbine_curves_G{gi + 1}_{get_base_name(g['yaml_path'])}.csv",
                           index=False, sep=';', decimal=',', float_format='%.4f')
    plot_turbine_curves(groups, project_output_dir / "turbine_curves.png")

    # -------------------------------------------------------------------------
    # WAKE MAP GENERATION OPTION (WAKE FLOW FIELDS)
    # -------------------------------------------------------------------------
    scelta_scie = input("\n   Generate the wake flow maps? (yes/no) [default: yes]: ").strip().lower()

    if scelta_scie in ['', 'si', 's', 'yes', 'y']:
        print("\n   [+] Generating the wake maps...")
        plot_wakes_top_wind_speeds(x_turb, y_utm_norm, turbine_types, reference_height, ws_bins, wind_directions, freq_table, project_output_dir)
        plot_wakes_top_directions(x_turb, y_utm_norm, turbine_types, reference_height, ws_bins, wind_directions, freq_table, project_output_dir)
    else:
        print("   [*] Wake maps skipped to speed up the simulation.")

    dominant = groups[0]
    turbine_groups_summary = []
    for gi, g in enumerate(groups):
        turbine_groups_summary.append({
            "group": gi + 1,
            "uswtdb_model": f"{g['t_manu']} {g['t_model']}",
            "uswtdb_rating_kw": g['t_cap'], "uswtdb_rotor_diameter_m": g['t_rd'], "uswtdb_hub_height_m": g['t_hh'],
            "n_turbines": g['count'],
            "turbine_indices_T": [i + 1 for i in g['indices']],
            "turbine_yaml_selected": os.path.basename(g['yaml_path']),
            "rating_kw": g['rating_kw'], "rotor_diameter_m": g['rotor_diam'], "hub_height_m": g['hub_height'],
            "rated_wind_speed_m_s": g['rated_ws'], "rated_rpm": g['rated_rpm'], "iec_class": g['t_class'],
            "iec_class_source": g['iec_source'], "mean_wind_speed_hub_m_s": g['v_ave_hub'],
            "masses_kg": g['masses'], "tcc_usd_per_kw": g['tcc_usd_per_kw'],
            "ct_source": g['ct_source'],
            "ct_max_used": float(np.nanmax(g['curves']["Ct used in FLORIS [-]"])),
        })

    summary = {
        "user_inputs": {
            "project_name_input": nome_parco,
            "wind_file_selected": os.path.basename(wind_lib_path),
            "site_roughness_z0": site_roughness,
            "turbine_environment": turb_env,
            "turbine_yaml_selected": ", ".join(os.path.basename(g['yaml_path']) for g in groups),
            "water_depth_m": water_depth,
            "distance_to_shore_km": distance_to_shore,
            "site_elevation_m": site_elevation,
            "layout_source": layout_info["source"]
        },
        "layout": {
            "project_name": nome_parco,
            "n_turbines": n_turb,
            "layout_parameters": layout_info,
            "epsg_utm": epsg_code,
            "coordinates_lat_lon": coords,
            "turbine_group_of_each_position": [int(gid) + 1 for gid in group_of_turbine]
        },
        "turbine_specs": {
            "rating_kw": dominant['rating_kw'],
            "rotor_diameter_m": dominant['rotor_diam'],
            "hub_height_m": dominant['hub_height'],
            "rated_wind_speed_m_s": dominant['rated_ws'],
            "rated_rpm": dominant['rated_rpm'],
            "iec_class": dominant['t_class'],
            "environment": turb_env,
            "total_capacity_kw": total_capacity_kw,
            "reference_wind_height_m": reference_height,
            "air_density_kg_m3": site_air_density
        },
        "turbine_groups": turbine_groups_summary,
        "energy_floris": {
            "aep_gross_gwh": aep_gross_gwh,
            "aep_net_gwh": aep_net_gwh,
            "capacity_factor_net_pct": capacity_factor,
            "p50_loss_waterfall": {
                "electrical_loss": loss_electrical,
                "eia923_parasitic_loss": loss_parasitic,
                "yaw_tracking_lag": loss_yaw_lag,
                "operational_availability": loss_availability,
                "curtailment": loss_curtailment,
                "aerodynamic_degradation": loss_degradation,
                "total_loss_multiplier": loss_factor
            }
        },
        "mass_cost_wisdem": {
            "masses_kg": masses,
            "tcc_usd_per_kw": tcc,
            "bos_usd_per_kw": bos_cost,
            "capex_all_in_usd_per_kw": allin_per_kw,
            "total_plant_cost_usd": total_plant_cost_usd,
            "lcoe_usd_per_mwh": lcoe
        }
    }

    with open(project_output_dir / "integrated_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    csv_data = {
        "Project": [nome_parco],
        "N_Turbines": [n_turb],
        "Turbine_Models": ["; ".join(f"{g['count']}x {get_base_name(g['yaml_path'])}" for g in groups)],
        "Total_Power_MW": [P_plant],
        "Gross_AEP_GWh": [aep_gross_gwh],
        "Net_AEP_GWh": [aep_net_gwh],
        "Capacity_Factor_%": [capacity_factor],
        "Blade_Mass_kg": [masses.get("blade_mass_kg", 0)],
        "Hub_Mass_kg": [masses.get("hub_system_mass_kg", 0)],
        "Rotor_Mass_kg": [masses.get("rotor_mass_kg", 0)],
        "Nacelle_Mass_kg": [masses.get("nacelle_mass_kg", 0)],
        "Tower_Mass_kg": [masses.get("tower_mass_kg", 0)],
        "Turbine_Mass_Total_kg": [masses.get("turbine_mass_kg", 0)],
        "Turbine_Cost_USD_kW": [tcc],
        "BOS_Cost_USD_kW": [bos_cost],
        "CAPEX_Total_USD_kW": [allin_per_kw],
        "Total_Plant_Cost_USD": [total_plant_cost_usd],
        "LCOE_USD_MWh": [lcoe]
    }
    df_results = pd.DataFrame(csv_data)

    csv_file = project_output_dir / "plant_results.csv"
    try:
        df_results.to_csv(csv_file, index=False, sep=';', decimal=',', float_format='%.3f')
    except PermissionError:
        timestamp = datetime.datetime.now().strftime("%H%M%S")
        csv_file = project_output_dir / f"plant_results_{timestamp}.csv"
        df_results.to_csv(csv_file, index=False, sep=';', decimal=',', float_format='%.3f')
        print(f"\n[WARNING] File 'plant_results.csv' was locked. Saved as: {csv_file.name}")

    # -------------------------------------------------------------------------
    # FINAL PRINT OF THE RESULTS
    # -------------------------------------------------------------------------
    print("\n================ FINAL RESULTS ================")
    print(f" Project           : {nome_parco}")
    print(f" Number of Turbines: {n_turb}")
    for gi, g in enumerate(groups):
        print(f"   Group {gi + 1}         : {g['count']} x {get_base_name(g['yaml_path'])} ({g['rating_kw']:.0f} kW)")
    print(f" Total Power       : {P_plant:.2f} MW")
    print(f" Net AEP (FLORIS)  : {aep_net_gwh:.2f} GWh/year")

    if turb_env == 'offshore':
        print(f" Substructure Type : {masses.get('substructure_type', 'N/A')}")
        print(f" Substructure Mass : {masses.get('substructure_mass_kg', 0):,.0f} kg (average)")

    print(f" Rotor Mass        : {masses.get('rotor_mass_kg', 0):,.0f} kg (average)")
    print(f" Nacelle Mass      : {masses.get('nacelle_mass_kg', 0):,.0f} kg (average)")
    print(f" Tower Mass        : {masses.get('tower_mass_kg', 0):,.0f} kg (average)")
    print(f" Total Turb Mass   : {masses.get('turbine_mass_kg', 0):,.0f} kg (average)")
    print(f" TCC (Turbine Cost): {tcc:,.1f} $/kW")
    print(f" BOS Cost          : {bos_cost:,.1f} $/kW")
    print(f" Total CAPEX       : {allin_per_kw:,.1f} $/kW")
    print(f" Estimated LCOE    : {lcoe:,.2f} $/MWh")
    print(f" Total Plant Cost  : {total_plant_cost_usd:,.0f} $")
    print("================================================")
    print(f"\nAll results saved to: {project_output_dir.resolve()}")


if __name__ == "__main__":
    main()

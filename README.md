# Wind Farm Framework

Python program developed for the master's thesis *An Integrated Computational Framework for
Wind-Farm Design, Performance Analysis, and Cost Assessment* (Paolo Licheri, MSc Energy
Engineering, University of Padova, supervisor Prof. Ludovico Ortombina, 2026).

For a given site, layout and turbine model, `main.py` computes the annual energy production
(AEP), the turbine and balance-of-system costs, the CAPEX and the levelised cost of energy (LCOE)
of an onshore or offshore wind farm. It **evaluates** a configuration chosen by the user; it does
not search for an optimal layout or turbine.

**Workflow:** Global Wind Atlas wind climate → FLORIS wake model (gross/net AEP, wake losses) →
WISDEM cost models (NREL CSM 2015, LandBOSSE, PlantFinance) → CAPEX, OPEX and LCOE.

### Highlights

- Validated against EIA operational data for **20 U.S. onshore wind farms** (29.9–503.2 MW):
  aggregate net AEP deviation of **+3.42 %**, without calibration.
- Onshore case study (Crossing Trails, 104 MW): net AEP within **−3.76 %** of measured data;
  LCOE within the NREL ATB range.
- Capital cost estimation for 4 U.S. offshore projects, with a detailed case study of Block
  Island Wind Farm.

### Contents

1. [Quick guide](#1-quick-guide)
2. [How the program works](#2-how-the-program-works)
3. [Inputs of the thesis simulations](#3-inputs-of-the-thesis-simulations)
4. [Data sources](#4-data-sources)


## 1. Quick guide

### Installation

Tested with Python 3.13.9 on Windows 11, with floris 4.7, wisdem 4.0.5, openmdao 3.42.0,
numpy 2.4.2, pandas 3.0.1, scipy 1.17.0, matplotlib 3.10.8, pyproj 3.7.2 and rasterio 1.5.0.
rasterio is optional: it is only needed to read the GASP maps (`.tif`).

```
python -m pip install -r requirements.txt
```

### Folder layout

- `main.py`: the program.
- `data/wind_resource/`: wind climate files (`.lib`) from the Global Wind Atlas, one per site.
- `data/turbines/onshore/`, `data/turbines/offshore/`: reference-turbine library. Each model is
  a `.yaml` file (rated power, rotor diameter, hub height, ...) plus a `.csv` file with the same
  name (power curve, Cp and, when available, Ct).
- `data/uswtdb_V9_1_20260928.csv`: U.S. Wind Turbine Database, version 9.1.
- `data/classi_iec_gasp.txt`: IEC 61400-1 classes of the thesis sites.
- `data/gasp_ulsclass_100m.tif`, `data/gasp_flsclasswake_100m.tif`: GASP maps of the IEC class
  for extreme loads and for fatigue loads including wake (optional, see Section 2.7). **Not
  included in this repository** (about 600 MB): download the two layers from the Global Wind
  Atlas and copy them into `data/` with these names. Without them the program still runs and
  asks for the IEC classes.
- `output_rerun_v3_2026-11-15/`: results of all the thesis simulations (Chapters 4 and 5).
- `output_wake_maps_2026-11-15/`: the same runs with wake maps, used for the wake figures of the
  thesis (Crossing Trails, Block Island, Jordan Creek).

The two output folders were written before the output files got English names, so their files
keep the old Italian names: `risultati_impianto.csv` is now `plant_results.csv`,
`rosa_dei_venti.png` is `wind_rose.png`, `layout_impianto.png` is `plant_layout.png`,
`curve_cp_ct.png` and `curve_turbina_*.csv` are `turbine_curves.png` and `turbine_curves_*.csv`,
and `scia_*.png` are `wake_map_*.png`. The results are the same.

### Running

Start the program from this folder, because it looks for `data/` in the current directory:

```
cd path\to\wind-farm-framework
python main.py
```

The program asks its questions in the terminal. File lists are answered with
the number in square brackets. When a default value is shown, Enter accepts it.

1. **Wind data.** Choose the `.lib` file of the site, then type the surface roughness z0 in m.
   A guide is printed. The default is 0.03 m; use 0.0002 m offshore.
2. **Layout.** The program asks whether to extract the plant from the USWTDB (`yes`/`no`).
   - `yes`: type the plant name as in the USWTDB field `p_name` (not case-sensitive). The
     turbines are grouped by model, and the most numerous model is the dominant group.
   - `no`: type a project name and the target power, rotor diameter and hub height. The three
     closest commercial models are printed. Then choose the layout: `1` regular grid,
     `2` staggered grid (the default), `3` single row, or `4` coordinates typed by hand. Then
     give the number of turbines, the centre latitude and longitude, and the prevailing wind
     direction (Enter uses the one computed from the wind rose). Last come the spacings in rotor
     diameters (default 7 D between rows and 4 D within a row) and the number of rows.
3. **Site and turbines.** Type `onshore` or `offshore`. Onshore, give the site elevation in m.
   Offshore, give the water depth in m and the distance to shore in km. For each turbine model
   the three closest library files are listed: type a number, or press Enter for the full list.
   For a secondary model, `u` reuses the file of the dominant model.
4. **Layout proposal** (new designs only). The program saves `layout_proposal.png` and
   `layout_proposal.csv`. To edit turbines, type their numbers (`5`, `3,7` or `10-14`). Then
   `m` changes the model, and `p` moves a turbine by a shift in metres or to new coordinates.
   Enter confirms the layout.
5. **IEC class and rotor speed.** Thesis sites take their IEC classes from
   `classi_iec_gasp.txt`. For other sites the program asks two classes: extreme loads and
   fatigue loads including wake. Accepted values are `3`, `2B`, `1A+`, `S`, `T` and similar.
   If the GASP maps are in `data/`, the program reads them at the turbine positions and
   proposes both classes. These are only defaults: press Enter to accept, or type another class.
   Next, Enter accepts the computed rated rotor speed (RPM), or you can type another value.
6. **Simulation.** FLORIS and WISDEM run without further input. At the end, `yes` creates the
   wake maps (slower) and `no` skips them.

### Outputs

Each run creates the folder `output/<project name>/`, with a timestamp if it already exists. It
contains:

- `integrated_summary.json`: all inputs and results, i.e. layout, turbine groups, IEC class and
  its source, gross and net AEP, losses, masses, TCC, BOS, CAPEX and LCOE.
- `plant_results.csv`: a one-line summary (`;` as separator, decimal comma).
- `wind_rose.png`: the wind rose.
- `plant_layout.png`: the layout, coloured by turbine model.
- `turbine_curves.png` and `turbine_curves_G<n>_<model>.csv`: the turbine curves used in FLORIS.
- `wake_map_*.png`: wake maps, only if requested.

To write the outputs elsewhere, set `WIND_OUTPUT_DIR` before starting the program, for example
`$env:WIND_OUTPUT_DIR = "my_runs"` in PowerShell.

### Adding a site or a turbine

- **Site.** Download the Generalized Wind Climate `.lib` file of the area from the Global Wind
  Atlas and copy it into `data/wind_resource/`. If you want to fix the IEC classes, add a line
  to `classi_iec_gasp.txt` in the form `project name ; extreme-loads class ; fatigue-with-wake
  class`. Otherwise the classes are asked (and proposed from the GASP maps) when the program
  runs.
- **Turbine.** Copy a `.yaml` file and a `.csv` file with the same name into
  `data/turbines/onshore/` or `data/turbines/offshore/`. The `.yaml` file must contain
  `rated_power` [kW], `rotor_diameter` [m] and `hub_height` [m]; `rated_wind_speed` and
  `max_tip_speed` are optional. The `.csv` file (comma-separated) needs the
  columns `Wind Speed [m/s]`, `Power [kW]` and `Cp [-]`; the column `Ct [-]` is optional.


## 2. How the program works

### 2.1 Wind resource

The Generalized Wind Climate file (`.lib`) of the Global Wind Atlas gives, for each direction
sector, the frequency and the Weibull parameters A and k. These are given for five standard
roughness classes (0, 0.03, 0.1, 0.4 and 3.0 m) and six heights (10 to 250 m). The program takes the
roughness class closest to the z0 typed by the user and interpolates A and k linearly to the hub
height. From these it builds a wind rose with 1 m/s speed bins (0.5 to 26.5 m/s). The mean wind
speed at hub height is also computed and saved, but only for information.

### 2.2 Layout

The layout of an existing US plant is read from the USWTDB: positions, turbine models, rated
power, rotor diameter and hub height. For a new design, the program generates a regular grid, a
staggered grid or a single row. The rows are perpendicular to the prevailing wind, which is the
energy-weighted direction of the wind rose. The user can also type the coordinates directly.
Geographic coordinates are converted to metres in the local UTM zone.

### 2.3 Turbine model

Each turbine model is matched to a reference turbine of the local library (NatLabRockies/NREL).
The library files are ranked by an affinity score based on the relative differences in rated
power, rotor diameter and hub height. 18 onshore and 13 offshore models have complete data. The
other files are normalised IEC-class curves and a few incomplete models, and they are left out
of the suggestions. If the `.csv` file has no `Ct [-]` column, the thrust coefficient is rebuilt
from Cp with actuator-disk theory, multiplied by 1.39 and capped at 0.95.

The default rated rotor speed comes from the maximum tip speed, RPM = v_tip · 60 / (π D). It
uses `max_tip_speed` from the `.yaml` file, or 80 m/s onshore and 90 m/s offshore when that key
is missing. The rated wind speed is read from the power curve, or taken from `rated_wind_speed`
in the `.yaml` file.

### 2.4 Energy production (FLORIS 4.7)

Gross AEP is computed with the FLORIS default wake model, using an ambient turbulence intensity
of 6 %. Air density follows the ISA atmosphere at site elevation plus hub height. A plant with
several turbine models is simulated with one turbine definition per model. The program sets
numexpr, OpenMP and MKL to a single thread before importing numpy, because with multithreading
FLORIS gave results that could not be repeated on the development machine.

### 2.5 Losses

Net AEP and capacity factor come from a fixed loss waterfall, applied multiplicatively for a
total of 15.43 %:

- electrical 2.5 %
- parasitic 2.0 %
- yaw misalignment 3.5 %
- availability 4.5 %
- curtailment 2.5 %
- blade degradation 1.5 %

### 2.6 Costs (WISDEM 4.0.5)

- **Turbine.** Masses and turbine capital cost (TCC) come from the NREL Cost and Scaling Model
  2015, run for each turbine model with the IEC class of the site (Section 2.7).
- **Balance of system.** Onshore uses LandBOSSE. Offshore uses a simplified model: a monopile
  up to 60 m water depth and a floating semi-submersible beyond, plus terms for depth and
  distance to shore.
- **LCOE.** Computed with WISDEM PlantFinance. Onshore uses a fixed charge rate of 6.50 %,
  OPEX of 43 $/kW/yr and soft costs equal to 8 % of the direct CAPEX. Offshore uses 6.76 %,
  110 $/kW/yr and 12 %. Source: NREL Cost of Wind Energy Review 2024.

### 2.7 IEC class of the site

The Cost and Scaling Model needs the IEC 61400-1 class of the site, not the class written in
the `.yaml` file of the reference turbine. Following IEC 61400-1 ed. 4, the program uses the
more severe of two classes from the GASP layers (DTU) of the Global Wind Atlas: extreme loads
and fatigue loads including wake. The cost model knows only classes I to III, so S and T are
treated as class I.

The classes are taken in this order:

1. **`classi_iec_gasp.txt`.** All the thesis plants are listed here, with the classes read on
   the Global Wind Atlas. Their results therefore do not depend on the maps.
2. **Questions in the terminal**, with proposals from the GASP maps when the `.tif` files and
   rasterio are available. The maps (100 m height, 250 m cells, worldwide) are read at every
   turbine position, and the program prints how many turbines fall in each class.
   - Extreme loads (`gasp_ulsclass_100m.tif`). Codes 0 to 4 stand for classes III, II, I, T
     and S, and 255 means no data. The proposal is the most severe class among the turbines,
     because the extreme wind is a strength limit that every turbine has to withstand at its
     own position.
   - Fatigue loads including wake (`gasp_flsclasswake_100m.tif`). Code c from 0 to 11 is
     class 1 + c // 4 with turbulence category A+, A, B, C = c % 4; 12 is class S and 255 is
     no data. The proposal is the most frequent class among the turbines (on a tie, the more
     severe one). The program warns when some turbines fall in a more severe class. Taking the
     most severe class here would push most plants to class I because of a few isolated cells.

   The maps have no legend, so the decoding was checked against the 25 thesis plants. The
   extreme-load proposals give the same class as `classi_iec_gasp.txt` for all 25 plants.
   The final class matches the thesis for 22 plants. Maverick Wind, Oliver IV and San Roman
   differ by one class because of the fatigue map.

   The proposals are only defaults: Enter accepts them, and any other class can be typed.
3. **Class II**, used when no class is available.


## 3. Inputs of the thesis simulations

All the thesis plants are in `output_rerun_v3_2026-11-15/`. To repeat a run, answer `yes` to the
USWTDB question and use the inputs below. Accept the default rotor speed with Enter; the IEC
classes are read from `classi_iec_gasp.txt`. When there are several turbine models, choose them
in the order given (dominant group first). "Same file" means answering `u`. The inputs of every
run are also stored in the `user_inputs` and `turbine_groups` sections of its
`integrated_summary.json`. On 10 December 2026, Sterling, Crossing Trails and Block Island were
re-run from this folder. They gave the same AEP, costs and LCOE as the stored results.

Onshore plants (site input = elevation above sea level):

- **Anticline Wind**: `Anticline Wind.lib`, z0 0.03 m, elevation 1708 m. Turbines:
  2023NREL_Bespoke_3.3MW_148; 2019COE_Market_Average_2.6MW_121 for groups 2 to 4; same file for
  group 5.
- **Creek II, III, IV**: `Creek II, III, IV .lib`, z0 0.1 m, elevation 2342 m. Turbine:
  BAR_HighSP_5.0MW_134.9.
- **Crossing Trails**: `Crossing Trails.lib`, z0 0.03 m, elevation 1471 m. Turbines:
  2020ATB_NREL_Reference_4MW_150; IEA_Reference_3.4MW_130.
- **Fairbanks Wind Park**: `Fairbanks Wind Park.lib`, z0 1.5 m, elevation 194 m. Turbine:
  2023NREL_Bespoke_3.3MW_148.
- **Golden Hills**: `Golden Hills.lib`, z0 0.1 m, elevation 297 m. Turbine:
  2017COE_Market_Average_2.3MW_113.
- **Grandview I**: `Grandview II (Colbeck's Corner).lib`, z0 0.1 m, elevation 1017 m. Turbine:
  2017COE_Market_Average_2.3MW_113.
- **hale wind**: `Hale Wind.lib`, z0 0.1 m, elevation 1007 m. Turbines:
  2017COE_Market_Average_2.3MW_113; same file.
- **Horizon Hill Wind**: `Horizon Hill Wind.lib`, z0 0.03 m, elevation 320 m. Turbines:
  2023NREL_Bespoke_6MW_170; IEA_Reference_3.4MW_130.
- **Indiana Crossroads**: `Indiana Crossroads.lib`, z0 0.1 m, elevation 210 m. Turbine:
  2020ATB_NREL_Reference_4MW_150.
- **Jayhawk**: `Jayhawk.lib`, z0 0.1 m, elevation 299 m. Turbine: IEA_Reference_3.4MW_130.
- **Jordan Creek**: `Jordan Creek.lib`, z0 0.1 m, elevation 223 m. Turbines:
  2019COE_Market_Average_2.6MW_121; same file; 2017COE_Market_Average_2.3MW_113.
- **Maverick Wind**: `Maverick Wind.lib`, z0 0.03 m, elevation 392 m. Turbines:
  2019COE_Market_Average_2.6MW_121; 2018COE_Market_Average_2.4MW_116.
- **Meadow Lake VI**: `Meadow Lake VI.lib`, z0 0.1 m, elevation 228 m. Turbines:
  IEA_Reference_3.4MW_130; 2017COE_Market_Average_2.3MW_113.
- **new frontier**: `New Frontier.lib`, z0 0.03 m, elevation 647 m. Turbine:
  2023NREL_Bespoke_3.3MW_148.
- **Oliver IV**: `Oliver IV.lib`, z0 0.03 m, elevation 671 m. Turbines:
  2019COE_Market_Average_2.6MW_121; same file.
- **San roman**: `San Roman.lib`, z0 0.2 m, elevation 4 m. Turbine:
  2019COE_Market_Average_2.6MW_121.
- **Seven Cowboy**: `Seven Cowboy.lib`, z0 0.1 m, elevation 512 m. Turbine:
  2019COE_Market_Average_2.6MW_121.
- **Skookumchuck**: `Skookumchuck.lib`, z0 2.1 m, elevation 745 m. Turbine:
  2023NREL_Bespoke_3.3MW_148.
- **Sterling phase**: `Sterling_wind.lib`, z0 0.03 m, elevation 1222 m. Turbine:
  2017COE_Market_Average_2.3MW_113.
- **TB Flats I & II**: `TB Flats I & II.lib`, z0 0.03 m, elevation 2097 m. Turbines:
  BAR_HighSP_5.0MW_134.9; 2017COE_Market_Average_2.3MW_113.
- **Wildhorse Mountain Wind Facility**: `Wildhorse Mountain Wind Facility.lib`, z0 0.1 m,
  elevation 542 m. Turbine: IEA_Reference_3.4MW_130.

Offshore plants (z0 0.0002 m; site input = water depth and distance to shore):

- **Block island**: `Block Island.lib`, depth 30 m, shore 5 km. Turbine:
  2016CACost_NREL_Reference_6MW_155.
- **Revolution wind**: `Revolution Wind.lib`, depth 45 m, shore 35 km. Turbine:
  2016CACost_NREL_Reference_10MW_205.
- **South fork wind farm**: `South Fork Wind Farm.lib`, depth 45 m, shore 40 km. Turbine:
  2020ATB_NREL_Reference_12MW_214.
- **Vineyard wind**: `Vineyard Wind.lib`, depth 40 m, shore 30 km. Turbine:
  2019ORCost_NREL_Reference_12MW_222.

The plant names are written as they must be typed. Each result folder has the same name, with
spaces and symbols replaced by `_` (for example `TB_Flats_I___II`).


## 4. Data sources

- **Wind climates and IEC-class maps:** Global Wind Atlas 3 (DTU Wind Energy / World Bank),
  released under CC BY 4.0.
- **Plant layouts:** U.S. Wind Turbine Database (USWTDB) v9.1, USGS / LBNL / American Clean
  Power Association.
- **Reference turbines:** turbine-models library of NREL (now National Laboratory of the
  Rockies); see the original repository for its licence.
- **Validation:** U.S. Energy Information Administration (EIA) plant-level generation data, not
  included here.

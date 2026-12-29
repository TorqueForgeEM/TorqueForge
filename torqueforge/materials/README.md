# Material database

TorqueForge's soft magnetic materials: laminations (stator and rotor) and solid materials (B–H curve of
a custom lamination), the permanent-magnet grades (`magnets/`) and the rotor slot-wedge materials (`wedges/`, last
sections). Every soft magnetic material is

* one JSON file in `soft/<id>.json`: properties, B–H curve, specific losses P(B, f), the
  fitted loss models and notes on the data, and
* one data sheet in `datasheets/<id>.pdf` in a uniform layout (generated from the JSON file). The tool opens it
  with **Data sheet** in the Materials tab.

The loss models are fitted and the data sheets rendered by `tools/matdb/build.py`.

All grades are generic: calculated typical values without guarantee, no test series; the data sheets are not manufacturers'
data sheets. `tools/matdb/generic.py` calculates the electrical steels, the losses of the cobalt-iron grades and the NdFeB
grades. The B–H curves of the cobalt-iron grades are entries of the FEMM 5 material library (MIT License, see
`packaging/THIRD_PARTY_NOTICES.txt`).

## Contents

| Group | Materials | Data |
|---|---|---|
| Electrical steel | M235-35A … M940-50A, NO50-HP1 … NO50-HP4, thin NO grades 0.20 … 0.35 mm | calculated: B–H curve, losses 50 Hz … 2 kHz |
| Cobalt-iron | CoFe50 in three strength classes (240, 400, 750: approximate yield strength in MPa), 0.10 … 0.50 mm | B–H curve of the FEMM 5 library, calculated core loss |

## JSON format (`schema` 1)

| Field | Unit | Meaning |
|---|---|---|
| `id` | – | unique, lower case, `<grade>[-variant]` (file name and the value stored in projects – never rename) |
| `name`, `trade_name`, `manufacturer`, `family` | – | shown in the tool and on the data sheet |
| `category` | – | `lamination` (choosable for stator and rotor) or `solid` (shaft, custom B–H curve) |
| `grade_class` | – | group of the material lists: `M` (EN 10106), `HP` (high permeability), `NO` (EN 10303), `CoFe`, `solid` |
| `thickness_mm` | mm | sheet thickness (0 for solid material) |
| `density` | kg/m³ | |
| `resistivity_uohm_m`, `conductivity_ms_m` | μΩm, MS/m | conductivity = 1/resistivity |
| `stacking` | – | typical stacking factor for the thickness (the user can change it in the tool) |
| `yield_strength_mpa`, `youngs_modulus_gpa` | MPa, GPa | mechanics of the rotor: taken over into the Materials tab when the grade is chosen for the rotor; `youngs_modulus_typical: true` marks a typical value (200 GPa Si steel, 210 GPa CoFe) where the source has none |
| `thermal_conductivity`, `annealing` | W/(m·K), – | optional |
| `temperature_c` | °C | temperature of the data |
| `bh` | `{"H": [A/m], "B": [T], "note": …}` | initial (normal) magnetisation curve, B not J |
| `loss_data` | `[{"f": Hz, "B": [T], "P": [W/kg]}, …]` | specific loss, sinusoidal B, peak values |
| `fit_b_max` | T | upper end of the fit range of the constant-coefficient models (1.5 T for Si steel, 2.0 T for CoFe) |
| `loss_models` | – | written by the build step (below) |
| `source` | – | `kind`, `notes`, optional `document` (standard), `url` (on the data sheet) |

For FEMM the curve is extended into saturation (J → J_s − c/H, B = J + μ0·H up to 500 kA/m) and
resampled densely (monotone, 40 points per decade) – `torqueforge.materials.femm_curve`. The data sheet shows
the data points and the extended curve.

## Loss models (`torqueforge/materials/lossfit.py`)

Every point weighted by its relative error (points below 0.05 T are not used). Stored per model with the
coefficients, the fit range (`b_max`), the rms / max relative error in it (`rms_rel`, `max_rel`, `n`) and of the
data points above it, where the model extrapolates (`rms_out`, `max_out`, `n_out`).

| Key | Model | Fit range | In the tool |
|---|---|---|---|
| `bertotti_b` | P = k_h(B)·f·B^α + k_c(B)·(f·B)² + k_e(B)·(f·B)^1.5, tables over B (nodes 0.1 T apart, linear between, constant outside), α of `bertotti` | all points | yes (preset) |
| `bertotti` | P = k_h·f·B^α + k_c·(f·B)² + k_e·(f·B)^1.5, all four constant, fitted (≥ 0) | B ≤ `fit_b_max` | yes |
| `bertotti_classic` | the same with k_c = π²σd²/(6ρ) from thickness and conductivity | B ≤ `fit_b_max` | yes |
| `steinmetz` | P = k·f^a·B^b | B ≤ `fit_b_max` | data sheet only |

`bertotti_b` is one least-squares problem over all points with a smoothness penalty (second differences of the
coefficients over B, weight `SMOOTH`) and the constraints k ≥ 0 and k_x(B)·B^n non-decreasing (every loss component
rises with B, so P(B) rises at every frequency). Above the highest B of a
frequency the coefficients continue their trend; outside the table they stay constant. Errors against all data points (all
laminations): rms ≤ 2 %, max ≤ 4 %. The constant models reach rms 5 %, max 16 % below 1.5 T and up to 18 % above.

## Adding a material

1. **Get the data**: B–H curve (initial curve, DC or 50 Hz) and the specific loss at several frequencies
   (ideally 50 Hz … 2 kHz, B up to 1.5–1.8 T), thickness, density, resistivity. Note document, version and
   whether the data may be shipped with the tool.
2. **Write the JSON file**: copy a file from `soft/`, give it a new `id`, fill in the fields above (`loss_models` may
   stay `{}`).
3. **Build**: `python -m tools.matdb.build --only <id>` fits the loss models and renders the data sheet.
4. **Check the data sheet**: B–H curve (extrapolation plausible?), loss plot (fit lines through the points?),
   rms error of the fits (coefficients over B typ. < 3 %, constant Bertotti typ. < 10 % in its fit range).
5. Run the tests (`pytest tests/test_materials.py`) and commit the JSON file **and** the PDF.

The tool reads `soft/` at start-up: a new material appears in the lamination list (category `lamination`
with loss data) or in the shaft list (category `solid`).

## Permanent magnets (`magnets/<id>.json`)

Two materials (`material`): sintered NdFeB (`NdFeB`, 72 grades) and sintered hard ferrite
(`Ferrite`): the 25 anisotropic Y grades of SJ/T 10410 (`ferrite-<grade>`, table `Y_GRADES` in
`tools/matdb/ferrite_y.py`; middle of the B_r and (BH)max ranges, minimum H_cB / H_cJ; α(B_r) = −0.2 %/K,
α(H_cJ) = +0.27 %/K – the cold end is critical; density 5000 kg/m³; an insulator). `temperature_class` of a ferrite is
its list group: `std` or `H` (H / BH suffix). The ferrites are written from the table by every build.

72 sintered NdFeB grades (typical B_r and (BH)max, minimum H_cB and H_cJ). The tool uses the linear demagnetisation line; the data sheet shows the curves over
temperature (knee schematic).

| Field | Unit | Meaning |
|---|---|---|
| `id`, `name` | – | `n42sh`, `N42SH` |
| `temperature_class`, `variant` | – | N, M, H, SH, UH, EH, AH (list groups); X / Z: lower α(B_r) (sub-groups) |
| `br_t` (`br_min_t`, `br_max_t`) | T | typical remanence at 20 °C (tolerance) |
| `hcb_ka_m`, `hcj_ka_m` | kA/m | minimum H_cB and H_cJ at 20 °C |
| `bhmax_kj_m3` | kJ/m³ | typical (BH)max |
| `alpha_br`, `alpha_hcj` | %/K | reversible temperature coefficients |
| `tw_max_c` | °C | maximum working temperature |
| `mu_r` | – | recoil permeability B_r²/(4·μ0·(BH)max), limited to 1.0 … 1.2 |
| `density`, `resistivity_perp_uohm_m`, `resistivity_par_uohm_m`, `conductivity_ms_m` | kg/m³, µΩm, MS/m | the conductivity (⊥ to the magnetisation) is used for the magnet eddy-current losses |
| `curie_c`, `flexural_strength_mpa`, `hardness_hv` | °C, MPa, HV | data sheet |
| `source` | – | as for the soft magnetic materials |

A new grade: a JSON file with these fields, then `python -m tools.matdb.build --only <id>` renders its data sheet.

## Slot wedges (`wedges/<id>.json`)

Materials of the rotor slot wedges and pole separators of field-wound rotors (Materials tab › Rotor wedges & pole
separators). Typical values; the table `WEDGES` in `tools/matdb/wedges.py` is the source, `python -m tools.matdb.build` writes the JSON files and
renders the data sheets (`datasheets/wedge-<id>.pdf`).

| Field | Unit | Meaning |
|---|---|---|
| `id`, `name`, `trade_name` | – | `al-7075-t6`, `EN AW-7075 T6`, full designation |
| `category` | – | `insulating`, `magnetic` (iron-powder filled), `metal` – the list groups |
| `density`, `youngs_modulus_gpa`, `poisson` | kg/m³, GPa, – | mechanics (composites: in-plane values, taken as isotropic) |
| `strength_mpa`, `strength_kind` | MPa, – | checked against the peak von Mises stress of the wedges: `yield` (R_p0.2), `tensile` or `flexural` |
| `mu_r` | – | constant relative permeability in the FEMM model |
| `resistivity_uohm_m`, `conductivity_ms_m` | µΩm, MS/m | eddy-current losses of the wedges (0: insulator) |
| `thermal_conductivity`, `max_temperature_c` | W/(m·K), °C | data sheet |
| `source` | – | document, kind (`typical values`), url, notes |

A new material: one row in `WEDGES` (or a JSON file in `wedges/` by hand), then
`python -m tools.matdb.build --only <id>` (or the whole build) renders its data sheet.

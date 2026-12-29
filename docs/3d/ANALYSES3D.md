# Analyses of the axial- and transverse-flux machines without iron losses

The radial-flux analyses of TorqueForge that need no iron losses run on the AFM and TFM models as well
(`torqueforge3d/analyses3d.py`; machine-class backends `afm/points.py`, `tfm/points.py`). The Analyses step shows
their TorqueForge cards in both classes: **Flux map generation**, **Torque–speed envelope**, **Demagnetisation check of
the magnets**. The efficiency map is not offered (it needs the iron losses); neither are the rows that do not apply (the
field-current levels of the EESM, the short-circuit map over the efficiency map). The **Mechanics** below are taken out
of the GUI for now (the functions stay available from Python).

| Analysis | What runs | Field model |
|---|---|---|
| Flux maps | polar (Î × γ) or Cartesian (i_d × i_q) grid; every point a current vector fixed in the rotor frame, at the rotor position of the inputs or averaged over 1/6 / a full rotation | AFM: the model of the card (2.5D, 3D, hybrid; *Both*: 3D) – TFM: 3D |
| Current angle sweep | γ at Î plus no load (fast torque–speed basis) | as above |
| Torque–speed | evaluated live from the sweep or the maps (current and voltage limit, R_s, MTPA + field weakening or constant flux) | – |
| Demagnetisation | no load, overcurrent −k_OC·Î, a q-axis solution, the short-circuit peak (flux maps, linear or manual) and its solution; the d-q map | as above |
| Mechanics | centrifugal stresses of the rotor, evaluated live (∝ n²) | axisymmetric plane stress |

The flux and demagnetisation data go into the radial-flux classes (`PolarFluxMap`, `FluxMapResult`,
`CurrentAngleSweep`, `DemagResult`, `DemagMap`): MTPA, inductances, the torque–speed search, the short-circuit transient
and the margin / critical-current evaluation are the radial-flux code, unchanged.

## Machine classes

* **AFM** – the points of a part run with the model of the *Axial-flux model* card. Rotations use the winding symmetry
  (a third of the positions solved for the usual tooth-coil windings, exact); a full rotation is averaged over half a
  period (ψ_d, ψ_q and the torque repeat every 180° el.). 3D positions of all points of a part run in one pool of
  processes. The hybrid model corrects the 2.5D mean values with 3D solutions at its reference positions (as the hybrid
  rotation); at a single position this correction makes it the 3D solution, so the fixed-position maps and the
  demagnetisation check of the hybrid model are solved in 3D.
* **TFM** – one phase in 3D, the three-phase machine by superposition (exact for independent phases): at a fixed
  position three solutions of phase A (θ, θ − 120°, θ − 240°); over a rotation phase A over half a period (a multiple
  of 3 positions) – a map "averaged over 1/6 rotation" is averaged over the full period, the superposition needs it.
  The demagnetisation check solves phase A over half a period: every state a magnet of any ring passes through.

## Demagnetisation on meshes that change with the rotor position

The AFM (slices and 3D) and the TFM mesh every rotor position anew – the magnet elements of two positions differ. H
along the magnetisation, H_∥ = B·m̂/(μ0·μr) − H_c (linear magnets, as FEMM), is evaluated at **fixed sample points of
the magnets in the rotor frame**: a regular grid in every magnet piece (3D: about 300 points per face × 3 through the
thickness; 2.5D: 24 × 4 per magnet of every slice), weighted with its volume, carried with the rotor and wrapped into the
modelled sector (the field and the magnet there change sign together under anti-periodicity and the axial mirror – H_∥
is invariant); the magnetisation direction from the mesh domain at the point. The minimum over the positions and the
demagnetised volume share are then those of the radial-flux check.

The Results view shows them like the radial-flux field views *Demagnetisation – <case>* (utilisation H_d/H_k and field in the
magnets): per load case the utilisation H_d/H_k (red above the upper colour limit, 1 = the knee at the magnet
temperature) or H_d = −H_∥ [kA/m], the strongest over the rotor positions.

In the **Fields** tab every load case is an entry *Demagnetisation – <case>* (AFM and TFM alike; the AFM in
`torqueforge3d/afm/demag_field.py`, the TFM in `torqueforge3d/tfm/demag_field.py`): the magnets of the 3D model (the
prism mesh of a 3D solution, built without a solve – for 2.5D and 3D checks alike; the TFM at θ = 0, where its sample
points are) coloured prism by prism with the value of the nearest sample point, the other bodies grey – with the cuts,
hidden components and *Whole machine* of the 3D field view (the copies and the mirrored half keep the value).

## Mechanics

Axisymmetric plane stress (Lamé, exact for an annulus of uniform material), linear elastic, stresses ∝ n²:

* **AFM** – every rotor disc with back iron (end rotors, the iron core of an inner rotor) is an annulus over the magnet
  radii; the magnets are segments without hoop stress, their centrifugal force reaches the iron through the bond as a
  body force (density ρ_Fe + n·ρ_m·α_m·h_m/h_Fe). No hub (free bore – conservative), no bending of a one-sided disc.
  The bond of a magnet carries ρ_m·h_m·ω²·r (shear, largest at the outer edge). The air gaps are axial: the radial
  growth does not close them. A coreless inner rotor sits in a carrier that is not modelled – not assessed.
* **TFM** – the rotor back ring; surface magnets press on its inner surface (outer rotor) or pull on its outer surface
  through the bond (inner rotor: the bond in tension). The flux-concentrating rotor has no back ring – a bonded ring
  with E and ρ smeared by the volume shares (coarse; a retaining ring or hub is not modelled). The radial growth at the
  gap closes (inner rotor) or opens (outer rotor) it.

## Results view

Laid out as the radial-flux Results tab: **Table** (sections Model, Machine Constants, Single Position, Rotation, Open
Circuit, Losses (copper), Flux Maps, Current Angle Sweep, Torque–Speed, Demagnetisation, Mechanics – one at a time or
all; notes below), **Graphs** (a list: the radial-flux graphs of every analysis plus the class-specific ones – AFM:
2.5D and 3D in one graph, every air gap; TFM: the torque of each phase ring and of the machine, current and flux
linkage of phase A, the energy loop ψ(i) of phase A, the torque of the three rings at a single position) and **Field**.
Several AFM models of one analysis (*Both*) show every value as "2.5D / 3D (× ratio)". Export: **Export Table…** writes
the table – every value as a number with its unit, a value "a / b" in two columns – plus a section *Inputs* with every
input of the session, as CSV (',' and '.', as the radial-flux export) or as an Excel workbook (.xlsx); the shown graph;
all graphs. A failed export names the file and the cause (status line and message). Model scripts (Save as… › .py /
.m) are written for radial-flux sessions only; an axial- or transverse-flux session is refused with a message.

The inductances "at MTPA" divide by i_d, which is ≈ 0 at the MTPA point of a surface-magnet machine: there L_d is not
shown; the table adds the apparent L_d at i_d = −Î and L_q at i_q = Î, defined for every machine.

## Not included

Iron losses and the eddy-current losses of the magnets (hence no efficiency map; the efficiency of the table includes
the copper losses only), the short-circuit map over the efficiency map, the mechanics of a hub, of the bending of a
one-sided disc and of the TFM rotor support. The further results are not stored in the project file (the summaries of
rotation, open circuit and single position are) – run them again after opening a project.

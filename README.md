<p align="center">
  <img src="torqueforge/gui/resources/torqueforge.svg" alt="TorqueForge logo" width="120">
</p>

<h1 align="center">TorqueForge</h1>

<p align="center">
  <b>Design electric machines, from cross-section to drive cycle.</b><br>
  Radial-, axial- and transverse-flux machines in one program, on the desktop or in the browser.
</p>

<p align="center">
  <a href="#what-you-can-design">Machines</a> ·
  <a href="#what-you-can-compute">Analyses</a> ·
  <a href="#get-started">Get started</a> ·
  <a href="#scripting">Scripting</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#license">License</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/app-field-dark.webp">
    <img src="docs/images/app-field-light.webp" alt="TorqueForge: flux density and field lines of an interior-magnet machine" width="100%">
  </picture>
</p>

Pick a topology, change the dimensions, press **Run**. TorqueForge draws the machine, meshes it, solves the field and shows
torque, losses, efficiency, temperatures and stresses. You need no CAD program and no separate field solver: both the
geometry and the 2D solver are built in.

- **One path from idea to result.** Seven steps lead from the topology to the analyses, with a live preview of every change.
- **Results that stay consistent.** Whatever no longer matches your inputs is marked, and nothing is solved twice.
- **Everything in one file.** A project holds the inputs and the results. It opens on the desktop and in the browser.

## What you can design

<table>
  <tr>
    <td width="33%"><img src="docs/images/radial-flux.webp" alt="Flux density of two radial-flux machines"></td>
    <td width="33%"><img src="docs/images/axial-flux.webp" alt="Rotating axial-flux machine with several stator discs"></td>
    <td width="33%"><img src="docs/images/transverse-flux.webp" alt="Rotating three-phase transverse-flux machine"></td>
  </tr>
  <tr>
    <td valign="top"><b>Radial flux</b><br>68 machine types: inner runner, outer runner and double rotor, with PMSM, EESM, HESM, SynRM and PMa-SynRM rotors.</td>
    <td valign="top"><b>Axial flux</b><br>Single stator, double rotor, double stator and multi-stack with 2 to 6 stator discs. Solved in 2.5D slices, in 3D, or as a hybrid of both.</td>
    <td valign="top"><b>Transverse flux</b><br>Six core shapes (UI, U, claw pole, Z, E, toothed discs) with surface magnets or a flux-concentrating rotor. Solved in 3D.</td>
  </tr>
</table>

## What you can compute

| Analysis | Result | Radial | Axial | Transverse |
|---|---|:---:|:---:|:---:|
| Rotor rotation | Torque, ripple, flux linkage, voltages | ✓ | ✓ | ✓ |
| Open circuit | Back-EMF, cogging torque | ✓ | ✓ | ✓ |
| Flux maps | Flux linkage and torque over the d-q currents, MTPA | ✓ | ✓ | ✓ |
| Torque–speed | Limits with field weakening | ✓ | ✓ | ✓ |
| Demagnetisation | Magnet check under overcurrent | ✓ | ✓ | ✓ |
| Losses | Iron, copper, AC winding and magnet losses | ✓ | copper | copper |
| Efficiency map | Motor and generator operation, several strategies | ✓ | – | – |
| Drive cycle | Losses and energy over WLTC, FTP-75, Artemis and others, or your own data | ✓ | – | – |
| Thermal | Temperatures with air, water or oil cooling | ✓ | – | – |
| Mechanics | Rotor stress and deformation at speed | ✓ | – | – |
| Simulink model | Machine model for control design | ✓ | – | – |

<table>
  <tr>
    <td width="33%"><img src="docs/images/flux-synrm.webp" alt="Flux density of a synchronous reluctance machine"></td>
    <td width="33%"><img src="docs/images/loss-ipm.webp" alt="Iron loss density of an interior-magnet machine"></td>
    <td width="33%"><img src="docs/images/stress-ipm.webp" alt="Mechanical stress in a rotor at speed"></td>
  </tr>
  <tr>
    <td align="center">Flux density</td>
    <td align="center">Iron losses</td>
    <td align="center">Rotor stress</td>
  </tr>
</table>

### Efficiency over the whole operating range

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/app-efficiency-dark.webp">
  <img src="docs/images/app-efficiency-light.webp" alt="Efficiency map over speed and torque" width="100%">
</picture>

### Windings you can see

Coil layouts, winding factors, harmonics and the slot fill are worked out as you type. The pole/slot matrix shows which
combinations give a symmetric winding.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/app-winding-dark.webp">
  <img src="docs/images/app-winding-light.webp" alt="Stator view of a three-phase winding" width="100%">
</picture>

### 3D when the flux needs it

<table>
  <tr>
    <td width="50%"><img src="docs/images/axial-topologies.webp" alt="Four axial-flux topologies in exploded view"></td>
    <td width="50%"><img src="docs/images/transverse-field.webp" alt="3D flux density of a transverse-flux machine, cut open"></td>
  </tr>
  <tr>
    <td align="center">Axial-flux topologies, exploded</td>
    <td align="center">Transverse-flux machine, cut open</td>
  </tr>
</table>

### Also included

- **Material data:** 41 lamination and 97 magnet grades, each with a data sheet. Your own B–H and loss data work too.
- **Import and export:** DXF drawings in and out, STEP models, CSV and Excel tables, PNG, SVG and PDF plots.
- **Rotor step skew**, custom current waveforms, round wire and hairpin conductors.
- **Handbook** with the methods behind every result, one key press away (F1).
- **Light and dark theme.**

## Desktop or browser

|  | Desktop | Browser |
|---|---|---|
| Installation | Windows 10/11 | none |
| Where it computes | your computer | your computer, inside the browser; nothing is uploaded |
| Radial-flux machines | ✓ | ✓ |
| Axial-flux machines | ✓ | 2.5D slices |
| Transverse-flux machines | ✓ | design and 3D view |
| STEP export, scripting | ✓ | – |

Both read and write the same project files (`.tqf`): start in the browser and go on at the desktop, or the other way round.

> [!NOTE]
> The Windows installer is on the [releases page](https://github.com/TorqueForgeEM/torqueforge/releases). It needs no license key.
> The public browser version is not online yet.

## Get started

You need Windows 10 or 11 (64 bit) and [uv](https://docs.astral.sh/uv/), which also fetches Python. The field solver is
built in. If you have [FEMM 5](https://www.femm.info/doku/doku.php?id=download5) installed, you can choose it as an alternative
solver.

```powershell
git clone https://github.com/TorqueForgeEM/torqueforge.git
cd torqueforge
uv sync --group 3d
uv run --group 3d python -m torqueforge3d.gui
```

After that, a double-click on `TorqueForge.bat` starts the program. Your first machine:

1. **Topology:** choose *Radial Flux › Inner Runner › PMSM*.
2. **Geometry** and **Windings:** change a few dimensions and watch the preview.
3. **Analyses:** tick *Rotor rotation* and press **Run Analyses**. The field and the torque appear under *Results*.

## Scripting

Everything the window does is available from Python and MATLAB, which is handy for parameter studies and optimisation.

```python
from torqueforge.api import Model

model = Model("ipmsm_v")
model.set_stator(stator_outer_radius=120.0, stack_length=80.0)
model.set_excitation(phase_current=150.0, current_angle=30.0, max_phase_current=150.0)
model.set_analyses(run_static=True, run_rotation=True, rotation_span="full")

results = model.run()
torque = results.get("rotation.torque")
print(f"mean torque {torque.mean():.1f} Nm")

model.save("my_machine.tqf")  # opens in the window, with the results
```

## Documentation

| | |
|---|---|
| [Features in detail](docs/REFERENCE.md) | Every input, analysis and convention |
| [Scripting guide](docs/scripting/README.md) | Python and MATLAB, with the [inputs](docs/scripting/reference.md) and [results](docs/scripting/results.md) |
| [3D machines](docs/3d/README.md) | [Axial flux](docs/3d/AFM.md), [transverse flux](docs/3d/TFM.md) and their [analyses](docs/3d/ANALYSES3D.md) |
| [Developer guide](DEVELOPER_README.md) | Set-up, tests, builds and installers |
| Handbook | Methods and models, inside the program: **Help** or F1 |

## License

TorqueForge is source-available, not open source. It is **free for noncommercial purposes** under the
[PolyForm Strict License 1.0.0](LICENSE). This includes personal use such as private projects, study and hobby
work, and use by the organizations named in the license, for example universities, public research organizations and
charities, whatever their funding.

You may use the program and read its source code. You may **not** pass on copies, change the program or make new works based
on it; send others the link to this page instead.

Companies and self-employed persons need a commercial license to use TorqueForge for their business, and that includes an
evaluation. **No commercial license is available yet**; until one is agreed in writing, such use is not permitted. If you are
interested, write to [licence@torqueforge.de](mailto:licence@torqueforge.de). This summary explains the license; the text
of the [LICENSE](LICENSE) prevails.

The license does not cover the parts of others, which keep their own terms: the mesh generator in `native/tangle/`, the
material entries in `torqueforge/femm/own/matlib.dat`, the drive cycles in `torqueforge/loadprofile/cycles/` and the libraries
contained in the compiled files and the installer. See [THIRD_PARTY_NOTICES.txt](packaging/THIRD_PARTY_NOTICES.txt).

MATLAB and Simulink are registered trademarks of The MathWorks, Inc.; Windows and Excel are trademarks of the Microsoft
group of companies. All other names belong to their owners. TorqueForge is not affiliated with or endorsed by any of them.

### Export control and sanctions

TorqueForge is not offered or licensed to the Government of Russia, to entities established in Russia, or to the Belarusian
state and its public bodies, or to persons acting for them (Regulations (EU) No 833/2014 and (EC) No 765/2006). Users
must comply with the export-control and sanctions law that applies to them.

## Privacy

TorqueForge sends no usage data. Projects and results stay on your computer, in the desktop program and in the browser
version. Settings are kept in the Windows registry of your user account; errors are
written to `%TEMP%\TorqueForge_errors.log`. Before you send a project file or this log to anyone, note that they can contain
file names and folder paths.

## Contributing

Bug reports and ideas are welcome as [issues](https://github.com/TorqueForgeEM/torqueforge/issues). Code, documentation
or data from outside are not accepted; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Disclaimer

The results come from simplified numerical models and are approximations. Verify them independently before you make design,
manufacturing or safety decisions. The full disclaimer ([English](torqueforge/gui/resources/DISCLAIMER.txt),
[German](torqueforge/gui/resources/DISCLAIMER_DE.txt)) is shown when the program starts.

<p align="center"><sub>© 2026 Felix Burkard and Adrian Schäfer · <a href="https://torqueforge.de">torqueforge.de</a></sub></p>

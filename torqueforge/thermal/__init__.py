"""Thermal model of the radial-flux machines (2D cross-section + thermal network).

Parts:

* :mod:`.props`        – thermal properties of the materials and fluids (literature values, overridable inputs)
* :mod:`.params`       – the inputs of the Cooling tab (section ``"cooling"`` of a project)
* :mod:`.correlations` – heat-transfer correlations (air gap, end space, channels, housing, rotating parts)
* :mod:`.network`      – lumped thermal network: steady state and exact transient (matrix exponential)
* :mod:`.section_fe`   – the cross-section: FEMM heat-flow mesh of the magnetic model's geometry, linear FE
                         conduction on it, reduced to region mean temperatures and port heat flows
* :mod:`.builder`      – the network of a machine (cross-section + axial parts + cooling)
* :mod:`.analysis`     – operating point, S1 continuous-torque curve, peak-torque duration, load profile transient
"""

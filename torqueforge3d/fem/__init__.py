"""3D magnetostatic FEM for the TorqueForge 3D models (Netgen/NGSolve, LGPL).

* :mod:`.mesh` – prism mesh: the 2D cross-section meshed once (periodic sector edges), extruded in graded z-layers;
  every prism carries the domain name of its 3D region, boundaries ``outer``, ``ends``/``sym``, ``side0``/``side1``.
  A cross-section mesh that misses or overlaps a region (Netgen reports that only on the console) raises
  :class:`.mesh.MeshError` – no result is computed on it.
* :mod:`.materials` – the materials of the 2D FEMM model as energy densities (B–H curves, stacking factor,
  magnets, coil current densities).
* :mod:`.solver` – vector-potential formulation in H(curl), (anti-)periodic sector, Newton for saturated iron,
  flux linkage and torque as the 2D model evaluates them.
* :mod:`.solve2d` – the NGSolve 2D reference (A_z) of the cross-section; :mod:`.gauge`, :mod:`.pardiso` – tree
  gauge and direct solver. Rotor positions: ``Model.set_femm(rotor_angle=…)`` before ``build_model3d``
  (:mod:`torqueforge3d.rotor_motion`).
"""

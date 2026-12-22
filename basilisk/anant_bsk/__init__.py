"""AnantSAT-II mission simulation on Basilisk.

Modules, in the order the data flows:

  params      config/sim.cfg -> Params (every value marked [S] sourced or [A] assumed in the config)
  planner     orbit prediction and the task list (imaging windows, ground passes)
  scenario    builds the Basilisk simulation: dynamics, environment, sensors, FSW chain
  bsk_modules Python Basilisk modules: environment, sensors, MEKF, guidance, control pieces
  flightsw    the flight software: EPS modes S1-S3/S8, OBC parent and state table (S4-S7),
              ADCS functions, fault detection and responses
  executive   per-step mission model: power, thermal, payload, link, logging
  output      CSV files, console summary and the viewer data file

Support: astro (time, frames, Sun, atmosphere), igrf, gravity, geometry (plates, cells,
mass properties), models (cells, battery, link, wheels, torquers), ini (config reader).

The governing equations are in docs/governing_equations.md; basilisk/verify_flightplan.py
checks a run against the PDR flight plan.
"""
